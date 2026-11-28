"""Evaluation-only native Catan critic benchmark. No optimizer or experience exporter."""
import base64
import gzip
import hashlib
import io
import json
import random
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
RUN = REPO/"rl_research/results/ppo-ab2-mac-hour-20261118T000634Z/two-hour"
sys.path.insert(0, str(RUN/"source"))
from rl_research.bc_alpha_ppo import rollout
from rl_research.bc_dagger_stage1 import core, teacher
from rl_research.t4_backend.backend import Backend, Batch, sample, source
from rl_research.t4_backend.layout import STATE, board_array, state_array
from rl_research.t4_backend.rollout import live_outcome

MASTER = 2026111803
NAMESPACE = "critic-branches-holdout-v1"
TAGS = {"source":0x4350, "critic":0x4351, "heuristic":0x4352, "evaluation":0x4353}
PHASES = ("opening","early","late")
CYCLE = (("opening",0),("early",1),("late",0),("opening",1),("early",0),("late",1))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def seed(stage, *parts):
    return (TAGS[stage] << 48) | (core.stable_seed(MASTER,NAMESPACE,stage,*parts) & ((1<<48)-1))


def step_seed(base, step):
    # Preserve the reserved family and use common relative plies across actions.
    h = hashlib.blake2b(struct.pack(">QI",base,step),digest_size=6).digest()
    return (base & ~((1<<48)-1)) | int.from_bytes(h,"big")


def streams(stage, board, count):
    return [[seed(stage,board,i,k) for k in ("belief","chance","opponent")] for i in range(count)]


def plan(ids):
    ordered = sorted(ids,key=lambda b:seed("source",b,"assignment"))
    return [dict(board=b,phase=CYCLE[i%6][0],seat=CYCLE[i%6][1],index=i,
                 occurrence=1+seed("source",b,"eligible-index")%(6 if CYCLE[i%6][0]=="early" else 4),
                 critic=streams("critic",b,8),evaluation=streams("evaluation",b,32),
                 heuristic=seed("heuristic",b)) for i,b in enumerate(ordered)]


def pack(state):
    # Structured copies need not preserve ABI padding. Canonicalize before hashing.
    buf = np.zeros(1,STATE)
    for name in STATE.names:
        buf[name][0] = state[name]
    return buf.tobytes()


def public_state(state, seat):
    assert int(state["actor"]) == seat
    public = state.copy()
    other = 1-seat
    count = int(state["buys"][other])-int(state["played"][other].sum())
    public["dev"][other].fill(0)
    public["dev"][other,0] = count  # Public count only; placeholder for the observation encoder.
    public["old"][other].fill(0)
    public["deck"].fill(0)
    return public


def winner_rows(states):
    wins = states["vp"].astype(int)+states["dev"][:,:,4] >= 10
    if np.any(wins.all(axis=1)):
        raise AssertionError("Two simultaneous winners")
    return np.where(wins.any(axis=1),wins.argmax(axis=1),-1)


def initialize():
    global MODEL, BACKEND, LAYOUTS, STATS
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = json.loads((RUN/"results.json").read_text())
    with gzip.open(result["checkpoint"],"rb") as f:
        raw = f.read()
    assert sha(raw) == result["checkpoint_decompressed_sha256"]
    state = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    assert state["version"] == result["iterations"] and state["identity"]["teacher"] == teacher.TEACHER_HASH
    MODEL = core.Model().eval().requires_grad_(False)
    MODEL.load_state_dict(state["model"])
    BACKEND = Backend("cpu")
    LAYOUTS = rollout.load_boards(REPO/rollout.DEFAULT_BOARDS)
    STATS = result


def forward(batch, indices, seats):
    x = torch.from_numpy(batch.obs(indices,seats))
    logits, value = MODEL(x)
    return logits.numpy(), value.sigmoid().numpy()


def ab_scores(boards, states, legal, seeds):
    # Even the pinned belief sampler is given only public information and acting-seat private cards.
    redacted = [public_state(s,int(s["actor"])) for s in states]
    obs_batch = Batch(BACKEND,boards,redacted)
    scores,_ = obs_batch.score(np.arange(len(states)),legal,seeds)
    return scores


def eligible(phase, state, legal):
    setup = state["prompt"] < 2
    public_vp = int(max(state["vp"]))
    if phase == "opening":
        return setup
    if phase == "late":
        return not setup and public_vp >= 7
    return (state["prompt"] == 2 and state["rolled"][state["actor"]] and public_vp <= 4
            and any(a <= 180 or 187 <= a < 247 for a in legal))


def source_root(job):
    board_id, learner = job["board"], job["seat"]
    for attempt in range(200):
        episode = seed("source",board_id,attempt,"game")
        opponent = seed("source",board_id,attempt,"opponent")
        game = core.make_game(LAYOUTS[board_id],episode)
        board = board_array(game)
        sim = Batch(BACKEND,[board],[state_array(game)])
        history = []
        seen = 0
        while len(history) < 20000:
            states = sim.snapshot()
            state = states[0]
            if winner_rows(states)[0] >= 0:
                break
            if state["turns"] >= 1000:
                raise RuntimeError("Native source game exceeded turn limit")
            legal = np.flatnonzero(sim.masks()[0])
            actor = int(state["actor"])
            if actor == learner and len(legal)>1 and eligible(job["phase"],state,legal):
                seen += 1
                if seen == job["occurrence"]:
                    redacted = public_state(state,learner)
                    safe = Batch(BACKEND,[board],[redacted])
                    assert np.array_equal(safe.obs([0],[learner]),sim.obs([0],[learner]))
                    assert np.array_equal(safe.masks(),sim.masks())
                    public_bytes = pack(redacted)
                    record = dict(board=board_id,seat=learner,phase=job["phase"],index=job["index"],
                        occurrence=seen,attempt=attempt,episode_seed=episode,source_opponent_seed=opponent,
                        prefix=history,full_state_sha256=sha(pack(state)),public_sha256=sha(public_bytes),
                        public_state_b64=base64.b64encode(public_bytes).decode(),public_vp=state["vp"].tolist(),
                        turns=int(state["turns"]),prompt=int(state["prompt"]))
                    return board, public_bytes, record
            if len(legal) == 1:
                action = legal[0]
            elif actor == learner:
                logits,_ = forward(sim,[0],[learner])
                action = legal[np.argmax(logits[0,legal])]
            else:
                values = ab_scores([board],[state],[legal],[step_seed(opponent,len(history))])[0]
                action = legal[np.argmax(values)]
            outcome = live_outcome(state,board,action,game.random)
            history.append([int(action),int(outcome)])
            sim.step([action],[outcome])
    raise RuntimeError(f"Failed to obtain requested root on board {board_id}")


def simulate(board, raw_public, seat, actions, seeds, *, cutoff):
    """Force a candidate, then stop at terminal or (for selection) the next real learner choice."""
    template = np.frombuffer(raw_public,STATE)[0]
    nrep = len(seeds)
    particles = [sample(template,world_seed,False)[0][0] for world_seed,_,_ in seeds]
    reps = np.tile(np.arange(nrep),len(actions))
    batch = Batch(BACKEND,[board]*len(reps),[particles[r] for r in reps])
    chance = [random.Random(seeds[r][1]) for r in reps]
    first_actions = np.repeat(actions,nrep)
    values = np.full(len(reps),np.nan)
    terminal = np.zeros(len(reps),bool)
    for ply in range(20000):
        states = batch.snapshot()
        active = np.flatnonzero(np.isnan(values))
        winners = winner_rows(states[active])
        ended = active[winners>=0]
        values[ended] = (winners[winners>=0] == seat).astype(float)
        terminal[ended] = True
        live = active[winners<0]
        if not len(live):
            return values.reshape(-1,nrep),terminal.reshape(-1,nrep)
        if np.any(states["turns"][live]>=1000):
            raise RuntimeError("Nonterminal continuation exceeded turn limit")
        masks = batch.masks()
        ids = np.full(len(reps),-1,np.int32)
        if ply == 0:
            assert len(live)==len(reps) and np.all(states["actor"][live]==seat)
            ids[:] = first_actions
        else:
            counts = masks[live].sum(axis=1)
            assert np.all(counts>0)
            forced = live[counts==1]
            ids[forced] = masks[forced].argmax(axis=1)
            real = live[counts>1]
            learners = real[states["actor"][real]==seat]
            opponents = real[states["actor"][real]!=seat]
            if len(learners):
                logits,v = forward(batch,learners,np.full(len(learners),seat))
                if cutoff:
                    values[learners] = v
                else:
                    ids[learners] = np.where(masks[learners],logits,-np.inf).argmax(axis=1)
            if len(opponents):
                legal = [np.flatnonzero(masks[i]) for i in opponents]
                query_seeds = [step_seed(seeds[reps[i]][2],ply) for i in opponents]
                scores = ab_scores([board]*len(opponents),states[opponents],legal,query_seeds)
                for i,opts,score in zip(opponents,legal,scores,strict=True):
                    ids[i] = opts[np.argmax(score)]
        moving = np.flatnonzero(ids>=0)
        assert masks[moving,ids[moving]].all()
        outcomes = np.full(len(reps),-1,np.int32)
        for i in moving:
            outcomes[i] = live_outcome(states[i],board,ids[i],chance[i])
        batch.step(ids,outcomes)
    raise RuntimeError("Primitive action limit exceeded")


def select(board, raw_public, seat, search_seeds, heuristic_seed):
    # No source history, physical root, RNG state, or outcome seeds enter this interface.
    start = time.perf_counter_ns()
    state = np.frombuffer(raw_public,STATE)[0]
    assert int(state["actor"]) == seat
    batch = Batch(BACKEND,[board],[state])
    legal = np.flatnonzero(batch.masks()[0])
    assert len(legal)>1
    logits,_ = forward(batch,[0],[seat])
    ranked = legal[np.argsort(-logits[0,legal],kind="stable")][:4].tolist()
    actor = int(ranked[0])
    shared_ns = time.perf_counter_ns()-start
    start = time.perf_counter_ns()
    bvals, terminals = simulate(board,raw_public,seat,ranked,search_seeds,cutoff=True)
    means = bvals.mean(axis=1)
    b = int(ranked[means.argmax()])
    b_ns = time.perf_counter_ns()-start
    start = time.perf_counter_ns()
    hvals = ab_scores([board],[state],[ranked],[heuristic_seed])[0]
    c = min(a for a,v in zip(ranked,hvals,strict=True) if v==max(hvals))
    c_ns = time.perf_counter_ns()-start
    assert np.array_equal(batch.masks()[0].nonzero()[0],legal)
    return dict(legal=legal.tolist(),candidates=ranked,actor_logits=logits[0,ranked].tolist(),
                critic_samples=bvals.tolist(),critic_terminal=terminals.astype(int).tolist(),
                critic_means=means.tolist(),heuristic_scores=hvals.tolist(),
                choices={"A":actor,"B":b,"C":c},
                latency_ms={"A":shared_ns/1e6,"B":(shared_ns+b_ns)/1e6,"C":(shared_ns+c_ns)/1e6})


def replay(record):
    game = core.make_game(LAYOUTS[record["board"]],record["episode_seed"])
    board = board_array(game)
    batch = Batch(BACKEND,[board],[state_array(game)])
    for act,outcome in record["prefix"]:
        assert batch.masks()[0,act]
        batch.step([act],[outcome])
    actual = batch.snapshot()[0]
    assert sha(pack(actual)) == record["full_state_sha256"]
    assert sha(pack(public_state(actual,record["seat"]))) == record["public_sha256"]
    return board, actual


@torch.inference_mode()
def run_root(job, audit=False):
    board, public, record = source_root(job)
    before = sha(public)
    selected = select(board,public,job["seat"],job["critic"],job["heuristic"])
    distinct = list(dict.fromkeys(selected["choices"].values()))
    outcomes,terminated = simulate(board,public,job["seat"],distinct,job["evaluation"],cutoff=False)
    assert terminated.all() and np.isin(outcomes,[0.,1.]).all()
    assert all(a in selected["candidates"] for a in distinct)
    assert sha(public)==before==record["public_sha256"]
    if audit:
        replay_board, actual = replay(record)
        assert np.array_equal(board,replay_board)
        stable = base64.b64decode(record["public_state_b64"])
        assert stable==public
        # Sample two alternate physical worlds; neither changes the information-set input.
        for alternate in sample(actual,job["critic"][0][0],False)[0]:
            assert pack(public_state(alternate,job["seat"])) == stable
        # Re-order recommendations and replay one sample per action with the original independent keys.
        repeated,_ = simulate(board,stable,job["seat"],distinct[::-1],job["evaluation"][:1],cutoff=False)
        assert np.array_equal(repeated[::-1,0],outcomes[:,0])
    return dict(root=record,selection=selected,outcomes={str(a):v.astype(int).tolist()
               for a,v in zip(distinct,outcomes,strict=True)})
