from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch

from rl_research.bc_dagger_stage1 import core, teacher


PARENT_SHA = "9027182ae2837b18be84d8c0d53f7b87d8c1ccbea37b29c8db71f36655e22e1a"
BOARD_SHA = "b2146cd6a679263a1663b7a0a892882d70a6dd377fdd4d74c9405b2091c7c869"
TEACHER_SHA = "bd4cfd1870099647836d521a0f43eea634faf79b7d6a4ec7890f2a70ee51156c"
DEFAULT_BOARDS = "rl_research/results/mac-bc-10000-20261116T220157Z/boards.json"
_worker = {}


def load_parent(path):
    raw = Path(path).read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    if hashlib.sha256(raw).hexdigest() != PARENT_SHA:
        raise ValueError("Unexpected BC parent export")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    core.validate_contract(state["contract"])
    if state["teacher_hash"] != TEACHER_SHA or teacher.TEACHER_HASH != TEACHER_SHA:
        raise ValueError("Opponent or engine differs from the audited reference")
    model = core.Model()
    model.load_state_dict(state["model"])
    return model.eval()


def load_boards(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != BOARD_SHA:
        raise ValueError("Unexpected board manifest")
    return {b["id"]: b for b in json.loads(raw)["boards"]}


def schedule(board_ids, seed, namespace, start, count):
    """Visit every board once per pass. Alternate each board's seat on successive passes."""
    entries, orders = [], {}
    for i in range(start, start + count):
        lap, slot = divmod(i, len(board_ids))
        if lap not in orders:
            rng = np.random.default_rng(core.stable_seed(seed, namespace, "order", lap))
            orders[lap] = rng.permutation(sorted(board_ids))
        board = int(orders[lap][slot])
        seat = (core.stable_seed(seed, namespace, "first-seat", board) + lap) % 2
        entries.append(dict(board_id=board, seat=seat,
                            episode_seed=core.stable_seed(seed, namespace, "game", i),
                            planning_seed=core.stable_seed(seed, namespace, "opponent", i)))
    return entries


def initialize(boards_path):
    torch.set_num_threads(1)
    if teacher.TEACHER_HASH != TEACHER_SHA:
        raise ValueError("Worker opponent identity mismatch")
    _worker.update(boards=load_boards(boards_path), model=core.Model().eval(), path=None)


def pool(workers, boards_path, backend="reference"):
    if backend == "native" and workers > 1:
        from rl_research.t4_backend.training import ParallelCollectors
        return ParallelCollectors(workers, boards_path)
    if backend in ("native", "cuda"):
        from rl_research.t4_backend.training import Collector
        return Collector("cpu" if backend == "native" else "cuda", boards_path)
    if backend != "reference":
        raise ValueError(f"Unknown rollout backend {backend}")
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=initialize, initargs=(str(boards_path),))


@torch.inference_mode()
def play(task):
    entry, actor_path, greedy, record = task
    model = _worker["model"]
    if actor_path != _worker["path"]:
        model.load_state_dict(torch.load(actor_path, map_location="cpu", weights_only=True))
        _worker["path"] = actor_path
    rng = np.random.default_rng(core.stable_seed(entry["episode_seed"], "learner-policy"))
    clock = time.perf_counter
    started = clock()
    times = Counter()
    t = clock()
    game = core.make_game(_worker["boards"][entry["board_id"]], entry["episode_seed"])
    learner = game.state.colors[entry["seat"]]
    times["emulator"] += clock() - t
    obs, masks, acts, old_lp, old_value, eval_probs = [], [], [], [], [], []
    actions = choices = queries = 0
    while True:
        t = clock()
        winner = game.winning_color()
        if winner is not None:
            times["emulator"] += clock() - t
            break
        if actions >= 20000 or game.state.num_turns >= 1000:
            raise RuntimeError("Nonterminal game exceeded campaign action/turn limit")
        mapping = core.legal_actions(game)
        ids = sorted(mapping)
        actor = game.state.current_color()
        times["emulator"] += clock() - t
        if len(ids) == 1:
            selected = ids[0]
        elif actor == learner:
            t = clock()
            x = core.encode(game, actor)
            times["encode"] += clock() - t
            t = clock()
            logits, value = model(torch.from_numpy(x)[None])
            times["forward"] += clock() - t
            t = clock()
            legal_lp = torch.log_softmax(logits[0, ids], dim=0)
            if not torch.isfinite(legal_lp).all():
                raise FloatingPointError("Nonfinite legal policy")
            if greedy:
                idx = int(torch.argmax(legal_lp))
            else:
                probs = legal_lp.double().exp().numpy()
                idx = int(rng.choice(len(ids), p=probs/probs.sum()))
            selected = ids[idx]
            choices += 1
            if record:
                mask = np.zeros(core.CONTRACT["actions"], dtype=np.bool_)
                mask[ids] = True
                obs.append(x)
                masks.append(mask)
                acts.append(selected)
                old_lp.append(float(legal_lp[idx]))
                old_value.append(float(2 * value.sigmoid().item() - 1))
            elif greedy:
                eval_probs.append(value.sigmoid().item())
            times["policy_other"] += clock() - t
        else:
            t = clock()
            result = teacher.score(game, core.stable_seed(entry["planning_seed"], actions),
                                   depth=2, deadline_seconds=30.0)
            if not result["complete"]:
                raise RuntimeError("Incomplete depth-two opponent query")
            queries += 1
            selected = result["selected"]
            times["alphabeta"] += clock() - t
        t = clock()
        game.execute(mapping[selected])
        actions += 1
        times["emulator"] += clock() - t
    rows = None
    if record:
        if not choices:
            raise ValueError("Terminal game contains no learner decisions")
        rows = (np.stack(obs), np.stack(masks), np.asarray(acts, np.int64),
                np.asarray(old_lp, np.float32), np.asarray(old_value, np.float32))
    calibration = None
    if eval_probs:
        p = np.clip(eval_probs, 1e-7, 1-1e-7)
        y = float(winner == learner)
        calibration = dict(n=len(p), squared=float(np.square(p-y).sum()),
                           log_loss=float(-(y*np.log(p) + (1-y)*np.log1p(-p)).sum()))
    return dict(entry=entry, win=winner == learner, actions=actions, choices=choices,
                queries=queries, seconds=clock()-started, times=dict(times), rows=rows,
                calibration=calibration)


def collect(executor, entries, actor_path, *, greedy=False, record=True):
    if hasattr(executor, "collect"):
        return executor.collect(entries, actor_path, greedy, record)
    started = time.perf_counter()
    tasks = [(e, str(actor_path), greedy, record) for e in entries]
    games = list(executor.map(play, tasks, chunksize=1))
    return games, time.perf_counter() - started


def summarize(games, wall):
    totals = Counter()
    if hasattr(games, "stage_seconds"):
        totals.update(games.stage_seconds)
        worker_seconds = getattr(games, "worker_seconds", wall)
    else:
        for game in games:
            totals.update(game["times"])
        worker_seconds = sum(g["seconds"] for g in games)
    choices = sum(g["choices"] for g in games)
    return dict(games=len(games), wins=sum(g["win"] for g in games), choices=choices,
                actions=sum(g["actions"] for g in games), opponent_queries=sum(g["queries"] for g in games),
                wall_seconds=wall, games_per_hour=3600*len(games)/wall, choices_per_second=choices/wall,
                worker_seconds=worker_seconds, worker_stage_seconds=dict(totals),
                worker_stage_fraction={k: v/worker_seconds for k, v in totals.items()})
