"""Evaluate both fixed duel heads on Monte Carlo outcomes and real Qwen move pairs."""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import random
import sys

import numpy as np
import torch

from rl_research import value_mc as previous
from rl_research.catan_sft import heldout_300 as sft
from rl_research.catan_sft.heldout_300_report import board_for
from . import dense

OUT = dense.ASSETS / "value-mc"
WIN_KEY = str(previous.DUEL_ACTOR.relative_to(previous.RESULTS))
PAIR_REPEATS = 64


def initialize():
    global model, head, engine
    torch.set_num_threads(1)
    model, head, engine = dense.opponent(), dense.load_head(), dense.duel.Backend("cpu")
    previous.net, previous.simulator = model, engine


@torch.inference_mode()
def continuations(board, state, seat, chance_keys, first_moves=(None,)):
    """Evaluate each first move with paired hidden worlds, dice and theft streams."""
    reps = len(chance_keys)
    worlds = []
    for seed in chance_keys[::2]:
        worlds.extend(dense.sample(state, seed, False)[0])
    boards = [board] * (reps * len(first_moves))
    batch = dense.Batch(engine, boards, worlds * len(first_moves))
    keys = chance_keys * len(first_moves)
    dice = [random.Random(previous.four.seed(k, "dice")) for k in keys]
    theft = [random.Random(previous.four.seed(k, "theft")) for k in keys]
    returns = np.zeros(batch.n)
    for ply in range(20001):
        current = batch.snapshot()
        before = dense.scores(current)
        active = np.flatnonzero(before.max(axis=1) < 10)
        if not len(active):
            assert ((before >= 10).sum(axis=1) == 1).all()
            return (before[:, seat] >= 10).astype(int).reshape(-1, reps), returns.reshape(-1, reps)
        if (current["turns"][active] >= 1000).any() or ply == 20000:
            raise RuntimeError("Truncated MC continuation")
        who = current["actor"].copy()
        masks = batch.masks()
        if ply == 0 and first_moves != (None,):
            moves = np.repeat(first_moves, reps).astype(np.int32)
            assert masks[active, moves[active]].all()
        else:
            moves = dense.greedy(batch, model, active, current, masks)
        dense.advance(batch, active, moves, boards, dice, theft)
        after = dense.scores(batch.snapshot())
        returns += dense.reward(*dense.components(before[:, seat], after[:, seat], who, moves, seat))


@torch.inference_mode()
def state_row(arch):
    split, i, seat = arch["split"], arch["index"], arch["seat"]
    namespace = f"value-mc-20261127-duel-{split}"
    key = previous.four.seed(namespace, i)
    game = previous.core.Game([previous.core.Player(c) for c in previous.core.COLORS], seed=key)
    assert previous.core.fingerprint(game.state.board.map) == arch["board"]
    board = previous.layout.board_array(game)
    root = previous.duel_game(board, [previous.layout.state_array(game)], [key], seat,
                              (previous.PHASES.index(arch["phase"]), arch["threshold"]))
    state, obs = root
    z = model.body(torch.from_numpy(obs[None]))
    v_win, v_dense = model.value(z).sigmoid().item(), head(z).item()
    assert abs(v_win - arch["prediction"]) < 1e-5
    keys = [previous.four.seed(namespace, i, "mc", j) for j in range(previous.REPEATS)]
    win, ret = continuations(board, state, seat, keys)
    np.testing.assert_array_equal(win[0], np.asarray(arch["winners"]) == seat)
    return dict(split=split, index=i, board=arch["board"], phase=arch["phase"], seat=seat,
                v_win=v_win, v_dense=v_dense, wins=win[0].tolist(), returns=ret[0].tolist())


def public_phase(state):
    if state["prompt"] < 2:
        return "setup"
    points = int(max(state["vp"]))
    if points >= 6:
        return "late"
    if points >= 3:
        return "middle"
    return None


def selected_events(board, game, phases, seat):
    """One uniformly hashed learner decision per phase, independent of tool scores."""
    best = {}
    batch = dense.Batch(engine, [board.native], [board.initial])
    for i, event in enumerate(game["moves"]):
        s = batch.snapshot()[0]
        phase = public_phase(s)
        if event["source"] == "qwen" and phase in phases:
            assert s["actor"] == seat and len(event["menu"]) >= 2
            draw = previous.four.seed("heldout-qwen-1v1-rank-v1", board.sha, phase, seat, i)
            best[phase] = min((draw, i), best.get(phase, (2**64, -1)))
        batch.step([event["move"]], [event["chance"]])
    return {i: phase for phase, (_, i) in best.items()}


@torch.inference_mode()
def rank_board(job):
    row, phases = job
    panel, idx, seat = int(row["panel_seed"]), int(row["board"]), int(row["seat"])-1
    board = board_for(panel, idx)
    match = dense.duel.Match(board, engine, seat, "actor", player="qwen",
                             player_settings={"initial_settlements": "ppo"})
    game = dense.duel.read(sft.OUT / "qwen3/tuned" / str(panel) / match.name / (match.name + ".json"))
    assert game["identity"]["adapter_sha256"] == dense.PARENT_SHA
    assert game["identity"]["checkpoint_sha256"] == dense.duel.ACTOR_SHA
    assert game["identity"]["board_sha256"] == row["board_sha256"] == board.sha
    draws = selected_events(board, game, phases, seat)
    rows = []
    for i, event in enumerate(game["moves"]):
        legal = match.legal()
        if i in draws:
            phase = draws[i]
            menu = list(legal)
            assert menu == event["menu"] and event["source"] == "qwen"
            scores = model.policy(model.body(torch.from_numpy(match.batch.obs([0], [seat]))))[0].numpy()
            order = sorted(menu, key=lambda k: (-float(scores[k]), k))
            chosen = event["move"]
            alternative = chosen if chosen != order[0] else order[1]
            moves = [order[0], alternative]
            ids = [menu.index(m) for m in moves]
            win_one = dense.old.base.evaluate(match, model, menu, ids)
            win_one = [win_one[str(k)] for k in ids]
            win_plan = [dense.old.scenario(match, model, k, [], feedback=False)["estimated_value"] for k in ids]
            planner = dense.Planner(match, model, head)
            dense_scores = []
            for horizon in (1, 12):
                planner.simulate(ids, [], horizon)
                dense_scores.append([planner.cache[k, (), horizon]["expected_dense_return"] for k in ids])
            seeds = [previous.four.seed("independent-move-mc-v1", board.sha, seat, i, j) for j in range(PAIR_REPEATS)]
            wins, returns = continuations(board.native, match.state.copy(), seat, seeds, moves)
            rows.append(dict(board=board.sha, phase=phase, seat=seat, event=i, menu_size=len(menu),
                             moves=moves, alternative_source="qwen" if chosen != order[0] else "actor_runner_up",
                             win_one=win_one, win_plan=win_plan, dense_one=dense_scores[0], dense_plan=dense_scores[1],
                             wins=wins.tolist(), returns=returns.tolist()))
        actual = match.play(event["move"], event["source"], legal, {})
        assert actual["chance"] == event["chance"]
    assert match.outcome() == game["winner"]
    return rows


def state_jobs():
    with gzip.open(previous.OUT / "duel-roots.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if "winners" in r:
                yield {k: r[k] for k in ("split", "index", "board", "phase", "seat", "threshold", "winners")} | {
                    "prediction": r["duel"][WIN_KEY]}


def rank_jobs():
    fixtures = dense.duel.read(sft.OUT / "fixtures.json")
    boards = sorted({r["board_sha256"] for r in fixtures})
    assert len(boards) == 60 and len(fixtures) == 120
    for r in fixtures:
        j = boards.index(r["board_sha256"])
        phases = [p for i, p in enumerate(previous.PHASES) if (j+i) % 2 == int(r["seat"])-1]
        yield r, phases


def run(task, workers):
    jobs = list(state_jobs() if task == "states" else rank_jobs())
    func = state_row if task == "states" else rank_board
    rows = []
    # The legacy MC benchmark adds an archived checkout to sys.path. Spawn
    # must resolve this module in the current checkout before that snapshot.
    sys.path.insert(0, str(dense.duel.ROOT))
    with mp.get_context("spawn").Pool(workers, initializer=initialize) as pool:
        for n, result in enumerate(pool.imap_unordered(func, jobs, chunksize=1), 1):
            rows.extend([result] if task == "states" else result)
            if n % (30 if task == "states" else 8) == 0 or n == len(jobs):
                print(task, n, "/", len(jobs), flush=True)
    if task == "states":
        rows.sort(key=lambda v: (v["split"], v["index"]))
        assert len({r["board"] for r in rows}) == len(rows)
    else:
        rows.sort(key=lambda v: (v["board"], v["phase"]))
        assert len({(r["board"], r["phase"]) for r in rows}) == len(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (task + ".jsonl.gz")
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        for r in rows:
            print(json.dumps(r, separators=(",", ":"), allow_nan=False), file=f)
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("states", "moves"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0 for historical menus")
    run(args.task, args.workers)
