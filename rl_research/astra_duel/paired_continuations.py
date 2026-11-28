"""Terminal PPO continuations from both actions at saved Astra Max disagreement positions."""

import random

import numpy as np
import torch

from . import run as duel
from rl_research.t4_backend.backend import Batch
from rl_research.t4_backend.rollout import live_outcome


def roots(models, boards, engine):
    path = duel.OUT
    comparisons = duel.read(path / "ppo-decision-comparison.json")["rows"]
    by_root = {(r["board"], r["seat"], r["row"]): r for r in comparisons}
    settings = duel.read(path / "manifest.json")["player_settings"]
    out = []
    for b in boards:
        for seat in (0, 1):
            game = duel.Match(
                b, engine, seat, "actor", player="astra", player_settings=settings
            )
            record = duel.read(path / (game.name + ".json"))
            for i, row in enumerate(record["moves"]):
                legal = game.legal()
                if row["source"] == "astra":
                    choice, _ = game.opponent(models, legal)
                    r = by_root[b.id, seat, i]
                    assert r["action"] == row["move"] and r["actor"] == choice
                    if choice != row["move"]:
                        out.append(
                            (
                                r,
                                b.native,
                                game.state.copy(),
                                game.dice.getstate(),
                                game.theft.getstate(),
                            )
                        )
                detail = {
                    k: v
                    for k, v in row.items()
                    if k not in ("menu", "source", "seat", "chance", "turn", "move")
                }
                assert game.play(row["move"], row["source"], legal, detail) == row
            assert game.record() == record
    return out


def rng_for(state, seed):
    if seed is not None:
        return random.Random(seed)
    rng = random.Random(0)
    rng.setstate(state)
    return rng


@torch.inference_mode()
def play(jobs, engine, model, *, seed_namespace="astra-ppo-paired-v1"):
    boards, states, moves, dice, theft, seats = [], [], [], [], [], []
    for (r, board, state, dice_state, theft_state), rep in jobs:
        key = f"{seed_namespace}/{r['board']}/{r['seat']}/{r['row']}/{rep}"
        for move in (r["action"], r["actor"]):
            boards.append(board)
            states.append(state)
            moves.append(move)
            seats.append(r["seat"])
            dice.append(rng_for(dice_state, None if rep == -1 else key + "/dice"))
            theft.append(rng_for(theft_state, None if rep == -1 else key + "/theft"))
    batch = Batch(engine, boards, states)
    for ply in range(20001):
        state = batch.snapshot()
        scores = state["vp"] + state["dev"][:, :, 4]
        active = np.flatnonzero(scores.max(axis=1) < 10)
        if not len(active):
            win = scores.argmax(axis=1) == seats
            return win.reshape(-1, 2).astype(int).tolist()
        if (state["turns"][active] >= 1000).any() or ply == 20000:
            raise RuntimeError("Continuation exceeded the verified game limit")
        mask = batch.masks()
        actions = np.full(batch.n, -1, np.int32)
        if ply == 0:
            actions[:] = moves
        else:
            actions[active] = mask[active].argmax(axis=1)
            ix = active[mask[active].sum(axis=1) > 1]
            if len(ix):
                obs = batch.obs(ix, state["actor"][ix])
                logits, _ = model(torch.from_numpy(obs))
                actions[ix] = np.where(mask[ix], logits.numpy(), -np.inf).argmax(axis=1)
        assert mask[active, actions[active]].all()
        outcome = np.full(batch.n, -1, np.int32)
        chance = active[
            (actions[active] == 331)
            | (actions[active] == 180)
            | ((actions[active] >= 247) & (actions[active] < 304))
        ]
        for j in chance:
            outcome[j] = live_outcome(
                state[j],
                boards[j],
                actions[j],
                dice[j] if actions[j] == 331 else theft[j],
            )
        batch.step(actions, outcome)


def run():
    torch.set_num_threads(2)
    models, boards, _ = duel.actor_and_boards()
    engine = duel.Backend("cpu")
    positions = roots(models, boards, engine)
    out = duel.OUT / "paired-continuations"
    out.mkdir(exist_ok=True)
    for rep0 in [-1, *range(0, 512, 16)]:
        dest = out / f"rep-{rep0}.json"
        if dest.exists():
            continue
        reps = [-1] if rep0 == -1 else range(rep0, rep0 + 16)
        jobs = [(p, i) for p in positions for i in reps]
        data = []
        for start in range(0, len(jobs), 256):
            part = jobs[start : start + 256]
            wins = play(part, engine, models[0])
            for (p, i), w in zip(part, wins, strict=True):
                r = p[0]
                data.append([r["board"], r["seat"], r["row"], i, *w])
        duel.save(dest, data)
        print(dest.name, len(data), flush=True)


if __name__ == "__main__":
    run()
