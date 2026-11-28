"""Two-seat native rollouts for procedural PPO. Both seats use the same snapshot during training."""

from protocol import PREFIX

PREFIX.update({"sp-train": 0x6301, "sp-eval": 0x6302, "sp-pilot": 0x6303})

import os
import random
import time
import numpy as np
import torch
from games import (
    b,
    backend,
    board_array,
    fresh,
    live_outcome,
    model_at,
    native,
    optimization,
    state_array,
)


@torch.inference_mode()
def roll(job):
    entries, actor, opponent = job
    model = model_at(*actor)
    training = opponent is None
    other = None if training else model_at(*opponent)
    boards, states, dice, theft, rngs = [], [], [], [], []
    for e in entries:
        game = fresh(e)
        boards.append(board_array(game))
        states.append(state_array(game))
        dice.append(random.Random(e["dice_seed"]))
        theft.append(random.Random(e["theft_seed"]))
        rngs.append(np.random.default_rng(e["policy_seed"]))
    batch = backend.Batch(native.base, boards, states)
    n = len(entries)
    records = [[[], []] for _ in entries]
    seats = np.array([e["seat"] for e in entries])
    failed = np.zeros(n, bool)
    for ply in range(20001):
        s = batch.snapshot()
        winners = b.winner_rows(s)
        failed |= (winners < 0) & ((s["turns"] >= 1000) | (ply == 20000))
        active = np.flatnonzero((winners < 0) & ~failed)
        if not len(active):
            break
        mask = batch.masks()
        forced = mask.sum(1) == 1
        actions = np.full(n, -1, np.int32)
        fixed = active[forced[active]]
        actions[fixed] = mask[fixed].argmax(1)
        choice = active[~forced[active]]
        groups = (
            [(choice, model)]
            if training
            else [
                (choice[s["actor"][choice] == seats[choice]], model),
                (choice[s["actor"][choice] != seats[choice]], other),
            ]
        )
        for ks, net in groups:
            if not len(ks):
                continue
            players = s["actor"][ks]
            xs = batch.obs(ks, players)
            logits, values = net(torch.from_numpy(xs))
            masked = optimization.distribution(logits, torch.from_numpy(mask[ks]))
            if training:
                lp = masked.numpy()
                probs = lp.astype(np.float64)
                np.exp(probs, out=probs)
                cdf = np.cumsum(probs, axis=1)
                # An independent random stream belongs to each physical game.
                draws = np.array([rngs[k].random() for k in ks]) * cdf[:, -1]
                selected = (cdf <= draws[:, None]).sum(1)
                v = values.sigmoid().numpy()
                for j, k in enumerate(ks):
                    a = int(selected[j])
                    p = int(players[j])
                    records[k][p].append(
                        (xs[j], mask[k], a, lp[j, a], np.float32(2 * v[j] - 1))
                    )
            else:
                selected = masked.argmax(-1).numpy()
            actions[ks] = selected
        assert mask[active, actions[active]].all()
        outcomes = np.full(n, -1, np.int32)
        for k in active:
            a = actions[k]
            outcomes[k] = live_outcome(
                s[k], boards[k], a, dice[k] if a == 331 else theft[k]
            )
        batch.step(actions, outcomes)
    result = []
    for i, e in enumerate(entries):
        if failed[i]:
            result.append((e["index"], -1, []))
            continue
        winner = int(winners[i])
        views = []
        if training:
            for p in (0, 1):
                assert records[i][p]
                cols = tuple(
                    np.stack(values) for values in zip(*records[i][p], strict=True)
                )
                views.append(dict(entry=e, win=int(winner == p), rows=cols))
        result.append((e["index"], winner, views))
    return os.getpid(), time.process_time(), result
