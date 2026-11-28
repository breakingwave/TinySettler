"""Fit a frozen 1v1 dense value head and export the small offline game manifest."""
import json
import os
import random

import numpy as np
import torch

from rl_research.catan_sft.duel_ppo_preflight import PILOT_PANELS, PARENT_SHA
from rl_research.catan_sft.heldout_300 import RELEASE
from rl_research.procedural.protocol import digest
from . import dense as d


@torch.inference_mode()
def examples(boards, model, engine):
    """Sample both seats before real moves. Each label is the realized future return."""
    features, labels = [], []
    for start in range(0, len(boards), 32):
        group = boards[start:start + 32]
        native = [b.native for b in group]
        batch = d.Batch(engine, native, [b.initial for b in group])
        dice = [random.Random(d.duel.core.stable_seed(b.seed, "duel-dice-v1")) for b in group]
        theft = [random.Random(d.duel.core.stable_seed(b.seed, "duel-theft-v1")) for b in group]
        cum = np.zeros((len(group), 2))
        snapshots = []
        for ply in range(20001):
            s = batch.snapshot()
            before = d.scores(s)
            active = np.flatnonzero(before.max(axis=1) < 10)
            if not len(active):
                break
            if ply == 20000 or (s["turns"][active] >= 1000).any():
                raise ValueError("Truncated dense-head training game")
            ids = active[(active + ply) % 8 == 0]
            if len(ids):
                row = np.repeat(ids, 2)
                seats = np.tile([0, 1], len(ids))
                features.append(model.body(torch.from_numpy(batch.obs(row, seats))).numpy())
                snapshots.append((row, seats, cum[row, seats]))
            actor = s["actor"].copy()
            moves = d.greedy(batch, model, active, s, batch.masks())
            d.advance(batch, active, moves, native, dice, theft)
            after = d.scores(batch.snapshot())
            cum += d.reward(*d.components(before, after, actor[:, None], moves[:, None], np.arange(2)))
        labels.extend(cum[row, seats] - prefix for row, seats, prefix in snapshots)
    return np.concatenate(features), np.concatenate(labels)


def main():
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Run with PYTHONHASHSEED=0")
    torch.set_num_threads(1)
    out = d.ASSETS
    out.mkdir(exist_ok=True)
    parent = d.sha(d.PARENT / "adapter_model.safetensors")
    assert parent == PARENT_SHA
    audit = d.duel.read(d.duel.RESULTS / "qwen3-duel-ppo-preflight-20261127.json")
    known = set(d.duel.read(RELEASE / "splits.json"))
    panels = {}
    for split, (seed, size) in PILOT_PANELS.items():
        _, boards, entries = d.duel.actor_and_boards(seed, size)
        assert digest(entries) == audit["proposed_panels"][split]["entries_sha256"]
        keys = {b.sha for b in boards}
        assert keys.isdisjoint(known) and len(keys) == size
        known.update(keys)
        panels[split] = dict(seed=seed, boards=entries)
    rules = d.duel.rules_text()
    assert d.duel.digest(rules) == audit["rules_sha256"]
    engine, model = d.duel.Backend("cpu"), d.opponent()
    datasets, splits = [], {}
    for split, seed, size in (("fit", 2026112751, 256), ("check", 2026112752, 64)):
        _, boards, entries = d.duel.actor_and_boards(seed, size)
        keys = {b.sha for b in boards}
        assert keys.isdisjoint(known) and len(keys) == size
        known.update(keys)
        x, y = examples(boards, model, engine)
        datasets.append((x, y))
        splits[split] = dict(boards=size, seed=seed, rows=len(y), manifest_digest=digest(entries))
    (x, y), (test, target) = datasets
    mean_x, mean_y = x.mean(axis=0, dtype=np.float64), y.mean()
    centered = x - mean_x
    ridge = 32.0
    w = np.linalg.solve(centered.T @ centered + ridge * np.eye(x.shape[1]), centered.T @ (y - mean_y))
    bias = mean_y - mean_x @ w
    tmp = out / "dense-head.tmp"
    torch.save(dict(weight=torch.tensor(w[None], dtype=torch.float32), bias=torch.tensor([bias], dtype=torch.float32)), tmp)
    tmp.replace(out / "dense-head.pt")
    predicted = test @ w + bias
    report = dict(reward=d.REWARD_ID, opponent=d.duel.ACTOR_SHA, weights=d.sha(out / "dense-head.pt"),
                  splits=splits, ridge=ridge, target="realized remaining reward under greedy 1900 vs 1900",
                  rmse=float(np.mean((predicted - target) ** 2) ** .5),
                  constant_rmse=float(np.mean((mean_y - target) ** 2) ** .5),
                  correlation=float(np.corrcoef(target, predicted)[0, 1]))
    d.duel.save(out / "dense-head.json", report)
    d.duel.save(out / "setup.json", dict(parent=parent, rules=rules, panels=panels, reward=d.REWARD_ID,
                                         dense_head=report["weights"], native=audit["native_source_sha256"]))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
