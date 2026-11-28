"""Matched, independent monitoring panel with a predeclared stage transition rule."""

from .common import OUT, atomic, read, sha, save_model, log
from .game import seed
import numpy as np

DIR = OUT / "monitor"
SPLIT = "plateau-monitor-v1"


def protocol():
    DIR.mkdir(exist_ok=True)
    locked = dict(
        split=SPLIT,
        boards=1000,
        seats=4,
        repetitions=2,
        games=8000,
        depths=[2, 3],
        interval_minutes=20,
        window_intervals=2,
        minimum_gain=0.01,
        upper_quantile=0.95,
        bootstrap_resamples=5000,
        bootstrap_seed=44001,
        first_new_ppo_minute=100,
        decision="two consecutive paired board-bootstrap one-sided upper bounds below 0.01",
        seed_assignment="rep=(board_index+depth-2)%2, episode keyed by split, board, seat and rep",
        stage_limits_minutes=dict(ppo=240, self=120),
    )
    path = DIR / "protocol.json"
    if path.exists():
        assert read(path) == locked
    else:
        atomic(path, locked)


def evaluate(fleet, meta):
    stage = meta["stage"]
    minute = meta["minute"]
    receipt = DIR / f"{stage}-{minute:03d}.score.json"
    if receipt.exists():
        row = read(receipt)
        assert row["sha256"] == meta["sha256"]
        return row
    cache = DIR / "outcomes" / meta["sha256"]
    cache.mkdir(parents=True, exist_ok=True)
    assert sha(meta["path"]) == meta["sha256"]
    boards = []
    rates = []
    truncated = 0
    fingerprints = []
    seeds = set()
    for start in range(0, 1000, 25):
        block = cache / f"{start:04d}.json"
        jobs = [
            (SPLIT, i, s, d, "eval", meta["path"], (i + d - 2) % 2)
            for i in range(start, start + 25)
            for s in range(4)
            for d in (2, 3)
        ]
        if not block.exists():
            rows = fleet.run(jobs)
            for r in rows:
                r.pop("views")
            atomic(block, rows)
        rows = read(block)
        assert len(rows) == len(jobs)
        for r, (_, i, s, d, _, _, rep) in zip(rows, jobs, strict=True):
            assert (
                r["split"],
                r["index"],
                r["seat"],
                r["depth"],
                r["episode_seed"],
            ) == (SPLIT, i, s, d, seed("4p", SPLIT, i, s, rep))
            seeds.add(r["episode_seed"])
        win = np.array([r["winner"] == r["seat"] for r in rows]).reshape(25, 4, 2)
        for i in range(25):
            fps = {r["fingerprint"] for r in rows[8 * i : 8 * i + 8]}
            assert len(fps) == 1
            fingerprints.append(fps.pop())
        boards.extend(win.mean(axis=(1, 2)).tolist())
        rates.append(win.sum(axis=(0, 1)))
        truncated += sum(r["winner"] < 0 for r in rows)
        if start % 250 == 0:
            log(
                "monitoring",
                policy=stage,
                minute=minute,
                completed_games=(start + 25) * 8,
            )
    assert len(set(fingerprints)) == 1000 and len(seeds) == 8000
    identity = DIR / "layouts.json"
    if identity.exists():
        assert read(identity) == fingerprints
    else:
        atomic(identity, fingerprints)
    totals = np.sum(rates, axis=0)
    row = dict(
        **meta,
        win=float(np.mean(boards)),
        board_rates=boards,
        d2=totals[0].item() / 4000,
        d3=totals[1].item() / 4000,
        truncated=truncated,
        games=8000,
    )
    atomic(receipt, row)
    log(
        "monitor-score",
        stage_name=stage,
        minute=minute,
        win=row["win"],
        d2=row["d2"],
        d3=row["d3"],
    )
    return row


def scores(stage):
    return sorted(
        (read(p) for p in DIR.glob(f"{stage}-*.score.json")), key=lambda r: r["minute"]
    )


def decision(rows):
    recent = rows[-3:]
    if len(recent) < 3 or np.any(np.diff([r["minute"] for r in recent]) != 20):
        return dict(flat=False, upper95=[])
    samples = np.random.default_rng(44001).integers(1000, size=(5000, 1000))
    limits = []
    for a, b in zip(recent[:-1], recent[1:]):
        gain = np.subtract(b["board_rates"], a["board_rates"])
        limits.append(float(np.quantile(gain[samples].mean(1), 0.95)))
    return dict(flat=all(v < 0.01 for v in limits), upper95=limits)


def snapshot(fleet, stage, minute, model, st):
    meta = DIR / f"{stage}-{minute:03d}.meta.json"
    if not meta.exists():
        path = save_model(model, f"monitor/{stage}-{minute:03d}.pt")
        atomic(
            meta,
            dict(
                stage=stage,
                minute=minute,
                seconds=st["seconds"],
                transitions=st["transitions"],
                path=path,
                sha256=sha(path),
            ),
        )
    evaluate(fleet, read(meta))
