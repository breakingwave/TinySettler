"""Time the native half of an already finished batch using its saved decisions."""

import gzip
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from .positions import RUN, game, read, rows, panel, restore, terminal_scores
from .sampling import key


def score(job):
    row, leaves, original = job
    choices = {key(d["move"]): d["move"] for d in leaves}
    t = time.monotonic()
    scores = terminal_scores(row, choices, 16, "training")
    assert scores == original
    return time.monotonic() - t, sum(map(len, scores.values()))


def tools(job):
    row, d = job
    t = time.monotonic()
    m, menu = restore(row)
    evaluator, _ = panel.decision_tools(m, menu)
    ready = time.monotonic()
    elapsed = {}
    for call in (d["move"] or {}).get("tools", []):
        start = time.monotonic()
        if isinstance(call["arguments"], dict):
            evaluator.call(call["name"], call["arguments"])
        elapsed.setdefault(call["name"], []).append(time.monotonic() - start)
    return ready - t, elapsed


def run():
    from statistics import median

    volume = Path("/weights") / RUN.name
    data = read(volume / "prepared-balanced.json")
    positions = {r["prompt_hash"]: (b, r) for b, r in rows(data, "train")}
    print("Loading native policies", flush=True)
    game.initialize()
    result = {}
    with (
        ProcessPoolExecutor(
            8, mp_context=mp.get_context("spawn"), initializer=game.initialize
        ) as pool,
        ThreadPoolExecutor(12) as threads,
    ):
        # Warm the native worker pool before timing to match steady-state training.
        print("Warming native process pool", flush=True)
        list(pool.map(abs, range(16)))
        print("Native process pool ready", flush=True)
        for arm in ("flat", "tree"):
            with gzip.open(
                volume / "training" / arm / "batch-00001.json.gz", "rt"
            ) as f:
                trace = json.load(f)[::4]
                print(arm, "loaded", len(trace), "sampled roots", flush=True)
            jobs = [
                (
                    positions[t["root"]["prompt_hash"]],
                    [{"move": d["move"]} for d in t["leaves"]],
                    t["scores"],
                )
                for t in trace
            ]
            begin = time.monotonic()
            scores = list(pool.map(score, jobs))
            scorewall = time.monotonic() - begin
            print(arm, "scored terminal worlds", scorewall, flush=True)
            begin = time.monotonic()
            samples = list(
                threads.map(tools, [(r, d) for r, leaves, _ in jobs for d in leaves])
            )
            toolwall = time.monotonic() - begin
            print(arm, "replayed tools", toolwall, flush=True)
            by = {}
            for replay, ts in samples:
                for name, ds in ts.items():
                    by.setdefault(name, []).extend(ds)
            result[arm] = dict(
                roots=len(jobs),
                decisions=len(samples),
                score_replay_wall_seconds=scorewall,
                terminal_simulations=sum(v for _, v in scores),
                native_score_root_median_seconds=median(t for t, v in scores),
                sum_score_worker_seconds=sum(t for t, v in scores),
                tools_and_root_restore_wall_seconds=toolwall,
                sum_restore_thread_seconds=sum(v for v, ts in samples),
                tools={
                    k: dict(
                        calls=len(v),
                        sum_thread_seconds=sum(v),
                        median_seconds=median(v),
                    )
                    for k, v in by.items()
                },
            )
    return result
