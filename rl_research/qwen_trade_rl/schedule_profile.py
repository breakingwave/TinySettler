"""Time both rollout schedules on identical frozen weights, roots and reward worlds."""

import multiprocessing as mp
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from .positions import RUN, game, rows, read, terminal_scores
from .sampling import Engine, key
from .scheduler import batch_rollout


def original(engine, cpu, batch, tree, step):
    # The pre-change worker limit, root-order waits and group scoring.
    def submit(work, row, i, ancestor=None, fork=None):
        return work.submit(
            engine.sample,
            row,
            game.seed("training", step, row[1]["prompt_hash"], i),
            ancestor,
            fork,
        )

    with ThreadPoolExecutor(12) as work:
        bases = [
            [submit(work, row, i) for i in range(2 if tree else 4)] for row in batch
        ]
        pending = []
        for row, jobs in zip(batch, bases, strict=True):
            group = [j.result() for j in jobs]
            if tree:
                forks = []
                for i, d in enumerate(group):
                    options = d.candidates()
                    forks.append(
                        submit(
                            work, row, i + 2, d, max(options)[1] if options else None
                        )
                    )
                group.extend(f.result() for f in forks)
            opts = {key(d.move): d.move for d in group}
            pending.append(
                (
                    row,
                    group,
                    cpu.submit(terminal_scores, row, opts, 16, "training", True),
                )
            )
        return [(r, g, *f.result()) for r, g, f in pending]


def run(arm, step=3, small_queue=False):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from .train import BASE, REV

    game.initialize()
    volume = Path("/weights") / RUN.name
    d = read(volume / "prepared-balanced.json")
    positions = rows(d, "train")[32 * step : 32 * (step + 1)]
    base = snapshot_download(BASE, revision=REV)
    engine = Engine(AutoTokenizer.from_pretrained(base), base)
    path = volume / "training" / arm / f"checkpoint-{step:05}"
    results = {}
    tree = arm == "tree"
    with ProcessPoolExecutor(
        8, mp_context=mp.get_context("spawn"), initializer=game.initialize
    ) as cpu:
        list(cpu.map(abs, range(16)))
        for version, schedule in enumerate(
            (
                ("original", "ready")
                if tree or (small_queue and step == 6)
                else ("ready", "original")
            ),
            1,
        ):
            # Distinct adapter IDs keep one pass from reusing the other's prefix cache.
            engine.use(path, version)
            engine.workflow_limit = 16 if small_queue else 48
            engine.cpu_slots = threading.BoundedSemaphore(
                12 if schedule == "original" or small_queue else 6
            )
            engine.sample(rows(d, "dev")[0], 100)
            engine.reset_batch_timing()
            begin = time.monotonic()
            rs = (
                original(engine, cpu, positions, tree, step)
                if schedule == "original"
                else batch_rollout(engine, cpu, positions, tree, step, 16, "training")
            )
            seconds = time.monotonic() - begin
            out = dict(
                seconds=seconds,
                **engine.batch_timing(),
                tokens=sum(
                    len(s["ids"])
                    for _, g, _, _ in rs
                    for leaf in g
                    for rnd in leaf.rounds
                    for s in rnd["segments"]
                ),
                worlds=sum(len(v) for _, _, w, _ in rs for v in w.values()),
                roots=[r[1]["prompt_hash"] for r, _, _, _ in rs],
                moves=[[key(x.move) for x in g] for _, g, _, _ in rs],
                scores=[w for _, _, w, _ in rs],
            )
            results[schedule] = out
            print(arm, schedule, seconds, out["tokens"], out["worlds"], flush=True)
    old, new = results["original"], results["ready"]
    assert old["roots"] == new["roots"] and len(old["roots"]) == 32
    agreed = sum(
        a == b
        for x, y in zip(old["moves"], new["moves"], strict=True)
        for a, b in zip(x, y, strict=True)
    )
    paired = 0
    for a, b in zip(old["scores"], new["scores"], strict=True):
        for k in a.keys() & b.keys():
            assert a[k] == b[k]
            paired += len(a[k])
    return dict(
        arm=arm,
        checkpoint=str(path),
        positions=32,
        matched_decisions=agreed,
        decisions=128,
        verified_common_outcomes=paired,
        speedup=old["seconds"] / new["seconds"],
        schedules=results,
    )
