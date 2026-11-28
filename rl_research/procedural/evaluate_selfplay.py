"""Compare the fixed one-hour endpoint with its frozen parent on matched, reserved boards."""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

from protocol import atomic, digest, entry, read, sha, writer
from selfplay_games import roll
from games import initialize, native, torch
from panels import read_rows, write_rows
from evaluate_checkpoints import collect_model
from metrics import boot_matrix
import numpy as np


def head_block(job):
    entries, endpoint, parent = job
    _, _, games = roll((entries, endpoint, parent))
    rows = []
    for e, (idx, winner, _) in zip(entries, games, strict=True):
        assert e["index"] == idx
        rows.append(
            dict(
                entry=e, winner=winner, failed=winner < 0, win=int(winner == e["seat"])
            )
        )
    return rows


def head_to_head(folder, pool, entries, endpoint, parent):
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{i // 2:05d}.jsonl.gz" for i in range(0, len(entries), 200)]
    missing = [i * 200 for i, path in enumerate(paths) if not path.exists()]
    jobs = (
        (entries[j : j + 10], endpoint, parent)
        for i in missing
        for j in range(i, i + 200, 10)
    )
    results = pool.imap(head_block, jobs, chunksize=1)
    for i in missing:
        rows = [r for _ in range(20) for r in next(results)]
        assert [r["entry"] for r in rows] == entries[i : i + 200]
        write_rows(paths[i // 200], rows)
    completed = [r for path in paths for r in read_rows(path)]
    assert [r["entry"] for r in completed] == entries
    return completed


def board_statistics(columns, names):
    per_board = np.asarray(columns, dtype=np.float64).mean(axis=1)
    bounds = np.quantile(boot_matrix(per_board), [0.025, 0.975], axis=0).T
    return {
        name: dict(mean=float(value), ci95=ci.tolist())
        for name, value, ci in zip(names, per_board.mean(axis=0), bounds, strict=True)
    }


def compare(start, end, beta):
    columns = []
    for k in range(0, len(end), 2):
        board = []
        for j in (k, k + 1):
            a, b = start[j], end[j]
            assert a["entry"] == b["entry"] and a["entry"]["seat"] == j % 2
            if a["failed"] or b["failed"]:
                continue
            for r in (a, b):
                assert r["actual_depth"] == r["requested_depth"] == r["entry"]["depth"]
                assert r["win"] == int(r["winner"] == r["entry"]["seat"])
            pa, pb = a["win"] - beta * a["luck"], b["win"] - beta * b["luck"]
            board.append([a["win"], b["win"], b["win"] - a["win"], pa, pb, pb - pa])
        if len(board) == 2:
            columns.append(board)
    names = [
        "parent",
        "endpoint",
        "paired_gain",
        "parent_adjusted",
        "endpoint_adjusted",
        "paired_gain_adjusted",
    ]
    return dict(
        complete_boards=len(columns),
        attempts_per_policy=len(end),
        parent_failed=sum(r["failed"] for r in start),
        endpoint_failed=sum(r["failed"] for r in end),
        locked_luck_coefficient=beta,
        estimates=board_statistics(columns, names),
    )


def evaluate(out):
    lock = writer(out / "evaluation.lock")
    setting, done = (read(out / f) for f in ("settings.json", "training-complete.json"))
    boards = read(out / "holdout.json")
    parent = (setting["parent"], setting["parent_version"])
    endpoint = (done["checkpoint"], done["iteration"])
    assert sha(parent[0]) == setting["parent_sha256"]
    assert sha(endpoint[0]) == done["sha256"]
    identity = torch.load(endpoint[0], map_location="cpu", weights_only=True)
    assert (
        identity["parent"] == setting["parent_sha256"]
        and identity["kind"] == "selfplay"
    )
    assert len({b["fingerprint"] for b in boards}) == len(boards) == 5000
    assert [b["index"] for b in boards] == list(range(5000))
    source = Path(parent[0]).parent
    luck = read(source / "luck-lock.json")["depths"]
    workers = max(1, int(setting["logical_cpus"] * setting["cpu_fraction"]))
    plan = dict(
        parent_sha256=setting["parent_sha256"],
        endpoint_sha256=done["sha256"],
        holdout_sha256=digest(boards),
        workers=workers,
        seats=[0, 1],
        paired_boards=len(boards),
        opponents={d: native.opponent(d) for d in (2, 3)},
        luck_lock_sha256=sha(source / "luck-lock.json"),
    )
    plan_file = out / "evaluation-plan.json"
    if plan_file.exists():
        assert read(plan_file) == {
            **plan,
            "opponents": {str(k): v for k, v in plan["opponents"].items()},
        }
    else:
        atomic(plan_file, plan)
    start = time.monotonic()
    stats = {}
    with mp.get_context("spawn").Pool(workers, initializer=initialize) as pool:
        for depth in (2, 3):
            es = [entry(b, s, depth) for b in boards for s in (0, 1)]
            rows = []
            for name, (file, version) in (("parent", parent), ("endpoint", endpoint)):
                rows.append(
                    collect_model(
                        pool, out / "evaluation" / name / f"d{depth}", es, file, version
                    )
                )
                print(f"Finished {name} against depth {depth}.", flush=True)
            stats[str(depth)] = compare(*rows, luck[str(depth)]["beta"])
            atomic(out / "evaluation-progress.json", stats)
        es = [entry(b, s, 0) for b in boards for s in (0, 1)]
        duel = head_to_head(out / "evaluation" / "duel", pool, es, endpoint, parent)
        paired = [
            [[r["win"]] for r in duel[i : i + 2]]
            for i in range(0, len(es), 2)
            if all(not r["failed"] for r in duel[i : i + 2])
        ]
        stats["head_to_head"] = dict(
            complete_boards=len(paired),
            attempts=len(duel),
            failed=sum(r["failed"] for r in duel),
            estimates=board_statistics(paired, ["endpoint"]),
        )
    atomic(
        out / "evaluation.json",
        dict(
            results=stats,
            elapsed_seconds=time.monotonic() - start,
            total_games=5 * len(boards) * 2,
            plan_sha256=sha(plan_file),
        ),
    )
    lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    evaluate(parser.parse_args().out.resolve())
