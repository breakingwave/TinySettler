"""Replay all PPO monitoring checkpoints on the original, paired 10k-game final panels."""
import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

from protocol import ROOT, CONTROL, atomic, digest, entry, read, sha, writer
from games import initialize, native, play
from panels import read_rows, write_rows
from final import strength


def original_games(run, selection, layouts, results):
    """Read the archived arm outcomes and verify every board, seat and exogenous stream."""
    archive = run / "per-game.jsonl.gz"
    assert sha(archive) == results["time"]["per_game_sha256"]
    hashes = {arm: selection[arm]["sha256"] for arm in ("bc", "ppo")}
    hashes["9962"] = selection["control"]["sha256"]
    expected = {d: [entry(board, seat, d) for board in layouts for seat in (0, 1)] for d in (2, 3)}
    arms = {d: {arm: [None] * len(expected[d]) for arm in hashes} for d in expected}
    with gzip.open(archive, "rt") as source:
        for line in source:
            row = json.loads(line)
            e = row["entry"]
            arm, depth = row["arm"], e["depth"]
            i = 2 * e["index"] + e["seat"]
            assert row["model_sha256"] == hashes[arm] and row["actual_depth"] == depth
            assert e == expected[depth][i] and arms[depth][arm][i] is None
            row["entry"] = expected[depth][i]
            arms[depth][arm][i] = row
    assert all(all(rows) for by_arm in arms.values() for rows in by_arm.values())
    return expected, arms


def collect_model(pool, directory, records, file, version):
    """Persist complete blocks while preserving the original ten-game inference batches."""
    directory.mkdir(parents=True, exist_ok=True)
    block_size = 200
    paths = [directory / f"{i // 2:05d}.jsonl.gz" for i in range(0, len(records), block_size)]
    missing = [j * block_size for j, path in enumerate(paths) if not path.exists()]
    jobs = (("eval", records[start:start+10], str(file), version)
            for offset in missing for start in range(offset, offset+block_size, 10))
    groups = pool.imap(play, jobs, chunksize=1)
    for offset in missing:
        block = [r for _ in range(block_size // 10) for r in next(groups)]
        assert [r["entry"] for r in block] == records[offset:offset+block_size]
        write_rows(paths[offset // block_size], block)
    rows = [r for path in paths for r in read_rows(path)]
    assert [r["entry"] for r in rows] == records
    return rows


def calculate(run, workers):
    output = run / "checkpoint-evaluation-10k"
    output.mkdir(exist_ok=True)
    lock = writer(output / "writer.lock")
    coverage = read(run / "coverage-lock.json")
    selection = read(run / "selection.json")
    previous = read(run / "results.json")
    luck = read(run / "luck-lock.json")["depths"]
    layouts = read(run / "final-layouts.json")
    assert digest(layouts) == coverage["splits"]["final"]["manifest_sha256"]
    assert len(layouts) == len({r["fingerprint"] for r in layouts}) == 5000
    assert [r["index"] for r in layouts] == list(range(5000))
    assert sha(run / "coverage-lock.json") == selection["lock_sha256"]
    assert sha(run / "luck-lock.json") == selection["luck_lock_sha256"]
    for path, hash_ in read(run / "source-hashes.json")["files"].items():
        assert sha(ROOT / path) == hash_, f"Original implementation changed: {path}"
    assert hashlib.sha256(native.SOURCE.encode()).hexdigest() == read(run / "source-hashes.json")["compiled_search_sha256"]
    assert sha(CONTROL) == selection["control"]["sha256"]
    for arm in ("bc","ppo"):
        assert sha(run / selection[arm]["file"]) == selection[arm]["sha256"]
    models = [dict(version=m["version"], file=m["file"], transitions=m["decisions"], sha256=sha(run/m["file"]))
              for m in selection["ppo"]["all_monitors"]]
    assert all(a["transitions"] < b["transitions"] for a,b in zip(models, models[1:]))
    plan = dict(source=str(run), final_layout_hash=digest(layouts), selection_hash=sha(run/"selection.json"),
                source_hash=sha(run/"source-hashes.json"), baseline_records_hash=previous["time"]["per_game_sha256"],
                checkpoints=models, originally_selected=selection["ppo"]["version"], depths=[2,3],
                games_per_model_per_depth=10000, workers=workers, luck_coefficients=luck)
    lock_path = output/"plan.json"
    if lock_path.exists():
        assert read(lock_path) == plan
    else:
        atomic(lock_path,plan)
    entries, archived = original_games(run, selection, layouts, previous)
    summaries = []
    start = time.monotonic()
    panels_done = 0
    with mp.get_context("spawn").Pool(workers, initializer=initialize) as pool:
        for model in models:
            for depth in (2,3):
                version = model["version"]
                reuse = version == selection["ppo"]["version"]
                if reuse:
                    assert model["sha256"] == selection["ppo"]["sha256"]
                    rows = archived[depth]["ppo"]
                else:
                    rows = collect_model(pool, output/"games"/f"ppo-{version:06d}"/f"d{depth}",
                                         entries[depth], run/model["file"], version)
                assert all(r["actual_depth"] == r["requested_depth"] == depth for r in rows)
                assert all(r["failed"] or r["win"] == int(r["winner"] == r["entry"]["seat"]) for r in rows)
                data = dict(archived[depth], ppo=rows)
                stats = strength(data, luck[str(depth)]["beta"], len(layouts))
                if reuse:
                    assert stats == previous["strength"][str(depth)]
                record = dict(checkpoint=version, transitions=model["transitions"], depth=depth,
                              sha256=model["sha256"], archived=reuse, native_wins=sum(r.get("win",0) for r in rows), **stats)
                summaries.append(record)
                panels_done += 1
                atomic(output/"progress.json", dict(panels=panels_done, total=2*len(models),
                       checkpoint=version, depth=depth, elapsed_seconds=time.monotonic()-start))
                print(f"Completed {panels_done}/{2*len(models)} panels: iteration {version}, depth {depth}.",flush=True)
    atomic(output/"statistics.json", summaries)
    table = []
    for row in summaries:
        item = dict(checkpoint=row["checkpoint"], training_transitions=row["transitions"],
                    opponent_depth=row["depth"], checkpoint_sha256=row["sha256"],
                    games=row["arms"]["ppo"]["attempted"], failed=row["arms"]["ppo"]["failed"],
                    matched_boards=row["complete_boards"], ppo_wins=row["native_wins"], reused=row["archived"])
        for key, stat in row["statistics"].items():
            item[key+"_pct"] = 100*stat["mean"]
            item[key+"_low95_pct"], item[key+"_high95_pct"] = [100*x for x in stat["ci95"]]
        table.append(item)
    path = output/"win-rates.csv"
    with path.with_suffix(".tmp").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    path.with_suffix(".tmp").replace(path)
    atomic(output/"completed.json",dict(panels=len(table),new_ppo_games=sum(r["games"] for r in table if not r["reused"]),
           archived_ppo_games=sum(r["games"] for r in table if r["reused"]),archived_baseline_games=40000,
           failed_ppo_games=sum(r["failed"] for r in table),csv_sha256=sha(path),elapsed_seconds=time.monotonic()-start))
    lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    calculate(args.run.resolve(), args.workers)
