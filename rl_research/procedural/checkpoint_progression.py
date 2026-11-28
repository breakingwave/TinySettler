"""Assemble the BC-to-self-play lineage on the original paired checkpoint sweep."""

import argparse
import csv
import hashlib
import multiprocessing as mp
from pathlib import Path

from protocol import ROOT, atomic, digest, entry, read, sha, writer
from evaluate_checkpoints import collect_model
from evaluate_selfplay import board_statistics
from games import initialize, native, torch


def build(out):
    output = out / "checkpoint-progression"
    output.mkdir(exist_ok=True)
    lock = writer(output / "writer.lock")
    settings = read(out / "settings.json")
    parent_path = Path(settings["parent"])
    original = parent_path.parent
    sweep = original / "checkpoint-evaluation-10k"
    plan = read(sweep / "plan.json")
    sweep_receipt = read(sweep / "completed.json")
    selection = read(original / "selection.json")
    boards = read(original / "final-layouts.json")
    verification = read(out / "verification.json")
    final = read(out / "training-complete.json")

    assert sha(sweep / "win-rates.csv") == sweep_receipt["csv_sha256"]
    assert sha(original / "selection.json") == plan["selection_hash"]
    assert (
        sha(parent_path) == settings["parent_sha256"] == verification["parent_sha256"]
    )
    assert sha(original / selection["bc"]["file"]) == selection["bc"]["sha256"]
    assert digest(boards) == plan["final_layout_hash"]
    assert len(boards) == len({r["fingerprint"] for r in boards}) == 5000
    assert [b["index"] for b in boards] == list(range(len(boards)))
    assert final["prior_overlap"] == 0
    source_hashes = read(original / "source-hashes.json")
    assert (
        hashlib.sha256(native.SOURCE.encode()).hexdigest()
        == source_hashes["compiled_search_sha256"]
    )
    for name in (
        "procedural/games.py",
        "procedural/protocol.py",
        "critic8/native.py",
        "t4_backend/backend.py",
    ):
        rel = f"rl_research/{name}"
        assert sha(ROOT / rel) == source_hashes["files"][rel]

    parent_x = settings["parent_transitions"]
    models = list(verification["archives"].values())
    models.append(
        dict(
            iteration=final["iteration"],
            transitions=final["transitions"],
            path=Path(final["checkpoint"]).name,
            sha256=final["sha256"],
        )
    )
    models.sort(key=lambda m: m["transitions"])
    workers = int(settings["logical_cpus"] * settings["cpu_fraction"])
    manifest = dict(
        boards_sha256=plan["final_layout_hash"],
        depths=[2, 3],
        workers=workers,
        games_per_checkpoint_per_depth=10000,
        parent=parent_path.name,
        parent_sha256=settings["parent_sha256"],
        models=models,
    )
    manifest_file = output / "plan.json"
    if manifest_file.exists():
        assert read(manifest_file) == manifest
    else:
        atomic(manifest_file, manifest)
    with (sweep / "win-rates.csv").open(newline="") as stream:
        historical = list(csv.DictReader(stream))
    rows = []
    for depth in (2, 3):
        lineage = sorted(
            (
                r
                for r in historical
                if int(r["opponent_depth"]) == depth
                and int(r["training_transitions"]) <= parent_x
            ),
            key=lambda r: int(r["training_transitions"]),
        )
        assert int(lineage[-1]["training_transitions"]) == parent_x
        assert lineage[-1]["checkpoint_sha256"] == settings["parent_sha256"]
        first = lineage[0]
        rows.append(
            dict(
                stage="BC",
                checkpoint=selection["bc"]["version"],
                depth=depth,
                transitions=0,
                win_pct=float(first["bc_raw_pct"]),
                low95=float(first["bc_raw_low95_pct"]),
                high95=float(first["bc_raw_high95_pct"]),
                games=10000,
            )
        )
        for r in lineage:
            assert (
                int(r["failed"]) == 0
                and int(r["matched_boards"]) == 5000
                and int(r["games"]) == 10000
            )
            assert r["bc_raw_pct"] == first["bc_raw_pct"]
            rows.append(
                dict(
                    stage="PPO vs heuristic",
                    checkpoint=int(r["checkpoint"]),
                    depth=depth,
                    transitions=int(r["training_transitions"]),
                    win_pct=int(r["ppo_wins"]) / 100,
                    low95=float(r["ppo_raw_low95_pct"]),
                    high95=float(r["ppo_raw_high95_pct"]),
                    games=10000,
                )
            )

    with mp.get_context("spawn").Pool(workers, initializer=initialize) as pool:
        for model in models:
            path = out / model["path"]
            assert sha(path) == model["sha256"]
            state = torch.load(path, map_location="cpu", weights_only=True)
            assert (
                state["kind"] == "selfplay" and state["version"] == model["iteration"]
            )
            assert state["parent"] == settings["parent_sha256"]
            for depth in (2, 3):
                entries = [entry(b, seat, depth) for b in boards for seat in (0, 1)]
                games = collect_model(
                    pool,
                    output / "games" / path.stem / f"d{depth}",
                    entries,
                    path,
                    model["iteration"],
                )
                assert all(
                    not g["failed"]
                    and g["actual_depth"] == depth
                    and g["win"] == int(g["winner"] == e["seat"])
                    for g, e in zip(games, entries, strict=True)
                )
                paired = [
                    [[g["win"]] for g in games[i : i + 2]]
                    for i in range(0, len(games), 2)
                ]
                result = board_statistics(paired, ["raw"])["raw"]
                rows.append(
                    dict(
                        stage="Self-play PPO",
                        checkpoint=model["iteration"],
                        depth=depth,
                        transitions=parent_x + model["transitions"],
                        win_pct=100 * result["mean"],
                        low95=100 * result["ci95"][0],
                        high95=100 * result["ci95"][1],
                        games=len(games),
                    )
                )
                print(f"Completed {path.name}, depth {depth}", flush=True)
    csv_path = output / "win-rates.csv"
    with csv_path.with_suffix(".tmp").open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0])
        table.writeheader()
        table.writerows(sorted(rows, key=lambda r: (r["transitions"], r["depth"])))
    csv_path.with_suffix(".tmp").replace(csv_path)
    lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selfplay_run", type=Path)
    build(parser.parse_args().selfplay_run.resolve())
