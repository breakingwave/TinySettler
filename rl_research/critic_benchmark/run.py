"""Run a timed correctness pilot, then the remaining held-out roots, on native CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import time

for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import benchmark as b
import checks
from rl_research.bc_alpha_ppo.storage import atomic_json

HERE = Path(__file__).resolve().parent
DEFAULT = b.REPO/"rl_research/results/critic-benchmark-9962-v1"


def dump_gz(path,data):
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp,"wt",encoding="utf8") as f:
        for r in data:
            f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    os.replace(tmp,path)


def work(task):
    job,pilot = task
    r = b.run_root(job,audit=pilot)
    if pilot:
        checks.audit(job,r)
        if job["index"]==0:
            checks.terminal_fixture(job,r)
    return r


def freeze(out,jobs):
    result = json.loads((b.RUN/"results.json").read_text())
    spec = json.loads((b.RUN/"launch.json").read_text())
    for rel,digest in spec["source_sha256"].items():
        assert b.sha((b.RUN/"source"/rel).read_bytes())==digest
    rates = list(csv.DictReader((b.RUN/"all-board-evaluation/win-rates.csv").open()))
    best = max(rates,key=lambda x:float(x["win_rate"]))
    assert int(best["iteration"])==result["iterations"] and len(rates)==9
    checkpoint = Path(result["checkpoint"])
    seeds_hash = b.core.digest(jobs)
    design = dict(checkpoint=str(checkpoint.relative_to(b.REPO)),iteration=result["iterations"],
        training_transitions=result["transitions"],selection_panel_wins=int(best["wins"]),
        checkpoint_sha256=b.sha(checkpoint.read_bytes()),decompressed_sha256=result["checkpoint_decompressed_sha256"],
        opponent_name=b.teacher.CONFIG["name"],depth=b.teacher.CONFIG["depth"],worlds=b.teacher.CONFIG["worlds"],
        opponent_sha256=b.teacher.TEACHER_HASH,engine_sha256=b.teacher.ENGINE_SOURCE_HASH,
        native_source_sha256=b.sha(b.source().encode()),manifest=str(b.rollout.DEFAULT_BOARDS),
        board_manifest_sha256=b.rollout.BOARD_SHA,seeds_sha256=seeds_hash,seed_namespace=b.NAMESPACE,
        master_seed=b.MASTER,seed_tags=b.TAGS,backend="native CPU",hardware=platform.machine(),torch=b.torch.__version__,
        evaluator_hashes={p.name:b.sha(p.read_bytes()) for p in (HERE/"benchmark.py",HERE/"checks.py",HERE/"run.py")},
        phases={"opening":"Setup settlement or road; eligible occurrence 1–4.",
                "early":"Post-roll normal turn, public leader at most 4 VP, at least one legal economic move; occurrence 1–6.",
                "late":"Outside setup, at least one player at 7 or more public VP; occurrence 1–4."})
    if (out/"design.json").exists():
        assert design==json.loads((out/"design.json").read_text()), "Frozen design mismatch"
    else:
        atomic_json(out/"design.json",design)
        dump_gz(out/"seed-plan.jsonl.gz",jobs)
        atomic_json(out/"EVALUATION_ONLY.json",dict(namespace=b.NAMESPACE,reserved_seed_tags=b.TAGS,
            exclusion="Every source game, prefix, selection sample, independent outcome and descendant is evaluation-only. Do not import into training. Applies to all source retries.",
            storage="Separate from PPO training. PPO collects fresh on-policy games and uses 60-bit seeds; these seed families begin above 2^62.",
            identity="game ID = (namespace, board_id, attempt); branch ID = (namespace, board_id, stage, candidate, replicate)",
            seeds_sha256=seeds_hash))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["pilot","full"])
    parser.add_argument("--out",type=Path,default=DEFAULT)
    parser.add_argument("--workers",type=int,default=10)
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    ids=b.rollout.load_boards(b.REPO/b.rollout.DEFAULT_BOARDS)
    jobs=b.plan(ids)
    assert len(jobs)==1000 and len({r["board"] for r in jobs})==1000
    freeze(out,jobs)
    pilot=args.stage=="pilot"
    if not pilot:
        assert json.loads((out/"pilot.json").read_text())["correctness"]=="passed"
    records=out/"records"
    records.mkdir(exist_ok=True)
    selection=jobs[:64] if pilot else jobs[64:]
    remaining=[r for r in selection if pilot or not (records/f"{r['index']:04d}.json.gz").exists()]
    if not remaining and (out/f"{args.stage}.json").exists():
        print((out/f"{args.stage}.json").read_text(),flush=True)
        return
    start=time.perf_counter()
    n=0
    continuations=0
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=b.initialize) as pool:
        for r in pool.map(work,[(j,False) for j in remaining],chunksize=1):
            dump_gz(records/f"{r['root']['index']:04d}.json.gz",[r])
            n+=1
            continuations+=sum(len(wins) for wins in r["outcomes"].values())
            if n%64==0:
                print(f"{args.stage}: {n} new roots, {continuations} continuations",flush=True)
        wall=time.perf_counter()-start
        check_start=time.perf_counter()
        if pilot:
            for repeat in pool.map(work,[(j,True) for j in selection],chunksize=1):
                with gzip.open(records/f"{repeat['root']['index']:04d}.json.gz","rt") as f:
                    original=json.load(f)
                for row in (original,repeat):
                    row["selection"].pop("latency_ms")
                assert original==repeat, "Pilot deterministic replay mismatch"
        check_seconds=time.perf_counter()-check_start
    assert all((records/f"{r['index']:04d}.json.gz").exists() for r in selection)
    receipt=dict(stage=args.stage,completed_roots=len(selection),timed_roots=n,wall_seconds=wall,
                 workers=args.workers,timed_continuations=continuations,roots_per_second=n/wall,
                 continuations_per_second=continuations/wall)
    if pilot:
        receipt.update(correctness="passed",checks=["64 Python root replays, legal sets and perspective observations",
            "64 immutable roots, hidden-world invariance and paired reversed-action sample replays",
            "64 end-to-end reproductions and six independent Python adjudications of cutoff/terminal and heuristic",
            "explicit immediate-terminal scoring fixture for each seat"],verification_seconds=check_seconds,
            remaining_estimate_seconds=936*wall/n)
    atomic_json(out/f"{args.stage}.json",receipt)
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=="__main__":
    main()
