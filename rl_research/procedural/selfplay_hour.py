"""One hour of fresh-layout, two-seat PPO with a measured training-process CPU budget."""

import argparse
import copy
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import time
from protocol import ROOT, Registry, atomic, checkpoint, entry, read, seed, sha, writer

# Each simulation and each learner lane uses one BLAS thread.
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from selfplay_games import roll
from games import core, initialize, torch
from cloning import export
from selfplay_ppo import ParallelPPO
from selfplay_transport import Trajectories, collect_shared, open_worker

SOURCE = ROOT / "rl_research/results/procedural-20261119T0448Z"
START_VERSION = 24803
PARENT = SOURCE / f"ppo-{START_VERSION:06d}.pt"
BATCH = 128
SPLIT = "sp-train"


def worker_clock(value):
    time.sleep(0.02)
    return os.getpid(), time.process_time()


class CpuBudget:
    def __init__(self, pool, fraction):
        self.workers = {}
        while len(self.workers) < pool._processes:
            self.workers.update(
                pool.map(worker_clock, range(pool._processes * 2), chunksize=1)
            )
        self.cores = os.cpu_count()
        self.capacity = fraction * self.cores
        self.start_cpu = self.cpu()
        self.start_wall = time.monotonic()
        self.throttled = 0.0

    def cpu(self):
        return sum(self.workers.values()) + time.process_time()

    def item(self, pid, cpu):
        self.workers[pid] = cpu

    def pace(self, cpu_before, start):
        cpu = self.cpu() - cpu_before
        idle = max(0.0, cpu / self.capacity - (time.monotonic() - start))
        if idle:
            time.sleep(idle)
        self.throttled += idle
        return cpu

    def stats(self):
        wall = time.monotonic() - self.start_wall
        cpu = self.cpu() - self.start_cpu
        return dict(
            wall_seconds=wall,
            cpu_seconds=cpu,
            host_cpu_percent=100 * cpu / (self.cores * wall),
            throttled_seconds=self.throttled,
        )


def registry(out):
    reg = Registry(out)
    reg.db.close()
    reg.db = sqlite3.connect(
        (out / "layouts.sqlite").resolve().as_uri() + "?mode=rw", uri=True
    )
    path = (SOURCE / "layouts.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    reg.db.execute("attach database ? as prior", (path,))
    reg.db.execute("""create temp trigger prevent_prior_layout before insert on main.layouts
       when exists(select 1 from prior.layouts where fingerprint=new.fingerprint)
       begin select raise(abort,'prior layout'); end""")
    return reg


def initialize_model():
    plan = read(SOURCE / "checkpoint-evaluation-10k" / "plan.json")
    identity = next(r for r in plan["checkpoints"] if r["version"] == START_VERSION)
    assert sha(PARENT) == identity["sha256"]
    state = torch.load(PARENT, weights_only=True, map_location="cpu")
    assert state["version"] == START_VERSION and state["kind"] == "ppo"
    core.validate_contract(state["contract"])
    model = core.Model()
    model.load_state_dict(state["model"])
    return model, identity


def sample(pool, reg, budget, split, index, actor, count, group, shared=None):
    accepted = []
    winners = []
    failures = 0
    while len(winners) < count:
        need = count - len(winners)
        reserved = reg.reserve(pool, split, index, need)
        es = [entry(r, r["index"] % 2, 0) for r in reserved]
        index += need
        jobs = [(es[i : i + group], actor, None) for i in range(0, need, group)]
        use_shared = shared is not None and not winners and need <= shared.games
        for pid, cpu, games in pool.imap(
            collect_shared if use_shared else roll, jobs, chunksize=1
        ):
            budget.item(pid, cpu)
            if use_shared:
                shared.unpack(games)
            for _, win, views in games:
                if win < 0:
                    failures += 1
                else:
                    assert len(views) == 2 and views[0]["win"] + views[1]["win"] == 1
                    accepted.extend(views)
                    winners.append(win)
    return accepted, winners, index, failures


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def calibration(out, pool, reg, ref, identity, cpu_cap):
    """Same parent, finite complete games and matched minibatches for every pilot configuration."""
    variants = []
    for workers, threads, group in ((8, 8, 8), (10, 10, 6), (12, 12, 4)):
        budget = CpuBudget(pool, cpu_cap)
        # Restrict concurrent simulation work to the candidate count, independent of pool size.
        base = reg.reserve(pool, "sp-pilot", 0, BATCH)
        es = [entry(r, r["index"] % 2, 0) for r in base]
        actor = (str(PARENT), START_VERSION)
        torch.set_num_threads(1)
        trainer = ParallelPPO(threads)
        net = copy.deepcopy(ref).requires_grad_(True)
        opt = torch.optim.Adam(net.parameters(), lr=3e-5)
        rows = []
        start = time.monotonic()
        cpu0 = budget.cpu()
        jobs = [(es[i : i + group], actor, None) for i in range(0, BATCH, group)]
        for i in range(0, len(jobs), workers):
            for pid, cpu, gs in pool.map(roll, jobs[i : i + workers], chunksize=1):
                budget.item(pid, cpu)
                for _, win, views in gs:
                    assert win >= 0 and sum(v["win"] for v in views) == 1
                    rows.extend(views)
        collect_sec = time.monotonic() - start
        n = sum(len(g["rows"][0]) for g in rows)
        t = time.monotonic()
        cpu1 = budget.cpu()
        m = trainer.update(net, ref, opt, rows, seed("sp-pilot", "optim", 0))
        trainer.close()
        learn_cores = (budget.cpu() - cpu1) / (time.monotonic() - t)
        elapsed = time.monotonic() - start
        used = budget.cpu() - cpu0
        variants.append(
            dict(
                workers=workers,
                threads=threads,
                group=group,
                decisions=n,
                wall=elapsed,
                decisions_s=n / max(elapsed, used / budget.capacity),
                unthrottled_host_percent=100 * used / (budget.cores * elapsed),
                rollout_cores=(cpu1 - cpu0) / collect_sec,
                learner_cores=learn_cores,
                optimizer_steps=m["optimizer_steps"],
            )
        )
        budget.pace(cpu0, start)
        print("Pilot", variants[-1], flush=True)
    chosen = max(
        variants,
        key=lambda r: (
            min(r["unthrottled_host_percent"], 100 * cpu_cap),
            r["decisions_s"],
        ),
    )
    atomic(
        out / "parallel-pilot.json",
        dict(configs=variants, chosen=chosen, parent_sha256=identity["sha256"]),
    )
    return chosen


def main(out, pilot_only=False, shared_mode=False):
    out.mkdir(parents=True, exist_ok=True)
    run_lock = writer(out / "training.lock")
    if (out / "training-complete.json").exists():
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2026111902)
    model, identity = initialize_model()
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=3e-5)
    reg = registry(out)
    ctx = mp.get_context("spawn")
    cpu_cap = 0.60
    with ctx.Pool(12, initializer=initialize) as pilot:
        test = reg.reserve(pilot, "sp-eval", 0, 5000)
        atomic(out / "holdout.json", test)
        cfg = (
            read(out / "parallel-pilot.json")["chosen"]
            if (out / "parallel-pilot.json").exists()
            else calibration(out, pilot, reg, ref, identity, cpu_cap)
        )
    if pilot_only:
        return
    threads = cfg["threads"]
    workers = cfg["workers"]
    group = cfg["group"]
    torch.set_num_threads(1)
    trainer = ParallelPPO(threads)
    shared = Trajectories(ctx, BATCH) if shared_mode else None
    pool_args = (
        dict(initializer=open_worker, initargs=(shared,))
        if shared_mode
        else dict(initializer=initialize)
    )
    with ctx.Pool(workers, **pool_args) as pool:
        if shared:
            shared.open()
        budget = CpuBudget(pool, cpu_cap)
        # Materialize pilot-only work to warm every worker before starting the hour.
        sample(
            pool,
            reg,
            budget,
            "sp-pilot",
            200,
            (str(PARENT), START_VERSION),
            workers * group,
            group,
            shared,
        )
        budget = CpuBudget(pool, cpu_cap)
        state = dict(
            iteration=0,
            index=0,
            games=0,
            transitions=0,
            seat0_wins=0,
            failed=0,
            optimizer_steps=0,
            rollbacks=0,
            train_seconds=0.0,
            cpu_seconds=0.0,
            throttled_seconds=0.0,
        )
        latest = out / "latest.pt"
        if latest.exists():
            ck = torch.load(latest, map_location="cpu", weights_only=True)
            assert ck["parent_sha256"] == identity["sha256"]
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            state = ck["counters"]
        atomic(
            out / "settings.json",
            dict(
                parent=str(PARENT),
                parent_sha256=identity["sha256"],
                parent_version=START_VERSION,
                parent_transitions=identity["transitions"],
                duration_seconds=3600,
                cpu_fraction=cpu_cap,
                logical_cpus=budget.cores,
                workers=workers,
                learner_threads=threads,
                group=group,
                batch_games=BATCH,
                shared_trajectory_transfer=shared_mode,
                kl_reference="frozen starting PPO",
                policy="both seats sample current snapshot; both seats contribute separate terminal PPO trajectories",
                eval_boards=len(test),
                eval_seed_namespace="sp-eval",
                train_seed_namespace=SPLIT,
            ),
        )
        offset = state["train_seconds"]
        prior_cpu = state["cpu_seconds"]
        prior_idle = state["throttled_seconds"]
        start = time.monotonic()
        roll_path = out / "rollout.pt"
        last_interval = int(offset // 900)
        while time.monotonic() - start + offset < 3600:
            t = time.monotonic()
            cpu0 = budget.cpu()
            v = state["iteration"]
            export(model, roll_path, v, "selfplay", parent=identity["sha256"])
            gs, winners, index, failures = sample(
                pool,
                reg,
                budget,
                SPLIT,
                state["index"],
                (str(roll_path), v),
                BATCH,
                group,
                shared,
            )
            stats = trainer.update(model, ref, opt, gs, seed(SPLIT, "optimizer", v))
            count = sum(len(g["rows"][0]) for g in gs)
            state.update(
                iteration=v + 1,
                index=index,
                games=state["games"] + BATCH,
                transitions=state["transitions"] + count,
                failed=state["failed"] + failures,
                optimizer_steps=state["optimizer_steps"] + stats["optimizer_steps"],
                rollbacks=state["rollbacks"] + stats["rollback"],
                seat0_wins=state["seat0_wins"] + winners.count(0),
            )
            cpu = budget.pace(cpu0, t)
            elapsed = time.monotonic() - start + offset
            lifetime = budget.stats()
            state.update(
                train_seconds=elapsed,
                cpu_seconds=prior_cpu + lifetime["cpu_seconds"],
                throttled_seconds=prior_idle + lifetime["throttled_seconds"],
            )
            checkpoint(
                latest,
                dict(
                    counters=state,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    parent_sha256=identity["sha256"],
                ),
            )
            row = dict(
                **state,
                utc=time.time(),
                host_cpu_percent=100 * state["cpu_seconds"] / (budget.cores * elapsed),
                batch_cpu_percent=100 * cpu / (budget.cores * (time.monotonic() - t)),
                transitions_per_second=state["transitions"] / elapsed,
                update=stats,
            )
            append(out / "updates.jsonl", row)
            atomic(out / "progress.json", row)
            interval = int(elapsed // 900)
            if interval > last_interval:
                export(
                    model,
                    out / f"selfplay-{interval * 15:02d}min.pt",
                    v + 1,
                    "selfplay",
                    parent=identity["sha256"],
                )
                last_interval = interval
        dest = out / "selfplay-final.pt"
        export(model, dest, state["iteration"], "selfplay", parent=identity["sha256"])
        overlap = reg.db.execute(
            "select count(*) from main.layouts a join prior.layouts b using(fingerprint) where a.split in ('sp-train','sp-eval')"
        ).fetchone()[0]
        assert overlap == 0 and sha(PARENT) == identity["sha256"]
        atomic(
            out / "training-complete.json",
            dict(
                **row,
                checkpoint=str(dest),
                sha256=sha(dest),
                prior_overlap=overlap,
                unique_train_layouts=reg.db.execute(
                    "select count(*) from main.layouts where split=?", (SPLIT,)
                ).fetchone()[0],
            ),
        )
    trainer.close()
    run_lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument(
        "--shared",
        action="store_true",
        help="transfer trajectory tensors using shared memory",
    )
    args = parser.parse_args()
    main(args.out.resolve(), args.pilot_only, args.shared)
