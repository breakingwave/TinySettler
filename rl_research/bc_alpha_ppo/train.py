"""Continuous PPO on the 1,000 fixed boards. One writer per run directory."""
import argparse
import copy
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time
import uuid

import numpy as np
import torch

from rl_research.bc_dagger_stage1 import core
from . import optimization, rollout
from .storage import atomic_json


def save_weights(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_actor(model, path):
    save_weights({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def dev_panel(boards, n):
    ranked = sorted(boards, key=lambda b: core.stable_seed(10409, "ppo-dev-v1", b))
    return [dict(board_id=b, seat=s, episode_seed=core.stable_seed(10409, "ppo-dev-game-v1", b, s),
                 planning_seed=core.stable_seed(10409, "ppo-dev-ab-v1", b, s))
            for b in ranked[:n] for s in (0, 1)]


def evaluate(executor, entries, actor):
    games, seconds = rollout.collect(executor, entries, actor, greedy=True, record=False)
    return [dict(win=int(g["win"]), **g["calibration"]) for g in games], seconds


def evaluation_metrics(rows, reference):
    pairs = np.array([r["win"] for r in rows], dtype=float).reshape(-1, 2)
    base = np.array([r["win"] for r in reference]).reshape(pairs.shape)
    rng = np.random.default_rng(21427)
    draw = rng.integers(len(pairs), size=(4000, len(pairs)))
    diffs = (pairs-base).mean(1)
    lo, hi = np.quantile(pairs.mean(1)[draw].mean(1), [.025, .975])
    dlo, dhi = np.quantile(diffs[draw].mean(1), [.025, .975])
    choices = sum(r["n"] for r in rows)
    return dict(games=pairs.size, wins=int(pairs.sum()), win_rate=float(pairs.mean()),
                seat0_win_rate=float(pairs[:, 0].mean()), seat1_win_rate=float(pairs[:, 1].mean()),
                bc_win_rate=float(base.mean()), paired_delta=float(diffs.mean()),
                win_low=float(lo), win_high=float(hi), paired_low=float(dlo), paired_high=float(dhi),
                value_choices=choices, value_brier=sum(r["squared"] for r in rows)/choices,
                value_bce=sum(r["log_loss"] for r in rows)/choices)


def prefix(name, metrics):
    return {name+"/"+k: v for k, v in metrics.items()}


def emit(out, state):
    # The model and its telemetry share the same atomic commit. Repair the event on restart.
    atomic_json(out/"events"/f"{state['version']:09d}.json", state["event"])


def archive_committed(out, version):
    path = out/"archives"/f"ppo-{version:09d}.pt.gz"
    if path.exists():
        return
    tmp = path.with_suffix(".tmp")
    with (out/"latest.pt").open("rb") as src, gzip.open(tmp, "wb", compresslevel=1) as dest:
        shutil.copyfileobj(src, dest)
    os.replace(tmp, path)


def commit(out, state, model, opt, metrics, archive):
    state["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    state["optimizer"] = opt.state_dict()
    state["event"] = dict(metrics, **{"train/transitions": state["transitions"],
                                      "train/games": state["games"], "train/iteration": state["version"],
                                      "time/unix": time.time()})
    save_weights(state, out/"latest.pt")
    if archive:
        archive_committed(out, state["version"])
    emit(out, state)


def initial_state(identity):
    return dict(identity=identity, version=0, transitions=0, games=0, rolling=[],
                last_small_steps=0, last_large_steps=0, last_small_time=0., last_large_time=0.,
                last_archive_time=time.time(), last_archive_steps=0, archive_version=0)


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for folder in ("archives", "events"):
        (out/folder).mkdir(exist_ok=True)
    lock = (out/"writer.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    boards = rollout.load_boards(args.boards)
    identity = dict(protocol="fixed-ab2-ppo-v1", seed=args.seed, parent=rollout.PARENT_SHA,
                    teacher=rollout.TEACHER_SHA, boards=rollout.BOARD_SHA, batch_games=args.batch_games,
                    small_boards=args.small_boards, large_boards=args.large_boards,
                    small_steps=args.small_steps, large_steps=args.large_steps,
                    small_minutes=args.small_minutes, large_minutes=args.large_minutes,
                    archive_steps=args.archive_steps)
    timed = getattr(args, "duration_seconds", None)
    fixed_eval = getattr(args, "benchmark_eval_iteration", None)
    if timed or fixed_eval:
        identity.update(backend=args.backend, workers=args.workers, update_device=args.device,
                        duration_seconds=timed, benchmark_eval_iteration=fixed_eval)
    info = out/"run.json"
    if info.exists():
        if json.loads(info.read_text())["identity"] != identity:
            raise ValueError("Run directory belongs to a different experiment configuration")
    else:
        atomic_json(info, dict(id=uuid.uuid4().hex[:16], name=out.name, identity=identity))
    parent = rollout.load_parent(args.parent).to(args.device)
    model = copy.deepcopy(parent)
    optimization.reset_value(model)
    opt = torch.optim.Adam(model.parameters(), lr=3e-5)
    latest = out/"latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location=args.device, weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Resume checkpoint identity mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if state["archive_version"] == state["version"]:
            archive_committed(out, state["version"])
        emit(out, state)
    else:
        state = initial_state(identity)
    stopping = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    def should_stop():
        return stopping or (out/"STOP").exists()
    if should_stop():
        raise SystemExit("Remove the STOP marker to resume this run")
    (out/"stopped.json").unlink(missing_ok=True)
    entries = dev_panel(boards, args.large_boards)
    cache_path = out/"evaluation-parent.json"
    with tempfile.TemporaryDirectory() as scratch, rollout.pool(args.workers, args.boards, getattr(args, "backend", "reference")) as executor:
        actor_path = Path(scratch)/f"actor-{state['version']}.pt"
        write_actor(model, actor_path)
        if cache_path.exists():
            cache = json.loads(cache_path.read_text())
            if cache["entries"] != entries or cache["parent"] != rollout.PARENT_SHA or len(cache["rows"]) != len(entries):
                raise ValueError("Development reference cache mismatch")
            baseline, baseline_seconds = cache["rows"], 0.
        else:
            # Resetting only the value projection preserves the frozen BC actor.
            base_path = Path(scratch)/"frozen-parent.pt"
            base = copy.deepcopy(parent)
            optimization.reset_value(base)
            write_actor(base, base_path)
            baseline, baseline_seconds = evaluate(executor, entries, base_path)
            atomic_json(cache_path, dict(parent=rollout.PARENT_SHA, entries=entries, rows=baseline))
        n = 2*args.small_boards
        if not latest.exists():
            metrics = prefix("eval_small", evaluation_metrics(baseline[:n], baseline[:n]))
            metrics.update(prefix("eval_large", evaluation_metrics(baseline, baseline)))
            metrics["time/baseline_seconds"] = baseline_seconds
            now = time.time()
            state.update(last_small_time=now, last_large_time=now, last_archive_time=now)
            commit(out, state, model, opt, metrics, archive=True)
        clock = time.monotonic
        if timed:
            clock_path = out/"clock.json"
            if not clock_path.exists():
                atomic_json(clock_path, dict(start=clock(), unix=time.time(), duration_seconds=timed))
            origin = json.loads(clock_path.read_text())["start"]
            period = 60*args.large_minutes
        if getattr(args, "measure_cpu", False):
            from .mac_calibration import tree_cpu_seconds
            previous_cpu = tree_cpu_seconds()
            previous_wall = clock()
        completed = 0
        deadline_reached = False
        while not should_stop() and (args.max_iterations is None or completed < args.max_iterations):
            if timed and clock() >= origin + timed:
                deadline_reached = True
                break
            tick = time.perf_counter()
            version = state["version"]
            jobs = rollout.schedule(boards, args.seed, "ppo-train-v1", state["games"], args.batch_games)
            games, seconds = rollout.collect(executor, jobs, actor_path)
            stats = rollout.summarize(games, seconds)
            learning = optimization.update(model, parent, opt, games, device=args.device,
                                           seed=core.stable_seed(args.seed, "ppo-minibatch", version),
                                           warmup=version < 4)
            old_path = actor_path
            state["version"] += 1
            state["games"] += len(games)
            state["transitions"] += stats["choices"]
            state["rolling"] = (state["rolling"] + [int(g["win"]) for g in games])[-500:]
            actor_path = Path(scratch)/f"actor-{state['version']}.pt"
            write_actor(model, actor_path)
            old_path.unlink()
            metrics = prefix("ppo", learning)
            metrics.update(prefix("rollout", {k: stats[k] for k in ("games", "wins", "choices", "actions",
                "opponent_queries", "wall_seconds", "games_per_hour", "choices_per_second", "worker_seconds")}))
            metrics.update(prefix("worker_seconds", stats["worker_stage_seconds"]))
            metrics.update(prefix("worker_fraction", stats["worker_stage_fraction"]))
            if hasattr(games, "transfer_seconds"):
                metrics["rollout/transfer_seconds"] = games.transfer_seconds
            metrics["rollout/behavior_version"] = version
            metrics["train/sampled_win_rate"] = stats["wins"]/len(games)
            metrics["train/rolling_win_rate"] = sum(state["rolling"])/len(state["rolling"])
            metrics["train/rolling_games"] = len(state["rolling"])
            now, steps = time.time(), state["transitions"]
            large = steps-state["last_large_steps"] >= args.large_steps or now-state["last_large_time"] >= 60*args.large_minutes
            small = steps-state["last_small_steps"] >= args.small_steps or now-state["last_small_time"] >= 60*args.small_minutes
            if fixed_eval:
                small, large = state["version"] == fixed_eval, False
            if timed:
                elapsed = clock()-origin
                deadline_reached = elapsed >= timed
                next_target = (state.get("wall_panel_index", 0)+1)*period
                small, large = False, deadline_reached or elapsed >= next_target
                if large:
                    state["wall_panel_index"] = int(elapsed//period)
                    metrics["time/panel_target_seconds"] = timed if deadline_reached else next_target
                    metrics["time/panel_snapshot_seconds"] = elapsed
            eval_seconds = 0.
            if (large or small) and not should_stop():
                targets = entries if large else entries[:n]
                rows, eval_seconds = evaluate(executor, targets, actor_path)
                metrics.update(prefix("eval_small", evaluation_metrics(rows[:n], baseline[:n])))
                if large:
                    metrics.update(prefix("eval_large", evaluation_metrics(rows, baseline)))
                    state.update(last_large_steps=steps, last_large_time=time.time())
                state.update(last_small_steps=steps, last_small_time=time.time())
                atomic_json(out/f"evaluation-{state['version']:09d}.json", dict(entries=targets, rows=rows, transitions=steps))
            metrics["time/evaluation_seconds"] = eval_seconds
            if timed:
                metrics["time/elapsed_seconds"] = clock()-origin
            for key in ("optimizer_steps", "optimizer_steps_attempted"):
                state[key] = state.get(key, 0) + learning[key]
                metrics["train/"+key] = state[key]
            if getattr(args, "measure_cpu", False):
                cpu_now, wall_now = tree_cpu_seconds(), clock()
                metrics["system/process_tree_cpu_seconds"] = cpu_now-previous_cpu
                metrics["system/cpu_window_seconds"] = wall_now-previous_wall
                metrics["system/process_tree_cpu_percent"] = 100*(cpu_now-previous_cpu)/(wall_now-previous_wall)
                previous_cpu, previous_wall = cpu_now, wall_now
            metrics["time/iteration_seconds"] = time.perf_counter()-tick
            metrics["time/end_to_end_choices_per_second"] = stats["choices"]/metrics["time/iteration_seconds"]
            archive = (time.time()-state["last_archive_time"] >= 3600 or
                       steps-state["last_archive_steps"] >= args.archive_steps or should_stop() or large and eval_seconds > 0)
            if archive:
                state.update(last_archive_time=time.time(), last_archive_steps=steps, archive_version=state["version"])
            commit(out, state, model, opt, metrics, archive=archive)
            completed += 1
            print(f"iteration {state['version']}, {steps} decisions, {stats['wins']}/{len(games)} wins, "
                  f"{stats['choices_per_second']:.1f} rollout decisions/s", flush=True)
            if deadline_reached:
                break
        if timed and deadline_reached and not (out/f"evaluation-{state['version']:09d}.json").exists():
            # A commit or process restart can cross the deadline between iterations.
            snapshot = clock()-origin
            rows, seconds = evaluate(executor, entries, actor_path)
            event = state["event"].copy()
            event.update(prefix("eval_large", evaluation_metrics(rows, baseline)))
            event.update({"time/panel_target_seconds": timed, "time/panel_snapshot_seconds": snapshot,
                          "time/evaluation_seconds": seconds, "time/elapsed_seconds": clock()-origin})
            atomic_json(out/f"evaluation-{state['version']:09d}.json",
                        dict(entries=entries, rows=rows, transitions=state["transitions"]))
            state["archive_version"] = state["version"]
            commit(out, state, model, opt, event, archive=True)
        archive_committed(out, state["version"])
        receipt = dict(iteration=state["version"], transitions=state["transitions"],
                       reason="manual" if should_stop() else "deadline" if deadline_reached else "iteration_limit")
        if timed:
            receipt["elapsed_seconds"] = clock()-origin
            receipt["overrun_seconds"] = max(0., receipt["elapsed_seconds"]-timed)
        atomic_json(out/"stopped.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--boards", default=rollout.DEFAULT_BOARDS)
    parser.add_argument("--backend", choices=["reference", "native", "cuda"], default="reference")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=171119)
    parser.add_argument("--batch-games", type=int, default=64)
    parser.add_argument("--small-boards", type=int, default=16)
    parser.add_argument("--large-boards", type=int, default=128)
    parser.add_argument("--small-steps", type=int, default=16384)
    parser.add_argument("--large-steps", type=int, default=131072)
    parser.add_argument("--small-minutes", type=float, default=15.)
    parser.add_argument("--large-minutes", type=float, default=120.)
    parser.add_argument("--archive-steps", type=int, default=100000)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--benchmark-eval-iteration", type=int)
    parser.add_argument("--measure-cpu", action="store_true")
    args = parser.parse_args()
    if (min(args.workers, args.batch_games, args.small_boards, args.small_minutes, args.large_minutes,
            args.small_steps, args.large_steps, args.archive_steps) <= 0
            or not args.small_boards <= args.large_boards <= 1000
            or (args.max_iterations is not None and args.max_iterations < 1)
            or (args.duration_seconds is not None and args.duration_seconds <= 0)
            or (args.duration_seconds and args.benchmark_eval_iteration)):
        parser.error("Invalid training schedule")
    run(args)


if __name__ == "__main__":
    main()
