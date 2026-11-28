"""Measure sampled game collection and real PPO optimization on disposable weights."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import tempfile
import time

import torch

from . import optimization, rollout
from .storage import atomic_json


def signature(games):
    return hashlib.sha256(repr([(g["entry"], g["win"], g["actions"], g["queries"],
                                 g["rows"][2].tolist()) for g in games]).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--boards", default=rollout.DEFAULT_BOARDS)
    parser.add_argument("--workers", type=int, nargs="+", required=True)
    parser.add_argument("--games", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--devices", nargs="+", default=["cpu"], choices=["cpu", "mps", "cuda"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.workers, args.games, args.repeats) < 1:
        parser.error("workers, games and repeats must be positive")
    torch.set_num_threads(1)
    boards = rollout.load_boards(args.boards)
    jobs = rollout.schedule(boards, 11781, "ppo-hardware-profile-v1", 0, args.games)
    report = dict(platform=platform.platform(), cpu_count=os.cpu_count(), torch=str(torch.__version__),
                  mps_available=torch.backends.mps.is_available(), parent_sha256=rollout.PARENT_SHA,
                  board_sha256=rollout.BOARD_SHA, teacher_sha256=rollout.TEACHER_SHA,
                  games_per_repeat=args.games, runs=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch)/"actor.pt"
        parent = rollout.load_parent(args.parent)
        optimization.reset_value(parent)
        torch.save(parent.state_dict(), path)
        expected = None
        for workers in args.workers:
            with rollout.pool(workers, args.boards) as executor:
                for repeat in range(args.repeats):
                    total_started = time.perf_counter()
                    games, wall = rollout.collect(executor, jobs, path)
                    summary = rollout.summarize(games, wall)
                    digest = signature(games)
                    if expected is not None and digest != expected:
                        raise RuntimeError("Worker counts changed a sampled trajectory")
                    expected = digest
                    summary.update(workers=workers, repeat=repeat, trajectory_sha256=digest, updates={})
                    for device in args.devices:
                        if device == "mps" and not torch.backends.mps.is_available():
                            continue
                        if device == "cuda" and not torch.cuda.is_available():
                            continue
                        ref = rollout.load_parent(args.parent).to(device)
                        actor = rollout.load_parent(args.parent).to(device)
                        optimization.reset_value(actor)
                        opt = torch.optim.Adam(actor.parameters(), lr=3e-5)
                        metric = optimization.update(actor, ref, opt, games, device=device, seed=4193,
                                                     warmup=True)
                        summary["updates"][device] = metric
                    summary["timed_iteration_seconds"] = time.perf_counter() - total_started
                    report["runs"].append(summary)
                    atomic_json(args.out, report)
                    print(f"{workers} workers, repeat {repeat}, {wall:.2f}s, "
                          f"{summary['choices_per_second']:.1f} learner choices/s", flush=True)


if __name__ == "__main__":
    main()
