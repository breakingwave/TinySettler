"""Fixed-actor native rollout parity and warm, end-to-end Mac calibration."""
import argparse
import copy
import hashlib
from pathlib import Path
import tempfile
import time

import numpy as np
import psutil
import torch

from . import optimization, rollout, train
from .storage import atomic_json


def tree_cpu_seconds():
    proc = psutil.Process()
    total = 0.
    for member in [proc, *proc.children(recursive=True)]:
        try:
            t = member.cpu_times()
            total += t.user + t.system
        except psutil.NoSuchProcess:
            pass
    return total


def signature(games, entries):
    h = hashlib.sha256()
    for game, entry in zip(games, entries, strict=True):
        assert game["entry"] == entry
        obs, mask, actions, _, _ = game["rows"]
        assert mask[np.arange(len(actions)), actions].all()
        h.update(str([entry, game["win"], game["choices"], game["actions"], game["queries"]]).encode())
        for col in (obs, mask, actions):
            h.update(col.tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    boards = rollout.load_boards(rollout.DEFAULT_BOARDS)
    jobs = rollout.schedule(boards, 171119, "ppo-train-v1", 0, 64)
    eval_entries = train.dev_panel(boards, 16)
    parent = rollout.load_parent("bc-9k-seed17-20k.pt.gz")
    frozen = copy.deepcopy(parent)
    optimization.reset_value(frozen)
    mps = torch.backends.mps.is_available()
    report = dict(mps_available=mps, runs=[], seed=171119, games=64)
    expected = greedy_expected = None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"actor.pt"
        train.write_actor(frozen, path)
        for workers in [1, 4, 8, 10]:
            with rollout.pool(workers, rollout.DEFAULT_BOARDS, "native") as pool:
                greedy, _ = rollout.collect(pool, eval_entries, path, greedy=True, record=False)
                outcomes = [(g["entry"], g["win"], g["choices"], g["actions"], g["queries"]) for g in greedy]
                if greedy_expected is not None and outcomes != greedy_expected:
                    raise ValueError("Greedy fixed-actor trajectories diverged")
                greedy_expected = outcomes
                for repeat in range(3):
                    cpu_start = tree_cpu_seconds()
                    started = time.perf_counter()
                    games, wall = rollout.collect(pool, jobs, path)
                    cpu_rollout = tree_cpu_seconds()-cpu_start
                    digest = signature(games, jobs)
                    if expected is not None and expected != digest:
                        raise ValueError("Sampled native observations, masks, moves or outcomes diverged")
                    expected = digest
                    n = sum(g["choices"] for g in games)
                    for device in (["cpu", "mps"] if mps else ["cpu"]):
                        actor = copy.deepcopy(frozen).to(device)
                        reference = copy.deepcopy(parent).to(device)
                        opt = torch.optim.Adam(actor.parameters(), lr=3e-5)
                        optimization.sync(device)
                        update_cpu = tree_cpu_seconds()
                        start = time.perf_counter()
                        metrics = optimization.update(actor, reference, opt, games, device=device,
                                                       warmup=True, seed=4193)
                        train.write_actor(actor, Path(tmp)/"next-actor.pt")
                        train.save_weights(dict(model=actor.state_dict(), optimizer=opt.state_dict()),
                                           Path(tmp)/"checkpoint.pt")
                        optimization.sync(device)
                        update = time.perf_counter()-start
                        cpu = cpu_rollout + tree_cpu_seconds()-update_cpu
                        report["runs"].append(dict(workers=workers, repeat=repeat, device=device, choices=n,
                            rollout_seconds=wall, update_and_export_seconds=update, decisions_per_second=n/(wall+update),
                            process_tree_cpu_percent=100*cpu/(wall+update), rollout_cpu_percent=100*cpu_rollout/wall,
                            logp_error=metrics["behavior_logp_max_error"], value_error=metrics["behavior_value_max_error"]))
                    report.update(sampled_sha256=digest, greedy_game_count=len(outcomes))
                    atomic_json(args.out/"calibration.json", report)
                    print(workers, repeat, round(wall,3), [(r["device"],round(r["decisions_per_second"],1))
                          for r in report["runs"] if r["workers"]==workers and r["repeat"]==repeat], flush=True)
    # The first batch also warms data movement and optimizer kernels.
    rates = {}
    for row in report["runs"]:
        if row["repeat"]:
            key = (row["workers"],row["device"])
            n, seconds = rates.get(key, (0,0.))
            rates[key] = (n+row["choices"], seconds+row["rollout_seconds"]+row["update_and_export_seconds"])
    workers, device = max(rates, key=lambda k: rates[k][0]/rates[k][1])
    report["selected"] = dict(workers=workers, device=device, backend="native")
    atomic_json(args.out/"calibration.json", report)


if __name__ == "__main__":
    main()
