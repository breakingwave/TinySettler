"""Profile the stopped run using its saved checkpoints, paired controls and GPU telemetry."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from statistics import mean, median
from zoneinfo import ZoneInfo

from rl_research.procedural.protocol import atomic, read
from .four_turn_campaign import ENTITY, OUT, PROJECT, ROOT, RUN_ID

REVIEW = OUT / "evening-review"
REPORT = OUT / "analysis"


def verify_resume():
    import torch

    torch.set_num_threads(1)
    folder = OUT / "checkpoint"
    receipt = read(folder / "receipt.json")
    stop = read(REVIEW / "training-closed.json")
    hashes = {}
    for name in ("adapter_model.safetensors", "optimizer.pt"):
        path = folder / name
        if path.stat().st_size != receipt["files"][name]:
            raise ValueError(f"Incomplete saved {name}")
        with path.open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        hashes["adapter_model.safetensors"] != receipt["sha256"]
        or receipt["sha256"] != stop["sha256"]
    ):
        raise ValueError("Saved adapter checksum differs from the stopped trainer")
    optimizer = torch.load(
        folder / "optimizer.pt", weights_only=True, map_location="cpu"
    )
    states = list(optimizer["state"].values())
    counts = {int(s["step"]) for s in states}
    if (
        counts != {stop["updates"]}
        or receipt["update"] != stop["updates"]
        or not optimizer["param_groups"]
    ):
        raise ValueError("Saved optimizer has an inconsistent update count")
    if not all(
        torch.isfinite(s[key]).all()
        for s in states
        for key in ("exp_avg", "exp_avg_sq")
    ):
        raise ValueError("Saved optimizer has nonfinite moments")
    atomic(
        REPORT / "resume-check.json",
        dict(
            update=receipt["update"],
            checkpoint=stop["checkpoint"],
            sha256=hashes,
            optimizer_states=len(states),
            optimizer_moments_finite=True,
            volume=receipt["volume"],
            path=receipt["path"],
        ),
    )
    print(stop["checkpoint"], len(states), "optimizer states verified")


def weight_changes():
    import numpy as np
    from safetensors.numpy import load_file

    filename = "adapter_model.safetensors"
    training = read(OUT / "training.json")
    final = load_file(OUT / "checkpoint" / filename)
    scores = {}
    for label, path, expected in (
        (
            "sft",
            ROOT.parent / "qwen3-trade50-sft-20261125" / "adapter" / filename,
            training["parent"],
        ),
        (
            "evaluated",
            REVIEW / "checkpoint" / filename,
            read(REVIEW / "frozen-checkpoint.json")["sha256"],
        ),
    ):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected {label} comparison adapter")
        other = load_file(path)
        if final.keys() != other.keys():
            raise ValueError("Adapter tensor names differ")
        base, change, changed = 0.0, 0.0, 0
        for key, v in other.items():
            if v.shape != final[key].shape:
                raise ValueError(f"Inconsistent adapter shape for {key}")
            base += np.square(v, dtype=np.float64).sum()
            delta = v.astype(np.float64) - final[key]
            change += np.square(delta).sum()
            changed += int(np.any(delta))
        if not math.isfinite(change) or base == 0:
            raise ValueError("Invalid adapter weight difference")
        scores[label] = dict(
            relative_l2=math.sqrt(change / base),
            tensors_changed=changed,
            tensors=len(final),
            reference_sha256=expected,
        )
    atomic(REPORT / "weight-changes.json", scores)
    print(scores)


def capture():
    import wandb

    run = wandb.Api(timeout=90).run(f"{ENTITY}/{PROJECT}/{RUN_ID}")
    events = run.history(samples=10000, stream="system", pandas=False)
    keys = [
        "_timestamp",
        "system.gpu.0.gpu",
        "system.gpu.0.memoryAllocatedBytes",
        "system.gpu.0.powerWatts",
    ]
    samples = {
        r["_timestamp"]: [r.get(k) for k in keys]
        for r in events
        if all(k in r for k in keys)
    }
    anchors = run.history(
        samples=2000,
        keys=["train_update", "GRPO monitor/mean_reward", "_timestamp"],
        pandas=False,
    )
    commits = {
        int(r["train_update"]): r["_timestamp"]
        for r in anchors
        if r.get("train_update")
    }
    if not samples or not commits:
        raise ValueError("Missing GPU telemetry or commit timestamps")
    REPORT.mkdir(exist_ok=True)
    path = REPORT / "telemetry.json.gz"
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt") as f:
        json.dump(
            dict(
                columns=keys,
                samples=[samples[t] for t in sorted(samples)],
                commits=commits,
            ),
            f,
            separators=(",", ":"),
        )
    tmp.replace(path)
    print(len(samples), "GPU samples", len(commits), "commits")


def quantile(values, p):
    values = sorted(values)
    at = (len(values) - 1) * p
    lo, hi = math.floor(at), math.ceil(at)
    return values[lo] + (values[hi] - values[lo]) * (at - lo)


def trace_stability():
    from .fetch_four_turn_pilot import VOLUME

    destination = REPORT / "trace-diagnostics.json"
    saved = read(destination) if destination.exists() else {}
    state = read(
        OUT
        / (
            "training.json"
            if (OUT / "training.json").exists()
            else "training-live.json"
        )
    )

    def inspect(step):
        checkpoint = step["checkpoint"]
        if checkpoint in saved:
            if saved[checkpoint]["sha256"] != step["sha256"]:
                raise ValueError("Saved trace differs from the committed adapter")
            return checkpoint, saved[checkpoint]
        path = f"{ROOT.name}/training/A100-80GB/{checkpoint}/rollouts.json.gz"
        local = OUT / "checkpoint"
        use_local = (local / "receipt.json").exists() and read(local / "receipt.json")[
            "sha256"
        ] == step["sha256"]
        data = (
            (local / "rollouts.json.gz").open("rb")
            if use_local
            else io.BytesIO(b"".join(VOLUME.read_file(path)))
        )
        role_tokens = [0, 0]
        entropy_sum = [0.0, 0.0]
        reasons = Counter()
        actions = defaultdict(list)
        calls = 0
        with data, gzip.open(data, "rt") as f:
            for line in f:
                branch = json.loads(line)
                first = branch["samples"][0]["move"]
                terms = first.get("trade_action")
                key = (
                    (
                        terms["action"],
                        tuple(sorted(terms.get("give", []))),
                        tuple(sorted(terms.get("receive", []))),
                    )
                    if terms
                    else ("menu", first["action_id"])
                )
                actions[branch["root"]].append(key)
                for sample in branch["samples"]:
                    reasons[sample["reason_tokens"]] += 1
                    calls += len(sample["move"].get("tools", []))
                    for rnd in sample["rounds"]:
                        index = int(rnd["final"])
                        for segment in rnd["segments"]:
                            if len(segment["entropy"]) != len(segment["ids"]):
                                raise ValueError("Token entropy count mismatch")
                            role_tokens[index] += len(segment["ids"])
                            entropy_sum[index] += sum(segment["entropy"])
        if (
            sum(role_tokens) != step["updated_tokens"]
            or sum(reasons.values()) != step["decisions"]
            or len(actions) != 8
            or any(len(items) != 4 for items in actions.values())
        ):
            raise ValueError(f"Recorded training workload differs in {checkpoint}")
        distinct = [len(set(v)) for v in actions.values()]
        return checkpoint, dict(
            sha256=step["sha256"],
            tokens=role_tokens,
            entropy_sum=entropy_sum,
            reasoning_histogram=dict(reasons),
            diverse_initial=sum(n > 1 for n in distinct),
            distinct_initial=distinct,
            tool_calls=calls,
        )

    with ThreadPoolExecutor(max_workers=3) as workers:
        updates = dict(workers.map(inspect, state["updates"]))
    atomic(destination, updates)
    print(len(updates), "complete rollout archives verified")


def describe(values):
    return dict(
        min=min(values),
        median=median(values),
        mean=mean(values),
        p95=quantile(values, 0.95),
        max=max(values),
    )


def hardware(steps):
    with gzip.open(REPORT / "telemetry.json.gz", "rt") as f:
        raw = json.load(f)
    samples = raw["samples"]
    anchors = {int(k): v for k, v in raw["commits"].items()}
    # A forced post-commit stop can occur before W&B flushes the final scalar.
    # Modal's timestamped commit log provides an independently recorded anchor.
    log = OUT / "training-follow.log"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            if "committed checkpoint-" in line:
                stamp, rest = line.split(" committed checkpoint-", 1)
                anchors.setdefault(
                    int(rest.split()[0]), datetime.fromisoformat(stamp).timestamp()
                )
    branch_times = set()
    for path in (
        REPORT / "early-branches.log",
        REPORT / "timed-branches.log",
        OUT / "training-follow.log",
    ):
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            match = re.match(r"^(.+?) collected root (\d+) branch (\d+),", line)
            if match:
                branch_times.add(
                    (
                        datetime.fromisoformat(match[1]).timestamp(),
                        int(match[2]),
                        int(match[3]),
                    )
                )
    phases = defaultdict(list)
    endings_tail = []
    for i, step in enumerate(steps, 1):
        end = anchors[i]
        start = end - step["update_seconds"]
        collect = start + step["rollout_seconds"]
        fit = collect + step["fit_seconds"]
        branch_set = {
            (r, b): t for t, r, b in sorted(branch_times) if start - 5 <= t < fit
        }
        if len(branch_set) == 32:
            tail = max(0, collect - max(branch_set.values()))
            endings_tail.append(tail)
        for ts, gpu, memory, power in samples:
            if start <= ts <= end:
                phase = "rollout" if ts < collect else "fit" if ts < fit else "saving"
                phases[phase].append((gpu, memory / 2**30, power))
    phases["all"] = [x for key in ("rollout", "fit", "saving") for x in phases[key]]
    return dict(
        phase={
            k: dict(
                samples=len(v),
                gpu_busy_mean_pct=mean(x[0] for x in v),
                gpu_busy_median_pct=median(x[0] for x in v),
                gpu_vram_peak_gib=max(x[1] for x in v),
                power_w_mean=mean(x[2] for x in v),
            )
            for k, v in phases.items()
            if v
        },
        cadence_s=median(b[0] - a[0] for a, b in zip(samples, samples[1:])),
        telemetry_samples=len(samples),
        ending_tail=dict(updates=len(endings_tail), seconds=describe(endings_tail))
        if endings_tail
        else None,
    )


def relative_trend(rows):
    by_board = defaultdict(list)
    for u in rows:
        for b, y in u["board_differences"]:
            by_board[b].append((u["update"], y))

    def slope(values):
        x = mean(x for x, y in values)
        den = sum((i - x) ** 2 for i, v in values)
        return sum((i - x) * v for i, v in values) / den if den else 0

    groups = list(by_board.values())
    rng = random.Random(580421)
    sample = sorted(
        slope([r for b in rng.choices(groups, k=len(groups)) for r in b])
        for _ in range(10000)
    )
    return dict(
        updates=[r["update"] for r in rows],
        qwen=mean(r["reward"] for r in rows),
        ppo=mean(r["ppo"] for r in rows),
        difference=mean(r["difference"] for r in rows),
        slope=slope([r for g in groups for r in g]),
        slope_95=[sample[249], sample[9749]],
        boards=len(groups),
    )


def analyze():
    path = OUT / "training.json"
    steps = read(path if path.exists() else OUT / "training-live.json")["updates"]
    controls = read(OUT / "ppo-training-control.json")["roots"]
    target = set(read(OUT / "allocation.json")["targeted"])
    rows = []
    strata = defaultdict(list)
    for i, step in enumerate(steps, 1):
        roots = step["roots"]
        rewards = [mean(r["rewards"]) for r in roots]
        ppo = [controls[r["prompt_hash"]]["wins"] / 32 for r in roots]
        spreads = [max(r["rewards"]) - min(r["rewards"]) for r in roots]
        for root, r, p, spread in zip(roots, rewards, ppo, spreads, strict=True):
            kind = "search-selected" if root["prompt_hash"] in target else "ordinary"
            strata[kind].append((r, p, spread))
        rows.append(
            dict(
                update=i,
                reward=mean(rewards),
                ppo=mean(ppo),
                difference=mean(rewards) - mean(ppo),
                board_differences=[
                    (r["layout"], q - p)
                    for r, q, p in zip(roots, rewards, ppo, strict=True)
                ],
                informative=sum(v > 0 for v in spreads),
                reward_spread=mean(spreads),
                endings=sum(r["simulations"] for r in roots),
                continuation_wins=step["continuation_wins"],
                **{
                    k: step[k]
                    for k in (
                        "rollout_seconds",
                        "fit_seconds",
                        "update_seconds",
                        "updated_tokens",
                        "decisions",
                        "reference_kl",
                        "grad_norm",
                        "loss",
                        "logprob_mae",
                        "median_reasoning",
                        "p95_reasoning",
                        "mean_outstanding_requests",
                        "fraction_without_inference_requests",
                        "fraction_with_full_inference_queue",
                        "peak_outstanding_requests",
                    )
                },
            )
        )
    if len({r["prompt_hash"] for u in steps for r in u["roots"]}) != 8 * len(steps):
        raise ValueError("Training roots repeat")
    wall = sum(r["update_seconds"] for r in rows)
    rollout = sum(r["rollout_seconds"] for r in rows)
    fit = sum(r["fit_seconds"] for r in rows)
    tokens = sum(r["updated_tokens"] for r in rows)
    decisions = sum(r["decisions"] for r in rows)
    tied = [
        r["rewards"][0]
        for step in steps
        for r in step["roots"]
        if len(set(r["rewards"])) == 1
    ]
    summ = dict(
        updates=len(rows),
        roots=len(rows) * 8,
        layouts=len({h for r in rows for h, _ in r["board_differences"]}),
        branches=32 * len(rows),
        tokens=tokens,
        decisions=decisions,
        actual_endings=sum(r["endings"] for r in rows),
        logical_endings=1024 * len(rows),
        continuation_wins=sum(r["continuation_wins"] for r in rows),
        informative=sum(r["informative"] for r in rows),
        identical_branch_rewards=dict(
            total=len(tied),
            all_losses=tied.count(0),
            all_wins=tied.count(1),
            intermediate=sum(0 < v < 1 for v in tied),
        ),
        wall_h=wall / 3600,
        rollout_h=rollout / 3600,
        fit_h=fit / 3600,
        saving_h=(wall - rollout - fit) / 3600,
        rollout_frac=rollout / wall,
        fit_frac=fit / wall,
        tokens_per_sec=tokens / wall,
        decisions_per_h=decisions / (wall / 3600),
        minutes_per_update=describe([r["update_seconds"] / 60 for r in rows]),
        queue={
            k: sum(r[k] * r["rollout_seconds"] for r in rows) / rollout
            for k in (
                "mean_outstanding_requests",
                "fraction_without_inference_requests",
                "fraction_with_full_inference_queue",
            )
        },
        stability={
            k: dict(
                first=rows[0][k], last=rows[-1][k], **describe([r[k] for r in rows])
            )
            for k in (
                "reference_kl",
                "grad_norm",
                "loss",
                "logprob_mae",
                "median_reasoning",
                "p95_reasoning",
            )
        },
        strata={
            k: dict(
                roots=len(v),
                informative=sum(x[2] > 0 for x in v),
                mean_spread=mean(x[2] for x in v),
                qwen=mean(x[0] for x in v),
                ppo=mean(x[1] for x in v),
            )
            for k, v in strata.items()
        },
        last_five=relative_trend(rows[-5:]),
        full_trend=relative_trend(rows),
        mean_reward=mean(r["reward"] for r in rows),
        mean_control=mean(r["ppo"] for r in rows),
        hardware=hardware(steps),
    )
    records = read(REPORT / "trace-diagnostics.json")
    traces = [records[step["checkpoint"]] for step in steps]
    histogram = Counter()
    for t in traces:
        histogram.update({int(k): v for k, v in t["reasoning_histogram"].items()})
    all_reasons = sorted(histogram.elements())

    def nonfinal_entropy(group):
        return sum(t["entropy_sum"][0] for t in group) / sum(
            t["tokens"][0] for t in group
        )

    summ["trace_audit"] = dict(
        archives=len(traces),
        diverse_first_moves=sum(t["diverse_initial"] for t in traces),
        tool_calls=sum(t["tool_calls"] for t in traces),
        pooled_reasoning_median=median(all_reasons),
        pooled_reasoning_p95=quantile(all_reasons, 0.95),
        nonfinal_entropy_first_five=nonfinal_entropy(traces[:5]),
        nonfinal_entropy_last_five=nonfinal_entropy(traces[-5:]),
    )
    for r in rows:
        del r["board_differences"]
    REPORT.mkdir(exist_ok=True)
    atomic(REPORT / "profile.json", summ)
    with (REPORT / "updates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        json.dumps(
            {
                k: summ[k]
                for k in (
                    "updates",
                    "actual_endings",
                    "informative",
                    "wall_h",
                    "rollout_frac",
                    "fit_frac",
                    "queue",
                    "last_five",
                    "hardware",
                )
            }
        )
    )


def render_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = read(REPORT / "profile.json")
    results = read(REVIEW / "results.json")
    frozen = read(REVIEW / "frozen-checkpoint.json")["update"]
    with (REPORT / "updates.csv").open() as f:
        rows = list(csv.DictReader(f))
    x = [int(r["update"]) for r in rows]
    teal, blue, gray = "#11776F", "#33568A", "#697884"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": "#263540",
            "xtick.color": "#455661",
            "ytick.color": "#455661",
            "axes.edgecolor": "#A8B0B5",
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(12, 8.4), facecolor="white", layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.17])
    a = fig.add_subplot(grid[0, 0])
    b = fig.add_subplot(grid[0, 1])
    c = fig.add_subplot(grid[1, 0])
    inner = grid[1, 1].subgridspec(2, 1, hspace=0.13)
    k = fig.add_subplot(inner[0, 0])
    g = fig.add_subplot(inner[1, 0], sharex=k)
    for ax in (a, b, c, k, g):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E5E8", linewidth=0.75)
    for idx, (policy, label, color) in enumerate(
        (("sft", "SFT", gray), ("grpo", f"GRPO checkpoint {frozen}", teal))
    ):
        wins = results[policy + "_wins"]
        rate = 100 * results[policy + "_win_rate"]
        a.bar(idx, rate, width=0.52, color=color)
        a.text(
            idx,
            rate + 0.6,
            f"{rate:.0f}%  ({wins}/50)",
            ha="center",
            weight="bold",
            color=color,
        )
    a.set(
        xticks=[0, 1],
        xticklabels=["SFT", f"GRPO checkpoint {frozen}"],
        ylim=(0, 18),
        yticks=[0, 4, 8, 12, 16],
        ylabel="Games won (%)",
        title="Full games on 50 matched boards",
    )
    a.text(
        0.5,
        0.93,
        f"Paired gain {100 * results['paired_gain']:+.0f} pp   ·   95% interval {100 * results['ci_low']:+.0f} to {100 * results['ci_high']:+.0f} pp",
        transform=a.transAxes,
        ha="center",
        va="top",
        fontsize=9,
    )
    for key, label, color in (
        ("ppo", "Frozen PPO", gray),
        ("reward", "Qwen during training", teal),
    ):
        values = [100 * float(r[key]) for r in rows]
        smoothed = [mean(values[i - 4 : i + 1]) for i in range(4, len(values))]
        b.plot(x[4:], smoothed, color=color, lw=2.3, label=label)
    b.set(
        xlim=(1, len(rows) + 0.4),
        ylim=(0, max(55, 1.1 * max(b.lines[0].get_ydata()))),
        ylabel="Four-turn win reward (%)",
        xlabel="Training update",
        title="Same-position rewards, five-update mean",
    )
    b.legend(frameon=False, fontsize=9, loc="lower left")
    rr = [float(r["rollout_seconds"]) / 60 for r in rows]
    ff = [float(r["fit_seconds"]) / 60 for r in rows]
    overhead = [
        float(r["update_seconds"]) / 60 - ro - fi
        for r, ro, fi in zip(rows, rr, ff, strict=True)
    ]
    c.bar(x, rr, color=teal, width=0.77, label=f"Rollout {p['rollout_frac']:.0%}")
    c.bar(
        x, ff, bottom=rr, color=blue, width=0.77, label=f"Fitting {p['fit_frac']:.0%}"
    )
    c.bar(
        x, overhead, bottom=[r + f for r, f in zip(rr, ff)], color="#C8D1D4", width=0.77
    )
    c.set(
        ylabel="Minutes per update",
        xlabel="Training update",
        title="Where training time went",
        xlim=(0.2, len(rows) + 0.8),
        ylim=(0, 110),
    )
    c.legend(frameon=False, fontsize=9, loc="upper left", ncols=2)
    kl = [1000 * float(r["reference_kl"]) for r in rows]
    grad = [float(r["grad_norm"]) for r in rows]
    k.plot(x, kl, color=teal, lw=2, marker=".", ms=5)
    k.set(ylabel="KL (10⁻³ nats)", title="Divergence and gradient size")
    k.set_ylim(0.8 * min(kl), 1.13 * max(kl))
    k.tick_params(labelbottom=False)
    g.plot(x, grad, color=blue, lw=1.8, marker=".", ms=5)
    g.set(ylabel="Gradient norm", xlabel="Training update", ylim=(0, max(grad) * 1.17))
    for ax in (b, c, k, g):
        ax.set_xticks(sorted({1, 5, 10, 15, len(rows)}))
        ax.set_xlim(0.4, len(rows) + 0.6)
    for ax in (a, b, c, k):
        ax.set_title(
            ax.get_title(), loc="center", fontweight="bold", fontsize=12, pad=10
        )
    fig.suptitle("Four-turn GRPO on the A100", fontsize=19, fontweight="bold")
    fig.savefig(REPORT / "run-profile.png", dpi=160, facecolor="white")
    plt.close(fig)


def write_report():
    p = read(REPORT / "profile.json")
    held = read(REVIEW / "results.json")
    close = read(REVIEW / "training-closed.json")
    review = read(REVIEW / "complete.json")
    bill = read(OUT / "billing.json")

    def app_cost(paths):
        ids = {
            x
            for path in paths
            for x in re.findall(r"/(ap-[a-zA-Z0-9]+)", path.read_text(errors="replace"))
        }
        return sum(bill["by_app"][i] for i in ids)

    from_pilots = {r["object_id"] for r in read(ROOT / "billing-at-completion.json")}
    pilots = sum(bill["by_app"][i] for i in from_pilots)
    train_cost = app_cost([OUT / "training.log"])
    review_cost = app_cost(REVIEW.glob("*-service.log"))
    earlier_cost = app_cost((OUT / "evaluation").glob("*-service.log"))
    if (
        bill["missing"]
        or abs(train_cost + pilots + review_cost + earlier_cost - bill["total"]) > 0.02
    ):
        raise ValueError("Campaign charge categories are incomplete")
    z = ZoneInfo("America/New_York")

    def when(t):
        return datetime.fromtimestamp(t, z).strftime("%-I:%M %p")

    hw = p["hardware"]
    phases = hw["phase"]
    q = p["queue"]
    st = p["stability"]
    last = p["last_five"]
    full = p["full_trend"]
    targeted = p["strata"]["search-selected"]
    ordinary = p["strata"]["ordinary"]
    gap = held["paired_gain"] * 100
    costs = dict(
        pilots=pilots,
        training=train_cost,
        review=review_cost,
        earlier_sft=earlier_cost,
        total=bill["total"],
    )
    atomic(REPORT / "costs.json", costs)
    d = held["grpo_only"] + held["sft_only"]
    paired_p = min(
        1,
        2
        * sum(
            math.comb(d, i) for i in range(min(held["grpo_only"], held["sft_only"]) + 1)
        )
        / 2**d,
    )
    tail = hw["ending_tail"]
    profile_cost = train_cost / p["updates"]
    audit = p["trace_audit"]
    ties = p["identical_branch_rewards"]
    changes = read(REPORT / "weight-changes.json")
    game_metrics = {}
    board_scores = {}
    for arm in ("sft", "grpo"):
        lengths, calls, scores = [], 0, {}
        for file in (REVIEW / arm / "qwen").glob("*.json"):
            game = read(file)
            result = game["result"]
            key = (result["board"], result["seat"], result["episode_seed"])
            scores[key] = result["points"][result["seat"] - 1]
            for move in game["moves"]:
                if move["source"] == "qwen":
                    decision = move["decision"]
                    lengths.append(
                        sum(r["usage"]["output_tokens"] for r in decision["rounds"])
                    )
                    calls += len(decision["tools"])
        if (
            len(lengths) != held[arm]["qwen_decisions"]
            or len(scores) != held["boards"]
            or abs(mean(scores.values()) - held[arm]["mean_points"]) > 1e-9
        ):
            raise ValueError(
                f"Gameplay traces disagree with the evaluated {arm} results"
            )
        game_metrics[arm] = dict(
            median_output_tokens=median(lengths),
            p95_output_tokens=quantile(lengths, 0.95),
            tools_per_decision=calls / len(lengths),
        )
        board_scores[arm] = scores
    if board_scores["sft"].keys() != board_scores["grpo"].keys():
        raise ValueError("Victory point comparisons require identical fixtures")
    point_differences = [
        v - board_scores["sft"][key] for key, v in board_scores["grpo"].items()
    ]
    report = f"""# Four-turn GRPO evening results

Training stopped at **{close["checkpoint"]}** at {when(close["ended"])} Eastern on November 26. Its adapter and optimizer are saved. The 7 p.m. evaluation used the immutable **{review["checkpoint"]["checkpoint"]}** and finished at {when(review["finished"])} while training continued. The total posted Modal cost was **${bill["total"]:.2f}** of the $100 budget.

## Held-out play

| Policy | Terminal wins | Mean victory points | Completed trades |
| --- | ---: | ---: | ---: |
| SFT parent | {held["sft_wins"]}/50 ({held["sft_win_rate"]:.0%}) | {held["sft"]["mean_points"]:.2f} | {held["sft"]["completed_deals"]} |
| GRPO checkpoint {review["checkpoint"]["update"]} | {held["grpo_wins"]}/50 ({held["grpo_win_rate"]:.0%}) | {held["grpo"]["mean_points"]:.2f} | {held["grpo"]["completed_deals"]} |

The paired gain was **{gap:+.0f} percentage points**, with a 95% board-bootstrap interval of **{held["ci_low"] * 100:+.0f} to {held["ci_high"] * 100:+.0f} points**. GRPO alone won on {held["grpo_only"]} boards and SFT alone won on {held["sft_only"]}. The exact two-sided paired test gives \\(p={paired_p:.2f}\\). All 100 games reached terminal and passed replay verification. Both policies faced three frozen PPO traders on each of the same 50 unseen boards, with identical learner seat, PPO opening and seed. The four learner seats appeared 13, 12, 12 and 13 times. Both policies saw all resource hands.

GRPO finished with more victory points than SFT on {sum(d > 0 for d in point_differences)} boards, fewer on {sum(d < 0 for d in point_differences)}, and the same on {point_differences.count(0)}. Across held-out decisions, median total generated tokens were {game_metrics["grpo"]["median_output_tokens"]:.0f} for GRPO and {game_metrics["sft"]["median_output_tokens"]:.0f} for SFT, including reasoning, tool requests and final actions. They used {game_metrics["grpo"]["tools_per_decision"]:.2f} and {game_metrics["sft"]["tools_per_decision"]:.2f} tools per decision, respectively.

## How much the policy learned

The trainer made **{p["updates"]} optimizer updates** on {p["roots"]} unique decision roots from {p["layouts"]} board layouts. It generated {p["branches"]} four-turn branches, {p["decisions"]:,} Qwen decisions and {p["tokens"]:,} training tokens. It played {p["actual_endings"]:,} PPO endings. Another {(p["logical_endings"] - p["actual_endings"]) // 32} branches reached terminal before a PPO ending was needed.

Frozen PPO was separately replayed from each training root on the same sampled hidden world, dice stream and 32 ending seeds. Across the last five updates ({last["updates"][0]}–{last["updates"][-1]}), Qwen averaged **{last["qwen"]:.1%}** win reward versus PPO’s **{last["ppo"]:.1%}**. The slope of that gap was **{last["slope"] * 100:+.2f} points per update** (95% layout-bootstrap interval {last["slope_95"][0] * 100:+.2f} to {last["slope_95"][1] * 100:+.2f}). Over all {p["updates"]} updates the slope was **{full["slope"] * 100:+.2f} points per update** (95% interval {full["slope_95"][0] * 100:+.2f} to {full["slope_95"][1] * 100:+.2f}). These rewards describe the policy generating each update. Each update used new positions. The held-out games are the direct SFT comparison.

Search-selected roots gave different rewards across branches on **{targeted["informative"]}/{targeted["roots"]}** positions, versus **{ordinary["informative"]}/{ordinary["roots"]}** ordinary positions. Their mean best-to-worst branch reward spreads were **{targeted["mean_spread"] * 100:.1f}** and **{ordinary["mean_spread"] * 100:.1f}** percentage points. These spreads include rollout noise. The two sets also differed in difficulty. Frozen PPO’s mean win reward was {targeted["ppo"]:.1%} on search-selected roots and {ordinary["ppo"]:.1%} on ordinary roots. Across both sets, {ties["total"]} roots gave all four branches identical rewards and therefore zero reward advantage. Of those, {ties["all_losses"]} were all losses and {ties["all_wins"]} were all wins.

## Training profile

| Phase | Hours | Share of measured update time | Mean A100 busy | Mean GPU power |
| --- | ---: | ---: | ---: | ---: |
| Generate four Qwen turns and score PPO endings | {p["rollout_h"]:.2f} | {p["rollout_frac"]:.1%} | {phases["rollout"]["gpu_busy_mean_pct"]:.1f}% | {phases["rollout"]["power_w_mean"]:.0f} W |
| Fit the adapter | {p["fit_h"]:.2f} | {p["fit_frac"]:.1%} | {phases["fit"]["gpu_busy_mean_pct"]:.1f}% | {phases["fit"]["power_w_mean"]:.0f} W |
| Save and other update overhead | {p["saving_h"]:.2f} | {p["saving_h"] / p["wall_h"]:.1%} | {phases["saving"]["gpu_busy_mean_pct"]:.1f}% | {phases["saving"]["power_w_mean"]:.0f} W |

The {p["updates"]} updates took {p["wall_h"]:.2f} hours. Mean duration was {p["minutes_per_update"]["mean"]:.1f} minutes, with a range of {p["minutes_per_update"]["min"]:.1f}–{p["minutes_per_update"]["max"]:.1f}. End-to-end throughput was {p["tokens_per_sec"]:.1f} training tokens per second and {p["decisions_per_h"]:.0f} learner decisions per hour. Training cost averaged ${profile_cost:.2f} per committed update.

Inference averaged **{q["mean_outstanding_requests"]:.2f} pending requests** for 24 vLLM sequence slots. The queue was empty for {q["fraction_without_inference_requests"]:.1%} of rollout time and reached capacity for {q["fraction_with_full_inference_queue"]:.1%}. Across {phases["all"]["samples"]:,} W&B device samples at a median {hw["cadence_s"]:.0f}-second interval, the A100 was busy {phases["all"]["gpu_busy_mean_pct"]:.1f}% overall. Peak GPU memory allocation was {phases["all"]["gpu_vram_peak_gib"]:.1f} GiB. The phase boundaries use commit timestamps and the trainer’s phase durations.

After the last Qwen branch finished, the remaining PPO endings and bookkeeping took a median {tail["seconds"]["median"]:.1f} seconds across {tail["updates"]} fully timestamped updates. The scheduler submitted endings as each branch finished, allowing them to run alongside generation. This tail measures only unoverlapped work. CPU planning inside the rollout and individual decoding kernels were not timed separately.

## GRPO stability

| Metric | First | Last | Observed range |
| --- | ---: | ---: | ---: |
| Sampled KL to frozen SFT, nats | {st["reference_kl"]["first"]:.5f} | {st["reference_kl"]["last"]:.5f} | {st["reference_kl"]["min"]:.5f}–{st["reference_kl"]["max"]:.5f} |
| Gradient norm before clipping | {st["grad_norm"]["first"]:.4f} | {st["grad_norm"]["last"]:.4f} | {st["grad_norm"]["min"]:.4f}–{st["grad_norm"]["max"]:.4f} |
| Mean absolute behavior log-probability error, checked segment | {st["logprob_mae"]["first"]:.4f} | {st["logprob_mae"]["last"]:.4f} | {st["logprob_mae"]["min"]:.4f}–{st["logprob_mae"]["max"]:.4f} |

All committed losses and gradient norms were finite. No update reached the gradient clipping threshold of 1.0. The behavior log-probability check covered the first packed segment per update, with an acceptance threshold of 0.08. KL was measured on the sampler’s recorded token support before the optimizer step. The token-level PPO ratio clipping fraction was not saved. Per-update median reasoning length ranged from {st["median_reasoning"]["min"]:.0f} to {st["median_reasoning"]["max"]:.0f} tokens, and the per-update 95th percentile ranged from {st["p95_reasoning"]["min"]:.0f} to {st["p95_reasoning"]["max"]:.0f}.

Direct comparison of the saved weights confirmed that {changes["sft"]["tensors_changed"]} of {changes["sft"]["tensors"]} adapter tensors changed from SFT. The relative L2 change was {changes["sft"]["relative_l2"]:.3%} from SFT to the final checkpoint and {changes["evaluated"]["relative_l2"]:.3%} from the evaluated checkpoint to the final checkpoint.

The {audit["archives"]} saved rollout archives matched the optimizer’s token and decision counts. Across all decisions, median reasoning was {audit["pooled_reasoning_median"]:.0f} tokens and the 95th percentile was {audit["pooled_reasoning_p95"]:.0f}. At {audit["diverse_first_moves"]}/{p["roots"]} roots, the four branches sampled at least two different first moves. Token-weighted entropy on non-final response rounds was {audit["nonfinal_entropy_first_five"]:.3f} nats in the first five updates and {audit["nonfinal_entropy_last_five"]:.3f} in the last five. These windows used different roots.

The setup used synchronous flat GRPO, a learning rate of \\(3 \\times 10^{{-6}}\\), a reference KL coefficient of 0.02 and a clipping ratio parameter of 0.2. Four branches shared one starting position. Credit was centered within each group and spread across the sampled tokens of the four-turn trajectory. The run provides {p["roots"]} group comparisons for about {p["tokens"] / 1e6:.2f} million trained tokens.

## Next steps

1. Keep SFT as the comparison policy. The one-win edge leaves a meaningful gain and a loss both plausible, and the final checkpoint has no separate full-game evaluation.
2. On fixed development roots with independently verified move-value differences, compare SFT and checkpoint {review["checkpoint"]["update"]} on which moves they choose. If action ranking stays flat, test a one-decision credit assignment ablation against the four-turn version under a matched budget. Preserve the held-out games for a subsequent gameplay check.
3. For throughput, pilot more independent environments per frozen policy version and batch the waiting Qwen requests. Measure informative roots and optimizer updates per GPU-dollar. The fitting phase already kept the GPU busy. Measure before changing the number of PPO endings.

## Cost and artifacts

| Modal work | Posted cost |
| --- | ---: |
| Original GPU pilots | ${pilots:.2f} |
| Production training | ${train_cost:.2f} |
| Paused SFT evaluation | ${earlier_cost:.2f} |
| Evening paired evaluation services | ${review_cost:.2f} |
| Total | **${bill["total"]:.2f}** |

[W&B run](https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{RUN_ID}) · [Training figure](run-profile.png) · [Per-update data](updates.csv) · [Paired fixtures](../evening-review/paired-fixtures.csv) · [Profile measurements](profile.json) · [Evaluated checkpoint](../evening-review/frozen-checkpoint.json) · [Final checkpoint](../checkpoint/receipt.json) · [Resume verification](resume-check.json)
"""
    (REPORT / "report.md").write_text(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=(
            "capture",
            "analyze",
            "plot",
            "report",
            "traces",
            "verify-resume",
            "weight-changes",
        ),
    )
    action = parser.parse_args().action
    {
        "capture": capture,
        "traces": trace_stability,
        "analyze": analyze,
        "plot": render_figure,
        "report": write_report,
        "verify-resume": verify_resume,
        "weight-changes": weight_changes,
    }[action]()
