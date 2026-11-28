"""Align W&B hardware samples with the rollout and update timers for completed batches."""

from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rl_research.procedural.protocol import read, atomic

RUN = Path(__file__).resolve().parents[1] / "results/qwen4p-trl-8h-v1"
COLORS = {"rollout": "#287783", "fit": "#aa5230"}


def summarize(arm):
    records = sorted(
        [r for r in read(RUN / f"profile-{arm}-metrics.json") if "batch_seconds" in r],
        key=lambda r: r["updates"],
    )
    system = read(RUN / f"profile-{arm}-system.json")
    between = [
        b["_timestamp"] - a["_timestamp"] - b["batch_seconds"]
        for a, b in zip(records, records[1:])
    ]
    padding = median(x for x in between if 0 <= x < 30)
    series = {"rollout": [], "fit": []}
    for b in records:
        end = b["_timestamp"] - padding
        boundary = end - b["update_seconds"]
        for stage, lo, hi in (
            ("rollout", end - b["batch_seconds"], boundary),
            ("fit", boundary, end),
        ):
            series[stage].extend(
                row
                for row in system
                if lo + 15 <= row["_timestamp"] <= hi - 15 and "system.gpu.0.gpu" in row
            )
    fields = {
        "gpu_busy_percent": "system.gpu.0.gpu",
        "power_watts": "system.gpu.0.powerWatts",
        "gpu_memory_allocated_percent": "system.gpu.0.memoryAllocated",
    }
    stages = {
        stage: {
            "samples": len(data),
            **{k: float(np.mean([x[col] for x in data])) for k, col in fields.items()},
        }
        for stage, data in series.items()
    }
    stages["updates"] = len(records)
    stages["rollout_fraction"] = sum(b["rollout_seconds"] for b in records) / sum(
        b["batch_seconds"] for b in records
    )
    return records, series, stages


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.8), layout="constrained")
    result = {}
    matched = []
    names = ["Flat RL", "Shallow TreeRL"]
    for i, arm in enumerate(("flat", "tree")):
        records, series, result[arm] = summarize(arm)
        matched.append(records)
        for j, stage in enumerate(("rollout", "fit")):
            x = i + (j - 0.5) * 0.34
            y = result[arm][stage]["gpu_busy_percent"]
            axes[0].bar(
                x,
                y,
                width=0.30,
                color=COLORS[stage],
                label={"rollout": "Rollout collection", "fit": "Gradient update"}[stage]
                if not i
                else None,
            )
            axes[0].text(x, y + 2, f"{y:.0f}%", ha="center", fontsize=10)
    n = min(len(r) for r in matched)
    for i, r in enumerate(matched):
        alt = 0
        for stage, k in (("rollout", "rollout_seconds"), ("fit", "update_seconds")):
            size = np.mean([v[k] for v in r[:n]]) / 60
            axes[1].bar(i, size, bottom=alt, color=COLORS[stage], width=0.52)
            axes[1].text(
                i,
                alt + size / 2,
                f"{size:.1f} min",
                ha="center",
                va="center",
                color="white",
            )
            alt += size
    axes[0].set(
        ylabel="GPU utilization (%)",
        ylim=(0, 110),
        title="GPU activity within each phase",
    )
    axes[1].set(
        ylabel="Minutes per 32-position batch", title=f"First {n} matched updates"
    )
    for ax in axes:
        ax.set_xticks([0, 1], names)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.16)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    atomic(RUN / "profile-summary.json", result)
    fig.savefig(RUN / "training-profile.png", dpi=180)
    print(result)


if __name__ == "__main__":
    main()
