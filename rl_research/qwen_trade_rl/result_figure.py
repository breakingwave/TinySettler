"""Plot the fixed-position learning checks and matched terminal-game evaluation."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rl_research.procedural.protocol import read

RUN = Path(__file__).resolve().parents[1] / "results/qwen4p-trl-8h-v1"


def main():
    results = read(RUN / "evaluation/results.json")["arms"]
    colors = {"flat": "#146a75", "tree": "#b35428"}
    hours = sorted(
        int(p.stem.rsplit("-", 1)[1]) for p in RUN.glob("development-paired-*.json")
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4.3), layout="constrained")
    left.axhline(0, color="#777777", linestyle="--", linewidth=1)
    for arm, offset in (("flat", -0.035), ("tree", 0.035)):
        checks = [
            read(RUN / f"development-paired-{h}.json")[arm + "_vs_sft"]["all"]
            for h in hours
        ]
        gains = np.array([0] + [100 * r["gain"] for r in checks])
        lo = np.array([0] + [100 * r["interval"][0] for r in checks])
        hi = np.array([0] + [100 * r["interval"][1] for r in checks])
        left.errorbar(
            np.array([0] + hours) + offset,
            gains,
            yerr=np.stack([gains - lo, hi - gains]),
            fmt="o-",
            color=colors[arm],
            capsize=4,
            label=("Flat RL" if arm == "flat" else "Shallow TreeRL"),
        )
    left.set(
        title="Development move quality",
        xlabel="Training window (hours)",
        ylabel="Paired gain over SFT (percentage points)",
        xticks=[0] + hours,
    )
    left.legend(frameon=False, fontsize=9)
    policies = ["parent", "adapted", "kimi", "ppo", "flat", "tree"]
    names = [
        "Parent Qwen",
        "Trade-SFT Qwen",
        "Kimi",
        "PPO with trading",
        "Flat RL",
        "Shallow TreeRL",
    ]
    for i, (arm, name) in enumerate(zip(policies, names, strict=True)):
        j = len(policies) - 1 - i
        wins = results[arm]["wins"]
        games = results[arm]["games"]
        right.barh(j, 100 * wins / games, color=colors.get(arm, "#9aabb0"), height=0.6)
        right.text(
            100 * wins / games + 1,
            j,
            f"{wins}/{games}  ({100 * wins / games:.1f}%)",
            va="center",
            fontsize=9,
        )
    xmax = max(100 * r["win_rate"] for r in results.values())
    right.set(
        yticks=range(len(names)),
        yticklabels=list(reversed(names)),
        xlim=(0, max(31, xmax + 17)),
        xlabel="Games won (%)",
        title="Same 14 test fixtures",
    )
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    left.grid(axis="y", alpha=0.2)
    right.grid(axis="x", alpha=0.18)
    fig.savefig(RUN / "evaluation/learning-and-gameplay.png", dpi=170)


if __name__ == "__main__":
    main()
