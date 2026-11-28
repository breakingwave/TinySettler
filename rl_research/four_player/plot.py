import sys, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def plot(path):
    result = json.loads((path / "results.json").read_text())
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    for d, offset, color in [("2", -0.055, "#006d77"), ("3", 0.055, "#a64d26")]:
        stats = result["depths"][d]["stats"]
        points = [stats[k]["raw"] for k in ("bc", "ppo", "self")]
        y = np.array([p["rate"] for p in points])
        ci = np.array([p["ci95"] for p in points])
        ax.errorbar(
            np.arange(3) + offset,
            y,
            yerr=[y - ci[:, 0], ci[:, 1] - y],
            color=color,
            label="Depth " + d,
            marker="o",
            lw=2,
            capsize=4,
        )
    ax.axhline(0.25, ls=":", color="#687780", label="Symmetric reference (25%)")
    ax.set_xticks(range(3), ["Behavior cloning", "PPO vs. heuristics", "Self-play PPO"])
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_ylabel("Terminal win rate")
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(bottom=0)
    ax.set_title(
        "Four-player Catan against three frozen heuristics", loc="left", weight="bold"
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    fig.text(
        0.11,
        0.035,
        "128 held-out boards × 4 seats per opponent depth. Bars show 95% board-bootstrap intervals.",
        fontsize=9,
    )
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(path / "win-rates.png", dpi=170)
    plt.close(fig)

    directory = path / "monitor"
    records = [json.loads(p.read_text()) for p in directory.glob("*.score.json")]
    fig, ax = plt.subplots(figsize=(9, 4.9))
    colors = {2: "#006d77", 3: "#a64d26"}
    ppo_end = result["checkpoints"]["ppo"]["training"]["seconds"] / 60
    for d, color in colors.items():
        for stage in ("ppo", "self"):
            rows = sorted(
                (
                    r
                    for r in records
                    if r["stage"] == stage or stage == "ppo" and r["stage"] == "bc"
                ),
                key=lambda r: r["minute"],
            )
            x = [r["seconds"] / 60 + (ppo_end if stage == "self" else 0) for r in rows]
            ax.plot(
                x,
                [r[f"d{d}"] for r in rows],
                color=color,
                marker="o",
                lw=1.8,
                label=f"Depth {d}" if stage == "ppo" else None,
            )
    ax.axvline(ppo_end, color="#77858a", ls=":", lw=1)
    ax.axhline(0.25, color="#77858a", ls=":", lw=1)
    ax.text(ppo_end, 0.99, "  Self-play", transform=ax.get_xaxis_transform(), va="top")
    ax.set_title("Four-player monitoring win rates", loc="left", weight="bold")
    ax.set_xlabel("Cumulative active PPO training time (minutes)")
    ax.set_ylabel("Win rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    fig.text(
        0.11,
        0.035,
        "8,000 games per checkpoint on 1,000 fixed monitoring boards. BC is shown at minute zero.",
        fontsize=9,
    )
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(path / "monitor-win-rates.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
