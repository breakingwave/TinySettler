"""Render one matched-board win-rate chart for the BC, heuristic PPO, and self-play stages."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter


def plot(data_file):
    with data_file.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    by_depth = {
        d: sorted(
            (r for r in records if int(r["depth"]) == d),
            key=lambda r: int(r["transitions"]),
        )
        for d in (2, 3)
    }
    x = [int(r["transitions"]) / 1e6 for r in by_depth[2]]
    assert x == [int(r["transitions"]) / 1e6 for r in by_depth[3]]
    assert x == sorted(set(x)) and x[0] == 0
    last_heuristic = max(
        i for i, r in enumerate(by_depth[2]) if r["stage"] == "PPO vs heuristic"
    )
    change = x[last_heuristic]
    end = x[-1]
    ink, muted, grid = "#1a2e35", "#52636a", "#dce4e5"
    fig, ax = plt.subplots(figsize=(11.8, 6.4))
    fig.subplots_adjust(left=0.086, right=0.845, bottom=0.188, top=0.782)
    fig.text(
        0.086,
        0.953,
        "Win rate from behavior cloning to self-play",
        fontsize=22,
        weight="bold",
        color=ink,
        va="top",
    )
    fig.text(
        0.086,
        0.877,
        "10,000 games per checkpoint against each AlphaBeta depth, on the same 5,000 boards with both seats tested.",
        fontsize=10.8,
        color=muted,
        va="top",
    )
    ax.set_xlim(-1.2, end + 1.2)
    lower = 5 * int(min(float(r["low95"]) for r in records) // 5)
    upper = 5 * (1 + int(max(float(r["high95"]) for r in records) // 5))
    ax.set_ylim(lower, upper)
    ax.axvspan(change, end + 1.2, color="#f2f6f5", zorder=0)
    ax.axvline(change, color="#899e9f", lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=grid, lw=0.75)
    for position, label in (
        (change / 2, "PPO trained against AlphaBeta"),
        ((change + end) / 2, "Self-play PPO"),
    ):
        ax.text(
            position,
            1.035,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=11,
            color=ink,
            weight="semibold",
        )
    colors = {2: "#006c78", 3: "#b1532b"}
    markers = {2: "o", 3: "^"}
    final_values = {d: float(rows[-1]["win_pct"]) for d, rows in by_depth.items()}
    label_y = dict(final_values)
    upper_depth, lower_depth = sorted(label_y, key=label_y.get, reverse=True)
    gap = max(0, 2.25 - (label_y[upper_depth] - label_y[lower_depth])) / 2
    label_y[upper_depth] += gap
    label_y[lower_depth] -= gap
    for depth, rows in by_depth.items():
        y = [float(r["win_pct"]) for r in rows]
        low = [float(r["low95"]) for r in rows]
        high = [float(r["high95"]) for r in rows]
        col = colors[depth]
        ax.fill_between(x, low, high, color=col, alpha=0.095, lw=0, zorder=1)
        ax.plot(x, y, color=col, lw=1.9, solid_capstyle="round", zorder=2)
        ax.scatter(
            x[1:],
            y[1:],
            s=20,
            marker=markers[depth],
            facecolor=col,
            edgecolor="white",
            lw=0.55,
            zorder=3,
        )
        ax.scatter(
            x[0],
            y[0],
            marker="D",
            s=36,
            facecolor=col,
            edgecolor="white",
            lw=0.65,
            zorder=4,
            clip_on=False,
        )
        ax.annotate(
            f"Depth {depth}   {y[-1]:.2f}%",
            xy=(end, y[-1]),
            xytext=(end + 2.1, label_y[depth]),
            va="center",
            ha="left",
            fontsize=11,
            color=col,
            weight="bold",
            arrowprops=dict(arrowstyle="-", lw=0.8, color=col, shrinkA=2, shrinkB=3),
            annotation_clip=False,
        )
    bc_y = min(float(by_depth[d][0]["win_pct"]) for d in by_depth)
    ax.annotate(
        "BC",
        xy=(0, bc_y),
        xytext=(2.4, bc_y - 2.3),
        color=ink,
        fontsize=10,
        weight="bold",
        arrowprops=dict(arrowstyle="-", lw=0.9, color=muted, shrinkA=1, shrinkB=4),
    )
    parent_version = int(by_depth[2][last_heuristic]["checkpoint"])
    ax.text(
        change - 1.1,
        lower + 1.25,
        f"Checkpoint {parent_version:,}",
        ha="right",
        color=muted,
        fontsize=9,
    )
    ax.set_xticks(range(0, int(end) + 1, 20))
    ax.set_yticks(range(int(lower), int(upper) + 1, 5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
    ax.set_xlabel(
        "Cumulative PPO training transitions (millions)",
        labelpad=10,
        fontsize=11.5,
        color=ink,
    )
    ax.set_ylabel("Win rate", labelpad=9, fontsize=11.5, color=ink)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b2c1c3")
    ax.tick_params(axis="both", length=0, pad=6, colors=muted, labelsize=10)
    fig.text(
        0.086,
        0.046,
        "Bands show pointwise 95% board-bootstrap intervals. BC is plotted at zero PPO transitions.",
        fontsize=9.4,
        color=muted,
    )
    fig.savefig(data_file.with_name("bc-ppo-selfplay.png"), dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_file", type=Path)
    plot(parser.parse_args().data_file)
