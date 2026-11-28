"""Labeled four-player monitoring and independent evaluation figures."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

INK = "#1c3038"
MUTED = "#516670"
COLORS = {2: "#006c77", 3: "#ad502e"}
MARKERS = {2: "o", 3: "^"}
STAGES = ("Behavior cloning", "PPO against heuristics", "Self-play PPO")
FILLS = ("#fbf5e8", "#eef5fa", "#eaf5f1")


def read(path):
    return json.loads(path.read_text())


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a9b7bd")
    ax.tick_params(axis="both", length=0, pad=5, labelsize=9, colors=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.7, color="#d3dedf")
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.axhline(0.25, lw=0.85, color="#89989b", ls=(0, (3, 3)), zorder=1)


def title(fig, main, sub):
    fig.text(
        0.065, 0.96, main, ha="left", va="top", weight="bold", fontsize=21, color=INK
    )
    fig.text(0.065, 0.893, sub, ha="left", va="top", fontsize=11, color=MUTED)


def plot_monitor(path, output, result):
    mon = path / "monitor"
    rec = [read(f) for f in mon.glob("*.score.json")]
    epoch_dir = output / "bc-replay"
    bc = sorted(
        [read(f) for f in epoch_dir.glob("bc-epoch-*.score.json")],
        key=lambda r: r["epoch"],
    )
    assert [r["epoch"] for r in bc] == [1, 2, 3]
    n = result["checkpoints"]["bc"]["labels"]
    bc4 = next(r for r in rec if r["stage"] == "bc")
    bc.append(dict(bc4, epoch=4, teacher_examples=4 * n))
    ppo = [dict(bc4, transitions=0)] + sorted(
        (r for r in rec if r["stage"] == "ppo"), key=lambda r: r["transitions"]
    )
    sp = sorted(
        (r for r in rec if r["stage"] == "self"), key=lambda r: r["transitions"]
    )
    assert sp[0]["sha256"] == result["checkpoints"]["ppo"]["sha256"]
    panels = [
        (bc, "teacher_examples", 7.7),
        (ppo, "transitions", 73),
        (sp, "transitions", 119),
    ]
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 7.25),
        sharey=True,
        sharex="col",
        gridspec_kw=dict(width_ratios=[2.6, 5.6, 4.55]),
    )
    fig.subplots_adjust(
        left=0.065, right=0.98, bottom=0.22, top=0.78, wspace=0.055, hspace=0.17
    )
    title(
        fig,
        "Four-player win rate across training",
        "Monitoring panel  ·  1,000 boards  ·  4,000 games per heuristic depth at each checkpoint",
    )
    for col, (rows, key, limit) in enumerate(panels):
        x = np.array([r[key] / 1e6 for r in rows])
        selected = result["checkpoints"][("bc", "ppo", "self")[col]]["sha256"]
        for i, depth in enumerate((2, 3)):
            ax = axes[i, col]
            style(ax)
            ax.set_facecolor(FILLS[col])
            y = np.array([r[f"d{depth}"] for r in rows])
            color = COLORS[depth]
            ax.plot(x, y, color=color, lw=1.9, marker=MARKERS[depth], ms=5.1, zorder=3)
            for j, (xx, yy, r) in enumerate(zip(x, y, rows)):
                if r["sha256"] == selected:
                    ax.scatter(
                        xx,
                        yy,
                        marker="o",
                        s=110,
                        facecolors="none",
                        edgecolors=color,
                        lw=1,
                        zorder=4,
                    )
                above = col != 1 or j % 2 == 0
                ax.annotate(
                    f"{yy:.2%}",
                    (xx, yy),
                    xytext=(0, 7 if above else -9),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if above else "top",
                    color=color,
                    fontsize=8.5,
                    weight="medium",
                    bbox=dict(facecolor=FILLS[col], edgecolor="none", pad=0.4),
                )
            ax.set_xlim(-limit * 0.066, limit)
            ax.set_xticks(x, [f"{tick:.2f}" if tick else "0" for tick in x])
            ax.tick_params(axis="x", labelsize=8.3)
            ax.set_ylim(0.035, 0.52)
            ax.set_yticks([0.10, 0.20, 0.30, 0.40, 0.50])
            if col == 0:
                ax.set_ylabel(
                    f"Depth {depth} win rate", fontsize=11, weight="bold", color=color
                )
            if i == 0:
                ax.set_title(STAGES[col], weight="bold", fontsize=13, color=INK, pad=10)
            if i == 1:
                ax.set_xlabel(
                    (
                        "Teacher examples processed (M)"
                        if col == 0
                        else "Learner transitions (M)"
                    ),
                    fontsize=10,
                    labelpad=8,
                    color=INK,
                )
    fig.text(
        0.065,
        0.092,
        "The x-axis restarts at each stage. BC used 1.745M teacher decisions per pass. Circles outline the checkpoints selected for final evaluation.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.065,
        0.052,
        "Self-play started from the 61.30M-transition heuristic PPO checkpoint. The dotted line marks the four-seat reference (25%).",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(
        output / "monitor-win-rates-by-transitions.png", dpi=160, facecolor="white"
    )
    plt.close(fig)


def plot_final(output, result):
    cp = result["checkpoints"]
    x = (
        np.cumsum(
            [
                4 * cp["bc"]["labels"],
                cp["ppo"]["transitions"],
                cp["self"]["transitions"],
            ]
        )
        / 1e6
    )
    fig, ax = plt.subplots(figsize=(12.9, 6.35))
    fig.subplots_adjust(left=0.085, right=0.91, bottom=0.22, top=0.77)
    title(
        fig,
        "Four-player win rate on independent boards",
        "Final evaluation  ·  128 boards  ·  512 games per checkpoint and opponent depth",
    )
    style(ax)
    ax.set_xlim(-2, x[-1] + 5.5)
    ax.set_ylim(0.015, 0.56)
    ax.set_yticks(np.arange(0.1, 0.6, 0.1))
    ax.set_ylabel("Win rate", color=INK)
    short = ("BC", "PPO against heuristics", "Self-play PPO")
    for k, (a, b) in enumerate(zip([0, *x[:-1]], x)):
        ax.axvspan(a, b, color=FILLS[k], zorder=0)
        ax.text(
            (a + b) / 2,
            1.035,
            short[k],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            weight="bold",
            color=INK,
            fontsize=11,
        )
        if k < 2:
            ax.axvline(b, color="#98aaac", lw=0.85, ls=(0, (3, 3)))
    for d in (2, 3):
        pts = [
            result["depths"][str(d)]["stats"][k]["raw"] for k in ("bc", "ppo", "self")
        ]
        y = np.array([m["rate"] for m in pts])
        ci = np.array([m["ci95"] for m in pts])
        ax.errorbar(
            x,
            y,
            yerr=[y - ci[:, 0], ci[:, 1] - y],
            color=COLORS[d],
            marker=MARKERS[d],
            lw=1.8,
            elinewidth=1.15,
            capsize=4,
            ms=6,
            label=f"Depth {d}",
            zorder=3,
        )
        for xx, yy, bounds in zip(x, y, ci):
            ax.annotate(
                f"{yy:.2%}",
                (xx, bounds[1] if d == 2 else bounds[0]),
                xytext=(0, 5 if d == 2 else -5),
                textcoords="offset points",
                ha="center",
                va="bottom" if d == 2 else "top",
                color=COLORS[d],
                fontsize=10,
                weight="bold",
            )
    ax.set_xticks(x, [f"{xx:.2f}M" for xx in x])
    ax.set_xlabel(
        "Cumulative training examples along the selected checkpoints’ lineage",
        labelpad=9,
        color=INK,
    )
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)
    fig.text(
        0.085,
        0.095,
        "BC counts teacher examples processed across four passes. Later stages add learner transitions up to each selected checkpoint.",
        fontsize=9.5,
        color=MUTED,
    )
    fig.text(
        0.085,
        0.055,
        "Error bars show 95% board-bootstrap intervals. The dotted horizontal line marks 25%.",
        fontsize=9.5,
        color=MUTED,
    )
    fig.savefig(
        output / "final-win-rates-by-transitions.png", dpi=165, facecolor="white"
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    path = parser.parse_args().run
    out = path / "labeled-charts"
    result = read(path / "results.json")
    plot_final(out, result)
    plot_monitor(path, out, result)
