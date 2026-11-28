"""Score the frozen heads and plot the selection winners on separate test boards."""

import gzip
import hashlib
import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "value-mc-20261127"
REFERENCE = {
    "duel": "selfplay-mac-60pct-20261119T1435Z/selfplay-final.pt",
    "four": "four-player-mac-20261123/monitor/self-060.pt",
    "dense": "four-player-grpo-opponent-arm1-20261127/plus-180min/turn-points-win/final.pt",
}


def short_name(path):
    path = Path(path)
    if path.name == "final.pt":
        if path.parents[1].name.startswith("plus-"):
            return "Dense PPO · " + path.parents[1].name[5:8].lstrip("0") + " min"
        return path.parents[1].name
    return path.name.split(".pt")[0]


def read_rows(mode):
    with gzip.open(OUT / f"{mode}-roots.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    assert len({row["board"] for row in rows}) == len(rows)
    for row in rows:
        if "winners" in row:
            assert len(row["winners"]) == 16 and min(row["winners"]) >= 0
            assert max(row["winners"]) < (2 if mode == "duel" else 4)
    return rows


def audit_layouts(rows, mode):
    folders = (
        ["procedural-20261119T0448Z", "selfplay-mac-60pct-20261119T1435Z"]
        if mode == "duel"
        else ["four-player-mac-20261123", "four-player-trade-head-20261124T2325Z"]
    )
    for folder in folders:
        table, field = (
            ("layouts", "fingerprint") if mode == "duel" else ("boards", "fp")
        )
        path = RESULTS / folder / (table + ".sqlite")
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
            assert all(
                db.execute(
                    f"select 1 from {table} where {field}=?", (r["board"],)
                ).fetchone()
                is None
                for r in rows
            )


def labels(rows, group):
    if group == "dense":
        return np.array([r["returns"] for r in rows])
    return np.array([np.array(r["winners"]) == r["seat"] for r in rows], dtype=float)


def stats(pred, outcomes):
    mc = outcomes.mean(axis=1)
    return dict(
        n=len(pred),
        predicted=pred.mean(),
        observed=mc.mean(),
        bias=(pred - mc).mean(),
        correlation=np.corrcoef(pred, mc)[0, 1],
        mc_rmse=np.sqrt(np.mean((pred - mc) ** 2)),
        mse=np.mean((pred[:, None] - outcomes) ** 2),
    )


def score(mode, group, rows):
    sel, test = (
        [r for r in rows if r["split"] == split and "winners" in r]
        for split in ("selection", "test")
    )
    y_sel, y = labels(sel, group), labels(test, group)
    names = sorted(sel[0][group])
    ranking = {}
    for name in names:
        pred = np.array([r[group][name] for r in sel])
        ranking[name] = ((pred[:, None] - y_sel) ** 2).mean()
    selected = min(ranking, key=ranking.get)
    pred = np.array([r[group][selected] for r in test])
    reference = np.array([r[group][REFERENCE[group]] for r in test])
    mc = y.mean(axis=1)
    rng = np.random.default_rng(192028)
    draws = rng.integers(len(test), size=(4000, len(test)))
    metric = stats(pred, y)
    phase_labels = np.array([r["phase"] for r in test])
    phase_mean = {
        phase: y_sel[[r["phase"] == phase for r in sel]].mean()
        for phase in set(phase_labels)
    }
    phase_error = np.mean(
        (np.array([phase_mean[k] for k in phase_labels])[:, None] - y) ** 2
    )
    constant = y_sel.mean() if group == "dense" else (0.5 if mode == "duel" else 0.25)
    loss = ((pred[:, None] - y) ** 2).mean(axis=1)
    delta = loss - ((reference[:, None] - y) ** 2).mean(axis=1)
    def ci(arr):
        return np.quantile(arr, [0.025, 0.975]).tolist()
    bins = np.array_split(np.argsort(pred, kind="stable"), 10)
    result = dict(
        mode=mode,
        target=group,
        selected=selected,
        sha256=hashlib.sha256((RESULTS / selected).read_bytes()).hexdigest(),
        candidates=len(names),
        selection_roots=len(sel),
        test_roots=len(test),
        test_rollouts=y.size,
        unreached_by_split={
            split: sum(r["split"] == split and "winners" not in r for r in rows)
            for split in ("selection", "test")
        },
        test=metric,
        loss_ci95=ci(loss[draws].mean(axis=1)),
        comparator=REFERENCE[group],
        comparator_test=stats(reference, y),
        paired_loss_difference=delta.mean(),
        paired_difference_ci95=ci(delta[draws].mean(axis=1)),
        constant_prediction=constant,
        constant_loss=((constant - y) ** 2).mean(),
        phase_baseline_loss=phase_error,
        phases={
            k: stats(pred[phase_labels == k], y[phase_labels == k]) for k in phase_mean
        },
        bins=[
            dict(n=len(idx), prediction=pred[idx].mean(), mc=mc[idx].mean())
            for idx in bins
        ],
        selection_mse=dict(sorted(ranking.items(), key=lambda kv: kv[1])),
    )
    return result, pred, mc


def main():
    rows = {mode: read_rows(mode) for mode in ("duel", "four", "dense")}
    for mode, panel in rows.items():
        audit_layouts(panel, mode)
    assert len({r["board"] for panel in rows.values() for r in panel}) == sum(
        map(len, rows.values())
    )
    panels = [
        ("duel", "duel", "1v1 win probability", "Greedy PPO 1900 in both seats"),
        (
            "four",
            "four",
            "Four-player win probability",
            "Greedy self-060 in all seats · trading enabled",
        ),
        (
            "dense",
            "dense",
            "Four-player dense return",
            "Sampled 180-min PPO in all seats · trading enabled",
        ),
        (
            "four",
            "dense",
            "Dense return under the older policy",
            "Greedy self-060 in all seats · trading enabled",
        ),
    ]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#263952",
            "xtick.color": "#344b60",
            "ytick.color": "#344b60",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    fig.subplots_adjust(
        left=0.095, right=0.965, top=0.80, bottom=0.10, wspace=0.3, hspace=0.65
    )
    fig.text(
        0.095,
        0.965,
        "How well does the value head predict the rest of the game?",
        fontsize=19,
        weight="bold",
        color="#14293e",
    )
    fig.text(
        0.095,
        0.93,
        "Each board position was played to the end 16 times. The diagonal marks perfect agreement.",
        fontsize=11,
        color="#435569",
    )
    legend = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            color="#578dae",
            alpha=0.56,
            label="One held-out position",
        ),
        Line2D(
            [], [], marker="o", color="#a83b1b", lw=2, label="Mean by prediction decile"
        ),
    ]
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.088, 0.916),
        frameon=False,
        ncol=2,
        fontsize=10,
    )
    results = {}
    for ax, (mode, group, title, subtitle) in zip(axes.flat, panels):
        res, pred, mc = score(mode, group, rows[mode])
        results[mode + "_" + group] = res
        ax.text(
            0,
            1.14,
            title,
            fontsize=13,
            weight="bold",
            color="#14293e",
            transform=ax.transAxes,
        )
        ax.text(0, 1.052, subtitle, fontsize=9, color="#435569", transform=ax.transAxes)
        probability = group != "dense"
        if probability:
            lim = (-0.03, 1.03)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            lim = (min(np.min(pred), np.min(mc)) - 1, max(np.max(pred), np.max(mc)) + 1)
        ax.set(
            xlim=lim,
            ylim=lim,
            xlabel=(
                "Predicted win probability"
                if probability
                else "Predicted remaining reward"
            ),
            ylabel="MC win frequency" if probability else "MC mean remaining reward",
        )
        ax.grid(lw=0.6, color="#dae3ea")
        ax.set_axisbelow(True)
        ax.plot(lim, lim, "--", lw=1, color="#607587")
        ax.scatter(pred, mc, s=16, color="#377ca5", alpha=0.25, linewidth=0)
        ax.plot(
            [b["prediction"] for b in res["bins"]],
            [b["mc"] for b in res["bins"]],
            color="#a83b1b",
            marker="o",
            ms=5,
            mec="white",
            mew=0.5,
            lw=1.8,
        )
        ax.text(
            0.025,
            0.972,
            short_name(res["selected"]) + f'  ·  r = {res["test"]["correlation"]:.2f}',
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            color="#22374a",
            bbox=dict(facecolor="white", alpha=0.92, edgecolor="none", pad=2),
        )
    fig.text(
        0.095,
        0.027,
        "Checkpoints selected on separate boards. Dense return = −1 per own turn + 0.5 per net VP + 5 for a win.",
        fontsize=10,
        color="#435569",
    )
    fig.savefig(OUT / "value-vs-mc.png", dpi=180, facecolor="white")
    (OUT / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
