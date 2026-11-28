"""Chart duel value calibration and evaluate how the same heads rank legal moves."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "results/qwen3-duel-dense-ppo-v1/value-mc"
PHASES = ("setup", "middle", "late")
BOOTSTRAPS = 10000


def read(name):
    with gzip.open(OUT / (name + ".jsonl.gz"), "rt") as f:
        return [json.loads(line) for line in f]


def correlation(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if min(np.std(x), np.std(y)) > 0 else None


def rmse(x):
    return float(np.sqrt(np.mean(x**2)))


def interval(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def state_statistics(rows, selection, key, label):
    pred = np.array([r[key] for r in rows])
    outcomes = np.array([r[label] for r in rows], dtype=float)
    mc = outcomes.mean(axis=1)
    phase = np.array([r["phase"] for r in rows])
    constant = 0.5 if label == "wins" else float(np.mean([r[label] for r in selection]))
    phase_means = {p: float(np.mean([r[label] for r in selection if r["phase"] == p])) for p in PHASES}
    phase_errors = np.array([phase_means[r["phase"]] for r in rows]) - mc
    idx = np.random.default_rng(394109).integers(len(mc), size=(BOOTSTRAPS, len(mc)), dtype=np.int32)
    err = (pred-mc)**2
    metrics = dict(boards=len(mc), continuations=outcomes.size, r=correlation(pred, mc),
                   mc_rmse=rmse(pred-mc), rmse_ci=interval(np.sqrt(err[idx].mean(axis=1))),
                   predicted_mean=float(pred.mean()), mc_mean=float(mc.mean()), mean_bias=float((pred-mc).mean()),
                   constant=constant, constant_mc_rmse=rmse(constant-mc), phase_only_mc_rmse=rmse(phase_errors),
                   mc_noise_rms=float(np.sqrt((outcomes.var(axis=1, ddof=1)/outcomes.shape[1]).mean())))
    if label == "wins":
        metrics["brier"] = float(np.mean((pred[:, None]-outcomes)**2))
        metrics["constant_brier"] = .25
    metrics["phase"] = {p: dict(n=int((phase == p).sum()), r=correlation(pred[phase == p], mc[phase == p]),
                                rmse=rmse((pred-mc)[phase == p]), mean_bias=float(np.mean((pred-mc)[phase == p])),
                                constant_mc_rmse=rmse(phase_means[p]-mc[phase == p])) for p in PHASES}
    if label == "wins":
        for p in PHASES:
            metrics["phase"][p]["brier"] = float(np.mean((pred[phase == p, None]-outcomes[phase == p])**2))
    bins = []
    for indexes in np.array_split(np.argsort(pred), 10):
        vals = mc[indexes]
        draws = np.random.default_rng(7839).choice(vals, (4000, len(vals)))
        bins.append(dict(n=len(indexes), pred=float(pred[indexes].mean()), mc=float(vals.mean()),
                         ci=interval(draws.mean(axis=1))))
    metrics["bins"] = bins
    return metrics, (pred, mc)


def move_statistics(rows, key, label):
    outcomes = np.array([r[label] for r in rows], dtype=float)
    scores = np.array([r[key] for r in rows])
    # Weight each decision once. A score tie has the same expectation as a random pick.
    diff = outcomes[:, 0].mean(axis=1) - outcomes[:, 1].mean(axis=1)
    other = np.array([r["returns" if label == "wins" else "wins"] for r in rows], dtype=float)
    other_diff = other[:, 0].mean(axis=1) - other[:, 1].mean(axis=1)
    choice = np.sign(scores[:, 0] - scores[:, 1])
    gain = .5 * choice * diff
    vs_actor = gain - .5 * diff
    cross_gain = .5 * choice * other_diff
    tied_mc = diff == 0
    agree = np.where(tied_mc, 0, np.where(choice == 0, .5, np.sign(diff) == choice))
    boards = sorted({r["board"] for r in rows})
    lookup = {board: i for i, board in enumerate(boards)}
    ix = np.array([lookup[r["board"]] for r in rows])
    draws = np.random.default_rng(86801).integers(len(boards), size=(BOOTSTRAPS, len(boards)))

    def estimate(numerator, denominator=None):
        denom = np.ones(len(ix)) if denominator is None else denominator
        n, d = (np.bincount(ix, weights=v, minlength=len(boards)) for v in (numerator, denom))
        bn, bd = n[draws].sum(axis=1), d[draws].sum(axis=1)
        return dict(mean=float(n.sum()/d.sum()), ci=interval(bn[bd>0]/bd[bd>0]))

    phase = np.array([r["phase"] for r in rows])
    correlations = {p: correlation((scores[:, 0]-scores[:, 1])[phase == p], diff[phase == p]) for p in PHASES}
    return dict(roots=len(rows), boards=len(boards), non_tied_roots=int((~tied_mc).sum()),
                non_tied_predictions=int((choice != 0).sum()), agreement=estimate(agree, ~tied_mc),
                gain_over_random=estimate(gain), gain_over_greedy=estimate(vs_actor),
                other_target_gain_over_random=estimate(cross_gain), delta_r=correlation(scores[:, 0]-scores[:, 1], diff),
                delta_r_by_phase=correlations,
                gain_by_phase={p: estimate(gain*(phase == p), phase == p) for p in PHASES},
                agreement_by_phase={p: estimate(agree*(phase == p), (~tied_mc) & (phase == p)) for p in PHASES})


def planner_switch(rows):
    """Value the two 12-turn recommendations on identical independent terminal draws."""
    dense = np.sign([r["dense_plan"][0] - r["dense_plan"][1] for r in rows])
    win = np.sign([r["win_plan"][0] - r["win_plan"][1] for r in rows])
    boards, ix = np.unique([r["board"] for r in rows], return_inverse=True)
    draws = np.random.default_rng(86801).integers(len(boards), size=(BOOTSTRAPS, len(boards)))
    counts = np.bincount(ix)[draws].sum(axis=1)
    result = dict(different_recommendations=int((dense != win).sum()), roots=len(rows))
    for label in ("wins", "returns"):
        y = np.asarray([r[label] for r in rows]).mean(axis=-1)
        effect = .5 * (dense-win) * (y[:, 0]-y[:, 1])
        totals = np.bincount(ix, weights=effect)
        result[label] = dict(mean=float(effect.mean()), ci=interval(totals[draws].sum(axis=1) / counts))
    return result


def plot(data, metrics):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9baab2", "text.color": "#172f40",
                         "axes.labelcolor": "#263d4c", "xtick.color": "#435969", "ytick.color": "#435969"})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 6))
    fig.subplots_adjust(left=.085, right=.97, bottom=.25, top=.81, wspace=.28)
    fig.text(.07, .945, "Can the 1v1 heads forecast the rest of a game?", size=19, weight="bold")
    fig.text(.07, .89, "469 held-out positions   ·   16 terminal continuations per position   ·   greedy PPO 1900 in both seats",
             size=10.5, color="#526776")
    names = ("win", "dense")
    for ax, name in zip(axes, names):
        p, y = data[name]
        s = metrics[name]
        win = name == "win"
        if win:
            limits = (-.025, 1.025)
        else:
            both = np.concatenate([p, y])
            limits = (np.floor((both.min()-1)/5)*5, np.ceil((both.max()+1)/5)*5)
        ax.set_xlim(limits); ax.set_ylim(limits)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color="#dce4e9", linewidth=.65)
        ax.set_axisbelow(True)
        ax.plot(limits, limits, color="#697e8d", linestyle="--", lw=1.05)
        ax.scatter(p, y, s=18, color="#377ea4", alpha=.27, linewidth=0, zorder=2)
        bins = s["bins"]
        xbin, ybin = np.array([b["pred"] for b in bins]), np.array([b["mc"] for b in bins])
        lo, hi = np.array([b["ci"] for b in bins]).T
        ax.errorbar(xbin, ybin, yerr=[ybin-lo, hi-ybin], color="#a83d20", lw=1.7,
                    marker="o", ms=4.7, capsize=2, elinewidth=.9, zorder=3)
        ax.set_title("Checkpoint 1900 · win probability" if win else "1v1 linear head · dense return",
                     fontsize=12, loc="left", weight="bold", pad=10)
        ax.set_xlabel("Predicted win probability" if win else "Predicted remaining reward")
        ax.set_ylabel("MC win frequency" if win else "MC mean remaining reward")
        if win:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0)); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        extra = f"Brier = {s['brier']:.3f}" if win else f"RMSE = {s['mc_rmse']:.2f}"
        ax.text(.035, .965, f"r = {s['r']:.2f}    {extra}", va="top", transform=ax.transAxes,
                fontsize=9.5, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 2.5})
    items = [Line2D([], [], marker="o", linestyle="", markersize=6, color="#377ea4", alpha=.56),
             Line2D([], [], marker="o", color="#a83d20", lw=1.7, markersize=5),
             Line2D([], [], color="#697e8d", linestyle="--", lw=1.1)]
    fig.legend(items, ["One board position", "Mean by prediction decile (95% CI)", "Perfect calibration"], frameon=False,
               loc="lower center", bbox_to_anchor=(.5,.084), ncol=3, fontsize=9.5)
    fig.text(.07, .05, "Remaining reward counts −1 per own end turn, +0.5 per VP gained and +5 for winning.", color="#526776", size=9.5)
    fig.savefig(OUT / "duel-value-vs-mc.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    all_states, moves = read("states"), read("moves")
    selection = [r for r in all_states if r["split"] == "selection"]
    test = [r for r in all_states if r["split"] == "test"]
    assert len(selection) == 235 and len(test) == len({r["board"] for r in test}) == 469
    assert all(len(r["wins"]) == len(r["returns"]) == 16 for r in test)
    assert all(len(r["wins"]) == len(r["returns"]) == 2 and all(len(v)==64 for v in r["wins"]+r["returns"]) for r in moves)
    metrics, data = {}, {}
    for name, key, label in (("win", "v_win", "wins"), ("dense", "v_dense", "returns")):
        metrics[name], data[name] = state_statistics(test, selection, key, label)
    plot(data, metrics)
    ranks = {name: move_statistics(moves, name, label) for name, label in (
        ("win_one", "wins"), ("win_plan", "wins"), ("dense_one", "returns"), ("dense_plan", "returns"))}
    head = json.loads((OUT.parent / "dense-head.json").read_text())
    result = dict(states=metrics, moves=ranks, dense_minus_win_planner=planner_switch(moves),
                  win_checkpoint_sha256=head["opponent"], dense_head_sha256=head["weights"], reward=head["reward"],
                  decision_phases={p: sum(r["phase"] == p for r in moves) for p in PHASES},
                  alternative_sources={k: sum(r["alternative_source"] == k for r in moves) for k in ("qwen", "actor_runner_up")},
                  intervals="95% percentile bootstrap by board; 10,000 draws for move comparisons",
                  state_rollouts=len(test)*16, pair_rollouts=len(moves)*2*64)
    (OUT / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
