"""Verify the common board panel and render the trade-head development curve."""

import json
import os
from pathlib import Path
import subprocess
import sys


def report(out, boards, arms):
    import numpy as np
    from .trade_campaign import load_rows
    from rl_research.procedural.protocol import atomic, digest, read

    result = dict(boards=boards, games=boards * 8 * len(arms), methods={}, paired={})
    identities = None
    scores = {}
    for arm in arms:
        data = []
        for i in range(boards):
            block = load_rows(out / "panels" / "final" / arm / f"{i:04}.jsonl.gz")
            expected = [(i, p, r) for p in range(4) for r in range(2)]
            if [(v["index"], v["seat"], v["rep"]) for v in block] != expected:
                raise ValueError("Incomplete seat rotation")
            data.extend(block)
        keys = [(g["fingerprint"], g["seat"], g["rep"], g["episode"]) for g in data]
        if len(set(keys)) != boards * 8 or (
            identities is not None and identities != keys
        ):
            raise ValueError("Unmatched arm")
        identities = keys
        y = np.array([g["winner"] == g["seat"] for g in data]).reshape(boards, 4, 2)
        scores[arm] = y.mean(axis=1)
        latency = np.array([v for g in data for v in g["latency"]]) * 1000
        counts = {}
        for g in data:
            for _, seat, kind, _, _ in g["trace"]:
                if seat == g["seat"]:
                    counts[kind] = counts.get(kind, 0) + 1
        result["methods"][arm] = dict(
            wins=int(y.sum()),
            games=len(data),
            raw=float(y.mean()),
            lineup_win_rates=y.mean(axis=(0, 1)).tolist(),
            truncated=sum(g["winner"] < 0 for g in data),
            focal_actions=counts,
            median_p95_ms=np.quantile(latency, [0.5, 0.95]).tolist()
            if len(latency)
            else [],
            search_fallbacks=sum(g["counts"].get("search_fallbacks", 0) for g in data),
        )
    result["fixtures_sha256"] = digest(identities)
    sample = np.random.default_rng(8123).integers(boards, size=(5000, boards))
    for arm, control in [(a, "heuristic") for a in arms if a != "heuristic"] + [
        ("ppo", "bc")
    ]:
        d = scores[arm] - scores[control]
        paired = d.mean(axis=1)
        result["paired"][arm + "_minus_" + control] = dict(
            gain=float(paired.mean()),
            ci95=np.quantile(paired[sample].mean(axis=1), [0.025, 0.975]).tolist(),
            lineup_gains=d.mean(axis=0).tolist(),
        )
    result["development"] = read(out / "ppo.json")["state"]["dev"]
    atomic(out / "results.json", result)
    # Matplotlib is installed in the Mac plotting environment separately from PyTorch.
    plotter = Path("/opt/homebrew/bin/python3.11")
    env = dict(os.environ, MPLCONFIGDIR=str(out / "plot-cache"))
    subprocess.run(
        [
            str(plotter) if plotter.is_file() else sys.executable,
            str(Path(__file__).resolve()),
            str(out),
        ],
        check=True,
        env=env,
    )
    return result


def plot(out):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    r = json.loads((out / "results.json").read_text())
    rows = r["development"]
    fig, (dev, final) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    x = [v["decisions"] / 1e6 for v in rows]
    y = [v["win_rate"] for v in rows]
    dev.plot(x, y, "o-", color="#007a78")
    for xx, yy in zip(x, y):
        dev.annotate(
            f"{yy:.1%}",
            (xx, yy),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
        )
    dev.set(
        title="PPO on development boards",
        xlabel="Trade decisions used for PPO (millions)",
        ylabel="Focal seat win rate",
    )
    methods = r["methods"]
    labels = {
        "pass": "Pass",
        "heuristic": "Heuristic",
        "search": "Search",
        "bc": "Imitation",
        "ppo": "PPO",
    }
    bars = final.bar(
        [labels[n] for n in methods],
        [v["raw"] for v in methods.values()],
        color=["#007a78" if k == "ppo" else "#6e8491" for k in methods],
    )
    final.bar_label(
        bars, labels=[f"{v['raw']:.1%}" for v in methods.values()], padding=5
    )
    final.set(
        title=f"Final evaluation on {r['boards']:,} unseen boards",
        ylabel="Focal seat win rate",
    )
    for ax in (dev, final):
        ax.set_ylim(
            0,
            min(1, max(0.45, max([*y, *[v["raw"] for v in methods.values()]]) + 0.12)),
        )
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "trade-win-rates.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
