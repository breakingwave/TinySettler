"""Compare checkpoints on identical decision roots and frozen PPO continuations."""

import argparse
import json
from pathlib import Path

import numpy as np

from rl_research.procedural.protocol import atomic, read

RUN = Path(__file__).resolve().parents[1] / "results/qwen4p-trl-8h-v1"


def compare(current, reference):
    assert len(current) == len(reference) == 128
    pairs = list(zip(current, reference, strict=True))
    assert all(
        (a["root"], a["layout"], a["role"]) == (b["root"], b["layout"], b["role"])
        for a, b in pairs
    )
    metrics = {}
    for part in ("all", "board", "trade"):
        selected = [
            (a, b)
            for a, b in pairs
            if part == "all" or (part == "board") == (a["role"] == "board")
        ]
        boards = sorted({a["layout"] for a, b in selected})
        board_gain = np.array(
            [
                np.mean(
                    [a["win"] - b["win"] for a, b in selected if a["layout"] == board]
                )
                for board in boards
            ]
        )
        rng = np.random.default_rng(71801)
        ci = np.quantile(
            rng.choice(board_gain, (10000, len(boards))).mean(1), [0.025, 0.975]
        )
        different = [(a, b) for a, b in selected if a["chosen"] != b["chosen"]]
        metrics[part] = dict(
            positions=len(selected),
            reference=np.mean([b["win"] for a, b in selected]),
            current=np.mean([a["win"] for a, b in selected]),
            gain=board_gain.mean(),
            interval=ci.tolist(),
            changed=len(different),
            improved=sum(a["win"] > b["win"] for a, b in selected),
            worse=sum(a["win"] < b["win"] for a, b in selected),
            same_score=sum(a["win"] == b["win"] for a, b in selected),
            disagreement_gain=(
                np.mean([a["win"] - b["win"] for a, b in different])
                if different
                else None
            ),
            reasoning_p50_p95=np.quantile(
                [a["reasoning"] for a, b in selected], [0.5, 0.95]
            ).tolist(),
            invalid=sum(a["move"] is None for a, b in selected),
            completed_worlds=sum(
                sum(i >= 0 for i in a["winners"]) for a, b in selected
            ),
        )
    return metrics


def main(hour):
    parent = read(RUN / "development-sft.json")["rows"]
    flat, tree = [
        read(RUN / f"development-{arm}-{hour}.json") for arm in ("flat", "tree")
    ]
    result = {
        "flat_vs_sft": compare(flat, parent),
        "tree_vs_sft": compare(tree, parent),
        "tree_vs_flat": compare(tree, flat),
    }
    atomic(RUN / f"development-paired-{hour}.json", result)
    print(json.dumps({k: v["all"] for k, v in result.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hour", type=int, choices=(2, 4, 6, 8))
    main(parser.parse_args().hour)
