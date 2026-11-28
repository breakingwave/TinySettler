"""Summarize measured pilot throughput and bounded Modal resource costs."""

import json
from pathlib import Path

from rl_research.procedural.protocol import atomic, read

RUN = Path(__file__).resolve().parents[1] / "results/qwen4p-trl-8h-v1"


def report():
    result = {}
    development_seconds = read(RUN / "development-baseline.json")["seconds"]
    for arm in ("flat", "tree"):
        s = read(RUN / f"pilot-{arm}.json")
        assert s["finished"] and s["roots"] == 64
        batches = s["batches"]
        assert all(b["logprob_mae"] <= 0.08 for b in batches)
        assert any(b["grad_norm"] > 0 for b in batches)
        if arm == "tree":
            assert sum(b["forks"] for b in batches) > 0
        seconds = s["elapsed"]
        roots_h = s["roots"] * 3600 / seconds
        result[arm] = dict(
            roots=s["roots"],
            decisions=sum(b["decisions"] for b in batches),
            tokens=s["generated"],
            seconds=seconds,
            roots_per_hour=roots_h,
            tokens_per_hour=s["generated"] * 3600 / seconds,
            simulations_per_second=sum(b["terminal_simulations"] for b in batches)
            / seconds,
            forks=sum(b["forks"] for b in batches),
            max_logprob_mae=max(b["logprob_mae"] for b in batches),
            coverage_eight_hours_without_dev=roots_h * 8,
            coverage_with_timed_development=roots_h
            * (8 - 3 * development_seconds / 3600),
        )
    min_rate = 3600 * (0.000694 + 8 * 0.0000131 + 32 * 0.00000222)
    max_rate = 3600 * (0.000694 + 12 * 0.0000131 + 48 * 0.00000222)
    result["cost_usd"] = {
        "production_eight_hours": [16 * min_rate, 16 * max_rate],
        "pilot_steady_state": [
            sum(result[k]["seconds"] for k in ("flat", "tree")) / 3600 * v
            for v in (min_rate, max_rate)
        ],
        "prior_attempts_and_startups_estimate": [1, 4],
        "shared_preparation_and_sft_baseline_estimate": [2, 7],
        "gameplay_and_final_scoring_estimate": [3, 10],
    }
    result["cost_usd"]["projected_total"] = [
        sum(v[i] for v in result["cost_usd"].values()) for i in (0, 1)
    ]
    atomic(RUN / "pilot-summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    report()
