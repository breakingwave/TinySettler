"""Play and replay-check exactly the archived 14 board/seat/seed fixtures."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rl_research.procedural.protocol import read, atomic

RESULTS = Path(__file__).resolve().parents[1] / "results"
RUN = RESULTS / "qwen4p-trl-8h-v1"
ARCHIVE = RESULTS / "qwen3-trade50-sft-20261125/games/adapted/manifest.json"


def evaluate(arm):
    from .positions import game
    from rl_research.four_player import qwen_trade_holdout as held

    state = read(RUN / f"training-{arm}.json")
    assert state["phase"] in ("paused_after_eight_hours", "paused_at_requested_cutoff")
    m = read(ARCHIVE)
    m["llms"]["qwen"].update(adapter_sha256=state["sha256"], adapter=state["adapter"])
    out = RUN / "evaluation" / arm
    out.mkdir(parents=True, exist_ok=True)
    with held.writer(out / "games.lock"):
        if (out / "manifest.json").exists() and read(out / "manifest.json") != m:
            raise ValueError("Checkpoint mismatch")
        atomic(out / "manifest.json", m)
        with ProcessPoolExecutor(5, initializer=game.initialize) as pool:
            jobs = [
                pool.submit(held.play_verified, b, s, m, out)
                for b in m["boards"]
                for s in b["seats"]
            ]
            for job in jobs:
                print(job.result(), flush=True)


def report():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(
        str(
            RUN.parent
            / "kimi-4p-open-trade-v2-trade-aware-100/tokenizers/Qwen3-1.7B/tokenizer.json"
        )
    )
    archive = ARCHIVE.parents[1]
    with (archive / "paired-games.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 14
    summaries = read(archive / "results.json")["arms"]
    for arm in ("flat", "tree"):
        reasons = []
        elapsed = []
        invalid = deals = tools = truncated = 0
        for row in rows:
            fixture = row["fixture"]
            replay = read(RUN / "evaluation" / arm / "qwen" / (fixture + ".json"))
            control = read(archive / "adapted" / "qwen" / (fixture + ".json"))
            result = replay["result"]
            truncated += replay["status"] == "truncated"
            assert replay["moves"][:16] == control["moves"][:16]
            assert all(
                result[k] == control["result"][k]
                for k in ("board_sha256", "seat", "episode_seed")
            )
            row[arm + "_win"] = int(result["winner"] == result["seat"])
            row[arm + "_points"] = result["points"][result["seat"] - 1]
            for move in replay["moves"]:
                deals += int(
                    move["action"] == "trade"
                    and move["kind"] == "confirm"
                    and result["seat"] - 1 in (move["seat"], move["partner"])
                )
                if "decision" in move:
                    d = move["decision"]
                    elapsed.append(d["elapsed_seconds"])
                    tools += len(d["tools"])
                    thinking = 0
                    for r in d["rounds"]:
                        reply = read(
                            RUN
                            / "evaluation"
                            / arm
                            / "requests"
                            / (r["request"] + ".reply")
                        )
                        if not reply["last_round"] and "</think>" in reply["text"]:
                            inner = (
                                reply["text"]
                                .split("</think>", 1)[0]
                                .split("<think>")[-1]
                                .strip()
                            )
                            thinking += len(
                                tok.encode(inner, add_special_tokens=False).ids
                            )
                    reasons.append(thinking)
                    invalid += sum(
                        r["kind"] not in ("trade", "action", "calls")
                        for r in d["rounds"]
                    )
        wins = sum(r[arm + "_win"] for r in rows)
        summaries[arm] = dict(
            games=14,
            wins=wins,
            decisions=len(reasons),
            truncated=truncated,
            win_rate=wins / 14,
            mean_points=np.mean([r[arm + "_points"] for r in rows]),
            reasoning_p50_p95=np.quantile(reasons, [0.5, 0.95]).tolist(),
            deals=deals,
            invalid_replies=invalid,
            tool_calls=tools,
            latency_p50_p95=np.quantile(elapsed, [0.5, 0.95]).tolist(),
        )
    rng = np.random.default_rng(71801)
    groups = sorted({r["board_sha256"] for r in rows})
    draws = rng.integers(len(groups), size=(10000, len(groups)))
    paired = {}
    for a, b in (("flat", "adapted"), ("tree", "adapted"), ("tree", "flat")):
        gaps = np.array(
            [
                np.mean(
                    [
                        int(r[a + "_win"]) - int(r[b + "_win"])
                        for r in rows
                        if r["board_sha256"] == board
                    ]
                )
                for board in groups
            ]
        )
        paired[a + "-" + b] = {
            "gained": sum(int(r[a + "_win"]) > int(r[b + "_win"]) for r in rows),
            "lost": sum(int(r[a + "_win"]) < int(r[b + "_win"]) for r in rows),
            "gain": gaps.mean(),
            "interval": np.quantile(gaps[draws].mean(1), [0.025, 0.975]).tolist(),
        }
    with (RUN / "evaluation" / "fixtures.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    atomic(RUN / "evaluation" / "results.json", dict(arms=summaries, paired=paired))
    print(json.dumps(dict(arms=summaries, paired=paired), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["flat", "tree", "report"])
    a = p.parse_args()
    report() if a.arm == "report" else evaluate(a.arm)
