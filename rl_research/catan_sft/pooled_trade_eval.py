"""Verify the final adapter and play the original 50 matched four-player games."""

import csv
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from .pooled_trade_data import RESULTS, RUN, OUT, REF, fixtures
from rl_research.procedural.protocol import atomic, read, sha, writer

GAMES = OUT / "games"


def reasoning_metrics(directory):
    from tokenizers import Tokenizer
    from .pooled_trade_data import TOKENIZER

    tokenizer = Tokenizer.from_file(str(TOKENIZER / "tokenizer.json"))
    lengths, latency = [], []
    tools = 0
    files = sorted((directory / "qwen").glob("board-*-seat-*.json"))
    if len(files) != 50:
        raise ValueError("Incomplete gameplay traces")
    for file in files:
        game = read(file)
        for move in game["moves"]:
            if move["source"] != "qwen":
                continue
            decision = move["decision"]
            latency.append(decision["elapsed_seconds"])
            tools += len(decision["tools"])
            count = 0
            for rr in decision["rounds"]:
                reply = read(directory / "requests" / (rr["request"] + ".reply"))
                if not reply["last_round"] and "</think>" in reply["text"]:
                    chunk = (
                        reply["text"]
                        .split("</think>", 1)[0]
                        .split("<think>")[-1]
                        .strip()
                    )
                    count += len(tokenizer.encode(chunk, add_special_tokens=False).ids)
            lengths.append(count)
    return dict(
        decisions=len(lengths),
        reasoning_tokens_median=statistics.median(lengths),
        reasoning_tokens_p95=statistics.quantiles(lengths, n=100, method="inclusive")[
            94
        ],
        decision_latency_median_seconds=statistics.median(latency),
        tools_per_decision=tools / len(lengths),
    )


def evaluate():
    from rl_research.four_player import llm_panel as panel, trade_game as game
    from rl_research.four_player.qwen_trade_holdout import play_verified, verify_game

    r = read(OUT / "result.json")
    if r["steps"] != 5302 or r["run_id"] != RUN:
        raise ValueError("Final epoch unavailable")
    m = read(REF / "fixtures.json")
    model = OUT / "adapter/adapter_model.safetensors"
    m["llms"]["qwen"].update(
        adapter=str(model.relative_to(RESULTS)), adapter_sha256=sha(model)
    )
    config = read(OUT / "ppo-configuration.json")["config"]
    if (
        any(m[k] != v for k, v in config.items())
        or any(
            sha(RESULTS / m[k]) != m[k + "_sha256"]
            for k in ("checkpoint", "trade_head")
        )
        or panel.digest(game.native.SOURCE) != m["engine_sha256"]
    ):
        raise ValueError("Evaluation game configuration changed")
    saved = {
        (r["layout_sha256"], int(r["seat"]), int(r["episode_seed"]))
        for r in fixtures()
        if r["subset"] == "test"
    }
    if {
        (b["sha256"], s + 1, b["episodes"][s]) for b in m["boards"] for s in b["seats"]
    } != saved:
        raise ValueError("Test fixtures differ")
    GAMES.mkdir(exist_ok=True)
    with writer(GAMES / "runner.lock"):
        dest = GAMES / "manifest.json"
        if dest.exists() and read(dest) != m:
            raise ValueError("Evaluation identity differs")
        atomic(dest, m)
        with ProcessPoolExecutor(max_workers=5, initializer=game.initialize) as pool:
            jobs = []
            for board in m["boards"]:
                for seat in board["seats"]:
                    path = (
                        GAMES / "qwen" / f"board-{board['index']}-seat-{seat + 1}.json"
                    )
                    done = path.exists() and read(path)["status"] in (
                        "complete",
                        "truncated",
                    )
                    jobs.append(
                        pool.submit(
                            verify_game if done else play_verified,
                            board,
                            seat,
                            m,
                            GAMES,
                        )
                    )
            for future in as_completed(jobs):
                print(future.result(), flush=True)
    summarize()


def summarize():
    base = RESULTS / "kimi-4p-open-trade-v2-trade-aware-400-20261126/matched-grpo"
    with (base / "kimi-sft-grpo-paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    lengths = []
    trunc = 0
    for r in rows:
        name = f"board-{r['board']}-seat-{r['seat']}.json"
        x = read(GAMES / "qwen" / name)
        result = x["result"]
        s = result["seat"]
        if (result["board_sha256"], s, result["episode_seed"]) != (
            r["layout_sha256"],
            int(r["seat"]),
            int(r["episode_seed"]),
        ) or x["moves"][:16] != read(REF / "sft/qwen" / name)["moves"][:16]:
            raise ValueError("Mismatched opening or fixture")
        r.update(
            pooled_win=int(result["winner"] == s), pooled_points=result["points"][s - 1]
        )
        trunc += int(x["status"] == "truncated")
        for move in x["moves"]:
            if move["source"] == "qwen":
                lengths.append(
                    sum(
                        rr["usage"]["output_tokens"]
                        for rr in move["decision"]["rounds"]
                    )
                )
    if len(rows) != 50:
        raise ValueError("Incomplete evaluation")
    gains = {}
    for a in ("sft", "grpo", "kimi"):
        ds = [r["pooled_win"] - int(r[a + "_win"]) for r in rows]
        rng = random.Random(82493)
        samples = sorted(
            statistics.mean(rng.choices(ds, k=len(ds))) for _ in range(10000)
        )
        gains[a] = dict(
            gain=statistics.mean(ds),
            ci95=[samples[249], samples[9749]],
            gained=ds.count(1),
            lost=ds.count(-1),
        )
    with (GAMES / "paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    atomic(
        GAMES / "results.json",
        dict(
            games=len(rows),
            wins=sum(r["pooled_win"] for r in rows),
            truncated=trunc,
            mean_vp=statistics.mean(r["pooled_points"] for r in rows),
            median_total_output_tokens=statistics.median(lengths),
            paired=gains,
            decision_metrics=json.loads(
                subprocess.check_output(
                    [
                        str(RESULTS.parents[1] / ".venv-qwen-duel/bin/python"),
                        "-m",
                        "rl_research.catan_sft.pooled_trade_eval",
                        "reasoning",
                        str(GAMES),
                    ]
                )
            ),
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "reasoning":
        print(json.dumps(reasoning_metrics(Path(sys.argv[2]))))
    else:
        evaluate()
