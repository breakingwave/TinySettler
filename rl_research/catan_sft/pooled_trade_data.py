"""Freeze the specified 257/50 split, replay each trajectory, and build Qwen rows."""

import argparse
import csv
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from rl_research.procedural.protocol import atomic, digest, read, sha, writer

RESULTS = Path(__file__).resolve().parents[1] / "results"
RUN = "qwen3-trade257-e1-20261127"
OUT = RESULTS / RUN
SOURCE = RESULTS / "qwen4p-kimi-pooling-audit-20261127/train-test-50-boards.csv"
REF = RESULTS / "qwen4p-grpo-four-turn-v1/production/evening-review"
TOKENIZER = RESULTS / "kimi-4p-open-trade-v2-trade-aware-100/tokenizers/Qwen3-1.7B"
CONFIG_KEYS = (
    "checkpoint",
    "checkpoint_sha256",
    "trade_head",
    "trade_head_sha256",
    "trade_head_decisions",
    "engine_sha256",
    "opponents",
    "opening_controller",
    "open_resources",
    "information",
    "evaluator",
    "board_preview",
    "guide_sha256",
    "trade_protocol",
    "trade",
    "domestic_trading",
    "dice",
    "setup",
    "rounds_per_decision",
    "turn_limit",
    "action_limit",
)


def fixtures():
    with SOURCE.open() as f:
        return list(csv.DictReader(f))


def shard(row):
    return OUT / "shards" / row["trajectory_sha256"]


@lru_cache
def manifest(source):
    return read(RESULTS / source / "manifest.json")


def preflight(rows):
    from rl_research.four_player import llm_panel as panel, trade_game as game

    reference = read(REF / "fixtures.json")
    config = {k: reference[k] for k in CONFIG_KEYS}
    for source in {r["source"] for r in rows}:
        m = manifest(source)
        if (
            any(m[k] != val for k, val in config.items())
            or m["llms"]["kimi"] != reference["llms"]["kimi"]
        ):
            raise ValueError(f"Incompatible PPO or teacher configuration in {source}")
    if (
        sha(RESULTS / config["checkpoint"]) != config["checkpoint_sha256"]
        or sha(RESULTS / config["trade_head"]) != config["trade_head_sha256"]
        or panel.digest(game.native.SOURCE) != config["engine_sha256"]
    ):
        raise ValueError("Board policy, trade head, or native game engine changed")
    keys = {(r["layout_sha256"], int(r["seat"]), int(r["episode_seed"])) for r in rows}
    expected = {
        (b["sha256"], s + 1, b["episodes"][s])
        for b in reference["boards"]
        for s in b["seats"]
    }
    test = [r for r in rows if r["subset"] == "test"]
    if (
        len(keys) != 307
        or len(rows) != 307
        or len(test) != 50
        or expected
        != {(r["layout_sha256"], int(r["seat"]), int(r["episode_seed"])) for r in test}
    ):
        raise ValueError("Frozen fixture identity differs")
    boards = {
        s: {r["layout_sha256"] for r in rows if r["subset"] == s}
        for s in ("train", "test")
    }
    if boards["train"] & boards["test"] or [
        len(boards[s]) for s in ("train", "test")
    ] != [129, 50]:
        raise ValueError("Layout split differs")
    atomic(
        OUT / "ppo-configuration.json",
        dict(
            config=config,
            teacher=reference["llms"]["kimi"],
            source_sha256=sha(SOURCE),
            boards={k: len(v) for k, v in boards.items()},
        ),
    )


def replay_one(row):
    from rl_research.four_player import export_kimi_trades as exporter

    source = RESULTS / row["source"]
    p = shard(row)
    p.mkdir(exist_ok=True, parents=True)
    file = source / "kimi" / (row["trajectory"] + ".json")
    if sha(file) != row["trajectory_sha256"]:
        raise ValueError(f"Source changed: {file}")
    if (p / "replay.json").exists() and sha(p / "chat.gz") == read(p / "replay.json")[
        "sha256"
    ]:
        return
    m = manifest(row["source"])
    board = next(b for b in m["boards"] if b["sha256"] == row["layout_sha256"])
    seat = int(row["seat"]) - 1
    if seat not in board["seats"] or board["episodes"][seat] != int(
        row["episode_seed"]
    ):
        raise ValueError("Wrong fixture")
    data = exporter.audit_game(
        (source, m, dict(board, partition=row["subset"]), seat, p, ("kimi",))
    )
    if data["decisions"] != int(row["decisions"]) or data["counts"][
        "assistant_targets"
    ] != int(row["assistant_targets"]):
        raise ValueError(f"Replayed labels differ: {file}")
    (p / (data["fixture"] + ".jsonl.gz")).replace(p / "chat.gz")
    atomic(
        p / "replay.json",
        dict(
            sha256=sha(p / "chat.gz"),
            decisions=data["decisions"],
            targets=data["counts"]["assistant_targets"],
        ),
    )


@lru_cache
def tokenizer():
    from transformers import AutoTokenizer
    from .tokenize_chats import REVISIONS

    if (TOKENIZER / "revision.txt").read_text().strip() != REVISIONS["Qwen3-1.7B"]:
        raise ValueError("Unexpected tokenizer")
    return AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)


def encode_one(row):
    import fcntl

    with (shard(row) / "encode.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        encode_locked(row)


def encode_locked(row):
    from .tokenize_chats import render

    p = shard(row)
    if (p / "tokenized.json").exists():
        state = read(p / "tokenized.json")
        if (
            state["replay"] == read(p / "replay.json")["sha256"]
            and sha(p / "tokens.gz") == state["sha256"]
        ):
            return
    count = tokens = targets = longest = 0
    with (
        gzip.open(p / "chat.gz", "rt") as stream,
        gzip.open(p / "tokens.tmp", "wt", compresslevel=2) as out,
    ):
        for line in stream:
            chat = json.loads(line)
            if (chat["board_sha256"], chat["seat"], chat["episode"], chat["split"]) != (
                row["layout_sha256"],
                int(row["seat"]),
                int(row["episode_seed"]),
                row["subset"],
            ):
                raise ValueError("Chat assigned to wrong fixture")
            for x in render(tokenizer(), chat):
                n = len(x["input_ids"])
                if n > 40960:
                    raise ValueError("Longer than Qwen context")
                out.write(json.dumps(x, separators=(",", ":")) + "\n")
                count += 1
                tokens += n
                targets += n - x["labels"].count(-100)
                longest = max(longest, n)
    if count != int(row["assistant_targets"]):
        raise ValueError("Lost an assistant target")
    (p / "tokens.tmp").replace(p / "tokens.gz")
    atomic(
        p / "tokenized.json",
        dict(
            rows=count,
            tokens=tokens,
            target_tokens=targets,
            max_length=longest,
            sha256=sha(p / "tokens.gz"),
            replay=read(p / "replay.json")["sha256"],
        ),
    )


def prepare(action, workers):
    import shutil

    rows = fixtures()
    OUT.mkdir(parents=True, exist_ok=True)
    with writer(OUT / (action + ".lock")):
        initializer = None
        if action == "replay":
            from rl_research.four_player import trade_game

            preflight(rows)
            initializer = trade_game.initialize
        else:
            if not all((shard(r) / "replay.json").exists() for r in rows):
                raise ValueError("Replay incomplete")
        with ProcessPoolExecutor(workers, initializer=initializer) as pool:
            futures = [
                pool.submit(replay_one if action == "replay" else encode_one, r)
                for r in rows
            ]
            for i, job in enumerate(as_completed(futures), 1):
                job.result()
                if i % 10 == 0 or i == len(rows):
                    print(action, i, "/", len(rows), flush=True)
        if action == "replay":
            atomic(
                OUT / "replayed.json", dict(games=len(rows), source_sha256=sha(SOURCE))
            )
            return
        release = {}
        for split in ("train", "test"):
            selected = [r for r in rows if r["subset"] == split]
            stats = Counter()
            longest = 0
            path = OUT / (split + ".jsonl.gz")
            with path.with_suffix(".tmp").open("wb") as dst:
                for r in selected:
                    p = shard(r)
                    s = read(p / "tokenized.json")
                    with (p / "tokens.gz").open("rb") as src:
                        shutil.copyfileobj(src, dst)
                    for key in ("rows", "tokens", "target_tokens"):
                        stats[key] += s[key]
                    longest = max(longest, s["max_length"])
            path.with_suffix(".tmp").replace(path)
            release[split] = dict(
                stats,
                games=len(selected),
                boards=len({r["layout_sha256"] for r in selected}),
                max_length=longest,
                sha256=sha(path),
            )
        atomic(
            OUT / "release.json",
            dict(
                splits=release,
                source_sha256=sha(SOURCE),
                ppo_sha256=digest(read(OUT / "ppo-configuration.json")["config"]),
            ),
        )
        print(release, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["replay", "encode"])
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    prepare(a.action, a.workers)
