"""Independently open written Qwen training rows and check final actions against provider receipts."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
from transformers import AutoTokenizer

from rl_research.catan_sft.qwen3_train import CompactRows, MODEL, REVISION


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(run, tokenizers):
    release = run / "qwen3-export"
    counts = Counter()
    for line in (release / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        with (release / name).open("rb") as f:
            require(
                hashlib.file_digest(f, "sha256").hexdigest() == digest,
                f"Digest mismatch in {name}",
            )
        counts["release_files_checked"] += 1
    summary = json.loads((release / "summary.json").read_text())
    require(summary["tokenization"]["revision"] == REVISION, "Wrong Qwen revision")
    if tokenizers:
        model = tokenizers / MODEL.split("/")[-1]
        require(
            (model / "revision.txt").read_text().strip() == REVISION,
            "Wrong local tokenizer",
        )
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    seen = set()
    refs = set()
    for split, stats in summary["tokenization"]["splits"].items():
        name = split + ".jsonl.gz"
        with (
            gzip.open(release / "conversations" / name, "rt") as chats,
            gzip.open(release / MODEL.split("/")[-1] / name, "rt") as token_rows,
        ):
            n = 0
            fixture = None
            for line in chats:
                row = json.loads(line)
                require(
                    row["id"] not in seen and row["split"] == split,
                    "Repeated or mispartitioned decision",
                )
                seen.add(row["id"])
                key = (row["board"], row["seat"])
                if key != fixture:
                    fixture = key
                    game = json.loads(
                        (
                            run / "kimi" / f"board-{key[0]}-seat-{key[1]}.json"
                        ).read_text()
                    )
                move = game["moves"][row["event"]]
                require(
                    move["source"] == "kimi"
                    and row["selected_action_id"] == move["decision"]["action_id"],
                    "Mismatched source action",
                )
                require(
                    row["board_sha256"] == game["result"]["board_sha256"],
                    "Wrong layout",
                )
                require(not refs.intersection(row["requests"]), "Duplicate request")
                refs.update(row["requests"])
                final_receipt = json.loads(
                    (
                        run / "kimi-receipts" / (row["requests"][-1] + ".json")
                    ).read_text()
                )
                raw = "".join(
                    p["text"]
                    for i in final_receipt["output"]
                    if i["type"] == "message"
                    for p in i["content"]
                    if p["type"] == "output_text"
                )
                original = json.loads(
                    raw.rsplit("</think>", 1)[-1]
                    .strip()
                    .removeprefix("```json")
                    .removesuffix("```")
                    .strip()
                )
                final = row["messages"][-1]
                require(
                    json.loads(final["content"]) == original,
                    "Qwen final target differs from Kimi response",
                )
                if "trade_action" in row:
                    require(
                        original
                        == row["trade_action"]
                        == move["decision"]["trade_action"]
                        and original["action"] == move["kind"],
                        "Direct action changed",
                    )
                    if move["kind"] in ("offer", "counter"):
                        delta = [
                            original["receive"].count(r) - original["give"].count(r)
                            for r in ("wood", "brick", "sheep", "wheat", "ore")
                        ]
                        stored = (
                            delta if move["kind"] == "offer" else [-d for d in delta]
                        )
                        require(
                            stored == move["terms"],
                            "Training target exchanged different cards",
                        )
                        counts["direct_" + move["kind"] + "_targets"] += 1
                else:
                    require(
                        original == {"actionId": row["selected_action_id"]},
                        "Wrong local action ID",
                    )
                seq = 0
                for msg in row["messages"]:
                    if msg["role"] != "assistant":
                        if (
                            summary.get("trade_protocol") == "direct-trades-v2"
                            and msg["role"] == "tool"
                            and msg["name"] == "evaluate_trade"
                        ):
                            public = json.loads(msg["content"])
                            require(
                                set(public)
                                in (
                                    {"error"},
                                    {
                                        "partner",
                                        "paired_games",
                                        "builds_if_completed",
                                        "simulated_wins",
                                    },
                                ),
                                "Private simulator fields in model input",
                            )
                        continue
                    seq += 1
                    if not msg.get("trainable", True):
                        counts["excluded_invalid_batches"] += 1
                        continue
                    encoded = next(token_rows)
                    record = json.loads(encoded)
                    require(
                        record["id"] == row["id"] + f"-r{seq}",
                        "Training row order mismatch",
                    )
                    sample = CompactRows([encoded])[0]
                    ids = sample["input_ids"]
                    start = sample["labels"].count(-100)
                    require(ids[-1] == tokenizer.eos_token_id, "Missing final EOS")
                    target = tokenizer.decode(ids[start:], skip_special_tokens=False)
                    if msg.get("tool_calls"):
                        calls = [
                            json.loads(s)
                            for s in re.findall(
                                r"<tool_call>(.*?)</tool_call>",
                                target.rsplit("</think>", 1)[-1],
                                flags=re.S,
                            )
                        ]
                        require(
                            calls == [c["function"] for c in msg["tool_calls"]],
                            "Decoded tool name or arguments changed",
                        )
                    else:
                        require(
                            target.endswith(msg["content"] + tokenizer.eos_token),
                            "Decoded target changed",
                        )
                    n += 1
            require(
                next(token_rows, None) is None and n == stats["rows"],
                "Extra or missing training rows",
            )
            counts["training_rows_checked"] += n
    counts["decisions_checked"] = len(seen)
    counts["linked_receipts"] = len(refs)
    require(
        len(seen) == summary["teacher_decisions"]
        and len(refs) == summary["usage"]["requests"],
        "Missing decisions or receipts",
    )
    return dict(model=MODEL, revision=REVISION, **counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--local-tokenizers", type=Path)
    args = p.parse_args()
    result = verify(args.run, args.local_tokenizers)
    from rl_research.procedural.protocol import atomic

    atomic(args.run / "export-verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
