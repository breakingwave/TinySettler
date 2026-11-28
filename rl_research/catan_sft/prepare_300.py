"""Combine the two audited Kimi releases, keeping each board in a single split."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
OLD = RESULTS / "qwen-catan-sft-100-boards"
NEW = RESULTS / "kimi-low-v7-fresh-2026112301"
OUT = RESULTS / "qwen-catan-sft-300-boards"
SPLITS = ("train", "validation", "test")


def verify_source(folder, paths):
    entries = dict(line.split("  ", 1)[::-1] for line in (folder / "SHA256SUMS").read_text().splitlines())
    for name in paths:
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == entries[name], name


def prepare():
    sources = [f"conversations/{s}.jsonl.gz" for s in SPLITS]
    verify_source(OLD, ["splits.json", *sources])
    verify_source(NEW, ["manifest.json", "pooled-games.csv", "conversations.jsonl.gz", "pooled-results.json"])
    split = json.loads((OLD / "splits.json").read_text())
    manifest = json.loads((NEW / "manifest.json").read_text())
    boards = [b["sha256"] for b in manifest["boards"]]
    assert len(split) == 100 and len(set(boards)) == len(boards) == 200 and set(split).isdisjoint(boards)
    boards.sort(key=lambda b: hashlib.sha256(("qwen-sft-split-v1/" + b).encode()).digest())
    split.update(dict.fromkeys(boards[:20], "validation"))
    split.update(dict.fromkeys(boards[20:40], "test"))
    split.update(dict.fromkeys(boards[40:], "train"))
    with (NEW / "pooled-games.csv").open() as f:
        games = {(int(r["panel_seed"]), int(r["board"]), int(r["seat"])): r["board_sha256"]
                 for r in csv.DictReader(f)}
    assert len(games) == 520 and set(games.values()) == set(split)
    conv = OUT / "conversations"
    conv.mkdir(parents=True, exist_ok=True)
    seen = set()
    fixtures = set()
    stats = {s: Counter() for s in SPLITS}
    with ExitStack() as stack:
        outputs = {s:stack.enter_context(gzip.GzipFile(str(conv / (s + ".partial")), "wb", mtime=0)) for s in SPLITS}
        for original, source in [*zip(SPLITS, (OLD / name for name in sources)), (None, NEW / "conversations.jsonl.gz")]:
            with gzip.open(source, "rb") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = row["panel_seed"], row["board"], row["seat"]
                    sha = row["board_sha256"]
                    dest = split[sha]
                    assert games[key] == sha and row["id"] not in seen
                    assert (original == dest) if original else (key[0] == manifest["panel_seed"])
                    seen.add(row["id"])
                    fixtures.add(key)
                    outputs[dest].write(line)
                    stats[dest]["decisions"] += 1
                    stats[dest]["rows"] += sum(m["role"] == "assistant" for m in row["messages"])
    assert fixtures == games.keys() and len(seen) == 5369 + 19076
    for s in SPLITS:
        stats[s]["boards"] = sum(v == s for v in split.values())
        stats[s]["games"] = sum(split[sha] == s for sha in games.values())
        (conv / (s + ".partial")).replace(conv / (s + ".jsonl.gz"))
    (OUT / "splits.json").write_text(json.dumps(split, indent=2, sort_keys=True) + "\n")
    (OUT / "corpus.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    prepare()
