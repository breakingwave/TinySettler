"""Offline checks and launch manifests for both three-epoch student jobs."""
import gzip
import hashlib
import json
import math
from pathlib import Path

from .prepare_300 import OLD, OUT, SPLITS


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_student(name, gpu, padding, eos, vocab_size):
    folder = OUT / name
    stats = json.loads((folder / "stats.json").read_text())
    corpus = json.loads((OUT / "corpus.json").read_text())
    assignments = json.loads((OUT / "splits.json").read_text())
    seen = set()
    for split in SPLITS:
        metrics = stats["splits"][split]
        target_count = token_count = longest = rows = 0
        expected = []
        with gzip.open(OUT / "conversations" / f"{split}.jsonl.gz", "rt") as f:
            for line in f:
                turn = json.loads(line)
                assert assignments[turn["board_sha256"]] == split
                rounds = sum(m["role"] == "assistant" for m in turn["messages"])
                expected.extend(f"{turn['id']}-r{i+1}" for i in range(rounds))
        old_count = 0
        with gzip.open(folder / f"{split}.jsonl.gz") as stream, gzip.open(OLD / name / f"{split}.jsonl.gz") as old:
            for reply, line in zip(expected, stream, strict=True):
                baseline = old.readline()
                if baseline:
                    assert baseline == line
                    old_count += 1
                row = json.loads(line)
                ids, labels = row["input_ids"], row["labels"]
                n = labels.count(-100)
                assert row["id"] == reply and reply not in seen
                assert 0 < n < len(ids) and labels == [-100]*n + ids[n:]
                assert min(ids) >= 0 and max(ids) < vocab_size and ids[-1] == eos
                seen.add(reply)
                rows += 1
                token_count += len(ids)
                target_count += len(ids)-n
                longest = max(longest,len(ids))
            assert not old.readline()
        assert old_count == json.loads((OLD / name / "stats.json").read_text())["splits"][split]["rows"]
        assert rows == metrics["rows"] == corpus[split]["rows"]
        assert (token_count, target_count, longest) == (metrics["input_tokens"],metrics["target_tokens"],metrics["max_length"])
    total_steps = math.ceil(corpus["train"]["rows"]/8)*3
    recipe = dict(model=stats["model"], revision=stats["revision"], epochs=3, gpu=gpu,
                  pad_id=padding, log_steps=40, eval_steps=1340, save_steps=400,
                  expected_steps=total_steps, group="catan-300-boards-3-epochs",
                  dataset_sha256={s:digest(folder / f"{s}.jsonl.gz") for s in ("train","validation")})
    (folder / "recipe.json").write_text(json.dumps(recipe, indent=2)+"\n")
    print(name, len(seen), "verified replies", flush=True)
    return seen


if __name__ == "__main__":
    first = verify_student("Qwen3-1.7B", "A100-80GB", 151643, 151645, 151936)
    second = verify_student("Qwen3.5-2B", "A100-80GB", 248044, 248046, 248320)
    assert first == second
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and p.suffix in {".gz",".json"})
    (OUT / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(OUT)}\n" for p in files))
