# Catan tool-use SFT

Supervised demonstrations from Kimi K3.1 Pro, low reasoning, playing two-player Catan against greedy PPO checkpoint 1900. PPO chose the initial settlements. Kimi used the strategy guide and could call the two PPO planning tools. The corpus includes wins and losses and covers all verified Kimi decisions in six panels. Both students have identical decision IDs and board splits. On the newest 30 boards the tested agent had first seat on odd boards and second seat on even boards. The complete corpus covers 100 layouts and 120 matched board-and-seat fixtures.

| Split | Boards | Kimi games | Decisions | Assistant replies |
|---|---:|---:|---:|---:|
| train | 80 | 100 | 4,543 | 9,883 |
| validation | 10 | 10 | 408 | 879 |
| test | 10 | 10 | 418 | 903 |

All 70 previously assigned boards retain their split. The newest panel adds three validation boards and three test boards. A board's seats, turns and tool rounds stay together. Holdouts were chosen by a deterministic hash of the board layout, stratified by seat without using game outcomes. The remaining boards, including all development panels used for previous analysis, are in training. Prompts were reconstructed by replay and checked against their saved hashes.

## Local corpus files

The instructions below apply to the locally retained corpus export.

The two exports use the official [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) and [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) templates. Each model directory contains train, validation, and test files in compressed JSONL. Each row supervises one assistant reply. Input IDs use that model's pinned official tokenizer and native tool-call format with thinking enabled. Labels mask all context tokens with -100 and supervise the current reply, including available reasoning, tool calls or the final action, and the end-of-message token. Context includes previous tool calls and their results. Prior private reasoning was omitted from the subsequent model inputs to match the teacher interaction. Final moves use the archived legal-menu action ID. No rows were truncated or padded.

| Model | Tokenizer revision | Training target tokens | Longest complete example, tokens |
|---|---|---:|---:|
| Qwen3.5-2B | 15852e8c16360a2fea060d615a32b45270f8a8fc | 2,180,468 | 6,974 |
| Qwen3-1.7B | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e | 1,955,823 | 6,655 |

Load the prepared rows from the unpacked directory:

```python
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorForSeq2Seq

model_name = "Qwen3.5-2B"  # or Qwen3-1.7B
folder = Path(model_name)
dataset = load_dataset("json", data_files={
    split: str(folder / f"{split}.jsonl.gz")
    for split in ("train", "validation", "test")
}).remove_columns("id")
import json
revision = json.loads((folder / "stats.json").read_text())["revision"]
tokenizer = AutoTokenizer.from_pretrained("Qwen/" + model_name, revision=revision)
collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100)
```

Pass the tokenized splits and collator to a causal-language-model trainer. Preserve the supplied labels. The collator pads a batch and supplies its attention mask. Choose a context length covering the longest example above to retain the complete targets.

## Source conversations and annotations

- `conversations/` contains one record per game decision with the board hash, local decision ID, tool schemas, structured messages, and recorded teacher reasoning. A reply ID appends its one-based round to the decision ID. Tool messages retain call IDs and the returned data.
- `rollout-labels.jsonl.gz` contains 886 optional training annotations for previous paired-rollout positions. Each lists the Kimi and evaluator menu IDs and the four joint winner counts over 512 shared continuations. Join on decision ID. These labels are excluded from model inputs and preserve the teacher's original action and reasoning.
- `matched-scores.csv` contains the verified final scores for both agents against standalone PPO, with repository-relative paths to game archives. Standalone PPO and evaluator-only moves are excluded from teacher targets.
- `splits.json`, `corpus.json`, and each model's `stats.json` record board assignments, trace coverage, tokenizer revisions, and split-level token counts. Only completed tool calls and accepted final actions are supervision targets. Any retry prompts actually sent are retained as context.
- `SHA256SUMS` lists file checksums. The export and tokenization entry points are `rl_research.catan_sft.export` and `rl_research.catan_sft.tokenize_chats` in the TinySettler repository.
