"""Fit a four-player Qwen LoRA to simulation-selected actions or trade verdicts."""

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from rl_research.catan_sft.qwen3_train import CompactRows, MODEL, REVISION

RESULTS = Path(__file__).resolve().parents[1] / "results"
PARENT = RESULTS / "qwen3-trade257-e1-20261127/adapter"
PARENT_SHA = "6beeeda578072f4229326b8aa3b70659695629477c38f32f19036e36504a9378"
ARMS = ("hybrid", "standalone")


def canonical_json(action):
    """Same legal JSON for a training target, gate display, or final response."""
    if not isinstance(action, dict):
        raise ValueError(f"Expected a canonical action object, got {action!r}")
    if set(action) == {"actionId"}:
        if type(action["actionId"]) is not int or action["actionId"] < 0:
            raise ValueError(f"Invalid local move index {action!r}")
        ordered = action
    elif set(action) in ({"action"}, {"action", "give", "receive"}):
        ordered = {k: action[k] for k in ("action", "give", "receive") if k in action}
    else:
        raise ValueError(f"Unknown canonical action {action!r}")
    return json.dumps(ordered, separators=(",", ":"), ensure_ascii=False)


def action_prompt(tokenizer, messages, tools=None):
    """Exact forced final prefix from catan_sft.qwen3_eval_modal.generate_completion."""
    if not messages:
        raise ValueError("Missing observed chat messages")
    prefix = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if prefix.endswith("<think>\n"):
        return prefix + "\n</think>\n\n"
    return prefix + "<think>\n\n</think>\n\n"


def gate_messages(messages, default, proposal):
    instruction = (
        "Choose the move that gives your seat the better chance of winning. "
        "Reply A to keep PPO's default or B to take the alternative.\n"
        f"A. PPO default: {canonical_json(default)}\n"
        f"B. Alternative: {canonical_json(proposal)}"
    )
    return [*messages, {"role": "user", "content": instruction}]


def gate_prompt(tokenizer, messages, default, proposal, tools=None):
    return action_prompt(tokenizer, gate_messages(messages, default, proposal), tools)


def gate_token_ids(tokenizer):
    ids = [tokenizer.encode(s, add_special_tokens=False) for s in ("A", "B")]
    if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
        raise ValueError("Gate verdicts must be distinct single tokens")
    return ids[0][0], ids[1][0]


def encode_row(tokenizer, row, arm):
    tools = row.get("tools")
    if arm == "hybrid":
        if type(row["take"]) is not bool:
            raise ValueError(f"Expected a boolean take label on {row['id']}")
        prefix = gate_prompt(
            tokenizer, row["messages"], row["default"], row["proposal"], tools
        )
        target = [gate_token_ids(tokenizer)[int(row["take"])]]
    elif arm == "standalone":
        prefix = action_prompt(tokenizer, row["messages"], tools)
        target = tokenizer.encode(
            canonical_json(row["target"]), add_special_tokens=False
        ) + [tokenizer.eos_token_id]
    else:
        raise ValueError(f"Unknown arm {arm!r}")
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    if len(prefix_ids) + len(target) > tokenizer.model_max_length:
        raise ValueError(f"Row {row['id']} exceeds the model context")
    return dict(
        id=row["id"],
        input_ids=prefix_ids + target,
        labels=[-100] * len(prefix_ids) + target,
    )


def raw_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def export_targets(data, out, arm, tokenizer, split="train"):
    """Export compact assistant-only rows, keeping board membership attached to the receipt."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ids, layouts, layout_split = set(), set(), {}
    total = targets = 0
    fd, name = tempfile.mkstemp(dir=out.parent, prefix=out.name, suffix=".tmp")
    try:
        with (
            os.fdopen(fd, "wb") as f,
            gzip.GzipFile(
                fileobj=f, filename="", mode="wb", compresslevel=2, mtime=0
            ) as stream,
        ):
            for row in raw_rows(data):
                layout, partition = row["layout"], row["split"]
                if layout_split.setdefault(layout, partition) != partition:
                    raise ValueError(f"Layout crosses splits: {layout}")
                if partition != split:
                    continue
                if row["id"] in ids:
                    raise ValueError(f"Duplicate root identity {row['id']}")
                tokenized = encode_row(tokenizer, row, arm)
                stream.write(
                    (json.dumps(tokenized, separators=(",", ":")) + "\n").encode()
                )
                ids.add(row["id"])
                layouts.add(layout)
                total += len(tokenized["input_ids"])
                targets += sum(i != -100 for i in tokenized["labels"])
            if not ids:
                raise ValueError(f"No {split} rows in {data}")
        os.replace(name, out)
    finally:
        Path(name).unlink(missing_ok=True)
    return dict(
        rows=len(ids),
        layouts=sorted(layouts),
        tokens=total,
        target_tokens=targets,
        sha256=_sha(out),
    )


def _sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def load_tokenizer(path=None, local_files_only=False):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(path or MODEL),
        revision=REVISION,
        local_files_only=local_files_only or path is not None,
    )


def train(
    data,
    output,
    arm,
    *,
    parent=None,
    expected_parent_sha=PARENT_SHA,
    tokenizer_path=None,
    device="auto",
    epochs=1,
    max_steps=-1,
    learning_rate=2e-5,
    accumulation=8,
    seed=42,
    commit=lambda: None,
    local_files_only=False,
):
    """Train the specified parent adapter. Set max_steps=1, accumulation=1 for a real smoke update."""
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import (
        AutoModelForCausalLM,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    if (
        arm not in ARMS
        or epochs <= 0
        or accumulation <= 0
        or max_steps == 0
        or learning_rate <= 0
    ):
        raise ValueError("Invalid arm or fit settings")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("Supported devices are cpu and cuda")
    if device == "cuda" and not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ):
        raise ValueError("CUDA fit requires a BF16-capable GPU")
    parent, output = Path(parent or PARENT), Path(output)
    if _sha(parent / "adapter_model.safetensors") != expected_parent_sha:
        raise ValueError("Parent LoRA digest differs")
    cfg = json.loads((parent / "adapter_config.json").read_text())
    if cfg.get("r") != 16 or cfg.get("base_model_name_or_path") != MODEL:
        raise ValueError("Expected the Qwen3-1.7B rank-16 LoRA")
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(tokenizer_path, local_files_only)
    set_seed(seed)
    # The run identity guards completed jobs as well as resumable optimizer checkpoints.
    identity = dict(
        arm=arm,
        model=MODEL,
        revision=REVISION,
        parent_sha256=expected_parent_sha,
        raw_sha256=_sha(data),
        lr=learning_rate,
        epochs=epochs,
        max_steps=max_steps,
        accumulation=accumulation,
        seed=seed,
        format="qwen4p-forced-final-v1",
        device=device,
    )
    import fcntl

    with (output / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        contract = output / "fit-config.json"
        if contract.exists() and json.loads(contract.read_text()) != identity:
            raise ValueError("Output directory belongs to a different fit")
        _json(contract, identity)
        final = output / "result.json"
        adapter = output / "adapter"
        if final.exists():
            receipt = json.loads(final.read_text())
            if _sha(adapter / "adapter_model.safetensors") != receipt["adapter_sha256"]:
                raise ValueError("Completed adapter digest differs")
            return receipt
        target_file = output / "train.jsonl.gz"
        metadata = export_targets(data, target_file, arm, tokenizer)
        _json(output / "targets.json", metadata)
        with gzip.open(target_file, "rt") as stream:
            dataset = CompactRows(stream)
        use_gpu = device == "cuda"
        model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=REVISION,
            dtype=torch.bfloat16 if use_gpu else torch.float32,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
        )
        model.config.use_cache = False
        model = PeftModel.from_pretrained(model, str(parent), is_trainable=True)
        trained_parameters = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        if not trained_parameters or any(
            "lora_" not in name
            for name, p in model.named_parameters()
            if p.requires_grad
        ):
            raise RuntimeError("Expected only trainable LoRA parameters")

        def collate(batch):
            width = max(len(r["input_ids"]) for r in batch)
            return dict(
                input_ids=torch.tensor(
                    [
                        r["input_ids"]
                        + [tokenizer.pad_token_id] * (width - len(r["input_ids"]))
                        for r in batch
                    ]
                ),
                labels=torch.tensor(
                    [r["labels"] + [-100] * (width - len(r["labels"])) for r in batch]
                ),
                attention_mask=torch.tensor(
                    [
                        [1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"]))
                        for r in batch
                    ]
                ),
            )

        class Completed(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                (output / f"checkpoint-{state.global_step}" / "complete").touch()
                commit()

        args = TrainingArguments(
            output_dir=str(output),
            use_cpu=not use_gpu,
            optim="adamw_torch_fused" if use_gpu else "adamw_torch",
            bf16=use_gpu,
            gradient_checkpointing=use_gpu,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            learning_rate=learning_rate,
            weight_decay=0.0,
            warmup_ratio=0.0,
            lr_scheduler_type="linear",
            num_train_epochs=epochs,
            max_steps=max_steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=accumulation,
            seed=seed,
            report_to=[],
            remove_unused_columns=False,
            save_strategy="steps",
            save_steps=128,
            save_total_limit=3,
            logging_steps=1 if max_steps == 1 else 16,
            disable_tqdm=True,
            dataloader_num_workers=0,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=dataset,
            data_collator=collate,
            callbacks=[Completed()],
        )
        valid = [p.parent for p in output.glob("checkpoint-*/complete")]
        latest = max(valid, key=lambda p: int(p.name.split("-")[-1]), default=None)
        training = trainer.train(resume_from_checkpoint=str(latest) if latest else None)
        if training.global_step < 1 or not math.isfinite(training.training_loss):
            raise RuntimeError("Missing optimizer update or non-finite train loss")
        model.save_pretrained(adapter)
        saved = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
        model.load_adapter(
            str(adapter), adapter_name="reload_check", is_trainable=False
        )
        loaded = get_peft_model_state_dict(model, adapter_name="reload_check")
        if saved.keys() != loaded.keys() or any(
            not torch.equal(v, loaded[k].detach().cpu()) for k, v in saved.items()
        ):
            raise RuntimeError("Saved LoRA differs on reload")
        original = load_file(str(parent / "adapter_model.safetensors"), device="cpu")
        changed = sum(not torch.equal(v, original[k]) for k, v in saved.items())
        if not changed:
            raise RuntimeError("No LoRA tensors changed")
        receipt = dict(
            **identity,
            steps=training.global_step,
            training_loss=training.training_loss,
            rows=metadata["rows"],
            total_tokens=metadata["tokens"],
            target_tokens=metadata["target_tokens"],
            trainable_parameters=trained_parameters,
            changed_tensors=changed,
            reload_verified=True,
            adapter_sha256=_sha(adapter / "adapter_model.safetensors"),
            train_seconds=training.metrics.get("train_runtime"),
        )
        _json(final, receipt)
        commit()
        return receipt


class GateScorer:
    """Probability of TAKE under the trained two-verdict decoding rule."""

    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.ids = gate_token_ids(tokenizer)

    @classmethod
    def from_adapter(
        cls, adapter, device="auto", tokenizer_path=None, local_files_only=False
    ):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=REVISION,
            dtype=dtype,
            local_files_only=local_files_only,
            attn_implementation="sdpa",
        )
        return cls(
            PeftModel.from_pretrained(base, str(adapter)).to(device),
            load_tokenizer(tokenizer_path, local_files_only),
        )

    def probability(self, messages, default, proposal, tools=None):
        import torch

        text = gate_prompt(self.tokenizer, messages, default, proposal, tools)
        ids = self.tokenizer.encode(
            text, add_special_tokens=False, return_tensors="pt"
        ).to(self.model.device)
        with torch.inference_mode():
            logits = self.model(
                input_ids=ids, logits_to_keep=1, use_cache=False
            ).logits[0, -1]
            return float(logits[list(self.ids)].float().softmax(-1)[1])


def calibrate(scored):
    """Choose a development threshold maximizing layout-balanced, paired win gain."""
    from collections import Counter

    rows = list(scored)
    if not rows or any(row["split"] not in ("dev", "validation") for row in rows):
        raise ValueError("Calibration requires development roots")
    by_layout = Counter(row["layout"] for row in rows)
    by_probability = {}
    for row in rows:
        p, gain = row["probability"], row["gain"]
        if gain is None or not (
            math.isfinite(gain) and -1 <= gain <= 1 and 0 <= p <= 1
        ):
            raise ValueError(
                "Calibration needs a paired gain and finite probability per root"
            )
        increment, count = by_probability.get(p, (0.0, 0))
        by_probability[p] = (
            increment + gain / (len(by_layout) * by_layout[row["layout"]]),
            count + 1,
        )
    # Serving compares probability > threshold. A threshold of 1 always defers.
    best, threshold, best_taken, total_gain, taken = 0.0, 1.0, 0, 0.0, 0
    for p, (gain, count) in sorted(by_probability.items(), reverse=True):
        if p == 0:
            break
        total_gain += gain
        taken += count
        if total_gain > best + 1e-12:
            best, threshold, best_taken = total_gain, math.nextafter(p, 0.0), taken
    return dict(
        threshold=threshold,
        comparison=">",
        calibration_gain=best,
        overrides=best_taken,
        roots=len(rows),
        layouts=len(by_layout),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    export = commands.add_parser("export")
    score = commands.add_parser("score")
    for command in (fit, export, score):
        command.add_argument("--data", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--tokenizer-path", type=Path)
        command.add_argument("--local-files-only", action="store_true")
    for command in (fit, export):
        command.add_argument("--arm", choices=ARMS, required=True)
    for command in (fit, score):
        command.add_argument(
            "--device", choices=("cpu", "cuda", "auto"), default="auto"
        )
    fit.add_argument("--parent", type=Path)
    fit.add_argument("--expected-parent-sha", default=PARENT_SHA)
    fit.add_argument("--epochs", type=int, default=1)
    fit.add_argument("--max-steps", type=int, default=-1)
    fit.add_argument("--learning-rate", type=float, default=2e-5)
    fit.add_argument("--accumulation", type=int, default=8)
    score.add_argument("--adapter", type=Path, required=True)
    score.add_argument(
        "--split", default="dev", choices=("train", "dev", "validation", "final")
    )
    score.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        print(
            json.dumps(
                train(**{k: v for k, v in vars(args).items() if k != "command"}),
                indent=2,
            )
        )
    elif args.command == "export":
        tokenizer = load_tokenizer(args.tokenizer_path, args.local_files_only)
        print(
            json.dumps(
                export_targets(args.data, args.output, args.arm, tokenizer), indent=2
            )
        )
    else:
        model = GateScorer.from_adapter(
            args.adapter, args.device, args.tokenizer_path, args.local_files_only
        )
        scored = []
        for row in raw_rows(args.data):
            if row["split"] == args.split:
                probability = model.probability(
                    row["messages"], row["default"], row["proposal"], row.get("tools")
                )
                scored.append(
                    dict(
                        id=row["id"],
                        split=row["split"],
                        layout=row["layout"],
                        probability=probability,
                        gain=row.get("gain"),
                    )
                )
        if not scored:
            raise ValueError(f"No {args.split} rows to score")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result = {"scores": scored}
        if args.calibrate:
            result["calibration"] = calibrate(scored)
        _json(args.output, result)


if __name__ == "__main__":
    main()
