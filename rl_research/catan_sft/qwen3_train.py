"""Qwen3-1.7B LoRA SFT shared by the Colab pilot and the Modal run."""
import argparse
import gzip
import hashlib
import json
import math
import random
import time
from array import array
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ENTITY = "aarche-carnegie-mellon-university"
PROJECT = "tinysettler-llm"
SEED = 42
DIGESTS = {
    "train": "c3cc2e372545f138a95735275f712d379d8116f4dfd7f8e48ff0d415753a519e",
    "validation": "d3936ec076f76292c6127553b8e00b28cb66494f651123b400922387ab152e0f",
}


class CompactRows:
    """Store each token once. Reconstruct the original assistant-only loss mask on access."""
    def __init__(self, stream):
        self.rows = []
        for line in stream:
            row = json.loads(line)
            ids, labels = row["input_ids"], row["labels"]
            start = labels.count(-100)
            if not (0 < start < len(ids) and labels == [-100]*start + ids[start:]):
                raise ValueError(f"Malformed target mask in {row['id']}")
            self.rows.append((array("i", ids), start))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        tokens, start = self.rows[index]
        ids = tokens.tolist()
        return {"input_ids": ids, "labels": [-100]*start + ids[start:]}


def read_rows(directory, split, pilot, *, digests=None, compact=False):
    path = directory / f"{split}.jsonl.gz"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != (digests or DIGESTS)[split]:
            raise ValueError(f"Unexpected {split} file for this release")
    with gzip.open(path, "rt") as stream:
        if compact and not pilot:
            return CompactRows(stream)
        rows = [json.loads(line) for line in stream]
    if pilot:
        longest = max(range(len(rows)), key=lambda i: len(rows[i]["labels"]))
        indices = random.Random(SEED).sample(range(len(rows)), 256 if split == "train" else 32)
        if longest not in indices:
            indices[0] = longest
        rows = [rows[i] for i in indices]
    return rows


def attach_lora(model, multimodal):
    import torch
    from peft import LoraConfig, get_peft_model
    targets = "all-linear"
    if multimodal:
        targets = [f"model.language_model.{name}" for name, module in model.model.language_model.named_modules()
                   if isinstance(module, torch.nn.Linear)]
        if not targets:
            raise ValueError("No decoder projections found")
        model.config.text_config.use_cache = False
    model.config.use_cache = False
    return get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                           target_modules=targets, task_type="CAUSAL_LM"))


def train(directory, output, pilot, run_id, commit=lambda: None, provider=None, recipe=None):
    import torch
    import wandb
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select a BF16-capable CUDA GPU for this configuration")
    set_seed(SEED)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        return json.loads((output / "result.json").read_text())

    config = recipe or {}
    model_name = config.get("model", MODEL)
    revision = config.get("revision", REVISION)
    digests = config.get("dataset_sha256", DIGESTS)
    epochs = config.get("epochs", 1)
    pad_id = config.get("pad_id", 151643)
    train_rows = read_rows(directory, "train", pilot, digests=digests, compact=bool(recipe))
    final_test_only = config.get("final_test_only", False)
    val_rows = None if final_test_only else read_rows(directory, "validation", pilot, digests=digests, compact=bool(recipe))
    multimodal = model_name == "Qwen/Qwen3.5-2B"
    loader = AutoModelForCausalLM
    if multimodal:
        from transformers import Qwen3_5ForConditionalGeneration
        from transformers.models.qwen3_5.modeling_qwen3_5 import chunk_gated_delta_rule
        if chunk_gated_delta_rule is None:
            raise RuntimeError("The Qwen3.5 GPU image must provide the fused gated-delta training kernel")
        loader = Qwen3_5ForConditionalGeneration
    model = loader.from_pretrained(model_name, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa")
    if config.get("parent_adapter"):
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file
        parent = Path(config["parent_adapter"])
        model.config.use_cache = False
        model = PeftModel.from_pretrained(model, parent, is_trainable=True)
        saved = load_file(str(parent / "adapter_model.safetensors"))
        loaded = get_peft_model_state_dict(model)
        if saved.keys() != loaded.keys() or any(not torch.equal(saved[k], loaded[k].detach().cpu()) for k in saved):
            raise ValueError("Starting adapter differs from the selected parent")
        del saved, loaded
    else:
        model = attach_lora(model, multimodal)
    def collate(rows):
        width = max(len(row["input_ids"]) for row in rows)
        lengths = [len(row["input_ids"]) for row in rows]
        return {
            "input_ids": torch.tensor([r["input_ids"] + [pad_id] * (width-n) for r,n in zip(rows,lengths)]),
            "labels": torch.tensor([r["labels"] + [-100] * (width-n) for r,n in zip(rows,lengths)]),
            "attention_mask": (torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]).long(),
        }

    class MeasuredTrainer(Trainer):
        tokens_seen = 0
        longest_seen = 0
        def training_step(self, model, inputs, num_items_in_batch=None):
            self.tokens_seen += int(inputs["attention_mask"].sum().item())
            self.longest_seen = max(self.longest_seen, inputs["input_ids"].shape[1])
            return super().training_step(model, inputs, num_items_in_batch)

    class CommitCheckpoint(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            if recipe and state.global_step == state.max_steps:
                control.should_log = True
            if state.global_step == config.get("timing_step"):
                seconds = time.monotonic() - self.started
                timing = dict(step=state.global_step, seconds=seconds, tokens=trainer.tokens_seen,
                              tokens_per_second=trainer.tokens_seen / seconds)
                print("TIMING_PILOT", json.dumps(timing), flush=True)
                wandb.run.summary["timing_pilot"] = timing

        def on_evaluate(self, args, state, control, metrics, **kwargs):
            if config.get("parent_adapter") and "eval_loss" in metrics:
                print("HELD_OUT", json.dumps(dict(step=state.global_step, loss=metrics["eval_loss"],
                                                  seconds=metrics["eval_runtime"])), flush=True)

        def on_save(self, args, state, control, **kwargs):
            (output / f"checkpoint-{state.global_step}" / "complete").touch()
            commit()

    args = TrainingArguments(
        output_dir=str(output), num_train_epochs=epochs, learning_rate=config.get("learning_rate", 1e-4), warmup_ratio=0.03,
        optim="adamw_torch_fused", lr_scheduler_type="linear", weight_decay=0.0,
        per_device_train_batch_size=1, gradient_accumulation_steps=8, per_device_eval_batch_size=1,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=2 if pilot else config.get("log_steps", 10),
        save_strategy="no" if pilot else "steps", save_steps=config.get("save_steps", 100),
        eval_strategy="no" if pilot or final_test_only else "steps", eval_steps=config.get("eval_steps", 300), prediction_loss_only=True,
        report_to=["wandb"], remove_unused_columns=False, seed=SEED, dataloader_num_workers=0,
        disable_tqdm=True if config.get("timing_step") else None,
        save_total_limit=3, restore_callback_states_from_checkpoint=False,
    )
    complete = [p.parent for p in output.glob("checkpoint-*/complete")]
    latest = max(complete, key=lambda p: int(p.name.split("-")[-1]), default=None)
    trainer = MeasuredTrainer(model=model, args=args, train_dataset=train_rows, eval_dataset=val_rows,
                              data_collator=collate, callbacks=[CommitCheckpoint()])
    stage = f"{provider or 'colab'}-pilot" if pilot else "modal-sft"
    student = model_name.split("/")[-1].lower()
    with wandb.init(entity=ENTITY, project=PROJECT, id=run_id, resume="allow", name=f"{student}-{stage}-{run_id}",
                    job_type=stage, group=config.get("group", "qwen3-1.7b-100-boards"), mode="online", config={
                        "base_model": model_name, "revision": revision, "dataset_sha256": digests, "epochs": epochs,
                        "train_rows": len(train_rows), "validation_rows": len(val_rows) if val_rows is not None else 0, "lora_rank": 16,
                        "lora_alpha": 32, "gpu": torch.cuda.get_device_name(), "seed": SEED,
                        "eval_steps": args.eval_steps, "save_steps": args.save_steps,
                        "gradient_accumulation_steps": args.gradient_accumulation_steps,
                    }) as run:
        if config.get("parent_adapter"):
            run.config.update({k: config[k] for k in ("parent_sha256", "learning_rate", "train_games", "held_out_games")})
            if latest is None and not final_test_only:
                baseline = trainer.evaluate()
                run.summary["parent_held_out_loss"] = baseline["eval_loss"]
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        training = trainer.train(resume_from_checkpoint=str(latest) if latest else None)
        elapsed = time.monotonic()-started
        train_loss = training.training_loss
        if recipe:
            if training.global_step != config["expected_steps"]:
                raise RuntimeError("The configured optimizer schedule did not finish")
            # Trainer's per-invocation loss counter restarts on resume. The log
            # history includes earlier checkpoints and the final partial window.
            last_step, total = 0, 0.0
            for entry in trainer.state.log_history:
                if "loss" in entry and entry["step"] > last_step:
                    total += entry["loss"] * (entry["step"] - last_step)
                    last_step = entry["step"]
            if last_step != training.global_step:
                raise RuntimeError("Incomplete training loss history")
            train_loss = total / last_step
        if final_test_only:
            val_rows = read_rows(directory, "test", False, digests=digests, compact=True)
            score = trainer.evaluate(eval_dataset=val_rows, metric_key_prefix="test")
            loss = score["test_loss"]
            scores = dict(test_loss=loss, test_seconds=score["test_runtime"], test_rows=len(val_rows),
                          test_tokens=sum(len(ids) for ids, _ in val_rows.rows))
        else:
            validation = trainer.evaluate()
            loss = validation["eval_loss"]
            scores = dict(validation_loss=loss, validation_seconds=validation["eval_runtime"],
                          validation_tokens=sum(len(row["input_ids"]) for row in val_rows))
        if not math.isfinite(loss) or not math.isfinite(train_loss):
            raise RuntimeError("Training or validation loss is non-finite")
        if pilot and trainer.longest_seen != 6655:
            raise RuntimeError("Pilot missed the longest training example")
        model.save_pretrained(output / "adapter")
        report = dict(model=model_name, revision=revision, stage=stage, run_url=run.url, run_id=run.id,
                      dataset_sha256=digests, gpu=torch.cuda.get_device_name(),
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      train_tokens_per_second=trainer.tokens_seen/elapsed,
                      training_seconds=elapsed, **scores,
                      tokens_this_session=trainer.tokens_seen, longest_train_tokens=trainer.longest_seen,
                      train_loss=train_loss, steps=trainer.state.global_step)
        run.summary.update(report)
        if config.get("parent_adapter"):
            report["held_out_history"] = [
                {"step": row["step"], "loss": row["eval_loss"]} for row in trainer.state.log_history
                if "eval_loss" in row
            ]
            report["parent_sha256"] = config["parent_sha256"]
        if final_test_only:
            with (output / "adapter/adapter_model.safetensors").open("rb") as saved_adapter:
                report["adapter_sha256"] = hashlib.file_digest(saved_adapter, "sha256").hexdigest()
            run.summary.update({"adapter_sha256": report["adapter_sha256"], "parent_sha256": report["parent_sha256"],
                                "training_games": config["train_games"], "test_games": config["held_out_games"]})
    temp = output / "result.tmp"
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(output / "result.json")
    commit()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.output, args.pilot, args.run_id), indent=2))
