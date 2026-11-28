"""Synchronous flat and shallow-tree GRPO using TRL's clipped token loss."""

import gzip
import hashlib
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from trl import GRPOConfig, GRPOTrainer

from .positions import START_SHA, RUN, game, read, rows, atomic
from .sampling import Engine, key, group_scores, credit
from .scheduler import batch_rollout

BASE = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
WEIGHTS = Path("/weights")
PARENT = WEIGHTS / "qwen3-trade50-e1-20261125/adapter"


class GameTrainer(GRPOTrainer):
    """Condition token probabilities on the exact legal sampling support recorded by vLLM."""

    def _get_per_token_logps_and_entropies(
        self, model, input_ids, attention_mask, logits_to_keep, **kwargs
    ):
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            position_ids=(attention_mask.cumsum(1) - 1).clamp_min(0),
            logits_to_keep=logits_to_keep + 1,
        ).logits[:, :-1]
        conditional = (
            logits.gather(-1, self.support.clamp_min(0)).float() / self.temperature
        )
        probs = conditional.masked_fill(self.support < 0, -torch.inf).log_softmax(-1)
        entropy = -(probs.exp() * probs.nan_to_num()).sum(-1)
        return probs.gather(-1, self.selected.unsqueeze(-1)).squeeze(-1), entropy


def pack(pieces, device):
    prefix = max(len(seg["prompt"]) + lo for seg, lo, hi, a in pieces)
    n = max(hi - lo for seg, lo, hi, a in pieces)
    size = (len(pieces), n)
    inp = dict(
        prompt_ids=torch.zeros((len(pieces), prefix), dtype=torch.long),
        prompt_mask=torch.zeros((len(pieces), prefix), dtype=torch.long),
        completion_ids=torch.zeros(size, dtype=torch.long),
        completion_mask=torch.zeros(size, dtype=torch.long),
        old_per_token_logps=torch.zeros(size),
        advantages=torch.zeros(size),
    )
    width = max(
        len(choice) for seg, lo, hi, _ in pieces for choice in seg["support"][lo:hi]
    )
    support = torch.full((*size, width), -1, dtype=torch.long)
    support[:, :, 0] = 0
    selected = torch.zeros(size, dtype=torch.long)
    for i, (seg, lo, hi, advantage) in enumerate(pieces):
        prompt = seg["prompt"] + seg["ids"][:lo]
        tokens = seg["ids"][lo:hi]
        length = len(tokens)
        inp["prompt_ids"][i, -len(prompt) :] = torch.tensor(prompt)
        inp["prompt_mask"][i, -len(prompt) :] = 1
        inp["completion_ids"][i, :length] = torch.tensor(tokens)
        inp["completion_mask"][i, :length] = 1
        inp["old_per_token_logps"][i, :length] = torch.tensor(seg["logprobs"][lo:hi])
        inp["advantages"][i, :length] = advantage
        choices = seg["support"][lo:hi]
        support[i, :length] = torch.tensor(
            [c + [-1] * (width - len(c)) for c in choices]
        )
        selected[i, :length] = torch.tensor(
            [c.index(t) for c, t in zip(choices, tokens, strict=True)]
        )
    return (
        {k: v.to(device) for k, v in inp.items()},
        support.to(device),
        selected.to(device),
    )


def update(trainer, pieces, deadline=0):
    model = trainer.model
    model.train()
    tokens = sum(hi - lo for _, lo, hi, _ in pieces)
    trainer.current_gradient_accumulation_steps = 1
    trainer.optimizer.zero_grad(set_to_none=True)
    errors = []
    total_loss = 0.0
    for idx, piece in enumerate(pieces):
        if deadline and time.time() >= deadline:
            trainer.optimizer.zero_grad(set_to_none=True)
            return None
        batch, trainer.support, trainer.selected = pack([piece], model.device)
        ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
        mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
        n = batch["completion_ids"].shape[1]
        with torch.no_grad():
            model.set_adapter("sftref")
            batch["ref_per_token_logps"] = trainer._get_per_token_logps_and_entropies(
                model, ids, mask, n
            )[0]
            model.set_adapter("default")
            if idx == 0:
                current = trainer._get_per_token_logps_and_entropies(
                    model, ids, mask, n
                )[0]
                errs = (current - batch["old_per_token_logps"]).abs()[
                    batch["completion_mask"].bool()
                ]
                errors.append(float(errs.mean()))
                if errors[-1] > 0.08:
                    raise ValueError(
                        f"Mean behavior log-probability parity error {errors[-1]}"
                    )
        batch["num_items_in_batch"] = tokens
        loss = trainer._compute_loss(model, batch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite TRL loss")
        loss.backward()
        total_loss += float(loss.detach())
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    if not math.isfinite(grad):
        raise ValueError("Nonfinite RL gradient")
    if deadline and time.time() >= deadline:
        trainer.optimizer.zero_grad(set_to_none=True)
        return None
    trainer.optimizer.step()
    kl = float(
        sum(trainer._metrics["train"]["kl"]) / len(trainer._metrics["train"]["kl"])
    )
    trainer._metrics["train"].clear()
    return dict(
        loss=total_loss,
        reference_kl=kl,
        grad_norm=grad,
        logprob_mae=max(errors),
        updated_tokens=tokens,
    )


def development_scores(engine, pool, development):
    evalrows = []
    for j in range(0, len(development), 16):
        for row, group, w, _ in batch_rollout(
            engine,
            pool,
            development[j : j + 16],
            False,
            0,
            64,
            "development",
            True,
        ):
            d = group[0]
            outcomes = w[key(d.move)]
            evalrows.append(
                dict(
                    root=row[1]["prompt_hash"],
                    layout=row[0]["layout"],
                    role=row[1]["role"],
                    move=d.move,
                    chosen=key(d.move),
                    winners=outcomes,
                    reasoning=d.reason_tokens,
                    win=sum(x == row[0]["seat"] for x in outcomes) / 64,
                )
            )
    return evalrows


def make_trainer(path, output, training):
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = snapshot_download(BASE, revision=REV)
    tokenizer = AutoTokenizer.from_pretrained(base)
    tokenizer.padding_side = "left"
    engine = Engine(tokenizer, base)
    model = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ),
        str(path),
        is_trainable=True,
    )
    args = GRPOConfig(
        output_dir=str(output / "trl"),
        bf16=True,
        report_to="none",
        num_generations=4,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=3e-6,
        max_completion_length=16384,
        temperature=0.6,
        beta=0.02,
        epsilon=0.2,
        loss_type="dapo",
        disable_dropout=True,
        use_vllm=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        scale_rewards=False,
    )
    trainer = GameTrainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        train_dataset=Dataset.from_dict(
            {"prompt": [x[1]["prompt_hash"] for x in training]}
        ),
        reward_funcs=lambda completions, **kwargs: [0.0] * len(completions),
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.load_adapter(str(PARENT), adapter_name="sftref", is_trainable=False)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    model.set_adapter("default")
    trainer.create_optimizer()
    return engine, trainer


def run(arm, pilot, output, volume, deadline=0):
    from transformers import set_seed
    import numpy as np
    import wandb

    if arm not in ("flat", "tree"):
        raise ValueError(arm)
    set_seed(71801)
    game.initialize()
    with (PARENT / "adapter_model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == START_SHA
    data = read(
        RUN / "positions.json"
        if pilot
        else WEIGHTS / RUN.name / "prepared-balanced.json"
    )
    training = rows(data, "pilot" if pilot else "train")
    development = rows(data, "dev")
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "state.json"
    state = (
        read(receipt)
        if receipt.exists()
        else dict(step=0, roots=0, generated=0, elapsed=0, evals=[])
    )
    if state.get("finished"):
        return state
    path = output / state["adapter"] if state["step"] else PARENT
    engine, trainer = make_trainer(path, output, training)
    model = trainer.model
    if state["step"]:
        trainer.optimizer.load_state_dict(
            torch.load(
                output / state["adapter"] / "optimizer.pt", map_location=model.device
            )
        )
    runid = RUN.name + "-" + arm
    wb = (
        None
        if pilot
        else wandb.init(
            entity="aarche-carnegie-mellon-university",
            project="tinysettler-llm",
            group=RUN.name,
            id=runid,
            name=runid,
            resume="allow",
            config=dict(
                arm=arm,
                parent_sha=START_SHA,
                worlds=16,
                group_size=4,
                training_hours=8,
                reasoning_target=512,
            ),
        )
    )
    if not pilot:
        import modal

        barrier = modal.Dict.from_name(RUN.name + "-clock", create_if_missing=True)
        barrier.put(arm, time.time(), skip_if_exists=True)
        other = "flat" if arm == "tree" else "tree"
        waiting = time.monotonic()
        while not barrier.contains(other):
            if time.monotonic() - waiting > 600:
                raise TimeoutError("Other arm did not initialize")
            time.sleep(2)
        deadline = max(barrier.get("flat"), barrier.get("tree")) + 8 * 3600
        state["deadline"] = deadline
    last = time.monotonic()
    if not pilot:
        state["wandb_url"] = wb.url
    pool = ProcessPoolExecutor(
        8, mp_context=mp.get_context("spawn"), initializer=game.initialize
    )
    tree = arm == "tree"

    state["parent_sha256"] = START_SHA
    state["positions_sha256"] = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    try:
        while True:
            step = state["step"]
            cursor = state["roots"]
            engine.use(path, step + 1)
            if not pilot:
                hour = min(8, int(max(0, time.time() - (deadline - 28800)) // 7200) * 2)
                if hour not in state["evals"]:
                    evalrows = (
                        read(WEIGHTS / RUN.name / "development-sft.json")["rows"]
                        if hour == 0
                        else development_scores(engine, pool, development)
                    )
                    atomic(output / f"development-{hour}.json", evalrows)
                    baseline = read(output / "development-0.json")
                    assert [r["root"] for r in baseline] == [
                        r["root"] for r in evalrows
                    ]
                    eval_metrics = {}
                    for category in ("overall", "board", "trade"):
                        paired = [
                            (a, b)
                            for a, b in zip(evalrows, baseline, strict=True)
                            if category == "overall"
                            or ((a["role"] == "board") == (category == "board"))
                        ]
                        boards = {}
                        for a, b in paired:
                            boards.setdefault(a["layout"], []).append(
                                a["win"] - b["win"]
                            )
                        gains = np.array([np.mean(v) for v in boards.values()])
                        rng = np.random.default_rng(71801)
                        interval = np.quantile(
                            rng.choice(gains, (5000, len(gains))).mean(1),
                            [0.025, 0.975],
                        )
                        eval_metrics.update(
                            {
                                f"development/{category}_{k}": float(v)
                                for k, v in {
                                    "win": np.mean([a["win"] for a, b in paired]),
                                    "gain": np.mean(gains),
                                    "ci_low": interval[0],
                                    "ci_high": interval[1],
                                    "disagreement": np.mean(
                                        [a["chosen"] != b["chosen"] for a, b in paired]
                                    ),
                                    "invalid": sum(
                                        a["move"] is None for a, b in paired
                                    ),
                                    "tool_calls": sum(
                                        len(a["move"]["tools"])
                                        for a, b in paired
                                        if a["move"]
                                    ),
                                    "latency_p50": np.median(
                                        [
                                            a["move"]["elapsed_seconds"]
                                            for a, b in paired
                                            if a["move"]
                                        ]
                                    ),
                                    "latency_p95": np.quantile(
                                        [
                                            a["move"]["elapsed_seconds"]
                                            for a, b in paired
                                            if a["move"]
                                        ],
                                        0.95,
                                    ),
                                    "reasoning_p50": np.median(
                                        [a["reasoning"] for a, b in paired]
                                    ),
                                    "reasoning_p95": np.quantile(
                                        [a["reasoning"] for a, b in paired], 0.95
                                    ),
                                }.items()
                            }
                        )
                    state.setdefault("development", {})[str(hour)] = eval_metrics
                    state["evals"].append(hour)
                    atomic(receipt, state)
                    volume.commit()
                    wb.log(eval_metrics)
                    wb.log(
                        {
                            "development/hour": hour,
                            "development/win": np.mean([r["win"] for r in evalrows]),
                            "development/median_reasoning": np.median(
                                [r["reasoning"] for r in evalrows]
                            ),
                            "updates": step,
                        }
                    )
            if (pilot and cursor >= len(training)) or (
                not pilot and time.time() >= deadline
            ):
                if not pilot and 8 not in state["evals"]:
                    continue
                break
            n = 8 if pilot else 32
            batch = [
                training[(cursor + i) % len(training)]
                for i in range(min(n, len(training) - cursor) if pilot else n)
            ]
            tic = time.monotonic()
            engine.reset_batch_timing()
            result = batch_rollout(
                engine,
                pool,
                batch,
                tree,
                step,
                16,
                "training-pilot" if pilot else "training",
            )
            queue_timing = engine.batch_timing()
            pieces = []
            reasons = []
            sims = 0
            different = 0
            forks = 0
            trace = []
            score_variety = changed_forks = improved_forks = all_tokens = caps = 0
            pure_rewards = []
            for row, group, w, successors in result:
                rewards = group_scores(group, w, row[0]["seat"])
                pure = [
                    sum(v == row[0]["seat"] for v in w[key(d.move)]) / 16 for d in group
                ]
                pure_rewards.extend(pure)
                score_variety += len(set(pure)) > 1
                all_tokens += sum(
                    len(seg["ids"])
                    for d in group
                    for rnd in d.rounds
                    for seg in rnd["segments"]
                )
                caps += sum(x.count(-1) for x in w.values())
                if tree:
                    changed_forks += sum(
                        b.split is not None and key(a.move) != key(b.move)
                        for a, b in zip(group[:2], group[2:], strict=True)
                    )
                    improved_forks += sum(
                        b.split is not None and p2 > p1
                        for b, p1, p2 in zip(group[2:], pure[:2], pure[2:], strict=True)
                    )
                pieces.extend(credit(group, rewards, tree))
                reasons.extend(d.reason_tokens for d in group)
                sims += sum(len(a) for a in w.values())
                different += len(w) > 1
                forks += sum(d.split is not None for d in group)
                trace.append(
                    dict(
                        board=row[0]["board"],
                        root=row[1],
                        scores=w,
                        successor_sha256=successors,
                        successor_hash_version=2,
                        rewards=rewards,
                        leaves=[vars(d) for d in group],
                    )
                )
            collected = time.monotonic() - tic
            if not pilot and time.time() >= deadline:
                continue
            metrics = update(trainer, pieces, 0 if pilot else deadline)
            if metrics is None:
                continue
            duration = time.monotonic() - tic
            step += 1
            dest = output / f"checkpoint-{step:05}"
            model.save_pretrained(
                dest, selected_adapters=["default"], save_embedding_layers=False
            )
            torch.save(trainer.optimizer.state_dict(), dest / "optimizer.pt")
            with gzip.open(
                output / f"batch-{step:05}.json.gz", "wt", compresslevel=1
            ) as f:
                json.dump(trace, f, separators=(",", ":"))
            metrics.update(
                roots=len(batch),
                decisions=len(reasons),
                distinct_move_groups=different,
                scheduler_version=2,
                **queue_timing,
                forks=forks,
                changed_forks=changed_forks,
                improved_forks=improved_forks,
                shared_tokens=all_tokens - metrics["updated_tokens"],
                pure_win_reward=float(np.mean(pure_rewards)),
                distinct_win_groups=score_variety,
                truncations=caps,
                median_reasoning=float(np.median(reasons)),
                p95_reasoning=float(np.quantile(reasons, 0.95)),
                terminal_simulations=sims,
                rollout_seconds=collected,
                update_seconds=duration - collected,
                batch_seconds=duration,
            )
            state.update(
                step=step,
                roots=cursor + len(batch),
                adapter=dest.name,
                generated=state["generated"] + metrics["updated_tokens"],
                elapsed=state["elapsed"] + time.monotonic() - last,
            )
            if (
                state["generated"] // 500000
                > (state["generated"] - metrics["updated_tokens"]) // 500000
            ):
                state.setdefault("token_checkpoints", []).append(
                    dict(step=step, tokens=state["generated"], adapter=dest.name)
                )
            last = time.monotonic()
            state.setdefault("batches", []).append(metrics)
            atomic(receipt, state)
            volume.commit()
            print(arm, step, metrics, flush=True)
            if wb:
                wb.log(
                    {
                        "updates": step,
                        "roots_seen": state["roots"],
                        "generated_tokens": state["generated"],
                        "wall_hours": (time.time() - (deadline - 28800)) / 3600,
                        "estimated_compute_usd": max(
                            0, time.time() - (deadline - 28800)
                        )
                        * (0.000694 + 8 * 0.0000131 + 32 * 0.00000222),
                        **metrics,
                    }
                )
            path = dest
        state["finished"] = True
        import shutil

        selected = output / "selected" / "adapter"
        selected.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copyfile(path / name, selected / name)
        with (selected / "adapter_model.safetensors").open("rb") as f:
            state["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        state["phase"] = "pilot_complete" if pilot else "paused_after_eight_hours"
        atomic(receipt, state)
        volume.commit()
        if wb:
            wb.summary.update({"phase": state["phase"], "checkpoint": str(path)})
            wb.finish()
        return state
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def prepare_rollins(volume, balanced=False):
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    from .positions import collect, next_leadin

    game.initialize()
    directory = WEIGHTS / RUN.name
    out = directory / ("prepared-balanced.json" if balanced else "prepared.json")
    data = read(RUN / "positions.json")
    indices = (
        [i for i in range(len(data["train"])) if i % 4 == (i // 4) % 4]
        if balanced
        else list(range(0, len(data["train"]), 4))
    )
    if not out.exists():
        baseline = directory / "prepared.json"
        cached = read(baseline)["train"] if balanced and baseline.exists() else []
        base = snapshot_download(BASE, revision=REV)
        engine = Engine(AutoTokenizer.from_pretrained(base), base)
        engine.use(PARENT, 1)
        for start in range(0, len(indices), 12):
            work = []
            for index in indices[start : start + 12]:
                b = data["train"][index]
                cache = directory / "sft-leadins" / f"{b['board']}.json"
                if cache.exists():
                    data["train"][index] = read(cache)
                elif cached and index % 4 == 0:
                    data["train"][index] = cached[index]
                else:
                    work.append((index, b, {}, cache))
            for step in range(2):
                jobs = []
                for index, b, h, cache in work:
                    row = next_leadin(b, h)
                    jobs.append(
                        (
                            row,
                            engine.workers.submit(
                                engine.sample,
                                row,
                                game.seed("sft-lead", b["board"], step),
                            ),
                        )
                    )
                for (_, b, h, _), (row, f) in zip(work, jobs, strict=True):
                    d = f.result().move
                    if d is None:
                        raise ValueError("SFT lead-in failed")
                    h[row[1]["event"]] = {
                        k: d[k] for k in ("trade_action", "action_id") if k in d
                    }
            for index, b, h, cache in work:
                updated = collect((b["split"], b["board"], 8), h)
                assert updated["layout"] == b["layout"]
                atomic(cache, updated)
                data["train"][index] = updated
            volume.commit()
            print(
                "SFT seats prepared",
                min(start + 12, len(indices)),
                "/",
                len(indices),
                flush=True,
            )
        atomic(out, data)
        volume.commit()
    data = read(out)
    seats = [data["train"][i]["seat"] for i in indices]
    return dict(
        boards=len(indices),
        sft_decisions=sum(
            isinstance(a, dict) for b in data["train"] for a in b["moves"]
        ),
        roots=len(rows(data, "train")),
        boards_by_seat=[seats.count(i) for i in range(4)],
    )


def shared_baseline(volume):
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download

    out = WEIGHTS / RUN.name / "development-sft.json"
    if out.exists():
        existing = read(out)
        return {
            "roots": len(existing["rows"]),
            "seconds": existing["seconds"],
            "parent_sha": existing["parent_sha"],
        }
    game.initialize()
    with (PARENT / "adapter_model.safetensors").open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == START_SHA
    development = rows(read(RUN / "positions.json"), "dev")
    base = snapshot_download(BASE, revision=REV)
    engine = Engine(AutoTokenizer.from_pretrained(base), base)
    engine.use(PARENT, 1)
    tic = time.monotonic()
    with ProcessPoolExecutor(
        8, mp_context=mp.get_context("spawn"), initializer=game.initialize
    ) as pool:
        result = development_scores(engine, pool, development)
    seconds = time.monotonic() - tic
    atomic(out, {"rows": result, "seconds": seconds, "parent_sha": START_SHA})
    volume.commit()
    return {"roots": len(result), "seconds": seconds, "parent_sha": START_SHA}
