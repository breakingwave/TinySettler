"""Sample exact multi-call game decisions, optionally continuing a shared token prefix."""

import asyncio
import hashlib
import json
import math
import threading
import time
from collections import Counter
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field


@dataclass
class Decision:
    rounds: list = field(default_factory=list)
    move: dict | None = None
    reason_tokens: int = 0
    split: tuple | None = None

    def candidates(self):
        return [
            (seg["entropy"][k], (i, j, k))
            for i, r in enumerate(self.rounds)
            if not r["final"]
            for j, seg in enumerate(r["segments"])
            for k, options in enumerate(seg["support"])
            if len(options) > 1
        ]


class Engine:
    def __init__(self, tokenizer, model_path, *, max_model_len=16384):
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        self.tokenizer = tokenizer
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

        async def start():
            args = AsyncEngineArgs(
                model=model_path,
                tokenizer=model_path,
                dtype="bfloat16",
                enable_lora=True,
                max_lora_rank=16,
                max_loras=1,
                max_cpu_loras=2,
                max_model_len=max_model_len,
                max_num_seqs=24,
                gpu_memory_utilization=0.32,
                enforce_eager=True,
                enable_prefix_caching=True,
                logprobs_mode="processed_logprobs",
                max_logprobs=128,
                disable_log_stats=True,
            )
            return AsyncLLMEngine.from_engine_args(args)

        self.engine = self.wait(start())
        self.request = None
        self.pending_requests = 0
        self.reset_batch_timing()
        # A workflow waiting on a CPU tool does not occupy a vLLM sequence.
        self.workflow_limit = 48
        self.cpu_slots = threading.BoundedSemaphore(6)
        self.workers = ThreadPoolExecutor(max_workers=self.workflow_limit)

    def reset_batch_timing(self):
        assert self.pending_requests == 0
        self.queue_seconds = Counter()
        self.last_queue_change = time.monotonic()

    def change_queue_size(self, delta):
        now = time.monotonic()
        self.queue_seconds[self.pending_requests] += now - self.last_queue_change
        self.pending_requests += delta
        self.last_queue_change = now

    def batch_timing(self):
        assert self.pending_requests == 0
        self.change_queue_size(0)
        elapsed = sum(self.queue_seconds.values())
        return dict(
            mean_outstanding_requests=sum(n * t for n, t in self.queue_seconds.items())
            / elapsed,
            peak_outstanding_requests=max(self.queue_seconds),
            fraction_without_inference_requests=self.queue_seconds[0] / elapsed,
            fraction_with_full_inference_queue=sum(
                t for n, t in self.queue_seconds.items() if n >= 24
            )
            / elapsed,
        )

    def use(self, path, version):
        from vllm.lora.request import LoRARequest

        self.request = LoRARequest(f"rl-{version}", version, str(path))

    def wait(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result()

    async def generate(self, prompt, limit, seed, constraint, reported=32, *, allowed=None):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(
            temperature=0.6,
            top_k=20,
            top_p=0.95,
            max_tokens=limit,
            seed=seed,
            logprobs=reported,
            structured_outputs=constraint,
            allowed_token_ids=allowed,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        self.change_queue_size(1)
        try:
            async for result in self.engine.generate(
                {"prompt_token_ids": prompt},
                params,
                uuid.uuid4().hex,
                lora_request=self.request,
            ):
                out = result.outputs[0]
        finally:
            self.change_queue_size(-1)
        ids = list(out.token_ids)
        logs, support, entropies = [], [], []
        for idx, vals in zip(ids, out.logprobs, strict=True):
            finite = {
                int(k): float(v.logprob)
                for k, v in vals.items()
                if math.isfinite(v.logprob)
            }
            if idx not in finite or not finite:
                raise ValueError("Sampler omitted chosen token")
            mass = sum(math.exp(v) for v in finite.values())
            if abs(mass - 1) > 0.025:
                if reported < 128:
                    return await self.generate(prompt, limit, seed, constraint, 128, allowed=allowed)
                raise ValueError(f"Truncated sampling support sums to {mass}")
            support.append(list(finite))
            logs.append(finite[idx])
            entropies.append(-sum(math.exp(v) * v for v in finite.values()))
        return dict(
            prompt=prompt,
            ids=ids,
            logprobs=logs,
            support=support,
            entropy=entropies,
            text=out.text,
            finish=out.finish_reason,
        )

    def sample(self, row, path_seed, ancestor=None, fork=None):
        from .positions import restore

        with self.cpu_slots:
            match, menu = restore(row)
        return self.sample_at(match, menu, path_seed, ancestor, fork)

    def sample_at(self, match, menu, path_seed, ancestor=None, fork=None):
        from .positions import game, panel
        from vllm.sampling_params import StructuredOutputsParams

        sampled = Decision(split=fork)
        tok = self.tokenizer

        def backend(
            messages,
            count,
            final,
            identity,
            out,
            settings,
            tools,
            *,
            direct_move=False,
            response_schema=None,
        ):
            ri = len(sampled.rounds)
            if fork and ri < fork[0]:
                rnd = ancestor.rounds[ri]
            else:
                prompt = tok.apply_chat_template(
                    messages,
                    tools=tools,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                if final:
                    prompt += (
                        "\n</think>\n\n"
                        if prompt.endswith("<think>\n")
                        else "<think>\n\n</think>\n\n"
                    )
                prefix = tok.encode(prompt, add_special_tokens=False)
                constraint = None
                if final:
                    constraint = (
                        StructuredOutputsParams(json=response_schema)
                        if response_schema
                        else StructuredOutputsParams(
                            choice=[
                                json.dumps({"actionId": i}, separators=(",", ":"))
                                for i in range(count)
                            ]
                        )
                    )
                limit = (768 if response_schema else 32) if final else 512
                segments = []

                def piece(inputs, budget):
                    j = len(segments)
                    seed = game.seed(path_seed, ri, j) % (2**31)
                    if fork and ri == fork[0] and j < fork[1]:
                        return ancestor.rounds[ri]["segments"][j]
                    old = None
                    cut = 0
                    if fork and (ri, j) == fork[:2]:
                        old = ancestor.rounds[ri]["segments"][j]
                        assert inputs == old["prompt"]
                        cut = fork[2]
                    partial = old["ids"][:cut] if old else []
                    seg = self.wait(
                        self.generate(inputs + partial, budget - cut, seed, constraint)
                    )
                    if cut:
                        for k in ("ids", "logprobs", "support", "entropy"):
                            seg[k] = old[k][:cut] + seg[k]
                        seg["text"] = (
                            tok.decode(seg["ids"], skip_special_tokens=False)
                            .removesuffix("<|im_end|>")
                            .removesuffix("<|endoftext|>")
                        )
                        seg["prompt"] = inputs
                    return seg

                first = piece(prefix, limit)
                segments.append(first)
                text = first["text"]
                if not final and first["finish"] == "length":
                    inputs = prefix + first["ids"]
                    if "</think>" not in text and not text.lstrip().startswith(
                        ("<tool_call>", "{")
                    ):
                        marker = "\n</think>\n\n"
                        inputs += tok.encode(marker, add_special_tokens=False)
                        text += marker
                    tail = piece(inputs, min(16384 - len(inputs), 16384 - limit))
                    segments.append(tail)
                    text += tail["text"]
                rnd = dict(final=final, text=text, segments=segments)
            sampled.rounds.append(rnd)
            kind, value = panel.read_answer(rnd["text"], count, direct_move)
            if kind == "calls":
                value = [(None, v) for v in value]
            return (
                kind,
                value,
                dict(request=hashlib.sha256(rnd["text"].encode()).hexdigest()),
            )

        try:
            sampled.move = panel.decide(
                "qwen",
                match,
                menu,
                None,
                {},
                qwen_backend=backend,
                tool_slot=self.cpu_slots,
            )
        except ValueError as exc:
            if "did not return a legal action on its final round" not in str(exc):
                raise
        for rnd in sampled.rounds:
            if not rnd["final"] and "</think>" in rnd["text"]:
                thinking = (
                    rnd["text"].split("</think>", 1)[0].split("<think>")[-1].strip()
                )
                sampled.reason_tokens += len(
                    tok.encode(thinking, add_special_tokens=False)
                )
        return sampled


def key(move):
    if move is None:
        return "invalid"
    terms = move.get("trade_action")
    if terms is None:
        return str(move["action_id"])
    if terms["action"] in {"pass", "accept", "decline"}:
        return terms["action"]
    return json.dumps(
        [terms["action"], sorted(terms["give"]), sorted(terms["receive"])],
        separators=(",", ":"),
    )


def group_scores(group, winners, seat):
    result = []
    for d in group:
        outcomes = winners[key(d.move)]
        win = sum(x == seat for x in outcomes) / len(outcomes) if outcomes else 0.0
        cost = 0.01 * min(1, max(0, (d.reason_tokens - 512) / 512))
        result.append(win - cost)
    return result


def credit(group, rewards, tree):
    """Return disjoint sampled segments with per-token credit and no duplicated prefix."""
    mean = sum(rewards) / len(rewards)
    for i, decision in enumerate(group):
        branch = i % 2
        fork = group[branch + 2].split if tree else None
        parent = (rewards[branch] + rewards[branch + 2]) / 2
        for ri, rnd in enumerate(decision.rounds):
            for j, seg in enumerate(rnd["segments"]):
                n = len(seg["ids"])
                shared = (
                    n
                    if fork and (ri, j) < fork[:2]
                    else fork[2]
                    if fork and (ri, j) == fork[:2]
                    else 0
                )
                if shared and i < 2:
                    yield seg, 0, shared, parent - mean
                if shared < n:
                    a = (
                        (rewards[i] - mean + rewards[i] - parent) / 2
                        if fork
                        else rewards[i] - mean
                    )
                    yield seg, shared, n, a
