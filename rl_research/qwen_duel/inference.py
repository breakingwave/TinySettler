"""Native, bounded-thinking action selection using the browser agent's prompts."""
import json
import subprocess

import mlx.core as mx
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import apply_top_p

from .weights import ROOT, load_model


def prompts(budget):
    js = """
    import {catanSystem} from './src/catan-agent.js';
    import {boundedReasoningMessages, selectionMessages, THINKING_PREFIX} from './src/catan-thinking.js';
    const budget = Number(process.argv[1]);
    const system = catanSystem(budget > 0);
    const reason = boundedReasoningMessages([{role:'system',content:system}], budget)[0].content;
    const select = selectionMessages([{role:'user',content:''}], '__DRAFT__')[0].content;
    console.log(JSON.stringify({system, reason, select, prefix:THINKING_PREFIX}));
    """
    return json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js, str(budget)], cwd=ROOT))


def draft_sampler():
    # Identical prompts receive the same random stream regardless of batching.
    key = mx.random.key(42)

    def sample(logp):
        nonlocal key
        key, draw = mx.random.split(key)
        scaled = logp.astype(mx.float32) / 0.6
        normalized = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
        return mx.random.categorical(apply_top_p(normalized, 0.95), key=draw)

    return sample


class Qwen:
    def __init__(self, budget):
        self.model, self.tokenizer = load_model()
        self.budget = budget
        self.text = prompts(budget)
        self.eos = [self.tokenizer.token_to_id(x) for x in ("<|im_end|>", "<|endoftext|>")]
        self.think_close = self.tokenizer.token_to_id("</think>")
        self.brace, = self.encode("}")
        self.digits = {self.encode(str(i))[0]: str(i) for i in range(10)}
        if len(self.digits) != 10 or self.encode("10}") != self.encode("1") + self.encode("0") + [self.brace]:
            raise ValueError("Unexpected Qwen digit tokenization")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def set_board(self, board):
        self.headers = {}
        for stage in (("reason", "system") if self.budget else ("system",)):
            header = f"<|im_start|>system\n{self.text[stage]}<|im_end|>\n<|im_start|>user\n{board}\n"
            ids = self.encode(header)[:-2]  # Allow tokenizer merges at the text boundary.
            cache = make_prompt_cache(self.model)
            for pos in range(0, len(ids), 256):
                self.model(mx.array([ids[pos:pos + 256]]), cache=cache)
                mx.eval([c.state for c in cache])
            self.headers[stage] = header, ids, cache

    def constrain(self, count):
        paths = {str(i) for i in range(count)}
        digits = self.digits

        def process(tokens, logits):
            tail = tokens[-4:].tolist()
            if tail[-1] == self.brace:
                legal = self.eos
            else:
                prefix = ""
                for token in reversed(tail):
                    if token not in digits:
                        break
                    prefix = digits[token] + prefix
                legal = [tok for tok, digit in digits.items()
                         if any(p.startswith(prefix + digit) for p in paths)]
                if prefix in paths:
                    legal.append(self.brace)
            if not legal:
                raise ValueError("No legal JSON continuation")
            masked = mx.full(logits.shape, -mx.inf, logits.dtype)
            masked[:, legal] = logits[:, legal]
            return masked

        return process

    def generate(self, stage, endings, limit, stops, samplers=None, processors=None):
        header, prefix, cache = self.headers[stage]
        suffixes = []
        for end in endings:
            ids = self.encode(header + end)
            if ids[:len(prefix)] != prefix or len(ids) + limit > 8192:
                raise ValueError("Prompt prefix or context length mismatch")
            suffixes.append(ids[len(prefix):])
        engine = BatchGenerator(self.model, max_tokens=limit, stop_tokens=[[s] for s in stops],
                                prefill_step_size=256, prefill_batch_size=len(endings))
        uids = engine.insert(suffixes, caches=[cache] * len(suffixes), samplers=samplers,
                             logits_processors=processors)
        output = {uid: [] for uid in uids}
        try:
            while replies := engine.next_generated():
                for r in replies:
                    output[r.uid].append(r.token)
        finally:
            engine.close()
        return [output[uid] for uid in uids]

    def choose(self, requests):
        observations, counts = zip(*requests, strict=True)
        assistant = "<|im_end|>\n<|im_start|>assistant\n"
        drafts = [[] for _ in requests]
        suffix = [""] * len(requests)
        if self.budget:
            start = assistant + "<think>\n" + self.text["prefix"]
            stops = [self.think_close, *self.eos]
            drafts = self.generate("reason", [obs + start for obs in observations], self.budget,
                                   stops, samplers=[draft_sampler() for _ in requests])
            suffix = [self.text["select"].replace("__DRAFT__", self.text["prefix"] +
                      self.tokenizer.decode([tok for tok in draft if tok not in stops]))
                      for draft in drafts]
        json_start = '{"actionId":'
        selection = [obs + tail + assistant + "<think>\n\n</think>\n\n" + json_start
                     for obs, tail in zip(observations, suffix, strict=True)]
        choices = self.generate("system", selection, 5, [self.brace],
                                processors=[[self.constrain(n)] for n in counts])
        results = []
        for tokens, draft, n in zip(choices, drafts, counts, strict=True):
            raw = json_start + self.tokenizer.decode(tokens)
            idx = json.loads(raw)["actionId"]
            if type(idx) is not int or not 0 <= idx < n:
                raise ValueError(f"Invalid Qwen response {raw}")
            results.append(dict(actionId=idx, output=raw, reasoning_tokens=len(draft),
                                closed=bool(draft and draft[-1] == self.think_close)))
        return results
