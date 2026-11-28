"""CPU smoke check of real Qwen LoRA weights using the Mac's cached MLC browser base.

The native 4-bit checkpoint is reconstructed to FP16. FP32 matmuls keep the Mac
CPU fast. The smoke supports last-block and full-adapter updates. Production uses the original BF16 base.
"""

import argparse
import json
import shutil
import time
import resource
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from rl_research.qwen_duel import weights
from . import fit

TOKENIZER = fit.RESULTS / "kimi-4p-open-trade-v2-trade-aware-100/tokenizers/Qwen3-1.7B"
PEFT_PREFIX = "base_model.model."


def _unpack(codes, scales):
    """MLC q4f16_1 packs eight offset-by-seven 4-bit values per word."""
    result = np.empty((len(codes), codes.shape[1] * 8), dtype=np.float16)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    for start in range(0, len(codes), 128):
        end = start + 128
        digits = ((codes[start:end, :, None] >> shifts) & 15).reshape(
            len(codes[start:end]), -1, 32
        )
        values = (digits.astype(np.int16) - 7).astype(np.float16)
        result[start:end] = (values * scales[start:end, :, None]).reshape(
            len(values), -1
        )
    return result


class Projection(nn.Module):
    """Keep frozen weights in FP16, run Accelerate's fast FP32 CPU multiplication."""

    def __init__(self, weight, a, b, scale, dropout, trainable):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.a = nn.Parameter(a, requires_grad=trainable)
        self.b = nn.Parameter(b, requires_grad=trainable)
        self.scale = scale
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return F.linear(x, self.weight.float()) + self.scale * F.linear(
            F.linear(self.dropout(x), self.a), self.b
        )


class LocalQwen:
    def __init__(self, parent=fit.PARENT, threads=4):
        self.parent = Path(parent)
        self.threads = threads
        self.parent_sha = weights.checksum(
            self.parent / "adapter_model.safetensors", "sha256"
        )
        if self.parent_sha != fit.PARENT_SHA:
            raise ValueError("Expected the pinned 257-game adapter")
        torch.set_num_threads(threads)
        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
        config = Qwen3Config.from_pretrained(TOKENIZER, local_files_only=True)
        config._attn_implementation = "sdpa"
        for name, expected in weights.METADATA.items():
            if weights.checksum(weights.CACHE / name, "sha256") != expected:
                raise ValueError(f"Invalid pinned MLC metadata {name}")
        adapter_config = json.loads((self.parent / "adapter_config.json").read_text())
        if adapter_config["base_model_name_or_path"] != fit.MODEL:
            raise ValueError("PEFT base model mismatch")
        scale = adapter_config["lora_alpha"] / adapter_config["r"]
        cfg = json.loads((weights.CACHE / "mlc-chat-config.json").read_text())[
            "model_config"
        ]
        for key in (
            "hidden_size",
            "head_dim",
            "num_hidden_layers",
            "vocab_size",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "rms_norm_eps",
            "tie_word_embeddings",
        ):
            if cfg[key] != getattr(config, key):
                raise ValueError(f"MLC and model disagree on {key}")
        if cfg["rope_theta"] != config.rope_parameters["rope_theta"]:
            raise ValueError("Rotary embedding frequency differs")
        with torch.device("meta"):
            self.model = Qwen3ForCausalLM(config)
        self.model.model.rotary_emb = Qwen3RotaryEmbedding(config)
        arrays = {}
        for shard in json.loads((weights.CACHE / "ndarray-cache.json").read_text())[
            "records"
        ]:
            path = weights.CACHE / shard["dataPath"]
            if weights.checksum(path, "md5") != shard["md5sum"]:
                raise ValueError(f"Invalid pinned MLC weights {path.name}")
            for r in shard["records"]:
                arrays[r["name"]] = np.memmap(
                    path,
                    dtype=r["dtype"],
                    mode="r",
                    offset=r["byteOffset"],
                    shape=tuple(r["shape"]),
                )
        original = load_file(str(self.parent / "adapter_model.safetensors"))
        self.adapter = {}
        for key, value in arrays.items():
            if key.endswith(".q_scale"):
                continue
            if key.endswith(".q_weight"):
                base = key.removesuffix(".q_weight")
                value = _unpack(value, arrays[base + ".q_scale"])
            else:
                base = key.removesuffix(".weight")
                value = np.array(value, copy=True)
            if base.endswith(".c_attn"):
                q = config.num_attention_heads * config.head_dim
                k = config.num_key_value_heads * config.head_dim
                names = [
                    base.replace(".c_attn", "." + s + "_proj") for s in ("q", "k", "v")
                ]
                pieces = np.split(value, [q, q + k])
            elif base.endswith(".gate_up_proj"):
                names = [
                    base.replace("gate_up_proj", s + "_proj") for s in ("gate", "up")
                ]
                pieces = np.split(value, 2)
            else:
                names, pieces = [base], [value]
            for name, piece in zip(names, pieces, strict=True):
                module = self.model.get_submodule(name)
                tensor = torch.from_numpy(piece)
                if tuple(tensor.shape) != tuple(module.weight.shape):
                    raise ValueError(f"Base shape mismatch on {name}")
                a, b = [PEFT_PREFIX + name + ".lora_" + s + ".weight" for s in "AB"]
                if isinstance(module, nn.Linear):
                    last = f"model.layers.{config.num_hidden_layers - 1}."
                    pa, pb = original[a], original[b]
                    if pa.shape != (
                        adapter_config["r"],
                        tensor.shape[1],
                    ) or pb.shape != (tensor.shape[0], adapter_config["r"]):
                        raise ValueError(f"Invalid adapter dimensions on {name}")
                    layer = Projection(
                        tensor,
                        pa,
                        pb,
                        scale,
                        adapter_config["lora_dropout"],
                        name.startswith(last),
                    )
                    self.model.set_submodule(name, layer)
                    self.adapter[a], self.adapter[b] = layer.a, layer.b
                else:
                    data = (
                        tensor.half()
                        if isinstance(module, nn.Embedding)
                        else tensor.float()
                    )
                    module.weight = nn.Parameter(data, requires_grad=False)
        self.model.lm_head.weight = self.model.model.embed_tokens.weight
        if self.adapter.keys() != original.keys() or len(original) != 392:
            raise ValueError("Expected all 392 adapter tensors")
        if any(p.is_meta for p in self.model.parameters()) or any(
            b.is_meta for b in self.model.buffers()
        ):
            raise ValueError("Missing Qwen weights or buffers")
        self.model.eval()

    def set_adapter(self, directory):
        state = load_file(str(Path(directory) / "adapter_model.safetensors"))
        if state.keys() != self.adapter.keys():
            raise ValueError("Adapter keys differ")
        with torch.no_grad():
            for k, p in self.adapter.items():
                if p.shape != state[k].shape or p.dtype != state[k].dtype:
                    raise ValueError(f"Adapter tensor differs on {k}")
                p.copy_(state[k])

    def hidden(self, ids, cache=None, use_cache=False):
        ids = torch.as_tensor(ids).reshape(1, -1)
        embeddings = self.model.model.embed_tokens(ids).float()
        out = self.model.model(
            inputs_embeds=embeddings, past_key_values=cache, use_cache=use_cache
        )
        return out.last_hidden_state, out.past_key_values

    def logits(self, h):
        return torch.cat(
            [
                F.linear(h, block.float())
                for block in self.model.model.embed_tokens.weight.split(8192)
            ],
            dim=-1,
        )

    def train_one(self, row, arm, dest, learning_rate=3e-5, full_adapter=False):
        started = time.monotonic()
        torch.set_num_threads(self.threads)
        torch.manual_seed(257)
        last = f"model.layers.{self.model.config.num_hidden_layers - 1}."
        for name, parameter in self.adapter.items():
            parameter.requires_grad_(
                full_adapter or name.startswith(PEFT_PREFIX + last)
            )
        if full_adapter:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.model.train()
        self.set_adapter(self.parent)
        encoded = fit.encode_row(self.tokenizer, row, arm)
        start = next(i for i, y in enumerate(encoded["labels"]) if y != -100)
        ids, ys = encoded["input_ids"], torch.tensor(encoded["labels"][start:])
        opt = torch.optim.AdamW(
            [p for p in self.adapter.values() if p.requires_grad],
            lr=learning_rate,
            weight_decay=0.0,
        )
        opt.zero_grad(set_to_none=True)
        h, _ = self.hidden(ids[:-1])
        loss = F.cross_entropy(self.logits(h[0, start - 1 :]), ys)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        norm = nn.utils.clip_grad_norm_(
            opt.param_groups[0]["params"], 1.0, error_if_nonfinite=True
        )
        if norm.item() <= 0:
            raise ValueError("Zero adapter gradient")
        opt.step()
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: p.detach().contiguous() for k, p in self.adapter.items()},
            str(dest / "adapter_model.safetensors"),
            metadata={"format": "pt"},
        )
        shutil.copyfile(
            self.parent / "adapter_config.json", dest / "adapter_config.json"
        )
        self.set_adapter(self.parent)
        disk = load_file(str(dest / "adapter_model.safetensors"))
        changed = sum(not torch.equal(v, self.adapter[k]) for k, v in disk.items())
        self.set_adapter(dest)
        self.model.eval()
        if not changed or any(
            not torch.equal(v, self.adapter[k]) for k, v in disk.items()
        ):
            raise ValueError("Failed weight update/reload verification")
        return dict(
            arm=arm,
            id=row["id"],
            loss=float(loss.detach()),
            gradient_norm=float(norm),
            steps=1,
            tokens=len(ids),
            target_tokens=len(ys),
            loaded_tensors=len(disk),
            changed_tensors=changed,
            last_block_only=not full_adapter,
            trainable_tensors=sum(p.requires_grad for p in self.adapter.values()),
            runtime_seconds=round(time.monotonic() - started, 3),
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            reload_verified=True,
            base=weights.MODEL,
            base_revision=weights.REVISION,
            parent_sha256=self.parent_sha,
            adapter_sha256=weights.checksum(
                dest / "adapter_model.safetensors", "sha256"
            ),
        )

    @torch.inference_mode()
    def decide(self, prompt, actions):
        """Greedy legal JSON over the current finite menu, reusing each shared prefix."""
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not actions:
            raise ValueError("Empty legal menu")
        choices = [
            (
                tuple(
                    self.tokenizer.encode(
                        fit.canonical_json(a), add_special_tokens=False
                    )
                    + [self.tokenizer.eos_token_id]
                ),
                a,
            )
            for a in actions
        ]
        consumed, cache, pending = 0, None, ids
        while len(choices) > 1:
            possible = sorted({seq[consumed] for seq, _ in choices})
            if len(possible) == 1:
                pending = [*pending, possible[0]]
            else:
                h, cache = self.hidden(pending, cache, True)
                head = self.model.model.embed_tokens.weight[possible].float()
                token = possible[int(F.linear(h[0, -1], head).argmax())]
                choices = [(seq, a) for seq, a in choices if seq[consumed] == token]
                pending = [token]
            consumed += 1
        return choices[0][1]

    @torch.inference_mode()
    def gate(self, messages, tools, default, proposal):
        prompt = fit.gate_prompt(self.tokenizer, messages, default, proposal, tools)
        h, _ = self.hidden(self.tokenizer.encode(prompt, add_special_tokens=False))
        head = self.model.model.embed_tokens.weight[
            list(fit.gate_token_ids(self.tokenizer))
        ].float()
        return F.linear(h[0, -1], head).softmax(-1)[1].item()

    def proposal(self, match, menu):
        from . import roots, serving

        messages, tools = serving.public_input(match, menu)
        legal = [roots.action_for(match, menu, slot) for slot in range(len(menu))]
        public = [roots.wire_action(match, menu, action) for action in legal]
        answer = self.decide(fit.action_prompt(self.tokenizer, messages, tools), public)
        return legal[public.index(answer)]

    def live_gate(self, match, menu, default, proposal):
        from . import roots, serving

        messages, tools = serving.public_input(match, menu)
        return self.gate(
            messages,
            tools,
            roots.wire_action(match, menu, default),
            roots.wire_action(match, menu, proposal),
        )


def _live_root(model, registry):
    from rl_research.four_player import llm_panel
    from . import roots

    split = registry["splits"]["dev"]
    match = roots.make_match(split, 1, 0)
    if match.fingerprint != registry["layouts"]["dev"]["1"]:
        raise ValueError("Smoke board differs from audited split")
    prefix = []
    trials = []
    while not match.finished():
        menu = match.menu()
        default = roots.ppo_action(match, menu)
        if (
            match.table.window is None
            and llm_panel.source_for(match, "qwen", menu) == "qwen"
        ):
            root = roots.root_record(match, menu, split=split, board=1, prefix=prefix)
            proposal = model.proposal(match, menu)
            trials.append(
                dict(
                    root_id=root["root_id"],
                    event=root["event"],
                    default=default,
                    proposal=proposal,
                )
            )
            if proposal != default:
                return root, default, proposal, trials
        roots.play_action(match, menu, default)
        prefix.append(default)
    raise RuntimeError(
        f"SFT made no board disagreement on this fixture ({len(trials)} trials)"
    )


def _advance(root, action):
    from . import roots

    match, menu = roots.restore_root(root)
    roots.play_action(match, menu, action)
    return dict(
        history_events=len(match.history),
        move=match.history[-1],
        finished=bool(match.finished()),
    )


def smoke(dataset, out, checkpoints, threads, registry_file=None, full_adapter=False):
    from rl_research.procedural.protocol import atomic, read
    from . import roots

    dataset, out, checkpoints = Path(dataset), Path(out), Path(checkpoints)
    out.mkdir(parents=True, exist_ok=True)
    registry = read(registry_file or dataset / "registry.json")
    model = LocalQwen(threads=threads)
    print("Verified and loaded all 392 parent tensors", flush=True)
    root, default, proposal, trials = _live_root(model, registry)
    live = dict(
        root_id=root["root_id"],
        board=root["board"],
        layout=root["layout"],
        event=root["event"],
        seat=root["seat"],
        prompt_hash=root["prompt_hash"],
        protocol="suggested-menu forced-final Q4 CPU",
        parent_sha256=model.parent_sha,
        trials=trials,
        default=default,
        proposal=proposal,
        applied=_advance(root, proposal),
    )
    atomic(out / "parent-live.json", live)
    print(f"Applied real SFT proposal at event {root['event']}", flush=True)
    for arm in fit.ARMS:
        file = dataset / arm / "train.jsonl"
        if not file.exists():
            raise FileNotFoundError(f"Require merged simulator labels at {file}")
        row = next(
            r for r in fit.raw_rows(file) if r["split"] == "train" and r["reliable"]
        )
        if row["layout"] == root["layout"]:
            raise ValueError("Live board must be independent of training")
        receipt = model.train_one(
            row, arm, checkpoints / arm, full_adapter=full_adapter
        )
        match, menu = roots.restore_root(root)
        if arm == "hybrid":
            probability = model.live_gate(match, menu, default, proposal)
            choice = proposal if probability > 0.5 else default
            receipt["take_probability"] = probability
        else:
            choice = model.proposal(match, menu)
        receipt.update(
            root_id=root["root_id"],
            live_choice=choice,
            applied=_advance(root, choice),
            train_layout=row["layout"],
            train_split=row["split"],
            label=row["target"],
            screening_protocol="native paired simulator label",
            gate_cutoff_for_smoke=0.5 if arm == "hybrid" else None,
        )
        atomic(out / f"{arm}.json", receipt)
        print(
            f"Updated and reloaded {arm}: {receipt['changed_tensors']} tensors changed",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--registry-file", type=Path)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--full-adapter", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    smoke(**vars(args))
