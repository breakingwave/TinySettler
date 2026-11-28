"""Serve the stock model and its Catan LoRA on one GPU for the local matched games."""
import asyncio
import json
import os
import signal
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS = ROOT / "rl_research/results/qwen3-heldout-20261122"
MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
VOLUME = modal.Volume.from_name("tinysettler-qwen3-sft-checkpoints")
app = modal.App("tinysettler-qwen3-heldout")
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("build-essential", "libnuma1", "libgl1", "libglib2.0-0", "libgomp1")
         .pip_install("vllm==0.11.2", "transformers==4.57.3", "numpy<2.3"))


@app.cls(image=image, gpu="A100-80GB", cpu=4, memory=32768, timeout=1800,
         volumes={"/weights": VOLUME}, max_containers=1, scaledown_window=120)
@modal.concurrent(max_inputs=24)
class Decoder:
    accelerated: bool = modal.parameter(default=False)
    run_id: str = modal.parameter(default="dfd8f6ce683c53b8")
    adapter_subdir: str = modal.parameter(default="adapter")
    budget_stop_at: int = modal.parameter(default=0)
    @modal.enter()
    def load(self):
        import hashlib
        from transformers import AutoTokenizer
        from vllm import AsyncEngineArgs, AsyncLLMEngine
        from vllm.lora.request import LoRARequest
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV)
        adapter = Path("/weights") / self.run_id / self.adapter_subdir
        self.adapter_digest = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        self.adapter = LoRARequest("catan-sft", 1, str(adapter))
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=MODEL, revision=REV, tokenizer_revision=REV, dtype="bfloat16",
            enable_lora=True, max_lora_rank=16, max_model_len=40960, max_num_seqs=24,
            enforce_eager=not self.accelerated, enable_prefix_caching=True, disable_log_stats=True,
            **({"compilation_config": {"level": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                                       "cudagraph_capture_sizes": [1,2,4,8,12,16,24]}} if self.accelerated else {}),
        ))

    @modal.method()
    async def generate(self, req, benchmark_tokens=0):
        if self.budget_stop_at:
            import time
            remaining = self.budget_stop_at - time.time()
            if remaining <= 0:
                raise TimeoutError("Evaluation compute allocation expired")
            return await asyncio.wait_for(generate_completion(self, req, benchmark_tokens), remaining)
        return await generate_completion(self, req, benchmark_tokens)


async def generate_completion(self, req, benchmark_tokens=0):
    import uuid
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams, RequestOutputKind
    import time
    assert req['adapter_digest'] == self.adapter_digest
    prompt = self.tokenizer.apply_chat_template(req['messages'], tools=req['tools'], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=True)
    final = req['last_round']
    constraint = None
    limit = benchmark_tokens or 16384
    if final:
        prompt += "<think>\n\n</think>\n\n" if not prompt.endswith("<think>\n") else "\n</think>\n\n"
        if 'response_schema' in req:
            constraint = StructuredOutputsParams(json=req['response_schema'])
            limit = 768
        else:
            choices = [json.dumps({"actionId": i}, separators=(",", ":")) for i in range(req['count'])]
            constraint = StructuredOutputsParams(choice=choices)
            limit = 32
    budget = req.get("reasoning_budget") if not final else None
    params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=budget or limit,
                            output_kind=RequestOutputKind.FINAL_ONLY if self.accelerated else RequestOutputKind.CUMULATIVE,
                            seed=req['seed'], structured_outputs=constraint)
    started = time.monotonic()
    async def decode(inputs, sampling):
        async for msg in self.engine.generate(inputs, sampling, uuid.uuid4().hex,
                                              lora_request=self.adapter if req['arm']=='tuned' else None):
            result = msg
        return result
    result = await decode(prompt, params)
    out = result.outputs[0]
    text = out.text
    generated = len(out.token_ids)
    forced_close = False
    if budget and out.finish_reason == "length":
        # Continue the same completion, leaving room for all tool arguments and the move.
        prefix = list(result.prompt_token_ids) + list(out.token_ids)
        if "</think>" not in text and not text.lstrip().startswith(("<tool_call>", "{")):
            marker = "\n</think>\n\n"
            prefix.extend(self.tokenizer.encode(marker, add_special_tokens=False))
            text += marker
            forced_close = True
        params.max_tokens = min(limit-generated, 40960-len(prefix))
        tail = await decode({"prompt_token_ids": prefix}, params)
        out = tail.outputs[0]
        text += out.text
        generated += len(out.token_ids)
    return dict(text=text, output_tokens=generated, input_tokens=len(result.prompt_token_ids),
                reasoning_forced_closed=forced_close, finish_reason=out.finish_reason,
                last_round=final, inference_seconds=time.monotonic()-started)

async def serve(accelerated=False, arm=None, panel=None, *, command=None, spool=None, decoder=None, student=None):
    if decoder is None:
        decoder = Decoder(accelerated=accelerated)
    if spool is None:
        spool = (RESULTS.parent/"qwen3-speed-panel-20261122"/panel if panel else RESULTS) / "requests"
    spool.mkdir(parents=True,exist_ok=True)
    if command is None:
        command = ["rl_research.catan_sft.qwen3_eval_games", *([f"--{arm}-only"] if arm else [])]
    child = subprocess.Popen([str(ROOT / ".venv-mac-collection/bin/python"), "-u", "-m", *command], cwd=ROOT,
                             env={**os.environ, **({"QWEN_SPEED_PANEL":panel} if panel else {}),
                                  **({"QWEN_300_STUDENT":student} if student else {}),
                                  "PYTHONHASHSEED":"0", "OMP_NUM_THREADS":"1"},start_new_session=True)
    pending = {}
    excluded = set()
    async def reply(path):
        dest = path.with_suffix(".reply")
        req = json.loads(path.read_text())
        output = await decoder.generate.remote.aio(req)
        tmp = dest.with_suffix(".new")
        tmp.write_text(json.dumps(output))
        tmp.replace(dest)
    try:
        while child.poll() is None:
            for path in spool.glob("*.request"):
                if path not in pending and path not in excluded:
                    if path.with_suffix(".reply").exists():
                        excluded.add(path)
                        continue
                    if arm and json.loads(path.read_text())["arm"] != arm:
                        excluded.add(path)
                        continue
                    pending[path] = asyncio.create_task(reply(path))
            for path, task in list(pending.items()):
                if task.done():
                    task.result()
                    excluded.add(path)
                    del pending[path]
            await asyncio.sleep(.12)
        if child.returncode:
            raise RuntimeError(f"Game runner exited with {child.returncode}")
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            child.wait()


@app.local_entrypoint()
def main(accelerated: bool = False, tuned_only: bool = False):
    asyncio.run(serve(accelerated, "tuned" if tuned_only else None))


@app.local_entrypoint()
def four_player(out: str = "", workers: int = 20):
    directory = Path(out).resolve() if out else RESULTS.parent / "four-player-llm-transfer-20261123"
    command = ["rl_research.four_player.llm_panel", "qwen", "--out", str(directory), "--workers", str(workers)]
    asyncio.run(serve(accelerated=True, arm="tuned", command=command, spool=directory / "requests"))


@app.local_entrypoint()
def trade_holdout(arm: str):
    runs = {"parent": "3504218af11fefd1", "adapted": "qwen3-trade50-e1-20261125"}
    if arm not in runs:
        raise ValueError("Choose parent or adapted")
    directory = RESULTS.parent / "qwen3-trade50-sft-20261125/games" / arm
    asyncio.run(serve(arm="tuned", command=["rl_research.four_player.qwen_trade_holdout", arm],
                      spool=directory / "requests", decoder=Decoder(accelerated=True, run_id=runs[arm])))


@app.local_entrypoint()
def speed_panel(setup: str, arm: str = "tuned"):
    if setup not in {"baseline","fast512"}:
        raise ValueError("Choose baseline or fast512")
    if arm not in {"tuned","stock"}:
        raise ValueError("Choose stock or tuned")
    asyncio.run(serve(accelerated=setup=="fast512", arm=arm, panel=setup))

@app.local_entrypoint()
async def benchmark():
    import time
    spool = RESULTS/"requests"
    samples = []
    for arm, count in (("stock", 10), ("tuned", 2)):
        for path in sorted(spool.glob("*.reply")):
            out = json.loads(path.read_text())
            if out["output_tokens"] < 128 or out["last_round"]:
                continue
            req_path = path.with_suffix(".request")
            req = json.loads(req_path.read_text())
            if req["arm"] != arm:
                continue
            samples.append((req, out, path.stem, path.stat().st_mtime - req_path.stat().st_mtime))
            count -= 1
            if not count:
                break
    decoder = Decoder(accelerated=True)
    async def trial(sample):
        req, original, key, seconds = sample
        result = await decoder.generate.remote.aio(req, 512)
        return dict(arm=req["arm"], key=key, old_tokens=original["output_tokens"], old_seconds=seconds,
                    new_tokens=result["output_tokens"], new_seconds=result["inference_seconds"],
                    matches_prefix=original["text"].startswith(result["text"]))
    results = await asyncio.gather(*(trial(s) for s in samples))
    (RESULTS/"serving-benchmark.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results))


q35_image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("build-essential", "libnuma1", "libgl1", "libglib2.0-0", "libgomp1")
             .pip_install("vllm==0.19.1", "transformers==5.5.3"))


def merge_text_adapter(base, adapter, merged):
    """Apply each trained LoRA pair exactly once, preserving the base checkpoint layout."""
    from safetensors.torch import load_file, save_file
    import torch
    merged.mkdir(exist_ok=True)
    cfg = json.loads((adapter/"adapter_config.json").read_text())
    assert not cfg["use_rslora"] and not cfg["use_dora"] and not cfg["rank_pattern"] and not cfg["alpha_pattern"]
    tensors = load_file(adapter/"adapter_model.safetensors")
    scale = cfg["lora_alpha"] / cfg["r"]
    pairs = {}
    for name in tensors:
        if name.endswith(".lora_A.weight"):
            prefix = name.removesuffix(".lora_A.weight")
            assert prefix.startswith("base_model.model.model.language_model.")
            pairs[prefix.removeprefix("base_model.model.")+".weight"] = (
                tensors[name], tensors[prefix+".lora_B.weight"])
    assert len(pairs)*2 == len(tensors)
    torch.set_num_threads(4)
    for path in base.iterdir():
        dest = merged/path.name
        if path.suffix != ".safetensors":
            if path.is_file():
                dest.symlink_to(path)
            continue
        weights = load_file(path)
        for key in weights.keys() & pairs.keys():
            a, b = pairs.pop(key)
            updated = weights[key].float() + (b.float() @ a.float()) * scale
            weights[key] = updated.to(weights[key].dtype)
        save_file(weights,str(dest),metadata={"format":"pt"})
    assert not pairs, list(pairs)[:3]


@app.cls(image=q35_image, gpu="A100-80GB", cpu=4, memory=48000, timeout=1800,
         volumes={"/weights": VOLUME}, max_containers=1, scaledown_window=120)
@modal.concurrent(max_inputs=24)
class Qwen35Decoder:
    @modal.enter()
    def load(self):
        import hashlib
        from tempfile import mkdtemp
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        from vllm import AsyncEngineArgs, AsyncLLMEngine
        model = "Qwen/Qwen3.5-2B"
        revision = "15852e8c16360a2fea060d615a32b45270f8a8fc"
        base = Path(snapshot_download(model,revision=revision))
        adapter = Path("/weights/626afe084cb7a2b6/adapter")
        self.adapter_digest = hashlib.sha256((adapter/"adapter_model.safetensors").read_bytes()).hexdigest()
        merged = Path(mkdtemp(prefix="q35-catan-"))
        merge_text_adapter(base,adapter,merged)
        self.tokenizer = AutoTokenizer.from_pretrained(str(merged))
        self.accelerated = True
        self.adapter = None
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=str(merged), dtype="bfloat16", max_model_len=40960, max_num_seqs=24,
            language_model_only=True, enforce_eager=True, enable_prefix_caching=False,
            disable_log_stats=True))

    @modal.method()
    async def generate(self,req):
        return await generate_completion(self,req)


@app.local_entrypoint()
def heldout_300(student: str):
    if student not in ("qwen3","qwen35"):
        raise ValueError("Unknown student")
    decoder = Decoder(accelerated=True,run_id="3504218af11fefd1") if student=="qwen3" else Qwen35Decoder()
    folder = RESULTS.parent / "qwen-sft-300-heldout-20261124" / student
    asyncio.run(serve(accelerated=True, arm="tuned", student=student, decoder=decoder, spool=folder/"requests"))


@app.local_entrypoint()
def dense_duel_six(labeled: bool = False):
    """Six paired validation fixtures using the frozen latest 1v1 SFT adapter."""
    import time

    arm = "six-game-labeled-tool-check-v1" if labeled else "six-game-tool-check"
    folder = ROOT / "rl_research/results/qwen3-duel-dense-ppo-v1" / arm
    deadline = int(time.time()) + 1800
    decoder = Decoder(accelerated=True, run_id="3504218af11fefd1", budget_stop_at=deadline)
    command = ["rl_research.duel_ppo.tool_check", "--folder", str(folder), "--deadline", str(deadline)]
    if labeled:
        command.append("--labeled")
    asyncio.run(serve(accelerated=True, arm="tuned", command=command, decoder=decoder, spool=folder/"requests"))


@app.local_entrypoint()
def dense_fixed_state():
    """Replay paired raw and labeled tool outputs on the frozen decision panel."""
    import time

    folder = ROOT / "rl_research/results/qwen3-duel-dense-ppo-v1/fixed-state-format-v1"
    deadline = int(time.time()) + 1800
    decoder = Decoder.with_options(scaledown_window=10)(
        accelerated=True, run_id="3504218af11fefd1", budget_stop_at=deadline)
    command = ["rl_research.duel_ppo.fixed_state", "--deadline", str(deadline)]
    asyncio.run(serve(arm="tuned", command=command, decoder=decoder, spool=folder/"requests"))


@app.local_entrypoint()
def trade_rl_holdout(arm: str):
    """Evaluate the paused eight-hour RL adapter with the historical Qwen decoder."""
    if arm not in ("flat", "tree"):
        raise ValueError(arm)
    experiment = "qwen4p-trl-8h-v1"
    out = RESULTS.parent / experiment / "evaluation" / arm
    asyncio.run(serve(arm="tuned", command=["rl_research.qwen_trade_rl.evaluate", arm],
                      spool=out / "requests",
                      decoder=Decoder(accelerated=True, run_id=f"{experiment}/training/{arm}/selected")))


@app.local_entrypoint()
async def four_turn_holdout(arm: str, review: bool = False):
    """Use the same fast decoder and tools on the frozen 50-board evaluation."""
    import time
    from rl_research.procedural.protocol import read
    from rl_research.qwen_trade_rl.four_turn_campaign import EXPERIMENT, OUT

    if arm not in ("sft","grpo"):
        raise ValueError("Unknown evaluation policy")
    evening=OUT/"evening-schedule.json"
    location=OUT/("evening-review" if review else "evaluation")
    if review:
        deadline=int(read(location/"schedule.json")["eval_deadline"])
    elif arm=="sft" and evening.exists():
        deadline=int(read(evening)["sft_deadline"])
    else:
        deadline=int(read(OUT/"evaluation/allocation.json")["deadline"])
    remaining=deadline-time.time()
    if remaining<=0: raise TimeoutError("No evaluation time remains")
    if arm=="sft":
        directory,subdir="qwen3-trade50-e1-20261125","adapter"
    else:
        step=read(location/"frozen-checkpoint.json") if review else read(OUT/"training.json")["updates"][-1]
        directory,subdir=f"{EXPERIMENT}/training/A100-80GB",step["checkpoint"]
    decoder=Decoder.with_options(cpu=(4,4),memory=(32768,32768),max_containers=1,
                                  scaledown_window=10,retries=0)(
        accelerated=True,run_id=directory,adapter_subdir=subdir,budget_stop_at=deadline)
    command=["rl_research.qwen_trade_rl.four_turn_panel",arm]
    if review: command.append("--review")
    work=serve(arm="tuned",command=command,
               spool=location/arm/"requests",decoder=decoder)
    await asyncio.wait_for(work,timeout=remaining)


@app.local_entrypoint()
async def pooled_trade_holdout():
    from rl_research.catan_sft.pooled_trade_data import OUT, RUN
    decoder = Decoder.with_options(cpu=(4,4),memory=(32768,32768),max_containers=1,
                                   scaledown_window=10,retries=0)(accelerated=True,run_id=RUN)
    await serve(arm="tuned",command=["rl_research.catan_sft.pooled_trade_eval"],
                spool=OUT/"games/requests",decoder=decoder)
