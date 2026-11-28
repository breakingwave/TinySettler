"""Modal launcher for matched local Catan simulations, two LoRA fits and gate calibration."""

import asyncio
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
import uuid

import modal

from rl_research.catan_sft import qwen3_eval_modal as legacy
from rl_research.four_player_improvement import fit
from rl_research.procedural.protocol import atomic, digest, read, writer

ROOT = Path(__file__).resolve().parents[2]
MOUNT = Path("/weights")
RUNS = "four-player-improvement"
PARENT_RUN = "qwen3-trade257-e1-20261127"
PARENT_SHA = fit.PARENT_SHA
MAC_PYTHON = ROOT / ".venv-mac-collection/bin/python"
volume = legacy.VOLUME
claims = modal.Dict.from_name("tinysettler-four-player-improvement-fit-claims", create_if_missing=True)
app = modal.App("tinysettler-four-player-improvement")
source_packages = ("rl_research.catan_sft", "rl_research.four_player_improvement", "rl_research.procedural")
decode_image = legacy.image.add_local_python_source(*source_packages)
fit_image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0", "transformers==4.57.3", "peft==0.18.0",
                          "accelerate==1.12.0", "safetensors")
             .add_local_python_source(*source_packages))


def _slug(run):
    if not isinstance(run, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run):
        raise ValueError("Run must be a simple alphanumeric identifier with optional dash/underscore")
    return run


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a 64-character lowercase SHA256")
    return value


def _sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _adapter(path, expected, arm=None):
    expected = _digest(expected)
    if _sha(path / "adapter_model.safetensors") != expected:
        raise ValueError(f"Adapter tensor digest differs for {path.name}")
    cfg = read(path / "adapter_config.json")
    if cfg.get("r") != 16 or cfg.get("base_model_name_or_path") != fit.MODEL:
        raise ValueError("Expected Qwen3-1.7B rank-16 adapter configuration")
    receipt = read(path.parent / "result.json")
    if receipt.get("adapter_sha256") != expected:
        raise ValueError("Saved fit receipt and tensor digest differ")
    if arm and (receipt.get("arm") != arm or receipt.get("parent_sha256") != PARENT_SHA):
        raise ValueError("Adapter arm or frozen SFT parent differs from the trained receipt")
    return path


def _trained(config):
    if config["stage"] == "collect":
        run, sha, arm = config.get("learner_run"), config.get("learner_sha"), "standalone"
    elif config.get("arm") in {"standalone", "hybrid", "verified_hybrid"}:
        run, sha = config.get("trained_run"), config.get("trained_sha")
        arm = "standalone" if config["arm"] == "standalone" else "hybrid"
    else:
        return "", "", ""
    if run is None and sha is None and config["stage"] == "collect":
        return "", "", ""
    if sha == PARENT_SHA:
        raise ValueError("Requested trained weights are identical to the frozen parent")
    return _slug(run), arm, _digest(sha)


@app.cls(image=decode_image, gpu="A100-80GB", cpu=4, memory=32768, timeout=1800,
         volumes={"/weights": volume}, max_containers=2, scaledown_window=60)
@modal.concurrent(max_inputs=24)
class Decoder:
    run: str = modal.parameter(default="")
    trained_arm: str = modal.parameter(default="")
    trained_sha: str = modal.parameter(default="")

    @modal.enter()
    def load(self):
        from transformers import AutoTokenizer
        from vllm import AsyncEngineArgs, AsyncLLMEngine
        from vllm.lora.request import LoRARequest

        volume.reload()
        adapters = {PARENT_SHA: _adapter(MOUNT / PARENT_RUN / "adapter", PARENT_SHA)}
        if self.run or self.trained_arm or self.trained_sha:
            if self.trained_arm not in fit.ARMS or self.trained_sha == PARENT_SHA:
                raise ValueError("Expected a distinct trained arm and checkpoint")
            path = MOUNT / RUNS / _slug(self.run) / self.trained_arm / "adapter"
            adapters[self.trained_sha] = _adapter(path, self.trained_sha, self.trained_arm)
        self.adapters = {sha: LoRARequest(sha, n, str(path)) for n, (sha, path)
                         in enumerate(adapters.items(), 1)}
        self.tokenizer = AutoTokenizer.from_pretrained(fit.MODEL, revision=fit.REVISION)
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=fit.MODEL, revision=fit.REVISION, tokenizer_revision=fit.REVISION,
            dtype="bfloat16", enable_lora=True, max_lora_rank=16, max_loras=len(adapters),
            max_model_len=40960, max_num_seqs=24, enforce_eager=True,
            enable_prefix_caching=True, disable_log_stats=True, logprobs_mode="processed_logprobs",
        ))

    @modal.method()
    async def generate(self, req):
        sha = req["adapter_digest"]
        if req["arm"] != "tuned" or sha not in self.adapters:
            raise ValueError("Requested model digest is outside this stage")
        adapter = self.adapters[sha]
        operation = req.get("operation", "generate")
        if operation == "generate":
            # Each request has its own immutable adapter selection even under concurrent serving.
            context = SimpleNamespace(tokenizer=self.tokenizer, adapter_digest=sha, adapter=adapter,
                                      accelerated=True, engine=self.engine)
            return await legacy.generate_completion(context, req)
        if operation != "gate" or sha != self.trained_sha or self.trained_arm != "hybrid":
            raise ValueError("A gate request requires the fitted hybrid gate")
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        keep, take = fit.gate_token_ids(self.tokenizer)
        prompt = fit.gate_prompt(self.tokenizer, req["messages"], req["default"], req["proposal"], req.get("tools"))
        params = SamplingParams(max_tokens=1, temperature=1., top_p=1., top_k=-1, logprobs=2,
                                allowed_token_ids=[keep, take], output_kind=RequestOutputKind.FINAL_ONLY)
        async for msg in self.engine.generate(prompt, params, uuid.uuid4().hex, lora_request=adapter):
            result = msg
        values = result.outputs[0].logprobs[0]
        logits = [values[t].logprob for t in (keep, take)]
        if not all(math.isfinite(v) for v in logits):
            raise ValueError("Gate returned a non-finite score")
        shift = max(logits)
        a, b = (math.exp(v - shift) for v in logits)
        return {"take_probability": b / (a + b), "input_tokens": len(result.prompt_token_ids),
                "output_tokens": 1, "adapter_sha256": sha}


@app.local_entrypoint()
def stage(config: str, workers: int = 4, replicas: int = 2, shard_index: int = 0, shard_count: int = 1,
          simulator_python: str = ""):
    """Run local simulator workers. Only learned arms issue requests to GPU replicas."""
    path = Path(config).resolve()
    cfg = read(path)
    if min(workers, replicas) < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("Positive worker/replica counts and a valid zero-based shard are required")
    interpreter = Path(simulator_python).expanduser().absolute() if simulator_python else MAC_PYTHON
    if not interpreter.is_file():
        raise ValueError(f"Missing simulator interpreter: {interpreter}")
    run, arm, sha = _trained(cfg)
    # Match the local simulator's working directory when resolving relative output paths.
    out = (ROOT / cfg["out"]).resolve()
    spool = out / "requests" / digest(cfg) / f"shard-{shard_index}-of-{shard_count}"
    spool.mkdir(parents=True, exist_ok=True)
    frozen_path = spool / "stage.json"
    command = ["rl_research.four_player_improvement.run", str(frozen_path), str(spool), "--workers", str(workers),
               "--shard-index", str(shard_index), "--shard-count", str(shard_count)]
    with writer(spool / "service.lock"):
        atomic(frozen_path, cfg)
        if cfg["stage"] == "evaluate" and cfg["arm"] in {"ppo", "native_ppo", "keep", "search"}:
            subprocess.run([str(interpreter), "-m", *command], cwd=ROOT, check=True)
            return
        decoder = Decoder.with_options(max_containers=replicas)(run=run, trained_arm=arm, trained_sha=sha)
        asyncio.run(legacy.serve(command=command, spool=spool, decoder=decoder, interpreter=interpreter))


def _claim_fit(run, arm, contract):
    """Each resume attempt gets an atomic slot after all older writers have stopped."""
    key = f"{RUNS}/{run}/{arm}"
    if not claims.put(key, contract, skip_if_exists=True) and claims.get(key) != contract:
        raise ValueError("Another dataset or fit configuration owns this run and arm")
    call_id = modal.current_function_call_id()
    for attempt in range(10000):
        slot = f"{key}/attempt-{attempt}"
        if claims.put(slot, call_id, skip_if_exists=True):
            return
        previous = claims.get(slot)
        if previous == call_id:
            return
        try:
            modal.FunctionCall.from_id(previous).get(timeout=0)
        except (modal.exception.OutputExpiredError, modal.exception.FunctionTimeoutError,
                modal.exception.NotFoundError, modal.exception.RemoteError, modal.exception.ExecutionError):
            continue  # These statuses are terminal; these calls cannot write again.
        except (TimeoutError, modal.exception.TimeoutError) as exc:
            raise RuntimeError(f"Training already has an active writer: {previous}") from exc
        except RuntimeError:
            continue  # fit_arm normalizes training failures to RuntimeError.
    raise RuntimeError("Too many training attempts for this run")


@app.function(image=fit_image, gpu="A100-80GB", cpu=4, memory=32768, timeout=43200,
              volumes={"/weights": volume}, max_containers=2, retries=1)
def fit_arm(run, arm, data_sha, max_steps, accumulation):
    if arm not in fit.ARMS or max_steps == 0 or max_steps < -1 or accumulation < 1:
        raise ValueError("Invalid fit arm or hyperparameters")
    run = _slug(run)
    data_sha = _digest(data_sha)
    contract = digest([data_sha, PARENT_SHA, arm, max_steps, accumulation])
    _claim_fit(run, arm, contract)
    try:
        volume.reload()
        data = MOUNT / RUNS / "datasets" / f"{data_sha}.jsonl"
        if _sha(data) != data_sha:
            raise ValueError("Uploaded training rows do not match the merge receipt")
        parent = _adapter(MOUNT / PARENT_RUN / "adapter", PARENT_SHA)
        return fit.train(data, MOUNT / RUNS / run / arm, arm, parent=parent, device="cuda",
                         max_steps=max_steps, accumulation=accumulation, commit=volume.commit)
    except Exception as exc:
        raise RuntimeError(f"{arm} fit failed: {exc}") from exc


def _checked_data(directory, arm, split):
    receipt = read(directory / "merged.json")
    relative = f"{arm}/{split}.jsonl"
    if receipt["counts"][arm][split] <= 0:
        raise ValueError(f"No merged rows in {relative}")
    path = directory / relative
    sha = _sha(path)
    if sha != receipt["files"][relative]:
        raise ValueError(f"Changed merged data: {relative}")
    return path, sha


@app.local_entrypoint()
def train(data: str, run: str, max_steps: int = -1, accumulation: int = 8):
    """Fit both arms independently, storing their adapters under <run>/<arm>/adapter."""
    _slug(run)
    if max_steps < -1 or max_steps == 0 or accumulation < 1:
        raise ValueError("max_steps must be -1 or positive, and accumulation must be positive")
    directory = Path(data).resolve()
    inputs = {arm: _checked_data(directory, arm, "train") for arm in fit.ARMS}
    # Content-addressed names make repeat uploads and simultaneous launchers identical.
    with volume.batch_upload(force=True) as upload:
        for path, sha in inputs.values():
            upload.put_file(path, f"/{RUNS}/datasets/{sha}.jsonl")
    calls = {arm: fit_arm.spawn(run, arm, sha, max_steps, accumulation)
             for arm, (_, sha) in inputs.items()}
    print(json.dumps({arm: call.object_id for arm, call in calls.items()}), flush=True)
    results = {arm: call.get() for arm, call in calls.items()}
    atomic(directory / f"{run}-training.json", results)
    print(json.dumps({arm: r["adapter_sha256"] for arm, r in results.items()}))


@app.local_entrypoint()
def calibrate(data: str, run: str, trained_sha: str, replicas: int = 1):
    """Choose a frozen gate threshold on confirmed development alternatives."""
    _slug(run)
    _digest(trained_sha)
    if replicas < 1 or trained_sha == PARENT_SHA:
        raise ValueError("Expected a fitted gate and positive replica count")
    directory = Path(data).resolve()
    path, dev_sha = _checked_data(directory, "hybrid", "dev")
    decoder = Decoder.with_options(max_containers=replicas)(run=run, trained_arm="hybrid", trained_sha=trained_sha)
    cache = directory / "gate-calibration" / trained_sha / dev_sha
    cache.mkdir(parents=True, exist_ok=True)
    with writer(cache / "lock"):
        rows = list(fit.raw_rows(path))
        if any(r["split"] != "dev" for r in rows):
            raise ValueError("Calibration file contains a non-development row")

        async def score():
            limiter = asyncio.Semaphore(24 * replicas)

            async def one(row):
                file = cache / f"{digest(row['id'])}.json"
                if file.exists():
                    return read(file)
                req = dict(operation="gate", arm="tuned", adapter_digest=trained_sha,
                           messages=row["messages"], tools=row.get("tools"), default=row["default"],
                           proposal=row["proposal"])
                async with limiter:
                    result = await decoder.generate.remote.aio(req)
                value = dict(id=row["id"], split="dev", layout=row["layout"], gain=row["gain"],
                             probability=result["take_probability"])
                atomic(file, value)
                return value
            return await asyncio.gather(*(one(row) for row in rows))

        result = dict(fit.calibrate(asyncio.run(score())), adapter_sha256=trained_sha,
                      data_sha256=dev_sha, run=run)
        atomic(directory / f"{run}-calibration.json", result)
        print(json.dumps(result))
