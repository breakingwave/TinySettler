"""Submit the frozen four-player pooled SFT to one resumable Modal A100."""

import json
import math
import netrc
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
RUN = "qwen3-trade257-e1-20261127"
DATA = HERE.parent / "results" / RUN
PARENT = HERE.parent / "results/qwen-sft-300-one-epoch-20261123/qwen3/adapter"
PARENT_SHA = "57c91bfd197a96c0b603e5dd4a0c3127ab2d9a23a86c1feb18aceedeb24ee2d1"
volume = modal.Volume.from_name("tinysettler-qwen3-sft-checkpoints")
app = modal.App("tinysettler-qwen3-trade257-sft")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0")
    .pip_install_from_requirements(str(HERE / "qwen3_requirements.txt"))
    .add_local_file(HERE / "qwen3_train.py", "/opt/sft/qwen3_train.py")
)
for filename in (
    "release.json",
    "train.jsonl.gz",
    "test.jsonl.gz",
    "ppo-configuration.json",
):
    image = image.add_local_file(DATA / filename, "/opt/data/" + filename)
for filename in ("adapter_config.json", "adapter_model.safetensors"):
    image = image.add_local_file(PARENT / filename, "/opt/parent/" + filename)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=2,
    memory=32768,
    timeout=43200,
    volumes={"/checkpoints": volume},
    max_containers=1,
    retries=1,
)
def fit():
    import hashlib
    import sys

    sys.path.insert(0, "/opt/sft")
    from qwen3_train import train

    source = Path("/opt/data")
    release = json.loads((source / "release.json").read_text())
    splits = release["splits"]
    assert (
        splits["train"]["games"],
        splits["train"]["rows"],
        splits["test"]["games"],
        splits["test"]["rows"],
    ) == (257, 42409, 50, 8317)
    for filename, expected in (
        ("adapter_model.safetensors", PARENT_SHA),
        (
            "adapter_config.json",
            "7bfdeba08379b7b24e0250e9f8ba66db36536a738841bf33c5c5be6c7c961830",
        ),
    ):
        with (Path("/opt/parent") / filename).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Unexpected pre-trade SFT parent")
    volume.reload()
    output = Path("/checkpoints") / RUN
    output.mkdir(exist_ok=True)
    identity = output / "release.json"
    if identity.exists() and json.loads(identity.read_text()) != release:
        raise ValueError("A different dataset already owns this run")
    identity.write_text(json.dumps(release, sort_keys=True))
    (output / "ppo-configuration.json").write_bytes(
        (source / "ppo-configuration.json").read_bytes()
    )
    volume.commit()
    config = dict(
        parent_adapter="/opt/parent",
        parent_sha256=PARENT_SHA,
        learning_rate=2e-5,
        epochs=1,
        expected_steps=math.ceil(splits["train"]["rows"] / 8),
        final_test_only=True,
        timing_step=32,
        save_steps=128,
        log_steps=16,
        group="four-player-trade-sft",
        train_games=257,
        held_out_games=50,
        dataset_sha256={k: v["sha256"] for k, v in splits.items()},
    )
    return train(source, output, False, RUN, volume.commit, "modal", config)


@app.local_entrypoint()
def main():
    from rl_research.procedural.protocol import atomic, read

    key = (
        os.environ.get("WANDB_API_KEY")
        or netrc.netrc().authenticators("api.wandb.ai")[2]
    )
    receipt = DATA / "fit-call.json"
    if receipt.exists():
        call = modal.FunctionCall.from_id(read(receipt)["id"])
    else:
        call = fit.with_options(
            secrets=[modal.Secret.from_dict({"WANDB_API_KEY": key})]
        ).spawn()
        atomic(receipt, dict(id=call.object_id, run_id=RUN))
    print("Training call", call.object_id, flush=True)
    result = call.get()
    if (
        result["run_id"] != RUN
        or result["steps"] != 5302
        or result["test_rows"] != 8317
    ):
        raise RuntimeError("Unexpected final SFT receipt")
    atomic(DATA / "result.json", result)
    print(json.dumps(result), flush=True)
