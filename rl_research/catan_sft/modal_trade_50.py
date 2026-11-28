"""One epoch of four-player trade adaptation on the verified 50/15 split."""
import hashlib
import json
import netrc
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
DATA = RESULTS / "kimi-4p-open-trade-v2-trade-aware-100/verified-first-65/qwen3-sft-50-games"
PARENT = RESULTS / "qwen-sft-300-one-epoch-20261123/qwen3/adapter"
PARENT_SHA = "57c91bfd197a96c0b603e5dd4a0c3127ab2d9a23a86c1feb18aceedeb24ee2d1"
RUN = "qwen3-trade50-e1-20261125"
app = modal.App("tinysettler-qwen3-trade50-sft")
volume = modal.Volume.from_name("tinysettler-qwen3-sft-checkpoints")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.8.0")
         .pip_install_from_requirements(str(HERE / "qwen3_requirements.txt"))
         .add_local_file(HERE / "qwen3_train.py", "/opt/sft/qwen3_train.py")
         .add_local_file(DATA / "split.json", "/opt/data/split.json"))
for split in ("train", "validation"):
    filename = f"{split}.jsonl.gz"
    image = image.add_local_file(DATA / "Qwen3-1.7B" / filename, f"/opt/data/{filename}")
for filename in ("adapter_config.json", "adapter_model.safetensors"):
    image = image.add_local_file(PARENT / filename, f"/opt/parent/{filename}")


@app.function(image=image, gpu="A100-80GB", cpu=2, memory=32768, timeout=14400,
              max_containers=1, volumes={"/checkpoints": volume})
def fit():
    import sys
    sys.path.insert(0, "/opt/sft")
    from qwen3_train import train
    folder = Path("/opt/data")
    split = json.loads((folder / "split.json").read_text())
    train_set, held = split["train"], split["validation"]
    assert (len(train_set["games"]), len(held["games"])) == (50, 15)
    assert (train_set["assistant_replies"], held["assistant_replies"]) == (8202, 2252)
    assert not set(train_set["board_sha256"]).intersection(held["board_sha256"])
    for name, expected in (("adapter_model.safetensors", PARENT_SHA),
                           ("adapter_config.json", "7bfdeba08379b7b24e0250e9f8ba66db36536a738841bf33c5c5be6c7c961830")):
        with (Path("/opt/parent") / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected
    recipe = dict(parent_adapter="/opt/parent", parent_sha256=PARENT_SHA, learning_rate=2e-5,
                  epochs=1, expected_steps=1026, eval_steps=257, save_steps=128,
                  timing_step=32, log_steps=16, group="four-player-trade-sft",
                  train_games=50, held_out_games=15,
                  dataset_sha256={s: values["tokenized_sha256"] for s, values in split.items()})
    volume.reload()
    return train(folder, Path("/checkpoints") / RUN, False, RUN, volume.commit, "modal", recipe)


@app.local_entrypoint()
def main():
    key = os.environ.get("WANDB_API_KEY") or netrc.netrc().authenticators("api.wandb.ai")[2]
    job = fit.with_options(secrets=[modal.Secret.from_dict({"WANDB_API_KEY": key})])
    print(json.dumps(job.remote(), indent=2), flush=True)
