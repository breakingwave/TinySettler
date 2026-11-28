"""Launch Qwen3 SFT on Modal for a pilot or for a full epoch after a completed pilot."""
import json
import math
import netrc
import os
import uuid
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results/qwen-catan-sft-100-boards/Qwen3-1.7B"
app = modal.App("tinysettler-qwen3-sft")
volume = modal.Volume.from_name("tinysettler-qwen3-sft-checkpoints", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0")
    .pip_install_from_requirements(str(HERE / "qwen3_requirements.txt"))
    .add_local_file(HERE / "qwen3_train.py", "/opt/sft/qwen3_train.py")
    .add_local_file(DATA / "train.jsonl.gz", "/opt/data/train.jsonl.gz")
    .add_local_file(DATA / "validation.jsonl.gz", "/opt/data/validation.jsonl.gz")
)


@app.function(image=image, gpu="A100-80GB", cpu=2, memory=32768, timeout=86400,
              max_containers=1, volumes={"/checkpoints": volume})
def fit(run_id, pilot=False):
    import sys
    sys.path.insert(0, "/opt/sft")
    from qwen3_train import train
    return train(Path("/opt/data"), Path("/checkpoints") / run_id, pilot, run_id, volume.commit, provider="modal")


@app.local_entrypoint()
def main(pilot_report: str = "", pilot: bool = False):
    import sys
    sys.path.insert(0, str(HERE))
    from qwen3_train import MODEL, REVISION, DIGESTS
    if pilot == bool(pilot_report):
        raise ValueError("Choose --pilot or supply --pilot-report for a full epoch")
    if pilot:
        run_id = uuid.uuid4().hex[:16]
    else:
        report = json.loads(Path(pilot_report).read_text())
        if not (report["stage"] in {"colab-pilot", "modal-pilot"} and report["model"] == MODEL
                and report["revision"] == REVISION and report["dataset_sha256"] == DIGESTS
                and report["steps"] == 32 and report["longest_train_tokens"] == 6655
                and math.isfinite(report["validation_loss"]) and report["train_tokens_per_second"] > 0):
            raise ValueError("Expected a completed Qwen3 pilot for this dataset")
        run_id = uuid.uuid5(uuid.NAMESPACE_URL, report["run_url"] + "/modal-sft").hex[:16]
    key = os.environ.get("WANDB_API_KEY")
    if not key:
        login = netrc.netrc().authenticators("api.wandb.ai")
        if not login:
            raise RuntimeError("Log in to W&B locally or set WANDB_API_KEY")
        key = login[2]
    print(f"Modal checkpoints: tinysettler-qwen3-sft-checkpoints/{run_id}", flush=True)
    job = fit.with_options(secrets=[modal.Secret.from_dict({"WANDB_API_KEY": key})])
    print(json.dumps(job.remote(run_id, pilot), indent=2))
