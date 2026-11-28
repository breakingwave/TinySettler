"""Pause the specified two-trainer Modal app, freeze its committed weights, then play the archived fixtures."""

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from rl_research.procedural.protocol import atomic, read, writer

EXP = "qwen4p-trl-8h-v1"
ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "rl_research/results" / EXP


def freeze(directory, cutoff):
    import torch
    from safetensors import safe_open

    state = read(directory / "state.json")
    checkpoint = directory / state["adapter"]
    assert state["step"] > 0 and checkpoint.name == f"checkpoint-{state['step']:05}"
    opt = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    assert opt["state"] and opt["param_groups"]
    model = checkpoint / "adapter_model.safetensors"
    with safe_open(str(model), framework="pt", device="cpu") as archive:
        assert len(archive.keys()) > 0
    with model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    selected = directory / "selected" / "adapter"
    selected.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        tmp = selected / (name + ".pending")
        shutil.copyfile(checkpoint / name, tmp)
        os.replace(tmp, selected / name)
    with (selected / "adapter_model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    receipt = dict(
        state,
        phase="paused_at_requested_cutoff",
        sha256=digest,
        requested_cutoff=cutoff,
        selected=str(selected),
        optimizer_verified=True,
    )
    atomic(directory / f"pause-{cutoff}.json", receipt)
    return receipt


def wait_and_evaluate():
    from .run_comparison import command, evaluate_both

    schedule = read(RUN / "requested-cutoff.json")
    deadline = schedule["cutoff_epoch"]
    with writer(RUN / "cutoff.lock"):
        if not (RUN / "cutoff-armed.json").exists():
            atomic(RUN / "cutoff-armed.json", dict(schedule, armed_at=time.time()))
        while time.time() < deadline:
            time.sleep(min(30, max(0, deadline - time.time())))
        app = schedule["training_app_id"]
        if not (RUN / "cutoff-workers-stopped.json").exists():
            stop = subprocess.run(
                ["modal", "app", "stop", "--yes", app],
                capture_output=True,
                text=True,
                timeout=45,
            )
            for attempt in range(30):
                live = subprocess.run(
                    ["modal", "container", "list", "--app-id", app, "--json"],
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
                if live.returncode == 0 and json.loads(live.stdout) == []:
                    break
                if attempt in (5, 15):
                    subprocess.run(
                        ["modal", "app", "stop", "--yes", app],
                        capture_output=True,
                        text=True,
                        timeout=45,
                    )
                time.sleep(4)
            else:
                raise RuntimeError(
                    f"Could not verify that {app} drained: {stop.stderr}"
                )
            atomic(
                RUN / "cutoff-workers-stopped.json",
                dict(app_id=app, verified_at=time.time(), cutoff_epoch=deadline),
            )
        command(
            "freeze.log",
            [
                "modal",
                "run",
                "--detach",
                "rl_research/qwen_trade_rl/modal_run.py::freeze_requested",
                "--cutoff",
                str(deadline),
            ],
        )
        evaluate_both()


if __name__ == "__main__":
    wait_and_evaluate()
