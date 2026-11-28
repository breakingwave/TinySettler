"""Retrieve already submitted pilot calls and verify their checkpoint files."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from rl_research.procedural.protocol import atomic

NAME = "qwen4p-grpo-four-turn-v1"
OUT = Path(__file__).resolve().parents[1] / "results" / NAME
VOLUME = modal.Volume.from_name("tinysettler-qwen3-sft-checkpoints")


def download(path, destination, expected_size, expected_sha=None):
    def verify(file):
        if not file.is_file() or file.stat().st_size != expected_size:
            return False
        if expected_sha is None:
            return True
        with file.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == expected_sha

    if verify(destination):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    with partial.open("wb") as f:
        for chunk in VOLUME.read_file(path):
            f.write(chunk)
    if not verify(partial):
        raise ValueError(f"Size or digest mismatch for {destination.name}")
    partial.replace(destination)


def fetch(device):
    call = modal.FunctionCall.from_id((OUT / f"{device}.call").read_text().strip())
    result = call.get()
    atomic(OUT / f"{device}.json", result)
    (step,) = result["updates"]
    folder = f"{NAME}/{device}/{step['checkpoint']}"
    sizes = {Path(f.path).name: f.size for f in VOLUME.listdir(folder)}
    assert sizes["optimizer.pt"] > 0
    downloads = (
        (
            "adapter_model.safetensors",
            OUT / "checkpoints" / device / "adapter_model.safetensors",
            step["sha256"],
        ),
        (
            "adapter_config.json",
            OUT / "checkpoints" / device / "adapter_config.json",
            None,
        ),
        ("rollouts.json.gz", OUT / "traces" / f"{device}.json.gz", None),
    )
    for name, dest, expected in downloads:
        download(f"{folder}/{name}", dest, sizes[name], expected)
    atomic(
        OUT / "checkpoints" / device / "files.json",
        dict(
            call=call.object_id,
            volume=VOLUME.name,
            folder=folder,
            sizes=sizes,
            sha256=step["sha256"],
        ),
    )
    print(device, "verified and downloaded", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, ("A100-80GB", "L40S")))
