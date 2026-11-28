"""Independent Modal SFT jobs on the 300-board release. Importing starts no jobs."""
import asyncio
import hashlib
import json
import netrc
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results/qwen-catan-sft-300-boards"
STUDENTS = {"qwen3": ("Qwen3-1.7B", "A100-80GB"), "qwen35": ("Qwen3.5-2B", "A100-80GB")}
app = modal.App("tinysettler-sft-300-boards")
volume = modal.Volume.from_name("tinysettler-qwen3-sft-checkpoints")
resources = dict(cpu=2, memory=32768, timeout=86400, max_containers=1, volumes={"/checkpoints": volume})


def image_for(student, requirements):
    name, _ = STUDENTS[student]
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0")
             .pip_install_from_requirements(str(HERE / requirements))
             .add_local_file(HERE / "qwen3_train.py", "/opt/sft/qwen3_train.py"))
    for file in ("train.jsonl.gz", "validation.jsonl.gz", "recipe.json"):
        image = image.add_local_file(DATA / name / file, f"/opt/data/{file}")
    return image


def scheduled_recipe(path, epochs):
    recipe = json.loads(path.read_text())
    if epochs not in (1, 3) or recipe["epochs"] != 3:
        raise ValueError("Choose one or three epochs for this release")
    recipe["expected_steps"] = recipe["expected_steps"] // recipe["epochs"] * epochs
    recipe["epochs"] = epochs
    if epochs == 1:
        recipe["group"] = "catan-300-boards-1-epoch"
    return recipe


def fit_student(student, run_id, epochs):
    import sys
    sys.path.insert(0, "/opt/sft")
    from qwen3_train import train
    folder = Path("/opt/data")
    recipe = scheduled_recipe(folder / "recipe.json", epochs)
    assert recipe["model"] == "Qwen/" + STUDENTS[student][0]
    assert run_id == recipe_id(recipe)
    volume.reload()
    return train(folder, Path("/checkpoints") / run_id, False, run_id, volume.commit, "modal", recipe=recipe)


@app.function(image=image_for("qwen3", "qwen3_requirements.txt"), gpu=STUDENTS["qwen3"][1], **resources)
def fit_qwen3(run_id: str, epochs: int = 3):
    return fit_student("qwen3", run_id, epochs)


@app.function(image=image_for("qwen35", "qwen35_requirements.txt"), gpu=STUDENTS["qwen35"][1], **resources)
def fit_qwen35(run_id: str, epochs: int = 3):
    return fit_student("qwen35", run_id, epochs)


def recipe_id(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]


@app.local_entrypoint()
async def main(student: str = "both", epochs: int = 3):
    keys = tuple(STUDENTS) if student == "both" else (student,)
    if any(s not in STUDENTS for s in keys):
        raise ValueError("Choose both, qwen3, or qwen35")
    key = os.environ.get("WANDB_API_KEY") or netrc.netrc().authenticators("api.wandb.ai")[2]
    secret = modal.Secret.from_dict({"WANDB_API_KEY": key})
    async def run(s):
        recipe = scheduled_recipe(DATA / STUDENTS[s][0] / "recipe.json", epochs)
        run_id = recipe_id(recipe)
        job = {"qwen3": fit_qwen3, "qwen35": fit_qwen35}[s].with_options(secrets=[secret])
        print(f"{s} checkpoint directory and W&B ID: {run_id}", flush=True)
        # A Modal function call can last 24 hours. A later call resumes the saved
        # optimizer, scheduler and data position under the same training schedule.
        for attempt in range(3):
            try:
                result = await job.remote.aio(run_id, epochs)
                print(json.dumps(result), flush=True)
                return
            except modal.exception.FunctionTimeoutError:
                if attempt == 2:
                    raise
    results = await asyncio.gather(*(run(s) for s in keys), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
