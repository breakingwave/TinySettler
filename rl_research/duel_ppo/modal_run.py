"""Launch one budgeted 1v1 PPO cohort. The default CLI runs calibration only."""
import json
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root/project")
EXP = "qwen3-duel-dense-ppo-v1"
app = modal.App(EXP)
volume = modal.Volume.from_name("tinysettler-qwen3-sft-checkpoints")
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("build-essential", "libnuma1", "libgl1", "libglib2.0-0", "libgomp1")
         .pip_install("vllm==0.11.2", "transformers==4.57.3", "peft==0.18.0", "accelerate==1.12.0",
                      "gymnasium", "networkx", "numpy<2.3")
         .env({"PYTHONPATH":"/root/project:/root", "PYTHONHASHSEED":"0", "OMP_NUM_THREADS":"1",
               "TOKENIZERS_PARALLELISM":"false", "VLLM_WORKER_MULTIPROC_METHOD":"spawn"}))
if modal.is_local():
    catan = next((ROOT/".venv-mac-collection/lib").glob("python*/site-packages/catanatron"))
    image = image.add_local_dir(catan, "/root/catanatron", ignore=["**/__pycache__/**", "*.pyc"])
    meta = next(catan.parent.glob("catanatron-*.dist-info/METADATA"))
    image = image.add_local_file(meta, "/root/"+meta.parent.name+"/METADATA")
    modules = {"duel_ppo":"dense rollout ppo train", "qwen_trade_rl":"sampling",
               "astra_duel":"run headless sail kimi_planning kimi_scenarios kimi_fresh_panel evaluator_panel",
               "catan_sft":"heldout_300 qwen3_eval_games qwen3_train", "qwen_duel":"run weights",
               "bc_dagger_stage1":"core teacher","bc_alpha_ppo":"optimization rollout","critic8":"model",
               "procedural":"protocol","t4_backend":"layout backend rollout"}
    files = ["backend/catan_server.py", "rl_research/__init__.py", "rl_research/astra_duel/catan-strategy.md",
             "rl_research/astra_duel/sail-panel.json", "rl_research/t4_backend/rules.cpp",
             "rl_research/results/selfplay-mac-60pct-20261119T1435Z/selfplay-final.pt"]
    files += [f"rl_research/{package}/{m}.py" for package, names in modules.items() for m in names.split()]
    files += [f"rl_research/results/{EXP}/{name}" for name in ("setup.json","dense-head.pt","dense-head.json")]
    files += [f"rl_research/results/qwen-sft-300-one-epoch-20261123/qwen3/adapter/{name}"
              for name in ("adapter_config.json","adapter_model.safetensors")]
    for rel in files:
        image = image.add_local_file(ROOT/rel, "/root/project/"+rel)


@app.function(image=image, gpu="A100-80GB", cpu=(8,8), memory=(32768,32768), timeout=86400,
              max_containers=1, scaledown_window=2, retries=0, volumes={"/weights":volume})
def cohort(stage, games, deadline):
    from rl_research.duel_ppo.train import run_cohort
    volume.reload()
    return run_cohort(Path("/weights")/EXP, stage, games, deadline, volume)


@app.local_entrypoint()
def run(stage: str = "calibration", games: int = 0):
    if stage not in ("calibration","training"):
        raise ValueError("stage must be calibration or training")
    games = games or (8 if stage=="calibration" else 16)
    if games not in ((8,) if stage=="calibration" else (16,32)):
        raise ValueError("Use 8 calibration games or 16/32 production games")
    # Leave wall-clock margin for container setup/teardown outside the ledger.
    seconds = 6600 if stage=="calibration" else 70000
    result = cohort.with_options(timeout=seconds).remote(stage, games, time.time()+seconds-90)
    print(json.dumps(result, indent=2))
