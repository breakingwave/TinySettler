"""Modal entry points for the synchronous TinySettler RL experiment."""

import json
import os
from pathlib import Path

import modal

ROOT = (
    Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root/project")
)
EXP = "qwen4p-trl-8h-v1"
app = modal.App(EXP)
volume = modal.Volume.from_name("tinysettler-qwen3-sft-checkpoints")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "libnuma1", "libgl1", "libglib2.0-0", "libgomp1")
    .pip_install(
        "vllm==0.11.2",
        "trl==0.26.0",
        "transformers==4.57.3",
        "peft==0.18.0",
        "accelerate==1.12.0",
        "wandb==0.31.0",
        "gymnasium",
        "networkx",
        "numpy<2.3",
    )
    .env(
        {
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "PYTHONPATH": "/root/project:/root",
        }
    )
)
if modal.is_local():
    catan = next(
        (ROOT / ".venv-mac-collection/lib").glob("python*/site-packages/catanatron")
    )
    image = image.add_local_dir(
        catan, "/root/catanatron", ignore=["**/__pycache__/**", "*.pyc"]
    )
    metadata = next(catan.parent.glob("catanatron-*.dist-info/METADATA"))
    image = image.add_local_file(
        metadata, "/root/" + metadata.parent.name + "/METADATA"
    )
    sources = {
        "astra_duel": "headless sail run kimi_planning kimi_scenarios kimi_fresh_panel evaluator_panel",
        "bc_alpha_ppo": "optimization rollout",
        "bc_dagger_stage1": "core teacher",
        "critic8": "model",
        "t4_backend": "layout backend rollout",
        "qwen_duel": "weights run",
        "catan_sft": "qwen3_train qwen3_eval_games",
        "procedural": "protocol",
        "four_player": "llm_panel layout game llm_game trading trade_game llm_trade direct_trade trade_board_planner evaluate_trade qwen_trade_holdout",
    }
    files = [
        "backend/catan_server.py",
        "rl_research/astra_duel/sail-panel.json",
        "rl_research/astra_duel/catan-strategy.md",
        "rl_research/four_player/rules.cpp",
        "rl_research/t4_backend/rules.cpp",
        "rl_research/results/" + EXP + "/positions.json",
        "rl_research/results/four-player-mac-20261123/monitor/self-060.pt",
        "rl_research/results/four-player-trade-head-20261124T2325Z/ppo.pt",
        "rl_research/results/qwen3-trade50-sft-20261125/games/adapted/manifest.json",
    ]
    for pkg, names in sources.items():
        files.extend(f"rl_research/{pkg}/{name}.py" for name in names.split())
    files.extend(
        str(p.relative_to(ROOT))
        for p in (ROOT / "rl_research/qwen_trade_rl").glob("*.py")
    )
    for name in files:
        image = image.add_local_file(ROOT / name, "/root/project/" + name)


@app.function(
    image=image, cpu=2, memory=4096, timeout=900, volumes={"/weights": volume}
)
def check():
    import sys

    sys.path.insert(0, "/root/project")
    from rl_research.qwen_trade_rl.positions import game, read, RUN, restore, rows
    import trl
    import vllm

    game.initialize()
    match, menu = restore(rows(read(RUN / "positions.json"), "pilot")[0])
    return (
        trl.__version__,
        vllm.__version__,
        len(menu),
        Path("/weights/qwen3-trade50-e1-20261125/adapter").is_dir(),
    )


@app.local_entrypoint()
def preflight():
    print(check.remote(), flush=True)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=(8, 12),
    memory=(32768, 49152),
    timeout=36000,
    max_containers=2,
    volumes={"/weights": volume},
)
def fit(arm, pilot, deadline):
    import sys

    sys.path.insert(0, "/root/project")
    from rl_research.qwen_trade_rl.train import run, WEIGHTS

    volume.reload()
    directory = WEIGHTS / EXP / ("pilot" if pilot else "training") / arm
    return run(arm, pilot, directory, volume, deadline)


@app.local_entrypoint()
def launch(stage: str = "pilot"):
    import concurrent.futures
    import netrc
    import time

    if stage not in ("pilot", "training"):
        raise ValueError(stage)
    local = ROOT / "rl_research/results" / EXP
    pilot = stage == "pilot"
    if not pilot:
        for arm in ("flat", "tree"):
            s = json.loads((local / f"pilot-{arm}.json").read_text())
            assert s["finished"] and s["roots"] == 64
        path = local / "preparation-balanced.json"
        if not path.exists():
            path.write_text(json.dumps(leadins.remote(), indent=2))
        preparation = json.loads(path.read_text())
        assert (
            preparation["sft_decisions"] == 128
            and preparation["roots"] >= 2000
            and preparation["boards_by_seat"] == [16] * 4
        )
    secret = (
        None
        if pilot
        else modal.Secret.from_dict(
            {
                "WANDB_API_KEY": os.environ.get("WANDB_API_KEY")
                or netrc.netrc().authenticators("api.wandb.ai")[2]
            }
        )
    )
    fn = fit.with_options(timeout=3300) if pilot else fit.with_options(secrets=[secret])
    deadline = 0 if pilot else int(time.time()) + 8 * 3600
    with concurrent.futures.ThreadPoolExecutor(2) as workers:

        def submit(arm):
            call = fn.spawn(arm, pilot, deadline)
            (local / f"{stage}-{arm}.call").write_text(call.object_id)
            result = call.get()
            (local / f"{stage}-{arm}.json").write_text(json.dumps(result, indent=2))
            print(stage, arm, result["roots"], result["elapsed"], flush=True)

        tasks = [workers.submit(submit, a) for a in ("flat", "tree")]
        for t in concurrent.futures.as_completed(tasks):
            t.result()


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/weights": volume},
)
def leadins():
    import sys

    sys.path.insert(0, "/root/project")
    from rl_research.qwen_trade_rl.train import prepare_rollins

    volume.reload()
    return prepare_rollins(volume, balanced=True)


@app.local_entrypoint()
def prepare_training():
    destination = ROOT / "rl_research/results" / EXP / "preparation-balanced.json"
    receipt = leadins.remote()
    destination.write_text(json.dumps(receipt, indent=2))
    print(receipt, flush=True)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=(8, 12),
    memory=(32768, 49152),
    timeout=3300,
    volumes={"/weights": volume},
)
def measure_baseline():
    import sys

    sys.path.insert(0, "/root/project")
    from rl_research.qwen_trade_rl.train import shared_baseline

    volume.reload()
    return shared_baseline(volume)


@app.local_entrypoint()
def prepare_baseline():
    path = ROOT / "rl_research/results" / EXP / "development-baseline.json"
    receipt = measure_baseline.remote()
    path.write_text(json.dumps(receipt, indent=2))
    print(receipt, flush=True)


@app.function(
    image=image,
    cpu=(8, 12),
    memory=(32768, 49152),
    timeout=1200,
    volumes={"/weights": volume},
)
def cpu_profile():
    import sys

    sys.path.insert(0, "/root/project")
    from rl_research.qwen_trade_rl.native_profile import run

    volume.reload()
    return run()


@app.local_entrypoint()
def profile_saved_batch():
    destination = ROOT / "rl_research/results" / EXP / "native-profile.json"
    data = cpu_profile.remote()
    destination.write_text(json.dumps(data, indent=2))
    print(json.dumps(data, indent=2), flush=True)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=(8, 12),
    memory=(32768, 49152),
    timeout=3300,
    volumes={"/weights": volume},
)
def time_schedules(arm, step=3, small_queue=False):
    import sys

    sys.path.insert(0, "/root/project")
    from rl_research.qwen_trade_rl.schedule_profile import run

    volume.reload()
    return run(arm, step, small_queue)


@app.local_entrypoint()
def compare_schedules():
    from concurrent.futures import ThreadPoolExecutor

    def profile(arm):
        result = time_schedules.remote(arm)
        (
            ROOT / "rl_research/results" / EXP / f"scheduling-benchmark-{arm}.json"
        ).write_text(json.dumps(result, indent=2))
        print(arm, result["speedup"], flush=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(profile, ("flat", "tree")))


@app.local_entrypoint()
def compare_flat_queues():
    for step in (3, 6):
        result = time_schedules.remote("flat", step, True)
        (
            ROOT / "rl_research/results" / EXP / f"flat-queue-16-step-{step}.json"
        ).write_text(json.dumps(result, indent=2))
        print(step, result["speedup"], flush=True)


@app.function(
    image=image, cpu=2, memory=8192, timeout=600, volumes={"/weights": volume}
)
def freeze_committed(cutoff):
    import sys

    sys.path.insert(0, "/root/project")
    from rl_research.qwen_trade_rl.cutoff import freeze

    volume.reload()
    receipts = {
        arm: freeze(Path("/weights") / EXP / "training" / arm, cutoff)
        for arm in ("flat", "tree")
    }
    volume.commit()
    return receipts


@app.local_entrypoint()
def freeze_requested(cutoff: int):
    receipts = freeze_committed.remote(cutoff)
    for arm, s in receipts.items():
        local = ROOT / "rl_research/results" / EXP / f"training-{arm}.json"
        local.write_text(json.dumps(s, indent=2))
        print(arm, s["adapter"], s["sha256"], flush=True)
