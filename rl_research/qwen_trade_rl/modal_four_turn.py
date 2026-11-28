"""Run one complete matched four-turn GRPO update on each requested GPU."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from rl_research.qwen_trade_rl.modal_run import image, volume, ROOT

NAME = "qwen4p-grpo-four-turn-v1"
app = modal.App(NAME, include_source=False)
resources = dict(
    image=image,
    cpu=8,
    memory=32768,
    timeout=9000,
    max_containers=1,
    single_use_containers=True,
    volumes={"/weights": volume},
)


def run_gpu(device, plan=None):
    from rl_research.qwen_trade_rl.four_turn import (
        run_updates,
        select_pilot,
        training_batches,
    )
    from rl_research.qwen_trade_rl.positions import RUN, read

    volume.reload()
    if plan is not None:
        positions = read(Path("/weights") / RUN.name / "prepared-balanced.json")
        return run_updates(
            Path("/weights") / NAME / "training" / device,
            training_batches(positions, plan),
            volume,
            "production",
        )
    batch = select_pilot(read(RUN / "positions.json"))
    return run_updates(
        Path("/weights") / NAME / device, [batch], volume, "matched-pilot"
    )


@app.function(gpu="L40S", **resources)
def l40s(plan=None):
    return run_gpu("L40S", plan)


@app.function(gpu="A100-80GB", **resources)
def a100(plan=None):
    return run_gpu("A100-80GB", plan)


@app.function(
    gpu="A100-80GB",
    **dict(resources, cpu=(8, 8), memory=(32768, 32768), timeout=86400, retries=0),
)
def production(plan):
    import time
    from rl_research.qwen_trade_rl.four_turn_campaign import Monitor, emergency_stop
    from rl_research.qwen_trade_rl.four_turn import run_updates, training_batches
    from rl_research.qwen_trade_rl.positions import RUN, START_SHA, read

    if time.time() >= plan["deadline"] or plan["parent"] != START_SHA:
        raise ValueError("Production allocation expired or parent changed")
    if any(len(set(b) & set(plan["targeted"])) != 4 for b in plan["batches"]):
        raise ValueError("Every update requires exactly four search-selected roots")
    guard = emergency_stop(plan["deadline"])
    volume.reload()
    destination = Path("/weights") / NAME / "training" / "A100-80GB"
    batches = training_batches(
        read(Path("/weights") / RUN.name / "prepared-balanced.json"), plan
    )
    monitor = Monitor(plan)
    phase = "training interrupted"
    try:
        state = run_updates(destination, batches, volume, "production", monitor=monitor)
        if not state["updates"]:
            raise ValueError("No checkpoint was committed")
        phase = "training complete, awaiting paired gameplay"
        return state
    finally:
        monitor.close(phase)
        guard.cancel()


@app.local_entrypoint()
def campaign(recover: bool = False):
    import netrc
    import os
    import time
    from rl_research.procedural.protocol import atomic, read, writer
    from rl_research.qwen_trade_rl.four_turn_campaign import (
        OUT,
        TRAIN_RATE,
        LIMIT,
        EVAL_RESERVE,
        LIFECYCLE_RESERVE,
        production_plan,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    with writer(OUT / "training.lock"):
        path = OUT / "allocation.json"
        if not path.exists():
            payload = production_plan()
            audit = read(OUT / "evaluation/split-audit.json")
            if audit["overlap"] or audit["fixtures"] != 100:
                raise ValueError("Invalid evaluation allocation")
            start = time.time()
            allowance = LIMIT - payload["prior_usd"] - EVAL_RESERVE - LIFECYCLE_RESERVE
            seconds = min(86400 - 240, int(allowance / TRAIN_RATE * 3600) - 120)
            payload.update(
                started=start,
                deadline=start + seconds,
                eval_digest=audit["manifest_sha256"],
                parent=read(ROOT / "rl_research/results" / NAME / "comparison.json")[
                    "parent_sha256"
                ],
            )
            atomic(path, payload)
        payload = read(path)
        if (OUT / "training.json").exists():
            return
        callfile = OUT / "training.call"
        if callfile.exists() and not recover:
            call = modal.FunctionCall.from_id(callfile.read_text().strip())
        else:
            if callfile.exists():
                previous = modal.FunctionCall.from_id(callfile.read_text().strip())
                graph = previous.get_call_graph()
                if not any(
                    i.function_call_id == previous.object_id
                    and i.status.name
                    in {"FAILURE", "TIMEOUT", "INIT_FAILURE", "TERMINATED"}
                    for i in graph
                ):
                    raise ValueError("Recovery requires a confirmed terminal failure")
            remaining = int(payload["deadline"] - time.time())
            if remaining < 120:
                raise ValueError("No funded training time remains")
            key = (
                os.environ.get("WANDB_API_KEY")
                or netrc.netrc().authenticators("api.wandb.ai")[2]
            )
            secret = modal.Secret.from_dict({"WANDB_API_KEY": key})
            call = production.with_options(
                secrets=[secret], timeout=min(86400, remaining)
            ).spawn(payload)
            callfile.write_text(call.object_id)
        print(
            "Production call",
            call.object_id,
            "absolute cutoff",
            payload["deadline"],
            flush=True,
        )
        state = call.get()
        atomic(OUT / "training.json", state)
        print(
            "Saved final training receipt",
            len(state["updates"]),
            state["updates"][-1]["sha256"],
            flush=True,
        )


@app.local_entrypoint()
def pilot():
    directory = ROOT / "rl_research/results" / NAME
    directory.mkdir(exist_ok=True)

    def launch(arguments):
        name, func = arguments
        path = directory / (name + ".json")
        if path.exists():
            return
        ref = directory / (name + ".call")
        if ref.exists():
            call = modal.FunctionCall.from_id(ref.read_text().strip())
        else:
            call = func.spawn()
            ref.write_text(call.object_id)
        result = call.get()
        path.write_text(json.dumps(result, indent=2))
        print(name, "finished", result["process_seconds"], flush=True)

    with ThreadPoolExecutor(2) as executor:
        list(executor.map(launch, [("L40S", l40s), ("A100-80GB", a100)]))


@app.local_entrypoint()
def last_update():
    import netrc
    import os
    import time
    from rl_research.procedural.protocol import atomic, read, writer
    from rl_research.qwen_trade_rl.four_turn_campaign import OUT, funded_extension

    with writer(OUT / "extension.lock"):
        prior = read(OUT / "training.json")
        if len(prior["updates"]) > len(read(OUT / "allocation.json")["batches"]):
            return
        ref = OUT / "extension.call"
        if ref.exists():
            call = modal.FunctionCall.from_id(ref.read_text().strip())
        else:
            p = funded_extension()
            if p is None:
                print("No additional funded full update", flush=True)
                return
            atomic(OUT / "extension-allocation.json", p)
            key = (
                os.environ.get("WANDB_API_KEY")
                or netrc.netrc().authenticators("api.wandb.ai")[2]
            )
            secret = modal.Secret.from_dict({"WANDB_API_KEY": key})
            call = production.with_options(
                secrets=[secret], timeout=int(p["deadline"] - time.time())
            ).spawn(p)
            ref.write_text(call.object_id)
        try:
            result = call.get()
        except Exception:
            if time.time() < read(OUT / "extension-allocation.json")["deadline"] - 5:
                raise
            result = json.loads(
                b"".join(volume.read_file(f"{NAME}/training/A100-80GB/state.json"))
            )
        if len(result["updates"]) < len(prior["updates"]):
            raise ValueError("Extension returned an older checkpoint")
        atomic(OUT / "training-first-block.json", prior)
        atomic(OUT / "training.json", result)
        print(
            "Final funded checkpoint", result["updates"][-1]["checkpoint"], flush=True
        )


@app.local_entrypoint()
def train(device: str, updates: int):
    """Run a specified number of production updates, resuming the same committed plan."""
    from rl_research.procedural.protocol import atomic, read, writer

    if device not in ("L40S", "A100-80GB"):
        raise ValueError("Choose L40S or A100-80GB")
    directory = ROOT / "rl_research/results" / NAME
    plan = read(directory / "position-selection" / "training-plan.json")
    if not 1 <= updates <= len(plan["batches"]):
        raise ValueError("Update count exceeds the available training positions")
    remote = l40s if device == "L40S" else a100
    with writer(directory / f"production-{device}.lock"):
        last = directory / f"production-{device}.call"
        local_state = directory / f"production-{device}.json"
        if last.exists():
            previous = modal.FunctionCall.from_id(last.read_text().strip())
            try:
                previous.get()
            except modal.exception.OutputExpiredError:
                pass
            except Exception:
                terminal = {"FAILURE", "INIT_FAILURE", "TIMEOUT", "TERMINATED"}
                if not any(
                    row.function_call_id == previous.object_id
                    and row.status.name in terminal
                    for row in previous.get_call_graph()
                ):
                    raise
        # A dead local launcher or partially completed remote chunk can leave this
        # receipt ahead of the last local result. The volume is authoritative.
        completed = 0
        try:
            saved = json.loads(
                b"".join(volume.read_file(f"{NAME}/training/{device}/state.json"))
            )
        except FileNotFoundError:
            if local_state.exists():
                raise ValueError("Remote checkpoint receipt is missing")
        else:
            actual = [[r["prompt_hash"] for r in u["roots"]] for u in saved["updates"]]
            completed = len(actual)
            if saved["domain"] != "production" or actual != plan["batches"][:completed]:
                raise ValueError("Remote checkpoint uses a different training plan")
            atomic(local_state, saved)
        while completed < updates:
            end = min(updates, completed + 4)
            request = dict(
                prepared_digest=plan["prepared_digest"], batches=plan["batches"][:end]
            )
            call = remote.with_options(timeout=86400).spawn(request)
            last.write_text(call.object_id)
            state = call.get()
            if len(state["updates"]) != end:
                raise ValueError("Remote training returned before its committed update")
            atomic(local_state, state)
            completed = end
            print(device, "committed", completed, "of", updates, flush=True)
