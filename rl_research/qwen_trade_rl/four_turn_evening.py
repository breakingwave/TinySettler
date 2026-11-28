"""Overlap the frozen baseline with training and honor the requested finish time."""

import argparse
import subprocess
import time

from rl_research.procedural.protocol import atomic, digest, read, writer
from .four_turn_campaign import OUT
from .four_turn_finish import EVAL, REPO
from .four_turn_game_results import read_finished


def early_sft():
    schedule = read(OUT / "evening-schedule.json")
    directory = EVAL / "sft"
    directory.mkdir(parents=True, exist_ok=True)
    timing = EVAL / "sft-early-timing.json"
    deadline = schedule["sft_deadline"]
    fixtures = read(EVAL / "fixtures.json")["boards"]
    with writer(EVAL / "sft-early.lock"):
        if (directory / "verified.json").exists():
            return
        prior = read(timing) if timing.exists() else {}
        start = prior.get("started", time.time())
        attempts = prior.get("attempts", 0)
        while time.time() < deadline - 30 and attempts < 3:
            attempts += 1
            receipt = dict(started=start, attempts=attempts, deadline=deadline)
            atomic(timing, dict(receipt, status="running"))
            with (EVAL / "sft-service.log").open("a") as log:
                proc = subprocess.run(
                    [
                        "modal",
                        "run",
                        "--detach",
                        "rl_research/catan_sft/qwen3_eval_modal.py::four_turn_holdout",
                        "--arm",
                        "sft",
                    ],
                    cwd=REPO,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode == 0:
                cache = {}
                read_finished(directory, fixtures, cache)
                if len(cache) != 100:
                    raise ValueError(
                        "Early SFT service returned without all 100 fixtures"
                    )
                atomic(timing, dict(receipt, ended=time.time(), status="complete"))
                atomic(directory / "verified.json", dict(games=100, verified=True))
                print("100 SFT games replayed and verified", flush=True)
                return
            print("SFT service exit", proc.returncode, "attempt", attempts, flush=True)
            time.sleep(10)
        atomic(
            timing,
            dict(
                started=start,
                ended=time.time(),
                attempts=attempts,
                deadline=deadline,
                status="stopped",
            ),
        )
        raise RuntimeError("Early SFT evaluation stopped before completion")


def wait_for_launcher():
    limit = time.monotonic() + 90
    while time.monotonic() < limit:
        try:
            with writer(OUT / "training.lock"):
                return
        except BlockingIOError:
            time.sleep(1)
    raise RuntimeError("Previous training launcher still owns the lock")


def shorter_training():
    import modal
    from .four_turn_checkpoint import fetch

    s = read(OUT / "evening-schedule.json")
    allocation = OUT / "allocation.json"
    original = OUT / "allocation-before-evening.json"
    with writer(OUT / "evening-handoff.lock"):
        if (OUT / "training.json").exists():
            return
        if not original.exists():
            atomic(original, read(allocation))
        plan = read(original)
        callfile = OUT / "training.call"
        if callfile.read_text().strip() == s["original_call"]:
            call = modal.FunctionCall.from_id(s["original_call"])
            while True:
                fetch()
                state = read(OUT / "training-live.json")
                if (
                    len(state["updates"]) >= s["handoff_update"]
                    or time.time() >= s["handoff_latest"]
                ):
                    break
                graph = call.get_call_graph()
                if any(
                    n.function_call_id == call.object_id and n.status.name != "PENDING"
                    for n in graph
                ):
                    break
                time.sleep(40)
            atomic(
                OUT / "evening-handoff.json",
                dict(
                    checkpoint=state["updates"][-1]["checkpoint"],
                    sha256=state["updates"][-1]["sha256"],
                    requested=time.time(),
                    original_call=call.object_id,
                ),
            )
            # The optimizer and adapter were committed to the volume before this stop.
            call.cancel(terminate_containers=True)
            closed = False
            for _ in range(60):
                if any(
                    n.function_call_id == call.object_id and n.status.name != "PENDING"
                    for n in call.get_call_graph()
                ):
                    closed = True
                    break
                time.sleep(1)
            if not closed:
                raise RuntimeError("Could not confirm the first GPU call stopped")
            wait_for_launcher()
            fetch()
            state = read(OUT / "training-live.json")
            batches = plan["batches"][: s["target_updates"]]
            atomic(
                allocation,
                dict(
                    plan,
                    batches=batches,
                    effective_schedule_sha256=digest(batches),
                    deadline=s["training_deadline"],
                    eval_hours=s["eval_hours_per_arm"],
                    overlapping_sft_start=s["sft_earliest"],
                    evening_schedule=s,
                ),
            )
            if (
                len(state["updates"]) >= len(batches)
                or time.time() >= s["training_deadline"] - 150
            ):
                atomic(OUT / "training.json", state)
                return
            recover = True
        else:
            recover = False
        command = [
            "modal",
            "run",
            "--detach",
            "-m",
            "rl_research.qwen_trade_rl.modal_four_turn::campaign",
        ]
        if recover:
            command.append("--recover")
        with (OUT / "training.log").open("a") as log:
            print(
                "Resuming the saved optimizer and adapter on the shortened schedule",
                flush=True,
            )
            result = subprocess.run(
                command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT
            )
        if result.returncode:
            if time.time() < s["training_deadline"] - 5:
                raise RuntimeError("Revised training needs investigation")
            fetch()
            atomic(OUT / "training.json", read(OUT / "training-live.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("sft", "training"))
    args = parser.parse_args()
    if args.stage == "sft":
        early_sft()
    else:
        shorter_training()
