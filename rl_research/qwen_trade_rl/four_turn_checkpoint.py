"""Read durable production progress and retrieve the selected adapter."""

import argparse
import json
import time
from pathlib import Path
import modal

from rl_research.procedural.protocol import atomic, read, writer
from .four_turn_campaign import EXPERIMENT, OUT
from .fetch_four_turn_pilot import VOLUME, download


def fetch(final=False):
    folder = f"{EXPERIMENT}/training/A100-80GB"
    try:
        state = json.loads(b"".join(VOLUME.read_file(f"{folder}/state.json")))
    except FileNotFoundError:
        if final:
            raise
        print("No checkpoint committed yet")
        return
    plan = read(OUT / "allocation.json")
    if (
        len(state["updates"]) > len(plan["batches"])
        and (OUT / "extension-allocation.json").exists()
    ):
        plan = read(OUT / "extension-allocation.json")
    hashes = [[r["prompt_hash"] for r in step["roots"]] for step in state["updates"]]
    target = set(plan["targeted"])
    if (
        state["domain"] != "production"
        or state["parent"] != plan["parent"]
        or hashes != plan["batches"][: len(hashes)]
    ):
        raise ValueError("Production checkpoint belongs to a different run")
    if any(len(set(batch) & target) != 4 or len(batch) != 8 for batch in hashes):
        raise ValueError("Incorrect mix in committed updates")
    atomic(OUT / "training-live.json", state)
    if final:
        selected = state["updates"][-1]
        receipt = read(OUT / "training.json")
        if selected["sha256"] != receipt["updates"][-1]["sha256"] or len(hashes) != len(
            receipt["updates"]
        ):
            raise ValueError("Selected checkpoint differs from final receipt")
        remote = folder + "/" + selected["checkpoint"]
        files = {Path(f.path).name: f.size for f in VOLUME.listdir(remote)}
        if files["optimizer.pt"] <= 0:
            raise ValueError("Missing optimizer")
        for name in (
            "adapter_model.safetensors",
            "adapter_config.json",
            "optimizer.pt",
            "rollouts.json.gz",
        ):
            download(
                remote + "/" + name,
                OUT / "checkpoint" / name,
                files[name],
                selected["sha256"] if name == "adapter_model.safetensors" else None,
            )
        atomic(
            OUT / "checkpoint/receipt.json",
            dict(
                sha256=selected["sha256"],
                volume=VOLUME.name,
                path=remote,
                update=len(hashes),
                files=files,
            ),
        )
    print(len(hashes), state["updates"][-1]["checkpoint"], flush=True)


def await_training():
    destination = OUT / "training.json"
    if destination.exists():
        return
    plan = read(OUT / "allocation.json")
    call = modal.FunctionCall.from_id((OUT / "training.call").read_text().strip())
    try:
        result = call.get()
    except Exception:
        if time.time() < plan["deadline"] - 5:
            raise
        # The independent absolute spending cutoff can expire during an update.
        fetch()
        result = read(OUT / "training-live.json")
    if (
        not result["updates"]
        or result["domain"] != "production"
        or result["parent"] != plan["parent"]
    ):
        raise ValueError("Invalid returned production receipt")
    if not destination.exists():
        atomic(destination, result)


def freeze_for_review():
    directory = OUT / "evening-review"
    schedule = read(directory / "schedule.json")
    if time.time() < schedule["start"]:
        raise ValueError("The evaluation checkpoint is selected at the scheduled start")
    for attempt in range(4):
        try:
            return _freeze_review_adapter(directory, schedule)
        except (ValueError, KeyError, AssertionError):
            raise
        except Exception as error:
            if attempt == 3 or time.time() > schedule["start"] + 300:
                raise
            print("Reconnecting to the stored checkpoint", str(error)[:160], flush=True)
            time.sleep(5 * (attempt + 1))


def _freeze_review_adapter(directory, schedule):
    path = directory / "frozen-checkpoint.json"
    if not path.exists():
        fetch()
        state = read(OUT / "training-live.json")
        step = state["updates"][-1]
        atomic(
            path,
            dict(
                checkpoint=step["checkpoint"],
                sha256=step["sha256"],
                update=len(state["updates"]),
                parent=state["parent"],
                frozen_at=time.time(),
                manifest_sha256=schedule["manifest_sha256"],
                training_call=schedule["training_call"],
            ),
        )
    receipt = read(path)
    if (
        receipt["manifest_sha256"] != schedule["manifest_sha256"]
        or receipt["training_call"] != schedule["training_call"]
    ):
        raise ValueError(
            "Review checkpoint belongs to a different panel or training call"
        )
    remote = f"{EXPERIMENT}/training/A100-80GB/{receipt['checkpoint']}"
    files = {Path(f.path).name: f.size for f in VOLUME.listdir(remote)}
    if files["optimizer.pt"] <= 0:
        raise ValueError("Incomplete training checkpoint")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        download(
            remote + "/" + name,
            directory / "checkpoint" / name,
            files[name],
            receipt["sha256"] if name == "adapter_model.safetensors" else None,
        )
    print(
        "Verified immutable evaluation adapter",
        receipt["checkpoint"],
        receipt["sha256"],
        flush=True,
    )


def close_after_review():
    directory = OUT / "evening-review"
    with writer(directory / "calendar.lock"):
        if (directory / "training-closed.json").exists():
            return
        while True:
            s = read(directory / "schedule.json")
            deadline = s.get("training_calendar_deadline")
            if deadline is None:
                return
            if time.time() >= deadline and (directory / "complete.json").exists():
                break
            time.sleep(
                min(30, max(1, deadline - time.time()))
                if time.time() < deadline
                else 15
            )
        call_id = (OUT / "training.call").read_text().strip()
        if call_id != s["training_call"]:
            raise ValueError(
                "The training job has changed since the calendar instruction"
            )
        fetch()
        before = read(OUT / "training-live.json")
        if not before["updates"]:
            raise ValueError("No durable checkpoint to preserve")
        if (
            read(directory / "schedule.json").get("training_calendar_deadline")
            != deadline
        ):
            return
        call = modal.FunctionCall.from_id(call_id)

        def stopped():
            return any(
                n.function_call_id == call_id and n.status.name != "PENDING"
                for n in call.get_call_graph()
            )

        if not stopped():
            call.cancel(terminate_containers=True)
        for _ in range(90):
            if stopped():
                break
            time.sleep(1)
        else:
            raise RuntimeError("Cannot confirm calendar close")
        fetch()
        state = read(OUT / "training-live.json")
        if len(state["updates"]) < len(before["updates"]):
            raise ValueError("Durable checkpoint changed backwards")
        atomic(OUT / "training.json", state)
        fetch(final=True)
        atomic(
            directory / "training-closed.json",
            dict(
                ended=time.time(),
                training_call=call_id,
                checkpoint=state["updates"][-1]["checkpoint"],
                sha256=state["updates"][-1]["sha256"],
                updates=len(state["updates"]),
                evaluated=read(directory / "frozen-checkpoint.json")["checkpoint"],
            ),
        )
        print(
            "Scheduled training close verified",
            state["updates"][-1]["checkpoint"],
            flush=True,
        )


def request_checkpoint_stop():
    directory = OUT / "evening-review"
    request = read(directory / "graceful-stop-request.json")
    with writer(directory / "graceful-stop.lock"):
        if not (directory / "complete.json").exists():
            raise ValueError("The checkpoint review must already be complete")
        if request["call"] != (OUT / "training.call").read_text().strip():
            raise ValueError("The active training call differs from the stop request")
        while time.time() < request["latest"]:
            try:
                fetch()
                saved = read(OUT / "training-live.json")
                if len(saved["updates"]) >= request["target_update"]:
                    break
            except (ValueError, KeyError):
                raise
            except Exception as error:
                print("Checkpoint read will retry", str(error)[:160], flush=True)
            time.sleep(10)
        path = directory / "schedule.json"
        s = read(path)
        if s["training_call"] != request["call"]:
            raise ValueError("Scheduled training call changed")
        atomic(
            path,
            dict(
                s,
                training_calendar_deadline=time.time(),
                stop_reason="User requested a stop at the in-flight update boundary",
            ),
        )
        print("Triggered training close at the committed checkpoint", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true")
    p.add_argument("--await-training", action="store_true")
    p.add_argument("--freeze-review", action="store_true")
    p.add_argument("--close-after-review", action="store_true")
    p.add_argument("--stop-after-current", action="store_true")
    args = p.parse_args()
    if args.stop_after_current:
        request_checkpoint_stop()
    elif args.close_after_review:
        close_after_review()
    elif args.freeze_review:
        freeze_for_review()
    elif args.await_training:
        await_training()
    else:
        fetch(args.final)
