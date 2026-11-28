"""Wait for the committed training result and complete the budgeted paired evaluation."""

import json
import os
import re
import signal
import subprocess
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from rl_research.procedural.protocol import atomic, read, writer
from .four_turn_campaign import (
    ENTITY,
    EVAL_RATE,
    funded_extension,
    LIFECYCLE_RESERVE,
    LIMIT,
    OUT,
    PROJECT,
    ROOT,
    RUN_ID,
    SECTION,
    TRAIN_RATE,
)
from .four_turn_game_results import read_finished, summarize

REPO = Path(__file__).resolve().parents[2]
EVAL = OUT / "evaluation"
MODAL_PY = Path.home() / ".local/share/uv/tools/modal/bin/python"


def allocation():
    path = EVAL / "allocation.json"
    if path.exists():
        return read(path)
    p = read(OUT / "allocation.json")
    cutoff = read(
        OUT / "extension-allocation.json"
        if (OUT / "extension-allocation.json").exists()
        else OUT / "allocation.json"
    )["deadline"]
    train_ended = min((OUT / "training.json").stat().st_mtime, cutoff + 90)
    # Charging the whole dispatch-to-closure window covers startup, pauses and retries.
    train_upper = (train_ended - p["started"] + 120) * TRAIN_RATE / 3600
    start = time.time()
    dollars = LIMIT - p["prior_usd"] - train_upper - LIFECYCLE_RESERVE
    schedule = OUT / "evening-schedule.json"
    evening = read(schedule) if schedule.exists() else None
    if evening is not None:
        dollars -= evening["max_hours_per_eval_arm"] * EVAL_RATE
    if dollars <= 0:
        raise ValueError("Evaluation has no funded compute time")
    deadline = int(start + dollars / EVAL_RATE * 3600)
    if evening is not None:
        deadline = min(
            deadline,
            evening["evaluation_deadline"],
            int(start + evening["max_hours_per_eval_arm"] * 3600),
        )
    b = dict(
        started=start,
        deadline=deadline,
        training_started=p["started"],
        prior_usd=p["prior_usd"],
        training_upper_usd=train_upper,
        evaluation_available_usd=dollars,
        rate_usd_hour=EVAL_RATE,
        lifecycle_reserve=LIFECYCLE_RESERVE,
    )
    if evening is not None:
        b["overlap_sft"] = True
        b["finish_by"] = evening["finish_by"]
    atomic(path, b)
    return b


def current_cost(b):
    elapsed = max(0, time.time() - b["started"])
    total = b["prior_usd"] + b["training_upper_usd"] + elapsed / 3600 * EVAL_RATE
    if b.get("overlap_sft"):
        sft = read(EVAL / "sft-early-timing.json")
        total += (
            max(0, min(sft.get("ended", time.time()), sft["deadline"]) - sft["started"])
            / 3600
            * EVAL_RATE
        )
    return total


def bill():
    ids = {row["object_id"] for row in read(ROOT / "billing-at-completion.json")}
    for path in [
        OUT / "training.log",
        *OUT.glob("extension-service.log"),
        *EVAL.glob("*-service.log"),
        *(OUT / "evening-review").glob("*-service.log"),
    ]:
        ids.update(re.findall(r"/(ap-[a-zA-Z0-9]+)", path.read_text(errors="replace")))
    zone = ZoneInfo("America/New_York")
    start = datetime.fromtimestamp(
        read(OUT / "allocation.json")["started"], zone
    ).replace(minute=0, second=0, microsecond=0) - timedelta(hours=4)
    end = datetime.now(zone).replace(minute=0, second=0, microsecond=0) + timedelta(
        hours=1
    )
    command = [
        "modal",
        "billing",
        "report",
        "--start",
        start.isoformat(),
        "--end",
        end.isoformat(),
        "--resolution",
        "h",
        "--tz",
        "America/New_York",
        "--show-resources",
        "--json",
    ]
    all_rows = json.loads(subprocess.check_output(command, cwd=REPO, timeout=75))
    rows = [r for r in all_rows if r["object_id"] in ids]
    by_app = Counter()
    for r in rows:
        by_app[r["object_id"]] += float(r["cost"])
    result = dict(
        by_app=dict(by_app),
        total=sum(by_app.values()),
        app_ids=sorted(ids),
        missing=sorted(ids - set(by_app)),
        as_of=time.time(),
        items=rows,
    )
    atomic(OUT / "billing.json", result)
    return result


def play(arm, wb, b, boards, caches):
    directory = EVAL / arm
    log = EVAL / (arm + "-service.log")
    if (directory / "verified.json").exists():
        read_finished(directory, boards, caches[arm])
        if len(caches[arm]) != 100:
            raise ValueError("Verified evaluation receipt is inconsistent")
        return
    args = [
        "modal",
        "run",
        "--detach",
        "rl_research/catan_sft/qwen3_eval_modal.py::four_turn_holdout",
        "--arm",
        arm,
    ]
    attempts = 0
    last_count = -1
    while time.time() < b["deadline"] - 30:
        attempts += 1
        with log.open("a") as output:
            proc = subprocess.Popen(
                args,
                cwd=REPO,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while True:
                    code = proc.poll()
                    read_finished(directory, boards, caches[arm])
                    if b.get("overlap_sft") and arm == "grpo":
                        read_finished(EVAL / "sft", boards, caches["sft"])
                    n = len(caches[arm])
                    now = time.time()
                    cost = current_cost(b)
                    metrics = dict(
                        elapsed_hours=(now - b["training_started"]) / 3600,
                        **{
                            f"{SECTION}/running_cost_usd": cost,
                            f"{SECTION}/budget_remaining_usd": LIMIT - cost,
                            "evaluation_games": sum(len(x) for x in caches.values()),
                            "evaluation_progress/sft_games": len(caches["sft"]),
                            "evaluation_progress/grpo_games": len(caches["grpo"]),
                        },
                    )
                    if n != last_count:
                        observed = summarize(boards, caches["sft"], caches["grpo"])
                        if observed["paired_fixtures"]:
                            metrics["evaluation_fixtures"] = observed["paired_fixtures"]
                            metrics.update(
                                {
                                    "Paired gameplay/" + k: observed[k]
                                    for k in (
                                        "sft_win_rate",
                                        "grpo_win_rate",
                                        "paired_gain",
                                        "ci_low",
                                        "ci_high",
                                    )
                                    if k in observed
                                }
                            )
                        atomic(
                            EVAL / "progress.json",
                            dict(phase=arm, estimated_cost_usd=cost, **observed),
                        )
                        print(
                            "Evaluation",
                            arm,
                            n,
                            "of 100",
                            round(cost, 2),
                            "USD including training",
                            flush=True,
                        )
                        last_count = n
                    wb.log(metrics)
                    wb.summary.update(
                        dict(
                            phase=f"evaluating {arm}",
                            evaluation_games=sum(len(x) for x in caches.values()),
                        )
                    )
                    if code is not None:
                        break
                    if now >= b["deadline"]:
                        raise TimeoutError("Stopping at evaluation spending limit")
                    time.sleep(min(45, max(1, b["deadline"] - now)))
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=30)
        if code == 0 and len(caches[arm]) == 100:
            atomic(directory / "verified.json", dict(games=100, verified=True))
            return
        if attempts >= 3:
            raise RuntimeError(f"Evaluator {arm} needs investigation; see {log}")
        time.sleep(10)
    raise TimeoutError("Evaluation spending limit reached")


def main():
    import wandb

    if (OUT / "evening-review/schedule.json").exists():
        from .four_turn_review import supervise

        supervise()
        return
    with writer(OUT / "finish.lock"):
        if (OUT / "complete.json").exists():
            return
        evening = (OUT / "evening-schedule.json").exists()
        if not (OUT / "training.json").exists():
            waiting = (
                ["rl_research.qwen_trade_rl.four_turn_evening", "training"]
                if evening
                else [
                    "rl_research.qwen_trade_rl.four_turn_checkpoint",
                    "--await-training",
                ]
            )
            subprocess.run(
                [
                    str(MODAL_PY),
                    "-m",
                    *waiting,
                ],
                cwd=REPO,
                check=True,
            )
        if not (EVAL / "allocation.json").exists() and (
            (OUT / "extension.call").exists() or funded_extension() is not None
        ):
            with (OUT / "extension-service.log").open("a") as log:
                subprocess.run(
                    [
                        "modal",
                        "run",
                        "--detach",
                        "-m",
                        "rl_research.qwen_trade_rl.modal_four_turn::last_update",
                    ],
                    cwd=REPO,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        subprocess.run(
            [
                str(MODAL_PY),
                "-m",
                "rl_research.qwen_trade_rl.four_turn_checkpoint",
                "--final",
            ],
            cwd=REPO,
            check=True,
        )
        state = read(OUT / "training.json")
        b = allocation()
        boards = read(EVAL / "fixtures.json")["boards"]
        caches = {"sft": {}, "grpo": {}}
        wb = wandb.init(
            entity=ENTITY, project=PROJECT, id=RUN_ID, resume="must", dir=str(OUT)
        )
        wb.define_metric("evaluation_fixtures")
        wb.define_metric("Paired gameplay/*", step_metric="evaluation_fixtures")
        wb.define_metric("evaluation_games")
        wb.define_metric("evaluation_progress/*", step_metric="evaluation_games")
        try:
            if evening:
                read_finished(EVAL / "sft", boards, caches["sft"])
                play("grpo", wb, b, boards, caches)
                while not (EVAL / "sft/verified.json").exists():
                    sft = read(EVAL / "sft-early-timing.json")
                    if (
                        time.time() >= min(sft["deadline"], b["deadline"])
                        or sft.get("status") == "stopped"
                    ):
                        raise RuntimeError("SFT evaluation needs investigation")
                    time.sleep(10)
                read_finished(EVAL / "sft", boards, caches["sft"])
            else:
                for arm in ["sft", "grpo"]:
                    play(arm, wb, b, boards, caches)
            result = summarize(boards, caches["sft"], caches["grpo"], save=True)
            time.sleep(15)
            charges = bill()
            metrics = charges["total"] if not charges["missing"] else current_cost(b)
            wb.log(
                dict(
                    elapsed_hours=(time.time() - b["training_started"]) / 3600,
                    **{
                        f"{SECTION}/running_cost_usd": metrics,
                        f"{SECTION}/budget_remaining_usd": LIMIT - metrics,
                        f"{SECTION}/eta_hours": 0,
                    },
                )
            )
            wb.summary.update(
                dict(
                    phase="finished",
                    evaluation_games=200,
                    paired_gameplay=result,
                    posted_modal_usd=charges["total"],
                    billing_app_ids_missing=charges["missing"],
                    checkpoint_sha256=state["updates"][-1]["sha256"],
                    completed_updates=len(state["updates"]),
                )
            )
            atomic(
                OUT / "complete.json",
                dict(
                    updates=len(state["updates"]),
                    checkpoint=state["updates"][-1]["sha256"],
                    final_evaluation=result,
                    posted_usd=charges["total"],
                    billing_missing=charges["missing"],
                    finished=time.time(),
                ),
            )
            print(
                "COMPLETED",
                result["sft_wins"],
                result["grpo_wins"],
                charges["total"],
                flush=True,
            )
        except BaseException:
            wb.summary["phase"] = "evaluation interrupted"
            raise
        finally:
            wb.finish()


if __name__ == "__main__":
    main()
