"""Run the fixed 100-game checkpoint review alongside the live A100 trainer."""

import argparse
import subprocess
import sys
import time

from rl_research.procedural.protocol import atomic, read, writer
from .four_turn_campaign import ENTITY, LIMIT, OUT, PROJECT, RUN_ID, SECTION
from .four_turn_finish import MODAL_PY, REPO, bill
from .four_turn_game_results import read_finished, summarize

REVIEW = OUT / "evening-review"


def play_arm(arm):
    directory = REVIEW / arm
    directory.mkdir(parents=True, exist_ok=True)
    timing = directory / "timing.json"
    s = read(REVIEW / "schedule.json")
    boards = read(REVIEW / "fixtures.json")["boards"]
    if time.time() < s["start"] or not (REVIEW / "frozen-checkpoint.json").exists():
        raise ValueError("Evaluation checkpoint has not been selected")
    with writer(directory / "runner.lock"):
        if (directory / "verified.json").exists():
            return
        state = (
            read(timing) if timing.exists() else dict(started=time.time(), attempts=0)
        )
        while state["attempts"] < 3 and time.time() < s["eval_deadline"] - 30:
            state.update(attempts=state["attempts"] + 1, status="running")
            atomic(timing, state)
            with (REVIEW / f"{arm}-service.log").open("a") as log:
                proc = subprocess.run(
                    [
                        "modal",
                        "run",
                        "--detach",
                        "rl_research/catan_sft/qwen3_eval_modal.py::four_turn_holdout",
                        "--arm",
                        arm,
                        "--review",
                    ],
                    cwd=REPO,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode == 0:
                cache = {}
                read_finished(directory, boards, cache)
                if len(cache) != s["games_per_policy"]:
                    raise ValueError("Service returned an incomplete review")
                state.update(ended=time.time(), status="complete")
                atomic(timing, state)
                atomic(
                    directory / "verified.json", dict(games=len(cache), verified=True)
                )
                return
            print(
                arm,
                "service failed on attempt",
                state["attempts"],
                proc.returncode,
                flush=True,
            )
            time.sleep(5)
        atomic(timing, dict(state, ended=time.time(), status="stopped"))
        raise RuntimeError(f"{arm} review needs investigation")


def ensure_arm(arm):
    directory = REVIEW / arm
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "verified.json").exists():
        return
    try:
        with writer(directory / "runner.lock"):
            pass
    except BlockingIOError:
        return
    if (directory / "timing.json").exists() and read(directory / "timing.json")[
        "attempts"
    ] >= 3:
        raise RuntimeError(f"{arm} used its retry allowance")
    with (directory / "runner.log").open("a") as output:
        subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "rl_research.qwen_trade_rl.four_turn_review",
                "--arm",
                arm,
            ],
            cwd=REPO,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def publish():
    try:
        from .four_turn_workspace import publish_review

        publish_review()
    except Exception as err:
        print("W&B view update will retry", str(err)[:300], flush=True)


def should_overlap(now, schedule, grpo_done, sft_done):
    if (
        now >= schedule["second_arm_latest"]
        or grpo_done >= schedule["games_per_policy"]
    ):
        return True
    if grpo_done < 8:
        return False
    measured = (now - schedule["start"]) / grpo_done
    # Smooth short-term game variation with the measured historical rate.
    pace = (grpo_done * measured + 5 * schedule["seconds_per_game"]) / (grpo_done + 5)
    remaining = 2 * schedule["games_per_policy"] - grpo_done - sft_done
    return now + pace * remaining > schedule["decision_by"] - 8 * 60


def supervise():
    s = read(REVIEW / "schedule.json")
    with writer(REVIEW / "monitor.lock"):
        if (REVIEW / "complete.json").exists():
            return
        print(
            "Waiting for the 7 p.m. immutable checkpoint. The trainer stays live.",
            flush=True,
        )
        while time.time() < s["start"]:
            time.sleep(min(30, max(0.1, s["start"] - time.time())))
        subprocess.run(
            [
                str(MODAL_PY),
                "-m",
                "rl_research.qwen_trade_rl.four_turn_checkpoint",
                "--freeze-review",
            ],
            cwd=REPO,
            check=True,
        )
        boards = read(REVIEW / "fixtures.json")["boards"]
        caches = {"sft": {}, "grpo": {}}
        last_counts = None
        last_publish = 0
        last_billing = 0
        while time.time() <= s["eval_deadline"] + 120:
            now = time.time()
            for arm in caches:
                read_finished(REVIEW / arm, boards, caches[arm])
            counts = tuple(len(caches[arm]) for arm in ("sft", "grpo"))
            if now < s["eval_deadline"] - 30:
                ensure_arm("grpo")
                if (
                    should_overlap(now, s, counts[1], counts[0])
                    or (REVIEW / "sft/timing.json").exists()
                ):
                    ensure_arm("sft")
            if counts != last_counts:
                result = summarize(boards, caches["sft"], caches["grpo"])
                atomic(REVIEW / "progress.json", dict(as_of=now, **result))
                print("Checkpoint review", counts, "of 50 each", flush=True)
                last_counts = counts
            if now - last_billing > 900:
                try:
                    bill()
                except Exception as err:
                    print("Billing read will retry", str(err)[:200], flush=True)
                last_billing = now
            if now - last_publish > 300:
                publish()
                last_publish = now
            if all((REVIEW / arm / "verified.json").exists() for arm in caches):
                # A worker can finish its last replay during the W&B update.
                for arm in caches:
                    read_finished(REVIEW / arm, boards, caches[arm])
                result = summarize(
                    boards,
                    caches["sft"],
                    caches["grpo"],
                    save=True,
                    review_directory=REVIEW,
                )
                frozen = read(REVIEW / "frozen-checkpoint.json")
                atomic(
                    REVIEW / "complete.json",
                    dict(finished=time.time(), checkpoint=frozen, result=result),
                )
                publish()
                try:
                    bill()
                except Exception as err:
                    print(
                        "Posted billing will be reconciled separately", str(err)[:200]
                    )
                print(
                    "REVIEW COMPLETE",
                    result["grpo_wins"],
                    result["sft_wins"],
                    flush=True,
                )
                return
            time.sleep(20)
        raise TimeoutError("Checkpoint review reached its evening deadline")


def log_after_training():
    import wandb

    close = read(REVIEW / "training-closed.json")
    compared = read(REVIEW / "complete.json")
    with writer(REVIEW / "metrics.lock"):
        if (REVIEW / "metrics-logged.json").exists():
            return
        billing = bill()
        wb = wandb.init(
            entity=ENTITY, project=PROJECT, id=RUN_ID, resume="must", dir=str(OUT)
        )
        try:
            result = compared["result"]
            wb.define_metric("evaluation_fixtures")
            wb.define_metric("Paired gameplay/*", step_metric="evaluation_fixtures")
            wb.log(
                dict(
                    evaluation_fixtures=result["paired_fixtures"],
                    evaluation_games=100,
                    **{
                        "Paired gameplay/" + k: result[k]
                        for k in (
                            "sft_win_rate",
                            "grpo_win_rate",
                            "paired_gain",
                            "ci_low",
                            "ci_high",
                        )
                    },
                )
            )
            wb.log(
                dict(
                    elapsed_hours=(
                        time.time() - read(OUT / "allocation.json")["started"]
                    )
                    / 3600,
                    **{
                        f"{SECTION}/running_cost_usd": billing["total"],
                        f"{SECTION}/budget_remaining_usd": LIMIT - billing["total"],
                        f"{SECTION}/eta_hours": 0,
                    },
                )
            )
            wb.summary.update(
                dict(
                    phase="evening review and training complete",
                    completed_updates=close["updates"],
                    checkpoint_sha256=close["sha256"],
                    evaluated_checkpoint=compared["checkpoint"]["checkpoint"],
                    evaluated_checkpoint_sha256=compared["checkpoint"]["sha256"],
                    evaluation_games=100,
                    paired_gameplay=result,
                    posted_modal_usd=billing["total"],
                    billing_app_ids_missing=billing["missing"],
                )
            )
            analysis = OUT / "analysis"
            if (analysis / "profile.json").exists():
                profile = read(analysis / "profile.json")
                if profile["updates"] != close["updates"]:
                    raise ValueError("Profile must cover the stopped checkpoint")
                wb.summary.update(
                    dict(
                        training_profile={
                            k: profile[k]
                            for k in (
                                "wall_h",
                                "rollout_frac",
                                "fit_frac",
                                "tokens_per_sec",
                                "queue",
                                "hardware",
                            )
                        },
                        grpo_stability=profile["stability"],
                        rollout_trace_checks=profile["trace_audit"],
                        last_five_matched_controls=profile["last_five"],
                        all_matched_controls=profile["full_trend"],
                    )
                )
                for name in (
                    "report.md",
                    "run-profile.png",
                    "updates.csv",
                    "profile.json",
                    "costs.json",
                    "resume-check.json",
                    "weight-changes.json",
                ):
                    wb.save(str(analysis / name), base_path=str(OUT), policy="now")
        finally:
            wb.finish()
        atomic(
            REVIEW / "metrics-logged.json",
            dict(
                at=time.time(),
                run_id=RUN_ID,
                posted_usd=billing["total"],
                missing=billing["missing"],
            ),
        )
        publish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("grpo", "sft"))
    parser.add_argument("--log-after-training", action="store_true")
    args = parser.parse_args()
    if args.log_after_training:
        log_after_training()
    elif args.arm:
        play_arm(args.arm)
    else:
        supervise()
