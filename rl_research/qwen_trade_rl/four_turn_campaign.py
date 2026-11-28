"""The budget, position mix and live measurements for the A100 production run."""

import math
import os
import statistics
import threading
import time
from pathlib import Path

from rl_research.procedural.protocol import read

EXPERIMENT = "qwen4p-grpo-four-turn-v1"
ROOT = Path(__file__).resolve().parents[1] / "results" / EXPERIMENT
OUT = ROOT / "production"
ENTITY = "aarche-carnegie-mellon-university"
PROJECT = "tinysettler-llm"
RUN_ID = "four-turn-grpo-a100-20261126"
SECTION = "GRPO monitor"
TRAIN_RATE = (0.000694 + 8 * 0.0000131 + 32 * 0.00000222) * 3600
EVAL_RATE = (0.000694 + 4 * 0.0000131 + 32 * 0.00000222) * 3600
LIMIT = 100.0
EVAL_RESERVE = 16.0
LIFECYCLE_RESERVE = 2.0


def production_plan():
    from rl_research.procedural.protocol import digest

    original = read(ROOT / "position-selection/training-plan.json")
    targeted = set(original["verified_sensitive"]) | {
        r["root"] for r in original["confirmed"]
    }
    batches = []
    for batch in original["batches"]:
        if len(batch) != 8 or len(set(batch) & targeted) != 4:
            break
        batches.append(batch)
    previous = read(ROOT / "comparison.json")
    return dict(
        batches=batches,
        targeted=sorted(targeted.intersection(h for batch in batches for h in batch)),
        prepared_digest=original["prepared_digest"],
        schedule_digest=digest(batches),
        pilot_seconds=previous["devices"]["A100-80GB"]["warm_seconds"],
        prior_usd=previous["posted_pilot_charges_at_completion"]["total"],
        eval_hours=previous["evaluation"]["projected_hours_one_eval_gpu"],
        eval_reserve=EVAL_RESERVE,
        budget_usd=LIMIT,
    )


def forecast(times, pilot):
    return statistics.mean(times[-6:]) if times else pilot


def funded_extension(now=None):
    """The pilot forecast allowed a 31st update if actual time leaves evaluation funded."""
    from rl_research.procedural.protocol import digest

    if (OUT / "evening-schedule.json").exists() or (
        OUT / "evening-review/schedule.json"
    ).exists():
        return None
    p = read(OUT / "allocation.json")
    steps = read(OUT / "training.json")["updates"]
    if len(steps) != len(p["batches"]):
        return None
    bank = read(ROOT / "position-selection/training-extension.json")
    extra = bank["batches"][0]
    eligible = set(bank["verified_sensitive"]) | {r["root"] for r in bank["confirmed"]}
    if len(set(extra) & eligible) != 4 or set(extra) & {
        h for batch in p["batches"] for h in batch
    }:
        raise ValueError("Conditional update has incorrect or repeated roots")
    now = time.time() if now is None else now
    total_hours = (
        LIMIT - p["prior_usd"] - EVAL_RESERVE - LIFECYCLE_RESERVE
    ) / TRAIN_RATE
    cutoff = p["started"] + total_hours * 3600 - 240
    expected = forecast([s["update_seconds"] for s in steps], p["pilot_seconds"])
    if now + 1.12 * expected + 210 >= cutoff:
        return None
    batches = p["batches"] + [extra]
    return dict(
        p,
        batches=batches,
        targeted=sorted(set(p["targeted"]) | (set(extra) & eligible)),
        effective_schedule_sha256=digest(batches),
        deadline=cutoff,
    )


def remaining_updates(now, deadline, done, goal, times, pilot):
    return min(
        goal - done, max(0, math.floor((deadline - now - 90) / forecast(times, pilot)))
    )


class Monitor:
    def __init__(self, plan):
        import wandb

        self.plan = plan
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.stage = "startup"
        self.committed = self.branches = 0
        self.current = 0
        self.times = []
        self.targeted = set(plan["targeted"])
        self.wb = wandb.init(
            entity=ENTITY,
            project=PROJECT,
            id=RUN_ID,
            name="Flat GRPO · four turns · A100",
            resume="allow",
            job_type="grpo-training-and-evaluation",
            group=EXPERIMENT,
            tags=["four-turn", "flat-grpo", "matched-evaluation"],
            config=dict(
                model="Qwen3-1.7B",
                parent=plan["parent"],
                roots_per_update=8,
                search_selected=4,
                ordinary=4,
                branches_per_root=4,
                own_turns=4,
                ppo_endings=32,
                position_schedule_sha256=plan["schedule_digest"],
                evaluation_manifest_sha256=plan["eval_digest"],
                budget_usd=LIMIT,
                evaluation_games=200,
                evaluation_reserve_usd=EVAL_RESERVE,
            ),
        )
        self.wb.define_metric("train_update")
        self.wb.define_metric("elapsed_hours")
        self.wb.define_metric(f"{SECTION}/*", step_metric="train_update")
        for k in (
            "running_cost_usd",
            "budget_remaining_usd",
            "branches_finished",
            "update_in_progress",
            "eta_hours",
        ):
            self.wb.define_metric(f"{SECTION}/{k}", step_metric="elapsed_hours")
        self.heartbeat = threading.Thread(target=self._heartbeat, daemon=True)
        self.heartbeat.start()

    def _clock(self, now):
        hours = max(0.0, now - self.plan["started"]) / 3600
        cost = self.plan["prior_usd"] + hours * TRAIN_RATE
        if "overlapping_sft_start" in self.plan:
            # The live estimate uses measured SFT throughput until its receipt arrives.
            sft_hours = max(0, now - self.plan["overlapping_sft_start"]) / 3600
            cost += min(sft_hours, self.plan["eval_hours"]) * EVAL_RATE
        return dict(
            elapsed_hours=hours,
            **{
                f"{SECTION}/running_cost_usd": cost,
                f"{SECTION}/budget_remaining_usd": LIMIT - cost,
            },
        )

    def _heartbeat(self):
        while not self.stop.is_set():
            with self.lock:
                now = time.time()
                self.wb.log(
                    dict(
                        self._clock(now),
                        **{
                            f"{SECTION}/branches_finished": self.branches,
                            f"{SECTION}/update_in_progress": self.current,
                        },
                    )
                )
                self.wb.summary["phase"] = self.stage
            self.stop.wait(90)

    def begin(self, index, times):
        self.committed = index
        self.times = times
        now = time.time()
        seconds = forecast(times, self.plan["pilot_seconds"])
        if self.current == 0 and "evening_schedule" in self.plan:
            schedule = self.plan["evening_schedule"]
            remaining = remaining_updates(
                now,
                self.plan["deadline"],
                index,
                len(self.plan["batches"]),
                times,
                self.plan["pilot_seconds"],
            )
            eta = remaining * seconds / 3600 + self.plan["eval_hours"]
            self.wb.config.update(
                dict(
                    finish_by_unix=schedule["finish_by"],
                    training_cutoff_unix=self.plan["deadline"],
                    target_updates=schedule["target_updates"],
                    sft_evaluation_overlaps_training=True,
                ),
                allow_val_change=True,
            )
            with self.lock:
                self.wb.summary.update(
                    dict(
                        projected_finish_unix=now + 3600 * eta,
                        projected_updates=index + remaining,
                        training_deadline_unix=self.plan["deadline"],
                    )
                )
                self.wb.log(dict(self._clock(now), **{f"{SECTION}/eta_hours": eta}))
        if now + seconds * 1.12 + 90 > self.plan["deadline"]:
            return False
        with self.lock:
            self.current, self.branches, self.stage = (
                index + 1,
                0,
                "collecting four-turn branches",
            )
        return True

    def branch(self):
        with self.lock:
            self.branches += 1

    def fitting(self):
        with self.lock:
            self.stage = "fitting checkpoint"

    def committed_update(self, state):
        steps = state["updates"]
        step = steps[-1]
        n = len(steps)
        self.times = [s["update_seconds"] for s in steps]
        now = time.time()
        remaining = remaining_updates(
            now,
            self.plan["deadline"],
            n,
            len(self.plan["batches"]),
            self.times,
            self.plan["pilot_seconds"],
        )
        eta_hours = (
            remaining * forecast(self.times, self.plan["pilot_seconds"]) / 3600
            + self.plan["eval_hours"]
        )
        rewards = [v for r in step["roots"] for v in r["rewards"]]
        target = [r for r in step["roots"] if r["prompt_hash"] in self.targeted]
        ordinary = [r for r in step["roots"] if r["prompt_hash"] not in self.targeted]
        if len(target) != 4 or len(ordinary) != 4:
            raise ValueError("Position mix changed")
        endings = sum(r["simulations"] for r in step["roots"])
        metrics = dict(
            mean_reward=statistics.mean(rewards),
            search_selected_reward=statistics.mean(
                v for r in target for v in r["rewards"]
            ),
            ordinary_reward=statistics.mean(v for r in ordinary for v in r["rewards"]),
            baseline_kl_nats=step["reference_kl"],
            informative_roots=sum(len(set(r["rewards"])) > 1 for r in step["roots"]),
            mean_root_reward_spread=statistics.mean(
                max(r["rewards"]) - min(r["rewards"]) for r in step["roots"]
            ),
            actual_ppo_endings=endings,
            median_reasoning_tokens=step["median_reasoning"],
            p95_reasoning_tokens=step["p95_reasoning"],
            gradient_norm=step["grad_norm"],
            tokens_per_second=step["updated_tokens"] / step["update_seconds"],
            update_minutes=step["update_seconds"] / 60,
            trained_tokens=sum(s["updated_tokens"] for s in steps),
            qwen_decisions=step["decisions"],
            estimated_update_cost_usd=step["update_seconds"] * TRAIN_RATE / 3600,
            eta_hours=eta_hours,
        )
        if endings:
            metrics["continuation_win_rate"] = step["continuation_wins"] / endings
        with self.lock:
            self.committed = n
            self.wb.log(
                dict(
                    self._clock(now),
                    train_update=n,
                    **{f"{SECTION}/{k}": v for k, v in metrics.items()},
                )
            )
            self.wb.summary.update(
                dict(
                    completed_updates=n,
                    checkpoint_sha256=step["sha256"],
                    projected_updates=n + remaining,
                    projected_finish_unix=now + eta_hours * 3600,
                    training_deadline_unix=self.plan["deadline"],
                    phase="training",
                )
            )
        print(
            "PRODUCTION UPDATE",
            n,
            "reward",
            round(metrics["mean_reward"], 4),
            "forecast updates",
            n + remaining,
            "hours remaining including evaluation",
            round(eta_hours, 2),
            flush=True,
        )

    def close(self, phase):
        self.stop.set()
        self.heartbeat.join()
        with self.lock:
            self.wb.summary["phase"] = phase
            self.wb.finish()


def emergency_stop(deadline):
    # Absolute time survives preemption. The last fully committed update is resumable.
    timer = threading.Timer(max(0.0, deadline - time.time()), lambda: os._exit(75))
    timer.daemon = True
    timer.start()
    return timer
