"""Run the two timed trainers, then the two original-fixture evaluations on Modal."""

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rl_research.procedural.protocol import writer

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "rl_research/results/qwen4p-trl-8h-v1"


def command(log, args):
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with (RUN / log).open("a") as output:
        subprocess.run(
            args, check=True, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, env=env
        )


def evaluation(arm):
    command(
        f"evaluation-{arm}.log",
        [
            "modal",
            "run",
            "--detach",
            "rl_research/catan_sft/qwen3_eval_modal.py::trade_rl_holdout",
            "--arm",
            arm,
        ],
    )


def main():
    with writer(RUN / "comparison.lock"):
        dependencies = (
            ("development-baseline.json", "baseline.log"),
            ("preparation-balanced.json", "preparation-balanced.log"),
        )
        timeout = time.monotonic() + 4200
        for name, log in dependencies:
            while not (RUN / name).exists():
                logfile = RUN / log
                if time.monotonic() > timeout or (
                    logfile.exists()
                    and "Traceback (most recent call last)" in logfile.read_text()
                ):
                    raise RuntimeError(f"Preparation did not finish. See {logfile}")
                time.sleep(15)
        command(
            "training.log",
            [
                "modal",
                "run",
                "--detach",
                "rl_research/qwen_trade_rl/modal_run.py::launch",
                "--stage",
                "training",
            ],
        )
        evaluate_both()


def evaluate_both():
    with writer(RUN / "evaluation-launch.lock"):
        for arm in ("flat", "tree"):
            receipt = json.loads((RUN / f"training-{arm}.json").read_text())
            assert (
                receipt["phase"]
                in ("paused_after_eight_hours", "paused_at_requested_cutoff")
                and receipt["step"] > 0
            )
        with ThreadPoolExecutor(2) as workers:
            list(workers.map(evaluation, ("flat", "tree")))
        command(
            "evaluation-report.log",
            [
                str(ROOT / ".venv-qwen-duel/bin/python"),
                "-m",
                "rl_research.qwen_trade_rl.evaluate",
                "report",
            ],
        )
        command(
            "evaluation-tracking.log",
            [
                str(ROOT / ".venv/bin/python"),
                "-m",
                "rl_research.qwen_trade_rl.run_comparison",
                "track",
            ],
        )


def track():
    import sys
    from importlib.util import find_spec

    if find_spec("wandb") is None and Path(sys.executable) != ROOT / ".venv/bin/python":
        python = str(ROOT / ".venv/bin/python")
        os.execv(
            python, [python, "-m", "rl_research.qwen_trade_rl.run_comparison", "track"]
        )
    import wandb

    results = json.loads((RUN / "evaluation/results.json").read_text())
    api = wandb.Api()
    for arm in ("flat", "tree"):
        run = api.run(
            f"aarche-carnegie-mellon-university/tinysettler-llm/{RUN.name}-{arm}"
        )
        run.summary.update(
            {
                "gameplay": results["arms"][arm],
                "gameplay_paired": results["paired"][arm + "-adapted"],
                "phase": "paused_and_evaluated",
            }
        )
        print(arm, run.url, flush=True)


if __name__ == "__main__":
    import sys

    track() if sys.argv[1:] == ["track"] else main()
