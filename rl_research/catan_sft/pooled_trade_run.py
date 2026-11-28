"""Supervise this fixed SFT, archive its output, and score it on the 50 frozen fixtures."""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from .pooled_trade_data import OUT, RUN
from rl_research.procedural.protocol import atomic, read, sha, writer

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / ".venv-mac-collection/bin/python"
TOK = ROOT / ".venv-qwen-duel/bin/python"
VOLUME = "tinysettler-qwen3-sft-checkpoints"
MODULE = "rl_research.catan_sft.pooled_trade_data"
APP = "rl_research/catan_sft/modal_trade_257.py"
EVAL_APP = "rl_research/catan_sft/qwen3_eval_modal.py::pooled_trade_holdout"
ENTITY = "aarche-carnegie-mellon-university"
PROJECT = "tinysettler-llm"


def stage(name):
    atomic(OUT / "phase.json", dict(phase=name, started=time.time()))
    print(time.strftime("%Y-%m-%d %H:%M:%S"), name, flush=True)


def command(args, logfile):
    with (OUT / logfile).open("a") as log:
        subprocess.run(args, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)


def snapshot():
    state = read(OUT / "phase.json") if (OUT / "phase.json").exists() else {}
    state["at"] = time.time()
    state["replayed"] = sum(1 for _ in (OUT / "shards").glob("*/replay.json"))
    state["tokenized"] = sum(1 for _ in (OUT / "shards").glob("*/tokenized.json"))
    if (OUT / "fit-call.json").exists():
        try:
            import wandb

            run = wandb.Api(timeout=25).run(f"{ENTITY}/{PROJECT}/{RUN}")
            state["wandb"] = run.state
            s = run.summary._json_dict
            state["step"] = s.get("train/global_step")
            state["loss"] = s.get("train/loss")
            state["epoch"] = s.get("train/epoch")
        except Exception as e:
            state["tracking_read"] = str(e)[:120]
    outputs = [read(f) for f in (OUT / "games/qwen").glob("board-*-seat-*.json")]
    state["games_complete"] = sum(
        g["status"] in ("complete", "truncated") for g in outputs
    )
    state["games_running"] = sum(g["status"] == "running" for g in outputs)
    with (OUT / "monitor.jsonl").open("a") as fp:
        fp.write(json.dumps(state) + "\n")
    return state


def fetch():
    result = read(OUT / "result.json")
    p = OUT / "adapter"
    p.mkdir(exist_ok=True)
    for n in ("adapter_config.json", "adapter_model.safetensors"):
        dest = p / n
        if dest.exists() and (
            n == "adapter_config.json" or sha(dest) == result["adapter_sha256"]
        ):
            continue
        tmp = p / (n + ".download")
        command(
            [
                "modal",
                "volume",
                "get",
                "--force",
                VOLUME,
                f"{RUN}/adapter/{n}",
                str(tmp),
            ],
            "archive.log",
        )
        tmp.replace(dest)
    if (
        sha(p / "adapter_model.safetensors") != result["adapter_sha256"]
        or result["adapter_sha256"] == result["parent_sha256"]
    ):
        raise ValueError("Final adapter checksum mismatch")
    release = read(OUT / "release.json")
    if (
        result["steps"] != 5302
        or result["test_tokens"] != release["splits"]["test"]["tokens"]
        or result["dataset_sha256"]
        != {k: v["sha256"] for k, v in release["splits"].items()}
    ):
        raise ValueError("Incomplete dataset or optimizer schedule")


def finish_wandb():
    import wandb

    scores = read(OUT / "games/results.json")
    r = wandb.init(entity=ENTITY, project=PROJECT, id=RUN, resume="must", dir=str(OUT))
    try:
        r.summary.update(
            dict(
                gameplay=scores,
                phase="training and evaluation complete",
                ppo_board_sha256=read(OUT / "ppo-configuration.json")["config"][
                    "checkpoint_sha256"
                ],
                ppo_trade_head_sha256=read(OUT / "ppo-configuration.json")["config"][
                    "trade_head_sha256"
                ],
            )
        )
        for f in (
            "release.json",
            "ppo-configuration.json",
            "games/results.json",
            "games/paired.csv",
        ):
            r.save(str(OUT / f), base_path=str(OUT), policy="now")
    finally:
        r.finish()


def supervise():
    OUT.mkdir(exist_ok=True)
    with writer(OUT / "supervisor.lock"):
        if (OUT / "completed.json").exists():
            return
        if not (OUT / "replayed.json").exists():
            stage("replaying PPO and teacher games")
            # An existing replay may have been started in this chat.
            with (OUT / "replay.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
            if not (OUT / "replayed.json").exists():
                command(
                    [NATIVE, "-u", "-m", MODULE, "replay", "--workers", "6"],
                    "replay.log",
                )
        if not (OUT / "release.json").exists():
            stage("tokenizing verified games")
            command([TOK, "-u", "-m", MODULE, "encode", "--workers", "5"], "encode.log")
        if not (OUT / "result.json").exists():
            stage("training")
            command(["modal", "run", "--detach", APP], "training.log")
        stage("archiving final adapter")
        fetch()
        if not (OUT / "games/results.json").exists():
            stage("paired gameplay evaluation")
            command(["modal", "run", "--detach", EVAL_APP], "gameplay.log")
        stage("publishing results")
        finish_wandb()
        atomic(
            OUT / "completed.json",
            dict(
                at=time.time(),
                run_id=RUN,
                adapter_sha256=read(OUT / "result.json")["adapter_sha256"],
                games=read(OUT / "games/results.json")["games"],
            ),
        )
        stage("complete")


def watch():
    with writer(OUT / "monitor.lock"):
        while True:
            print(json.dumps(snapshot()), flush=True)
            if (OUT / "completed.json").exists():
                return
            time.sleep(1800)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("supervise", "watch", "snapshot", "start"))
    action = p.parse_args().action
    if action == "start":
        OUT.mkdir(exist_ok=True)
        with writer(OUT / "launch.lock"):
            for proc, lockfile in (
                ("supervise", "supervisor.lock"),
                ("watch", "monitor.lock"),
            ):
                try:
                    lock = writer(OUT / lockfile)
                except BlockingIOError:
                    continue
                lock.close()
                with (OUT / (proc + ".log")).open("a") as log:
                    child = subprocess.Popen(
                        [
                            "/usr/bin/caffeinate",
                            "-i",
                            sys.executable,
                            "-u",
                            "-m",
                            "rl_research.catan_sft.pooled_trade_run",
                            proc,
                        ],
                        cwd=ROOT,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    print(proc, child.pid, flush=True)
    elif action == "supervise":
        supervise()
    elif action == "watch":
        watch()
    else:
        print(json.dumps(snapshot()))
