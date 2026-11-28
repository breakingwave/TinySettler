"""Stream committed training events from the shared run directory to W&B."""
import argparse
import fcntl
import json
from pathlib import Path
import time

from .storage import atomic_json


def stream(run_dir, project, entity, poll_seconds):
    import wandb
    info = json.loads((run_dir/"run.json").read_text())
    lock = (run_dir/"wandb-relay.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run = wandb.init(id=info["id"], name=info["name"], project=project, entity=entity,
                     group="bc-to-ppo-ab2", job_type="online-ppo", resume="allow",
                     config=info["identity"], mode="online")
    try:
        run.define_metric("train/transitions")
        run.define_metric("*", step_metric="train/transitions")
        index = run.step
        print(run.url, flush=True)
        atomic_json(run_dir/"wandb-status.json", dict(url=run.url, next_index=index, state="connected"))
        while True:
            event_path = run_dir/"events"/f"{index:09d}.json"
            if event_path.exists():
                data = json.loads(event_path.read_text())
                if data["train/iteration"] != index:
                    raise ValueError("Event index mismatch")
                run.log(data, step=index)
                index += 1
                atomic_json(run_dir/"wandb-status.json", dict(url=run.url, next_index=index,
                            transitions=data["train/transitions"], state="streaming"))
                continue
            stopped = run_dir/"stopped.json"
            if stopped.exists() and index > json.loads(stopped.read_text())["iteration"]:
                break
            time.sleep(poll_seconds)
        run.finish()
    except BaseException:
        run.finish(exit_code=1)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--project", default="tinysettler-bc")
    parser.add_argument("--entity", default="aarche-carnegie-mellon-university")
    parser.add_argument("--poll-seconds", type=float, default=3)
    args = parser.parse_args()
    while not (args.run/"run.json").exists():
        time.sleep(args.poll_seconds)
    stream(args.run, args.project, args.entity, args.poll_seconds)


if __name__ == "__main__":
    main()
