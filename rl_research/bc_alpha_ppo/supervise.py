"""Own one detached trainer and preserve manual stops across restarts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .storage import atomic_json


def supervise(out):
    spec = json.loads((out/"launch.json").read_text())
    lock = (out/"supervisor.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop_path = out/"STOP"
    def request_stop(signum, frame):
        stop_path.touch()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_stop)
    env = {**os.environ, **spec["environment"]}
    child = None
    attempt = 0
    def publish(status, **details):
        receipt = dict(status=status, time=time.time(), supervisor_pid=os.getpid(),
                       trainer_pid=child.pid if child else None, attempt=attempt, **details)
        atomic_json(out/"supervisor.json", receipt)
        with (out/"supervisor.jsonl").open("a") as log:
            log.write(json.dumps(receipt)+"\n")
    # The OS releases the idle-sleep assertion when this supervisor exits.
    keep_awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    try:
        previous_commit, failures = None, 0
        while not stop_path.exists():
            attempt += 1
            with (out/"train.log").open("ab", buffering=0) as log:
                child = subprocess.Popen(spec["trainer"], cwd=spec["source"], env=env,
                                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                publish("running", sleep_assertion_pid=keep_awake.pid)
                code = child.wait()
            if code == 0 or stop_path.exists():
                publish("stopped", trainer_exit=code)
                return 0 if code == 0 else code
            events = sorted((out/"events").glob("*.json"))
            commit = events[-1].name if events else ""
            failures = failures+1 if commit == previous_commit else 1
            previous_commit = commit
            if failures >= 3:
                publish("failed", trainer_exit=code, last_event=commit)
                return 1
            publish("retrying", trainer_exit=code, last_event=commit)
            for _ in range(10*failures):
                if stop_path.exists():
                    break
                time.sleep(1)
        publish("stopped")
        return 0
    finally:
        if keep_awake.poll() is None:
            keep_awake.terminate()
            keep_awake.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    sys.exit(supervise(parser.parse_args().run.resolve()))
