"""Measure Mac-wide utilization and the self-play process family's CPU and memory."""

import argparse
import json
import time
from pathlib import Path
import psutil


def monitor(out):
    prior = None
    psutil.cpu_percent()
    while not (out / "training-complete.json").exists():
        info = json.loads((out / "process.json").read_text())
        try:
            root = psutil.Process(info["pid"])
            if not any("selfplay_hour.py" in a for a in root.cmdline()):
                raise ValueError("Training process identity changed")
            cpu = rss = 0
            for p in [root, *root.children(recursive=True)]:
                try:
                    t = p.cpu_times()
                    cpu += t.user + t.system
                    rss += p.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            now = time.monotonic()
            host = psutil.cpu_percent()
            if prior and prior[0] == info["pid"]:
                percent = (
                    100 * (cpu - prior[1]) / ((now - prior[2]) * psutil.cpu_count())
                )
                sample = dict(
                    unix=time.time(),
                    job_cpu_percent=percent,
                    system_cpu_percent=host,
                    job_rss_bytes=rss,
                    system_available_bytes=psutil.virtual_memory().available,
                )
                with (out / "resources.jsonl").open("a") as stream:
                    stream.write(json.dumps(sample) + "\n")
            prior = (info["pid"], cpu, now)
        except psutil.NoSuchProcess:
            prior = None
        time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    monitor(parser.parse_args().out)
