"""Sample CPU and resident memory of the named local campaign only."""

import json, sys, time
from pathlib import Path
import psutil

out = Path(__file__).resolve().parents[1] / "results" / "four-player-mac-20261123"
pids = [int(p) for p in sys.argv[1:]]
previous = {}
last = time.monotonic()
while not (out / "win-rates.png").exists():
    current = {}
    memory = 0
    for pid in pids:
        try:
            root = psutil.Process(pid)
            if not any("rl_research.four_player." in arg for arg in root.cmdline()):
                continue
            for p in [root, *root.children(recursive=True)]:
                try:
                    t = p.cpu_times()
                    current[p.pid] = t.user + t.system
                    memory += p.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
        except psutil.NoSuchProcess:
            pass
    now = time.monotonic()
    if previous and current:
        cores = sum(v - previous[k] for k, v in current.items() if k in previous) / (
            now - last
        )
        row = dict(
            utc=time.time(),
            cpu_percent=100 * cores / psutil.cpu_count(),
            rss_bytes=memory,
            stage=json.loads((out / "progress.json").read_text())["stage"],
        )
        with (out / "resources.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
    previous = current
    last = now
    time.sleep(15)
