"""Keep the Mac awake and resume committed batches after a recoverable worker exit."""

from pathlib import Path
import json, subprocess, sys, time, os

out = Path(__file__).resolve().parents[1] / "results" / "four-player-mac-20261123"


def main():
    with (out / "supervisor.log").open("a", buffering=1) as log:
        power = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
        try:
            while not (out / "bc.json").exists():
                if time.time() - (out / "cloning.log").stat().st_mtime > 1200:
                    raise RuntimeError("BC progress stale")
                time.sleep(5)
            for attempt in range(3):
                with (out / "production.log").open("a", buffering=1) as stream:
                    p = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "rl_research.four_player.campaign",
                        ],
                        stdout=stream,
                        stderr=stream,
                    )
                    print(
                        time.time(), p.pid, "production attempt", attempt + 1, file=log
                    )
                    status = p.wait()
                if status == 0:
                    return
                print("exit", status, file=log)
                time.sleep(5)
            raise RuntimeError("Production exited three times")
        finally:
            power.terminate()


if __name__ == "__main__":
    main()
