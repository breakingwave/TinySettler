"""Foreground monitor for the detached experiment and its independent publisher."""
from protocol import *
import fcntl
import shutil
def held(path):
    with open(path,"a") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False

if __name__=="__main__":
    out=Path(sys.argv[1])
    while not (out/"wandb-verified.json").exists():
        finished=(out/"finished.json").exists()
        if not finished and not held(out/"training.lock"):raise RuntimeError("Detached experiment exited before its completion receipt")
        if not held(out/"publisher.lock"):raise RuntimeError("Publisher exited before remote verification")
        progress=read(out/"progress.json")
        if progress["stage"] in ("ppo","ppo_development") and time.time()-(out/"ppo-latest.pt").stat().st_mtime>600:raise TimeoutError("PPO has not committed in ten minutes")
        if shutil.disk_usage(out).free<2*1024**3:raise OSError("Less than 2 GiB local disk remains")
        time.sleep(30)
    print((out/"wandb-verified.json").read_text(),flush=True)
