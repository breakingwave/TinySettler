"""Follow the single locked selection into final evaluation; restart only missing atomic blocks."""
from common import *
import subprocess,sys
def run():
    with (OUT/"evaluation.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (OUT/"selection.json").exists():
            if time.monotonic()>=run_clock()["deadline"]:return
            time.sleep(5)
        for attempt in range(3):
            if (OUT/"final.json").exists():break
            left=run_clock()["deadline"]-time.monotonic()
            if left<=0:return
            r=subprocess.run([sys.executable,str(HERE/"evaluate.py")],timeout=left)
            if r.returncode:time.sleep(4)
        if not (OUT/"final.json").exists():raise RuntimeError("Final evaluation pending; see evaluation.log")
        from score import main as example
        import contextlib
        with (OUT/"scoring-example.json").open("w") as sample,contextlib.redirect_stdout(sample):example()
        from deliver import write_report
        write_report()
        (OUT/"PUBLISH_DONE").touch()
if __name__=="__main__":run()
