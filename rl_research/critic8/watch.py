"""Show material stage or failure changes and wait in short, interruptible intervals."""
from common import *
import argparse
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--after",type=int,default=-1);args=parser.parse_args()
    stages={"fork","forked","adaptive_fit","primary_selected","depth5_selected","final_started","final_game_panel_complete","final_root_panel_complete","complete"}
    seen=args.after
    while time.monotonic()<run_clock()["deadline"]+30:
        for log in ("develop.log","evaluation.log"):
            path=OUT/log
            if path.exists() and "Traceback (most recent call last)" in path.read_text()[-6000:]:
                print(log,path.read_text()[-3000:],flush=True);return
        for path in sorted((OUT/"events").glob("*.json")):
            i=int(path.stem)
            if i<=seen:continue
            seen=i;r=json.loads(path.read_text())
            if r["phase"] in stages:
                print(i,r["phase"],round(r["elapsed_minutes"],1),flush=True);return
        time.sleep(12)
if __name__=="__main__":main()
