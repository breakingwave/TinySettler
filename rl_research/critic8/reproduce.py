"""Repeat the locked design in a new local directory, with a fresh eight-hour clock."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);args=parser.parse_args()
    here=Path(__file__).resolve().parent
    source=here.parents[1]/"rl_research/results/critic8-20261118T045030Z"
    dest=args.out.resolve();dest.mkdir(parents=True,exist_ok=False)
    for name in ["events","batches","checkpoints","pilots","receipts"]:(dest/name).mkdir()
    for name in ["final-root-seeds.jsonl.gz","final-game-seeds.jsonl.gz","commands.md","receipts/correctness.json"]:shutil.copy2(source/name,dest/name)
    if (source/"worker-limit.json").exists():shutil.copy2(source/"worker-limit.json",dest/"worker-limit.json")
    t=time.monotonic();u=time.time()
    clock=dict(start=t,deadline=t+28800,start_utc=u,deadline_utc=u+28800,setup_before_clock_seconds=0,run_id="local-reproduction")
    (dest/"clock.json").write_text(json.dumps(clock));design=json.loads((source/"coverage-lock.json").read_text())
    design["clock"]=clock;(dest/"coverage-lock.json").write_text(json.dumps(design,indent=2))
    env=dict(os.environ,TINYSETTLER_CRITIC8_OUT=str(dest))
    for tool in ["develop.py","evaluate.py"]:
        subprocess.run([sys.executable,str(here/tool)],env=env,check=True,timeout=clock["deadline"]-time.monotonic())
    print(dest/"final.json")
if __name__=="__main__":main()
