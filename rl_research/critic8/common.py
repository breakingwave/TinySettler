import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import fcntl
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=Path(os.environ.get("TINYSETTLER_CRITIC8_OUT",REPO/"rl_research/results/critic8-20261118T045030Z")).resolve()
ARCH=REPO/"rl_research/results/critic-benchmark-9962-v1"
TAGS={s:0x4600+i for i,s in enumerate(("pilot","train","dev","devbeta","devgame","finalroot","finalgame","provisional","extra","transfer","d5train","d5dev"))}
MASTER=202611180811

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def seed(split,*tokens):
    s=int(digest([MASTER,split,*tokens])[:12],16)
    return (TAGS[split]<<48)|s

@lru_cache(maxsize=1)
def run_clock():
    return json.loads((OUT/"clock.json").read_text())

def elapsed():
    return time.monotonic()-run_clock()["start"]

def atomic(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)

def event(phase,**values):
    folder=OUT/"events"
    with (OUT/"event.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        names=sorted(folder.glob("*.json"))
        index=int(names[-1].stem)+1 if names else 0
        atomic(folder/f"{index:06d}.json",dict(phase=phase,elapsed_minutes=elapsed()/60,**values))
