"""Identity, atomic commits and centrally allocated procedural layouts."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
PROTOCOL = "base-procedural-bc-ppo-v1"
MASTER = 2026111901
PREFIX = {s: 0x5100+i for i,s in enumerate(("historical","teacher-dev","monitor","selection","luck","final","restart","pilot-bc","pilot-ppo","pilot-eval","bc","ppo","parity"))}
HIST = ROOT/"rl_research/results/mac-bc-10000-20261116T220157Z/boards.json"
CONTROL = ROOT/"rl_research/results/ppo-ab2-mac-hour-20261118T000634Z/two-hour/archives/ppo-000009962.pt.gz"
CONTROL_SHA = "f48681120ef4af36267b6a960b3220b3177ec8775b3d3f06d1f572b13406ccb3"
PHASES = ("opening","early","late")

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def seed(split,*parts):
    return (PREFIX[split]<<48) | int(digest([PROTOCOL,MASTER,split,*parts])[:12],16)

def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_name(path.name+f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")
    os.replace(temp,path)

def read(path):
    return json.loads(Path(path).read_text())

def writer(path):
    import fcntl
    lock=open(path,"a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lock

def generate(key):
    from rl_research.bc_dagger_stage1 import core
    return core.Game([core.Player(c) for c in core.COLORS],seed=key).state.board.map

def fingerprint(args):
    from rl_research.bc_dagger_stage1 import core
    split,i,retry=args
    key=seed(split,"layout",i,retry)
    return (split,i,retry,key,core.fingerprint(generate(key)))

class Registry:
    def __init__(self,out):
        self.db=sqlite3.connect(out/"layouts.sqlite")
        self.db.execute("pragma journal_mode=WAL")
        self.db.execute("create table if not exists layouts(split text, idx integer, retry integer, layout_seed integer, fingerprint text unique not null, primary key(split,idx))")
        if not self.db.execute("select 1 from layouts where split='historical' limit 1").fetchone():
            from rl_research.bc_alpha_ppo.rollout import load_boards
            old=load_boards(HIST)
            with self.db:
                self.db.executemany("insert into layouts values (?,?,?,?,?)",[("historical",i,0,b["generation_seed"],b["sha256"]) for i,b in old.items()])

        legacy=ROOT/"rl_research/results/dagger-pilot-20261116T164153Z/boards.json"
        if not self.db.execute("select 1 from layouts where split='legacy-pilot' limit 1").fetchone():
            rows=read(legacy)["boards"]
            with self.db:
                self.db.executemany("insert into layouts values (?,?,?,?,?)",[("legacy-pilot",i,0,b["generation_seed"],digest(b["layout"])) for i,b in enumerate(rows)])

    def reserve(self,pool,split,start,count):
        rows=self.db.execute("select split,idx,retry,layout_seed,fingerprint from layouts where split=? and idx>=? and idx<? order by idx",(split,start,start+count)).fetchall()
        seen={r[1] for r in rows}
        todo=[(split,i,0) for i in range(start,start+count) if i not in seen]
        if todo:
            with self.db:
                for row in pool.map(fingerprint,todo,chunksize=max(1,min(16,len(todo)//12))):
                    while True:
                        try:
                            self.db.execute("insert into layouts values (?,?,?,?,?)",row)
                            break
                        except sqlite3.IntegrityError:
                            row=fingerprint((split,row[1],row[2]+1))
                    rows.append(row)
        return [dict(split=s,index=i,retry=r,layout_seed=k,fingerprint=h) for s,i,r,k,h in sorted(rows,key=lambda t:t[1])]

def entry(row,seat,depth):
    split=row["split"]; i=row["index"]
    return dict(row,seat=int(seat),depth=int(depth),**{k:seed(split,k,i,int(seat)) for k in ("episode_seed","planning_seed","policy_seed","deck_seed","dice_seed","theft_seed")})

def event(out,stage,**data):
    clock=read(out/"clock.json")
    t=time.monotonic()-clock["monotonic"]
    row={"stage":stage,"elapsed_minutes":t/60,"remaining_minutes":max(0,(clock["deadline"]-time.time())/60),**data}
    with (out/"events.jsonl").open("a") as f:
        f.write(json.dumps(row,allow_nan=False)+"\n")
    atomic(out/"progress.json",row)

def checkpoint(path,state):
    import torch
    temp=path.with_name(path.name+".tmp")
    torch.save(state,temp)
    os.replace(temp,path)

def phase(s):
    if s["prompt"]<2:return "opening"
    return "late" if max(s["vp"])>=7 else "early"
