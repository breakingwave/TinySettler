from common import *
import argparse,gzip,multiprocessing as mp
import numpy as np
import native as n
from sim import root_task,game_task,b
from collections import Counter

def warm(_):
    time.sleep(.1)
    return os.getpid()

def work(j):
    kind=j.pop("kind")
    if kind=="lat":
        with gzip.open(ARCH/"records"/f'{j["index"]:04d}.json.gz',"rt") as f:r=json.load(f)["root"]
        board,state=b.replay(r);opts=np.flatnonzero(b.Batch(n.base,[board],[state]).masks()[0])
        n.depth=j["depth"];t=time.perf_counter();n.scores([board],[state],[opts],[seed("pilot","lat",j["index"])])
        return dict(wall=time.perf_counter()-t,phase=r["phase"],seat=r["seat"],complete=1)
    if kind=="root":
        r=root_task(j);return {k:r[k] for k in ["wall","phase","seat","new_continuations","search_seconds","search_calls"]}
    r=game_task(j)
    if j.get("audit"):
        check=game_task(dict(j,luck=False,audit=False))
        for a,c in zip(r["games"],check["games"],strict=True):
            assert all(a[k]==c[k] for k in ("board","seat","arm","win","choices","overrides"))
    return dict(wall=r["wall"],pairs=len(r["games"])//2,search_calls=r["search_calls"],search_seconds=r["search_seconds"])

def unit(pool,name,jobs,timeout):
    t=time.perf_counter();done=[]
    result=pool.imap_unordered(work,jobs)
    try:
        for _ in jobs:done.append(result.next(max(.01,timeout-(time.perf_counter()-t))))
    except mp.TimeoutError:pass
    wall=time.perf_counter()-t
    out=dict(name=name,total=len(jobs),completed=len(done),wall=wall,complete=len(jobs)==len(done),rows=done)
    atomic(OUT/"pilots"/(name+".json"),out)
    print(name,len(done),len(jobs),round(wall,3),flush=True)
    return out["complete"]

def main():
    parser=argparse.ArgumentParser();parser.add_argument("depth",type=int);parser.add_argument("--workers",type=int,default=10);parser.add_argument("--labels",action="store_true");args=parser.parse_args();d=args.depth
    with mp.get_context("spawn").Pool(args.workers,initializer=n.initialize) as pool:
        pool.map(warm,range(3*args.workers),chunksize=1)
        if d==5 and args.labels:
            for kind,reps,size in [("lat",0,30),("root8",8,60),("root16",16,30)]:
                jobs=[dict(kind="lat" if not reps else "root",split="pilot",depth=d,index=i,reps=reps) for i in range(size)]
                if not unit(pool,kind+str(d),jobs,350):break
            return
        if d==5:
            # Ten concurrent seat-balanced cohorts start from real opening states. Timeouts are discarded.
            jobs=[dict(kind="game",split="pilot",depth=5,scenarios=[[i,s,0] for s in (0,1)]) for i in range(10)]
            unit(pool,"game5",jobs,210);return
        for kind in ["lat","game","root8","root32"]:
            if kind=="lat":jobs=[dict(kind=kind,depth=d,index=i) for i in range(60)]
            if kind=="game":
                jobs=[dict(kind=kind,split="pilot",depth=d,scenarios=[[board,s,0] for board in range(4*i,4*i+4) for s in (0,1)]) for i in range(20)]
            if kind.startswith("root"):
                jobs=[dict(kind="root",split="pilot",depth=d,index=i,reps=int(kind[4:]),compare=kind=="root32") for i in range(60)]
            if not unit(pool,kind+str(d),jobs,560):break
        if d==2:
            assert unit(pool,"audit", [dict(kind="game",split="pilot",depth=2,scenarios=[[100,s,0] for s in (0,1)],audit=True)],45)
if __name__=="__main__":main()
