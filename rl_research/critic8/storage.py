from common import *
import gzip
import multiprocessing as mp
import numpy as np
import native as n
from sim import root_task,game_task

def dump(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    with gzip.open(tmp,"wt",compresslevel=3) as f:
        for row in rows:f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    os.replace(tmp,path)

def read(path):
    with gzip.open(path,"rt") as f:yield from (json.loads(line) for line in f)

def files(split,d):
    return sorted((OUT/"batches"/split/str(d)).glob("*.gz"))

def rows(split,d):
    for path in files(split,d):yield from read(path)

def pool(count=None):
    override=OUT/"worker-limit.json"
    limit=json.loads(override.read_text())["workers"] if override.exists() else 10
    return mp.get_context("spawn").Pool(min(count or limit,limit),initializer=n.initialize)

def span_jobs(pool_,func,jobs,deadline):
    timeout=deadline-time.monotonic()
    if timeout<=0:raise TimeoutError("phase deadline")
    try:return pool_.map_async(func,jobs,chunksize=1).get(timeout)
    except mp.TimeoutError:raise TimeoutError("phase deadline")

def root_batch(p,split,d,start,size,deadline,folder=None,custom=None,**kw):
    path=OUT/"batches"/(folder or split)/str(d)/f"{start:07d}.jsonl.gz"
    if not path.exists():
        jobs=custom or [dict(split=split,depth=d,index=i,**kw) for i in range(start,start+size)]
        vals=span_jobs(p,root_task,jobs,deadline)
        assert len(vals)==size and all(r["draws"]==len(next(iter(r["outcomes"].values()))) for r in vals)
        dump(path,vals)
    return path

def game_boards(split):
    return sorted(n.b.LAYOUTS,key=lambda i:seed(split,"board-order",i))

def game_block(j):
    # One journal file holds complete matched board/seat blocks only.
    path=Path(j.pop("output"))
    if path.exists():return str(path)
    item=game_task(j);dump(path,[item]);return str(path)

def game_panel(p,split,d,folder,boards,reps,deadline,block=4,**kw):
    tasks=[]
    for idx in range(0,len(boards),block):
        scenarios=[[b,s,r] for b in boards[idx:idx+block] for r in range(reps) for s in (0,1)]
        path=OUT/"batches"/folder/str(d)/f"{idx:07d}.jsonl.gz"
        if not path.exists():
            tasks.append(dict(split=split,depth=d,scenarios=scenarios,output=str(path),**kw))
    if tasks:span_jobs(p,game_block,tasks,deadline)

def training_sha(split,d):
    return [(str(p.relative_to(OUT)),hashlib.sha256(p.read_bytes()).hexdigest()) for p in files(split,d)]
