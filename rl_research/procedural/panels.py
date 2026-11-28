from protocol import *
import gzip
import math
import numpy as np
from games import play

def collect(pool,entries,mode,path,version,size):
    jobs=[(mode,entries[i:i+size],str(path),version) for i in range(0,len(entries),size)]
    return [r for part in pool.map(play,jobs,chunksize=1) for r in part]

def panel(pool,reg,split,start,count,depth,path,version,group=10):
    rows=reg.reserve(pool,split,start,count)
    return collect(pool,[entry(r,s,depth) for r in rows for s in (0,1)],"eval",path,version,group)

def write_rows(path,rows):
    temp=path.with_suffix(".tmp")
    with gzip.open(temp,"wt",compresslevel=2) as f:
        for row in rows:f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    os.replace(temp,path)

def read_rows(path):
    with gzip.open(path,"rt") as f:
        return [json.loads(line) for line in f]

def eval_arm(out,pool,reg,split,count,d,arm,path,version):
    folder=out/"evaluations"/split/arm/f"d{d}"
    folder.mkdir(parents=True,exist_ok=True)
    result=[]
    for i in range(0,count,100):
        file=folder/f"{i:05d}.jsonl.gz"
        if not file.exists():write_rows(file,panel(pool,reg,split,i,min(100,count-i),d,path,version))
        result.extend(read_rows(file))
    return result

def matched_rate(rows):
    wins=[g["win"] for g in rows if not g["failed"]]
    if len(wins)!=len(rows):raise ValueError("incomplete development game")
    return float(np.mean(wins))
