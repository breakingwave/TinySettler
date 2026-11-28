from common import *
import ctypes as ct
import sys
import numpy as np
sys.path.insert(0,str(REPO/"rl_research/critic_benchmark"))
import benchmark as b
from rl_research.t4_backend import backend as original
SOURCE=b.source()+"\n"+(HERE/"search.cpp").read_text()
depth=2
calls=0
seconds=0.
def initialize():
    global base,tables
    b.initialize()
    base=b.BACKEND
    base.lib=original.native_library(SOURCE)
    for k in ("scores3","scores5","production"):
        f=getattr(base.lib,k);f.argtypes=[ct.c_int]+[ct.c_void_p]*4;f.restype=None
    tables={}
    b.ab_scores=scores

def scores(boards,states,legal,seeds):
    global calls,seconds
    start=time.perf_counter()
    public=[b.public_state(s,int(s["actor"])) for s in states]
    bb=b.Batch(base,boards,public)
    if depth==2:
        out=bb.score(np.arange(len(public)),legal,seeds)[0]
    else:
        assert depth in (3,5)
        worlds=[];jobs=[]
        for i,(s,opts,seed_) in enumerate(zip(public,legal,seeds,strict=True)):
            worlds.extend(b.sample(s,int(seed_),False)[0])
            jobs.extend((i,i,int(a)) for a in opts)
        out=np.empty(len(jobs),np.float64)
        base.call(f"scores{depth}",len(jobs),bb.boards,np.array(worlds,b.STATE),np.array(jobs,np.int32),out)
        out=np.split(out,np.cumsum([len(x) for x in legal])[:-1])
    calls+=len(states);seconds+=time.perf_counter()-start
    return out

def payout(batch,rolled):
    out=np.empty((batch.n,2,2,5),np.float64)
    base.call("production",batch.n,batch.boards,batch.states,np.ascontiguousarray(rolled,np.int32),out)
    return out

def opponent(d):
    return dict(depth=d,worlds=2,base=b.teacher.TEACHER_HASH,native_sha256=b.sha(SOURCE.encode()),tie="lowest legal action ID",
                identity=digest([b.teacher.TEACHER_HASH,d,2,b.sha(SOURCE.encode())]))
