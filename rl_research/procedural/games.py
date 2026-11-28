"""Native, complete teacher, on-policy, and greedy games on allocated layout identities."""
from protocol import *
import gzip
import random
import ctypes as ct
import numpy as np
import torch
from rl_research.bc_dagger_stage1 import core,teacher
from rl_research.bc_alpha_ppo import optimization
from rl_research.t4_backend import backend
from rl_research.t4_backend.layout import board_array,state_array
from rl_research.t4_backend.rollout import live_outcome
# Import the audited exact search and observer; keep current package validators loaded.
sys.path.insert(0,str(ROOT/"rl_research/critic8"))
import native
from native import b

def initialize():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    native.base=backend.Backend("cpu")
    native.base.lib=backend.native_library(native.SOURCE)
    for name in ("scores3","scores5","production"):
        f=getattr(native.base.lib,name)
        f.argtypes=[ct.c_int]+[ct.c_void_p]*4
        f.restype=None
    global cache
    cache={}

def model_at(path,version):
    key=(path,version)
    if key not in cache:
        if path=="9962":
            assert sha(CONTROL)==CONTROL_SHA
            with gzip.open(CONTROL,"rb") as f:
                state=torch.load(f,map_location="cpu",weights_only=True)
            assert state["version"]==9962
        else:
            state=torch.load(path,map_location="cpu",weights_only=True)
            assert state["protocol"]==PROTOCOL and state["version"]==version
        m=core.Model().eval().requires_grad_(False)
        m.load_state_dict(state["model"])
        if len(cache)>=4:cache.pop(next(iter(cache)))
        cache[key]=m
    return cache[key]

def fresh(e):
    m=generate(e["layout_seed"])
    if core.fingerprint(m)!=e["fingerprint"]:raise ValueError("layout reconstruction mismatch")
    g=core.Game([core.Player(c) for c in core.COLORS],seed=e["episode_seed"],catan_map=m,discard_limit=7,vps_to_win=10)
    g.state.development_listdeck.sort()
    random.Random(e["deck_seed"]).shuffle(g.state.development_listdeck)
    return g

@torch.inference_mode()
def play(job):
    mode,entries,path,version=job
    model=None if mode=="teacher" else model_at(path,version)
    size=len(entries)
    boards=[]; states=[]
    for e in entries:
        g=fresh(e); boards.append(board_array(g)); states.append(state_array(g))
    batch=backend.Batch(native.base,boards,states)
    seats=np.array([e["seat"] for e in entries])
    depth=np.array([e["depth"] for e in entries])
    dice=[random.Random(e["dice_seed"]) for e in entries]
    theft=[random.Random(e["theft_seed"]) for e in entries]
    policy=[np.random.default_rng(e["policy_seed"]) for e in entries]
    queries=np.zeros(size,int); choices=np.zeros(size,int)
    expected=np.zeros((size,2,5));real=expected.copy()
    records=[[] for _ in entries];values=[{} for _ in entries]
    failed=np.zeros(size,bool)
    for ply in range(20001):
        s=batch.snapshot(); winners=b.winner_rows(s)
        failed |= (winners<0)&((s["turns"]>=1000)|(ply>=20000))
        active=np.flatnonzero((winners<0)&~failed)
        if len(active)==0:break
        masks=batch.masks();ids=np.full(size,-1,np.int32)
        forced=masks.sum(1)==1
        f=active[forced[active]]
        ids[f]=masks[f].argmax(1)
        choice=active[~forced[active]]
        learn=choice[s["actor"][choice]==seats[choice]] if model else np.array([],int)
        opp=choice[s["actor"][choice]!=seats[choice]] if model else choice
        for d in (2,3):
            ks=opp[depth[opp]==d]
            if len(ks)==0:continue
            native.depth=d
            opts=[np.flatnonzero(masks[k]) for k in ks]
            keys=[b.step_seed(entries[k]["planning_seed"],int(queries[k])) for k in ks]
            scores=native.scores([boards[k] for k in ks],s[ks],opts,keys)
            xs=batch.obs(ks,s["actor"][ks]) if mode=="teacher" else None
            for j,(k,o,v) in enumerate(zip(ks,opts,scores,strict=True)):
                assert len(v)==len(o) and np.isfinite(v).all()
                ids[k]=o[v.argmax()]
                if xs is not None:
                    records[k].append((xs[j],o.astype(np.uint16),v,int(s["actor"][k]),int(ids[k])))
            queries[ks]+=1
        if len(learn):
            xs=batch.obs(learn,seats[learn])
            logits,value=model(torch.from_numpy(xs))
            lp=optimization.distribution(logits,torch.from_numpy(masks[learn])).numpy()
            prob=value.sigmoid().numpy()
            for j,k in enumerate(learn):
                o=np.flatnonzero(masks[k])
                if mode=="ppo":
                    p=np.exp(lp[j,o].astype(np.float64))
                    a=policy[k].choice(o,p=p/p.sum())
                    records[k].append((xs[j],masks[k],int(a),lp[j,a],np.float32(2*float(prob[j])-1)))
                else:
                    a=o[lp[j,o].argmax()]
                    values[k].setdefault(phase(s[k]),float(prob[j]))
                ids[k]=a
            choices[learn]+=1
        assert masks[active,ids[active]].all()
        result=np.full(size,-1,np.int32)
        for k in active:
            result[k]=live_outcome(s[k],boards[k],ids[k],dice[k] if ids[k]==331 else theft[k])
        if mode=="eval" and np.any(ids==331):
            prod=native.payout(batch,np.where(ids==331,result,-1))
            expected+=prod[:,0];real+=prod[:,1]
        batch.step(ids,result)
    output=[]
    for k,e in enumerate(entries):
        row=dict(entry=e,failed=bool(failed[k]),requested_depth=e["depth"],actual_depth=e["depth"],queries=int(queries[k]),choices=int(choices[k]))
        if not failed[k]:
            winner=int(winners[k]);p=e["seat"];row.update(winner=winner,win=int(winner==p))
            if mode=="teacher":row["rows"]=records[k]
            elif mode=="ppo":row["rows"]=tuple(np.stack(c) for c in zip(*records[k],strict=True))
            else:
                delta=real[k]-expected[k]
                row.update(values=values[k],expected=expected[k].tolist(),residual=delta.tolist(),luck=float(delta[p].sum()-delta[1-p].sum()),expected_adv=float(expected[k,p].sum()-expected[k,1-p].sum()))
        output.append(row)
    return output
