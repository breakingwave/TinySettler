from protocol import *
import zipfile
import numpy as np
import torch
from torch.nn import functional as F
from games import core,teacher,play

BATCH=1024
DTYPE=np.dtype([("x","f4",884),("mask","u1",42),("best","u1",42),("win","u1")])

def raw_shard(job):
    path,entries=job
    path=Path(path)
    if not entries or len({e["split"] for e in entries})!=1 or entries[0]["split"] not in ("bc","teacher-dev","pilot-bc"):raise ValueError("invalid teacher shard split")
    if path.exists():return str(path)
    results=play(("teacher",entries,None,0))
    obs=[]; legal=[];scores=[];sizes=[];players=[];selected=[];games=[]
    for g in results:
        rows=g.pop("rows",[])
        games.append(dict(**g,labels=len(rows)))
        for x,o,v,p,a in rows:
            obs.append(x);legal.append(o);scores.append(v);sizes.append(len(o));players.append(p);selected.append(a)
    arrays=dict(x=np.stack(obs),legal=np.concatenate(legal),score=np.concatenate(scores),sizes=np.array(sizes,np.uint16),players=np.array(players,np.uint8),selected=np.array(selected,np.uint16),games=np.array(json.dumps(games)))
    tmp=path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for key,val in arrays.items():
            with z.open(key+".npy","w",force_zip64=True) as f:np.lib.format.write_array(f,val,allow_pickle=False)
    os.replace(tmp,path)
    return str(path)

class Pack:
    def __init__(self,out,name):
        self.base=out/"packs"/name
        self.base.mkdir(parents=True,exist_ok=True)
        self.manifest=self.base/"manifest.json"; self.path=self.base/"choices.bin"
        self.meta=read(self.manifest) if self.manifest.exists() else dict(protocol=PROTOCOL,contract=core.CONTRACT,teacher_hash=teacher.TEACHER_HASH,rows=0,games=0,failed=0,shards={})
        self.path.touch(exist_ok=True)
        with self.path.open("rb+") as f:
            expected=self.meta["rows"]*DTYPE.itemsize
            if os.fstat(f.fileno()).st_size<expected:raise ValueError("incomplete committed pack")
            f.truncate(expected)
    def append(self,paths):
        with self.path.open("ab") as f:
            for path in map(Path,paths):
                key=path.name
                if key in self.meta["shards"]:continue
                with np.load(path,allow_pickle=False) as z:
                    games=json.loads(str(z["games"]));sizes=z["sizes"];legal=z["legal"];score=z["score"];p=z["players"];selected=z["selected"]
                    n=len(sizes);assert len(legal)==len(score)==sizes.sum() and n==sum(g["labels"] for g in games)
                    assert np.isfinite(score).all() and (sizes>=2).all()
                    a=np.empty(n,DTYPE);a["x"]=z["x"]
                    assert np.isfinite(a["x"]).all()
                    rows=np.repeat(np.arange(n),sizes);mask=np.zeros((n,332),bool); mask[rows,legal]=True
                    offsets=np.cumsum(sizes.astype(int))-sizes
                    best=np.zeros_like(mask);ties=score==np.maximum.reduceat(score,offsets)[rows]
                    best[rows[ties],legal[ties]]=True
                    assert np.array_equal(mask.sum(1),sizes) and np.array_equal(best.argmax(1),selected) and ((p==0)|(p==1)).all()
                    win=np.repeat([g.get("winner",-1) for g in games],[g["labels"] for g in games])
                    a["win"]=(p==win);a["mask"]=np.packbits(mask,axis=1);a["best"]=np.packbits(best,axis=1)
                    a.tofile(f)
                    self.meta["rows"]+=n;self.meta["games"]+=sum(not g["failed"] for g in games);self.meta["failed"]+=sum(g["failed"] for g in games)
                    self.meta["shards"][key]=dict(sha256=sha(path),rows=n,games=len(games),first=games[0]["entry"]["index"],last=games[-1]["entry"]["index"])
        atomic(self.manifest,self.meta)
    def view(self):
        return np.memmap(self.path,dtype=DTYPE,mode="r",shape=(self.meta["rows"],))

def losses(model,a):
    x=torch.from_numpy(a["x"].copy())
    mask=torch.from_numpy(np.unpackbits(a["mask"],axis=1,count=332).astype(bool))
    best=torch.from_numpy(np.unpackbits(a["best"],axis=1,count=332).astype(bool))
    y=torch.from_numpy(a["win"].astype(np.float32))
    logits,v=model(x)
    lp=logits.masked_fill(~mask,-1e9).log_softmax(-1)
    cnt=best.sum(-1)
    ce=-(lp*best).sum(-1)/cnt
    bce=F.binary_cross_entropy_with_logits(v,y)
    return ce.mean()+bce, (ce-cnt.float().log()).sum(),best.gather(1,lp.argmax(-1,keepdim=True)).sum(),((v.sigmoid()-y)**2).sum()

def bc_updates(model,opt,pack,first,number):
    if pack.base.name!="bc" and not pack.base.name.startswith("pilot-"):raise ValueError("training requires a BC training pack")
    model.train();rows=pack.view()
    for i in range(first,first+number):
        rng=np.random.default_rng(seed("bc","minibatch",i))
        idx=rng.integers(len(rows),size=BATCH)
        loss,*_=losses(model,rows[idx])
        if not torch.isfinite(loss):raise ValueError("BC nonfinite")
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
    return float(loss.detach())

@torch.inference_mode()
def assess(model,pack):
    model.eval();a=pack.view();acc=np.zeros(3)
    for start in range(0,len(a),1024):
        _,*s=losses(model,a[start:start+1024]);acc+=[float(t) for t in s]
    return dict(zip(("excess_ce","tied_best_agreement","value_brier"),(acc/len(a)).tolist()))

def export(model,path,version,kind,**meta):
    checkpoint(path,dict(protocol=PROTOCOL,contract=core.CONTRACT,model=model.state_dict(),teacher_hash=teacher.TEACHER_HASH,version=version,kind=kind,**meta))

def load_bc(path,identity):
    if sha(path)!=identity:raise ValueError("procedural BC parent hash mismatch")
    s=torch.load(path,weights_only=True,map_location="cpu")
    core.validate_contract(s["contract"])
    assert s["protocol"]==PROTOCOL and s["kind"]=="bc" and s["teacher_hash"]==teacher.TEACHER_HASH
    model=core.Model();model.load_state_dict(s["model"])
    return model
