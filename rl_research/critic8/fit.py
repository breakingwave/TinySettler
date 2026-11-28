from common import *
from collections import defaultdict
import copy
import numpy as np
import torch
from torch.nn import functional as F
from native import b
from sim import dec
from model import ActionCritic,save
from metrics import value_stats

class Bank:
    def __init__(self,cap):
        self.x=np.empty((cap,884),np.float32)
        self.actions=np.zeros((cap,5),np.int64)
        self.w=np.zeros((cap,5),np.float32);self.t=self.w.copy()
        self.keys=[];self.idx={};self.phase=[];self.outside=0
    def add(self,r):
        key=(r["split"],r["index"])
        if key not in self.idx:
            i=len(self.keys);self.idx[key]=i;self.keys.append(key);self.phase.append(r["phase"])
            self.x[i]=dec(r["x"]);self.actions[i,:len(r["actions"])]=r["actions"]
            self.outside+=len(r["actions"])>4
        else:i=self.idx[key]
        for action,raw in r["outcomes"].items():
            j=r["actions"].index(int(action));self.w[i,j]+=sum(raw);self.t[i,j]+=len(raw)
    def data(self,ids):
        return [torch.from_numpy(z[ids]) for z in [self.x,self.actions,self.w,self.t]]
    def __len__(self):return len(self.keys)

class Fit:
    def __init__(self,depths=(2,3)):
        torch.manual_seed(181126);self.rng=np.random.default_rng(181126);self.depths=depths
        self.nets={"head":ActionCritic(b.MODEL,depths)};self.nets["head"].body.requires_grad_(False)
        self.opts={"head":torch.optim.Adam(self.nets["head"].heads.parameters(),lr=.001)};self.steps=0
    def fork(self):
        if "last" in self.nets:return
        net=copy.deepcopy(self.nets["head"]);net.body[2].requires_grad_(True)
        opt=torch.optim.Adam(net.heads.parameters(),lr=.001);opt.load_state_dict(copy.deepcopy(self.opts["head"].state_dict()))
        opt.add_param_group(dict(params=list(net.body[2].parameters()),lr=.0001))
        self.nets["last"]=net;self.opts["last"]=opt
    def update(self,banks,nstep):
        last={}
        for _ in range(nstep):
            groups=[(d,banks[d].data(self.rng.integers(len(banks[d]),size=96))) for d in self.depths]
            for key,net in self.nets.items():
                loss=0.
                for d,(x,actions,w,t) in groups:
                    logits=net(x,d).gather(1,actions)
                    loss=loss+(F.softplus(logits)*t-logits*w).sum()/t.sum()/len(groups)
                self.opts[key].zero_grad(set_to_none=True);loss.backward();self.opts[key].step();last[key]=float(loss.detach())
            self.steps+=1
        return last
    def snapshot(self,key,path,cursor,hashes,**other):
        state=dict(model=self.nets[key].state_dict(),optimizer=self.opts[key].state_dict(),variant=key,
            steps=self.steps,cursor=cursor,dataset_hash=hashes,depths=list(self.depths),rng=self.rng.bit_generator.state,torch_rng=torch.get_rng_state(),**other)
        save(path,state)
    @torch.inference_mode()
    def dev(self,bydepth):
        table={}
        for d,rr in bydepth.items():
            if not rr:continue
            x=np.stack([dec(r["x"]) for r in rr]);a=np.zeros((len(rr),4),int);W=np.zeros_like(a,float);mask=np.zeros_like(a,bool)
            for i,r in enumerate(rr):
                for j,id_ in enumerate(r["actions"][:4]):
                    a[i,j]=id_;mask[i,j]=True;W[i,j]=np.mean(r["outcomes"][str(id_)])
            phase=np.array([r["phase"] for r in rr])
            phase_rates={s:float(W[phase==s,0].mean()) for s in np.unique(phase)}
            baserate=np.array([phase_rates[s] for s in phase])
            controls=dict(old=value_stats(W[:,0],np.array([r["old_v"] for r in rr])),phase=value_stats(W[:,0],baserate),phase_rates=phase_rates)
            table[d]={}
            for key,net in self.nets.items():
                v=np.concatenate([net(torch.from_numpy(x[i:i+256]),d).sigmoid().numpy() for i in range(0,len(x),256)])
                pred=np.take_along_axis(v,a,1);pred[~mask]=-np.inf
                best=pred.argmax(1);idx=np.arange(len(rr))
                for margin in [0.,.02]:
                    j=np.where(pred[idx,best]-pred[:,0]>margin,best,0);delta=W[idx,j]-W[:,0]
                    table[d][f"{key}-{margin}"]=dict(gain=float(delta.mean()),override=float((j!=0).mean()),value=value_stats(W[:,0],pred[:,0]),
                        phases={s:{"gain":float(delta[phase==s].mean()),"override":float((j[phase==s]!=0).mean())} for s in np.unique(phase)})
            table[d]["controls"]=controls
        return table
