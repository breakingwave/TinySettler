"""Joint masked imitation/outcome fitting with exact CPU recovery."""
import copy
import csv
import math
import time
import resource
import random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .core import Model, CONTRACT, validate_contract, digest, TABLE, compact_row


def atomic_save(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);tmp.replace(path)


def prepare(rows):
    unique={}
    for r in rows:
        compact_row(r)
        eid=r['event_id']
        if eid in unique and digest(unique[eid])!=digest(r): raise ValueError('conflicting duplicate event')
        unique[eid]=r
    rows=list(unique.values());policy=[];value=[]
    hashes={r['teacher_hash'] for r in rows if r.get('teacher_hash')}
    if len(hashes)>1:raise ValueError('incompatible teacher versions in dataset')
    for r in rows:
        if r.get('teacher_complete') and r.get('target') is not None:
            if r.get('teacher_depth',2)!=2:raise ValueError('only depth2 teacher labels are compatible with fitting')
            x=np.asarray(r['x'],np.float32);mask=np.asarray(r['mask'],bool);y=np.asarray(r['target'],np.float32)
            if x.shape!=(884,) or mask.shape!=(332,) or y.shape!=(332,): raise ValueError('schema mismatch')
            if not np.isfinite(x).all() or not np.isfinite(y).all() or y.min()<0 or not np.isclose(y.sum(),1) or np.any(y[~mask]): raise ValueError('invalid target')
            policy.append(r)
        for v in r.get('value_views',[]):
            if v.get('z') is not None:
                if v['z'] not in (0,1): raise ValueError('invalid outcome')
                if r.get('terminal') is False: raise ValueError('nonterminal value target')
                if len(v['x'])!=884: raise ValueError('value schema mismatch')
                value.append(dict(x=v['x'],z=v['z'],episode_id=r['episode_id']))
    if not policy: raise ValueError('no complete teacher labels')
    return rows,policy,value


class Trainer:
    def __init__(self,rows,seed=0,lr=3e-4,device='cpu',teacher_hash=None):
        torch.set_num_threads(1)
        torch.manual_seed(seed);np.random.seed(seed%(2**32));random.seed(seed)
        self.rows,self.p,self.v=prepare(rows)
        self.dataset_hash=digest(self.rows);self.teacher_hash=teacher_hash or digest(sorted({r['teacher_hash'] for r in rows if r.get('teacher_hash')}))
        self.device=device;self.model=Model().to(device);self.optimizer=torch.optim.Adam(self.model.parameters(),lr=lr)
        self.rng=random.Random(seed);self.updates=0;self.counts=Counter()
        self.pe=defaultdict(list);self.ve=defaultdict(list);self.groups=defaultdict(list)
        for i,r in enumerate(self.p):
            self.pe[r['episode_id']].append(i)
            best=r.get('best') or np.flatnonzero(r['target']).tolist()
            kind=TABLE[min(map(int,best))][0].value
            self.groups[(r.get('phase','unknown'),kind)].append(i)
        for i,r in enumerate(self.v): self.ve[r['episode_id']].append(i)
        self.pkeys=list(self.pe);self.vkeys=list(self.ve);self.gkeys=list(self.groups)
        self.boards=defaultdict(list)
        for episode,ids in self.pe.items(): self.boards[self.p[ids[0]].get('board_id','unknown')].append(episode)
        self.bkeys=list(self.boards)
        natural={i:1/len(self.boards)/len(episodes)/len(self.pe[episode]) for episodes in self.boards.values() for episode in episodes for i in self.pe[episode]}
        balanced={i:1/len(self.groups)/len(ids) for ids in self.groups.values() for i in ids}
        self.balance_weights=[min(balanced[i],4*natural[i]) for i in range(len(self.p))]

    def batch(self,n):
        ids=[]
        for _ in range(n):
            if self.rng.random()<.75:
                i=self.rng.choice(self.pe[self.rng.choice(self.boards[self.rng.choice(self.bkeys)])]);self.counts['policy_natural']+=1
            else:
                i=self.rng.choices(range(len(self.p)),weights=self.balance_weights)[0];self.counts['policy_balanced_capped4']+=1
            ids.append(i);self.counts['phase_'+self.p[i].get('phase','unknown')]+=1
            best=self.p[i].get('best') or np.flatnonzero(self.p[i]['target']).tolist()
            self.counts['action_type_'+TABLE[int(best[0])][0].value]+=1
        value_ids=[self.rng.choice(self.ve[self.rng.choice(self.vkeys)]) for _ in range(n)] if self.vkeys else []
        self.counts['value_natural']+=len(value_ids)
        return ids,value_ids

    def loss(self,ids,value_ids):
        rows=[self.p[i] for i in ids];x=torch.tensor(np.asarray([r['x'] for r in rows]),device=self.device,dtype=torch.float32)
        mask=torch.tensor(np.asarray([r['mask'] for r in rows]),device=self.device,dtype=torch.bool)
        target=torch.tensor(np.asarray([r['target'] for r in rows]),device=self.device,dtype=torch.float32)
        logits,_=self.model(x);logp=F.log_softmax(logits.masked_fill(~mask,-1e9),-1)
        ce=-(target*logp).sum(-1).mean();entropy=-(target*target.clamp_min(1e-30).log()).sum(-1).mean()
        agreement=(target.gather(1,logits.masked_fill(~mask,-1e9).argmax(-1)[:,None])>0).float().mean()
        bce=torch.zeros((),device=self.device)
        if value_ids:
            vs=[self.v[i] for i in value_ids];vx=torch.tensor(np.asarray([v['x'] for v in vs]),device=self.device,dtype=torch.float32)
            z=torch.tensor([v['z'] for v in vs],device=self.device,dtype=torch.float32)
            _,val=self.model(vx);bce=F.binary_cross_entropy_with_logits(val,z)
        return ce+bce,dict(policy_ce=float(ce.detach()),target_entropy=float(entropy.detach()),excess_ce=float((ce-entropy).detach()),agreement=float(agreement.detach()),value_bce=float(bce.detach()),value_examples=len(value_ids))

    def step(self,batch_size=64):
        self.model.train();ids,vi=self.batch(batch_size);self.optimizer.zero_grad(set_to_none=True)
        loss,m=self.loss(ids,vi)
        if not torch.isfinite(loss): raise ValueError('nonfinite loss')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0)
        if not torch.isfinite(grad): raise ValueError('nonfinite gradient')
        self.optimizer.step();self.updates+=1;m.update(update=self.updates,gradient_norm=float(grad));return m

    @torch.no_grad()
    def evaluate(self):
        self.model.eval();total=Counter();pn=0;vn=0
        for offset in range(0,max(len(self.p),len(self.v)),64):
            ids=list(range(offset,min(offset+64,len(self.p))))
            vi=list(range(offset,min(offset+64,len(self.v))))
            # Value-only tails use a policy dummy; its metrics have zero weight.
            _,m=self.loss(ids or [0],vi)
            for key in ('policy_ce','target_entropy','excess_ce','agreement'): total[key]+=m[key]*len(ids)
            total['value_bce']+=m['value_bce']*len(vi);pn+=len(ids);vn+=len(vi)
        return {**{key:total[key]/pn for key in ('policy_ce','target_entropy','excess_ce','agreement')},'value_bce':total['value_bce']/vn if vn else 0.,'value_examples':vn}

    def state(self):
        return dict(contract=CONTRACT,teacher_hash=self.teacher_hash,dataset_hash=self.dataset_hash,dataset_manifest=dict(events=[r['event_id'] for r in self.rows],episodes=sorted({r['episode_id'] for r in self.rows}),policy_rows=len(self.p),value_views=len(self.v)),model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),sampler=self.rng.getstate(),counts=dict(self.counts),updates=self.updates,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

    def restore(self,path):
        state=torch.load(path,map_location=self.device,weights_only=False);validate_contract(state['contract'])
        if state['dataset_hash']!=self.dataset_hash or state['teacher_hash']!=self.teacher_hash: raise ValueError('dataset/teacher mismatch')
        self.model.load_state_dict(state['model']);self.optimizer.load_state_dict(state['optimizer']);self.rng.setstate(state['sampler']);self.counts=Counter(state['counts']);self.updates=state['updates']
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'].cpu())
        if state['cuda_rng'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(state['cuda_rng'])
        return self


def load_model(path,device='cpu'):
    state=torch.load(path,map_location=device,weights_only=False);validate_contract(state['contract'])
    model=Model().to(device);model.load_state_dict(state['model']);model.eval();return model


def recovery_check(rows,out,seed=0):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    t=Trainer(rows,seed);t.step(8);atomic_save(t.state(),out/'recovery.pt');m1=t.step(8)
    expected=copy.deepcopy(t.state());u=Trainer(rows,seed+1).restore(out/'recovery.pt');m2=u.step(8)
    exact=all(torch.equal(v,u.model.state_dict()[k]) for k,v in expected['model'].items())
    opt_exact=all(torch.equal(v,u.optimizer.state_dict()['state'][k][n]) for k,s in expected['optimizer']['state'].items() for n,v in s.items() if isinstance(v,torch.Tensor))
    export=dict(contract=CONTRACT,model=u.model.state_dict());atomic_save(export,out/'export.pt');loaded=load_model(out/'export.pt')
    x=torch.tensor(np.asarray([r['x'] for r in u.p[:8]]),dtype=torch.float32);mask=torch.tensor(np.asarray([r['mask'] for r in u.p[:8]]),dtype=torch.bool)
    with torch.no_grad():
        q,v=u.model(x);q2,v2=loaded(x);p=q.masked_fill(~mask,-1e9).softmax(-1);p2=q2.masked_fill(~mask,-1e9).softmax(-1)
    parity=torch.equal(p,p2) and torch.equal(v.sigmoid(),v2.sigmoid()) and torch.equal(p.argmax(-1),p2.argmax(-1))
    if not exact or not opt_exact or not parity or m1!=m2 or expected['sampler']!=u.state()['sampler']: raise AssertionError('recovery/export mismatch')
    return dict(cpu_exact=exact,optimizer_exact=opt_exact,metrics_exact=m1==m2,sampler_exact=True,export_parity=parity)


def fit_smoke(rows,out,updates=100,batch_size=64,seed=0,lr=3e-4,checkpoint=None,refit_checkpoint=None):
    started=time.monotonic();usage_start=resource.getrusage(resource.RUSAGE_SELF)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    train_rows=[r for r in rows if r.get('split','train')=='train']
    excluded_rows=len(rows)-len(train_rows)
    t=Trainer(train_rows,seed,lr)
    if checkpoint: t.restore(checkpoint)
    parent_dataset_hash=None
    if refit_checkpoint:
        state=torch.load(refit_checkpoint,map_location=t.device,weights_only=False);validate_contract(state['contract'])
        if state['teacher_hash']!=t.teacher_hash: raise ValueError('refit teacher mismatch')
        t.model.load_state_dict(state['model']);t.optimizer.load_state_dict(state['optimizer']);t.updates=state['updates']
        parent_dataset_hash=state['dataset_hash']
    initial=t.evaluate();curve=[]
    for _ in range(updates): curve.append(t.step(batch_size))
    final=t.evaluate();atomic_save(t.state(),out/'checkpoint.pt');atomic_save(dict(contract=CONTRACT,model=t.model.state_dict()),out/'export.pt')
    if curve:
        with (out/'curve.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=curve[0].keys());w.writeheader();w.writerows(curve)
    metrics=dict(fit_seconds=time.monotonic()-started,cpu_seconds=(resource.getrusage(resource.RUSAGE_SELF).ru_utime-usage_start.ru_utime)+(resource.getrusage(resource.RUSAGE_SELF).ru_stime-usage_start.ru_stime),excluded_nontrain_rows=excluded_rows,parent_dataset_hash=parent_dataset_hash,initial=initial,final=final,updates=t.updates,policy_rows=len(t.p),value_views=len(t.v),sampler_counts=dict(t.counts),checkpoint=str(out/'checkpoint.pt'),dataset_hash=t.dataset_hash,teacher_hash=t.teacher_hash)
    (out/'metrics.json').write_text(__import__('json').dumps(metrics,indent=2))
    return metrics

load_checkpoint = load_model
