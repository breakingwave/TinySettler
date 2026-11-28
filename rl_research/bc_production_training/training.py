"""FP32 fitting with immutable contracts and exact same-runtime checkpointing."""
import copy,json,os,random,resource,time,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from rl_research.bc_dagger_stage1.core import Model,CONTRACT,validate_contract,TABLE
from rl_research.bc_dagger_stage1.fit import atomic_save,load_model
from .data import Packed,save,sha,PHASES
from .sampler import Sampler

def tensors(values,device):return [torch.from_numpy(np.ascontiguousarray(v)).to(device) for v in values]
class Trainer:
    def __init__(self,data,config,subset,device='cpu'):
        torch.set_num_threads(1);validate_contract(data.manifest['contract']);self.data=data;self.config=config;self.subset=subset;self.device=device
        torch.manual_seed(config['seed']);random.seed(config['seed']);np.random.seed(config['seed'])
        if data.identity!=config['packed_manifest_sha256'] or data.identity!=subset['packed_manifest_sha256']:raise ValueError('immutable dataset mismatch')
        self.model=Model().to(device);self.optimizer=torch.optim.Adam(self.model.parameters(),lr=config['lr']);self.sampler=Sampler(data,subset['episode_indices'],config['seed']);self.updates=0
        self.baseline=None;self.code_identity=hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in sorted([Path(__file__),Path(__file__).with_name('data.py'),Path(__file__).with_name('sampler.py'),Path(__file__).parent.parent/'bc_dagger_stage1/core.py',Path(__file__).parent.parent/'bc_dagger_stage1/fit.py'],key=lambda p:p.name))).hexdigest()
    def step(self,n=None):
        n=n or self.config['batch_size'];self.model.train();started=time.perf_counter();pi,vi=self.sampler.draw(n);px,mask,target=tensors(self.data.policy(pi),self.device);vx,z=tensors(self.data.values(vi),self.device);loaded=time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True);logits,_=self.model(px);logp=F.log_softmax(logits.masked_fill(~mask,-1e9),-1);ce=-(target*logp).sum(-1).mean();_,val=self.model(vx);bce=F.binary_cross_entropy_with_logits(val,z);loss=ce+self.config['value_coefficient']*bce
        if not torch.isfinite(loss):raise ValueError('nonfinite loss')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1)
        if not torch.isfinite(grad):raise ValueError('nonfinite gradient')
        self.optimizer.step();self.updates+=1
        if str(self.device).startswith('cuda'):torch.cuda.synchronize()
        return dict(update=self.updates,policy_ce=float(ce.detach()),value_bce=float(bce.detach()),loss=float(loss.detach()),gradient_norm=float(grad),loader_seconds=loaded-started,step_seconds=time.perf_counter()-started)
    def state(self):
        return dict(code_sha256=self.code_identity,contract=CONTRACT,teacher_hash=self.data.manifest['teacher_hash'],packed_manifest_sha256=self.data.identity,config=self.config,subset=self.subset,model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),sampler=self.sampler.state(),updates=self.updates,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,baseline=self.baseline)
    def restore(self,path):
        s=torch.load(path,map_location='cpu',weights_only=False);validate_contract(s['contract'])
        if s['code_sha256']!=self.code_identity or s['config']!=self.config or s['subset']!=self.subset or s['packed_manifest_sha256']!=self.data.identity or s['teacher_hash']!=self.data.manifest['teacher_hash']:raise ValueError('resume contract/config/data mismatch')
        self.model.load_state_dict(s['model']);self.optimizer.load_state_dict(s['optimizer']);self.sampler.restore(s['sampler']);self.updates=s['updates'];self.baseline=s['baseline'];random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng']);torch.set_rng_state(s['torch_rng'].cpu())
        if s['cuda_rng'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all([r.cpu() for r in s['cuda_rng']])
        return self
    def export(self,path):atomic_save(dict(contract=CONTRACT,model=self.model.state_dict(),teacher_hash=self.data.manifest['teacher_hash'],packed_manifest_sha256=self.data.identity,value_trained=self.config['value_coefficient']!=0,update=self.updates),path)
    def fit_baseline(self):
        # Independent deterministic stream; training-only VP logistic fit, never dev.
        rng=np.random.default_rng(7117);vi=self.sampler.vids[rng.integers(len(self.sampler.vids),size=16384)];r=self.data.v[vi];x=torch.tensor(np.stack([np.ones(len(r)),r['vp_delta']],1),dtype=torch.float32);z=torch.tensor(r['z'].astype(np.float32));w=torch.zeros(2,requires_grad=True);opt=torch.optim.Adam([w],lr=.03)
        for _ in range(200):opt.zero_grad();loss=F.binary_cross_entropy_with_logits(x@w,z);loss.backward();opt.step()
        self.baseline=dict(coefficients=w.detach().tolist(),fit_views=len(r),fit_split='train',seed=7117);return self.baseline

def metrics(trainer,episodes,batch_size=1024,max_batches=None):
    d=trainer.data;model=trainer.model;model.eval();stats=defaultdict(lambda:np.zeros(7,np.float64));cal=defaultdict(lambda:np.zeros((10,3),np.float64));epi=defaultdict(lambda:np.zeros(7,np.float64));boards={i:e['board_id'] for i,e in enumerate(d.episodes)}
    # [count, CE or BCE, entropy or Brier, agreement or constantBCE, vpBCE, constantBrier]
    w=trainer.baseline['coefficients'] if trainer.baseline else [0,0];confusion=Counter();action_families=np.asarray([d.manifest['families'].index(a[0].value) if a[0].value in d.manifest['families'] else -1 for a in TABLE])
    with torch.no_grad():
        for mode in ('policy','value'):
            batches=0
            for ei in episodes:
                e=d.episodes[int(ei)];start=e[mode+'_start'];end=start+e[mode+'_count']
                for a in range(start,end,batch_size):
                    if max_batches is not None and batches>=max_batches:break
                    ids=np.arange(a,min(a+batch_size,end));batches+=1
                    if mode=='policy':
                        x,mask,target=tensors(d.policy(ids),trainer.device);q,_=model(x);q=q.masked_fill(~mask,-1e9);ce=-(target*F.log_softmax(q,-1)).sum(-1);entropy=-(target*target.clamp_min(1e-30).log()).sum(-1);agreement=(target.gather(1,q.argmax(-1)[:,None])>0).float().squeeze(1);arr=np.stack([np.ones(len(ids)),ce.cpu(),entropy.cpu(),agreement.cpu(),np.zeros(len(ids)),np.zeros(len(ids)),np.zeros(len(ids))],1);rows=d.p[ids]
                        predicted=action_families[q.argmax(-1).cpu().numpy()]
                        confusion.update({f'{d.manifest["families"][int(a)]} -> {d.manifest["families"][int(b)]}':int(n) for (a,b),n in Counter(zip(rows['family'],predicted)).items()})
                    else:
                        x,z=tensors(d.values(ids),trainer.device);_,q=model(x);prob=q.sigmoid();bce=F.binary_cross_entropy_with_logits(q,z,reduction='none');r=d.v[ids];base=torch.tensor(w[0]+w[1]*r['vp_delta'],device=trainer.device);vp=F.binary_cross_entropy_with_logits(base,z,reduction='none');arr=np.stack([np.ones(len(ids)),bce.cpu(),((prob-z)**2).cpu(),np.full(len(ids),np.log(2)),vp.cpu(),np.full(len(ids),.25),((base.sigmoid()-z)**2).cpu()],1);rows=r
                        p=prob.cpu().numpy();zz=z.cpu().numpy();bins=np.minimum(9,(p*10).astype(int))
                        for key,sel in [('value/all',np.ones(len(ids),bool))]+[(f'value/phase/{PHASES[k]}',rows['phase']==k) for k in np.unique(rows['phase'])]:
                            for b in np.unique(bins[sel]):
                                s=sel&(bins==b);cal[key][b]+=[s.sum(),p[s].sum(),zz[s].sum()]
                    stats[mode+'/all']+=arr.sum(0);epi[mode+'/'+str(ei)]+=arr.sum(0)
                    for field in ('phase','family') if mode=='policy' else ('phase',):
                        for k in np.unique(rows[field]):
                            name=PHASES[int(k)] if field=='phase' else d.manifest['families'][int(k)];stats[f'{mode}/{field}/{name}']+=arr[rows[field]==k].sum(0)
                if max_batches is not None and batches>=max_batches:break
    result={}
    for key,s in stats.items():
        n=s[0];r=dict(support=int(n))
        if key.startswith('policy'):r.update(ce=s[1]/n,target_entropy=s[2]/n,excess_ce=(s[1]-s[2])/n,agreement=s[3]/n,errors=int(n-s[3]))
        else:r.update(bce=s[1]/n,brier=s[2]/n,constant_bce=s[3]/n,vp_bce=s[4]/n,constant_brier=s[5]/n,vp_brier=s[6]/n,calibration_ece=float(sum(abs(b[1]-b[2]) for b in cal[key])/n),calibration_bins=cal[key].tolist())
        result[key]=r
    result['policy/action_family_confusion']=dict(confusion)
    for mode in ('policy','value'):
        es=[(int(k.split('/')[1]),v) for k,v in epi.items() if k.startswith(mode+'/')];perboard=defaultdict(list)
        for i,v in es:perboard[boards[i]].append((v[1]-v[2] if mode=='policy' else v[1])/v[0])
        result[mode+'/macro']=dict(episodes=len(es),boards=len(perboard),episode_mean=float(np.mean([((v[1]-v[2]) if mode=='policy' else v[1])/v[0] for _,v in es])) if es else None,board_mean=float(np.mean([np.mean(v) for v in perboard.values()])) if perboard else None,metric='excess_ce' if mode=='policy' else 'bce')
    return result

def run_fit(config_path,out,device='cpu',resume=None,packed=None):
    config_path=Path(config_path);c=json.loads(config_path.read_text());subset_path=config_path.parent/c['subset']
    if sha(subset_path)!=c['subset_sha256']:raise ValueError('subset hash')
    s=json.loads(subset_path.read_text());d=Packed(packed or c['packed'],verify=True);t=Trainer(d,c,s,device);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if resume:t.restore(resume)
    elif (out/'latest.pt').exists():raise ValueError('existing run: pass --resume explicitly')
    if t.baseline is None:t.fit_baseline()
    best=json.loads((out/'best.json').read_text())['excess_ce'] if (out/'best.json').exists() else float('inf')
    started=time.monotonic();timings=[]
    while t.updates<c['updates']:
        m=t.step();timings.append(m)
        if t.updates%c['checkpoint_every']==0 or t.updates==c['updates']:
            dev=metrics(t,s['development_indices']);train_ids=sorted(s['episode_indices'],key=lambda i:d.episodes[i]['episode_id'])[:min(100,len(s['episode_indices']))];train=metrics(t,train_ids)
            record=dict(update=t.updates,development=dev,training_fixed_100_episode_panel=train,sample_counts=dict(t.sampler.counts),timings=timings)
            save(out/f'metrics-{t.updates:06d}.json',record);atomic_save(t.state(),out/f'checkpoint-{t.updates:06d}.pt');atomic_save(t.state(),out/'latest.pt');score=dev['policy/all']['excess_ce']
            if score<best:
                best=score;t.export(out/'best-export.pt');save(out/'best.json',dict(update=t.updates,excess_ce=best,selection='development excess CE'))
            timings=[]
            save(out/'progress.json',dict(updates=t.updates,seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss));print(json.dumps(dict(update=t.updates,development_excess_ce=score)),flush=True)
    t.export(out/'last-export.pt');d.close()
