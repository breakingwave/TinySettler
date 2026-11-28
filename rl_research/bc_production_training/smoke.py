"""Real disk-backed batches, finite fitting, exact recovery and CPU export."""
import copy,gzip,json,resource,time,shutil,sys
from pathlib import Path
import numpy as np
import torch
from .data import Packed,save,sha
from .training import Trainer,tensors,metrics
from rl_research.bc_dagger_stage1.fit import atomic_save,load_model
from rl_research.bc_dagger_stage1 import core

def equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def verify_original_batches(d,out):
    checks=[];root=Path(d.manifest['dataset'])
    for split in ('train','development'):
        candidates=[i for i,e in enumerate(d.episodes) if e['split']==split];chosen=[candidates[i] for i in (0,len(candidates)//2,len(candidates)-1)]
        for ei in chosen:
            e=d.episodes[ei];source=root/e['shard']
            if sha(source)!=e['sha256']:raise ValueError('source changed after conversion')
            raw=json.load(gzip.open(source,'rt'));pcount=0
            for ri,row in enumerate(raw['rows']):
                vi=np.arange(e['value_start']+2*ri,e['value_start']+2*ri+2);x,z=d.values(vi)
                if not np.array_equal(x,np.asarray([v['x'] for v in row['value_views']],np.float32)) or not np.array_equal(z,[v['z'] for v in row['value_views']]):raise AssertionError('packed value roundtrip')
                if row['target'] is not None:
                    pi=[e['policy_start']+pcount];px,m,t=d.policy(pi)
                    if not np.array_equal(px[0],np.asarray(row['x'],np.float32)) or not np.array_equal(m[0],row['mask']) or not np.array_equal(t[0],np.asarray(row['target'],np.float32)):raise AssertionError('packed actor roundtrip')
                    pcount+=1
            checks.append(dict(split=split,episode_id=e['episode_id'],policy_rows=pcount,value_views=e['value_count'],all_rows_exact_fp32=True))
    save(Path(out)/'packed-roundtrip.json',dict(passed=True,episodes=checks,both_splits=True))

def smoke(config_path,out,updates=12,device='cpu',packed=None,cpu_receipt=None,boards=None):
    start=time.monotonic();usage_start=resource.getrusage(resource.RUSAGE_SELF);out=Path(out);out.mkdir(parents=True,exist_ok=True);c=json.loads(Path(config_path).read_text());s=json.loads((Path(config_path).parent/c['subset']).read_text());d=Packed(packed or c['packed'],verify=True)
    if cpu_receipt:
        receipt=json.loads(Path(cpu_receipt).read_text())
        if not receipt['passed'] or receipt['packed_manifest_sha256']!=d.identity:raise ValueError('CPU verification receipt mismatch')
    else:verify_original_batches(d,out)
    t=Trainer(d,c,s,device);t.fit_baseline();curves=[];initial_parameters={k:v.detach().cpu().clone() for k,v in t.model.state_dict().items()}
    if str(device).startswith('cuda') and 'T4' not in torch.cuda.get_device_name():raise ValueError('bounded verification requires one T4')
    # Full-dataset random access, not a resident miniature. Fixed batch for loss change.
    fixed=t.sampler.draw(c['batch_size']);fx,fm,ft=tensors(d.policy(fixed[0]),device);fv,fz=tensors(d.values(fixed[1]),device)
    def fixed_loss():
        with torch.no_grad():
            q,_=t.model(fx);_,v=t.model(fv);ce=-(ft*torch.log_softmax(q.masked_fill(~fm,-1e9),-1)).sum(-1).mean();bce=torch.nn.functional.binary_cross_entropy_with_logits(v,fz);return dict(policy_ce=float(ce),value_bce=float(bce))
    initial=fixed_loss()
    if str(device).startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    for _ in range(updates):curves.append(t.step())
    save_start=time.perf_counter();atomic_save(t.state(),out/'recovery.pt');checkpoint_seconds=time.perf_counter()-save_start;m1=t.step();expected=copy.deepcopy(t.state());u=Trainer(d,c,s,device).restore(out/'recovery.pt');m2=u.step();actual=u.state()
    exact=equal(expected,actual);loss_exact=all(m1[k]==m2[k] for k in ('policy_ce','value_bce','loss','gradient_norm','update'))
    if not exact or not loss_exact:raise AssertionError('same-runtime recovery mismatch')
    t=u;final=fixed_loss();t.export(out/'export.pt');cpu=load_model(out/'export.pt','cpu');batch=d.policy(fixed[0]);xx=torch.from_numpy(batch[0]);mask=torch.from_numpy(batch[1])
    with torch.no_grad():
        q,v=t.model(xx.to(device));q2,v2=cpu(xx);p=q.cpu().masked_fill(~mask,-1e9).softmax(-1);p2=q2.masked_fill(~mask,-1e9).softmax(-1);pd=float((p-p2).abs().max());vd=float((v.cpu().sigmoid()-v2.sigmoid()).abs().max());actions_equal=torch.equal(p.argmax(-1),p2.argmax(-1))
    np.savez_compressed(out/'export-probe.npz',x=batch[0],mask=batch[1],prob=p.numpy(),value=v.cpu().sigmoid().numpy(),actions=p.argmax(-1).numpy())
    tolerance=0. if device=='cpu' else 2e-5
    if pd>tolerance or vd>tolerance or not actions_equal:raise AssertionError('CPU export tolerance/greedy action mismatch')
    # Declared tie handling: production evaluation uses the lowest semantic ID.
    near=torch.tensor([[0.,1e-7,1e-7]]);near_tie=int(near.argmax(-1))==1
    board_path=Path(boards) if boards else Path(d.manifest['dataset'])/'boards.json';board=json.loads(board_path.read_text())['boards'][0];game=core.make_game(board,core.stable_seed(17,'training-prep-export-legal'))
    for _ in range(8):
        mapping=core.legal_actions(game);ids=sorted(mapping)
        with torch.no_grad():q,_=cpu(torch.from_numpy(core.encode(game,game.state.current_color()))[None]);aid=ids[int(q[0,ids].argmax())]
        game.execute(mapping[aid])
    # Small development metric exercise; full metrics run at scheduled 1000 updates.
    dev=metrics(t,s['development_indices'][:3],max_batches=3)
    parameter_changes={prefix:float(sum(((v.detach().cpu()-initial_parameters[k]).double()**2).sum() for k,v in t.model.state_dict().items() if k.startswith(prefix)).sqrt()) for prefix in ('body','policy','value')}
    if c['value_coefficient'] and not all(v>0 for v in parameter_changes.values()):raise AssertionError('joint fit failed to update both heads/trunk')
    usage_end=resource.getrusage(resource.RUSAGE_SELF)
    receipt=dict(parameter_change_l2=parameter_changes,runtime=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__),disk_free_bytes=shutil.disk_usage(d.root).free,gpu_name=torch.cuda.get_device_name() if str(device).startswith('cuda') else None,gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved() if str(device).startswith('cuda') else None,gpu_free_total_after=list(torch.cuda.mem_get_info()) if str(device).startswith('cuda') else None,checkpoint_save_seconds=checkpoint_seconds,checkpoint_bytes=(out/'recovery.pt').stat().st_size,cpu_user_seconds=usage_end.ru_utime-usage_start.ru_utime,cpu_system_seconds=usage_end.ru_stime-usage_start.ru_stime,passed=True,packed_manifest_sha256=d.identity,source_roundtrip='CPU receipt' if cpu_receipt else 'checked six complete original episodes',device=device,updates=updates+1,batch_size=c['batch_size'],initial_fixed_batch=initial,final_fixed_batch=final,curves=curves,same_runtime_full_state_exact=exact,same_runtime_loss_exact=loss_exact,cpu_export_probability_max_abs=pd,cpu_export_value_max_abs=vd,cpu_export_tolerance=tolerance,greedy_actions_equal=actions_equal,near_tie_lowest_id=near_tie,restored_legal_actions=8,development_smoke=dev,baseline=t.baseline,seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cache_limit_bytes=d.cache_limit*3536,decoded_rows=d.read_rows,cache_hits=d.cache_hits,gpu_peak_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None)
    save(out/'smoke.json',receipt);d.close();return receipt
