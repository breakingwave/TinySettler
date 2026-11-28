"""Tracked 5000-update continuation rounds on immutable BC+delta datasets.

Parent initialization and ordinary resume are distinct operations. Checkpoint
selection can retain an earlier parent while the optimizer continues its latest
state. No jobs start when this module is imported.
"""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import shutil
import time
import torch
from rl_research.bc_production_training.data import save,sha
from rl_research.bc_production_training.training import metrics
from rl_research.bc_production_training.tracking import Tracker,Options,add_arguments,options_from_kwargs
from rl_research.bc_dagger_stage1.fit import atomic_save
from rl_research.bc_dagger_stage1.core import validate_contract
from .data import Composite
from .continuation import CampaignTrainer,initialize_parent


def append(path,record):
    with Path(path).open('a') as f:f.write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n');f.flush()


def atomic_copy(source,destination):
    destination=Path(destination);tmp=destination.with_suffix(destination.suffix+'.tmp');shutil.copy2(source,tmp);os.replace(tmp,destination)


def verify_selection(out):
    out=Path(out);s=json.loads((out/'best.json').read_text())
    for field,hashfield in [('checkpoint','checkpoint_sha256'),('export','export_sha256')]:
        path=Path(s[field])
        if path.name!=str(path) or sha(out/path)!=s[hashfield]:raise ValueError('selected candidate file/hash mismatch')
    return s


def seed_selection(out,checkpoint,export,selection,identity,teacher_hash):
    """Retain the full earlier selected state without loading it for training."""
    out=Path(out)
    for path,key in [(checkpoint,'eligible_checkpoint_sha256'),(export,'eligible_export_sha256'),(selection,'eligible_selection_sha256')]:
        if sha(path)!=identity[key]:raise ValueError('eligible parent candidate hash mismatch: '+key)
    s=torch.load(checkpoint,map_location='cpu',weights_only=False);e=torch.load(export,map_location='cpu',weights_only=False)
    validate_contract(s['contract']);validate_contract(e['contract'])
    if s['teacher_hash']!=teacher_hash or e.get('teacher_hash')!=teacher_hash:raise ValueError('eligible candidate teacher mismatch')
    if s['config']['value_coefficient']!=1 or not e.get('value_trained',True):raise ValueError('eligible candidate must be joint-trained')
    if set(s['model'])!=set(e['model']) or any(not torch.equal(s['model'][k].cpu(),e['model'][k].cpu()) for k in s['model']):raise ValueError('eligible export differs from selected full state')
    prior=json.loads(Path(selection).read_text());score=float(prior['excess_ce'])
    if not math.isfinite(score):raise ValueError('nonfinite inherited development score')
    total=int(s.get('total_updates',s['updates']))
    if int(prior.get('total_updates',prior['update']))!=total:raise ValueError('eligible candidate update mismatch')
    atomic_copy(checkpoint,out/'selected-checkpoint.pt');atomic_copy(export,out/'best-export.pt')
    selected=dict(update=total,total_updates=total,local_update=int(s['updates']),excess_ce=score,checkpoint='selected-checkpoint.pt',checkpoint_sha256=sha(out/'selected-checkpoint.pt'),export='best-export.pt',export_sha256=sha(out/'best-export.pt'),selection='minimum frozen original-development excess CE; inherited candidates eligible',origin='inherited-selected-candidate',eligible_selection_sha256=identity['eligible_selection_sha256'],parent_selection=prior)
    save(out/'best.json',selected);append(out/'selection-history.jsonl',dict(event='inherited_candidate',**selected));return selected


def publish_candidate(trainer,out,checkpoint,score):
    """Publish current model/full Adam together when its dev score improves."""
    out=Path(out);prior=verify_selection(out);total=int(trainer.continuation['parent_total_updates']+trainer.updates)
    improved=float(score)<float(prior['excess_ce'])
    if improved:
        atomic_copy(checkpoint,out/'selected-checkpoint.pt');trainer.export(out/'best-export.pt')
        selected=dict(update=total,total_updates=total,local_update=trainer.updates,excess_ce=float(score),checkpoint='selected-checkpoint.pt',checkpoint_sha256=sha(out/'selected-checkpoint.pt'),export='best-export.pt',export_sha256=sha(out/'best-export.pt'),selection='minimum frozen original-development excess CE; common parent and earlier candidates eligible',origin='current-round',branch=trainer.continuation['branch'],round=trainer.continuation['round'])
        save(out/'best.json',selected)
    append(out/'selection-history.jsonl',dict(event='candidate',total_updates=total,local_update=trainer.updates,excess_ce=float(score),selected=improved,checkpoint_sha256=sha(checkpoint)))
    return improved


def run(config_path,out,*,parent_checkpoint=None,eligible_checkpoint=None,eligible_export=None,eligible_selection=None,device='cpu',resume=None,composite=None,component_roots=None,tracking=None):
    config_path=Path(config_path);c=json.loads(config_path.read_text());identity=c['continuation']
    if c['updates']!=5000 or c['checkpoint_every']!=1000 or c['batch_size']!=1024 or c['lr']!=.0003 or c['value_coefficient']!=1:raise ValueError('frozen continuation settings: 5000/1000 updates, FP32 Adam .0003, batch1024, joint coefficient1')
    if c.get('precision','fp32')!='fp32':raise ValueError('continuation precision must be FP32')
    subset_path=config_path.parent/c['subset']
    if sha(subset_path)!=c['subset_sha256']:raise ValueError('subset hash mismatch')
    s=json.loads(subset_path.read_text());d=Composite(composite or c['packed'],verify=True,component_roots=component_roots)
    t=None;tracker=None;out=Path(out);out.mkdir(parents=True,exist_ok=True)
    try:
        t=CampaignTrainer(d,c,s,device)
        if set(s['episode_indices'])!={i for i,e in enumerate(d.episodes) if e['split']=='train'}:raise ValueError('continuation must retain every BC/DAgger training episode')
        if s['development_indices']!=[i for i,e in enumerate(d.episodes) if e['split']=='development']:raise ValueError('original development membership changed')
        rounds=[x['round'] for x in d.manifest['components'][1:]]
        if identity['branch']=='continued-bc' and rounds:raise ValueError('continued-BC branch cannot include delta data')
        if identity['branch']=='dagger' and rounds!=list(range(1,identity['round']+1)):raise ValueError('DAgger aggregate must include every round through current')
        for source,name in [(config_path,'config.json'),(subset_path,'subset.json')]:
            if (out/name).exists() and sha(out/name)!=sha(source):raise ValueError('existing run configuration differs')
            if source.resolve()!=(out/name).resolve():atomic_copy(source,out/name)
        if resume:
            t.restore(resume);verify_selection(out)
            if t.continuation['branch']!=identity['branch'] or t.continuation['round']!=identity['round']:raise ValueError('resume branch/round mismatch')
        else:
            if (out/'latest.pt').exists() or (out/'best.json').exists():raise ValueError('existing run: pass --resume explicitly')
            if not all([parent_checkpoint,eligible_checkpoint,eligible_export,eligible_selection]):raise ValueError('explicit parent/latest and eligible selected state/export/selection required')
            initialize_parent(t,parent_checkpoint,expected_parent_sha256=identity['parent_checkpoint_sha256'],expected_parent_code_sha256=identity['parent_code_sha256'],branch=identity['branch'],round_index=identity['round'],provenance_path=out/'continuation.json',parent_run_id=identity.get('parent_run_id'),collection_policy_sha256=identity.get('collection_policy_sha256'))
            seed_selection(out,eligible_checkpoint,eligible_export,eligible_selection,identity,d.manifest['teacher_hash'])
        tracker=Tracker(out,tracking or Options(),c,d.manifest['teacher_hash'],t.campaign_code_identity);tracker.total_updates=c['updates']
        # Baselines retain the common BC fit's diagnostics; if unavailable fit
        # on train only using the existing independent deterministic stream.
        if t.baseline is None:t.fit_baseline()
        start=time.monotonic();timings=[]
        while t.updates<c['updates']:
            m=t.step();timings.append(m);tracker.step({k:v for k,v in m.items() if isinstance(v,(int,float))})
            if t.updates%10==0:append(out/'train.jsonl',dict(local_update=t.updates,total_updates=(t.continuation['parent_total_updates']+t.updates),metrics=m,sample_counts={k:v for k,v in t.sampler.counts.items() if not k.startswith('episode:')}))
            if t.updates%c['checkpoint_every']==0 or t.updates==c['updates']:
                dev=metrics(t,s['development_indices']);train_ids=sorted(s['episode_indices'],key=lambda i:d.episodes[i]['episode_id'])[:min(100,len(s['episode_indices']))];train=metrics(t,train_ids)
                total=int((t.continuation['parent_total_updates']+t.updates));score=float(dev['policy/all']['excess_ce'])
                if not math.isfinite(score):raise ValueError('nonfinite development excess CE')
                record=dict(update=t.updates,total_updates=total,development=dev,development_value_interpretation='teacher-continuation terminal outcomes; not calibrated learner win probabilities',training_fixed_100_episode_panel=train,sample_counts=dict(t.sampler.counts),source_episode_counts=d.manifest['source_episode_counts'],timings=timings,continuation=t.continuation)
                metric_file=out/f'metrics-{t.updates:06d}.json';checkpoint=out/f'checkpoint-{total:06d}.pt';save(metric_file,record);atomic_save(t.state(),checkpoint);atomic_save(t.state(),out/'latest.pt')
                selected=publish_candidate(t,out,checkpoint,score)
                save(out/'progress.json',dict(updates=t.updates,total_updates=total,seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,continuation=t.continuation,selected=verify_selection(out)))
                tracker.validation(t.updates,dev,train,t.sampler.counts,d.manifest['phases'],d.manifest['families'])
                # Tracker waits for explicit COMMITTED before returning; an
                # unavailable durable store raises here and stops fitting.
                tracker.checkpoint(t.updates,checkpoint,metric_file,selected,score);timings=[]
                append(out/'stage-ledger.jsonl',dict(event='checkpoint_committed' if tracker.enabled else 'local_checkpoint_only',update=t.updates,total_updates=total,checkpoint_sha256=sha(checkpoint),selected=verify_selection(out)))
                print(json.dumps(dict(update=t.updates,total_updates=total,development_excess_ce=score)),flush=True)
        t.export(out/'last-export.pt');tracker.close(t.updates);tracker=None
        result=dict(state='completed',updates=t.updates,total_updates=(t.continuation['parent_total_updates']+t.updates),latest=str(out/'latest.pt'),selected=verify_selection(out),dataset_sha256=d.identity,campaign_code_sha256=t.campaign_code_identity,source_exposures=dict(t.sampler.counts))
        save(out/'refit-status.json',result);return result
    except BaseException as exc:
        if t is not None and t.updates:atomic_save(t.state(),out/'latest.pt')
        save(out/'refit-status.json',dict(state='interrupted',updates=t.updates if t else 0,error=repr(exc)))
        if tracker is not None:
            try:tracker.close(t.updates,'interrupted')
            except BaseException:pass
        raise
    finally:d.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--parent-checkpoint');p.add_argument('--eligible-checkpoint');p.add_argument('--eligible-export');p.add_argument('--eligible-selection');p.add_argument('--resume');p.add_argument('--composite');p.add_argument('--component-root',action='append',dest='component_roots');p.add_argument('--device',default='cpu');add_arguments(p)
    args=vars(p.parse_args());tracking=options_from_kwargs(args);args['config_path']=args.pop('config');print(json.dumps(run(**args,tracking=tracking)))

if __name__=='__main__':main()
