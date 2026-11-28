"""Tracked orchestration; the validated Trainer implementation is unchanged."""
import json,resource,time,shutil
from pathlib import Path
from .data import Packed,save,sha
from .training import Trainer,metrics
from .tracking import Tracker,Options
from rl_research.bc_dagger_stage1.fit import atomic_save

def run_fit(config_path,out,device='cpu',resume=None,packed=None,tracking=None):
    config_path=Path(config_path);c=json.loads(config_path.read_text());subset_path=config_path.parent/c['subset']
    if sha(subset_path)!=c['subset_sha256']:raise ValueError('subset hash')
    s=json.loads(subset_path.read_text());d=Packed(packed or c['packed'],verify=True);t=Trainer(d,c,s,device);out=Path(out);out.mkdir(parents=True,exist_ok=True);tracker=None
    try:
        shutil.copy2(config_path,out/'config.json');shutil.copy2(subset_path,out/'subset.json')
        if resume:t.restore(resume)
        elif (out/'latest.pt').exists():raise ValueError('existing run: pass --resume explicitly')
        tracker=Tracker(out,tracking or Options(),c,d.manifest['teacher_hash'],t.code_identity);tracker.total_updates=c['updates']
        if t.baseline is None:t.fit_baseline()
        best=json.loads((out/'best.json').read_text())['excess_ce'] if (out/'best.json').exists() else float('inf')
        started=time.monotonic();timings=[]
        while t.updates<c['updates']:
            m=t.step();timings.append(m);tracker.step(m)
            if t.updates%c['checkpoint_every']==0 or t.updates==c['updates']:
                dev=metrics(t,s['development_indices']);train_ids=sorted(s['episode_indices'],key=lambda i:d.episodes[i]['episode_id'])[:min(100,len(s['episode_indices']))];train=metrics(t,train_ids)
                record=dict(update=t.updates,development=dev,training_fixed_100_episode_panel=train,sample_counts=dict(t.sampler.counts),timings=timings)
                metric_file=out/f'metrics-{t.updates:06d}.json';checkpoint=out/f'checkpoint-{t.updates:06d}.pt';save(metric_file,record);atomic_save(t.state(),checkpoint);atomic_save(t.state(),out/'latest.pt');score=float(dev['policy/all']['excess_ce']);is_best=bool(score<best)
                if is_best:
                    best=score;t.export(out/'best-export.pt');save(out/'best.json',dict(update=t.updates,excess_ce=best,selection='development excess CE'))
                save(out/'progress.json',dict(updates=t.updates,seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                tracker.validation(t.updates,dev,train,t.sampler.counts,d.manifest['phases'] if 'phases' in d.manifest else ['setup','early','middle','late'],d.manifest['families']);tracker.checkpoint(t.updates,checkpoint,metric_file,is_best,score);timings=[]
                print(json.dumps(dict(update=t.updates,development_excess_ce=score)),flush=True)
        t.export(out/'last-export.pt');tracker.close(t.updates);tracker=None
    except BaseException:
        if t.updates:atomic_save(t.state(),out/'latest.pt')
        if tracker is not None:
            try:tracker.close(t.updates,'interrupted')
            except BaseException:pass
        raise
    finally:d.close()
