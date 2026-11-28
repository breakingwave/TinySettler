"""Receipt-only W&B observers for CPU play/collection.

Gameplay stays in its original process. This observer reads only small published
receipts, never shards or observations. Local immutable telemetry events remain
authoritative during outages. Delivery acknowledges SERVER history after finish;
resuming reconciles event indices before logging, preventing duplicate points.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from collections import Counter, defaultdict

import numpy as np
from rl_research.bc_production_training.data import save,sha

VERSION='cpu-receipt-telemetry-v1'
PROVENANCE_KEYS={'checkpoint_sha256','incoming_policy_hash','teacher_hash','panel_sha256',
                 'boards_sha256','source_jobs_sha256','collector_source_hash','evaluation_source_sha256',
                 'depth','contract','round','master_seed','jobs_hash','campaign_id','value_trained',
                 'protocol','version','options','actor','namespace','forbidden_seed_hash'}


def read(path):return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _append(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(value,sort_keys=True,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())


def _confidence(rows):
    boards=defaultdict(lambda:[0,0])
    for row in rows:
        boards[row['board_id']][0]+=int(row['status']=='win')
        boards[row['board_id']][1]+=1
    if not boards:return None
    values=np.asarray(list(boards.values()),dtype=np.float64)
    rng=np.random.default_rng(1717);means=[]
    for _ in range(20):
        sample=values[rng.integers(len(values),size=(250,len(values)))]
        means.extend((sample[:,:,0].sum(1)/sample[:,:,1].sum(1)).tolist())
    return np.quantile(means,[.025,.975]).tolist()


def _paired(rows,baseline):
    a={(r['board_id'],r['seat'],r['episode_seed']):r for r in rows}
    b={(r['board_id'],r['seat'],r['episode_seed']):r for r in baseline}
    common=sorted(a.keys()&b.keys());groups=defaultdict(lambda:[0,0])
    if not common:return {}
    for key in common:
        groups[key[0]][0]+=int(a[key]['status']=='win')-int(b[key]['status']=='win')
        groups[key[0]][1]+=1
    values=np.asarray(list(groups.values()),dtype=np.float64);rng=np.random.default_rng(1717);means=[]
    for _ in range(20):
        sample=values[rng.integers(len(values),size=(250,len(values)))]
        means.extend((sample[:,:,0].sum(1)/sample[:,:,1].sum(1)).tolist())
    low,high=np.quantile(means,[.025,.975])
    return {'paired/games':len(common),'paired/boards':len(groups),
            'paired/win_difference':float(values[:,0].sum()/len(common)),
            'paired/board_bootstrap95_low':float(low),'paired/board_bootstrap95_high':float(high)}


def snapshot(source,kind,scheduled_games=None,baseline_source=None):
    """Allowlisted aggregate from receipt paths; raw game shards are never opened."""
    source=Path(source)
    if kind not in ('evaluation','collection'):raise ValueError('Unknown CPU stage kind')
    identity=read(source/'identity.json') if (source/'identity.json').exists() else {}
    paths=sorted(source.glob('game-*.json') if kind=='evaluation' else source.glob('games/*/receipt.json'))
    fingerprints={str(p.relative_to(source)):sha(p) for p in paths}
    rows=[];receipts=[]
    for path in paths:
        raw=read(path)
        if kind=='evaluation':
            row=raw
        else:
            summary=raw['summary'];job=raw['job']
            status=('error' if summary.get('error') else 'truncation' if not summary['terminal']
                    else 'win' if summary['learner_win'] else 'loss')
            row=dict(summary,board_id=job['board_id'],seat=job['seat'],episode_seed=job['episode_seed'],status=status)
            receipts.append(raw)
        if row['status'] not in ('win','loss','error','truncation'):raise ValueError('Invalid receipt outcome')
        rows.append(row)
    if not rows:return None
    counts=Counter(r['status'] for r in rows);n=len(rows);wins=counts['win'];terminal=wins+counts['loss']
    metrics={'evaluation/games':n,'progress/observed_games':n,'outcome/wins':wins,
             'outcome/losses':counts['loss'],'outcome/errors':counts['error'],
             'outcome/truncations':counts['truncation'],'outcome/win_rate_attempted':wins/n,
             'outcome/terminal_rate':terminal/n,'support/boards':len({r['board_id'] for r in rows}),
             'timing/worker_seconds':sum(r.get('seconds',0.) for r in rows),
             'resource/cpu_seconds':sum(r.get('cpu_seconds',0.) for r in rows),
             'resource/worker_peak_rss_kib':max(r.get('peak_rss_kib',0) for r in rows),
             'teacher/queries':sum(r.get('teacher_queries',r.get('counts',{}).get('teacher_queries',0)) for r in rows),
             **({'teacher/queries_on_learner_turns':sum(r.get('teacher_queries_on_learner_turns',0) for r in rows)} if kind=='evaluation' else {})}
    if terminal:metrics['outcome/win_rate_terminal']=wins/terminal
    if scheduled_games is not None:
        metrics.update({'progress/scheduled_games':scheduled_games,'progress/fraction':n/scheduled_games,
                        'progress/pending_games':scheduled_games-n})
    ci=_confidence(rows)
    metrics.update({'outcome/board_bootstrap95_low':ci[0],'outcome/board_bootstrap95_high':ci[1]})
    for seat in (0,1):
        subset=[r for r in rows if r['seat']==seat]
        metrics[f'seat/{seat}/games']=len(subset)
        metrics[f'seat/{seat}/wins']=sum(r['status']=='win' for r in subset)
    queries=metrics['teacher/queries']
    incomplete=sum(r.get('counts',{}).get('teacher_incomplete',0) for r in rows)
    if kind=='evaluation':
        metrics['teacher/incomplete']=incomplete
        metrics['teacher/completion_rate']=(queries-incomplete)/queries if queries else 1.
        latencies=[x for r in rows for x in r.get('teacher_latencies',[])]
        if latencies:
            metrics['teacher/p50_seconds']=float(np.quantile(latencies,.5))
            metrics['teacher/p95_seconds']=float(np.quantile(latencies,.95))
    else:
        accepted=sum(bool(r['accepted']) for r in receipts)
        metrics.update({'collection/accepted_games':accepted,'collection/rejected_games':n-accepted,
                        'collection/acceptance_rate':accepted/n})
        for prefix,label in [('executed_learner','behavior/learner'),('executed_teacher','behavior/teacher'),
                             ('forced','behavior/forced'),('learner_label_queries','teacher/learner_label_queries'),
                             ('opponent_execution_queries','teacher/opponent_queries'),('teacher_complete','teacher/complete')]:
            metrics[label]=sum(r.get('counts',{}).get(prefix,0) for r in rows)
        metrics['teacher/completion_rate']=metrics['teacher/complete']/queries if queries else 1.
        betas={r['job']['beta'] for r in receipts}
        if len(betas)!=1:raise ValueError('Collection telemetry mixed beta coefficients')
        metrics['collection/beta']=next(iter(betas))
        for row in rows:
            for key,value in row.get('counts',{}).items():
                if key.startswith(('phase_','action_')):
                    metric='support/'+key;metrics[metric]=metrics.get(metric,0)+value
    if baseline_source is not None:
        baseline_identity=Path(baseline_source)/'identity.json'
        if baseline_identity.exists():
            baseline_contract=read(baseline_identity)
            if any(baseline_contract.get(k)!=identity.get(k) for k in ('panel_sha256','depth')):
                raise ValueError('Paired telemetry baseline panel/reference mismatch')
        baseline_paths=sorted(Path(baseline_source).glob('game-*.json'))
        metrics.update(_paired(rows,[read(p) for p in baseline_paths]))
        fingerprints.update({'baseline/'+str(p.name):sha(p) for p in baseline_paths})
    summary_path=source/'summary.json'
    if summary_path.exists():
        summary=read(summary_path)
        fingerprints['summary.json']=sha(summary_path)
        for key in ('session_seconds','invocation_seconds','workers','effective_cores','newly_executed_games'):
            value=summary.get(key)
            if isinstance(value,(int,float)):metrics['stage/'+key]=value
    provenance={k:v for k,v in identity.items() if k in PROVENANCE_KEYS}
    return dict(fingerprint=digest(fingerprints),receipt_count=n,metrics=metrics,
                provenance=provenance,source_receipt_hashes=fingerprints,
                complete=scheduled_games is not None and n==scheduled_games,
                interpretation='fixed attempted-game denominator; actor-only evaluation' if kind=='evaluation'
                else 'mixture rollout outcomes are collection diagnostics, not post-refit policy win rates')


class Journal:
    """Immutable observation events with explicit server-delivery acknowledgments."""
    def __init__(self,out,signature):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        path=self.out/'identity.json'
        expected=dict(signature,version=VERSION,id=digest(signature)[:16])
        if path.exists() and read(path)!=expected:raise ValueError('CPU telemetry resume identity differs')
        if not path.exists():save(path,expected)
        self.identity=expected
    def events(self):return [read(p) for p in sorted((self.out/'events').glob('*.json'))]
    def observe(self,value):
        if value is None:return None
        events=self.events()
        if events and events[-1]['snapshot']['provenance']!=value['provenance']:
            raise ValueError('CPU source provenance changed during telemetry run')
        if events and events[-1]['snapshot']['fingerprint']==value['fingerprint']:return events[-1]
        event=dict(index=len(events)+1,snapshot=value,observed_epoch=time.time())
        path=self.out/'events'/f'{event["index"]:08d}.json';save(path,event)
        return event
    def acknowledged(self):
        path=self.out/'server-ack.json'
        return set(read(path)['indices']) if path.exists() else set()
    def acknowledge(self,indices):
        known={e['index'] for e in self.events()}
        if not set(indices)<=known:raise ValueError('Cannot acknowledge unknown telemetry event')
        save(self.out/'server-ack.json',dict(indices=sorted(indices),verified_epoch=time.time(),
             guarantee='confirmed in W&B server history, not merely enqueued'))


class WandbSink:
    """Small resumed batches; each batch is closed and server-confirmed."""
    def __init__(self,journal,mode='online'):
        if mode not in ('online','offline'):raise ValueError('Requested tracking cannot be silently disabled')
        self.journal=journal;self.mode=mode
    def _remote_indices(self,wandb,identity):
        path=f"{identity['entity']}/{identity['project']}/{identity['id']}"
        try:
            remote=wandb.Api(timeout=30).run(path)
        except Exception as exc:
            if 'could not find' in str(exc).lower() or 'not found' in str(exc).lower():
                if self.journal.acknowledged():raise RuntimeError('Previously acknowledged W&B run is missing') from exc
                return set()
            raise
        return {int(r['telemetry/event_index']) for r in remote.scan_history(keys=['telemetry/event_index'],use_cache=False)}
    def deliver(self):
        root=self.journal.out/'.wandb';root.mkdir(exist_ok=True)
        (root/'cache').mkdir(exist_ok=True);(root/'data').mkdir(exist_ok=True)
        os.environ['WANDB_CACHE_DIR']=str(root/'cache');os.environ['WANDB_DATA_DIR']=str(root/'data')
        import wandb
        identity=self.journal.identity;events=self.journal.events()
        if self.mode=='online' and not wandb.login(prompt=False,verify=True,timeout=20):
            raise RuntimeError('Existing W&B authentication unavailable; telemetry remains pending')
        if not events:return dict(delivered=0,pending=0)
        acknowledged=self.journal.acknowledged()
        remote=self._remote_indices(wandb,identity) if self.mode=='online' else set()
        acknowledged|=remote
        if self.mode=='online':self.journal.acknowledge(acknowledged)
        pending=[e for e in events if e['index'] not in acknowledged]
        if not pending:return dict(delivered=0,pending=0)
        root=self.journal.out/'.wandb';root.mkdir(exist_ok=True)
        os.environ['WANDB_CACHE_DIR']=str(root/'cache');os.environ['WANDB_DATA_DIR']=str(root/'data')
        run=wandb.init(project=identity['project'],entity=identity['entity'],group=identity['group'],
            id=identity['id'],name=identity['name'],job_type='cpu-'+identity['kind'],
            mode=self.mode,resume='allow' if self.mode=='online' else None,reinit='create_new',
            dir=str(root),config={'observer_version':VERSION,'source':identity['source'],'kind':identity['kind'],
                                     **pending[-1]['snapshot']['provenance']},
            settings=wandb.Settings(save_code=False,disable_git=True))
        try:
            run.define_metric('evaluation/games')
            run.define_metric('*',step_metric='evaluation/games')
            for event in pending:
                data=dict(event['snapshot']['metrics'],**{'telemetry/event_index':event['index'],
                          'telemetry/event_digest':digest(event),'telemetry/observed_epoch':event['observed_epoch']})
                run.log(data,step=event['index'])
            run.summary['cpu_stage_status']='complete' if pending[-1]['snapshot']['complete'] else 'running'
            run.summary['interpretation']=pending[-1]['snapshot']['interpretation']
            url=run.url if self.mode=='online' else None
            run.finish();run=None
        finally:
            if run is not None:run.finish(exit_code=1)
        if self.mode=='offline':
            save(self.journal.out/'offline-pending.json',dict(indices=[e['index'] for e in pending],
                 reason='offline segments require explicit wandb sync; not claimed server durable'))
            return dict(delivered=0,pending=len(pending),url=None,offline=True)
        wanted={e['index'] for e in events}
        for attempt in range(6):
            received=self._remote_indices(wandb,identity)
            acknowledged|=received
            self.journal.acknowledge(acknowledged)
            if wanted<=acknowledged:
                return dict(delivered=len(pending),pending=0,url=url)
            time.sleep(min(2**attempt,8))
        raise RuntimeError('W&B metrics not yet confirmed server-side; local journal retained for retry')


def monitor(source,out,kind,name,group,*,entity,project='tinysettler-bc',scheduled_games=None,
            poll_seconds=15.,stop_file=None,once=False,finish_when_complete=True,
            max_seconds=None,baseline_source=None,mode='online',sink_factory=None):
    if poll_seconds<=0:raise ValueError('Positive polling interval required')
    source,out=Path(source).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    signature=dict(source=str(source),kind=kind,name=name,group=group,entity=entity,project=project,
                   scheduled_games=scheduled_games,baseline_source=str(Path(baseline_source).resolve()) if baseline_source else None)
    with (out/'monitor.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        journal=Journal(out,signature);sink=(sink_factory or (lambda j:WandbSink(j,mode)))(journal)
        start=time.monotonic();failures=0;last_delivery=None
        while True:
            value=snapshot(source,kind,scheduled_games,baseline_source)
            journal.observe(value)
            should_stop=once or (stop_file is not None and Path(stop_file).exists()) or (
                value is not None and value['complete'] and finish_when_complete) or (
                max_seconds is not None and time.monotonic()-start>=max_seconds)
            try:
                last_delivery=sink.deliver();failures=0
                status=dict(state='synced' if last_delivery['pending']==0 else 'pending',
                            identity=journal.identity,receipt_count=value['receipt_count'] if value else 0,
                            delivery=last_delivery,observed_events=len(journal.events()),last_poll_epoch=time.time())
                save(out/'status.json',status)
            except Exception as exc:
                failures+=1;status=dict(state='pending',identity=journal.identity,error=f'{type(exc).__name__}: {exc}',
                     consecutive_failures=failures,observed_events=len(journal.events()),last_poll_epoch=time.time())
                save(out/'status.json',status);_append(out/'errors.jsonl',status)
                if should_stop:raise RuntimeError('CPU gameplay receipts preserved; W&B telemetry pending; rerun monitor --once') from exc
            if should_stop:return status
            time.sleep(poll_seconds)


def _monitor_entry(options):
    try:monitor(**options)
    except BaseException as exc:
        out=Path(options['out']);save(out/'process-error.json',dict(error=f'{type(exc).__name__}: {exc}',epoch=time.time()))
        raise


def run_monitored(operation,*,source,out,kind,name,group,entity,project='tinysettler-bc',
                  scheduled_games=None,poll_seconds=15.,baseline_source=None):
    """Run gameplay unchanged in parent while an independent process observes it.

    If final sync fails, gameplay is NOT rerun; source receipts and local metrics
    stay intact for standalone ``monitor --once`` recovery.
    """
    out=Path(out);out.mkdir(parents=True,exist_ok=True);stop=out/'observer-stop.json'
    if stop.exists():stop.unlink()
    process=mp.get_context('spawn').Process(target=_monitor_entry,args=(dict(source=str(source),out=str(out),
        kind=kind,name=name,group=group,entity=entity,project=project,scheduled_games=scheduled_games,
        poll_seconds=poll_seconds,stop_file=str(stop),finish_when_complete=False,baseline_source=baseline_source),))
    process.start();error=None
    try:result=operation()
    except BaseException as exc:error=exc
    finally:
        save(stop,dict(stopped_epoch=time.time()));process.join(150)
        if process.is_alive():process.terminate();process.join(5)
    status_path=out/'status.json'
    if error is not None:raise error
    if process.exitcode!=0 or not status_path.exists() or read(status_path)['state']!='synced':
        raise RuntimeError('CPU operation completed; W&B final telemetry pending. Resume monitor --once, not gameplay')
    return result


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('command',choices=['monitor'])
    for key in ('source','out','kind','name','group','entity'):parser.add_argument('--'+key,required=True)
    parser.add_argument('--project',default='tinysettler-bc')
    parser.add_argument('--scheduled-games',type=int)
    parser.add_argument('--poll-seconds',type=float,default=15)
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--baseline-source')
    args=vars(parser.parse_args());args.pop('command');print(json.dumps(monitor(**args),sort_keys=True))


if __name__=='__main__':main()
