"""Prepare an unstarted, independently seeded, data-volume-matched comparison.

Preparation allocates nothing. The primary campaign and its original full-plan
followups remain immutable; callers must choose new report, bulk and frozen
future-source paths. Launch commands verify that source before executing.
"""
import argparse,json,shlex,shutil,sys,time
from pathlib import Path
from rl_research.bc_production_training.data import save,sha
from rl_research.bc_dagger_stage1.core import stable_seed
from .cpu_stages import fit_artifacts,read


def _matched_scope(first_report,c):
    marker_path=first_report/'round-2-current-data-stop.json'
    if not marker_path.exists():return 1000,None
    marker=read(marker_path);cap=marker.get('accepted_games')
    jobs_path=Path(c['bulk'])/'rounds/round-2/jobs.jsonl'
    if marker.get('version')!='user-current-data-stop-v1' or marker.get('round')!=2 or marker.get('scheduled_games')!=1000 or type(cap) is not int or not 1<=cap<=1000 or marker.get('observed_games')!=cap:
        raise ValueError('Matched prefix needs the clean frozen accepted primary prefix')
    if sha(jobs_path)!=marker['jobs_sha256']:raise ValueError('Primary full planned round-two schedule changed')
    jobs=[json.loads(line) for line in jobs_path.read_text().splitlines() if line.strip()]
    ids=[j['episode_id'] for j in jobs[:cap]]
    if len(jobs)!=1000 or [j['board_id'] for j in jobs[:cap]]!=list(range(cap)) or marker.get('accepted_job_ids')!=ids or marker.get('observed_job_ids')!=ids:
        raise ValueError('Primary current data are not the exact fixed board prefix')
    scope=dict(protocol='matched-fixed-prefix-v1',source_campaign=c['id'],source_stop_marker_path=str(marker_path),
        source_stop_marker_sha256=sha(marker_path),source_round2_jobs_path=str(jobs_path.resolve()),
        round1_games=1000,round2_games=cap,board_prefix_ids=list(range(cap)),declared_before_collection=True)
    return cap,scope


def _source_inventory(first_report,c):
    primary_bulk=Path(c['bulk']);panels=[first_report/'configs/play-panel.json',first_report/'panels/dagger-development.json']
    jobs=[primary_bulk/'rounds'/f'round-{r}'/'jobs.jsonl' for r in (1,2)]
    logs=[primary_bulk/'evaluations'];collections=[primary_bulk/'rounds'/f'round-{r}'/'collection' for r in (1,2)]
    for path in [*panels,*jobs,*logs,*collections]:
        if not path.exists():raise ValueError('Missing declared primary seed exclusion: '+str(path))
    files={str(path.resolve()):sha(path) for path in [*panels,*jobs,first_report/'campaign.json',first_report/'parent.json']}
    for root in [*logs,*collections]:
        for path in sorted(root.rglob('*')):
            if path.is_file() and path.suffix in ('.json','.jsonl'):files[str(path.resolve())]=sha(path)
    return dict(panels=list(map(str,panels)),jobs=list(map(str,jobs)),evaluation_logs=list(map(str,logs)),
                collection_roots=list(map(str,collections)),files=files,
                policy='Exclude full primary planned jobs, both panels and every actual query/collection receipt; no source seed is reused.')


def _future_source(source_root):
    if source_root is None:raise ValueError('Pass a new frozen future source_root; active primary source must not be reused')
    root=Path(source_root).resolve();own=Path(__file__).resolve().parent
    required=['cpu_stages.py','replication.py','evaluation.py','campaign.py','collection.py','recovery.py','data.py','continuation.py','refit.py']
    files={}
    for name in required:
        path=root/'rl_research/bc_campaign'/name
        if not path.is_file():raise ValueError('Incomplete frozen future source: '+str(path))
        if name in ('cpu_stages.py','replication.py','evaluation.py') and sha(path)!=sha(own/name):
            raise ValueError('Frozen future source does not include the declared matched-prefix implementation')
        files[str(path)]=sha(path)
    for package in ('bc_campaign','bc_production_training','bc_dagger_stage1'):
        for path in sorted((root/'rl_research'/package).rglob('*.py')):files[str(path)]=sha(path)
    return dict(root=str(root),files=files,immutable_at_preparation=True,verified_before_launch=True)


def prepare(first_report,out,bulk,max_gpu_minutes=120,max_compute_units=3,source_root=None):
    first_report=Path(first_report).resolve();out=Path(out).resolve();bulk=Path(bulk).resolve()
    c=read(first_report/'campaign.json');parent=read(first_report/'parent.json')
    ready=read(first_report/'READY.json') if (first_report/'READY.json').exists() else {}
    if not (ready.get('requested_campaign_complete') or ready.get('campaign_complete')):
        raise ValueError('Finish the primary requested comparison before freezing its independent replication')
    arm='bc-9k-repeat' if parent['arm']=='bc-9k' else 'bc-9k'
    if out.exists() or bulk.exists():raise ValueError('Replication preparation requires fresh report and bulk paths')
    if out.name==c['id']:raise ValueError('Replication requires a fresh campaign ID/namespace')
    if max_gpu_minutes<=0 or max_compute_units<=0:raise ValueError('Explicit positive independent future budget required')
    source=_future_source(source_root)
    if Path(source['root']) in {(Path(c['bulk'])/f'source-campaign-v{v}').resolve() for v in range(1,5)}:
        raise ValueError('Choose a new future snapshot; active primary source is immutable')
    selected=fit_artifacts(Path(c['bulk'])/'fits'/arm,20000)
    if selected is None:raise ValueError('Other full-data joint seed is not durably complete')
    cap,scope=_matched_scope(first_report,c);exclusions=_source_inventory(first_report,c)
    if scope:exclusions['files'][scope['source_stop_marker_path']]=scope['source_stop_marker_sha256']
    out.mkdir(parents=True);bulk.mkdir(parents=True)
    shutil.copytree(first_report/'configs',out/'configs',ignore=shutil.ignore_patterns('dagger-round-*'))
    identity=out.name;seed=29 if arm=='bc-9k-repeat' else 17
    new=dict(c,id=identity,group=identity,report=str(out),bulk=str(bulk),created_epoch=time.time(),sampler_seed=seed,
        collection_seed=stable_seed(seed,identity,'independent-replication','collection'),
        development_seed=stable_seed(seed,identity,'independent-replication','development'),
        max_gpu_seconds=max_gpu_minutes*60,max_compute_units=max_compute_units,replication_of=c['id'],replication_parent_arm=arm,
        reused_bc_fits=str(Path(c['bulk'])/'fits'),reused_bc_screen=str(Path(c['bulk'])/'evaluations/bc'),
        round2_scheduled_games=cap,replication_collection_scope=scope,replication_seed_exclusions=exclusions,
        replication_scope=dict(kind='matched_replication_fixed_prefix' if scope else 'full_schedule_independent_replication',
            declared_before_collection=True,source_campaign=c['id'],source_report=str(first_report),
            primary_round2_original_target=1000,future_round2_fixed_attempts=cap,independent_seed=seed,observed_games=0),
        collection_namespaces=[f'greedy-dagger-campaign-v1:{identity}:round-{r}' for r in (1,2)],
        development_namespace=identity+'-dagger-development-play-v1',outside_primary_budget=True,future_source_root=source['root'])
    save(out/'campaign.json',new);save(out/'future-source.json',source)
    save(out/'parent.json',dict(arm=arm,**selected,selection_rule='opposite existing full-data joint seed, fixed for replication'))
    save(out/'bc-screen.json',dict(state='complete',reused_screen=str(first_report/'bc-screen.json'),replication_parent=arm,replication=True))
    save(out/'prepared-unstarted.json',dict(prepared=True,allocated=False,collection_started=False,fit_started=False,evaluation_started=False,
        observed_games=0,accepted_games=0,replication_seed=seed,source_campaign=c['id'],source_stop_marker_sha256=scope['source_stop_marker_sha256'] if scope else None,
        rounds=[dict(round=1,scheduled_games=1000,observed_games=0),dict(round=2,scheduled_games=cap,observed_games=0)],
        attempt_policy='Run each declared job once; reject invalid data without replacement, accepted quotas or seed sweeps.'))
    quote=shlex.quote;python=quote(sys.executable);root=source['root'];env='env PYTHONPATH='+quote(root+'/pinned-engine:'+root)
    code="import json,pathlib,hashlib; d=json.load(open("+repr(str(out/'future-source.json'))+")); assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h for p,h in d['files'].items()), 'Frozen future source changed'"
    command=f'cd {quote(root)} && {env} {python} -c {quote(code)} && {env} {python} -m rl_research.bc_campaign.campaign run --dagger-only --report {quote(str(out))}'
    save(out/'launch.json',dict(command=command,executed=False,frozen_future_source=source,
        declared_targets=dict(round1=1000,round2=cap),observed_games=0,
        new_budget=dict(gpu_seconds=new['max_gpu_seconds'],compute_units=new['max_compute_units'],outside_primary_budget=True)))
    return dict(report=str(out),command=command,executed=False,round2_scheduled_games=cap,observed_games=0,source_stop_marker_sha256=scope['source_stop_marker_sha256'] if scope else None)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--first-report',required=True);p.add_argument('--out',required=True);p.add_argument('--bulk',required=True)
    p.add_argument('--source-root',required=True);p.add_argument('--max-gpu-minutes',type=int,default=120);p.add_argument('--max-compute-units',type=float,default=3)
    print(json.dumps(prepare(**vars(p.parse_args()))))
