"""Explicit, resumable readiness stages; production requires a separate mode."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('command',choices=['boards','validate','teacher-benchmark','collect-pilot','cost-probe','fit-smoke','dagger-smoke','report','preflight','collect'])
    p.add_argument('--config',required=True);p.add_argument('--out',required=True)
    p.add_argument('--dataset',help='explicit BC shard directory for fitting/DAgger')
    p.add_argument('--checkpoint',help='explicit BC checkpoint for DAgger')
    p.add_argument('--mode',choices=['pilot','production'],default='pilot')
    p.add_argument('--games',type=int,default=10000)
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if cfg.get('workers',1)!=1:raise ValueError('This bounded runner supports one simulation worker; multi-worker capacity remains unvalidated')
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
    import torch
    torch.set_num_threads(1)
    from .core import generate_boards,CONTRACT,SCHEMA_HASH,FEATURE_NAMES,DIV,RESOURCE_ORDER,TABLE,ACTION_HASH
    from .collection import atomic_json,collect,aggregate,digest
    from .teacher import TEACHER_HASH,CONFIG
    seed=cfg['master_seed']
    atomic_json(out/'schema.json',dict(contract=CONTRACT,features=[dict(index=i,name=n,divisor=float(d)) for i,(n,d) in enumerate(zip(FEATURE_NAMES,DIV))]+[dict(index=879+i,name='opponent_'+r,divisor=19) for i,r in enumerate(RESOURCE_ORDER)]))
    atomic_json(out/'actions.json',dict(sha256=ACTION_HASH,actions=[dict(id=i,kind=str(k.value),value=str(v)) for i,(k,v) in enumerate(TABLE)]))
    atomic_json(out/'teacher.json',dict(sha256=TEACHER_HASH,config=CONFIG))
    atomic_json(out/'seed-manifest.json',dict(master_seed=seed,derivation='SHA256 compact JSON list; first60bits',episode_fields=['stage','board_id','episode_index','seat','stream'],streams=['map','gameplay','policy','mixture','planning'],production_stage='production-bc',pilot_stages=['benchmark','bc','dagger-1','dagger-2'],note='Same1000layouts; independent episode/planning/policy streams. Formal scratch run must choose fresh episode namespace.'))
    config_path=out/'run-config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=cfg:raise ValueError('run config differs; choose a new output directory')
    atomic_json(config_path,cfg)
    def boards():
        path=out/'boards.json'
        if not path.exists():atomic_json(path,generate_boards(master_seed=seed))
        b=json.loads(path.read_text())
        if len(b['boards'])!=1000 or len({x['sha256'] for x in b['boards']})!=1000:raise ValueError('1000 distinct layouts required')
        return b['boards']
    def remaining():
        ledger=json.loads((out/'empirical-ledger.json').read_text()) if (out/'empirical-ledger.json').exists() else []
        return max(0,min(7200,cfg['empirical_wall_seconds'])-sum(r['seconds'] if r.get('status')!='running' else min(r['allocated'],max(0,time.time()-r['started'])) for r in ledger))
    def run_collect(stage,bs,games,budget,**kw):
        marker=out/(stage+'-done.json')
        if marker.exists():return json.loads(marker.read_text())
        allocation=min(remaining(),budget)
        if allocation<=0:raise RuntimeError('cumulative empirical wall budget exhausted')
        tick=time.monotonic()
        ledger=json.loads((out/'empirical-ledger.json').read_text()) if (out/'empirical-ledger.json').exists() else []
        entry=dict(stage=stage,seconds=0,allocated=allocation,workers=1,status='running',started=time.time());ledger.append(entry);atomic_json(out/'empirical-ledger.json',ledger)
        try:
            r=collect(bs,out/stage,games=games,master_seed=seed,stage=stage,max_total_seconds=allocation,teacher_deadline=cfg['teacher_deadline'],max_actions=cfg['max_actions'],max_turns=cfg['max_turns'],**kw)
        finally:
            entry.update(seconds=time.monotonic()-tick,status='finished');atomic_json(out/'empirical-ledger.json',ledger)
        atomic_json(marker,r);return r
    def validate():
        from .inspection import capture
        if not (out/'inspection.json').exists():capture(out)
        r=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(Path(__file__).parent/'tests'),'-t','.', '-v'],capture_output=True,text=True)
        (out/'tests.txt').write_text(r.stdout+r.stderr)
        atomic_json(out/'validation.json',dict(passed=r.returncode==0,returncode=r.returncode,contract=CONTRACT,teacher_hash=TEACHER_HASH))
        if r.returncode:raise RuntimeError('correctness tests failed; see tests.txt')
    def fit(dataset):
        from .fit import fit_smoke,recovery_check
        shards=sorted(Path(dataset).glob('episodes/*.json.gz'))
        if not shards:raise ValueError('no episode shards in explicit dataset path')
        rows,manifest=aggregate(shards,out/'bc-manifest.json')
        if manifest['teacher_hash']!=TEACHER_HASH:raise ValueError('BC dataset teacher differs from current frozen teacher')
        # Preserve episode split; fixed recorded subset. BCE uses only terminal games.
        subset_path=out/'fit-subset.json'
        if subset_path.exists():
            ids=json.loads(subset_path.read_text())['events'];by_id={r['event_id']:r for r in rows};rows=[by_id[i] for i in ids]
        else:
            rows=[r for r in rows if r['split']=='train' and r['target'] is not None][:cfg['fit_subset']]
        atomic_json(out/'fit-subset.json',dict(events=[r['event_id'] for r in rows],dataset_manifest_sha256=digest(out/'bc-manifest.json')))
        metrics=fit_smoke(rows,out/'fit',updates=cfg['fit_updates'],batch_size=cfg['fit_batch_size'],seed=seed,lr=cfg['lr'])
        atomic_json(out/'recovery.json',recovery_check(rows,out/'recovery',seed=seed))
        return metrics
    def dagger(dataset,checkpoint):
        from .collection import dagger_smoke
        marker=out/'dagger-done.json'
        if marker.exists():return
        budget=min(remaining(),cfg['dagger_seconds'])
        tick=time.monotonic()
        ledger=json.loads((out/'empirical-ledger.json').read_text()) if (out/'empirical-ledger.json').exists() else []
        entry=dict(stage='dagger',seconds=0,allocated=budget,workers=1,status='running',started=time.time());ledger.append(entry);atomic_json(out/'empirical-ledger.json',ledger)
        try:
            trace=dagger_smoke(boards()[130:150],sorted(Path(dataset).glob('episodes/*.json.gz')),checkpoint,out/'dagger',games_per_round=cfg['dagger_games_per_round'],master_seed=seed,fit_updates=cfg['fit_updates'],fit_batch_size=cfg['fit_batch_size'],fit_lr=cfg['lr'],fit_reserve_seconds=cfg.get('fit_reserve_seconds',60),max_total_seconds=budget,teacher_deadline=cfg['teacher_deadline'],max_actions=cfg['max_actions'],max_turns=cfg['max_turns'])
        finally:
            entry.update(seconds=time.monotonic()-tick,status='finished');atomic_json(out/'empirical-ledger.json',ledger)
        atomic_json(marker,trace)
    if a.command=='boards':boards()
    elif a.command=='validate':validate()
    elif a.command=='teacher-benchmark':run_collect('benchmark',boards()[:100],cfg['benchmark_games'],cfg['benchmark_seconds'],mode='benchmark')
    elif a.command=='cost-probe':run_collect('cost-probe',boards()[500:502],cfg.get('cost_probe_games',4),cfg.get('cost_probe_seconds',180),mode='bc')
    elif a.command=='collect-pilot':run_collect('bc',boards()[100:130],cfg['bc_games'],cfg['bc_seconds'],mode='bc')
    elif a.command=='fit-smoke':
        if not a.dataset:p.error('--dataset required')
        fit(a.dataset)
    elif a.command=='dagger-smoke':
        if not a.dataset or not a.checkpoint:p.error('--dataset and --checkpoint required')
        dagger(a.dataset,a.checkpoint)
    elif a.command=='report':
        from .report import report
        report(out,cfg)
    elif a.command=='preflight':
        boards();validate()
        run_collect('cost-probe',boards()[500:502],cfg.get('cost_probe_games',4),cfg.get('cost_probe_seconds',180),mode='bc')
        run_collect('benchmark',boards()[:100],cfg['benchmark_games'],cfg['benchmark_seconds'],mode='benchmark')
        run_collect('bc',boards()[100:130],cfg['bc_games'],cfg['bc_seconds'],mode='bc')
        if not (out/'recovery.json').exists():fit(out/'bc')
        dagger(out/'bc',out/'fit/checkpoint.pt')
        from .report import report
        report(out,cfg)
    elif a.command=='collect':
        if a.mode!='production':p.error('production collection requires --mode production')
        if a.games!=10000:p.error('first production interface is exactly 10000 BC games')
        collect(boards(),out/'production-bc',games=a.games,master_seed=seed,stage='production-bc',mode='bc',teacher_deadline=cfg['teacher_deadline'],max_actions=cfg['max_actions'],max_turns=cfg['max_turns'])
    atomic_json(out/'provenance.json',dict(contract=CONTRACT,teacher_hash=TEACHER_HASH,config=cfg,source_hashes={str(x):digest(x) for x in Path(__file__).parent.glob('*.py')}))

if __name__=='__main__':main()
