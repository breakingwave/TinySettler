"""Explicit CPU scientific stages for the frozen campaign; no GPU allocation.

Raw games live under campaign.bulk. Report files contain configuration, hashes,
selection receipts and compact summaries. Every operation resumes its fixed game
identities; a changed checkpoint or dataset is an error, never a silent restart.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import time
import torch
from rl_research.bc_production_training.data import save,sha
from . import collection,evaluation,recovery
from .data import pack_delta,create_composite,Composite,training_subset

ARMS=('bc-1k','bc-3k','bc-9k','bc-9k-repeat','bc-9k-policy-only')


def read(path):return json.loads(Path(path).read_text())


def append(report,**event):
    collection.append(Path(report)/'cpu-stages.jsonl',dict(epoch=time.time(),**event))


def freeze(path,value):
    path=Path(path)
    if path.exists():
        if read(path)!=value:raise ValueError('Immutable CPU specification differs: '+str(path))
    else:save(path,value)
    return value


def context(report):
    report=Path(report).resolve();c=read(report/'campaign.json')
    if int(c.get('workers',1))!=1:raise ValueError('This campaign freezes one CPU worker under the VPS quota')
    return report,c,Path(c['bulk']),Path(c['dataset'])


def no_owned_gpu(report):
    path=Path(report)/'allocations.jsonl'
    events=[json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    open_sessions={e['session'] for e in events if e['event']=='allocated'}-{e['session'] for e in events if e['event']=='stopped'}
    if open_sessions:raise RuntimeError('Root supervisor must stop owned GPU before long CPU stage: '+','.join(sorted(open_sessions)))


def monitored(report,c,source,kind,name,operation,scheduled_games):
    # Requested online tracking is mandatory. The observer never receives raw x.
    from .telemetry import run_monitored
    return run_monitored(operation,source=source,out=Path(report)/'cpu-tracking'/name,
        kind=kind,name=name,group=c['group'],entity=c.get('entity'),
        project=c.get('project','tinysettler-bc'),scheduled_games=scheduled_games)


def fit_artifacts(folder,updates):
    """Only a complete, independently mirrored recovery set is playable."""
    folder=Path(folder)
    if not all((folder/n).exists() for n in ('progress.json','recovery-verified.json','best.json','best-export.pt','latest.pt')):
        return None
    progress=read(folder/'progress.json');receipt=read(folder/'recovery-verified.json');selection=read(folder/'best.json')
    if progress['updates']!=updates or receipt['update']!=updates:return None
    selected=folder/(selection.get('checkpoint') or receipt.get('selected_checkpoint_filename',f"checkpoint-{receipt['selected_update']:06d}.pt"))
    if not selected.exists():raise ValueError('Selected full optimizer checkpoint missing')
    export=folder/'best-export.pt'
    for path,key in ((export,'best-export.pt'),(selected,'best-checkpoint.pt'),(folder/'latest.pt','checkpoint.pt')):
        expected=receipt['files'].get(key)
        if expected is None or sha(path)!=expected['sha256']:raise ValueError('Verified fit artifact changed: '+str(path))
    if not math.isfinite(float(selection['excess_ce'])):raise ValueError('Nonfinite selected development score')
    return dict(directory=str(folder.resolve()),checkpoint=str(selected.resolve()),checkpoint_sha256=sha(selected),
        export=str(export.resolve()),export_sha256=sha(export),latest=str((folder/'latest.pt').resolve()),
        latest_sha256=sha(folder/'latest.pt'),selection=str((folder/'best.json').resolve()),
        selection_sha256=sha(folder/'best.json'),excess_ce=selection['excess_ce'],
        selected_update=selection.get('total_updates',selection['update']),
        local_updates=updates,wandb_run=read(folder/'wandb-run.json') if (folder/'wandb-run.json').exists() else None)


def _evaluate(report,c,checkpoint,panel,dataset,out,depth,name):
    cached=recovery.validate_completed_panel(checkpoint,panel,dataset,out,depth=depth)
    if cached is not None:
        if recovery.telemetry_synced(report,c,out,name,cached):return cached
        return monitored(report,c,out,'evaluation',name,lambda:cached,256)
    return monitored(report,c,out,'evaluation',name,
        lambda:evaluation.evaluate(checkpoint,panel,dataset,out,depth=depth,workers=1),256)


def screen_ready(report,*,wait=True,poll_seconds=30,on_wait=None):
    """Pipeline each durably completed arm while other BC fits are running."""
    report,c,bulk,dataset=context(report);out=bulk/'evaluations'/'bc';panel=report/'configs/play-panel.json'
    schedule=read(report/'configs/ablation.json') if (report/'configs/ablation.json').exists() else None
    if schedule is not None and (len(schedule['fits'])!=5 or set(schedule['fits'])!=set(ARMS)):
        raise ValueError('Frozen five-arm schedule differs')
    summaries={};metadata={}
    with collection.lock(report/'cpu-stage.lock'):
        if (report/'bc-screen.json').exists() and read(report/'bc-screen.json').get('state')=='complete':
            try:return recovery.verify_completed_bc_screen(report)
            except recovery.TelemetryPending:
                saved=recovery.verify_completed_bc_screen(report,require_synced=False)
                for arm in ARMS:
                    _evaluate(report,c,bulk/'fits'/arm/'best-export.pt',panel,dataset,out/arm/'depth-2',2,'screen-'+arm+'-depth-2')
                for arm in saved['depth_one_shortlist']:
                    _evaluate(report,c,bulk/'fits'/arm/'best-export.pt',panel,dataset,out/arm/'depth-1',1,'screen-'+arm+'-depth-1')
                return recovery.verify_completed_bc_screen(report)
        while len(summaries)<5:
            pending=[]
            for arm in ARMS:
                if arm in summaries:continue
                artifacts=fit_artifacts(bulk/'fits'/arm,20000)
                if artifacts is None:pending.append(arm);continue
                append(report,stage='bc-screen',event='arm_ready',arm=arm,checkpoint_sha256=artifacts['export_sha256'])
                summary=_evaluate(report,c,artifacts['export'],panel,dataset,out/arm/'depth-2',2,'screen-'+arm+'-depth-2')
                if summary['attempted_games']!=256 or summary['pending_games']:raise RuntimeError('Incomplete fixed BC screen: '+arm)
                summaries[arm]=summary;metadata[arm]=artifacts
            save(report/'bc-screen-progress.json',dict(completed=list(summaries),pending=pending,
                target_games=256,teacher_depth=2,state='complete' if len(summaries)==5 else 'waiting_for_durable_fits'))
            if len(summaries)==5:break
            if not wait or (report/'STOP-CPU').exists():return dict(state='waiting',completed=list(summaries),pending=pending)
            if on_wait is not None:on_wait()
            time.sleep(min(60,poll_seconds))
        order=evaluation.rank_arms(summaries,metadata,ARMS);shortlist=order[:2]
        for arm in shortlist:
            summary=_evaluate(report,c,metadata[arm]['export'],panel,dataset,out/arm/'depth-1',1,'screen-'+arm+'-depth-1')
            if summary['attempted_games']!=256 or summary['pending_games']:raise RuntimeError('Incomplete depth-one shortlist screen')
        parent=evaluation.rank_arms(summaries,metadata,('bc-9k','bc-9k-repeat'))[0]
        parent_receipt=dict(arm=parent,**metadata[parent],selection_rule=c['parent_selection'],screen_panel_sha256=sha(panel))
        freeze(report/'parent.json',parent_receipt)
        receipt=dict(state='complete',parent=parent_receipt,depth_one_shortlist=shortlist,
            ranking=order,panel_sha256=sha(panel),depth_two={a:{k:v for k,v in summaries[a].items() if k!='results'} for a in ARMS},
            paired_to_bc9k={a:evaluation.paired_difference(summaries[a]['results'],summaries['bc-9k']['results']) for a in ARMS},
            interpretation='Development screening; reference superiority remains unestablished; actor-only play does not validate learned-value planning')
        save(report/'bc-screen.json',receipt);append(report,stage='bc-screen',event='completed',parent=parent)
        return receipt


def _prepared_valid(path):
    receipt=read(path)
    for name,expected in receipt['files'].items():
        if sha(name)!=expected:raise ValueError('Prepared round input/artifact changed: '+name)
    return receipt


def declared_round_games(c,round_index,*,current_data_stop=None):
    """Future fixed-attempt replication cap; primary defaults remain 1000."""
    count=c.get('round2_scheduled_games',1000) if round_index==2 else 1000
    if type(count) is not int or not 1<=count<=1000:raise ValueError('Declared round game count must be an integer in1..1000')
    if current_data_stop is not None and count!=1000:raise ValueError('Primary user-stop scope retains its original 1000 scheduled jobs')
    if count<1000:
        scope=c.get('replication_collection_scope',{})
        if scope.get('protocol')!='matched-fixed-prefix-v1' or not scope.get('declared_before_collection') or scope.get('round1_games')!=1000 or scope.get('round2_games')!=count or scope.get('board_prefix_ids')!=list(range(count)):
            raise ValueError('Capped replication needs explicit predeclared fixed-prefix provenance')
        marker_path=Path(scope['source_stop_marker_path'])
        if sha(marker_path)!=scope['source_stop_marker_sha256']:raise ValueError('Primary stopped-data provenance changed')
        marker=read(marker_path)
        if marker.get('version')!='user-current-data-stop-v1' or marker.get('scheduled_games')!=1000 or marker.get('round')!=2 or marker.get('accepted_games')!=count or marker.get('observed_games')!=count:
            raise ValueError('Fixed-prefix cap does not match clean accepted primary data')
        jobs_path=Path(scope['source_round2_jobs_path'])
        if sha(jobs_path)!=marker['jobs_sha256']:raise ValueError('Primary full round-two job schedule changed')
        jobs=[json.loads(line) for line in jobs_path.read_text().splitlines() if line.strip()]
        if len(jobs)!=1000 or [j['board_id'] for j in jobs[:count]]!=list(range(count)) or marker['accepted_job_ids']!=[j['episode_id'] for j in jobs[:count]]:
            raise ValueError('Primary data are not the declared fixed board prefix')
    return count


def replication_seed_exclusions(c):
    spec=c.get('replication_seed_exclusions',{})
    if not spec:return dict(panels=[],jobs=[],evaluation_logs=[],collection_roots=[])
    for path,expected in spec.get('files',{}).items():
        if sha(path)!=expected:raise ValueError('Frozen primary replication exclusion changed: '+path)
    return {name:[Path(p) for p in spec.get(name,[])] for name in ('panels','jobs','evaluation_logs','collection_roots')}


def prepare_dagger_round(report,round_index,*,current_data_stop=None):
    with collection.lock(Path(report)/'cpu-stage.lock'):
        return _prepare_dagger_round(report,round_index,current_data_stop=current_data_stop)


def _prepare_dagger_round(report,round_index,*,current_data_stop=None):
    """Collect the fixed schedule, admit terminal data, and freeze CPU→GPU recipes."""
    if round_index not in (1,2):raise ValueError('Only two authorized DAgger rounds')
    report,c,bulk,dataset=context(report);no_owned_gpu(report)
    scheduled=declared_round_games(c,round_index,current_data_stop=current_data_stop)
    exclusions=replication_seed_exclusions(c)
    declared_replication=bool(c.get('replication_collection_scope'))
    if current_data_stop is not None and round_index!=2:raise ValueError('Current-data stop is explicit round-two scope only')
    if round_index==2 and (report/'round-2-user-stop-collection.json').exists() and current_data_stop is None:
        raise RuntimeError('User stopped collection; pass the frozen current_data_stop marker, never resume rollout')
    if not (report/'bc-screen.json').exists() or read(report/'bc-screen.json')['state']!='complete':raise RuntimeError('Complete BC screen required')
    prepared_path=report/f'round-{round_index}-prepared.json'
    if prepared_path.exists():
        prepared=_prepared_valid(prepared_path)
        if current_data_stop is not None and prepared.get('current_data_stop',{}).get('sha256')!=sha(current_data_stop):
            raise ValueError('Prepared round does not match explicit frozen current-data scope')
        return prepared
    if round_index==2 and not (report/'round-1-evaluation.json').exists():
        raise RuntimeError('Round-one paired evaluation must complete before round two')
    parent=read(report/'parent.json');stage=bulk/'rounds'/f'round-{round_index}';stage.mkdir(parents=True,exist_ok=True)
    branches={}
    for branch in ('A','B'):
        branches[branch]=parent if round_index==1 else fit_artifacts(bulk/'refits'/'round-1'/branch,5000)
        if branches[branch] is None:raise RuntimeError('Both round-one branches require complete durable recovery before round two')
    incoming=parent if round_index==1 else branches['B']
    all_boards=read(dataset/'boards.json')['boards'];panel=report/'panels/dagger-development.json'
    if scheduled<1000 and (len(all_boards)!=1000 or {b['id'] for b in all_boards}!=set(range(1000))):raise ValueError('Replication cap selects from the same fixed 1000 layouts')
    boards=sorted(all_boards,key=lambda b:b['id'])[:scheduled] if scheduled<1000 else all_boards
    preliminary=collection.make_jobs(boards,master_seed=c.get('collection_seed',20261117),campaign_id=c['id'],round_index=round_index,incoming_policy_hash=incoming['export_sha256'],require_1000=scheduled==1000)
    seed_file=stage/'jobs.jsonl'
    encoded=''.join(json.dumps(j,sort_keys=True)+'\n' for j in preliminary)
    if current_data_stop is not None and not all(p.exists() for p in (seed_file,panel,stage/'seed-registry/registry.json',stage/'collection/identity.json')):
        raise RuntimeError('Stopped-data preparation requires the existing immutable schedule/panel/seed registry/identity')
    if seed_file.exists() and seed_file.read_text()!=encoded:raise ValueError('Frozen collection jobs changed')
    if not seed_file.exists():seed_file.write_text(encoded)
    if not panel.exists():
        evaluation.freeze_panel(dataset,panel,c['id']+'-dagger-development-play-v1',master_seed=c.get('development_seed',20261117),boards=128,
            exclude_panels=[report/'configs/play-panel.json',*exclusions['panels']],exclude_jobs=[seed_file,*exclusions['jobs']])
    prior=[bulk/'rounds'/f'round-{r}'/'collection' for r in range(1,round_index)]
    registry_dir=stage/'seed-registry'
    if (registry_dir/'registry.json').exists():
        registry=read(registry_dir/'registry.json')
        if any(sha(p)!=h for p,h in registry['sources'].items()) or sha(registry['file']['path'])!=registry['file']['sha256']:raise ValueError('Seed collision registry changed')
        forbidden=np_seed_registry(registry['file']['path'])
    else:
        forbidden=collection.collision_registry(c['packed'],dataset/'jobs.jsonl',panel_paths=[report/'configs/play-panel.json',panel,*exclusions['panels']],
             query_logs=[bulk/'evaluations',*exclusions['evaluation_logs'],*exclusions['jobs']],prior_collections=[*prior,*exclusions['collection_roots']],out=registry_dir)
    collect_out=stage/'collection'
    def collect(limit):
        return monitored(report,c,collect_out,'collection',f'dagger-round-{round_index}',lambda:collection.collect_round(
            boards,incoming['export'],collect_out,campaign_id=c['id'],round_index=round_index,
            master_seed=c.get('collection_seed',20261117),workers=1,forbidden_seeds=forbidden,
            stop_after_accepted=limit,max_seconds=c.get('collection_game_seconds',600.),teacher_deadline=30.,require_1000=scheduled==1000),scheduled)
    if current_data_stop is not None:
        from .partial_collection import finalize_current_data
        result=finalize_current_data(collect_out,seed_file,current_data_stop,expected_incoming_policy_sha256=incoming['export_sha256'],expected_jobs=preliminary)
    else:
        if not declared_replication and not (stage/'first-50.json').exists():
            tick=time.monotonic();first=collect(50)
            elapsed=time.monotonic()-tick
            first_receipts=read(collect_out/'collection-manifest.json')['receipts']
            fresh=first.get('newly_executed_games')==first['observed_games']
            save(stage/'first-50.json',dict(observed_games=first['observed_games'],accepted_games=first['accepted_games'],
                newly_charged_seconds=first['newly_charged_seconds'],invocation_seconds=elapsed,
                original_worker_seconds=sum(r.get('worker_wall_seconds',r.get('summary',{}).get('seconds',0)) for r in first_receipts),
                complete_fresh_wall_measurement=fresh,
                estimated_1000_attempt_seconds=elapsed*1000/first['observed_games'] if fresh and first['observed_games'] else None,
                retained_in_final_schedule=True,warmup_discarded=False,
                note='A resumed initial block retains original worker costs; its original full wall interval is not inferred from the shorter resume invocation.'))
        result=collect(None)
        if not result['all_scheduled_accounted'] or result['scheduled_games']!=scheduled:raise RuntimeError('Fixed collection schedule incomplete; resume same jobs')
    all_receipts=read(collect_out/'collection-manifest.json')['receipts'];accepted=[r for r in all_receipts if r['accepted']]
    if not accepted:raise RuntimeError('No accepted complete learner trajectories; investigate retained diagnostics')
    save(report/f'round-{round_index}-admission.json',dict(scheduled=scheduled,observed=len(all_receipts),accepted=len(accepted),rejected=len(all_receipts)-len(accepted),
         unattempted=scheduled-len(all_receipts),intentionally_stopped=current_data_stop is not None,
         current_data_stop=result.get('current_data_stop'),current_data_accepted_target=len(accepted) if current_data_stop is not None else None,
         target_complete=len(accepted)==scheduled,replacement_games=0,selection='All accepted fixed-schedule trajectories; rejected diagnostics retained, no seed sweeps'))
    delta=stage/'delta'
    if not (delta/'manifest.json').exists():
        pack_delta(accepted,delta,base_packed=c['packed'],round_index=round_index,incoming_policy_sha256=incoming['export_sha256'],expected_jobs=[r['job'] for r in accepted])
    else:
        packed=read(delta/'manifest.json')
        if packed['incoming_policy_hash']!=incoming['export_sha256']:raise ValueError('Existing delta incoming policy differs')
    configs=report/'configs'/f'dagger-round-{round_index}';configs.mkdir(parents=True,exist_ok=True)
    recipes={};files={str(panel.resolve()):sha(panel),str(seed_file.resolve()):sha(seed_file)}
    original_subset=read(report/'configs/subset-9000.json')
    for branch in ('A','B'):
        composite=stage/('composite-'+branch)
        deltas=[] if branch=='A' else [bulk/'rounds'/f'round-{r}'/'delta' for r in range(1,round_index+1)]
        if not (composite/'manifest.json').exists():create_composite(c['packed'],deltas,composite)
        data=Composite(composite,cache_mb=0,verify=True)
        try:
            subset=training_subset(data)
            base_count=len(read(Path(c['packed'])/'manifest.json')['episodes'])
            if set(i for i in subset['episode_indices'] if i<base_count)!=set(original_subset['episode_indices']) or subset['development_indices']!=original_subset['development_indices']:raise ValueError('Original BC train/development membership changed')
            subset_path=configs/('subset-'+branch+'.json');freeze(subset_path,subset)
            previous=branches[branch];parent_checkpoint=previous['checkpoint'] if round_index==1 else previous['latest']
            state=torch.load(parent_checkpoint,map_location='cpu',weights_only=False);parent_code=state['code_sha256'];del state
            continuation=dict(branch='continued-bc' if branch=='A' else 'dagger',round=round_index,
                parent_checkpoint_sha256=sha(parent_checkpoint),parent_code_sha256=parent_code,
                eligible_checkpoint_sha256=previous['checkpoint_sha256'],eligible_export_sha256=previous['export_sha256'],
                eligible_selection_sha256=previous['selection_sha256'],collection_policy_sha256=incoming['export_sha256'],
                parent_run_id=(previous.get('wandb_run') or {}).get('id'))
            config=dict(name=f'{branch}-round-{round_index}',seed=core_round_seed(c,round_index),packed=str(composite.resolve()),
                packed_manifest_sha256=data.identity,subset=subset_path.name,subset_sha256=sha(subset_path),
                updates=5000,checkpoint_every=1000,batch_size=1024,lr=.0003,gradient_clip=1,value_coefficient=1,precision='fp32',
                continuation=continuation,selection='minimum frozen original-development excess CE including eligible common parent and earlier selected candidates')
            config_path=configs/(branch+'.json');freeze(config_path,config)
            recipes[branch]=dict(config=str(config_path.resolve()),config_sha256=sha(config_path),
                subset=str(subset_path.resolve()),subset_sha256=sha(subset_path),
                composite=str(composite.resolve()),composite_manifest=str((composite/'manifest.json').resolve()),
                composite_manifest_sha256=data.identity,
                source_episode_counts=data.manifest.get('source_episode_counts'),
                source_policy_counts=data.manifest.get('source_policy_counts'),
                source_value_counts=data.manifest.get('source_value_counts'),
                component_roots=[str((composite/x['path']).resolve()) for x in data.manifest['components']],
                out=str((bulk/'refits'/f'round-{round_index}'/branch).resolve()),parent_checkpoint=parent_checkpoint,
                eligible_checkpoint=previous['checkpoint'],eligible_export=previous['export'],eligible_selection=previous['selection'])
            for path in (config_path,subset_path,composite/'manifest.json',Path(parent_checkpoint),Path(previous['checkpoint']),Path(previous['export']),Path(previous['selection'])):files[str(path.resolve())]=sha(path)
        finally:data.close()
    files[str((delta/'manifest.json').resolve())]=sha(delta/'manifest.json')
    if declared_replication:files[str((report/'campaign.json').resolve())]=sha(report/'campaign.json')
    if current_data_stop is not None:
        stop=result['current_data_stop']
        for path in (Path(stop['path']),Path(stop['user_request_path']),collect_out/'collection-manifest.json',collect_out/'summary.json'):
            files[str(path.resolve())]=sha(path)
    receipt=dict(round=round_index,status='prepared',incoming_policy=incoming,collection_summary={k:v for k,v in result.items() if k not in ('accepted_shards','rejected_receipts')},
        scheduled_games=scheduled,observed_games=len(all_receipts),accepted_games=len(accepted),rejected_games=len(all_receipts)-len(accepted),
        unattempted_games=scheduled-len(all_receipts),intentionally_stopped=current_data_stop is not None,
        current_data_stop=result.get('current_data_stop'),current_data_accepted_target=len(accepted) if current_data_stop is not None else None,delta=str(delta.resolve()),recipes=recipes,files=files,
        replication_collection_scope=c.get('replication_collection_scope'),fixed_attempt_cap_declared=scheduled,
        optimizer_rule='Both branches start from the identical selected common parent in round1; round2 continues each latest optimizer while collection and eligibility use selected exports separately',
        development_value_interpretation='Original teacher-continuation outcomes, not calibrated learner win probabilities')
    freeze(prepared_path,receipt);append(report,stage=f'dagger-round-{round_index}',event='prepared',accepted=len(accepted),observed=len(all_receipts),rejected=len(all_receipts)-len(accepted),unattempted=scheduled-len(all_receipts),intentionally_stopped=current_data_stop is not None)
    return receipt

def np_seed_registry(path):
    import numpy as np
    return np.memmap(path,mode='r',dtype='<u8')


def core_round_seed(c,round_index):
    from rl_research.bc_dagger_stage1.core import stable_seed
    return stable_seed(c.get('sampler_seed',17),c['id'],'continuation',round_index)%(2**32)


def evaluate_dagger_round(report,round_index):
    report,c,bulk,dataset=context(report);no_owned_gpu(report)
    if round_index not in (1,2):raise ValueError('Only two rounds')
    parent=read(report/'parent.json');checkpoints={}
    for branch in ('A','B'):
        fit=fit_artifacts(bulk/'refits'/f'round-{round_index}'/branch,5000)
        if fit is None:raise RuntimeError('Durable complete branch refit required before evaluation')
        checkpoints[branch]=fit['export']
    panel=report/'panels/dagger-development.json';out=bulk/'evaluations'/'dagger'
    with collection.lock(report/'cpu-stage.lock'):
        saved_path=report/f'round-{round_index}-evaluation.json'
        if saved_path.exists():
            try:return recovery.verify_completed_dagger_round(report,round_index)
            except recovery.TelemetryPending:
                recovery.verify_completed_dagger_round(report,round_index,require_synced=False)
                # Only tracking is pending. _evaluate uses immutable cache and
                # runs an observer around lambda:cached, never gameplay again.
        parents={};arms={}
        for depth in ((2,) if round_index==1 else (2,1)):
            parents[depth]=_evaluate(report,c,parent['export'],panel,dataset,out/'common-parent'/f'depth-{depth}',depth,f'dagger-parent-depth-{depth}')
            arms[depth]={branch:_evaluate(report,c,checkpoints[branch],panel,dataset,out/f'round-{round_index}'/branch/f'depth-{depth}',depth,f'dagger-round-{round_index}-{branch}-depth-{depth}') for branch in ('A','B')}
            if any(s['attempted_games']!=256 or s['pending_games'] for s in [parents[depth],*arms[depth].values()]):
                raise ValueError('Incomplete fixed DAgger milestone panel')
        result=recovery.milestone_result(round_index,panel,parents,arms)
        if saved_path.exists():
            # Telemetry recovery changed no gameplay or stage result bytes.
            return recovery.verify_completed_dagger_round(report,round_index)
        freeze(out/f'round-{round_index}'/'evaluation-summary.json',result)
        freeze(saved_path,recovery.compact_milestone(result))
        append(report,stage=f'dagger-round-{round_index}',event='evaluated')
        return result


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('stage',choices=['screen','prepare-dagger','evaluate-dagger'])
    parser.add_argument('--report',required=True);parser.add_argument('--round',type=int,choices=[1,2]);parser.add_argument('--no-wait',action='store_true');parser.add_argument('--current-data-stop')
    args=parser.parse_args()
    if args.stage=='screen':result=screen_ready(args.report,wait=not args.no_wait)
    else:
        if args.round is None:parser.error('--round required')
        if args.stage=='prepare-dagger':result=prepare_dagger_round(args.report,args.round,current_data_stop=args.current_data_stop)
        else:
            if args.current_data_stop:parser.error('--current-data-stop applies only to prepare-dagger')
            result=evaluate_dagger_round(args.report,args.round)
    print(json.dumps({k:v for k,v in result.items() if k in ('state','status','round','accepted_games','rejected_games')}))


if __name__=='__main__':main()
