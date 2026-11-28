"""Generate honest, receipt-derived campaign results and launch commands."""
import csv,json,shlex,shutil,statistics,time
from pathlib import Path
from rl_research.bc_production_training.data import save,sha
from .cpu_stages import fit_artifacts,ARMS,read
from .analysis_extra import current_data_scope


def load(path,default=None):return read(path) if Path(path).exists() else default

def compact(summary):
    if not summary:return None
    return {k:v for k,v in summary.items() if k!='results'}

def pct(value):return 'unmeasured' if value is None else f'{100*value:.1f}%'

def numeric(value,digits=4):return 'unmeasured' if value is None else f'{value:.{digits}f}'

def played(path):
    s=load(Path(path)/'summary.json')
    if not s:return 'unmeasured'
    return f"{s['wins']}/{s['attempted_games']} ({s['errors']} errors, {s['truncations']} truncations)"

def generate(report):
    report=Path(report).resolve();c=read(report/'campaign.json');bulk=Path(c['bulk']);ledger=[json.loads(x) for x in (report/'allocations.jsonl').read_text().splitlines()] if (report/'allocations.jsonl').exists() else []
    cost=dict(completed_allocated_seconds=sum(x.get('allocated_seconds',0) for x in ledger if x['event']=='stopped'),completed_compute_unit_upper_estimate=sum(x.get('unit_upper_estimate',0) for x in ledger if x['event']=='stopped'),budget_seconds=c['max_gpu_seconds'],budget_compute_units=c['max_compute_units'])
    open_sessions=[x for x in ledger if x['event']=='allocated' and not any(z['event']=='stopped' and z['session']==x['session'] for z in ledger)]
    cost['open_task_sessions']=[x['session'] for x in open_sessions]
    cost['open_allocated_seconds']=sum(time.time()-x['allocation_epoch'] for x in open_sessions)
    cost['marginal_rate_units_per_hour']=[x['marginal_units_per_hour'] for x in ledger if x['event']=='rate']
    cost['currency_cost']='Not priced: dollars per compute unit and VPS hourly price were not supplied.'
    scope=current_data_scope(report)
    matched=scope.get('scope_kind')=='matched_replication_fixed_prefix'
    rows=[];curves=[];links=[];fits_root=Path(c.get('reused_bc_fits',bulk/'fits'));screen_root=Path(c.get('reused_bc_screen',bulk/'evaluations/bc'))
    for arm in ARMS:
        folder=fits_root/arm;selection=load(folder/'best.json',{});points={}
        for p in sorted(folder.glob('metrics-*.json')):
            m=read(p);points[m['update']]=m
        if (folder/'metrics.json').exists():m=read(folder/'metrics.json');points[m['update']]=m
        for update,m in sorted(points.items()):
            d=m['development'];tr=m['training_fixed_100_episode_panel'];steps=m.get('timings',[])
            curves.append(dict(arm=arm,update=update,development_excess_ce=d['policy/all']['excess_ce'],development_agreement=d['policy/all']['agreement'],development_value_bce=d['value/all']['bce'],training_excess_ce=tr['policy/all']['excess_ce'],training_value_bce=tr['value/all']['bce'],mean_step_seconds=statistics.mean(x['step_seconds'] for x in steps) if steps else None,mean_loader_seconds=statistics.mean(x['loader_seconds'] for x in steps) if steps else None))
        chosen=points.get(selection.get('update'));d=chosen['development'] if chosen else {};tr=chosen['training_fixed_100_episode_panel'] if chosen else {}
        row=dict(arm=arm,latest_update=load(folder/'progress.json',{}).get('updates',0),selected_update=selection.get('update'),development_excess_ce=selection.get('excess_ce'),agreement=d.get('policy/all',{}).get('agreement'),value_bce=d.get('value/all',{}).get('bce'),brier=d.get('value/all',{}).get('brier'),calibration_ece=d.get('value/all',{}).get('calibration_ece'),vp_baseline_bce=d.get('value/all',{}).get('vp_bce'),constant_bce=d.get('value/all',{}).get('constant_bce'),training_excess_ce=tr.get('policy/all',{}).get('excess_ce'),training_value_bce=tr.get('value/all',{}).get('bce'),value_trained=arm!='bc-9k-policy-only',depth_two=compact(load(screen_root/arm/'depth-2/summary.json')),depth_one=compact(load(screen_root/arm/'depth-1/summary.json')),selected_export=str(folder/'best-export.pt'),selected_full_optimizer=str(folder/selection.get('checkpoint',f"checkpoint-{selection.get('update',0):06d}.pt")),latest=str(folder/'latest.pt'))
        rows.append(row)
        identity=load(folder/'wandb-run.json')
        if identity:
            url=f"https://forge.coreweave.com/wandb/{identity['entity']}/{identity['project']}/runs/{identity['id']}";links.append(dict(stage='bc',arm=arm,url=url,identity=identity,durable=load(folder/'durable-latest.json')))
    for p in sorted((report/'cpu-tracking').glob('**/status.json')):
        value=read(p);identity=value['identity'];links.append(dict(stage=identity['kind'],name=identity['name'],url=f"https://forge.coreweave.com/wandb/{identity['entity']}/{identity['project']}/runs/{identity['id']}",status=value['state'],directory=str(p.parent)))
    rounds=[]
    for r in (1,2):
        prepared=load(report/f'round-{r}-prepared.json');evaluation=load(report/f'round-{r}-evaluation.json');fitted={}
        for branch in ('A','B'):
            folder=bulk/'refits'/f'round-{r}'/branch;identity=load(folder/'wandb-run.json')
            selection=load(folder/'best.json');metric=load(folder/'metrics.json',{})
            fitted[branch]=dict(selected=selection,progress=load(folder/'progress.json'),selected_checkpoint=str(folder/selection['checkpoint']) if selection else None,latest_checkpoint=str(folder/'latest.pt'),selected_export=str(folder/'best-export.pt'),sample_exposures=metric.get('sample_counts'),dataset_source_counts=metric.get('source_episode_counts'),development_value_interpretation=metric.get('development_value_interpretation'))
            if identity:links.append(dict(stage='refit',round=r,branch=branch,url=f"https://forge.coreweave.com/wandb/{identity['entity']}/{identity['project']}/runs/{identity['id']}",identity=identity,durable=load(folder/'durable-latest.json')))
        rounds.append(dict(round=r,prepared=prepared,evaluation=evaluation,fitted=fitted,
            collection_scope=scope if r==2 else dict(revised=False,original_scheduled_games=1000)))
    save(report/'bc-results.json',rows);save(report/'dagger-results.json',rounds);save(report/'wandb-links.json',links);save(report/'cost.json',cost)
    if curves:
        with (report/'learning-curves.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    def full_panel(stats):return bool(stats and stats.get('attempted_games')==256 and stats.get('pending_games')==0)
    def round_complete(item):
        r=item['round'];evaluation=item['evaluation'];prepared=item['prepared']
        expected=scope['expected_round2_accepted_games'] if r==2 else 1000
        if not prepared:return False
        if matched:
            observed=prepared.get('collection_summary',{}).get('observed_games')
            if observed!=expected or not 0<prepared.get('accepted_games',0)<=observed:return False
        elif prepared.get('accepted_games')!=expected:return False
        if not evaluation or set(evaluation.get('references',{}))!=({'depth-2'} if r==1 else {'depth-2','depth-1'}):return False
        if not all(full_panel(stats.get(name)) for stats in evaluation['references'].values() for name in ('parent','A','B')):return False
        return all(fit_artifacts(bulk/'refits'/f'round-{r}'/branch,5000) for branch in ('A','B'))
    complete=all(fit_artifacts(fits_root/row['arm'],20000) for row in rows) and all(round_complete(x) for x in rounds) and load(report/'bc-screen.json',{}).get('state')=='complete' and not open_sessions
    status_label=('completed requested current-data scope' if scope['revised'] else 'completed declared matched-replication scope' if matched else 'completed original scope') if complete else 'in progress / incomplete; see stage status and raw receipts'
    lines=[f"# {c['id']}",'',f"Status: {status_label}. Generated {time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())}.",'',f"Dataset: `{c['dataset']}`. Immutable base pack: `{c['packed']}`. Original 10,000 terminal games / 1,000 layouts, 9,000 train / 1,000 development; all source shards fully verified in preparation, manifests and packed checksums reverified for this campaign.",'','Correctness and recovery: see `contract-tests.log`, `campaign-component-tests.log`, `recovery-tests.log`, `online-recovery-probe.json`, `cuda-durability-probe.json`, `vps-export-check.json`, and the actual `round-1-server-recovery-probe.json` (both A/B server artifacts, optimizer steps, exact next CPU update, selected-export parity). Durable sets contain latest and selected full optimizer/RNG/sampler state, CPU export, configuration, selection, W&B identity and metrics. Uploads wait for COMMITTED; independently verified VPS mirrors are compact. Ordinary resume remains strict. The initial diagnostic-symlink retrieval interruption and uncommitted-work rollback are recorded in `first-runtime-interruption.json`; their allocated cost is included.','', '## Five-arm BC', '', '| Arm | Latest / selected update | Dev excess CE | Agreement | Value BCE | Train excess CE | D2 wins/attempts | D1 wins/attempts |','|---|---:|---:|---:|---:|---:|---|---|']
    for row in rows:
        arm=row['arm'];lines.append(f"| {arm} | {row['latest_update']} / {row['selected_update']} | {numeric(row['development_excess_ce'])} | {pct(row['agreement'])} | {numeric(row['value_bce'])}{' (untrained head)' if not row['value_trained'] else ''} | {numeric(row['training_excess_ce'])} | {played(screen_root/arm/'depth-2')} | {played(screen_root/arm/'depth-1')} |")
    lines+=['','All selection uses minimum original-development excess CE. Screening uses fixed attempted-game denominators, including errors/truncations, both seats and board-cluster uncertainty. `bc-results.json` includes Brier/ECE/VP baselines and local checkpoint locations; per-update/per-phase/action-family details remain in the raw metric files. A fixed 100-episode training panel diagnoses training gaps. No actor-only result demonstrates learned-value planning quality.','', '## Bounded DAgger comparison','', '| Round | Accepted / observed / declared schedule | Unattempted declared games | Beta | Branch A D2 | Branch B D2 | Branch A D1 | Branch B D1 |','|---|---:|---:|---:|---|---|---|---|']
    for r in (1,2):
        p=load(report/f'round-{r}-prepared.json');accepted=p['accepted_games'] if p else 0 if matched else 'unmeasured'
        scheduled=scope['original_round2_scheduled_games'] if r==2 else 1000
        base=bulk/'evaluations/dagger'/f'round-{r}'
        observed=scope['expected_round2_observed_games'] if r==2 and scope['revised'] else ((p or {}).get('collection_summary',{}).get('observed_games',0 if matched else 'unmeasured'))
        unattempted=scope['unattempted_games'] if r==2 and scope['revised'] else (scheduled-observed if isinstance(observed,int) else 'unmeasured')
        lines.append(f"| {r} | {accepted} / {observed} / {scheduled} | {unattempted} | {.25 if r==1 else 0} | {played(base/'A/depth-2')} | {played(base/'B/depth-2')} | {played(base/'A/depth-1')} | {played(base/'B/depth-1')} |")
    if scope['revised']:
        lines+=['',f"User-revised collection scope: {scope['user_instruction']}. Round two retains {scope['expected_round2_accepted_games']} accepted games from {scope['expected_round2_observed_games']} observed fixed jobs; {scope['unattempted_games']} of the original 1,000 scheduled jobs remain unattempted. The frozen receipt-bound decision is `round-2-current-data-stop.json`. No replacement or further collection is implied. The original 1,000-accepted-game round-two target was not met; completion below means the explicitly requested current-data finish, with the final 5,000 A/B updates and all 256-game reference panels unchanged.",
                  'This is a reduced round-two data dose and fixed-board-prefix coverage; it cannot establish the result of the originally planned full 1,000-game second round.']
    if matched:
        lines+=['',f"Declared matched-replication scope: round two schedules {scope['original_round2_scheduled_games']} fixed attempts from the outset (board IDs 0 through {scope['original_round2_scheduled_games']-1}); round one retains 1,000 fixed attempts. The frozen source marker `{scope['source_stop_marker_path']}` / SHA256 `{scope['source_stop_marker_sha256']}` proves the matching cap, not new replication data. The source primary campaign `{scope['source_campaign']}` still had an original 1,000-game round-two schedule with {scope['source_primary_unattempted_games']} unattempted. Actual replication accepted/observed counts above come only from its own receipts; failures remain counted without replacement or seed sweeping. Both 5,000-update final refits and all 256-game reference panels remain required."]
    lines+=['',f"Common BC parent ({load(report/'parent.json',{}).get('arm','selection pending')}), same DAgger panel: D2 {played(bulk/'evaluations/dagger/common-parent/depth-2')}; D1 {played(bulk/'evaluations/dagger/common-parent/depth-1')}.",'','A continues original BC; B retains BC and all accepted learner trajectories. Both fork the same selected model+Adam, use 5,000 additional updates per round, and continue latest optimizer state across rounds. Selected checkpoints may retain the common parent or prior candidates under the same dev criterion. Mixture-rollout wins describe collection only. Original development value labels describe teacher continuation; new value labels describe the recorded mixture/learner rollouts.','', '## Cost, capacity and interpretation','',f"Completed task allocations: {cost['completed_allocated_seconds']/3600:.3f} T4 hours, {cost['completed_compute_unit_upper_estimate']:.3f} estimated compute units. Current open allocations: {len(open_sessions)}. Limits: six cumulative T4 hours / eight compute units. Marginal measured rate: {cost['marginal_rate_units_per_hour']} units/hour. {cost['currency_cost']}",f"Current VPS free disk: {shutil.disk_usage('/').free/1024**3:.2f} GiB. Periodic raw disk/allocated-time measurements are in `resources.jsonl`; stage/game CPU measurements and ETA receipts are under the bulk directory. All transfers, retries, online checks, BC and refits are charged. Unrelated runtime costs are excluded by marginal-rate measurement."]
    if complete:
        second=load(report/'round-2-evaluation.json');depth2=second['references']['depth-2'];depth1=second['references']['depth-1'];rate2=depth2['B']['win_rate_attempted'];rate1=depth1['B']['win_rate_attempted'];diff=depth2['B_minus_A'];bounds=diff['paired_board_bootstrap95']
        if min(rate2,rate1)>=.45:recommendation='Prepare independent confirmation of the promising candidate; this development panel does not establish parity or superiority.'
        elif diff['difference']>0 and bounds[0]>0:recommendation='Confirm the observed DAgger gain independently before scaling; evaluate both references again and replicate the second seed.'
        else:recommendation='Pause broad scaling. Inspect economically important imitation errors, value-loss interference and learner-state distribution shift using these curves before committing more collection or search/self-play compute. A weak but improving learning curve is not proof of architecture failure.'
        lines+=['',f"Recommendation: {recommendation}",f"Round2 B-minus-A D2 attempted win-rate difference: {diff['difference']:+.4f}; board-paired 95% interval {bounds}."]
    else:lines+=['','Recommendation pending complete post-refit live-play results. No scaling claim is supported by preparation or supervised loss alone.']
    observed_replication=sum((item.get('prepared') or {}).get('collection_summary',{}).get('observed_games',0) for item in rounds)
    seed_note=(f'This report describes the separately declared matched second-seed replication; source-primary results are provenance, not new replication games. This campaign currently records {observed_replication} own collection attempts. Examine both seeds together without claiming stability from one comparison.' if matched else 'First-seed DAgger only; second-seed replication and independent confirmation are prepared separately and unstarted.')
    lines+=['','Limitations: two-player BASE/open resources only; audited depth-two teacher has not demonstrated superiority over depth one (prior 98/200 was inconclusive); within-game labels are correlated; values depend on teacher/mixture continuation; no controlled learned-value planning test. Development screening is selection, not the final 10,000-game benchmark. '+seed_note+' Independent confirmation and the final benchmark are not executed by this report.','', 'Reproduction and recovery: `commands.sh`, frozen stage bundles/source hashes, immutable recipes, local JSON/JSONL and W&B artifact identities are authoritative.']
    (report/'findings.md').write_text('\n'.join(lines)+'\n')
    original_round2_target_complete=bool(load(report/'round-2-prepared.json',{}).get('accepted_games')==1000)
    ready=dict(campaign_complete=complete,requested_campaign_complete=complete,
        completion_scope=scope.get('scope_kind','original_campaign'),
        original_round2_declared_accepted_target=scope['original_round2_scheduled_games'],
        original_round2_declared_target_complete=bool(load(report/'round-2-prepared.json',{}).get('accepted_games')==scope['original_round2_scheduled_games']),
        round2_actual_observed=load(report/'round-2-prepared.json',{}).get('collection_summary',{}).get('observed_games',0),
        round2_actual_accepted=load(report/'round-2-prepared.json',{}).get('accepted_games',0),
        original_round2_1000_accepted_target_complete=original_round2_target_complete if scope['original_round2_scheduled_games']==1000 else None,
        round2_collection_scope=scope,
        round1_server_recovery_passed=load(report/'round-1-server-recovery-probe.json',{}).get('passed',False),correctness=load(report/'online-recovery-probe.json',{}).get('passed',False),cuda=load(report/'vps-export-check.json',{}).get('passed',False),bc_completed=sum(row['latest_update']==20000 for row in rows),dagger_rounds_evaluated=sum(x['evaluation'] is not None for x in rounds),no_final_benchmark=True,no_search_or_ppo=True,open_task_sessions=cost['open_task_sessions'])
    save(report/'READY.json',ready)
    return ready

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--report',required=True);print(json.dumps(generate(p.parse_args().report)))
