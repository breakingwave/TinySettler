"""Offline, receipt-derived supplemental learning/performance analysis.

Reads small metrics/manifests/game receipts only. No model loading, training,
gameplay, W&B access, or modification of frozen running source. Missing evidence
stays missing; selected metrics are never silently replaced by latest metrics.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import time

import numpy as np

ARMS=('bc-1k','bc-3k','bc-9k','bc-9k-repeat','bc-9k-policy-only')
PAIRS=(('bc-3k','bc-1k'),('bc-9k','bc-1k'),('bc-9k','bc-3k'),
       ('bc-9k-repeat','bc-9k'),('bc-9k','bc-9k-policy-only'))


def read(path,default=None):
    path=Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n');os.replace(temp,path)


def jsonl(path):
    path=Path(path)
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def csv_rows(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def difference(a,b):return None if a is None or b is None else a-b


def _number(value,digits=4):return 'unmeasured' if value is None else f'{value:.{digits}f}'


def _point(records,update,total=None):
    return next((m for m in records if m.get('update')==update and (total is None or m.get('total_updates',m['update'])==total)),None)


def current_data_scope(report,*,verify_receipts=True):
    """Recognize only a frozen, evidence-bound explicit user scope revision."""
    report=Path(report);path=report/'round-2-current-data-stop.json'
    campaign=read(report/'campaign.json',{})
    declared=campaign.get('replication_collection_scope')
    if declared is not None:
        if path.exists() or (report/'round-2-user-stop-collection.json').exists():
            raise ValueError('Declared replication scope conflicts with a local collection-stop revision')
        required={'protocol','source_campaign','source_stop_marker_path','source_stop_marker_sha256',
                  'round1_games','round2_games','board_prefix_ids','declared_before_collection'}
        if not isinstance(declared,dict) or not required<=set(declared):
            raise ValueError('Matched replication scope lacks frozen provenance')
        cap=declared['round2_games']
        if (declared['protocol']!='matched-fixed-prefix-v1' or declared['declared_before_collection'] is not True
                or declared['round1_games']!=1000 or type(cap) is not int or not 1<=cap<=1000
                or campaign.get('round2_scheduled_games')!=cap or declared['board_prefix_ids']!=list(range(cap))):
            raise ValueError('Invalid declared matched fixed-prefix replication schedule')
        source_path=Path(declared['source_stop_marker_path'])
        if not source_path.is_absolute() or source_path.parent.resolve()==report.resolve() or not source_path.exists() or sha(source_path)!=declared['source_stop_marker_sha256']:
            raise ValueError('Matched replication source stop-marker identity changed')
        source_campaign=read(source_path.parent/'campaign.json',{})
        if source_campaign.get('id')!=declared['source_campaign'] or source_path.name!='round-2-current-data-stop.json':
            raise ValueError('Matched replication source campaign differs')
        primary=current_data_scope(source_path.parent,verify_receipts=verify_receipts)
        if (not primary['revised'] or primary['original_round2_scheduled_games']!=1000
                or primary['expected_round2_observed_games']!=cap or primary['expected_round2_accepted_games']!=cap):
            raise ValueError('Matched replication cap differs from the primary retained prefix')
        return dict(revised=False,scope_kind='matched_replication_fixed_prefix',revision_requested=False,
                    status='declared_matched_replication_scope',original_round2_scheduled_games=cap,
                    expected_round2_observed_games=cap,expected_round2_accepted_games=cap,
                    unattempted_games=None,declared_before_collection=True,
                    source_campaign=declared['source_campaign'],source_stop_marker_path=str(source_path),
                    source_stop_marker_sha256=declared['source_stop_marker_sha256'],
                    source_primary_original_round2_scheduled_games=1000,
                    source_primary_accepted_games=cap,source_primary_unattempted_games=primary['unattempted_games'],
                    board_prefix_ids=declared['board_prefix_ids'],
                    receipt_hashes_verified=primary['receipt_hashes_verified'],
                    interpretation='Future replication declares this fixed prefix from the outset; primary counts prove the matching cap, not new collected data. All future actual counts come from future receipts; rejected attempts are retained without replacements.')
    if campaign.get('round2_scheduled_games',1000)!=1000:
        raise ValueError('A nondefault round-two cap requires explicit matched-replication provenance')
    request=read(report/'round-2-user-stop-collection.json')
    if not path.exists():
        return dict(revised=False,scope_kind='original_campaign',revision_requested=request is not None,
                    status='waiting_for_frozen_prefix' if request else 'original_schedule',
                    original_round2_scheduled_games=1000,expected_round2_observed_games=1000,
                    expected_round2_accepted_games=1000,unattempted_games=None)
    marker=read(path)
    if marker.get('user_request_sha256') is not None and sha(report/'round-2-user-stop-collection.json')!=marker['user_request_sha256']:
        raise ValueError('Frozen current-data user request identity changed')
    required={'accepted_games','observed_games','scheduled_games','unattempted_games','reason','user_instruction','receipt_hashes'}
    if not required<=set(marker) or request is None:
        raise ValueError('Current-data scope requires frozen counts, receipt hashes and explicit original user request')
    accepted,observed,scheduled,unattempted=(marker[k] for k in ('accepted_games','observed_games','scheduled_games','unattempted_games'))
    if (any(type(v) is not int for v in (accepted,observed,scheduled,unattempted)) or scheduled!=1000
            or not 0<accepted<=observed<=scheduled or unattempted!=scheduled-observed
            or not marker['reason'] or not marker['user_instruction']):
        raise ValueError('Invalid frozen current-data collection scope')
    hashes=marker['receipt_hashes']
    if not isinstance(hashes,dict) or len(hashes)!=observed:
        raise ValueError('Frozen scope must bind every observed game receipt')
    if verify_receipts:
        actual_accepted=0
        for raw,expected in hashes.items():
            receipt=Path(raw)
            if not receipt.is_absolute():receipt=report/receipt
            if not receipt.exists() or sha(receipt)!=expected:
                raise ValueError('Frozen user-stop receipt is missing or changed: '+str(receipt))
            value=read(receipt)
            if type(value.get('accepted')) is not bool:
                raise ValueError('Frozen user-stop receipt lacks accepted status')
            actual_accepted+=int(value['accepted'])
        if actual_accepted!=accepted:
            raise ValueError('Frozen current-data accepted count disagrees with receipt evidence')
    return dict(revised=True,scope_kind='user_revised_current_data',revision_requested=True,status='user_revised_current_data',
                original_round2_scheduled_games=scheduled,expected_round2_observed_games=observed,
                expected_round2_accepted_games=accepted,unattempted_games=unattempted,
                reason=marker['reason'],user_instruction=marker['user_instruction'],
                marker=str(path),marker_sha256=sha(path),receipt_count=len(hashes),
                receipt_hashes_verified=bool(verify_receipts))


def metric_history(folder):
    """Deduplicate repeated latest metrics by local update; preserve provenance."""
    folder=Path(folder);points={}
    for path in [*sorted(folder.glob('metrics-*.json')),folder/'metrics.json']:
        value=read(path)
        if value is not None:
            key=int(value['update'])
            if key in points:
                # Mirror metrics.json and historical metrics must describe the
                # same scientific point. Timing provenance can vary on retries.
                prior=points[key]
                for field in ('development','sample_counts'):
                    if prior.get(field)!=value.get(field):
                        raise ValueError(f'Conflicting metric histories at {folder}, update {key}, {field}')
            value['_source']=str(path);points[key]=value
    return [points[k] for k in sorted(points)]


def exposures(metric,config):
    if not metric:return dict(status='unmeasured')
    counts=metric.get('sample_counts',{})
    natural=counts.get('policy_natural');balanced=counts.get('policy_balanced_capped4')
    policy=(natural+balanced) if natural is not None and balanced is not None else None
    values=counts.get('value_episode_natural')
    policy_sources={k.split(':',1)[1]:v for k,v in counts.items() if k.startswith('policy_source:')}
    value_sources={k.split(':',1)[1]:v for k,v in counts.items() if k.startswith('value_source:')}
    if not policy_sources:policy_sources={k.split(':',1)[1]:v for k,v in counts.items() if k.startswith('source:')}
    return dict(status='measured_sampler_counts',policy_views_drawn=policy,value_views_drawn=values,
                policy_sources=policy_sources,value_sources=value_sources,
                policy_rounds={k.split(':',1)[1]:v for k,v in counts.items() if k.startswith('policy_round:')},
                value_rounds={k.split(':',1)[1]:v for k,v in counts.items() if k.startswith('value_round:')},
                policy_dagger_fraction=policy_sources.get('dagger',0)/sum(policy_sources.values()) if sum(policy_sources.values()) else None,
                value_dagger_fraction=value_sources.get('dagger',0)/sum(value_sources.values()) if sum(value_sources.values()) else None,
                value_optimization_exposures=values if config.get('value_coefficient',1)!=0 else 0,
                phase_counts={k:v for k,v in counts.items() if k.startswith('phase:')},
                family_counts={k:v for k,v in counts.items() if k.startswith('family:')})


def metric_row(metric,*,name,stage,round_index=0,branch=None,value_trained=True):
    dev=metric.get('development',{});train=metric.get('training_fixed_100_episode_panel',{})
    p,v=dev.get('policy/all',{}),dev.get('value/all',{})
    tp,tv=train.get('policy/all',{}),train.get('value/all',{})
    timings=metric.get('timings',[])
    return dict(name=name,stage=stage,round=round_index,branch=branch,
        local_update=metric['update'],total_update=metric.get('total_updates',metric['update']),
        value_trained=value_trained,development_excess_ce=p.get('excess_ce'),development_agreement=p.get('agreement'),
        development_value_bce=v.get('bce'),development_value_brier=v.get('brier'),development_value_ece=v.get('calibration_ece'),
        training_excess_ce=tp.get('excess_ce'),training_agreement=tp.get('agreement'),training_value_bce=tv.get('bce'),
        excess_ce_gap=difference(p.get('excess_ce'),tp.get('excess_ce')),
        agreement_gap=difference(tp.get('agreement'),p.get('agreement')),
        value_bce_gap=difference(v.get('bce'),tv.get('bce')),
        value_bce_minus_vp=difference(v.get('bce'),v.get('vp_bce')),
        value_bce_minus_constant=difference(v.get('bce'),v.get('constant_bce')),
        value_brier_minus_vp=difference(v.get('brier'),v.get('vp_brier')),
        value_brier_minus_constant=difference(v.get('brier'),v.get('constant_brier')),
        step_seconds_mean=statistics.mean(m['step_seconds'] for m in timings) if timings else None,
        loader_seconds_mean=statistics.mean(m['loader_seconds'] for m in timings) if timings else None,
        measured_timed_updates=len(timings),source_metric=metric['_source'],
        policy_dagger_exposure_fraction=exposures(metric,{})['policy_dagger_fraction'])


def trend(history):
    if not history:return dict(status='unmeasured')
    points=[(m['update'],m.get('development',{}).get('policy/all',{}).get('excess_ce')) for m in history]
    points=[p for p in points if p[1] is not None]
    if not points:return dict(status='unmeasured')
    best=min(points,key=lambda p:(p[1],p[0]));first,last=points[0],points[-1]
    tail=points[-min(5,len(points)):]
    return dict(status='descriptive_observed_checkpoints',first_update=first[0],first_excess_ce=first[1],
                last_update=last[0],last_excess_ce=last[1],minimum_update=best[0],minimum_excess_ce=best[1],
                last_minus_first=last[1]-first[1],last_minus_minimum=last[1]-best[1],
                last_five_endpoint_change=tail[-1][1]-tail[0][1],
                note='Checkpoint trend, not an independent-sample test; unrecorded initial loss is not inferred')


def subgroup_rows(metric,name,stage,value_trained=True):
    if not metric:return []
    development=metric['development'];training=metric.get('training_fixed_100_episode_panel',{})
    rows=[]
    for group,values in development.items():
        if not group.startswith(('policy/phase/','policy/family/','value/phase/')):continue
        prior=training.get(group,{})
        row=dict(name=name,stage=stage,group=group,development_support=values.get('support'),
                 training_support=prior.get('support'),value_trained=value_trained)
        for key in ('excess_ce','agreement','errors','bce','brier','calibration_ece','vp_bce','constant_bce','vp_brier','constant_brier'):
            if key in values:
                row['development_'+key]=values[key];row['training_'+key]=prior.get(key)
                if key not in ('errors',):row[key+'_dev_minus_train']=difference(values[key],prior.get(key))
        if 'errors' in values and values.get('support'):
            row['development_error_rate']=values['errors']/values['support']
        if 'bce' in values:
            row['bce_minus_vp']=difference(values['bce'],values.get('vp_bce'))
            row['bce_minus_constant']=difference(values['bce'],values.get('constant_bce'))
        rows.append(row)
    return rows


def _result_status(row):
    if 'status' in row:return row['status']
    if row.get('error'):return 'error'
    if not row.get('terminal'):return 'truncation'
    return 'win' if row.get('win',row.get('learner_win')) else 'loss'


def game_receipts(folder):
    return [read(path) for path in sorted(Path(folder).glob('game-*.json'))]


def paired(candidate,baseline,*,expected=256,iterations=5000):
    """Exact game-identity pairing; bootstrap complete board clusters."""
    def index(rows):
        out={}
        for row in rows:
            key=(row['board_id'],row['seat'],row['episode_seed'],row.get('planning_seed'))
            if key in out:raise ValueError('Duplicate paired game identity')
            out[key]=row
        return out
    a,b=index(candidate),index(baseline);keys=sorted(a.keys()&b.keys())
    if not keys:return dict(status='unmeasured',paired_games=0,expected_games=expected)
    clusters=defaultdict(lambda:[0,0]);diagnostics=Counter()
    for key in keys:
        x,y=a[key],b[key];sx,sy=_result_status(x),_result_status(y)
        clusters[key[0]][0]+=int(sx=='win')-int(sy=='win');clusters[key[0]][1]+=1
        diagnostics['candidate_'+sx]+=1;diagnostics['baseline_'+sy]+=1
    arr=np.asarray(list(clusters.values()),dtype=np.float64);rng=np.random.default_rng(1717);means=[]
    for offset in range(0,iterations,250):
        selection=arr[rng.integers(len(arr),size=(min(250,iterations-offset),len(arr)))]
        means.extend((selection[:,:,0].sum(1)/selection[:,:,1].sum(1)).tolist())
    return dict(status='complete_fixed_panel' if len(a)==len(b)==len(keys)==expected else 'partial_descriptive_only',
                paired_games=len(keys),expected_games=expected,paired_boards=len(clusters),
                difference=float(arr[:,0].sum()/len(keys)),board_bootstrap95=np.quantile(means,[.025,.975]).tolist(),
                candidate_only=len(a)-len(keys),baseline_only=len(b)-len(keys),counts=dict(diagnostics),
                endpoint='win indicator over all attempted paired games; errors/truncations are nonwins',
                uncertainty='paired board clusters, conditional on frozen selected checkpoints; selection/multiplicity uncertainty not included')


def live_summary(folder,expected=256):
    rows=game_receipts(folder);counts=Counter(_result_status(r) for r in rows)
    seconds=sum(r.get('seconds',0.) for r in rows)
    interval=paired(rows,[dict(r,status='loss') for r in rows],expected=expected).get('board_bootstrap95') if rows else None
    return dict(win_rate_board_bootstrap95=interval,status='complete_fixed_panel' if len(rows)==expected else 'partial' if rows else 'unmeasured',
                attempts=len(rows),expected=expected,wins=counts['win'],losses=counts['loss'],
                errors=counts['error'],truncations=counts['truncation'],
                win_rate=counts['win']/len(rows) if rows else None,
                terminal_win_rate=counts['win']/(counts['win']+counts['loss']) if counts['win']+counts['loss'] else None,
                worker_seconds=seconds,seconds_per_attempt=seconds/len(rows) if rows else None,
                cpu_seconds=sum(r.get('cpu_seconds',0.) for r in rows),
                terminal_games_per_worker_second=(counts['win']+counts['loss'])/seconds if seconds else None,
                maximum_worker_peak_rss_kib=max((r.get('peak_rss_kib',0) for r in rows),default=None),
                by_seat={str(s):dict(Counter(_result_status(r) for r in rows if r['seat']==s)) for s in (0,1)})


def _evaluation_pair(a,b,expected=256):
    ia,ib=read(Path(a)/'identity.json'),read(Path(b)/'identity.json')
    if ia and ib and any(ia.get(k)!=ib.get(k) for k in ('panel_sha256','depth','teacher_hash')):
        raise ValueError('Cannot compare unmatched panels/references/teachers')
    return paired(game_receipts(a),game_receipts(b),expected=expected)


def validated_cache_origin(folder,*,reference,root=None):
    """Validate immutable cache evidence without invoking gameplay or resume.

    The importer already executed ordinary per-game resume. This offline reader
    checks its frozen zero-rollout snapshot and the current summary separately;
    another legitimate resume may change current summary timing fields.
    """
    folder=Path(folder).resolve();path=folder/'cache-origin.json'
    if not path.exists():return None
    proof=read(path)
    if proof.get('protocol')!='validated-evaluation-cache-import-v1' or proof.get('games')!=256:
        raise ValueError('Unsupported or incomplete evaluation cache proof: '+str(path))
    source=Path(proof.get('source_folder','')).resolve()
    if source==folder or Path(proof.get('destination_folder','')).resolve()!=folder:
        raise ValueError('Evaluation cache source/destination mismatch')
    if root is not None:
        root=Path(root).resolve()
        if not source.is_relative_to(root) or not folder.is_relative_to(root):
            raise ValueError('Cache import source must be within this campaign evaluation cost ledger')
    source_identity=read(source/'identity.json');destination_identity=read(folder/'identity.json')
    if not source_identity or source_identity!=destination_identity:
        raise ValueError('Cache import identities differ')
    for field,base in [('source_identity_sha256',source),('destination_identity_sha256',folder)]:
        if proof.get(field)!=sha(base/'identity.json'):
            raise ValueError('Cache identity hash mismatch: '+field)
    for field in ('checkpoint_sha256','panel_sha256','teacher_hash','evaluation_source_sha256'):
        if not proof.get(field) or proof[field]!=source_identity.get(field):
            raise ValueError('Cache scientific identity mismatch: '+field)
    if (proof.get('newly_executed_games',0)!=0 or proof.get('resumed_games',256)!=256
            or proof.get('independent_games_added',0)!=0):
        raise ValueError('Cache top-level provenance claims new rollout/independent games')
    for field in ('contract','options'):
        if field in proof and proof[field]!=source_identity.get(field):
            raise ValueError('Cache protocol provenance mismatch: '+field)
    for field in ('source_checkpoint','destination_checkpoint'):
        if proof.get(field) and (not Path(proof[field]).is_file() or sha(proof[field])!=proof['checkpoint_sha256']):
            raise ValueError('Cache source/final selected checkpoint file changed: '+field)
    if (not reference or reference.get('sha256')!=proof['teacher_hash'] or
            not reference.get('config',{}).get('engine_source_hash') or
            proof.get('engine_source_hash')!=reference['config']['engine_source_hash']):
        raise ValueError('Cache teacher/engine provenance lacks matching audited reference')
    source_summary=source/'summary.json'
    if not source_summary.exists() or proof.get('source_summary_sha256')!=sha(source_summary):
        raise ValueError('Cache original measured-cost summary hash mismatch')
    files=proof.get('game_files',{})
    expected_names={f'game-{index:03d}.json' for index in range(256)}
    if not isinstance(files,dict) or set(files)!=expected_names:
        raise ValueError('Cache import must bind all 256 fixed game receipts')
    if {p.name for p in source.glob('game-*.json')}!=expected_names or {p.name for p in folder.glob('game-*.json')}!=expected_names:
        raise ValueError('Cache receipt membership mismatch')
    seen=set()
    for name,hashes in files.items():
        original,copied=source/name,folder/name
        if (sha(original)!=hashes.get('source_sha256') or sha(copied)!=hashes.get('destination_sha256')
                or hashes.get('source_sha256')!=hashes.get('destination_sha256')):
            raise ValueError('Cache game receipt hash mismatch: '+name)
        a,b=read(original),read(copied)
        if a!=b or a.get('identity')!=source_identity or not a.get('game_id') or a['game_id'] in seen:
            raise ValueError('Cache game physical/provenance identity mismatch: '+name)
        seen.add(a['game_id'])
    validation=proof.get('validation',{})
    if (validation.get('ordinary_resume') is not True or validation.get('newly_executed_games')!=0
            or validation.get('resumed_games')!=256):
        raise ValueError('Cache proof does not establish zero-rollout ordinary resume')
    snapshot_name=validation.get('summary_snapshot')
    if snapshot_name!='cache-resume-validation.json':
        raise ValueError('Cache ordinary-resume validation snapshot is missing')
    snapshot=folder/snapshot_name
    if (not snapshot.exists() or sha(snapshot)!=validation.get('summary_snapshot_sha256')
            or validation.get('summary_sha256')!=sha(snapshot)):
        raise ValueError('Cache frozen resume snapshot hash mismatch')
    for item in (read(snapshot),read(folder/'summary.json')):
        if (not item or item.get('identity')!=source_identity or item.get('newly_executed_games')!=0
                or item.get('resumed_games')!=256 or item.get('attempted_games')!=256 or item.get('pending_games')!=0
                or item.get('scheduled_games')!=256):
            raise ValueError('Cache current/frozen summary is not a complete zero-rollout resume')
        rows=item.get('results',[])
        if len(rows)!=256 or {r.get('game_id') for r in rows}!=seen:
            raise ValueError('Cache summary game membership mismatch')
        by_id={r['game_id']:r for r in rows}
        if any(by_id[read(folder/name)['game_id']]!=read(folder/name) for name in expected_names):
            raise ValueError('Cache summary no longer matches immutable game receipts')
    return dict(validated=True,proof=str(path),proof_sha256=sha(path),source_folder=str(source),
                destination_folder=str(folder),covered_panel_games=256,new_rollout_games=0,
                new_independent_games=0,checkpoint_sha256=proof['checkpoint_sha256'])


def evaluation_cost_accounting(evaluation_root,*,reference=None):
    """Count panel coverage separately from validated physical rollout work."""
    root=Path(evaluation_root).resolve()
    folders=sorted({p.parent.resolve() for p in root.rglob('game-*.json')})
    summaries={str(path):live_summary(path) for path in folders}
    origins={str(path):validated_cache_origin(path,reference=reference,root=root) for path in folders}
    def physical_source(path,seen=None):
        seen=set() if seen is None else set(seen)
        if path in seen:raise ValueError('Cyclic evaluation cache provenance')
        seen.add(path);origin=origins.get(path)
        if origin is None:return path
        source=origin['source_folder']
        if source not in summaries:raise ValueError('Cache original panel is absent from physical cost ledger')
        return physical_source(source,seen)
    physical={physical_source(path) for path in summaries}
    covered=sum(item['attempts'] for item in summaries.values())
    actual=sum(summaries[path]['attempts'] for path in physical)
    seconds=sum(summaries[path]['worker_seconds'] for path in physical)
    cpu=sum(summaries[path]['cpu_seconds'] for path in physical)
    for path,item in summaries.items():
        origin=origins[path]
        item.update(cost_origin=physical_source(path),validated_cache_import=origin,
                    charged_worker_seconds=0. if origin else item['worker_seconds'],
                    charged_cpu_seconds=0. if origin else item['cpu_seconds'],
                    newly_independent_games_from_cache=0)
    return dict(covered_panel_games=covered,actual_rollout_attempts=actual,
                reused_panel_coverage_games=covered-actual,new_independent_games_from_reused_panels=0,
                charged_worker_seconds=seconds,charged_cpu_seconds=cpu,
                cache_imported_panels=sum(origin is not None for origin in origins.values()),
                by_directory=summaries,
                interpretation='Only validated byte-identical zero-rollout cache imports are deduplicated. Actual duplicate executions without proof remain charged. Per-panel confidence and pairing retain 256 outcomes; cached reuse adds no independent sample.')


def _selection_metric(folder,selection,history,*,prior_folder=None,base_folder=None):
    if not selection:return None,'selection_unavailable'
    if selection.get('origin')=='inherited-selected-candidate':
        prior=selection.get('parent_selection',{})
        if prior_folder is not None:
            candidate,reason=_selection_metric(prior_folder,prior,metric_history(prior_folder),base_folder=base_folder)
            if candidate:return candidate,'inherited_'+reason
        if base_folder is not None:
            prior_selection=read(Path(base_folder)/'best.json',{})
            if prior_selection.get('excess_ce')==selection.get('excess_ce'):
                candidate=_point(metric_history(base_folder),prior_selection.get('update'))
                if candidate:return candidate,'inherited_common_parent_metric'
        return None,'inherited_selected_metrics_unavailable'
    update=selection.get('local_update',selection.get('update'))
    total=selection.get('total_updates')
    candidate=_point(history,update,total)
    return (candidate,'exact_selected_metric') if candidate else (None,'selected_metric_history_not_yet_retrieved')


def plot_curves(curves,bc_rows,comparisons,out):
    if importlib.util.find_spec('matplotlib') is None:return dict(status='pending_matplotlib_unavailable')
    os.environ.setdefault('MPLCONFIGDIR',str(Path(out)/'.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,8.5),constrained_layout=True)
    panels=[('development_excess_ce','BC held-out excess CE'),('development_agreement','BC teacher-best agreement'),
            ('development_value_bce','BC outcome BCE'),('excess_ce_gap','BC dev minus train excess CE')]
    for ax,(key,title) in zip([axes[0,0],axes[0,1],axes[0,2],axes[1,0]],panels):
        for arm in ARMS:
            rows=[r for r in curves if r['stage']=='bc' and r['name']==arm and r.get(key) is not None]
            if rows:
                ax.plot([r['total_update'] for r in rows],[r[key] for r in rows],label=arm,
                        linestyle='--' if arm.endswith('policy-only') else '-',marker='.',markersize=3)
        ax.set_title(title);ax.set_xlabel('optimizer updates');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8)
    ax=axes[1,1]
    for branch in ('A','B'):
        rows=[r for r in curves if r['stage']=='dagger-refit' and r['branch']==branch]
        if rows:
            ax.plot([r['total_update'] for r in rows],[r['development_excess_ce'] for r in rows],marker='o',label=branch)
    ax.set_title('Continuation held-out excess CE');ax.set_xlabel('total updates from selected BC parent');ax.grid(alpha=.25)
    if ax.lines:ax.legend()
    ax=axes[1,2];labels=[];values=[];intervals=[]
    for row in bc_rows:
        s=row['live']['depth-2']
        if s['attempts']:
            labels.append(row['arm']+'\nn='+str(s['attempts']));values.append(s['win_rate']);intervals.append(s['win_rate_board_bootstrap95'])
    if values:
        error=np.asarray([[max(0,v-ci[0]) for v,ci in zip(values,intervals)],[max(0,ci[1]-v) for v,ci in zip(values,intervals)]])
        ax.bar(np.arange(len(values)),values,yerr=error,capsize=3);ax.set_xticks(np.arange(len(labels)),labels,rotation=25,ha='right')
    ax.set_ylim(0,1);ax.set_title('BC D2 attempted-game win fraction');ax.set_ylabel('errors/truncations count as nonwins')
    fig.suptitle('Development evidence; partial panels/curves remain partial, policy-only value head is untrained')
    png,svg=Path(out)/'learning-and-performance.png',Path(out)/'learning-and-performance.svg'
    fig.savefig(png,dpi=160);fig.savefig(svg);plt.close(fig)
    return dict(status='generated',png=str(png),svg=str(svg))


def generate(report,out=None,*,plots=True,append_findings=False):
    report=Path(report).resolve();out=Path(out).resolve() if out else report/'analysis-extra'
    out.mkdir(parents=True,exist_ok=True);campaign=read(report/'campaign.json');bulk=Path(campaign['bulk'])
    fits=Path(campaign.get('reused_bc_fits',bulk/'fits'));screen=Path(campaign.get('reused_bc_screen',bulk/'evaluations/bc'))
    curves,subgroups,bc_rows,confusion=[],[],[],[]
    source_hashes={str(report/'campaign.json'):sha(report/'campaign.json')}
    scope=current_data_scope(report)
    parent=read(report/'parent.json',{});parent_arm=parent.get('arm')
    for arm in ARMS:
        folder=fits/arm;history=metric_history(folder);selection=read(folder/'best.json',{});config=read(folder/'config.json',read(report/'configs'/f'{arm}.json',{}))
        selected,reason=_selection_metric(folder,selection,history);latest=history[-1] if history else None
        trained=config.get('value_coefficient',0 if arm.endswith('policy-only') else 1)!=0
        for metric in history:
            curves.append(metric_row(metric,name=arm,stage='bc',value_trained=trained));source_hashes[metric['_source']]=sha(metric['_source'])
        selected_stats=metric_row(selected,name=arm,stage='bc',value_trained=trained) if selected else None
        groups=subgroup_rows(selected,arm,'bc',trained);subgroups.extend(groups)
        if selected:
            for pair,count in selected['development'].get('policy/action_family_confusion',{}).items():
                confusion.append(dict(name=arm,pair=pair,count=count))
        row=dict(arm=arm,training_games=config.get('training_games'),seed=config.get('seed'),
            value_trained=trained,fit_updates=read(folder/'progress.json',{}).get('updates'),selected_update=selection.get('update'),
            selected_excess_ce=selection.get('excess_ce'),selected_metric_status=reason,selected_metrics=selected_stats,
            selected_exposures=exposures(selected,config),latest_exposures=exposures(latest,config),
            trend=trend(history),metric_points_observed=len(history),expected_metric_points=math.ceil(config.get('updates',20000)/config.get('checkpoint_every',1000)),
            live={f'depth-{d}':live_summary(screen/arm/f'depth-{d}') for d in (2,1)})
        bc_rows.append(row)
    comparisons={}
    indexed={r['arm']:r for r in bc_rows}
    for candidate,baseline in PAIRS:
        a,b=indexed[candidate],indexed[baseline]
        comparisons[candidate+' minus '+baseline]=dict(candidate=candidate,baseline=baseline,
            selected_dev_excess_ce_difference=difference(a['selected_excess_ce'],b['selected_excess_ce']),
            depth_two=_evaluation_pair(screen/candidate/'depth-2',screen/baseline/'depth-2'),
            depth_one=_evaluation_pair(screen/candidate/'depth-1',screen/baseline/'depth-1'),
            value_comparison='diagnostic untrained-head control' if not b['value_trained'] else 'joint outcome fitting')
    dagger=[];dagger_live=bulk/'evaluations/dagger'
    for round_index in (1,2):
        prepared=read(report/f'round-{round_index}-prepared.json',{})
        branches=[]
        for branch in ('A','B'):
            folder=bulk/'refits'/f'round-{round_index}'/branch;history=metric_history(folder)
            selection=read(folder/'best.json',{});config=read(folder/'config.json',{})
            selected,reason=_selection_metric(folder,selection,history,
                prior_folder=bulk/'refits'/f'round-{round_index-1}'/branch if round_index>1 else None,
                base_folder=fits/parent_arm if parent_arm else None)
            for metric in history:
                curves.append(metric_row(metric,name=f'round-{round_index}-{branch}',stage='dagger-refit',round_index=round_index,branch=branch))
                source_hashes[metric['_source']]=sha(metric['_source'])
            subgroups.extend(subgroup_rows(selected,f'round-{round_index}-{branch}','dagger-refit'))
            latest=history[-1] if history else None
            branches.append(dict(branch=branch,latest_local_update=read(folder/'progress.json',{}).get('updates'),
                latest_total_update=read(folder/'progress.json',{}).get('total_updates'),
                selected_total_update=selection.get('total_updates',selection.get('update')),
                selected_origin=selection.get('origin'),selected_excess_ce=selection.get('excess_ce'),selected_metric_status=reason,
                selected_metrics=metric_row(selected,name=f'round-{round_index}-{branch}',stage='dagger-refit',round_index=round_index,branch=branch) if selected else None,
                local_round_exposures=exposures(latest,config),
                source_episode_counts=(latest or {}).get('source_episode_counts'),
                latest_continuation=(latest or {}).get('continuation'),trend=trend(history),metric_points_observed=len(history),
                live={f'depth-{d}':live_summary(dagger_live/f'round-{round_index}'/branch/f'depth-{d}') for d in (2,1)}))
        references={}
        for depth in (2,1):
            base=dagger_live/'common-parent'/f'depth-{depth}'
            refs=dict(parent=live_summary(base))
            for branch in ('A','B'):
                path=dagger_live/f'round-{round_index}'/branch/f'depth-{depth}'
                refs[branch]=live_summary(path);refs[branch+'_minus_parent']=_evaluation_pair(path,base)
            refs['B_minus_A']=_evaluation_pair(dagger_live/f'round-{round_index}'/'B'/f'depth-{depth}',dagger_live/f'round-{round_index}'/'A'/f'depth-{depth}')
            references[f'depth-{depth}']=refs
        collection=bulk/'rounds'/f'round-{round_index}'/'collection'
        receipts=[read(p) for p in sorted(collection.glob('games/*/receipt.json'))]
        collection_summary=read(collection/'summary.json',{})
        dagger.append(dict(round=round_index,beta=.25 if round_index==1 else 0.,
            collection=dict(scheduled=collection_summary.get('scheduled_games',scope['original_round2_scheduled_games'] if round_index==2 else 1000),observed=len(receipts),
                requested_observed_target=scope['expected_round2_observed_games'] if round_index==2 else 1000,
                requested_accepted_target=scope['expected_round2_accepted_games'] if round_index==2 else 1000,
                unattempted_original_schedule=(scope['original_round2_scheduled_games'] if round_index==2 else 1000)-len(receipts),
                accepted=sum(bool(r['accepted']) for r in receipts),rejected=sum(not r['accepted'] for r in receipts),
                worker_seconds=sum(r['summary']['seconds'] for r in receipts),
                labels=sum(r['summary']['counts'].get('learner_label_queries',0) for r in receipts),
                executed_learner=sum(r['summary']['counts'].get('executed_learner',0) for r in receipts),
                executed_teacher_mixture=sum(r['summary']['counts'].get('executed_teacher',0) for r in receipts),
                forced=sum(r['summary']['counts'].get('forced',0) for r in receipts),
                first50=read(bulk/'rounds'/f'round-{round_index}'/'first-50.json')),
            prepared=bool(prepared),branches=branches,references=references))
    # Count actual draws through each branch's latest optimizer path. Selected
    # exports may be earlier; do not relabel these as selected-model exposures.
    cumulative={branch:dict(policy=0,value=0,known=True) for branch in ('A','B')}
    parent_exposure=indexed.get(parent_arm,{}).get('selected_exposures',{})
    for round_record in dagger:
        for branch_record in round_record['branches']:
            total=cumulative[branch_record['branch']];current=branch_record['local_round_exposures']
            p,v=current.get('policy_views_drawn'),current.get('value_views_drawn')
            total['known']=total['known'] and p is not None and v is not None
            if total['known']:total['policy']+=p;total['value']+=v
            branch_record['cumulative_additional_latest_policy_draws']=total['policy'] if total['known'] else None
            branch_record['cumulative_additional_latest_value_draws']=total['value'] if total['known'] else None
            parent_p,parent_v=parent_exposure.get('policy_views_drawn'),parent_exposure.get('value_views_drawn')
            branch_record['latest_path_policy_draws_including_selected_bc_parent']=(parent_p+total['policy']) if total['known'] and parent_p is not None else None
            branch_record['latest_path_value_draws_including_selected_bc_parent']=(parent_v+total['value']) if total['known'] and parent_v is not None else None
            branch_record['exposure_interpretation']='actual sampler draw counts through latest optimizer path; selected exports may be earlier'

    # Count each raw evaluation directory once; parent evaluations are reused
    # across milestones and must not be charged again merely for report reuse.
    reference=read(Path(campaign['dataset'])/'reference-teacher.json')
    evaluation_accounting=evaluation_cost_accounting(bulk/'evaluations',reference=reference)
    play_costs=evaluation_accounting['by_directory']
    allocation=jsonl(report/'allocations.jsonl');stopped=[r for r in allocation if r.get('event')=='stopped']
    stopped_ids={r['session'] for r in stopped};open_alloc=[r for r in allocation if r.get('event')=='allocated' and r['session'] not in stopped_ids]
    elapsed=sum(r.get('allocated_seconds',0) for r in stopped);units=sum(r.get('unit_upper_estimate',0) for r in stopped)
    attempts=evaluation_accounting['actual_rollout_attempts'];playseconds=evaluation_accounting['charged_worker_seconds']
    covered=evaluation_accounting['covered_panel_games']
    collectionattempts=sum(r['collection']['observed'] for r in dagger);collectionseconds=sum(r['collection']['worker_seconds'] for r in dagger)
    resource_rows=jsonl(report/'resources.jsonl')
    disk=[r['disk_free_bytes'] for r in resource_rows if isinstance(r.get('disk_free_bytes'),(int,float))]
    memory=[int(r['cgroup_memory_bytes']) for r in resource_rows if str(r.get('cgroup_memory_bytes','')).isdigit()]
    costs=dict(observed_minimum_vps_disk_free_bytes=min(disk) if disk else None,
        observed_peak_cgroup_memory_bytes=max(memory) if memory else None,
        recorded_cpu_workers=campaign.get('workers'),
        completed_t4_allocated_hours=elapsed/3600,completed_compute_unit_upper_estimate=units,
        allocation_status='complete_no_open_session' if not open_alloc else 'partial_open_allocation',
        open_task_sessions=[r['session'] for r in open_alloc],
        currently_open_allocated_seconds=sum(time.time()-r['allocation_epoch'] for r in open_alloc),
        budget_t4_hours=campaign.get('max_gpu_seconds',21600)/3600,budget_compute_units=campaign.get('max_compute_units',8),
        currency_cost=None,currency_reason='No currency per compute unit or VPS hour supplied',
        evaluation_attempts=attempts,evaluation_actual_rollout_attempts=attempts,
        evaluation_covered_panel_games=covered,evaluation_reused_coverage_games=evaluation_accounting['reused_panel_coverage_games'],
        evaluation_new_independent_games_from_reused_panels=0,
        evaluation_cache_imported_panels=evaluation_accounting['cache_imported_panels'],
        evaluation_worker_seconds=playseconds,evaluation_cpu_seconds=evaluation_accounting['charged_cpu_seconds'],evaluation_expected_fixed_attempts=3840,
        collection_attempts=collectionattempts,collection_worker_seconds=collectionseconds,collection_expected_fixed_attempts=1000+scope['original_round2_scheduled_games'],
        measured_evaluation_seconds_per_attempt=playseconds/attempts if attempts else None,
        measured_collection_seconds_per_attempt=collectionseconds/collectionattempts if collectionattempts else None,
        evaluation_remaining_worker_seconds_forecast=max(0,3840-covered)*playseconds/attempts if attempts else None,
        cache_accounting_interpretation=evaluation_accounting['interpretation'],
        collection_requested_attempts=1000+scope['expected_round2_observed_games'],
        collection_remaining_worker_seconds_forecast=max(0,1000+scope['expected_round2_observed_games']-collectionattempts)*collectionseconds/collectionattempts if collectionattempts else None,
        original_unattempted_collection_games=1000+scope['original_round2_scheduled_games']-collectionattempts,
        forecast_assumptions='One frozen CPU worker; observed attempted-game mix and contention retained, no startup/transfer reserve included; not a guaranteed deadline',
        by_evaluation_directory=play_costs,
        fit_timed_update_seconds=sum(r['measured_timed_updates']*(r['step_seconds_mean'] or 0) for r in curves),
        timed_update_coverage=sum(r['measured_timed_updates'] for r in curves),
        timing_warning='GPU allocation includes setup/validation/transfers/retries. Fit step timings are nested inside that allocation and are not additive exclusive cost.')
    bc_complete=all(r['fit_updates']==20000 and r['live']['depth-2']['attempts']==256 for r in bc_rows)
    selected_d1=[r['arm'] for r in bc_rows if r['live']['depth-1']['attempts']==256]
    dagger_complete=all(all(b['latest_local_update']==5000 for b in r['branches']) and
                        all(r['references'][f'depth-{depth}'][name]['attempts']==256 for depth in ((2,) if r['round']==1 else (2,1)) for name in ('parent','A','B'))
                        and r['collection']['observed']==r['collection']['requested_observed_target']
                        and (0<r['collection']['accepted']<=r['collection']['requested_accepted_target'] if scope.get('scope_kind')=='matched_replication_fixed_prefix' else r['collection']['accepted']==r['collection']['requested_accepted_target']) for r in dagger)
    metric_history_complete=all(r['metric_points_observed']==r['expected_metric_points'] and r['selected_metrics'] is not None for r in bc_rows) and all(b['metric_points_observed']==5 and b['selected_metrics'] is not None for r in dagger for b in r['branches'])
    collection_target_complete=all(r['collection']['accepted']==1000 for r in dagger)
    requested_accounted=bc_complete and len(selected_d1)==2 and dagger_complete and not open_alloc
    schedules_accounted=requested_accounted and all(r['collection']['observed']==r['collection']['scheduled'] for r in dagger)
    declared_collection_target_complete=all(r['collection']['accepted']==r['collection']['scheduled'] for r in dagger)
    complete=requested_accounted and metric_history_complete
    data=dict(campaign=campaign['id'],generated_epoch=time.time(),complete=complete,
        status=('complete_user_revised_current_data_scope' if scope['revised'] else 'complete_declared_matched_replication_scope' if scope.get('scope_kind')=='matched_replication_fixed_prefix' else 'complete_executed_receipts') if complete else 'partial_unmeasured_cells_retained',
        collection_scope=scope,all_requested_work_accounted=requested_accounted,
        round1_server_recovery=read(report/'round-1-server-recovery-probe.json'),
        metric_history_complete=metric_history_complete,all_scheduled_work_accounted=schedules_accounted,
        all_collection_targets_1000_accepted=collection_target_complete,all_declared_collection_targets_accepted=declared_collection_target_complete,
        bc=bc_rows,bc_comparisons=comparisons,dagger=dagger,learning_curves=curves,
        phase_action_value=subgroups,action_family_confusion=confusion,costs=costs,
        source_metric_hashes=source_hashes,analysis_source_sha256=sha(__file__),
        interpretation=dict(selection='All results conditional on original-development excess-CE checkpoint selection and frozen development play panels',
            value='Original held-out outcomes are teacher continuation, not calibrated learner rollout win probabilities',
            teacher='Depth two remains an audited reference, not proven stronger than depth one',
            repeated_seed='Two full-data BC seeds describe observed sensitivity; one controlled DAgger seed does not establish stability',
            causal_scope='A vs B controls extra optimizer updates on original BC; it does not isolate learner states from any fresh labels',
            scaling='An improving supervised curve does not prove competitive play or architecture insufficiency'))
    save(out/'analysis.json',data)
    csv_rows(out/'learning-curves.csv',curves);csv_rows(out/'phase-action-value.csv',subgroups);csv_rows(out/'action-family-confusion.csv',confusion)
    csv_rows(out/'bc-selected.csv',[{k:v for k,v in r.items() if k not in ('live','selected_metrics','latest_exposures','selected_exposures')}|{'metrics':r['selected_metrics'],'latest_exposures':r['latest_exposures']} for r in bc_rows])
    csv_rows(out/'dagger-exposures.csv',[dict(round=r['round'],branch=b['branch'],latest_total_update=b['latest_total_update'],selected_total_update=b['selected_total_update'],cumulative_additional_policy_draws=b['cumulative_additional_latest_policy_draws'],cumulative_additional_value_draws=b['cumulative_additional_latest_value_draws'],latest_path_policy_draws_including_selected_bc_parent=b['latest_path_policy_draws_including_selected_bc_parent'],**b['local_round_exposures']) for r in dagger for b in r['branches']])
    plots_result=plot_curves(curves,bc_rows,comparisons,out) if plots else dict(status='not_requested')
    save(out/'plots.json',plots_result)
    text=render(data,plots_result)
    (out/'analysis-supplement.md').write_text(text)
    if append_findings:
        target=report/'findings.md';prior=target.read_text() if target.exists() else ''
        start='<!-- BEGIN OFFLINE ANALYSIS SUPPLEMENT -->';end='<!-- END OFFLINE ANALYSIS SUPPLEMENT -->'
        if start in prior:
            before,rest=prior.split(start,1);_,after=rest.split(end,1);prior=before.rstrip()+after
        target.write_text(prior.rstrip()+'\n\n'+start+'\n'+text+'\n'+end+'\n')
    return dict(status=data['status'],complete=complete,out=str(out),plots=plots_result,
                metric_points=len(curves),phase_action_rows=len(subgroups),evaluation_attempts=attempts,evaluation_covered_panel_games=covered,evaluation_reused_coverage_games=evaluation_accounting['reused_panel_coverage_games'],collection_attempts=collectionattempts)


def render(data,plots):
    rows=['# Offline learning and performance supplement','',
        f"Evidence status: **{data['status']}**. Unmeasured cells remain unmeasured; missing selected metrics are never replaced with latest metrics.",'',
        '| BC arm | Fit / selected updates | Selected dev excess CE | Dev minus train CE | Dev agreement | BCE minus VP baseline | D2 attempted wins |',
        '|---|---:|---:|---:|---:|---:|---:|']
    scope=data.get('collection_scope',{})
    if scope.get('revised'):
        rows[3:3]=[f"User-revised scope: round-two collection stopped at {scope['expected_round2_accepted_games']} accepted / {scope['expected_round2_observed_games']} observed games. The original schedule remains 1,000; {scope['unattempted_games']} games were left unattempted by explicit user instruction. Current-data completion does not mean the original 1,000-game round-two target was met. Both final 5,000-update A/B refits and all 256-game reference panels remain required.",'']
    if scope.get('scope_kind')=='matched_replication_fixed_prefix':
        rows[3:3]=[f"Declared future replication scope: round one schedules 1,000 attempts and round two schedules {scope['original_round2_scheduled_games']} attempts on fixed board IDs 0 through {scope['original_round2_scheduled_games']-1}, frozen before collection. This matches primary campaign `{scope['source_campaign']}` retained count, whose own original round-two schedule remains 1,000 with {scope['source_primary_unattempted_games']} unattempted. Primary counts prove the cap only; actual new replication counts below come exclusively from its own receipts. Failed/truncated jobs stay counted without replacements.",'']
    for r in data['bc']:
        m=r['selected_metrics'] or {};live=r['live']['depth-2']
        rows.append(f"| {r['arm']} | {r['fit_updates']} / {r['selected_update']} | {_number(r['selected_excess_ce'])} | {_number(m.get('excess_ce_gap'))} | {_number(m.get('development_agreement'))} | {_number(m.get('value_bce_minus_vp'))}{' (untrained head)' if not r['value_trained'] else ''} | {live['wins']}/{live['attempts']} ({live['status']}) |")
    rows+=['','Negative BCE-minus-baseline means lower held-out BCE than that baseline. This is a teacher-continuation diagnostic. The policy-only value head is untrained; it is not a planning evaluator. Selected and latest sampler exposures are separate in `analysis.json`. All five fits have the same admitted update budget, but their selected checkpoints can have different update/exposure counts.','',
        '| Paired BC comparison | D2 win difference | Board-paired 95% interval | Paired games | Evidence |',
        '|---|---:|---|---:|---|']
    for name,item in data['bc_comparisons'].items():
        v=item['depth_two'];rows.append(f"| {name} | {_number(v.get('difference'))} | {v.get('board_bootstrap95','unmeasured')} | {v['paired_games']} | {v['status']} |")
    rows+=['','These intervals resample board clusters and keep both seats together. Errors/truncations count as nonwins. They condition on chosen checkpoints and do not account for development selection or multiple comparisons. A two-seed BC difference is descriptive sensitivity, not a DAgger replication.','',
        '| Round / branch | Latest total / selected total updates | Local policy / value draws | Actual policy DAgger fraction | D2 wins | D1 wins |',
        '|---|---:|---:|---:|---:|---:|']
    for r in data['dagger']:
        for b in r['branches']:
            e=b['local_round_exposures'];d2,d1=b['live']['depth-2'],b['live']['depth-1']
            rows.append(f"| {r['round']} / {b['branch']} | {b['latest_total_update']} / {b['selected_total_update']} | {e.get('policy_views_drawn','unmeasured')} / {e.get('value_views_drawn','unmeasured')} | {_number(e.get('policy_dagger_fraction'))} | {d2['wins']}/{d2['attempts']} | {d1['wins']}/{d1['attempts']} |")
    rows+=['','The common parent is the selected full-data joint BC checkpoint. Each branch adds 5,000 updates per round from the latest optimizer state; a selected export may remain an earlier candidate. Total update counts therefore start at the selected parent, not automatically at the BC fit\'s last 20,000 updates. Round exposure counts come from sampler receipts, not dataset-size ratios.','',
        '| Round / reference | Parent wins | A wins | B wins | B minus A | Board-paired 95% interval |',
        '|---|---:|---:|---:|---:|---|']
    for r in data['dagger']:
        for ref,values in r['references'].items():
            # Round-one D1 was not scheduled; retain its unmeasured status.
            diff=values['B_minus_A']
            rows.append(f"| {r['round']} / {ref} | {values['parent']['wins']}/{values['parent']['attempts']} | {values['A']['wins']}/{values['A']['attempts']} | {values['B']['wins']}/{values['B']['attempts']} | {_number(diff.get('difference'))} | {diff.get('board_bootstrap95','unmeasured')} |")
    rows+=['','Round-one D1 branch panels are unscheduled, not failures. Mixture collection wins are not post-refit win rates. A-vs-B controls additional updates on original BC; it does not distinguish learner states from collecting any fresh labeled examples. Original development value labels remain teacher-continuation outcomes.','']
    c=data['costs'];rows+=[f"Measured completed allocation: {c['completed_t4_allocated_hours']:.3f} T4 hours, {c['completed_compute_unit_upper_estimate']:.3f} estimated units; open owned sessions: {len(c['open_task_sessions'])}. Costs remain partial while a session is open. Currency cost is unpriced because unit/VPS tariffs were not supplied.",
        f"Evaluation coverage: {c['evaluation_covered_panel_games']}/3840 scheduled panel games, comprising {c['evaluation_actual_rollout_attempts']} actual rollout attempts and {c['evaluation_reused_coverage_games']} validated cached panel outcomes. Cached panels contribute zero new independent games; original game CPU/time is charged once. Each performance comparison retains its original 256-outcome denominator without pooling or confidence inflation. Collection attempts: {c['collection_attempts']}/{c['collection_expected_fixed_attempts']} declared schedule. Evaluation worker seconds/actual attempt: {_number(c['measured_evaluation_seconds_per_attempt'],2)}; collection: {_number(c['measured_collection_seconds_per_attempt'],2)}. Remaining forecasts in `analysis.json` use uncovered panel coverage and the observed one-worker execution rate; they exclude a new failure/transport reserve.",'',
        'Per-phase/action-family support, error rates, CE and training gaps are in `phase-action-value.csv`; value phases also include BCE/Brier/ECE and VP/constant-baseline differences. Action-family confusions are separate. Group errors are descriptive, not evidence of a specific economic failure without replay review.']
    if plots.get('status')=='generated':rows+=['',f"Learning/performance plots: [{Path(plots['png']).name}]({Path(plots['png']).name}), [{Path(plots['svg']).name}]({Path(plots['svg']).name})."]
    else:rows+=['',f"Plot status: {plots['status']}."]
    recovery=data.get('round1_server_recovery')
    if recovery:
        rows+=['',f"Actual round-one server-artifact recovery probe: {'passed' if recovery.get('passed') else 'not passed'}; see `round-1-server-recovery-probe.json` for both branches' artifact identities, preserved optimizer steps, exact next CPU update and selected-export parity."]
    if data['complete']:
        rows+=['','All requested current-data fitting and evaluation evidence is complete.' if scope.get('revised') else 'All scheduled fitting and evaluation evidence is complete.']
    else:
        rows+=['','Recommendation remains provisional until the requested fitting/evaluation receipts and full metric history are complete.']
    if scope.get('scope_kind')=='matched_replication_fixed_prefix':
        rows+=['',f"This is the separately declared matched second-seed comparison; source-primary counts are provenance only. This campaign currently has {data['costs']['collection_attempts']} own collection receipts; an unstarted campaign has zero, regardless of the primary count. Interpret these receipts alongside the primary comparison without an unsupported across-seed stability claim."]
    else:
        rows+=['','The second-seed DAgger replication remains outside this first comparison.']
    rows+=['','No result here establishes learned-value planning quality, four-player transfer, or teacher depth-two superiority. Independent confirmation and the final 10,000-game benchmark are not executed by this analysis.','']
    return '\n'.join(rows)


def self_test():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        a=[dict(board_id=b,seat=s,episode_seed=100+b*2+s,planning_seed=200+b*2+s,status='win' if s else 'error') for b in range(2) for s in (0,1)]
        same=paired(a,list(reversed(a)),expected=4)
        assert same['status']=='complete_fixed_panel' and same['difference']==0 and same['board_bootstrap95']==[0.,0.]
        assert paired(a,a[:1],expected=4)['status']=='partial_descriptive_only'
        counts=dict(policy_natural=75,policy_balanced_capped4=25,value_episode_natural=100,**{'policy_source:dagger':10,'policy_source:expert_bc':90})
        e=exposures(dict(sample_counts=counts),dict(value_coefficient=0))
        assert e['policy_views_drawn']==100 and e['value_optimization_exposures']==0 and e['policy_dagger_fraction']==.1
        metric=dict(update=2000,development={},sample_counts={})
        save(root/'metrics.json',metric)
        selected,reason=_selection_metric(root,dict(update=1000),metric_history(root))
        assert selected is None and reason=='selected_metric_history_not_yet_retrieved'
        save(root/'campaign.json',dict(id='synthetic-analysis-only',bulk=str(root/'bulk'),dataset='synthetic',packed='synthetic'))
        result=generate(root,root/'out',plots=False)
        assert not result['complete'] and result['evaluation_attempts']==0
        assert 'unmeasured' in (root/'out/analysis-supplement.md').read_text()
    return dict(passed=True,synthetic_only=True)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--report');parser.add_argument('--out');parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--append-findings',action='store_true');parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:result=self_test()
    else:
        if not args.report:parser.error('--report required')
        result=generate(args.report,args.out,plots=not args.no_plots,append_findings=args.append_findings)
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
