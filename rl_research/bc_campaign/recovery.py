"""Read-only validation of completed CPU stages; never runs or republishes games.

Summary wall times and every existing byte remain unchanged. The immutable game
receipts, source/seed identities and pure aggregate checks establish cache reuse.
Telemetry cache admission additionally checks acknowledged receipt fingerprints.
"""
from __future__ import annotations
from pathlib import Path
import json
import torch
from rl_research.bc_dagger_stage1 import core,teacher
from rl_research.bc_production_training.data import sha
from . import evaluation


class TelemetryPending(RuntimeError):
    """Completed gameplay exists; only receipt tracking needs recovery."""


def read(path):return json.loads(Path(path).read_text())


def validate_completed_panel(checkpoint,panel,dataset,out,*,depth=2,options=None,
                             expected_source_sha256=None,expected_hashes=None):
    """Return the unchanged saved summary, None for partial work, reject mutation."""
    checkpoint,panel,dataset,out=map(Path,(checkpoint,panel,dataset,out))
    identity_path=out/'identity.json';summary_path=out/'summary.json'
    present=list(out.glob('game-*.json')) if out.exists() else []
    if not identity_path.exists():
        if present or summary_path.exists():raise ValueError('Panel identity missing from existing evaluation')
        return None
    games=evaluation.validate_panel(read(panel),dataset)
    if len(games)!=256:raise ValueError('Completed campaign panel requires exactly 256 fixed games')
    if read(dataset/'reference-teacher.json')['sha256']!=teacher.TEACHER_HASH:raise ValueError('Teacher source changed')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    core.validate_contract(state['contract'])
    if state.get('teacher_hash')!=teacher.TEACHER_HASH:raise ValueError('Checkpoint teacher changed')
    opts=dict(depth=depth,teacher_deadline=30.,max_actions=20000,max_turns=1000,max_game_seconds=None)
    if options:opts.update(options)
    if opts['depth']!=depth:raise ValueError('Inconsistent requested depth')
    expected=dict(version=evaluation.VERSION,evaluation_source_sha256=expected_source_sha256 or sha(evaluation.__file__),
        checkpoint_sha256=sha(checkpoint),panel_sha256=sha(panel),boards_sha256=sha(dataset/'boards.json'),
        source_jobs_sha256=sha(dataset/'jobs.jsonl'),depth=depth,teacher_hash=teacher.TEACHER_HASH,
        contract=core.CONTRACT,actor='greedy masked; lowest semantic ID exact ties',options=opts,
        value_trained=state.get('value_trained'))
    del state
    identity=read(identity_path)
    if identity!=expected:raise ValueError('Completed panel identity changed')
    if expected_hashes:
        for name,digest in expected_hashes.items():
            if sha(out/name)!=digest:raise ValueError('Frozen completed-panel file changed: '+name)
    expected_paths={out/f'game-{i:03d}.json' for i in range(256)}
    if set(present)-expected_paths:raise ValueError('Unexpected game receipts outside fixed panel')
    rows=[]
    for i,entry in enumerate(games):
        path=out/f'game-{i:03d}.json'
        if not path.exists():continue
        row=read(path)
        if row.get('identity')!=identity or row.get('game_id')!=evaluation._job_id(entry) or any(row.get(k)!=v for k,v in entry.items()):
            raise ValueError('Immutable game receipt identity changed: '+str(path))
        if row.get('status') not in ('win','loss','error','truncation'):raise ValueError('Invalid fixed-attempt outcome')
        if row['status'] in ('win','loss') and (row.get('terminal') is not True or row.get('win')!=(row['status']=='win')):
            raise ValueError('Terminal receipt outcome changed')
        rows.append(row)
    if not summary_path.exists():return None
    summary=read(summary_path)
    if summary.get('identity')!=identity:raise ValueError('Completed summary identity changed')
    if not summary.get('complete'):
        return None
    if len(rows)!=256 or summary.get('attempted_games')!=256 or summary.get('pending_games')!=0 or summary.get('scheduled_games')!=256:
        raise ValueError('Completed panel has missing fixed game receipts')
    if summary.get('results')!=rows:raise ValueError('Summary differs from immutable game receipts')
    pure=evaluation.summarize(rows,256,workers=summary['workers'],session_seconds=summary['session_seconds'])
    if any(summary.get(k)!=v for k,v in pure.items()):raise ValueError('Completed summary aggregate changed')
    if summary.get('checkpoint')!=str(checkpoint) or summary.get('panel')!=str(panel):raise ValueError('Completed summary source paths changed')
    return summary


def telemetry_synced(report,c,source,name,summary):
    """Read-only proof that exactly these receipts were server-acknowledged."""
    from .telemetry import VERSION,PROVENANCE_KEYS,digest
    source=Path(source).resolve();out=Path(report)/'cpu-tracking'/name
    if not all((out/n).exists() for n in ('status.json','identity.json','server-ack.json')):return False
    signature=dict(source=str(source),kind='evaluation',name=name,group=c['group'],entity=c.get('entity'),
                   project=c.get('project','tinysettler-bc'),scheduled_games=256,baseline_source=None)
    identity=dict(signature,version=VERSION,id=digest(signature)[:16]);status=read(out/'status.json')
    if status.get('state')!='synced' or status.get('receipt_count')!=256 or status.get('delivery',{}).get('pending')!=0:return False
    if read(out/'identity.json')!=identity or status.get('identity')!=identity:return False
    events=sorted((out/'events').glob('*.json'))
    if not events or len(events)!=status.get('observed_events'):return False
    last=read(events[-1]);snap=last['snapshot'];ack=set(read(out/'server-ack.json')['indices'])
    if not set(range(1,len(events)+1))<=ack or last['index']!=len(events):return False
    fingerprints={p.name:sha(p) for p in sorted(source.glob('game-*.json'))}
    fingerprints['summary.json']=sha(source/'summary.json')
    provenance={k:v for k,v in summary['identity'].items() if k in PROVENANCE_KEYS}
    return (snap.get('complete') is True and snap.get('receipt_count')==256
            and snap.get('source_receipt_hashes')==fingerprints and snap.get('fingerprint')==digest(fingerprints)
            and snap.get('provenance')==provenance)


def _panel(report,c,checkpoint,panel,dataset,out,depth,name,require_synced):
    summary=validate_completed_panel(checkpoint,panel,dataset,out,depth=depth)
    if summary is None:raise ValueError('Completed stage has a partial or missing panel: '+str(out))
    if require_synced and not telemetry_synced(report,c,out,name,summary):
        raise TelemetryPending('Completed panel telemetry needs sync without gameplay: '+name)
    return summary


def verify_completed_bc_screen(report,*,require_synced=True):
    from .cpu_stages import context,fit_artifacts,ARMS
    report,c,bulk,dataset=context(report);path=report/'bc-screen.json'
    if not path.exists():return None
    receipt=read(path)
    if receipt.get('state')!='complete':return None
    panel=report/'configs/play-panel.json';out=bulk/'evaluations/bc';summaries={};metadata={}
    for arm in ARMS:
        metadata[arm]=fit_artifacts(bulk/'fits'/arm,20000)
        if metadata[arm] is None:raise ValueError('Completed BC stage lacks verified fit: '+arm)
        summaries[arm]=_panel(report,c,metadata[arm]['export'],panel,dataset,out/arm/'depth-2',2,'screen-'+arm+'-depth-2',require_synced)
    ranking=evaluation.rank_arms(summaries,metadata,ARMS)
    if receipt['ranking']!=ranking or receipt['depth_one_shortlist']!=ranking[:2]:raise ValueError('Frozen BC screening ranking changed')
    for arm in ranking[:2]:
        _panel(report,c,metadata[arm]['export'],panel,dataset,out/arm/'depth-1',1,'screen-'+arm+'-depth-1',require_synced)
    parent=evaluation.rank_arms(summaries,metadata,('bc-9k','bc-9k-repeat'))[0]
    expected_parent=dict(arm=parent,**metadata[parent],selection_rule=c['parent_selection'],screen_panel_sha256=sha(panel))
    if receipt['parent']!=expected_parent or read(report/'parent.json')!=expected_parent or receipt['panel_sha256']!=sha(panel):
        raise ValueError('Frozen BC parent checkpoint/provenance changed')
    if receipt['depth_two']!={a:{k:v for k,v in summaries[a].items() if k!='results'} for a in ARMS}:
        raise ValueError('BC stage summary differs from unchanged completed panels')
    paired={a:evaluation.paired_difference(summaries[a]['results'],summaries['bc-9k']['results']) for a in ARMS}
    if receipt['paired_to_bc9k']!=paired:raise ValueError('BC paired result changed')
    return receipt


def milestone_result(round_index,panel,parent,arms):
    """Pure reconstruction with the exact original milestone result schema."""
    refs={}
    for depth in ((2,) if round_index==1 else (2,1)):
        p=parent[depth];a=arms[depth]
        refs[f'depth-{depth}']=dict(parent=p,A=a['A'],B=a['B'],
            A_minus_parent=evaluation.paired_difference(a['A']['results'],p['results']),
            B_minus_parent=evaluation.paired_difference(a['B']['results'],p['results']),
            B_minus_A=evaluation.paired_difference(a['B']['results'],a['A']['results']))
    return dict(round=round_index,panel_sha256=sha(panel),references=refs,
        interpretation='Post-refit checkpoints on paired development games; mixture rollout wins are collection diagnostics')


def compact_milestone(result):
    return dict(round=result['round'],panel_sha256=result['panel_sha256'],references={
        ref:{k:({a:b for a,b in v.items() if a!='results'} if k in ('parent','A','B') else v) for k,v in stats.items()}
        for ref,stats in result['references'].items()})


def verify_completed_dagger_round(report,round_index,*,require_synced=True):
    from .cpu_stages import context,fit_artifacts
    if round_index not in (1,2):raise ValueError('Only two authorized rounds')
    report,c,bulk,dataset=context(report);path=report/f'round-{round_index}-evaluation.json'
    if not path.exists():return None
    parent=read(report/'parent.json');panel=report/'panels/dagger-development.json';out=bulk/'evaluations/dagger'
    parent_state=torch.load(parent['export'],map_location='cpu',weights_only=False);core.validate_contract(parent_state['contract']);del parent_state
    if sha(parent['export'])!=parent['export_sha256']:raise ValueError('Common parent selected export changed')
    selected={branch:fit_artifacts(bulk/'refits'/f'round-{round_index}'/branch,5000) for branch in ('A','B')}
    if any(v is None for v in selected.values()):raise ValueError('Completed milestone lacks verified branch refits')
    parents={};arms={}
    for depth in ((2,) if round_index==1 else (2,1)):
        parents[depth]=_panel(report,c,parent['export'],panel,dataset,out/'common-parent'/f'depth-{depth}',depth,f'dagger-parent-depth-{depth}',require_synced)
        arms[depth]={branch:_panel(report,c,selected[branch]['export'],panel,dataset,out/f'round-{round_index}'/branch/f'depth-{depth}',depth,f'dagger-round-{round_index}-{branch}-depth-{depth}',require_synced) for branch in ('A','B')}
    expected=milestone_result(round_index,panel,parents,arms)
    if read(path)!=compact_milestone(expected):raise ValueError('Completed milestone pairing/checkpoint summary changed')
    raw=out/f'round-{round_index}/evaluation-summary.json'
    if not raw.exists() or read(raw)!=expected:raise ValueError('Completed milestone raw result changed or missing')
    return read(raw)
