"""Immutable CPU-cache fixtures. No gameplay, observers, network or allocation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from rl_research.bc_dagger_stage1 import core,teacher
from rl_research.bc_production_training.data import save,sha
from . import recovery,evaluation,cpu_stages
from .telemetry import Journal,snapshot


def panel_fixture(root):
    root=Path(root);data=root/'data';data.mkdir(exist_ok=True)
    save(data/'boards.json',dict(boards=[dict(id=i) for i in range(128)]))
    (data/'jobs.jsonl').write_text(''.join(json.dumps(dict(episode_seed=100000+i))+'\n' for i in range(10)))
    save(data/'reference-teacher.json',dict(sha256=teacher.TEACHER_HASH))
    panel=root/'panel.json';save(panel,dict(namespace='recovery-development-play-v1',games=[dict(board_id=i//2,seat=i%2,episode_seed=200000+i,planning_seed=300000+i) for i in range(256)]))
    return data,panel


def completed_panel(root,data,panel,*,depth=2,checkpoint=None,wall_seconds=1234.5):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    checkpoint=Path(checkpoint or root.parent/(root.name+'-export.pt'))
    if not checkpoint.exists():torch.save(dict(contract=core.CONTRACT,teacher_hash=teacher.TEACHER_HASH,value_trained=True),checkpoint)
    identity=dict(version=evaluation.VERSION,evaluation_source_sha256=sha(evaluation.__file__),checkpoint_sha256=sha(checkpoint),
        panel_sha256=sha(panel),boards_sha256=sha(Path(data)/'boards.json'),source_jobs_sha256=sha(Path(data)/'jobs.jsonl'),
        depth=depth,teacher_hash=teacher.TEACHER_HASH,contract=core.CONTRACT,actor='greedy masked; lowest semantic ID exact ties',
        options=dict(depth=depth,teacher_deadline=30.,max_actions=20000,max_turns=1000,max_game_seconds=None),value_trained=True)
    save(root/'identity.json',identity);rows=[]
    for i,entry in enumerate(json.loads(Path(panel).read_text())['games']):
        win=i%3==0
        row=dict(**entry,game_id=evaluation._job_id(entry),identity=identity,status='win' if win else 'loss',
            terminal=True,win=win,winner='RED' if win else 'BLUE',seconds=4+i*.001,actions=50,
            teacher_queries=2,teacher_queries_on_learner_turns=0,teacher_latencies=[.1,.2],root_expansions=[10,20],
            cpu_seconds=3.9,peak_rss_kib=500000,counts=dict(teacher_complete=2))
        save(root/f'game-{i:03d}.json',row);rows.append(row)
    summary=evaluation.summarize(rows,256,workers=1,session_seconds=wall_seconds)
    summary.update(identity=identity,panel=str(panel),checkpoint=str(checkpoint),newly_executed_games=256,resumed_games=0,complete=True,infrastructure_stop=None)
    save(root/'summary.json',summary)
    return checkpoint,summary


def synced_tracking(report,c,source,name):
    out=Path(report)/'cpu-tracking'/name
    signature=dict(source=str(Path(source).resolve()),kind='evaluation',name=name,group=c['group'],entity=c.get('entity'),project=c.get('project','tinysettler-bc'),scheduled_games=256,baseline_source=None)
    journal=Journal(out,signature);event=journal.observe(snapshot(source,'evaluation',256));journal.acknowledge([event['index']])
    save(out/'status.json',dict(state='synced',identity=journal.identity,receipt_count=256,delivery=dict(pending=0),observed_events=event['index']))
    return out


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.data,self.panel=panel_fixture(self.root);self.out=self.root/'evaluation'
        self.checkpoint,self.summary=completed_panel(self.out,self.data,self.panel)
        self.report=self.root/'report';self.report.mkdir();self.c=dict(group='fixture',entity='test',project='tinysettler-bc')
    def tearDown(self):self.tmp.cleanup()
    def hashes(self):return {str(p):(sha(p),p.stat().st_mtime_ns) for p in self.out.glob('*.json')}

    def test_completed_panel_cache_preserves_partial_collection_seed_registry_and_walltime(self):
        synced_tracking(self.report,self.c,self.out,'panel')
        source_hashes={str(p):sha(p) for p in self.out.glob('*.json')}
        registry=self.root/'partial-r1-registry.json';save(registry,dict(sources=source_hashes,accepted_prefix_games=141))
        registry_hash=sha(registry);before=self.hashes()
        with patch.object(cpu_stages,'monitored',side_effect=AssertionError('must not reobserve acknowledged cache')),patch.object(evaluation,'evaluate',side_effect=AssertionError('must not republish cached games')):
            for _ in range(2):
                result=cpu_stages._evaluate(self.report,self.c,self.checkpoint,self.panel,self.data,self.out,2,'panel')
                self.assertEqual(result,self.summary)
        self.assertEqual(result['session_seconds'],1234.5)
        self.assertEqual(before,self.hashes());self.assertEqual(sha(registry),registry_hash)
        self.assertTrue(all(sha(p)==h for p,h in json.loads(registry.read_text())['sources'].items()))

    def test_pending_tracking_syncs_only_cached_lambda(self):
        calls=[];before=self.hashes()
        def monitor(report,c,source,kind,name,operation,scheduled):calls.append(name);return operation()
        with patch.object(cpu_stages,'monitored',side_effect=monitor),patch.object(evaluation,'evaluate',side_effect=AssertionError('pending telemetry must not run evaluator')):
            self.assertEqual(cpu_stages._evaluate(self.report,self.c,self.checkpoint,self.panel,self.data,self.out,2,'panel'),self.summary)
        self.assertEqual(calls,['panel']);self.assertEqual(before,self.hashes())

    def test_receipt_mutation_and_source_mutation_reject(self):
        game=self.out/'game-004.json';original=game.read_bytes();bad=json.loads(original);bad['seconds']+=1;save(game,bad)
        with self.assertRaisesRegex(ValueError,'Summary differs'):recovery.validate_completed_panel(self.checkpoint,self.panel,self.data,self.out)
        game.write_bytes(original)
        identity=json.loads((self.out/'identity.json').read_text());identity['evaluation_source_sha256']='wrong';save(self.out/'identity.json',identity)
        with self.assertRaisesRegex(ValueError,'identity changed'):recovery.validate_completed_panel(self.checkpoint,self.panel,self.data,self.out)

    def test_summary_mutation_missing_receipt_and_wrong_checkpoint_reject(self):
        original=(self.out/'summary.json').read_bytes();bad=json.loads(original);bad['wins']+=1;save(self.out/'summary.json',bad)
        with self.assertRaisesRegex(ValueError,'aggregate changed'):recovery.validate_completed_panel(self.checkpoint,self.panel,self.data,self.out)
        (self.out/'summary.json').write_bytes(original)
        (self.out/'game-255.json').unlink()
        with self.assertRaisesRegex(ValueError,'missing fixed'):recovery.validate_completed_panel(self.checkpoint,self.panel,self.data,self.out)
        self.checkpoint.write_bytes(b'wrong tensor archive')
        with self.assertRaises(Exception):recovery.validate_completed_panel(self.checkpoint,self.panel,self.data,self.out)

    def test_frozen_walltime_hash_and_acknowledgment_checks(self):
        tracking=synced_tracking(self.report,self.c,self.out,'panel')
        self.assertTrue(recovery.telemetry_synced(self.report,self.c,self.out,'panel',self.summary))
        save(tracking/'server-ack.json',dict(indices=[]))
        self.assertFalse(recovery.telemetry_synced(self.report,self.c,self.out,'panel',self.summary))
        old=sha(self.out/'summary.json');bad=copy.deepcopy(self.summary);bad['session_seconds']=.01;save(self.out/'summary.json',bad)
        with self.assertRaisesRegex(ValueError,'Frozen completed-panel file changed'):
            recovery.validate_completed_panel(self.checkpoint,self.panel,self.data,self.out,expected_hashes={'summary.json':old})

    def test_partial_panel_is_resumable_not_claimed_complete(self):
        for i in range(128,256):(self.out/f'game-{i:03d}.json').unlink()
        partial=copy.deepcopy(self.summary);partial.update(complete=False,attempted_games=128,pending_games=128,results=partial['results'][:128]);save(self.out/'summary.json',partial)
        self.assertIsNone(recovery.validate_completed_panel(self.checkpoint,self.panel,self.data,self.out))

    def test_completed_dagger_stage_verifies_selected_exports_and_preserves_every_file(self):
        bulk=self.root/'bulk';bulk.mkdir();panel=self.report/'panels/dagger-development.json'
        panel.parent.mkdir();panel.write_bytes(self.panel.read_bytes())
        campaign=dict(self.c,bulk=str(bulk),dataset=str(self.data),workers=1)
        save(self.report/'campaign.json',campaign)
        out=bulk/'evaluations/dagger';parents={};arms={2:{}};selected={}
        parent_export,parent_summary=completed_panel(out/'common-parent/depth-2',self.data,panel,wall_seconds=987.6)
        parent=dict(export=str(parent_export),export_sha256=sha(parent_export));save(self.report/'parent.json',parent)
        parents[2]=parent_summary
        synced_tracking(self.report,campaign,out/'common-parent/depth-2','dagger-parent-depth-2')
        for branch in ('A','B'):
            path=out/'round-1'/branch/'depth-2'
            export,summary=completed_panel(path,self.data,panel,wall_seconds=765.4)
            selected[branch]=dict(export=str(export));arms[2][branch]=summary
            synced_tracking(self.report,campaign,path,f'dagger-round-1-{branch}-depth-2')
        expected=recovery.milestone_result(1,panel,parents,arms)
        save(out/'round-1/evaluation-summary.json',expected)
        save(self.report/'round-1-evaluation.json',recovery.compact_milestone(expected))
        watched=[*out.rglob('*.json'),self.report/'round-1-evaluation.json']
        before={str(p):(sha(p),p.stat().st_mtime_ns) for p in watched}
        def fit(folder,updates):
            self.assertEqual(updates,5000);return selected[Path(folder).name]
        with patch.object(cpu_stages,'fit_artifacts',side_effect=fit),patch.object(evaluation,'evaluate',side_effect=AssertionError('read-only stage must not play')):
            for _ in range(2):self.assertEqual(recovery.verify_completed_dagger_round(self.report,1),expected)
            self.assertEqual(before,{str(p):(sha(p),p.stat().st_mtime_ns) for p in watched})
            bad=json.loads((self.report/'round-1-evaluation.json').read_text());bad['references']['depth-2']['B_minus_A']['difference']=.5;save(self.report/'round-1-evaluation.json',bad)
            with self.assertRaisesRegex(ValueError,'pairing/checkpoint summary changed'):
                recovery.verify_completed_dagger_round(self.report,1)

    def test_completed_bc_stage_rejects_parent_or_ranking_mutation(self):
        bulk=self.root/'bulk';bulk.mkdir()
        save(self.report/'configs/play-panel.json',json.loads(self.panel.read_text()))
        campaign=dict(self.c,bulk=str(bulk),dataset=str(self.data),workers=1,parent_selection=['wins','CE','name'])
        save(self.report/'campaign.json',campaign)
        metadata={a:dict(export='/export-'+a,checkpoint_sha256='checkpoint-'+a,excess_ce=.1 if a=='bc-9k' else .2) for a in cpu_stages.ARMS}
        summaries={a:self.summary for a in cpu_stages.ARMS}
        ranking=evaluation.rank_arms(summaries,metadata,cpu_stages.ARMS)
        panel=self.report/'configs/play-panel.json'
        parent=dict(arm='bc-9k',**metadata['bc-9k'],selection_rule=campaign['parent_selection'],screen_panel_sha256=sha(panel))
        save(self.report/'parent.json',parent)
        receipt=dict(state='complete',parent=parent,ranking=ranking,depth_one_shortlist=ranking[:2],panel_sha256=sha(panel),
            depth_two={a:{k:v for k,v in self.summary.items() if k!='results'} for a in cpu_stages.ARMS},
            paired_to_bc9k={a:evaluation.paired_difference(self.summary['results'],self.summary['results']) for a in cpu_stages.ARMS})
        save(self.report/'bc-screen.json',receipt)
        before=(sha(self.report/'bc-screen.json'),(self.report/'bc-screen.json').stat().st_mtime_ns)
        with patch.object(cpu_stages,'fit_artifacts',side_effect=lambda path,n:metadata[Path(path).name]),patch.object(recovery,'_panel',return_value=self.summary) as panel_validation:
            self.assertEqual(recovery.verify_completed_bc_screen(self.report),receipt)
            self.assertEqual(panel_validation.call_count,7)
            self.assertEqual(before,(sha(self.report/'bc-screen.json'),(self.report/'bc-screen.json').stat().st_mtime_ns))
            save(self.report/'parent.json',dict(parent,checkpoint_sha256='changed'))
            with self.assertRaisesRegex(ValueError,'parent checkpoint/provenance changed'):
                recovery.verify_completed_bc_screen(self.report)

    def test_milestone_result_matches_original_pure_pairing_and_is_read_only(self):
        before=self.hashes();parents={2:self.summary};arms={2:{'A':self.summary,'B':self.summary}}
        result=recovery.milestone_result(1,self.panel,parents,arms)
        self.assertEqual(result['references']['depth-2']['B_minus_A']['difference'],0)
        self.assertEqual(result['references']['depth-2']['B_minus_A']['paired_games'],256)
        self.assertEqual(result['references']['depth-2']['parent']['session_seconds'],1234.5)
        self.assertNotIn('results',recovery.compact_milestone(result)['references']['depth-2']['parent'])
        self.assertEqual(before,self.hashes())


if __name__=='__main__':unittest.main()
