"""CPU orchestration fixtures; all gameplay, tracking and packing are mocked."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from . import cpu_stages as s
from .collection import save,sha


class CpuStageTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.report=self.root/'report';self.bulk=self.root/'bulk';self.data=self.root/'data';self.pack=self.root/'pack'
        for p in (self.report,self.bulk,self.data,self.pack):p.mkdir()
        self.c=dict(id='fixture',group='fixture-group',bulk=str(self.bulk),report=str(self.report),dataset=str(self.data),packed=str(self.pack),workers=1,parent_selection=['wins','CE','name'])
        save(self.report/'campaign.json',self.c);save(self.report/'configs/play-panel.json',dict(games=[]))
    def tearDown(self):self.tmp.cleanup()
    def fit(self,arm,score=.5):
        folder=self.bulk/'fits'/arm;folder.mkdir(parents=True)
        for n in ('best-export.pt','latest.pt','checkpoint-001000.pt'):(folder/n).write_bytes(n.encode())
        save(folder/'best.json',dict(update=1000,excess_ce=score));save(folder/'progress.json',dict(updates=20000))
        files={k:dict(sha256=sha(folder/n)) for k,n in [('best-export.pt','best-export.pt'),('best-checkpoint.pt','checkpoint-001000.pt'),('checkpoint.pt','latest.pt')]}
        save(folder/'recovery-verified.json',dict(update=20000,selected_update=1000,files=files))
        return folder

    def test_screen_waits_durability_then_ranks_frozen_parent(self):
        waiting=s.screen_ready(self.report,wait=False)
        self.assertEqual(waiting['state'],'waiting');self.assertEqual(waiting['completed'],[])
        wins={'bc-1k':70,'bc-3k':65,'bc-9k':60,'bc-9k-repeat':60,'bc-9k-policy-only':80}
        for arm in s.ARMS:self.fit(arm,.3 if arm=='bc-9k-repeat' else .5)
        calls=[]
        def evaluate(report,c,checkpoint,panel,dataset,out,depth,name):
            arm=Path(checkpoint).parent.name;calls.append((arm,depth))
            return dict(attempted_games=256,pending_games=0,wins=wins[arm],results=[])
        with patch.object(s,'_evaluate',side_effect=evaluate),patch.object(s.evaluation,'paired_difference',return_value=dict(difference=0)):
            result=s.screen_ready(self.report,wait=False)
        self.assertEqual(result['parent']['arm'],'bc-9k-repeat')
        self.assertEqual(result['depth_one_shortlist'],['bc-9k-policy-only','bc-1k'])
        self.assertEqual(len(calls),7);self.assertEqual(sum(d==2 for a,d in calls),5)
        folder=self.bulk/'fits/bc-9k';(folder/'best-export.pt').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'artifact changed'):s.fit_artifacts(folder,20000)

    def test_open_gpu_blocks_collection(self):
        (self.report/'allocations.jsonl').write_text(json.dumps(dict(event='allocated',session='owned'))+'\n')
        with self.assertRaisesRegex(RuntimeError,'stop owned GPU'):s.prepare_dagger_round(self.report,1)

    def test_prepared_receipt_exact_resume_and_mutation_rejection(self):
        save(self.report/'bc-screen.json',dict(state='complete'))
        source=self.root/'immutable';source.write_text('same')
        expected=dict(round=1,status='prepared',files={str(source):sha(source)})
        save(self.report/'round-1-prepared.json',expected)
        with patch.object(s.collection,'collect_round',side_effect=AssertionError('must reuse')):
            self.assertEqual(s.prepare_dagger_round(self.report,1),expected)
        source.write_text('changed')
        with self.assertRaisesRegex(ValueError,'changed'):s.prepare_dagger_round(self.report,1)

    def test_prepare_round_collection_admission_and_latest_vs_selected_recipes(self):
        save(self.report/'bc-screen.json',dict(state='complete'))
        boards=[dict(id=i,sha256=f'board{i}') for i in range(1000)];save(self.data/'boards.json',dict(boards=boards))
        save(self.pack/'manifest.json',dict(episodes=[dict(episode_id='train'),dict(episode_id='dev')]))
        save(self.report/'configs/subset-9000.json',dict(episode_indices=[0],development_indices=[1]))
        parentdir=self.bulk/'parent';parentdir.mkdir()
        selected=parentdir/'selected.pt';torch.save(dict(code_sha256='fixed-code'),selected)
        export=parentdir/'best-export.pt';export.write_bytes(b'export');selection=parentdir/'best.json';save(selection,dict(update=2000,excess_ce=.5))
        parent=dict(arm='bc-9k',checkpoint=str(selected),checkpoint_sha256=sha(selected),export=str(export),export_sha256=sha(export),selection=str(selection),selection_sha256=sha(selection))
        save(self.report/'parent.json',parent)
        def panel(dataset,out,namespace,**kw):save(out,dict(namespace=namespace,games=[]))
        def registry(*a,**kw):
            root=Path(kw['out']);root.mkdir(parents=True);(root/'seeds.u64').write_bytes((123).to_bytes(8,'little'))
            save(root/'registry.json',dict(sources={},file=dict(path=str(root/'seeds.u64'),sha256=sha(root/'seeds.u64'))));return {123}
        seen=[]
        def collect(boards,checkpoint,out,**kw):
            seen.append(kw['stop_after_accepted']);n=50 if kw['stop_after_accepted'] else 1000
            receipts=[dict(accepted=i!=999,job=dict(board_id=i,seat=i%2),shard=f'/fake/{i}',summary={}) for i in range(n)]
            save(Path(out)/'collection-manifest.json',dict(receipts=receipts))
            return dict(observed_games=n,accepted_games=n if n==50 else 999,newly_charged_seconds=1,all_scheduled_accounted=n==1000,scheduled_games=1000,accepted_shards=[],rejected_receipts=[])
        def pack(receipts,out,**kw):
            self.assertEqual(len(receipts),999);self.assertEqual(len(kw['expected_jobs']),999)
            save(Path(out)/'manifest.json',dict(incoming_policy_hash=parent['export_sha256']))
        def composite(base,deltas,out):save(Path(out)/'manifest.json',dict(components=[dict(path=str(base))]+[dict(path=str(d)) for d in deltas]))
        class FakeComposite:
            def __init__(obj,path,**kw):obj.identity=sha(Path(path)/'manifest.json');obj.manifest=s.read(Path(path)/'manifest.json')
            def close(obj):pass
        def subset(data):
            train=[0] if len(data.manifest['components'])==1 else [0,2]
            return dict(episode_indices=train,development_indices=[1],packed_manifest_sha256=data.identity)
        with patch.object(s.evaluation,'freeze_panel',side_effect=panel),patch.object(s.collection,'collision_registry',side_effect=registry),patch.object(s,'monitored',side_effect=lambda report,c,source,kind,name,operation,scheduled_games:operation()),patch.object(s.collection,'collect_round',side_effect=collect),patch.object(s,'pack_delta',side_effect=pack),patch.object(s,'create_composite',side_effect=composite),patch.object(s,'Composite',FakeComposite),patch.object(s,'training_subset',side_effect=subset):
            result=s.prepare_dagger_round(self.report,1)
        self.assertEqual(seen,[50,None]);self.assertEqual(result['accepted_games'],999);self.assertEqual(result['rejected_games'],1)
        self.assertFalse(s.read(self.report/'round-1-admission.json')['target_complete'])
        for branch in ('A','B'):
            config=s.read(result['recipes'][branch]['config']);self.assertEqual(config['updates'],5000)
            self.assertEqual(config['batch_size'],1024);self.assertEqual(config['continuation']['parent_checkpoint_sha256'],sha(selected))
        self.assertEqual(result['recipes']['A']['parent_checkpoint'],result['recipes']['B']['parent_checkpoint'])

    def test_milestone_wraps_each_reference_and_builds_pairings_without_re_evaluation(self):
        save(self.report/'parent.json',dict(export='/parent.pt'))
        save(self.report/'panels/dagger-development.json',dict(games=[]))
        fake=dict(export='/selected.pt')
        summary=dict(attempted_games=256,pending_games=0,wins=3,results=[],session_seconds=1234.)
        with patch.object(s,'fit_artifacts',return_value=fake),patch.object(s,'_evaluate',return_value=summary) as evaluate,patch.object(s.evaluation,'evaluate_dagger_milestone',side_effect=AssertionError('must not republish cached panels')),patch.object(s.evaluation,'paired_difference',return_value=dict(difference=0)):
            result=s.evaluate_dagger_round(self.report,2)
        self.assertEqual(evaluate.call_count,6)
        self.assertEqual(set(result['references']),{'depth-2','depth-1'})
        self.assertEqual(result['references']['depth-2']['A']['session_seconds'],1234.)
        small=s.read(self.report/'round-2-evaluation.json');self.assertNotIn('results',small['references']['depth-2']['A'])

    def test_completed_stage_resume_is_read_only(self):
        saved=dict(state='complete',receipt='unchanged');save(self.report/'bc-screen.json',saved)
        before=(sha(self.report/'bc-screen.json'),(self.report/'bc-screen.json').stat().st_mtime_ns)
        with patch.object(s.recovery,'verify_completed_bc_screen',return_value=saved) as verify,patch.object(s,'_evaluate',side_effect=AssertionError('must not evaluate completed stage')):
            self.assertEqual(s.screen_ready(self.report,wait=False),saved)
            verify.assert_called_once()
        self.assertEqual(before,(sha(self.report/'bc-screen.json'),(self.report/'bc-screen.json').stat().st_mtime_ns))
        save(self.report/'parent.json',dict(export='/parent.pt'));save(self.report/'round-1-evaluation.json',dict(round=1))
        with patch.object(s,'fit_artifacts',return_value=dict(export='/selected.pt')),patch.object(s.recovery,'verify_completed_dagger_round',return_value=dict(round=1,raw=True)) as verify,patch.object(s,'_evaluate',side_effect=AssertionError('must not evaluate completed milestone')):
            self.assertEqual(s.evaluate_dagger_round(self.report,1),dict(round=1,raw=True))
            verify.assert_called_once()


if __name__=='__main__':unittest.main()
