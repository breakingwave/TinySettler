"""Receipt telemetry tests; no network, credentials, training, or gameplay."""
import copy
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from rl_research.bc_production_training.data import save
from . import telemetry as tm


def game(board=0,seat=0,status='win'):
    return dict(board_id=board,seat=seat,episode_seed=100+board*2+seat,status=status,
        seconds=3.,teacher_queries=2,teacher_queries_on_learner_turns=0,
        counts=dict(teacher_complete=2,teacher_incomplete=0),teacher_latencies=[.1,.2],
        peak_rss_kib=500000,cpu_seconds=2.,actions=10,
        x=['DO_NOT_UPLOAD_RAW_OBSERVATIONS'])


def signature(source):
    return dict(source=str(source),kind='evaluation',name='arm-d2',group='campaign-fixture',
                entity='synthetic-entity',project='tinysettler-bc',scheduled_games=2,baseline_source=None)


class FakeWandb:
    def __init__(self):
        self.history=[];self.starts=[];self.finished=0;self.fail_after_finish=False
    def login(self,**kwargs):return True
    def Settings(self,**kwargs):return kwargs
    def Api(self,**kwargs):return self
    def run(self,path):
        if self.fail_after_finish and self.finished:
            self.fail_after_finish=False;raise ConnectionError('synthetic ACK outage')
        if not self.starts:raise RuntimeError('run not found')
        return SimpleNamespace(scan_history=lambda **kwargs:list(self.history))
    def init(self,**kwargs):
        self.starts.append(kwargs);outer=self
        class Run:
            summary={};url='https://example.test/synthetic-run'
            def __init__(self):self.pending=[]
            def define_metric(self,*args,**kwargs):pass
            def log(self,data,step):self.pending.append(dict(data,_step=step))
            def finish(self,exit_code=0):
                outer.history.extend(self.pending);self.pending=[];outer.finished+=1
        return Run()


class TelemetryTests(unittest.TestCase):
    def evaluation(self,root):
        source=root/'play';source.mkdir()
        save(source/'identity.json',dict(checkpoint_sha256='checkpoint',teacher_hash='teacher',
            panel_sha256='panel',depth=2,value_trained=False))
        save(source/'game-000.json',game())
        return source

    def test_snapshot_allowlist_fixed_denominator_and_independent_rng(self):
        with TemporaryDirectory() as tmp:
            source=self.evaluation(Path(tmp));save(source/'game-001.json',game(0,1,'error'))
            py=random.getstate();npstate=np.random.get_state();torchstate=torch.get_rng_state().clone()
            value=tm.snapshot(source,'evaluation',2)
            metrics=value['metrics']
            self.assertEqual(metrics['outcome/win_rate_attempted'],.5)
            self.assertEqual(metrics['outcome/errors'],1)
            self.assertEqual(metrics['teacher/queries_on_learner_turns'],0)
            self.assertTrue(value['complete'])
            self.assertNotIn('DO_NOT_UPLOAD',json.dumps(value))
            self.assertEqual(random.getstate(),py)
            self.assertEqual(np.random.get_state()[0],npstate[0]);self.assertTrue(np.array_equal(np.random.get_state()[1],npstate[1]))
            self.assertTrue(torch.equal(torch.get_rng_state(),torchstate))

    def test_collection_scope_beta_actual_selector_counts_and_rejections(self):
        with TemporaryDirectory() as tmp:
            source=Path(tmp)
            save(source/'identity.json',dict(round=1,incoming_policy_hash='policy',teacher_hash='teacher'))
            for index,accepted in enumerate((True,False)):
                summary=dict(terminal=accepted,learner_win=True if accepted else None,error=None,
                    counts=dict(teacher_queries=10,teacher_complete=10,learner_label_queries=6,
                        opponent_execution_queries=4,executed_learner=5,executed_teacher=1,forced=3,
                        phase_setup=3,action_BUILD_ROAD=2),seconds=5.)
                save(source/'games'/str(index)/'receipt.json',dict(summary=summary,accepted=accepted,
                     job=dict(board_id=index,seat=index,beta=.25,episode_seed=10+index),
                     shard='NEVER_OPEN_THIS_RAW_SHARD'))
            value=tm.snapshot(source,'collection',2);m=value['metrics']
            self.assertEqual(m['collection/accepted_games'],1)
            self.assertEqual(m['collection/rejected_games'],1)
            self.assertEqual(m['behavior/learner'],10);self.assertEqual(m['behavior/teacher'],2)
            self.assertEqual(m['teacher/learner_label_queries'],12)
            self.assertNotIn('teacher/queries_on_learner_turns',m)
            self.assertEqual(m['collection/beta'],.25)
            self.assertNotIn('NEVER_OPEN',json.dumps(value))

    def test_journal_stability_identity_and_provenance_rejection(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.evaluation(root);j=tm.Journal(root/'telemetry',signature(source))
            value=tm.snapshot(source,'evaluation',2)
            self.assertEqual(j.observe(value)['index'],1)
            self.assertEqual(j.observe(value)['index'],1)
            restored=tm.Journal(root/'telemetry',signature(source))
            self.assertEqual(restored.identity['id'],j.identity['id'])
            save(source/'game-001.json',game(0,1,'loss'))
            self.assertEqual(restored.observe(tm.snapshot(source,'evaluation',2))['index'],2)
            changed=copy.deepcopy(value);changed['provenance']['teacher_hash']='wrong'
            with self.assertRaises(ValueError):j.observe(changed)
            with self.assertRaises(ValueError):tm.Journal(root/'telemetry',dict(signature(source),group='other'))
            with self.assertRaises(ValueError):j.acknowledge({999})

    def test_source_version_and_observer_version_remain_distinct_in_wandb_config(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.evaluation(root)
            identity=tm.read(source/'identity.json')
            identity['version']='synthetic-real-provenance-version'
            save(source/'identity.json',identity)
            journal=tm.Journal(root/'telemetry',signature(source))
            journal.observe(tm.snapshot(source,'evaluation',2))
            backend=FakeWandb()
            with patch.dict(sys.modules,{'wandb':backend}):
                result=tm.WandbSink(journal).deliver()
            self.assertEqual(result['pending'],0)
            config=backend.starts[0]['config']
            self.assertEqual(config['observer_version'],tm.VERSION)
            self.assertEqual(config['version'],'synthetic-real-provenance-version')
            self.assertTrue((journal.out/'.wandb/cache').is_dir())
            self.assertTrue((journal.out/'.wandb/data').is_dir())

    def test_server_confirmed_resume_deduplicates_after_lost_ack(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.evaluation(root);j=tm.Journal(root/'telemetry',signature(source))
            j.observe(tm.snapshot(source,'evaluation',2));backend=FakeWandb();backend.fail_after_finish=True
            with patch.dict(sys.modules,{'wandb':backend}):
                sink=tm.WandbSink(j)
                with self.assertRaises(ConnectionError):sink.deliver()
                self.assertEqual(len(backend.history),1)
                self.assertEqual(j.acknowledged(),set())
                # The server has event1 although the local ACK was interrupted.
                # Resume verifies its index and does not enqueue it a second time.
                self.assertEqual(sink.deliver()['pending'],0)
                self.assertEqual(len(backend.history),1)
                self.assertEqual(j.acknowledged(),{1})
                save(source/'game-001.json',game(0,1,'loss'))
                j.observe(tm.snapshot(source,'evaluation',2));sink.deliver()
                self.assertEqual([r['telemetry/event_index'] for r in backend.history],[1,2])
                self.assertTrue(all('DO_NOT_UPLOAD' not in json.dumps(r) for r in backend.history))
                self.assertEqual(len({k['id'] for k in backend.starts}),1)
                self.assertEqual(j.acknowledged(),{1,2})

    def test_local_authoritative_monitor_outage_and_retry_without_gameplay(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.evaluation(root);out=root/'telemetry'
            class Down:
                def __init__(self,journal):self.journal=journal
                def deliver(self):raise ConnectionError('synthetic transient outage')
            with self.assertRaisesRegex(RuntimeError,'gameplay receipts preserved'):
                tm.monitor(source,out,'evaluation','arm-d2','campaign-fixture',entity='synthetic-entity',
                           scheduled_games=2,once=True,sink_factory=Down)
            self.assertEqual(tm.read(out/'status.json')['state'],'pending')
            self.assertEqual(len(list((out/'events').glob('*.json'))),1)
            class Up(Down):
                def deliver(self):
                    self.journal.acknowledge({e['index'] for e in self.journal.events()})
                    return dict(delivered=1,pending=0)
            status=tm.monitor(source,out,'evaluation','arm-d2','campaign-fixture',entity='synthetic-entity',
                           scheduled_games=2,once=True,sink_factory=Up)
            self.assertEqual(status['state'],'synced')
            self.assertEqual(len(list((out/'events').glob('*.json'))),1)
            self.assertEqual(len(list(source.glob('game-*.json'))),1)

    def test_paired_metrics_require_same_panel_and_reference(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.evaluation(root);baseline=root/'baseline';baseline.mkdir()
            save(baseline/'identity.json',tm.read(source/'identity.json'))
            save(baseline/'game-000.json',game(status='loss'))
            value=tm.snapshot(source,'evaluation',2,baseline)
            self.assertEqual(value['metrics']['paired/win_difference'],1.)
            save(baseline/'identity.json',dict(panel_sha256='panel',depth=1))
            with self.assertRaises(ValueError):tm.snapshot(source,'evaluation',2,baseline)

    def test_same_game_retry_changes_event_index_not_game_denominator(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.evaluation(root);j=tm.Journal(root/'telemetry',signature(source))
            j.observe(tm.snapshot(source,'evaluation',2))
            save(source/'game-000.json',game(status='loss'))
            event=j.observe(tm.snapshot(source,'evaluation',2))
            self.assertEqual(event['index'],2)
            self.assertEqual(event['snapshot']['metrics']['evaluation/games'],1)


if __name__=='__main__':unittest.main()
