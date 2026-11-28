"""Bounded fixtures only; never launches the 1000-game campaign."""
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from catanatron import Game
from catanatron.models.player import Player
from catanatron.state_functions import player_key
from rl_research.bc_dagger_stage1 import core
from . import collection as c


def board_fixture(id=0):
    seed=451+id
    m=Game([Player(color) for color in core.COLORS],seed=seed).state.board.map
    return dict(id=id,generation_seed=seed,sha256=core.fingerprint(m),layout=core.description(m))


def identity_fixture(policy_hash='fixture'):
    return dict(protocol=c.PROTOCOL,teacher_hash=c.EXPECTED_TEACHER,
                incoming_policy_hash=policy_hash,contract=core.CONTRACT)


def fake_teacher(game,planning_seed,deadline_seconds=30):
    ids=sorted(core.legal_actions(game));best=[ids[0]]
    return dict(ids=ids,scores=[float(-i) for i in range(len(ids))],best=best,
                selected=best[0],complete=True,elapsed=0.,expansions=len(ids),
                world_ids=['fixture-a','fixture-b'],teacher_hash=c.EXPECTED_TEACHER,
                planning_seed=planning_seed,depth=2)


def terminal_game(board,seed,after_actions=1):
    game=core.make_game(board,seed);original=game.execute;counter=[0]
    def execute(action):
        result=original(action);counter[0]+=1
        if counter[0]>=after_actions:
            game.state.player_state[player_key(game.state,action.color)+'_ACTUAL_VICTORY_POINTS']=10
        return result
    game.execute=execute
    return game


def job_fixture(board=None,round_index=1,policy_hash='fixture'):
    return c.make_jobs([board or board_fixture()],master_seed=1337,campaign_id='fixture',
                       round_index=round_index,incoming_policy_hash=policy_hash,require_1000=False)[0]


class CollectionTests(unittest.TestCase):
    def setUp(self):
        c.set_one_thread();self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.board=board_fixture();self.model=core.Model().eval()
        for parameter in self.model.parameters():parameter.data.zero_()
    def tearDown(self):self.tmp.cleanup()

    def test_exact1000_jobs_fixed_seats_streams_and_collision_rejection(self):
        boards=[dict(id=i,sha256=f'layout-{i}') for i in range(1000)]
        a=c.make_jobs(boards,master_seed=17,campaign_id='test',round_index=1,incoming_policy_hash='p')
        b=c.make_jobs(boards,master_seed=17,campaign_id='test',round_index=2,incoming_policy_hash='q')
        self.assertEqual(len(a),1000);self.assertTrue(all(j['seat']==j['board_id']%2 for j in a))
        self.assertTrue(all(j['seat']==1-j['board_id']%2 for j in b))
        self.assertTrue(all(j['beta']==.25 for j in a));self.assertTrue(all(j['beta']==0 for j in b))
        all_seeds=[j[k] for j in a+b for k in ('episode_seed','planning_seed','behavior_seed')]
        self.assertEqual(len(all_seeds),len(set(all_seeds)))
        with self.assertRaisesRegex(ValueError,'collision'):
            c.make_jobs(boards,master_seed=17,campaign_id='test',round_index=1,incoming_policy_hash='p',forbidden_seeds=[a[7]['episode_seed']])
        with self.assertRaisesRegex(ValueError,'1000'):
            c.make_jobs(boards[:2],master_seed=17,campaign_id='test',round_index=1,incoming_policy_hash='p')

    def test_beta_zero_and_one_actual_branch_even_equal_actions(self):
        # Zeroed policy and teacher both choose minimum semantic ID: branch label
        # must still reflect the mechanism rather than action equality.
        for beta,source in ((0.,'learner'),(1.,'teacher')):
            job=job_fixture(self.board);job['beta']=beta
            game=terminal_game(self.board,job['episode_seed'])
            job['seat']=game.state.colors.index(game.state.current_color())
            with patch.object(c.core,'make_game',return_value=game):
                receipt=c.run_episode(self.board,job,self.root/str(beta),model=self.model,
                    identity=identity_fixture(),teacher_fn=fake_teacher)
            self.assertTrue(receipt['accepted'],receipt['summary'])
            ep=c.read_shard(receipt['shard']);row=ep['rows'][0]
            self.assertEqual(row['behavior_source'],source)
            self.assertEqual(row['executed'],row['teacher_selected'])
            self.assertIsNotNone(row['target'])
            self.assertEqual(receipt['summary']['counts']['learner_label_queries'],1)
            self.assertEqual(sum(v['z'] for v in row['value_views']),1)
            self.assertTrue(c.validate_episode(ep))

    def test_opponent_queries_are_separate_without_policy_targets(self):
        job=job_fixture(self.board);game=terminal_game(self.board,job['episode_seed'])
        job['seat']=1-game.state.colors.index(game.state.current_color())
        with patch.object(c.core,'make_game',return_value=game):
            receipt=c.run_episode(self.board,job,self.root,model=self.model,
                                 identity=identity_fixture(),teacher_fn=fake_teacher)
        self.assertTrue(receipt['accepted'])
        row=c.read_shard(receipt['shard'])['rows'][0]
        self.assertIsNone(row['target']);self.assertEqual(row['behavior_source'],'teacher')
        self.assertEqual(receipt['summary']['counts']['opponent_execution_queries'],1)

    def test_forced_views_without_teacher_query(self):
        job=job_fixture(self.board);game=core.make_game(self.board,job['episode_seed'])
        while game.state.is_initial_build_phase:game.execute(game.playable_actions[0])
        self.assertEqual(len(game.playable_actions),1)
        original=game.execute
        def execute(action):
            result=original(action)
            game.state.player_state[player_key(game.state,action.color)+'_ACTUAL_VICTORY_POINTS']=10
            return result
        game.execute=execute
        with patch.object(c.core,'make_game',return_value=game):
            receipt=c.run_episode(self.board,job,self.root,model=self.model,identity=identity_fixture(),
                                 teacher_fn=lambda *a,**k:self.fail('forced query'))
        self.assertTrue(receipt['accepted'])
        row=c.read_shard(receipt['shard'])['rows'][0]
        self.assertEqual(row['behavior_source'],'forced');self.assertIsNone(row['target'])
        self.assertEqual(len(row['value_views']),2);self.assertTrue(all(v['z'] is not None for v in row['value_views']))

    def test_incomplete_and_truncated_reject_without_seed_sweep(self):
        job=job_fixture(self.board)
        def incomplete(game,seed,deadline_seconds):
            result=fake_teacher(game,seed);result.update(complete=False,scores=[],best=[],selected=None);return result
        a=c.run_episode(self.board,job,self.root/'incomplete',model=self.model,identity=identity_fixture(),teacher_fn=incomplete)
        self.assertFalse(a['accepted']);self.assertEqual(a['failure_class'],'teacher_incomplete')
        self.assertEqual(c.read_shard(a['shard'])['rows'],[])
        b=c.run_episode(self.board,job,self.root/'truncated',model=self.model,identity=identity_fixture(),teacher_fn=fake_teacher,max_actions=1)
        self.assertFalse(b['accepted']);self.assertTrue(b['summary']['truncated'])
        self.assertTrue(all(v['z'] is None for r in c.read_shard(b['shard'])['rows'] for v in r['value_views']))
        with patch.object(c.core,'make_game',side_effect=AssertionError('must not retry rejected game')):
            resumed=c.run_episode(self.board,job,self.root/'truncated',model=None,identity=identity_fixture(),max_actions=1)
        self.assertTrue(resumed['reused']);self.assertEqual(resumed['shard_sha256'],b['shard_sha256'])
        Path(resumed['shard']).write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError,'corrupted'):
            c.run_episode(self.board,job,self.root/'truncated',model=None,identity=identity_fixture(),max_actions=1)

    def test_planning_collision_and_illegal_target_rejected(self):
        job=job_fixture(self.board);seed=core.stable_seed(job['planning_seed'],0,'teacher')
        a=c.run_episode(self.board,job,self.root/'collision',model=self.model,identity=identity_fixture(),teacher_fn=fake_teacher,forbidden_seeds=[seed])
        self.assertFalse(a['accepted']);self.assertIn('collision',a['summary']['error'])
        game=terminal_game(self.board,job['episode_seed']);job['seat']=game.state.colors.index(game.state.current_color())
        with patch.object(c.core,'make_game',return_value=game):
            receipt=c.run_episode(self.board,job,self.root/'valid',model=self.model,identity=identity_fixture(),teacher_fn=fake_teacher)
        ep=c.read_shard(receipt['shard']);ep['rows'][0]['target'][331]=1
        with self.assertRaisesRegex(ValueError,'imitation target'):c.validate_episode(ep)

    def test_registry_bc_metadata_and_panel_actual_queries(self):
        from rl_research.bc_production_training.test_training import fixture
        base=self.root/'packed';base.mkdir();data=fixture(base)
        manifest=json.loads((base/'manifest.json').read_text());manifest['teacher_hash']=c.EXPECTED_TEACHER;c.save(base/'manifest.json',manifest)
        jobs=[dict(episode_id=e['episode_id'],board_id=e['board_id'],episode_index=i//2,seat=i%2,episode_seed=1000+i) for i,e in enumerate(data.episodes)]
        expected=core.stable_seed(20261116,'mac-bc-10000-v1',jobs[0]['board_id'],jobs[0]['episode_index'],jobs[0]['seat'],'planning',int(data.p[0]['event']))
        data.close();jobs_path=self.root/'bc-jobs.jsonl'
        jobs_path.write_text(''.join(json.dumps(j)+'\n' for j in jobs))
        panel=self.root/'panel.json';c.save(panel,dict(games=[dict(episode_seed=27,planning_seed=29)]))
        game=self.root/'evaluation-game.json';c.save(game,dict(teacher_planning_seeds=[31,37]))
        registry=c.collision_registry(base,jobs_path,panel_paths=[panel],query_logs=[game],out=self.root/'registry')
        self.assertTrue({expected,27,29,31,37,1000}.issubset(registry))
        receipt=json.loads((self.root/'registry/registry.json').read_text())
        self.assertEqual(receipt['counts']['bc_teacher_queries'],72)
        self.assertEqual(c.sha(self.root/'registry/seeds.u64'),receipt['file']['sha256'])

    def test_persistent_worker_tiny_real_engine_resume(self):
        checkpoint=self.root/'export.pt';torch.save(dict(contract=core.CONTRACT,teacher_hash=c.EXPECTED_TEACHER,model=self.model.state_dict()),checkpoint)
        # One actual game capped after one action; explicitly rejected, not a
        # production game or a complete-game performance measurement.
        result=c.collect_round([self.board],checkpoint,self.root/'pool',campaign_id='tinyfixture',
            round_index=1,master_seed=123,workers=1,require_1000=False,max_actions=1,max_seconds=20)
        self.assertEqual(result['observed_games'],1);self.assertEqual(result['accepted_games'],0)
        self.assertEqual(result['rejected_games'],1);self.assertEqual(result['newly_executed_games'],1)
        with patch.object(c.cf,'ProcessPoolExecutor',side_effect=AssertionError('must reuse persisted receipt')):
            resumed=c.collect_round([self.board],checkpoint,self.root/'pool',campaign_id='tinyfixture',
                round_index=1,master_seed=123,workers=1,require_1000=False,max_actions=1,max_seconds=20)
        self.assertEqual(resumed['newly_executed_games'],0);self.assertEqual(resumed['newly_charged_seconds'],0)


if __name__=='__main__':unittest.main()
