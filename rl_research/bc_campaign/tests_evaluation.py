"""Synthetic evaluator contracts; no production games or trained models run."""
import json
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from catanatron import Game
from catanatron.models.player import Player
from rl_research.bc_dagger_stage1 import core, teacher
from rl_research.bc_production_training.data import save
from . import evaluation as ev


class Logits(torch.nn.Module):
    def __init__(self,ones=(1,)):
        super().__init__();self.ones=ones
    def forward(self,x):
        q=torch.zeros((len(x),332));q[:,self.ones]=1
        return q,torch.zeros(len(x))


class FakeGame:
    def __init__(self,turns=None):
        self.steps=turns or [(core.COLORS[0],[0,1]),(core.COLORS[1],[2,3]),(core.COLORS[0],[4]),(core.COLORS[1],[5,6])]
        self.index=0;self.executed=[]
        self.state=SimpleNamespace(colors=core.COLORS,num_turns=0,is_initial_build_phase=False,
                                   current_color=lambda:self.steps[self.index][0])
    def winning_color(self):
        return core.COLORS[0] if self.index==len(self.steps) else None
    def mapping(self):return {i:i for i in self.steps[self.index][1]}
    def execute(self,action):
        if action not in self.mapping():raise ValueError('fake illegal')
        self.executed.append(action);self.index+=1;self.state.num_turns+=1


def row(board,seat,status):
    return dict(board_id=board,seat=seat,episode_seed=board*2+seat+100,
                planning_seed=board*2+seat+1000,status=status,seconds=2.,
                teacher_queries=1,teacher_queries_on_learner_turns=0,
                teacher_latencies=[.1],root_expansions=[10],actions=3)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.previous=dict(ev._WORKER)
        ev._WORKER.clear();ev._WORKER.update(model=Logits(),boards={0:{}})
    def tearDown(self):
        ev._WORKER.clear();ev._WORKER.update(self.previous)

    def play(self,game,complete=True):
        calls=[]
        def scorer(g,seed,**kwargs):
            self.assertNotEqual(g.state.current_color(),g.state.colors[0])
            calls.append(dict(seed=seed,**kwargs))
            return dict(complete=complete,selected=min(g.mapping()),elapsed=.1,expansions=4)
        with patch.object(core,'make_game',return_value=game),patch.object(core,'legal_actions',side_effect=lambda g:g.mapping()),patch.object(core,'encode',return_value=np.zeros(884,np.float32)),patch.object(teacher,'score',side_effect=scorer):
            result=ev._play_game(dict(board_id=0,seat=0,episode_seed=42,planning_seed=50),depth=2,
                                 teacher_deadline=30,max_actions=20,max_turns=20)
        return result,calls

    def test_actor_only_greedy_and_forced_reference_queries(self):
        game=FakeGame();result,calls=self.play(game)
        self.assertEqual(game.executed,[1,2,4,5])
        self.assertEqual(result['status'],'win')
        self.assertEqual(result['teacher_queries'],2)
        self.assertEqual(result['learner_choices'],1)
        self.assertEqual(result['forced_actions'],1)
        self.assertEqual(result['teacher_queries_on_learner_turns'],0)
        self.assertEqual([c['depth'] for c in calls],[2,2])
        self.assertEqual(result['teacher_planning_action_indices'],[1,3])
        self.assertEqual(result['teacher_planning_seeds'],[core.stable_seed(50,i) for i in (1,3)])

    def test_incomplete_reference_is_accounted_error_without_fallback(self):
        game=FakeGame();result,calls=self.play(game,complete=False)
        self.assertEqual(result['status'],'error')
        self.assertEqual(result['counts']['teacher_incomplete'],1)
        self.assertEqual(game.executed,[1])
        self.assertEqual(len(calls),1)
        self.assertIsNone(result['win'])

    def test_forced_moves_do_not_consult_reference_or_model(self):
        g=FakeGame([(core.COLORS[0],[0]),(core.COLORS[1],[1])])
        with patch.object(ev,'greedy_action',side_effect=AssertionError('forced inference')):
            result,calls=self.play(g)
        self.assertEqual(result['forced_actions'],2)
        self.assertEqual(calls,[])
        self.assertEqual(result['learner_choices'],0)

    def test_exact_and_near_greedy_ties_are_lowest_semantic_id(self):
        self.assertEqual(ev.greedy_action(Logits((3,7)),np.zeros(884,np.float32),[7,3]),3)
        class Near(Logits):
            def forward(self,x):
                q,v=super().forward(x);q[:,7]=1.000001
                return q,v
        self.assertEqual(ev.greedy_action(Near((3,7)),np.zeros(884,np.float32),[7,3]),7)
        self.assertEqual(ev.greedy_action(Logits((8,)),np.zeros(884,np.float32),[7,3]),3)

    def test_nonfinite_logits_rejected(self):
        class Bad(Logits):
            def forward(self,x):
                q,v=super().forward(x);q[:,1]=float('nan');return q,v
        with self.assertRaises(ValueError):ev.greedy_action(Bad(),np.zeros(884,np.float32),[1,2])

    def test_attempt_denominator_and_paired_board_intervals(self):
        rows=[row(1,0,'win'),row(1,1,'loss'),row(2,0,'error'),row(2,1,'truncation')]
        summary=ev.summarize(rows,4)
        self.assertEqual(summary['win_rate_attempted'],.25)
        self.assertEqual(summary['win_rate_terminal'],.5)
        self.assertEqual((summary['errors'],summary['truncations']),(1,1))
        self.assertEqual(summary['both_seat_boards'],2)
        self.assertEqual(ev.paired_difference(rows,list(reversed(rows)))['paired_board_bootstrap95'],[0.,0.])
        baseline=[dict(r,status='loss') for r in rows]
        difference=ev.paired_difference(rows,baseline)
        self.assertEqual(difference['difference'],.25)
        with self.assertRaises(ValueError):ev.paired_difference(rows,rows+[rows[0]])

    def test_frozen_bc_shortlist_and_parent_rule(self):
        names=['bc-9k','bc-9k-repeat','bc-9k-policy-only','bc-1k','bc-3k']
        summaries={n:dict(attempted_games=256,pending_games=0,wins=10) for n in names}
        meta={n:dict(excess_ce=.2) for n in names}
        summaries['bc-9k-policy-only']['wins']=11
        meta['bc-9k-repeat']['excess_ce']=.1
        rank=ev.rank_arms(summaries,meta,names)
        self.assertEqual(rank[:2],['bc-9k-policy-only','bc-9k-repeat'])
        self.assertEqual(ev.rank_arms(summaries,meta,['bc-9k','bc-9k-repeat'])[0],'bc-9k-repeat')
        summaries['bc-9k']['pending_games']=1
        with self.assertRaises(ValueError):ev.rank_arms(summaries,meta,names)

    def test_freeze_namespaces_disjoint_and_collision_rejection(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);save(root/'boards.json',dict(boards=[dict(id=i) for i in range(4)]))
            (root/'jobs.jsonl').write_text(json.dumps(dict(episode_seed=999))+'\n')
            a=ev.freeze_panel(root,root/'a.json','bc-campaign-development-play-v1',boards=2)
            b=ev.freeze_panel(root,root/'b.json','dagger-campaign-development-play-v1',boards=2,exclude_panels=[root/'a.json'])
            self.assertEqual(len(a['games']),4)
            self.assertEqual(ev.validate_panel(a,root),a['games'])
            self.assertTrue({x['episode_seed'] for x in a['games']}.isdisjoint({x['episode_seed'] for x in b['games']}))
            with self.assertRaises(ValueError):ev.freeze_panel(root,root/'bad.json','bc-campaign-development-play-v1',boards=2,exclude_panels=[root/'a.json'])
            (root/'jobs.jsonl').write_text(json.dumps(dict(episode_seed=a['games'][0]['episode_seed']))+'\n')
            with self.assertRaises(ValueError):ev.validate_panel(a,root)

    def test_dagger_milestone_reference_schedule_and_common_parent_reuse_paths(self):
        calls=[]
        results=[row(b,s,'win' if s else 'loss') for b in range(128) for s in (0,1)]
        def fake(checkpoint,panel,dataset,out,depth=2,workers=1):
            calls.append((str(checkpoint),str(out),depth))
            return dict(attempted_games=256,pending_games=0,results=results)
        with TemporaryDirectory() as tmp,patch.object(ev,'evaluate',side_effect=fake),patch.object(ev,'sha',return_value='panelhash'):
            ev.evaluate_dagger_milestone({'A':'a.pt','B':'b.pt'},'parent.pt','panel.json','data',tmp,1)
            self.assertEqual([x[2] for x in calls],[2,2,2])
            calls.clear()
            ev.evaluate_dagger_milestone({'A':'a2.pt','B':'b2.pt'},'parent.pt','panel.json','data',tmp,2)
            self.assertEqual([x[2] for x in calls],[2,2,2,1,1,1])
            self.assertIn('common-parent/depth-2',calls[0][1])

    def test_exclusive_output_owner_lock(self):
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            with (out/'evaluation.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError,'Another evaluation'):
                    ev.evaluate('checkpoint','panel','dataset',out)

    def test_followup_preparation_is_disjoint_and_unstarted(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            save(root/'boards.json',dict(boards=[dict(id=i) for i in range(1000)]))
            (root/'jobs.jsonl').write_text(json.dumps(dict(episode_seed=999))+'\n')
            bc=root/'bc.json';dagger=root/'dagger.json'
            ev.freeze_panel(root,bc,'bc-development-play-fixture-v1')
            ev.freeze_panel(root,dagger,'dagger-development-play-fixture-v1',exclude_panels=[bc])
            out=root/'followups'
            result=ev.prepare_followups(root,out,'bc-9k',root/'fits',root/'selected.pt',bc,dagger)
            plan=json.loads((out/'replication-plan.json').read_text())
            self.assertEqual(plan['independent_training_seed'],29)
            self.assertEqual(plan['parent_arm'],'bc-9k-repeat')
            self.assertEqual(len(json.loads((out/'confirmation-1000-panel.json').read_text())['games']),1000)
            self.assertFalse(result['executed'])
            self.assertIn('--depth 2 --workers 1',result['confirmation_command'])
            self.assertIn('prepare-followups',result['replication_preparation_command'])
            self.assertEqual(ev.prepare_followups(root,out,'bc-9k',root/'fits',root/'selected.pt',bc,dagger),result)
            with self.assertRaises(ValueError):ev.prepare_followups(root,out,'bc-9k-repeat',root/'fits',root/'selected.pt',bc,dagger)

    def test_persistent_spawn_atomic_receipts_resume_and_identity_rejection(self):
        # A two-action synthetic legal check: both fixed jobs deliberately hit
        # the cap. These are not production evaluation/collection games.
        with TemporaryDirectory() as tmp:
            root=Path(tmp);dataset=root/'data';dataset.mkdir()
            g=Game([Player(c) for c in core.COLORS],seed=55)
            board=dict(id=0,generation_seed=55,sha256=core.fingerprint(g.state.board.map),layout=core.description(g.state.board.map))
            save(dataset/'boards.json',dict(boards=[board]))
            save(dataset/'reference-teacher.json',dict(sha256=teacher.TEACHER_HASH))
            (dataset/'jobs.jsonl').write_text(json.dumps(dict(episode_seed=999))+'\n')
            panel=root/'panel.json';ev.freeze_panel(dataset,panel,'synthetic-development-play-v1',boards=1)
            checkpoint=root/'model.pt';torch.save(dict(contract=core.CONTRACT,teacher_hash=teacher.TEACHER_HASH,model=core.Model().state_dict()),checkpoint)
            out=root/'evaluation'
            first=ev.evaluate(checkpoint,panel,dataset,out,depth=1,workers=1,max_actions=2,block_size=1)
            self.assertEqual(first['attempted_games'],2)
            self.assertEqual(first['truncations'],2)
            self.assertEqual(first['errors'],0)
            self.assertEqual(len({r['worker_pid'] for r in first['results']}),1)
            second=ev.evaluate(checkpoint,panel,dataset,out,depth=1,workers=1,max_actions=2)
            self.assertEqual(second['newly_executed_games'],0)
            self.assertEqual(second['resumed_games'],2)
            self.assertEqual(first['results'],second['results'])
            self.assertTrue((out/'first-block.json').exists())
            with self.assertRaises(ValueError):ev.evaluate(checkpoint,panel,dataset,out,depth=2,workers=1,max_actions=2)
            self.assertEqual(teacher.TEACHER_HASH,'bd4cfd1870099647836d521a0f43eea634faf79b7d6a4ec7890f2a70ee51156c')


if __name__=='__main__':unittest.main()
