"""Fast integration fixtures; no empirical complete-game pilot is launched here."""
import tempfile
from pathlib import Path
import unittest

import torch
from catanatron import Game
from catanatron.models.player import Player
from ..core import COLORS, description, fingerprint, legal_actions, Model
from ..collection import run_episode, aggregate, read_episode, atomic_json, dagger_smoke, collect


def board_fixture():
    m = Game([Player(c) for c in COLORS], seed=101).state.board.map
    return dict(id='fixture', generation_seed=101, sha256=fingerprint(m), layout=description(m))


def fake_teacher(game, planning_seed, deadline_seconds=30):
    ids = sorted(legal_actions(game))
    complete = deadline_seconds > 0
    return dict(ids=ids, scores=[float(-i) for i in range(len(ids))],
                best=[ids[0]] if complete else [], selected=ids[0] if complete else None,
                complete=complete, elapsed=0.0, expansions=len(ids), world_ids=[], teacher_hash='fixture')


class CollectionTests(unittest.TestCase):
    def test_truncation_dedup_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = run_episode(board_fixture(), tmp, max_actions=5, max_seconds=10, teacher_fn=fake_teacher)
            self.assertFalse(s['terminal'])
            self.assertEqual(s['reason'], 'action_limit')
            ep = read_episode(s['shard'])
            self.assertTrue(all(v['z'] is None for r in ep['rows'] for v in r['value_views']))
            self.assertTrue(all(r['imitation_only'] for r in ep['rows'] if r['target']))
            rows, manifest = aggregate([s['shard'], s['shard']], Path(tmp)/'manifest.json')
            self.assertEqual(len(rows), 5)
            self.assertEqual(manifest['terminal_value_views'], 0)
            repeated = run_episode(board_fixture(), tmp, max_actions=5, max_seconds=20, teacher_fn=fake_teacher)
            self.assertTrue(repeated['reused'])
            self.assertEqual(repeated['sha256'], s['sha256'])
            self.assertEqual(read_episode(s['shard'])['config']['max_seconds'], 10)

    def test_collect_resume_does_not_execute_or_recharge(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            first = collect([board_fixture()], tmp, games=2, max_actions=1,
                            max_total_seconds=10, teacher_fn=fake_teacher)
            with patch('rl_research.bc_dagger_stage1.collection.make_game', side_effect=AssertionError('must reuse')):
                resumed = collect([board_fixture()], tmp, games=2, max_actions=1,
                                  max_total_seconds=20, teacher_fn=fake_teacher)
            self.assertEqual(resumed['reused_games'], 2)
            self.assertEqual(resumed['newly_executed_games'], 0)
            self.assertEqual(resumed['newly_executed_episode_seconds'], 0)
            self.assertEqual([g['sha256'] for g in first['games']], [g['sha256'] for g in resumed['games']])

    def test_beta_zero_records_learner_even_when_action_matches(self):
        torch.set_num_threads(1)
        net = Model()
        with tempfile.TemporaryDirectory() as tmp:
            s = run_episode(board_fixture(), tmp, mode='dagger', beta=0, policy=net,
                            max_actions=7, teacher_fn=fake_teacher)
            ep = read_episode(s['shard'])
            choices = [r for r in ep['rows'] if r['actor'] == r['learner_color'] and len(r['legal_ids']) > 1]
            self.assertGreater(len(choices), 0)
            self.assertTrue(all(r['behavior_source'] == 'learner' for r in choices))
            self.assertTrue(all(r['mask'][r['executed']] for r in ep['rows']))
            self.assertTrue(all('mask' not in v for r in ep['rows'] for v in r['value_views']))

    def test_incomplete_teacher_has_no_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = run_episode(board_fixture(), tmp, max_actions=1, teacher_deadline=0,
                            teacher_fn=fake_teacher, one_step_fn=fake_teacher)
            ep = read_episode(s['shard'])
            self.assertIsNone(ep['rows'][0]['target'])
            self.assertFalse(ep['rows'][0]['teacher_complete'])
            self.assertEqual(s['counts']['fallback_queries'], 1)

    def test_terminal_targets_follow_winner_color(self):
        from unittest.mock import patch
        from ..core import make_game
        from catanatron.state_functions import player_key
        game = make_game(board_fixture(), 987)
        winner = game.state.current_color()
        execute = game.execute
        def winning_execute(action):
            record = execute(action)
            game.state.player_state[player_key(game.state, winner) + '_ACTUAL_VICTORY_POINTS'] = 10
            return record
        game.execute = winning_execute
        with tempfile.TemporaryDirectory() as tmp, patch('rl_research.bc_dagger_stage1.collection.make_game', return_value=game):
            s = run_episode(board_fixture(), tmp, teacher_fn=fake_teacher)
            self.assertTrue(s['terminal'])
            row = read_episode(s['shard'])['rows'][0]
            self.assertEqual(sum(v['z'] for v in row['value_views']), 1)
            self.assertEqual(next(v['z'] for v in row['value_views'] if v['is_actor']), 1)

    def test_real_model_two_round_aggregation_refit_recovery(self):
        from ..fit import fit_smoke
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bc = run_episode(board_fixture(), root/'bc', max_actions=6, split='train', teacher_fn=fake_teacher)
            dev = run_episode(board_fixture(), root/'dev', stage='dev-fixture', max_actions=6, split='development', teacher_fn=fake_teacher)
            rows, original = aggregate([bc['shard']], root/'bc-manifest.json')
            fit = fit_smoke(rows, root/'bc-fit', updates=2, batch_size=4)
            trace = dagger_smoke([board_fixture()], [bc['shard'], dev['shard']], fit['checkpoint'], root/'dagger',
                                 games_per_round=1, fit_updates=2, max_actions=6,
                                 teacher_fn=fake_teacher)
            self.assertEqual([r['beta'] for r in trace['rounds']], [.25, 0])
            self.assertEqual([r['fit']['updates'] for r in trace['rounds']], [4, 6])
            self.assertGreater(trace['rounds'][1]['aggregate']['events'], original['events'])
            self.assertTrue(trace['restored_gameplay']['legal'])
            self.assertTrue(all(r['excluded_heldout_rows'] >= 6 for r in trace['rounds']))
            self.assertTrue(all(r['fit']['policy_rows'] <= r['fit_rows'] for r in trace['rounds']))
            from unittest.mock import patch
            from ..collection import digest
            checkpoints = [Path(r['output_checkpoint']) for r in trace['rounds']]
            checkpoint_state = [(digest(p), p.stat().st_mtime_ns) for p in checkpoints]
            calls = list((root/'dagger').glob('round-*/teacher-calls.jsonl'))
            calls_state = {str(p): p.read_bytes() for p in calls}
            with patch('rl_research.bc_dagger_stage1.collection.collect', side_effect=AssertionError('must not recollect')), patch('rl_research.bc_dagger_stage1.fit.fit_smoke', side_effect=AssertionError('must not refit')):
                resumed = dagger_smoke([board_fixture()], [bc['shard'], dev['shard']], fit['checkpoint'], root/'dagger',
                                       games_per_round=1, fit_updates=2, max_actions=6, teacher_fn=fake_teacher)
            self.assertEqual(resumed, trace)
            self.assertTrue(resumed['restored_gameplay']['legal'])
            self.assertEqual([(digest(p), p.stat().st_mtime_ns) for p in checkpoints], checkpoint_state)
            self.assertEqual({str(p): p.read_bytes() for p in calls}, calls_state)
            second = trace['rounds'][1]['collection']['games'][0]
            episode = read_episode(second['shard'])
            self.assertTrue(all(r['behavior_source'] == 'learner' for r in episode['rows']
                                if r['actor'] == r['learner_color'] and len(r['legal_ids']) > 1))

    def test_contract_manifest_and_mixed_teachers(self):
        from ..core import CONTRACT
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_episode(board_fixture(), root/'a', max_actions=1, teacher_fn=fake_teacher)
            b = run_episode(board_fixture(), root/'b', stage='other', max_actions=1, teacher_fn=fake_teacher)
            _, manifest = aggregate([a['shard']], root/'manifest.json')
            self.assertEqual(manifest['contract'], CONTRACT)
            self.assertEqual(manifest['teacher_hash'], 'fixture')
            explicit = read_episode(a['shard'])
            explicit['contract'] = dict(CONTRACT, input_dim=879)
            atomic_json(a['shard'], explicit)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                read_episode(a['shard'])
            explicit.pop('contract')
            atomic_json(a['shard'], explicit)
            episode = read_episode(b['shard'])
            episode['rows'][0]['teacher_hash'] = 'different-version'
            atomic_json(b['shard'], episode)
            with self.assertRaisesRegex(ValueError, 'mixed teacher'):
                aggregate([a['shard'], b['shard']], root/'bad.json')

    def test_loader_rejects_malformed_shape_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = run_episode(board_fixture(), tmp, max_actions=1, teacher_fn=fake_teacher)
            episode = read_episode(s['shard'])
            episode['rows'][0]['x'].pop()
            atomic_json(s['shard'], episode)
            with self.assertRaisesRegex(ValueError, 'observation schema'):
                read_episode(s['shard'])
            episode['rows'][0]['x'].append(0)
            episode['rows'][0]['mask'].pop()
            atomic_json(s['shard'], episode)
            with self.assertRaisesRegex(ValueError, 'mask schema'):
                read_episode(s['shard'])

    def test_reject_nonterminal_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = run_episode(board_fixture(), tmp, max_actions=1, teacher_fn=fake_teacher)
            ep = read_episode(s['shard'])
            ep['rows'][0]['value_views'][0]['z'] = 1
            atomic_json(s['shard'], ep)
            with self.assertRaisesRegex(ValueError, 'Nonterminal BCE'):
                aggregate([s['shard']], Path(tmp)/'bad.json')
