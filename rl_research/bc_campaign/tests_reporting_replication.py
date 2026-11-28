"""Preparation-only reporting for a provenance-bound future matched prefix."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import analysis_extra as a,report
from .tests_reporting_scope import fixture,save


def prepared(root):
    primary,primary_bulk,marker=fixture(root/'primary')
    future=root/'future';bulk=root/'future-bulk'
    cap=marker['accepted_games']
    cfg=dict(id='matched-replication-fixture',bulk=str(bulk),dataset='synthetic',packed='synthetic',
        max_gpu_seconds=7200,max_compute_units=3,replication_of=a.read(primary/'campaign.json')['id'],
        reused_bc_fits=str(primary_bulk/'fits'),reused_bc_screen=str(primary_bulk/'evaluations/bc'),
        round2_scheduled_games=cap,
        replication_collection_scope=dict(protocol='matched-fixed-prefix-v1',source_campaign=a.read(primary/'campaign.json')['id'],
            source_stop_marker_path=str((primary/'round-2-current-data-stop.json').resolve()),
            source_stop_marker_sha256=a.sha(primary/'round-2-current-data-stop.json'),round1_games=1000,round2_games=cap,
            board_prefix_ids=list(range(cap)),declared_before_collection=True))
    save(future/'campaign.json',cfg);save(future/'bc-screen.json',dict(state='complete',replication=True))
    save(future/'prepared-unstarted.json',dict(prepared=True,allocated=False,collection_started=False,round2_observed_games=0,round2_target_games=cap))
    return primary,future,bulk,cfg


class MatchedReplicationReportingTests(unittest.TestCase):
    def test_prepared_replication_has_zero_actual_games_and_preserves_primary_schedule(self):
        with TemporaryDirectory() as tmp:
            primary,future,bulk,cfg=prepared(Path(tmp));before=a.sha(primary/'round-2-current-data-stop.json')
            scope=a.current_data_scope(future)
            self.assertFalse(scope['revised']);self.assertEqual(scope['scope_kind'],'matched_replication_fixed_prefix')
            self.assertEqual(scope['original_round2_scheduled_games'],2)
            self.assertEqual(scope['source_primary_original_round2_scheduled_games'],1000)
            with patch.object(report,'fit_artifacts',return_value={'fixture':True}):status=report.generate(future)
            self.assertFalse(status['campaign_complete'])
            self.assertEqual(status['round2_actual_accepted'],0)
            self.assertEqual(status['round2_actual_observed'],0)
            self.assertEqual(status['original_round2_declared_accepted_target'],2)
            self.assertIsNone(status['original_round2_1000_accepted_target_complete'])
            text=(future/'findings.md').read_text()
            self.assertIn('0 / 0 / 2',text)
            self.assertIn('from the outset',text)
            self.assertIn('original 1,000-game round-two schedule',text)
            self.assertEqual(before,a.sha(primary/'round-2-current-data-stop.json'))
            result=a.generate(future,Path(tmp)/'analysis',plots=False)
            data=a.read(Path(tmp)/'analysis/analysis.json')
            self.assertFalse(result['complete'])
            self.assertEqual(data['dagger'][1]['collection']['observed'],0)
            self.assertEqual(data['dagger'][1]['collection']['accepted'],0)
            self.assertEqual(data['dagger'][1]['collection']['requested_observed_target'],2)
            self.assertEqual(data['costs']['collection_expected_fixed_attempts'],1002)

    def test_declared_fixed_attempts_can_finish_with_rejections_without_replacements(self):
        with TemporaryDirectory() as tmp:
            primary,future,bulk,cfg=prepared(Path(tmp))
            for round_index in (1,2):
                e=a.read(primary/f'round-{round_index}-evaluation.json');save(future/f'round-{round_index}-evaluation.json',e)
                save(future/f'round-{round_index}-prepared.json',dict(accepted_games=1000 if round_index==1 else 1,
                    rejected_games=0 if round_index==1 else 1,collection_summary=dict(observed_games=1000 if round_index==1 else 2)))
            with patch.object(report,'fit_artifacts',return_value={'fixture':True}):status=report.generate(future)
            self.assertTrue(status['campaign_complete'])
            self.assertEqual(status['completion_scope'],'matched_replication_fixed_prefix')
            self.assertFalse(status['original_round2_declared_target_complete'])
            self.assertEqual(status['round2_actual_observed'],2)
            self.assertEqual(status['round2_actual_accepted'],1)
            self.assertIn('1 / 2 / 2',(future/'findings.md').read_text())
            e=a.read(future/'round-2-evaluation.json');e['references']['depth-1']['B']['attempted_games']=255
            save(future/'round-2-evaluation.json',e)
            with patch.object(report,'fit_artifacts',return_value={'fixture':True}):self.assertFalse(report.generate(future)['campaign_complete'])

    def test_nondefault_cap_requires_complete_immutable_matching_provenance(self):
        for variant in ('missing','hash','prefix','not-before','wrong-source','wrong-cap'):
            with self.subTest(variant=variant),TemporaryDirectory() as tmp:
                primary,future,bulk,cfg=prepared(Path(tmp))
                if variant=='missing':cfg.pop('replication_collection_scope')
                elif variant=='hash':cfg['replication_collection_scope']['source_stop_marker_sha256']='wrong'
                elif variant=='prefix':cfg['replication_collection_scope']['board_prefix_ids']=[1,0]
                elif variant=='not-before':cfg['replication_collection_scope']['declared_before_collection']=False
                elif variant=='wrong-source':cfg['replication_collection_scope']['source_campaign']='other'
                else:
                    cfg['round2_scheduled_games']=3;cfg['replication_collection_scope'].update(round2_games=3,board_prefix_ids=[0,1,2])
                save(future/'campaign.json',cfg)
                with self.assertRaises(ValueError):a.current_data_scope(future)

    def test_primary_current_data_scope_remains_1000_with_unattempted_visible(self):
        with TemporaryDirectory() as tmp:
            primary,future,bulk,cfg=prepared(Path(tmp))
            scope=a.current_data_scope(primary)
            self.assertTrue(scope['revised'])
            self.assertEqual(scope['original_round2_scheduled_games'],1000)
            self.assertEqual(scope['expected_round2_observed_games'],2)
            self.assertEqual(scope['unattempted_games'],998)


if __name__=='__main__':unittest.main()
