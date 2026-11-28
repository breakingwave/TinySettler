"""Reporting-only tests for explicit user-revised collection scope."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import analysis_extra as extra
from . import report,postprocess


def save(path,value):extra.save(path,value)


def fixture(root):
    report_dir=root/'report';bulk=root/'bulk'
    campaign=dict(id='synthetic-scope-fixture',bulk=str(bulk),dataset='synthetic',packed='synthetic',max_gpu_seconds=21600,max_compute_units=8)
    save(report_dir/'campaign.json',campaign)
    save(report_dir/'bc-screen.json',dict(state='complete'))
    for arm in report.ARMS:save(bulk/'fits'/arm/'progress.json',dict(updates=20000))
    save(report_dir/'round-2-user-stop-collection.json',dict(user_instruction='stop collection and run training and evaluation with current data'))
    hashes={}
    for index in range(2):
        path=bulk/'rounds/round-2/collection/games'/str(index)/'receipt.json'
        save(path,dict(accepted=True,summary=dict(seconds=1,counts={},terminal=True,learner_win=True),job=dict(board_id=index,seat=0)))
        hashes[str(path.resolve())]=extra.sha(path)
    marker=dict(accepted_games=2,observed_games=2,scheduled_games=1000,unattempted_games=998,
        reason='explicit user current-data instruction',user_instruction='stop collection and run training and evaluation with current data',receipt_hashes=hashes)
    save(report_dir/'round-2-current-data-stop.json',marker)
    panel=dict(attempted_games=256,pending_games=0,wins=128,errors=0,truncations=0,win_rate_attempted=.5)
    diff=dict(difference=0.,paired_board_bootstrap95=[-.1,.1])
    for round_index in (1,2):
        save(report_dir/f'round-{round_index}-prepared.json',dict(accepted_games=1000 if round_index==1 else 2,collection_summary=dict(observed_games=1000 if round_index==1 else 2)))
        refs={f'depth-{depth}':dict(parent=copy.deepcopy(panel),A=copy.deepcopy(panel),B=copy.deepcopy(panel),B_minus_A=copy.deepcopy(diff)) for depth in ((2,) if round_index==1 else (2,1))}
        save(report_dir/f'round-{round_index}-evaluation.json',dict(round=round_index,references=refs))
    save(report_dir/'round-1-server-recovery-probe.json',dict(passed=True,branches=dict(A=dict(passed=True),B=dict(passed=True))))
    return report_dir,bulk,marker


class ReportingScopeTests(unittest.TestCase):
    def test_user_revised_scope_does_not_claim_original_target(self):
        with TemporaryDirectory() as tmp:
            r,bulk,marker=fixture(Path(tmp))
            with patch.object(report,'fit_artifacts',return_value={'fixture':True}):
                status=report.generate(r)
            self.assertTrue(status['campaign_complete'])
            self.assertTrue(status['requested_campaign_complete'])
            self.assertFalse(status['original_round2_1000_accepted_target_complete'])
            self.assertEqual(status['completion_scope'],'user_revised_current_data')
            text=(r/'findings.md').read_text()
            self.assertIn('2 / 2 / 1000',text)
            self.assertIn('998',text)
            self.assertIn('original 1,000-accepted-game round-two target was not met',text)
            self.assertIn('round-1-server-recovery-probe.json',text)
            self.assertNotIn('Recommendation pending',text)

    def test_request_alone_does_not_reduce_scope(self):
        with TemporaryDirectory() as tmp:
            r,bulk,marker=fixture(Path(tmp));(r/'round-2-current-data-stop.json').unlink()
            scope=extra.current_data_scope(r)
            self.assertFalse(scope['revised']);self.assertEqual(scope['expected_round2_observed_games'],1000)
            with patch.object(report,'fit_artifacts',return_value={'fixture':True}):status=report.generate(r)
            self.assertFalse(status['campaign_complete'])

    def test_missing_final_panel_or_refit_still_incomplete(self):
        with TemporaryDirectory() as tmp:
            r,bulk,marker=fixture(Path(tmp))
            p=r/'round-2-evaluation.json';e=extra.read(p);e['references']['depth-1']['B']['attempted_games']=255;e['references']['depth-1']['B']['pending_games']=1;save(p,e)
            with patch.object(report,'fit_artifacts',return_value={'fixture':True}):self.assertFalse(report.generate(r)['campaign_complete'])
            with patch.object(report,'fit_artifacts',return_value=None):self.assertFalse(report.generate(r)['campaign_complete'])

    def test_frozen_scope_hashes_counts_and_request_required(self):
        with TemporaryDirectory() as tmp:
            r,bulk,marker=fixture(Path(tmp));self.assertTrue(extra.current_data_scope(r)['receipt_hashes_verified'])
            path=next(iter(marker['receipt_hashes']));save(path,dict(accepted=False))
            with self.assertRaises(ValueError):extra.current_data_scope(r)
            marker['receipt_hashes'][path]=extra.sha(path);save(r/'round-2-current-data-stop.json',marker)
            with self.assertRaisesRegex(ValueError,'accepted count'):extra.current_data_scope(r)
            (r/'round-2-user-stop-collection.json').unlink()
            with self.assertRaises(ValueError):extra.current_data_scope(r)

    def test_analysis_partial_scope_changes_forecast_not_original_denominator(self):
        with TemporaryDirectory() as tmp:
            r,bulk,marker=fixture(Path(tmp));out=Path(tmp)/'analysis'
            extra.generate(r,out,plots=False)
            data=extra.read(out/'analysis.json')
            self.assertEqual(data['costs']['collection_expected_fixed_attempts'],2000)
            self.assertEqual(data['costs']['collection_requested_attempts'],1002)
            self.assertEqual(data['collection_scope']['unattempted_games'],998)
            self.assertFalse(data['complete'])  # absent full histories/live receipts
            self.assertIn('original schedule remains 1,000',(out/'analysis-supplement.md').read_text())
            data['complete']=True;data['status']='complete_user_revised_current_data_scope'
            complete_text=extra.render(data,dict(status='not_requested'))
            self.assertNotIn('Recommendation remains provisional',complete_text)
            self.assertIn('All requested current-data fitting and evaluation evidence is complete',complete_text)
            self.assertIn('original schedule remains 1,000',complete_text)

    def test_postprocess_accepts_current_data_completion_and_records_scope(self):
        with TemporaryDirectory() as tmp:
            r,bulk,marker=fixture(Path(tmp));save(r/'full-campaign-status.json',dict(state='completed_current_data'))
            save(r/'analysis-extra/analysis.json',dict(complete=True))
            with patch('subprocess.run') as run:
                run.return_value.returncode=0;postprocess.run(r)
            status=extra.read(r/'postprocess-status.json')
            self.assertEqual(status['state'],'completed')
            self.assertEqual(status['completion_scope'],'user_revised_current_data')
            self.assertEqual(status['round2_collection_scope']['expected_round2_accepted_games'],2)


if __name__=='__main__':unittest.main()
