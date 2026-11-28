"""Full-sequence supervisor tests; allocation, games, tracking and fits mocked."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from rl_research.bc_production_training.data import save
from . import campaign
from . import report as reporting


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.report=self.root/'report';self.bulk=self.root/'bulk';self.report.mkdir();self.bulk.mkdir()
        save(self.report/'campaign.json',dict(id='campaign-fixture',bulk=str(self.bulk),report=str(self.report),
            prep=str(self.root/'prep'),packed=str(self.root/'packed'),dataset=str(self.root/'source'),
            max_gpu_seconds=21600,max_compute_units=8,workers=1))
        self.events=[];self.completed=set();self.bc_complete=True
    def tearDown(self):self.tmp.cleanup()

    def artifacts(self,path,updates):
        if updates==20000:return dict(complete=True) if self.bc_complete else None
        r=int(Path(path).parent.name.split('-')[-1])
        return dict(complete=True) if r in self.completed else None

    def gpu(self,report,stage):
        self.events.append(stage)
        if stage=='bc':self.bc_complete=True
        else:self.completed.add(int(stage[-1]))
        save(Path(report)/'gpu-stage-result.json',dict(state='completed',stage=stage))

    def screen(self,*args,**kwargs):
        self.events.append('screen')
        if not self.bc_complete and kwargs.get('on_wait'):
            kwargs['on_wait']()
        return dict(state='complete' if self.bc_complete else 'waiting')

    def prepare(self,report,round_index):
        self.events.append('collection-'+str(round_index));return dict(status='prepared')

    def evaluate(self,report,round_index):
        self.events.append('evaluation-'+str(round_index));return dict(complete=True)

    def analysis(self,*args):self.events.append('analysis');return dict(campaign_complete=True)

    def patches(self,stack):
        stack.enter_context(patch.object(campaign.cpu_stages,'screen_ready',side_effect=self.screen))
        stack.enter_context(patch.object(campaign.cpu_stages,'prepare_dagger_round',side_effect=self.prepare))
        stack.enter_context(patch.object(campaign.cpu_stages,'evaluate_dagger_round',side_effect=self.evaluate))
        stack.enter_context(patch.object(campaign.cpu_stages,'fit_artifacts',side_effect=self.artifacts))
        stack.enter_context(patch.object(campaign.cpu_stages,'no_owned_gpu',return_value=None))
        stack.enter_context(patch.object(campaign,'wait_no_gpu',return_value=None))
        stack.enter_context(patch.object(campaign,'gpu_stage',side_effect=self.gpu))
        stack.enter_context(patch.object(campaign,'build',return_value=dict(code_config=dict(sha256='code'),content_sha256='bundle')))
        stack.enter_context(patch.object(campaign.time,'sleep',return_value=None))
        stack.enter_context(patch.object(reporting,'generate',side_effect=self.analysis))
        stack.enter_context(patch.object(campaign,'prepare_followups',side_effect=lambda *a:self.events.append('followups')))

    def test_full_sequence_reaches_analysis_and_completed_status(self):
        with ExitStack() as stack:
            self.patches(stack);campaign.run(self.report)
        self.assertEqual(self.events,['screen','collection-1','refit-1','evaluation-1','collection-2','refit-2','evaluation-2','followups','analysis'])
        self.assertEqual(json.loads((self.report/'campaign-status.json').read_text())['state'],'completed')
        self.assertTrue((self.report/'gpu-refit-1-complete.json').exists())
        self.assertTrue((self.report/'gpu-refit-2-complete.json').exists())

    def test_verified_complete_refits_resume_without_allocating_or_building(self):
        self.completed={1,2}
        with ExitStack() as stack:
            self.patches(stack)
            stage=stack.enter_context(patch.object(campaign,'gpu_stage',side_effect=AssertionError('must not allocate')))
            build=stack.enter_context(patch.object(campaign,'build',side_effect=AssertionError('must not rebuild')))
            campaign.run(self.report)
            stage.assert_not_called();build.assert_not_called()
        self.assertEqual(self.events,['screen','collection-1','evaluation-1','collection-2','evaluation-2','followups','analysis'])

    def test_full_resume_preserves_completed_screen_and_earlier_round_files(self):
        self.completed={1,2}
        save(self.report/'bc-screen.json',dict(state='complete'))
        save(self.report/'round-1-evaluation.json',dict(round=1,references={'preserved':'fixture'}))
        before={p.name:p.read_bytes() for p in (self.report/'bc-screen.json',self.report/'round-1-evaluation.json')}
        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(campaign.cpu_stages,'screen_ready',side_effect=AssertionError('must not revisit mutable summaries')))
            screen=stack.enter_context(patch.object(campaign.recovery,'verify_completed_bc_screen',return_value=dict(state='complete')))
            evaluation=stack.enter_context(patch.object(campaign.recovery,'verify_completed_dagger_round',return_value=dict(round=1)))
            campaign.run(self.report)
            screen.assert_called_once_with(self.report);evaluation.assert_called_once_with(self.report,1)
        for name,content in before.items():self.assertEqual((self.report/name).read_bytes(),content)
        self.assertNotIn('screen',self.events);self.assertNotIn('evaluation-1',self.events)
        self.assertIn('evaluation-2',self.events)

    def test_interrupted_bc_is_resumed_before_dagger(self):
        self.bc_complete=False
        with ExitStack() as stack:
            self.patches(stack);campaign.run(self.report)
        self.assertIn('bc',self.events)
        self.assertLess(self.events.index('bc'),self.events.index('collection-1'))

    def test_incomplete_analysis_cannot_publish_completed_status(self):
        self.completed={1,2}
        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(reporting,'generate',return_value=dict(campaign_complete=False)))
            with self.assertRaises(RuntimeError):campaign.run(self.report)
        status=json.loads((self.report/'full-campaign-status.json').read_text())
        self.assertEqual(status['state'],'interrupted')

    def test_completion_marker_without_durable_states_cannot_skip_recovery(self):
        save(self.report/'gpu-refit-1-complete.json',dict(completed_epoch=1))
        with ExitStack() as stack:
            self.patches(stack)
            stage=stack.enter_context(patch.object(campaign,'gpu_stage',side_effect=AssertionError('must recover artifacts rather than duplicate finished fit')))
            with self.assertRaisesRegex(RuntimeError,'recovery'):campaign.run(self.report)
            stage.assert_not_called()
        self.assertNotIn('evaluation-1',self.events)

    def test_stage_failure_persists_exact_resume_command(self):
        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(campaign.cpu_stages,'prepare_dagger_round',side_effect=RuntimeError('durable data unavailable')))
            with self.assertRaisesRegex(RuntimeError,'durable data'):campaign.run(self.report)
        status=json.loads((self.report/'full-campaign-status.json').read_text())
        self.assertEqual(status['state'],'interrupted')
        self.assertIn('-m rl_research.bc_campaign.campaign run --report',status['resume'])
        self.assertNotIn('refit-1',self.events)

    def test_truthy_partial_evaluation_files_do_not_establish_report_completion(self):
        for arm in reporting.ARMS:save(self.bulk/'fits'/arm/'progress.json',dict(updates=20000))
        for r in (1,2):save(self.report/f'round-{r}-evaluation.json',dict(round=r,references={}))
        result=reporting.generate(self.report)
        self.assertFalse(result['campaign_complete'])
        self.assertIn('incomplete',(self.report/'findings.md').read_text())


if __name__=='__main__':unittest.main()
