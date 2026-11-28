"""Offline synthetic cache accounting; no gameplay, model loads, or network."""
import copy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from . import analysis_extra as a


def fixture(root):
    source=root/'round-1/A/depth-2';destination=root/'round-2/A/depth-2'
    identity=dict(checkpoint_sha256='identical-export',panel_sha256='fixed-panel',teacher_hash='audited-teacher',evaluation_source_sha256='same-evaluator',depth=2)
    a.save(source/'identity.json',identity);a.save(destination/'identity.json',identity)
    rows=[];files={}
    for i in range(256):
        name=f'game-{i:03d}.json'
        row=dict(game_id=f'game-{i}',board_id=i//2,seat=i%2,episode_seed=1000+i,
                 planning_seed=2000+i,identity=identity,status='win' if i%2 else 'loss',seconds=2.,cpu_seconds=1.)
        a.save(source/name,row);shutil.copy2(source/name,destination/name)
        files[name]=dict(source_sha256=a.sha(source/name),destination_sha256=a.sha(destination/name));rows.append(row)
    summary=dict(identity=identity,scheduled_games=256,attempted_games=256,pending_games=0,complete=True,
                 newly_executed_games=256,resumed_games=0,results=rows,session_seconds=512.)
    a.save(source/'summary.json',summary)
    resumed=dict(summary,newly_executed_games=0,resumed_games=256,session_seconds=.1)
    a.save(destination/'summary.json',resumed);shutil.copy2(destination/'summary.json',destination/'cache-resume-validation.json')
    snapshot_sha=a.sha(destination/'cache-resume-validation.json')
    proof=dict(protocol='validated-evaluation-cache-import-v1',source_folder=str(source.resolve()),destination_folder=str(destination.resolve()),
               source_identity_sha256=a.sha(source/'identity.json'),destination_identity_sha256=a.sha(destination/'identity.json'),
               source_summary_sha256=a.sha(source/'summary.json'),engine_source_hash='pinned-engine',games=256,game_files=files,
               validation=dict(ordinary_resume=True,newly_executed_games=0,resumed_games=256,
                   summary_snapshot='cache-resume-validation.json',summary_snapshot_sha256=snapshot_sha,summary_sha256=snapshot_sha),
               **{k:identity[k] for k in ('checkpoint_sha256','panel_sha256','teacher_hash','evaluation_source_sha256')})
    a.save(destination/'cache-origin.json',proof)
    reference=dict(sha256='audited-teacher',config=dict(engine_source_hash='pinned-engine'))
    return source,destination,proof,reference


class CacheAccountingTests(unittest.TestCase):
    def test_valid_cache_has_coverage_without_double_cpu_or_independent_samples(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source,dest,proof,reference=fixture(root)
            result=a.evaluation_cost_accounting(root,reference=reference)
            self.assertEqual(result['covered_panel_games'],512)
            self.assertEqual(result['actual_rollout_attempts'],256)
            self.assertEqual(result['reused_panel_coverage_games'],256)
            self.assertEqual(result['charged_worker_seconds'],512.)
            self.assertEqual(result['charged_cpu_seconds'],256.)
            self.assertEqual(result['new_independent_games_from_reused_panels'],0)
            self.assertEqual(result['by_directory'][str(dest.resolve())]['charged_worker_seconds'],0.)
            difference=a._evaluation_pair(dest,source)
            self.assertEqual(difference['paired_games'],256)
            self.assertEqual(difference['difference'],0.)
            self.assertEqual(difference['board_bootstrap95'],[0.,0.])

    def test_actual_duplicate_without_explicit_proof_is_still_charged(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source,dest,proof,reference=fixture(root)
            (dest/'cache-origin.json').unlink()
            result=a.evaluation_cost_accounting(root,reference=reference)
            self.assertEqual(result['covered_panel_games'],512)
            self.assertEqual(result['actual_rollout_attempts'],512)
            self.assertEqual(result['charged_worker_seconds'],1024.)
            self.assertEqual(result['reused_panel_coverage_games'],0)

    def test_later_zero_rollout_resume_timing_rewrite_preserves_proof(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source,dest,proof,reference=fixture(root)
            current=a.read(dest/'summary.json');current['session_seconds']=.2;current['resumed_games']=256
            a.save(dest/'summary.json',current)
            self.assertTrue(a.validated_cache_origin(dest,reference=reference,root=root)['validated'])

    def test_any_new_rollout_makes_cache_cost_dedup_invalid(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source,dest,proof,reference=fixture(root)
            current=a.read(dest/'summary.json');current.update(newly_executed_games=1,resumed_games=255)
            a.save(dest/'summary.json',current)
            with self.assertRaisesRegex(ValueError,'zero-rollout'):a.evaluation_cost_accounting(root,reference=reference)

    def test_model_identity_game_hash_and_engine_mismatches_rejected(self):
        for variant in ('checkpoint','receipt','engine','snapshot','source-summary'):
            with self.subTest(variant=variant),TemporaryDirectory() as tmp:
                root=Path(tmp);source,dest,proof,reference=fixture(root)
                if variant=='checkpoint':
                    value=a.read(dest/'identity.json');value['checkpoint_sha256']='different';a.save(dest/'identity.json',value)
                elif variant=='receipt':
                    value=a.read(dest/'game-000.json');value['seconds']=3.;a.save(dest/'game-000.json',value)
                elif variant=='engine':reference['config']['engine_source_hash']='different'
                elif variant=='snapshot':a.save(dest/'cache-resume-validation.json',dict(tampered=True))
                else:a.save(source/'summary.json',dict(tampered=True))
                with self.assertRaises(ValueError):a.evaluation_cost_accounting(root,reference=reference)

    def test_missing_reference_or_incomplete_fixed_panel_rejected(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source,dest,proof,reference=fixture(root)
            with self.assertRaisesRegex(ValueError,'teacher/engine'):a.evaluation_cost_accounting(root)
            (dest/'game-255.json').unlink()
            with self.assertRaisesRegex(ValueError,'membership'):a.evaluation_cost_accounting(root,reference=reference)


if __name__=='__main__':unittest.main()
