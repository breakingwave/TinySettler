"""Synthetic import tests; prohibit all workers, rollout and teacher execution."""
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
from rl_research.bc_production_training.data import save,sha
from rl_research.bc_dagger_stage1 import teacher
from rl_research.bc_campaign import cache_import as c,evaluation,recovery
from rl_research.bc_campaign.tests_recovery import panel_fixture,completed_panel


class CacheImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.data,self.panel=panel_fixture(self.root);self.source=self.root/'round-1-panel'
        self.old,self.old_summary=completed_panel(self.source,self.data,self.panel,wall_seconds=9876.5)
        (self.source/'evaluation.lock').touch()
        self.final=self.root/'final-fit';self.final.mkdir();self.new=self.final/'best-export.pt';shutil.copyfile(self.old,self.new)
        (self.final/'latest.pt').write_bytes(b'full latest Adam/sampler/RNG state at local update5000')
        (self.final/'selected-checkpoint.pt').write_bytes(b'full selected earlier Adam/sampler/RNG state')
        save(self.final/'best.json',dict(checkpoint='selected-checkpoint.pt',update=24000,excess_ce=.2))
        save(self.final/'progress.json',dict(updates=5000))
        files={name:dict(sha256=sha(self.final/file)) for name,file in [('best-export.pt','best-export.pt'),('best-checkpoint.pt','selected-checkpoint.pt'),('checkpoint.pt','latest.pt')]}
        save(self.final/'recovery-verified.json',dict(update=5000,selected_update=24000,files=files))
        self.expected=sha(self.new);self.destination=self.root/'round-2-panel'
    def tearDown(self):self.tmp.cleanup()
    def kwargs(self):return dict(new_checkpoint=self.new,old_checkpoint=self.old,panel=self.panel,dataset=self.data,source=self.source,destination=self.destination,expected_final_sha256=self.expected)
    def forbid_gameplay(self,stack):
        mocks=[]
        for obj,name in [(evaluation,'ProcessPoolExecutor'),(evaluation,'_worker_game'),(evaluation,'_play_game'),(teacher,'score')]:
            mocks.append(stack.enter_context(patch.object(obj,name,side_effect=AssertionError('cache import must execute zero gameplay'))))
        return mocks

    def test_real_ordinary_resume_zero_workers_correct_new_path_original_bytes_unchanged(self):
        before={str(p):(sha(p),p.stat().st_mtime_ns) for p in self.source.iterdir() if p.is_file()}
        with ExitStack() as stack:
            mocks=self.forbid_gameplay(stack);proof=c.import_completed_panel(**self.kwargs())
            for mock in mocks:mock.assert_not_called()
        self.assertEqual(proof['protocol'],c.PROTOCOL);self.assertEqual(proof['games'],256)
        self.assertEqual(len(proof['game_files']),256);self.assertEqual(proof['independent_games_added'],0)
        new=recovery.validate_completed_panel(self.new,self.panel,self.data,self.destination)
        self.assertEqual(new['newly_executed_games'],0);self.assertEqual(new['resumed_games'],256)
        self.assertEqual(new['checkpoint'],str(self.new));self.assertEqual(new['results'],self.old_summary['results'])
        self.assertNotEqual(new['session_seconds'],9876.5)
        self.assertEqual(before,{str(p):(sha(p),p.stat().st_mtime_ns) for p in self.source.iterdir() if p.is_file()})
        self.assertTrue(all(not p.is_symlink() for p in self.destination.iterdir()))
        self.assertEqual(sha(self.destination/'cache-resume-validation.json'),proof['validation']['summary_snapshot_sha256'])
        self.assertTrue(all(v['source_sha256']==v['destination_sha256'] for v in proof['game_files'].values()))
        with ExitStack() as stack:
            self.forbid_gameplay(stack)
            again=evaluation.evaluate(self.new,self.panel,self.data,self.destination,depth=2,workers=1)
        self.assertEqual(again['newly_executed_games'],0);self.assertEqual(again['resumed_games'],256)
        self.assertEqual(sha(self.destination/'cache-resume-validation.json'),proof['validation']['summary_snapshot_sha256'])
        self.assertEqual(sha(self.source/'summary.json'),before[str(self.source/'summary.json')][0])
        from rl_research.bc_campaign.analysis_extra import validated_cache_origin
        checked=validated_cache_origin(self.destination,reference=dict(sha256=teacher.TEACHER_HASH,config=dict(engine_source_hash=teacher.ENGINE_SOURCE_HASH)),root=self.root)
        self.assertTrue(checked['validated']);self.assertEqual(checked['new_rollout_games'],0)

    def test_nonfinal_or_wrong_export_hash_rejected_before_copy(self):
        save(self.final/'progress.json',dict(updates=4000))
        with self.assertRaisesRegex(ValueError,'Final selected'):c.import_completed_panel(**self.kwargs())
        self.assertFalse(self.destination.exists())
        save(self.final/'progress.json',dict(updates=5000))
        bad=self.kwargs();bad['expected_final_sha256']='0'*64
        with self.assertRaises(ValueError):c.import_completed_panel(**bad)
        self.assertFalse(self.destination.exists())
        self.old.write_bytes(b'different old export')
        with self.assertRaisesRegex(ValueError,'differs from canonical'):c.import_completed_panel(**self.kwargs())

    def test_wrong_panel_source_or_reference_rejected(self):
        original=self.panel.read_bytes();value=json.loads(original);value['namespace']='other-development-play-v1';save(self.panel,value)
        with self.assertRaisesRegex(ValueError,'identity changed'):c.import_completed_panel(**self.kwargs())
        self.assertFalse(self.destination.exists());self.panel.write_bytes(original)
        with self.assertRaisesRegex(ValueError,'identity changed'):c.import_completed_panel(**dict(self.kwargs(),depth=1))
        path=self.source/'identity.json';identity=json.loads(path.read_text());identity['evaluation_source_sha256']='changed';save(path,identity)
        with self.assertRaisesRegex(ValueError,'identity changed'):c.import_completed_panel(**self.kwargs())
        self.assertFalse(self.destination.exists())

    def test_existing_destination_and_broken_symlink_rejected(self):
        self.destination.mkdir()
        with self.assertRaisesRegex(ValueError,'fresh destination'):c.import_completed_panel(**self.kwargs())
        self.destination.rmdir();self.destination.symlink_to(self.root/'missing-target')
        with self.assertRaisesRegex(ValueError,'fresh destination'):c.import_completed_panel(**self.kwargs())
        self.assertFalse((self.root/'missing-target').exists())

    def test_incomplete_or_mutated_original_panel_rejected(self):
        game=self.source/'game-014.json';original=game.read_bytes();game.unlink()
        with self.assertRaises(ValueError):c.import_completed_panel(**self.kwargs())
        self.assertFalse(self.destination.exists());game.write_bytes(original)
        row=json.loads(original);row['seconds']+=1;save(game,row)
        with self.assertRaisesRegex(ValueError,'Summary differs'):c.import_completed_panel(**self.kwargs())
        self.assertFalse(self.destination.exists())


if __name__=='__main__':unittest.main()
