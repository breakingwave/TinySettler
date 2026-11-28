"""Import identical-policy completed panel receipts without executing gameplay.

Standalone orchestration only; frozen evaluator/teacher/collector code is not
modified. The original panel remains immutable. The ordinary evaluator derives a
new destination summary exclusively through its all-games-present resume path.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from rl_research.bc_campaign import evaluation,recovery
from rl_research.bc_campaign.cpu_stages import fit_artifacts
from rl_research.bc_dagger_stage1 import teacher
from rl_research.bc_production_training.data import save,sha

PROTOCOL='validated-evaluation-cache-import-v1'


@contextmanager
def source_lock(source):
    # Existing real panels have this lock. Never create or rewrite it.
    with (source/'evaluation.lock').open('r') as stream:
        fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def _final_export(checkpoint,expected):
    artifacts=fit_artifacts(checkpoint.parent,5000)
    if artifacts is None or Path(artifacts['export']).resolve()!=checkpoint or artifacts['export_sha256']!=expected or sha(checkpoint)!=expected:
        raise ValueError('Final selected export must be verified after all 5000 round updates')
    return artifacts


def import_completed_panel(*,new_checkpoint,old_checkpoint,panel,dataset,source,destination,
                           expected_final_sha256,depth=2,options=None):
    """Publish a fresh cache folder; refuse changed identities or existing output.

    ``expected_final_sha256`` must be captured after final durable selection. No
    outcome-based filtering occurs: all 256 source attempts, including errors and
    truncations, are imported. Failed staging remains explicit for inspection.
    """
    if Path(destination).exists() or Path(destination).is_symlink():raise ValueError('Cache import requires a fresh destination')
    new_checkpoint,old_checkpoint,panel,dataset,source,destination=map(
        lambda p:Path(p).resolve(),(new_checkpoint,old_checkpoint,panel,dataset,source,destination))
    if destination.exists() or destination.is_symlink():raise ValueError('Cache import requires a fresh destination')
    if not isinstance(expected_final_sha256,str) or len(expected_final_sha256)!=64:raise ValueError('Explicit final export SHA256 required')
    if depth not in (1,2):raise ValueError('Reference depth must be 1 or 2')
    final=_final_export(new_checkpoint,expected_final_sha256)
    if sha(old_checkpoint)!=expected_final_sha256:raise ValueError('Final selected export differs from canonical old export')
    start=time.monotonic();staging=None
    with source_lock(source):
        old=recovery.validate_completed_panel(old_checkpoint,panel,dataset,source,depth=depth,options=options)
        if old is None:raise ValueError('Canonical panel is not complete')
        names=['identity.json',*[f'game-{i:03d}.json' for i in range(256)]]
        source_hashes={name:sha(source/name) for name in [*names,'summary.json']}
        for name in names:
            if (source/name).is_symlink() or not (source/name).is_file():raise ValueError('Canonical cache requires regular immutable files')
        destination.parent.mkdir(parents=True,exist_ok=True)
        staging=Path(tempfile.mkdtemp(prefix=destination.name+'.cache-import-',dir=destination.parent))
        try:
            for name in names:
                shutil.copyfile(source/name,staging/name)
                if sha(staging/name)!=source_hashes[name]:raise ValueError('Copied game/identity bytes changed')
            identity=json.loads((staging/'identity.json').read_text())
            proof=dict(protocol=PROTOCOL,source_folder=str(source),destination_folder=str(destination),
                source_checkpoint=str(old_checkpoint),destination_checkpoint=str(new_checkpoint),
                source_identity_sha256=source_hashes['identity.json'],destination_identity_sha256=sha(staging/'identity.json'),
                source_summary_sha256=source_hashes['summary.json'],checkpoint_sha256=expected_final_sha256,
                panel_sha256=sha(panel),teacher_hash=identity['teacher_hash'],engine_source_hash=teacher.ENGINE_SOURCE_HASH,
                evaluation_source_sha256=identity['evaluation_source_sha256'],contract=identity['contract'],options=identity['options'],
                games=256,newly_executed_games=0,resumed_games=256,independent_games_added=0,
                game_files={name:dict(source_sha256=source_hashes[name],destination_sha256=sha(staging/name)) for name in names[1:]},
                final_fit=dict(directory=str(new_checkpoint.parent),local_updates=5000,
                               selected_export_sha256=final['export_sha256'],latest_sha256=final['latest_sha256']),
                cost_rule='Charge canonical physical game receipts once; only import/verification/sync overhead is new.',
                inference='Exact export bytes and frozen panel/reference identities; all source attempts retained.',
                utility_source_sha256=sha(__file__),created_epoch=time.time(),validation=None)
            save(staging/'cache-origin.json',proof)
            if (staging/'summary.json').exists():raise AssertionError('Old summary must never be copied')
            # All 256 validated files exist in private staging, so the unchanged
            # evaluator has pending=[] and cannot create a worker or play a game.
            opts=dict(identity['options']);opts.pop('depth')
            summary=evaluation.evaluate(new_checkpoint,panel,dataset,staging,depth=depth,workers=1,**opts)
            if not summary['complete'] or summary['attempted_games']!=256 or summary['newly_executed_games']!=0 or summary['resumed_games']!=256:
                raise AssertionError('Cache derivation failed zero-game ordinary-resume contract')
            if summary['results']!=old['results']:raise AssertionError('Imported fixed-attempt outcomes changed')
            recovery.validate_completed_panel(new_checkpoint,panel,dataset,staging,depth=depth,options=options)
            _final_export(new_checkpoint,expected_final_sha256)
            if sha(old_checkpoint)!=expected_final_sha256 or any(sha(source/name)!=digest for name,digest in source_hashes.items()):
                raise ValueError('Canonical source or final selected export changed during import')
            shutil.copyfile(staging/'summary.json',staging/'cache-resume-validation.json')
            snapshot_sha=sha(staging/'cache-resume-validation.json')
            proof['validation']=dict(ordinary_resume=True,newly_executed_games=0,resumed_games=256,
                summary_snapshot='cache-resume-validation.json',summary_snapshot_sha256=snapshot_sha,
                summary_sha256=snapshot_sha,seconds=time.monotonic()-start)
            save(staging/'cache-origin.json',proof)
            if destination.exists() or destination.is_symlink():raise ValueError('Destination appeared during cache import; refusing replacement')
            os.rename(staging,destination)
            return proof
        except BaseException:
            # Preserve the isolated failed import; never replace an existing
            # destination or remove canonical data to retry an import.
            if staging is not None and staging.exists():
                save(staging/'cache-import-failure.json',dict(failed_epoch=time.time(),destination=str(destination),published=False))
            raise


def main():
    parser=argparse.ArgumentParser(__doc__)
    for name in ('new-checkpoint','old-checkpoint','panel','dataset','source','destination','expected-final-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--depth',type=int,choices=(1,2),default=2)
    args=vars(parser.parse_args());result=import_completed_panel(**args)
    print(json.dumps(dict(protocol=result['protocol'],destination=result['destination_folder'],games=result['games'],
                          newly_executed_games=0,resumed_games=256,checkpoint_sha256=result['checkpoint_sha256'])))


if __name__=='__main__':main()
