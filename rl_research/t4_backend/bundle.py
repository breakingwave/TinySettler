"""Assemble just the audited inputs and implementation for Modal or Colab."""
import argparse
from pathlib import Path
import sysconfig
import tarfile


ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path('rl_research/results/bc-dagger-stage1-preflight-20261116T204000Z-v3')
BOARD = Path('rl_research/results/mac-bc-10000-20261116T220157Z/boards.json')


def build(output, site):
    with tarfile.open(output,'w:gz') as bundle:
        for path in [Path('bc-9k-seed17-20k.pt.gz'),BOARD,AUDIT/'boards.json',AUDIT/'bc/teacher-calls.jsonl',
                     *[p.relative_to(ROOT) for p in sorted((ROOT/AUDIT/'bc/episodes').glob('*.json.gz'))]]:
            bundle.add(ROOT/path,arcname=str(path),recursive=False)
        for module in ('__init__.py','bc_dagger_stage1/__init__.py','bc_alpha_ppo/__init__.py','t4_backend/__init__.py','bc_dagger_stage1/core.py','bc_dagger_stage1/teacher.py',
                       'bc_alpha_ppo/optimization.py','bc_alpha_ppo/train.py','bc_alpha_ppo/rollout.py',
                       'bc_alpha_ppo/storage.py', *['t4_backend/'+name for name in (
                           'backend.py','layout.py','rollout.py','parity.py','benchmark.py','rules.cpp','rare.py','training.py','cold.py','recovery.py','trainer_metrics.py')]):
            path = Path('rl_research')/module
            bundle.add(ROOT/path,arcname=str(path))
        # Use the installed reference bytes and original distribution metadata.
        # teacher.py verifies their identity at import; audit and benchmark fail closed.
        dist = next(site.glob('catanatron-*.dist-info'))
        for p in [*sorted((site/'catanatron').rglob('*.py')),dist/'METADATA',dist/'direct_url.json']:
            bundle.add(p,arcname=str(p.relative_to(site)))
    return output


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--site',type=Path,default=Path(sysconfig.get_path('purelib')))
    args = parser.parse_args()
    build(args.output,args.site)
