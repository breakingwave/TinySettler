"""Check real off-runtime artifacts without advancing a campaign branch."""
import argparse
import copy
import json
import os
from pathlib import Path
import time


def run(report, round_index, out):
    report, out = Path(report).resolve(), Path(out).resolve()
    if out.exists():
        raise ValueError('Use a fresh diagnostic directory')
    out.mkdir(parents=True)
    os.environ.update(WANDB_CACHE_DIR=str(out/'wandb-cache'),
                      WANDB_DATA_DIR=str(out/'wandb-data'),
                      WANDB_SILENT='true')
    from rl_research.bc_production_training.tracking import restore_artifact
    from rl_research.bc_production_training.data import sha, save
    from rl_research.bc_production_training.smoke import equal
    from rl_research.bc_campaign.data import Composite
    from rl_research.bc_campaign.continuation import CampaignTrainer
    import torch
    import numpy as np
    torch.set_num_threads(1)
    c = json.loads((report/'campaign.json').read_text())
    bulk = Path(c['bulk'])
    prepared = json.loads((report/f'round-{round_index}-prepared.json').read_text())
    results = {}
    started = time.monotonic()
    for branch in ('A', 'B'):
        local = bulk/'refits'/f'round-{round_index}'/branch
        durable = json.loads((local/'durable-latest.json').read_text())
        folder = out/branch
        latest_path = restore_artifact(durable['artifact'], folder)
        receipt = json.loads((folder/'recovery-verified.json').read_text())
        if sha(latest_path) != sha(local/'latest.pt'):
            raise AssertionError('Server latest differs from verified VPS mirror')
        selection = json.loads((folder/'best.json').read_text())
        selected_path = folder/receipt['selected_checkpoint_filename']
        if sha(selected_path) != sha(local/selection['checkpoint']):
            raise AssertionError('Server selected optimizer differs from mirror')
        selected = torch.load(selected_path, map_location='cpu', weights_only=False)
        export = torch.load(folder/'best-export.pt', map_location='cpu', weights_only=False)
        if not equal(selected['model'], export['model']):
            raise AssertionError('Selected full model/export differ')
        config = json.loads((folder/'config.json').read_text())
        subset = json.loads((folder/'subset.json').read_text())
        data = Composite(prepared['recipes'][branch]['composite'], verify=True)
        try:
            t = CampaignTrainer(data, config, subset, 'cpu').restore(latest_path)
            before = t.state()
            total = before['total_updates']
            if {int(v['step']) for v in before['optimizer']['state'].values()} != {total}:
                raise AssertionError('Restored Adam counters differ from latest update')
            first = t.step()
            expected = copy.deepcopy(t.state())
            del t
            u = CampaignTrainer(data, config, subset, 'cpu').restore(latest_path)
            second = u.step()
            if not equal(expected, u.state()) or first['loss'] != second['loss']:
                raise AssertionError('Repeated CPU next update differs after server recovery')
            results[branch] = dict(passed=True, artifact=durable['artifact'],
                receipt_update=receipt['update'], latest_total_updates=total,
                selected_total_updates=selected.get('total_updates', selected['updates']),
                latest_sha256=sha(latest_path), selected_sha256=sha(selected_path),
                export_sha256=sha(folder/'best-export.pt'),
                restored_files=len(receipt['files']), cpu_next_step_exact=True,
                optimizer_steps_preserved=True, selected_model_export_exact=True,
                cpu_diagnostic_loss=second['loss'])
            del u, expected, before, selected, export
        finally:
            data.close()
    result = dict(passed=True, round=round_index, branches=results,
        seconds=time.monotonic()-started, torch=torch.__version__, numpy=np.__version__,
        scope='Actual W&B artifacts after T4 shutdown; strict CPU restore and repeated CPU next-step determinism. GPU-to-CPU bitwise update equality is not claimed. Diagnostic updates do not modify campaign branches.',
        scientific_branch_updates_consumed=0)
    save(report/f'round-{round_index}-server-recovery-probe.json', result)
    save(out/'receipt.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--report', required=True)
    p.add_argument('--round', type=int, choices=(1, 2), required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    print(json.dumps(run(args.report, args.round, args.out), indent=2))
