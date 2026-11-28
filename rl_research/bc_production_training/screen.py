"""Prepared 256-game screening schedule; never invoked by preparation."""
import argparse,json
from pathlib import Path
import numpy as np
from .evaluate import play
from .data import save

def screen(configs,fits,dataset,out):
    configs=Path(configs);fits=Path(fits);out=Path(out);schedule=json.loads((configs/'ablation.json').read_text());summaries={}
    for name in schedule['fits']:
        expected=json.loads((configs/f'{name}.json').read_text())['updates'];progress=json.loads((fits/name/'progress.json').read_text())
        if progress['updates']!=expected:raise ValueError('incomplete fit: '+name)
        play(fits/name/'best-export.pt',configs/'play-panel.json',dataset,out/name/'depth-2',2)
        s=json.loads((out/name/'depth-2/summary.json').read_text())
        if s['games']!=256 or s['terminal']!=256 or s['errors']:raise ValueError('incomplete screening: '+name)
        summaries[name]=s
    # Frozen screening rule: primary D2 wins, then development excess CE, then name.
    best=sorted(schedule['fits'],key=lambda n:(-summaries[n]['wins'],json.loads((fits/n/'best.json').read_text())['excess_ce'],n))[:2]
    for name in best:play(fits/name/'best-export.pt',configs/'play-panel.json',dataset,out/name/'depth-1',1)
    rng=np.random.default_rng(1717);base=np.asarray([r['win'] for r in summaries['bc-9k']['results']],float).reshape(128,2).mean(1);differences={}
    for name,s in summaries.items():
        delta=np.asarray([r['win'] for r in s['results']],float).reshape(128,2).mean(1)-base
        boot=delta[rng.integers(128,size=(5000,128))].mean(1);differences[name]=dict(difference=float(delta.mean()),paired_board_bootstrap95=np.quantile(boot,[.025,.975]).tolist())
    save(out/'screening-summary.json',dict(primary_reference='audited depth two',depth_one_shortlist=best,depth_two_wins={n:s['wins'] for n,s in summaries.items()},differences_to_bc9k=differences,interpretation='Development screening; no final 10000-game benchmark or planning-value validation.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--configs',required=True);p.add_argument('--fits',required=True);p.add_argument('--dataset',required=True);p.add_argument('--out',required=True);a=p.parse_args();screen(**vars(a))
