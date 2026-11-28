"""Explicit production entry point. Preparation never calls this module."""
import argparse,json
from pathlib import Path
from .runner import run_fit
from .tracking import Options,add_arguments,options_from_kwargs

def run(configs,out,packed=None,device='cpu',resume=False,tracking=None):
    configs=Path(configs);out=Path(out);schedule=json.loads((configs/'ablation.json').read_text())
    for name in schedule['fits']:
        target=out/name;checkpoint=target/'latest.pt'
        if checkpoint.exists() and not resume:raise ValueError('existing fit requires --resume')
        run_fit(configs/f'{name}.json',target,device,str(checkpoint) if checkpoint.exists() else None,packed,tracking)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--configs',required=True);p.add_argument('--out',required=True);p.add_argument('--packed');p.add_argument('--device',default='cpu');p.add_argument('--resume',action='store_true');add_arguments(p);kw=vars(p.parse_args());kw['tracking']=options_from_kwargs(kw);run(**kw)
