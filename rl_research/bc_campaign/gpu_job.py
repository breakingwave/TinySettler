"""Detached GPU stage; credentials remain only in inherited environment."""
import argparse,json,traceback,os,time
from pathlib import Path
from rl_research.bc_production_training.data import save

def main(configs,out,group,stage='bc'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    save(out/'job-status.json',dict(state='running',stage=stage,pid=os.getpid(),started_epoch=time.time()))
    try:
        if stage=='bc':
            from .durability_probe import run as probe
            if not (out/'durability-probe/receipt.json').exists():probe(configs,out/'durability-probe',group)
            from rl_research.bc_production_training.ablation import run
            from rl_research.bc_production_training.tracking import Options
            run(configs,out/'fits',packed='packed',device='cuda',resume=True,tracking=Options(group=group))
        elif stage in ('refit-1','refit-2'):
            from .refit import run
            from rl_research.bc_production_training.tracking import Options
            recipe=json.loads(Path(f'/content/bc-prep/round-inputs/round-{stage[-1]}/recipes.json').read_text())
            from .refit_probe import run as probe
            probe(recipe['recipes'],out/f'round-{stage[-1]}-cuda-probe')
            for branch in ('A','B'):
                arguments=recipe['recipes'][branch];latest=Path(arguments['out'])/'latest.pt'
                if latest.exists():arguments['resume']=latest
                run(**arguments,tracking=Options(group=group))
        else:raise ValueError('Unknown GPU stage '+stage)
        save(out/'job-status.json',dict(state='completed',stage=stage,finished_epoch=time.time()))
    except BaseException as exc:
        save(out/'job-status.json',dict(state='interrupted',stage=stage,error=repr(exc),traceback=traceback.format_exc(),finished_epoch=time.time()));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--configs',default='configs');p.add_argument('--out',default='/content/bc-campaign');p.add_argument('--group',required=True);p.add_argument('--stage',default='bc');main(**vars(p.parse_args()))
