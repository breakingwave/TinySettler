"""Short real-data online recovery check, run in the training allocation."""
import copy,json,resource,time,sys
from pathlib import Path
import numpy as np
import torch
from rl_research.bc_production_training.data import Packed,save,sha
from rl_research.bc_production_training.runner import run_fit
from rl_research.bc_production_training.tracking import Options,restore_artifact
from rl_research.bc_production_training.training import Trainer
from rl_research.bc_production_training.smoke import equal
from rl_research.bc_dagger_stage1.fit import load_model

def run(configs,out,group,device='cuda'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);configs=Path(configs)
    config=json.loads((configs/'bc-9k.json').read_text());config.update(name='campaign-durability-probe',updates=3,checkpoint_every=3)
    config['subset']=str((configs/config['subset']).resolve());save(out/'probe-config.json',config)
    started=time.monotonic();run_fit(out/'probe-config.json',out/'fit',device,packed='packed',tracking=Options(group=group))
    event=json.loads((out/'fit/durable-latest.json').read_text());restored=out/'fresh-restore';restore_artifact(event['artifact'],restored)
    subset=json.loads(Path(config['subset']).read_text());data=Packed('packed',verify=True)
    first=Trainer(data,config,subset,device).restore(out/'fit/latest.pt');m1=first.step();expected=copy.deepcopy(first.state())
    second=Trainer(data,config,subset,device).restore(restored/'latest.pt');m2=second.step()
    if not equal(expected,second.state()):raise AssertionError('Downloaded recovery next update is not exact')
    selection=json.loads((restored/'best.json').read_text())
    if selection!=json.loads((out/'fit/best.json').read_text()):raise AssertionError('Selection restoration mismatch')
    ids=data.sampler.pids[:16] if hasattr(data,'sampler') else np.arange(16)
    x,mask,_=data.policy(ids);model=load_model(restored/'best-export.pt','cpu')
    selected=Trainer(data,config,subset,device).restore(restored/f"checkpoint-{selection['update']:06d}.pt")
    with torch.no_grad():
        q,v=selected.model(torch.from_numpy(x).to(device));q2,v2=model(torch.from_numpy(x));m=torch.from_numpy(mask)
        p=q.cpu().masked_fill(~m,-1e9).softmax(-1);p2=q2.masked_fill(~m,-1e9).softmax(-1)
        pd=float((p-p2).abs().max());vd=float((v.cpu().sigmoid()-v2.sigmoid()).abs().max());actions=bool(torch.equal(p.argmax(-1),p2.argmax(-1)))
    if pd>2e-5 or vd>2e-5 or not actions:raise AssertionError('CPU export mismatch')
    np.savez_compressed(out/'export-probe.npz',x=x,mask=mask,prob=p.numpy(),value=v.cpu().sigmoid().numpy(),actions=p.argmax(-1).numpy())
    receipt=dict(passed=True,artifact=event['artifact'],run=json.loads((out/'fit/wandb-status.json').read_text()),same_runtime_downloaded_recovery_exact=True,optimizer_next_step_loss=m2['loss'],selection=selection,cpu_probability_max_abs=pd,cpu_value_max_abs=vd,greedy_actions_equal=actions,seconds=time.monotonic()-started,python=sys.version,torch=torch.__version__,numpy=np.__version__,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu_name=torch.cuda.get_device_name() if device=='cuda' else None,gpu_peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None)
    save(out/'receipt.json',receipt);data.close();return receipt
