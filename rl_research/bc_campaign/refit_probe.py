"""Bounded fresh-aggregate CUDA check inside each admitted refit allocation."""
import copy,json,time
from pathlib import Path
import numpy as np
import torch
from rl_research.bc_production_training.data import save,sha
from rl_research.bc_production_training.smoke import equal
from rl_research.bc_dagger_stage1.fit import atomic_save,load_model
from .data import Composite
from .continuation import CampaignTrainer,initialize_parent


def run(recipes,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);receipts={};start=time.monotonic()
    for branch,args in recipes.items():
        config_path=Path(args['config_path']);c=json.loads(config_path.read_text());s=json.loads((config_path.parent/c['subset']).read_text());identity=c['continuation']
        d=Composite(args['composite'],verify=True,component_roots=args['component_roots']);folder=out/branch;folder.mkdir(exist_ok=True)
        try:
            t=CampaignTrainer(d,c,s,'cuda');initialize_parent(t,args['parent_checkpoint'],expected_parent_sha256=identity['parent_checkpoint_sha256'],expected_parent_code_sha256=identity['parent_code_sha256'],branch=identity['branch'],round_index=identity['round'])
            losses=[t.step() for _ in range(3)];atomic_save(t.state(),folder/'recovery.pt');first=t.step();expected=copy.deepcopy(t.state());u=CampaignTrainer(d,c,s,'cuda').restore(folder/'recovery.pt');second=u.step()
            if not equal(expected,u.state()):raise AssertionError('Aggregate CUDA exact next update recovery failed')
            u.export(folder/'export.pt');cpu=load_model(folder/'export.pt','cpu');ids=u.sampler.pids[:16];x,mask,_=d.policy(ids)
            with torch.no_grad():
                q,v=u.model(torch.from_numpy(x).cuda());cq,cv=cpu(torch.from_numpy(x));m=torch.from_numpy(mask);p=q.cpu().masked_fill(~m,-1e9).softmax(-1);cp=cq.masked_fill(~m,-1e9).softmax(-1)
                pd=float((p-cp).abs().max());vd=float((v.cpu().sigmoid()-cv.sigmoid()).abs().max());actions=bool(torch.equal(p.argmax(-1),cp.argmax(-1)))
            if pd>2e-5 or vd>2e-5 or not actions:raise AssertionError('Aggregate CPU export numerical mismatch')
            counts=dict(u.sampler.counts)
            if branch=='B' and counts.get('policy_source:dagger',0)==0:raise AssertionError('No DAgger sample reached CUDA fixture')
            receipts[branch]=dict(passed=True,updates=4,optimizer_next_step_exact=True,loss=second['loss'],probability_max_abs=pd,value_max_abs=vd,actions_equal=actions,dataset_sha256=d.identity,adapter_code_sha256=u.campaign_code_identity,source_exposures={k:v for k,v in counts.items() if 'source:' in k},mean_step_seconds=float(np.mean([m['step_seconds'] for m in losses])),gpu_peak_bytes=torch.cuda.max_memory_allocated())
        finally:d.close()
    result=dict(passed=True,synthetic_budget_note='Four fresh diagnostic updates per branch; actual5000-update branches initialize separately from declared parents, no scientific updates consumed.',seconds=time.monotonic()-start,branches=receipts,torch=torch.__version__,gpu_name=torch.cuda.get_device_name());save(out/'receipt.json',result)
    # Keep only compact receipt; diagnostics are not campaign candidate states.
    import shutil
    for branch in recipes:shutil.rmtree(out/branch)
    return result
