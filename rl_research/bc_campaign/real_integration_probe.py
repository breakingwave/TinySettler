"""Disposable CPU recovery check on real accepted learner-game shards.

No games are launched. Scientific A/B branches are untouched. The tiny six-episode
sampling subset and small batches are explicit diagnostics, not a campaign fit.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from rl_research.bc_production_training.data import save,sha
from rl_research.bc_production_training.smoke import equal
from rl_research.bc_dagger_stage1.fit import atomic_save,load_model
from .data import pack_delta,create_composite,Composite
from .continuation import CampaignTrainer,initialize_parent


def run(report,out,games=3):
    report=Path(report).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    c=json.loads((report/'campaign.json').read_text());bulk=Path(c['bulk']);parent=json.loads((report/'parent.json').read_text());collection=bulk/'rounds/round-1/collection';receipts=[]
    for p in sorted((collection/'games').glob('*/receipt.json')):
        receipt=json.loads(p.read_text())
        if receipt['accepted']:receipts.append(receipt)
        if len(receipts)==games:break
    if len(receipts)!=games:raise ValueError('Not enough accepted fixed-schedule games yet')
    start=time.monotonic();delta=out/'delta';pack_delta(receipts,delta,base_packed=c['packed'],round_index=1,incoming_policy_sha256=parent['export_sha256'],expected_jobs=[x['job'] for x in receipts]);composite=out/'composite';create_composite(c['packed'],[delta],composite);data=Composite(composite,verify=True)
    try:
        old=[i for i,e in enumerate(data.episodes) if e['split']=='train' and e['source']=='expert_bc'][:games]
        new=[i for i,e in enumerate(data.episodes) if e['source']=='dagger'];dev=[i for i,e in enumerate(data.episodes) if e['split']=='development'][:3]
        subset=dict(episode_indices=old+new,development_indices=dev,packed_manifest_sha256=data.identity,diagnostic_only=True)
        config=dict(name='real-accepted-label-integration-probe',seed=177,packed_manifest_sha256=data.identity,lr=.0003,batch_size=16,value_coefficient=1,updates=5000,checkpoint_every=1000,diagnostic_only=True)
        t=CampaignTrainer(data,config,subset);initialize_parent(t,parent['checkpoint'],expected_parent_sha256=parent['checkpoint_sha256'],expected_parent_code_sha256=t.code_identity,branch='dagger',round_index=1,collection_policy_sha256=parent['export_sha256'])
        source_count=0;parity=[]
        for ei in new:
            ep=data.episodes[ei];ids=np.arange(ep['policy_start'],ep['policy_start']+min(16,ep['policy_count']));x,mask,target=data.policy(ids)
            if x.dtype!=np.float32 or not np.isfinite(x).all() or not np.allclose(target.sum(1),1) or np.any(target[~mask]):raise AssertionError('Real packed FP32/mask/tie target failure')
            vx,z=data.values(np.arange(ep['value_start'],ep['value_start']+ep['value_count']))
            if not np.all(z.reshape(-1,2).sum(1)==1):raise AssertionError('Terminal perspective pairing')
            parity.append(dict(episode_id=ep['episode_id'],policy_labels=ep['policy_count'],value_views=ep['value_count'],fp32_finite_masked_targets=True,terminal_pairs=True))
        for _ in range(2):t.step()
        atomic_save(t.state(),out/'recovery.pt');first=t.step();expected=copy.deepcopy(t.state());u=CampaignTrainer(data,config,subset).restore(out/'recovery.pt');second=u.step()
        if not equal(expected,u.state()):raise AssertionError('Real-label CPU continuation/recovery mismatch')
        u.export(out/'export.pt');model=load_model(out/'export.pt','cpu')
        px,mask,target=data.policy(np.arange(data.episodes[new[0]]['policy_start'],data.episodes[new[0]]['policy_start']+8))
        with torch.no_grad():
            a,b=u.model(torch.from_numpy(px));aa,bb=model(torch.from_numpy(px));m=torch.from_numpy(mask);actions=torch.equal(a.masked_fill(~m,-1e9).argmax(-1),aa.masked_fill(~m,-1e9).argmax(-1))
        if not torch.equal(a,aa) or not torch.equal(b,bb) or not actions:raise AssertionError('CPU export mismatch')
        result=dict(passed=True,diagnostic_only=True,games=len(receipts),fresh_games_launched=0,logical_optimizer_updates=3,physical_optimizer_updates_including_recovery_replay=4,batch_size=16,optimizer_parent_update=20000,parent_model_sha256=parent['checkpoint_sha256'],dataset_sha256=data.identity,exact_next_optimizer_state=True,export_exact=True,episode_checks=parity,source_exposures={k:v for k,v in u.sampler.counts.items() if 'source:' in k},seconds=time.monotonic()-start,loss=second['loss'])
        if result['source_exposures'].get('policy_source:dagger',0)==0:raise AssertionError('No actual learner data fitted in diagnostic')
        save(out/'receipt.json',result);save(report/'real-label-integration-probe.json',dict(result,out=str(out)));return result
    finally:data.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',required=True);p.add_argument('--out',required=True);p.add_argument('--games',type=int,default=3);print(json.dumps(run(**vars(p.parse_args()))))
