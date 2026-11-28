"""Freeze outcome-independent nested subsets, five fits, and screening schedule."""
from pathlib import Path
import json
from .data import Packed,save,sha
from .sampler import VERSION
from rl_research.bc_dagger_stage1.core import stable_seed

def prepare(packed,out,updates=20000):
    if not 1<=updates<=20000:raise ValueError('update budget must be 1..20000')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);d=Packed(packed);dev=[i for i,e in enumerate(d.episodes) if e['split']=='development'];subsets={n:[] for n in (1,3,9)}
    for board in range(1000):
        train=[i for i,e in enumerate(d.episodes) if e['board_id']==board and e['split']=='train']
        train.sort(key=lambda i:stable_seed(20261117,'bc-ablation-nested-v1',d.episodes[i]['episode_id']))
        if len(train)!=9:raise ValueError('nine training games per board')
        for n in subsets:subsets[n].extend(train[:n])
    for n,ids in subsets.items():save(out/f'subset-{n*1000}.json',dict(episode_indices=ids,episode_ids=[d.episodes[i]['episode_id'] for i in ids],selection='lowest stable hash of episode ID within board; independent of outcomes',training_games=len(ids),training_policy_rows=sum(d.episodes[i]['policy_count'] for i in ids),training_value_views=sum(d.episodes[i]['value_count'] for i in ids),development_games=len(dev),development_policy_rows=sum(d.episodes[i]['policy_count'] for i in dev),development_value_views=sum(d.episodes[i]['value_count'] for i in dev),development_indices=dev,packed_manifest_sha256=d.identity))
    fits=[]
    for name,n,seed,coefficient in [('bc-1k',1,17,1),('bc-3k',3,17,1),('bc-9k',9,17,1),('bc-9k-repeat',9,29,1),('bc-9k-policy-only',9,17,0)]:
        cfg=dict(name=name,packed=str(Path(packed).resolve()),packed_manifest_sha256=d.identity,subset=f'subset-{n*1000}.json',subset_sha256=sha(out/f'subset-{n*1000}.json'),seed=seed,training_games=n*1000,development_games=1000,policy_draws_per_fit=updates*1024,value_draws_per_joint_fit=updates*1024,value_coefficient=coefficient,lr=.0003,gradient_clip=1,precision='fp32',batch_size=1024,updates=updates,checkpoint_every=1000,sampler=VERSION,selection='minimum development excess CE',policy_only_value_warning=coefficient==0)
        save(out/f'{name}.json',cfg);fits.append(name)
    existing={e['episode_seed'] for e in d.episodes};board_ids=sorted(range(1000),key=lambda b:stable_seed(20261117,'bc-development-play-128-v1',b))[:128]
    panel=[]
    for b in board_ids:
        for seat in (0,1):
            seed=stable_seed(20261117,'bc-development-play-128-v1',b,seat,'gameplay')
            if seed in existing:raise ValueError('play seed collision')
            panel.append(dict(board_id=b,seat=seat,episode_seed=seed,planning_seed=stable_seed(20261117,'bc-development-play-128-v1',b,seat,'planning')))
    save(out/'play-panel.json',dict(namespace='bc-development-play-128-v1',selection='128 stable-hash selected fixed layouts, both seats; no final-test namespace',actor='greedy masked',games=panel,source_seeds_disjoint=True,teacher_on_learner_turn=False))
    save(out/'ablation.json',dict(fits=fits,common_updates=updates,max_updates=20000,development_games=len(dev),full_ablation_started=False,comparison='five fresh fits, identical seed-17 policy draws and initialization across joint/policy-only arms'))
    d.close()
