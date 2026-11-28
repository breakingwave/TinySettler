"""Explicit cross-dataset continuation, separate from strict within-round resume.

The production Trainer and sampler source are unchanged. This adapter adds a
code-bound campaign sampler and parent provenance; no implicit warm starts.
"""
from pathlib import Path
import copy
import hashlib
from collections import Counter
import numpy as np
import torch
from rl_research.bc_dagger_stage1.core import validate_contract
from rl_research.bc_production_training.data import sha, save
from rl_research.bc_production_training.training import Trainer
from rl_research.bc_production_training.sampler import Sampler

SAMPLER_VERSION='bc-dagger-source-accounting-v1'


def campaign_code_identity(base_identity):
    paths=[Path(__file__),Path(__file__).with_name('data.py'),Path(__file__).with_name('refit.py')]
    return hashlib.sha256(base_identity.encode()+b''.join(p.name.encode()+p.read_bytes() for p in sorted(paths))).hexdigest()


class CampaignSampler(Sampler):
    """Identical draws/weights; actual component exposures replace the BC label."""
    def draw(self,n):
        pi,vi=super().draw(n)
        self.counts['source:expert_bc']-=n
        for mode,rows in [('policy',self.data.p[pi]),('value',self.data.v[vi])]:
            episodes,counts=np.unique(rows['episode'],return_counts=True)
            for ei,count in zip(episodes,counts):
                e=self.data.episodes[int(ei)];source=e.get('source','expert_bc');count=int(count)
                self.counts[f'{mode}_source:{source}']+=count
                self.counts[f'{mode}_round:{e.get("round",0)}']+=count
                if mode=='policy':self.counts[f'source:{source}']+=count
        return pi,vi
    def state(self):
        s=super().state();s['campaign_sampler_version']=SAMPLER_VERSION;return s
    def restore(self,state):
        if state.get('campaign_sampler_version')!=SAMPLER_VERSION:raise ValueError('campaign sampler identity mismatch')
        return super().restore(state)


class CampaignTrainer(Trainer):
    def __init__(self,data,config,subset,device='cpu'):
        super().__init__(data,config,subset,device)
        # Reuse the already initialized identical sampler arrays; avoid a second
        # O(dataset) weight allocation during construction.
        self.sampler.__class__=CampaignSampler
        self.campaign_code_identity=campaign_code_identity(self.code_identity)
        self.continuation=None
    def state(self):
        s=super().state()
        s['campaign_code_sha256']=self.campaign_code_identity
        s['continuation']=copy.deepcopy(self.continuation)
        s['total_updates']=(self.continuation['parent_total_updates'] if self.continuation else 0)+self.updates
        return s
    def restore(self,path):
        # Validate adapter identity first; parent Trainer still checks its exact
        # config, subset, dataset, contract, teacher and code as before.
        s=torch.load(path,map_location='cpu',weights_only=False)
        if s.get('campaign_code_sha256')!=self.campaign_code_identity:raise ValueError('campaign resume code mismatch')
        super().restore(path);self.continuation=copy.deepcopy(s.get('continuation'))
        expected=(self.continuation['parent_total_updates'] if self.continuation else 0)+self.updates
        if s.get('total_updates')!=expected:raise ValueError('campaign update provenance mismatch')
        return self
    def step(self,n=None):
        m=super().step(n);m['total_updates']=(self.continuation['parent_total_updates'] if self.continuation else 0)+self.updates
        m['source_exposures']={k:v for k,v in self.sampler.counts.items() if '_source:' in k or '_round:' in k}
        return m
    def export(self,path):
        super().export(path)
        from rl_research.bc_dagger_stage1.fit import atomic_save
        s=torch.load(path,map_location='cpu',weights_only=False)
        s.update(campaign_code_sha256=self.campaign_code_identity,continuation=self.continuation,total_updates=(self.continuation['parent_total_updates'] if self.continuation else 0)+self.updates)
        atomic_save(s,path)


def initialize_parent(trainer,parent_checkpoint,*,expected_parent_sha256,expected_parent_code_sha256,branch,round_index,provenance_path=None,parent_run_id=None,collection_policy_sha256=None):
    """Begin a new immutable round, preserving model+Adam, fresh sampler streams.

    Use this only to fork a parent or move a branch's LATEST state to its next
    round. Collection may use a different selected-best export; record its hash.
    Ordinary restart inside the round uses CampaignTrainer.restore instead.
    """
    if not isinstance(trainer,CampaignTrainer):raise TypeError('CampaignTrainer required')
    if trainer.updates or trainer.continuation is not None or trainer.sampler.counts:raise ValueError('continuation requires a fresh trainer')
    if branch not in ('continued-bc','dagger') or round_index not in (1,2):raise ValueError('branch/round')
    if sha(parent_checkpoint)!=expected_parent_sha256:raise ValueError('parent checkpoint hash mismatch')
    s=torch.load(parent_checkpoint,map_location='cpu',weights_only=False);validate_contract(s['contract'])
    if s['code_sha256']!=expected_parent_code_sha256 or s['code_sha256']!=trainer.code_identity:raise ValueError('parent code mismatch')
    if s['teacher_hash']!=trainer.data.manifest['teacher_hash']:raise ValueError('parent teacher mismatch')
    if s['config']['value_coefficient']!=1 or trainer.config['value_coefficient']!=1:raise ValueError('joint-model parent required')
    if any(group['lr']!=trainer.config['lr'] for group in s['optimizer']['param_groups']):raise ValueError('optimizer learning-rate mismatch')
    if trainer.config.get('updates',5000)!=5000:raise ValueError('campaign continuation rounds require 5000 local updates')
    if round_index==1:
        if s.get('continuation') is not None:raise ValueError('first round requires common BC parent')
    else:
        p=s.get('continuation')
        if not p or p['branch']!=branch or p['round']!=1 or s['updates']!=5000:raise ValueError('round two requires branch latest completed round-one state')
        if s.get('campaign_code_sha256')!=trainer.campaign_code_identity:raise ValueError('parent campaign code mismatch')
    trainer.model.load_state_dict(s['model']);trainer.optimizer.load_state_dict(s['optimizer']);trainer.baseline=copy.deepcopy(s.get('baseline'))
    # Loading model/Adam does not restore the old sampler or any old RNG stream.
    parent_total=int(s.get('total_updates',s['updates']))
    trainer.continuation=dict(operation='explicit-parent-continuation-v1',branch=branch,round=round_index,parent_checkpoint_sha256=expected_parent_sha256,parent_code_sha256=expected_parent_code_sha256,parent_dataset_sha256=s['packed_manifest_sha256'],parent_subset=s['subset'],parent_run_id=parent_run_id,parent_local_updates=int(s['updates']),parent_total_updates=parent_total,dataset_sha256=trainer.data.identity,sampler_seed=trainer.config['seed'],sampler_version=SAMPLER_VERSION,local_updates_start=0,round_updates=5000,collection_policy_sha256=collection_policy_sha256,optimizer='preserved Adam including moments and step counts',sampler='fresh independent deterministic policy/value streams')
    if provenance_path:save(provenance_path,trainer.continuation)
    return trainer
