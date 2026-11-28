"""Refit orchestration fixtures. A fast synthetic clock crosses validation
boundaries with five real tiny updates; this is not a 5000-update experiment.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from rl_research.bc_production_training.data import Packed,save,sha
from rl_research.bc_production_training.training import Trainer
from rl_research.bc_production_training.tracking import Options,restore_recovery
from rl_research.bc_production_training.smoke import equal
from rl_research.bc_dagger_stage1.fit import atomic_save
from .tests_data import DataTests
from .data import create_composite,Composite,training_subset
from .continuation import CampaignTrainer
from . import refit


class FastFixtureTrainer(CampaignTrainer):
    def step(self,n=None):
        m=super().step(4);self.updates+=999
        m['update']=self.updates;m['total_updates']=self.continuation['parent_total_updates']+self.updates
        return m


class RefitTests(unittest.TestCase):
    def setUp(self):
        self.fixture=DataTests();self.fixture.setUp();self.root=self.fixture.root
        base=Packed(self.fixture.base);subset=dict(episode_indices=[i for i,e in enumerate(base.episodes) if e['split']=='train'],packed_manifest_sha256=base.identity)
        cfg=dict(seed=17,packed_manifest_sha256=base.identity,lr=.0003,batch_size=4,value_coefficient=1,updates=20000)
        parent=Trainer(base,cfg,subset);parent.step(4);parent.baseline=dict(coefficients=[0.,0.],fit_split='train')
        self.parent=self.root/'parent.pt';atomic_save(parent.state(),self.parent);self.parent_state=copy.deepcopy(parent.state());self.export=self.root/'parent-export.pt';parent.export(self.export);self.selection=self.root/'parent-best.json';save(self.selection,dict(update=1,excess_ce=.1));base.close()
        composite=self.root/'composite';create_composite(self.fixture.base,[],composite);d=Composite(composite,cache_mb=0)
        sub=training_subset(d);save(self.root/'subset.json',sub)
        ident=dict(branch='continued-bc',round=1,parent_checkpoint_sha256=sha(self.parent),parent_code_sha256=parent.code_identity,eligible_checkpoint_sha256=sha(self.parent),eligible_export_sha256=sha(self.export),eligible_selection_sha256=sha(self.selection),collection_policy_sha256=sha(self.export))
        self.config=dict(name='refit-fixture',seed=417,packed=str(composite),packed_manifest_sha256=d.identity,subset='subset.json',subset_sha256=sha(self.root/'subset.json'),updates=5000,checkpoint_every=1000,batch_size=1024,lr=.0003,value_coefficient=1,precision='fp32',continuation=ident)
        self.config_path=self.root/'config.json';save(self.config_path,self.config);d.close()
    def tearDown(self):self.fixture.tearDown()
    def args(self):
        return dict(parent_checkpoint=self.parent,eligible_checkpoint=self.parent,eligible_export=self.export,eligible_selection=self.selection,device='cpu')
    def test_offline_enabled_tracking_prior_selection_and_durable_layout(self):
        out=self.root/'fit'
        fake_metrics=lambda *a,**k:{'policy/all':{'excess_ce':1.},'value/all':{'bce':.7}}
        with patch.object(refit,'CampaignTrainer',FastFixtureTrainer),patch.object(refit,'metrics',side_effect=fake_metrics):
            result=refit.run(self.config_path,out,**self.args(),tracking=Options(mode='offline',log_every=2,group='synthetic-refit'))
        self.assertEqual(result['updates'],5000);self.assertEqual(result['total_updates'],5001)
        best=json.loads((out/'best.json').read_text());self.assertEqual(best['update'],1);self.assertEqual(best['checkpoint'],'selected-checkpoint.pt')
        selected=torch.load(out/'selected-checkpoint.pt',map_location='cpu',weights_only=False)
        self.assertTrue(equal(selected['optimizer'],self.parent_state['optimizer']))
        self.assertTrue((out/'wandb-finished.json').exists());self.assertEqual(len(list(out.glob('metrics-*.json'))),5)
        receipt=json.loads((out/'durable-latest.json').read_text());fresh=self.root/'restored';restore_recovery(receipt['path'],fresh)
        self.assertTrue((fresh/'selected-checkpoint.pt').exists());self.assertTrue(equal(torch.load(fresh/'selected-checkpoint.pt',weights_only=False)['optimizer'],self.parent_state['optimizer']))
        with patch.object(refit,'CampaignTrainer',FastFixtureTrainer),patch.object(refit,'metrics',side_effect=AssertionError('completed resume performs no fitting')):
            resumed=refit.run(fresh/'config.json',fresh,resume=fresh/'latest.pt',tracking=Options(mode='disabled'))
        self.assertEqual(resumed['updates'],5000)
    def test_selection_improvement_replaces_model_and_full_optimizer_together(self):
        out=self.root/'select';out.mkdir()
        selected=refit.seed_selection(out,self.parent,self.export,self.selection,self.config['continuation'],'test')
        self.assertEqual(selected['update'],1)
        d=Composite(self.config['packed'],cache_mb=0)
        try:
            t=CampaignTrainer(d,self.config,training_subset(d));from .continuation import initialize_parent
            initialize_parent(t,self.parent,expected_parent_sha256=sha(self.parent),expected_parent_code_sha256=t.code_identity,branch='continued-bc',round_index=1)
            t.step(4);checkpoint=out/'checkpoint-000002.pt';atomic_save(t.state(),checkpoint)
            self.assertFalse(refit.publish_candidate(t,out,checkpoint,.1))
            self.assertTrue(refit.publish_candidate(t,out,checkpoint,.05))
            b=refit.verify_selection(out);self.assertEqual(b['total_updates'],2)
            self.assertTrue(equal(torch.load(out/'selected-checkpoint.pt',weights_only=False)['optimizer'],t.state()['optimizer']))
        finally:d.close()
    def test_frozen_settings_reject_changes(self):
        config={**self.config,'batch_size':64};save(self.config_path,config)
        with self.assertRaises(ValueError):refit.run(self.config_path,self.root/'bad',**self.args(),tracking=Options(mode='disabled'))

if __name__=='__main__':unittest.main()
