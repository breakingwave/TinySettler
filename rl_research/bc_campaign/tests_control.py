import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from rl_research.bc_production_training.data import save,sha,Packed
from rl_research.bc_production_training.test_training import fixture
from rl_research.bc_production_training.tracking import restore_recovery,Options
from rl_research.bc_production_training.runner import run_fit
from rl_research.bc_production_training.training import Trainer
from rl_research.bc_production_training.smoke import equal
from rl_research.bc_dagger_stage1.fit import atomic_save,load_model

class RecoveryTests(unittest.TestCase):
 def test_nonlatest_selection_reconstructs_matching_optimizer_and_export(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);p=root/'packed';p.mkdir();d=fixture(p);s=dict(episode_indices=[0,1,3,4],development_indices=[2,5],packed_manifest_sha256=d.identity);c=dict(name='test',seed=17,packed_manifest_sha256=d.identity,lr=.0003,batch_size=8,value_coefficient=1,updates=3,checkpoint_every=1)
   t=Trainer(d,c,s);t.fit_baseline();t.step();selected=copy.deepcopy(t.state());src=root/'source';src.mkdir();atomic_save(selected,src/'best-checkpoint.pt');t.export(src/'best-export.pt');t.step();latest=copy.deepcopy(t.state());atomic_save(latest,src/'checkpoint.pt');save(src/'best.json',dict(update=1,checkpoint='selected-checkpoint.pt',excess_ce=.2));save(src/'wandb-run.json',dict(id='stable'))
   files={n:dict(sha256=sha(src/n),bytes=(src/n).stat().st_size) for n in ['checkpoint.pt','best-checkpoint.pt','best-export.pt','best.json','wandb-run.json']};save(src/'recovery.json',dict(update=2,selected_update=1,latest_checkpoint_filename='checkpoint-020002.pt',selected_checkpoint_filename='selected-checkpoint.pt',files=files));out=root/'restore';restore_recovery(src,out)
   self.assertTrue(equal(selected,torch.load(out/'selected-checkpoint.pt',weights_only=False)));self.assertTrue(equal(latest,torch.load(out/'checkpoint-020002.pt',weights_only=False)));self.assertTrue(equal(selected['model'],load_model(out/'best-export.pt').state_dict()))
   t.restore(src/'checkpoint.pt');t.step();expected=copy.deepcopy(t.state());u=Trainer(d,c,s).restore(out/'latest.pt');u.step();self.assertTrue(equal(expected,u.state()));d.close()
 def test_failed_durability_pauses_at_checkpoint_boundary(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);p=root/'packed';p.mkdir();d=fixture(p);s=dict(episode_indices=[0,1,3,4],development_indices=[2,5],packed_manifest_sha256=d.identity);save(root/'subset.json',s);c=dict(name='test',seed=17,packed=str(p),packed_manifest_sha256=d.identity,subset='subset.json',subset_sha256=sha(root/'subset.json'),lr=.0003,batch_size=8,value_coefficient=1,updates=3,checkpoint_every=2);save(root/'config.json',c);d.close()
   with patch('rl_research.bc_production_training.runner.Tracker.checkpoint',side_effect=RuntimeError('synthetic upload outage')):
    with self.assertRaisesRegex(RuntimeError,'upload outage'):run_fit(root/'config.json',root/'fit',tracking=Options(mode='disabled'))
   state=torch.load(root/'fit/latest.pt',weights_only=False);self.assertEqual(state['updates'],2);self.assertFalse((root/'fit/checkpoint-000003.pt').exists())
if __name__=='__main__':unittest.main()
