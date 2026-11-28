import copy,json,tempfile,unittest,os
from pathlib import Path
from unittest.mock import patch
import torch
from .test_training import fixture
from .data import save,sha
from .runner import run_fit
from .tracking import Options,Tracker,restore_recovery
from .smoke import equal

class TrackingTests(unittest.TestCase):
    def test_real_offline_logging_preserves_training_and_resume_identity(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('BC_TEST_TMPDIR')) as tmp:
            root=Path(tmp);packed=root/'packed';packed.mkdir();d=fixture(packed);subset=dict(episode_indices=[i for i,e in enumerate(d.episodes) if e['split']=='train'],development_indices=[2,5],packed_manifest_sha256=d.identity);save(root/'subset.json',subset)
            config=dict(name='tracking-test',seed=17,packed=str(packed),packed_manifest_sha256=d.identity,subset='subset.json',subset_sha256=sha(root/'subset.json'),lr=.0003,batch_size=8,value_coefficient=1,updates=3,checkpoint_every=2);save(root/'config.json',config);d.close()
            run_fit(root/'config.json',root/'disabled',tracking=Options(mode='disabled'))
            run_fit(root/'config.json',root/'offline',tracking=Options(mode='offline',log_every=1))
            a=torch.load(root/'disabled/latest.pt',map_location='cpu',weights_only=False);b=torch.load(root/'offline/latest.pt',map_location='cpu',weights_only=False);self.assertTrue(equal(a,b))
            restored=root/'restored';receipt=restore_recovery(root/'offline/recovery/update-000003',restored)
            self.assertTrue(equal(b,torch.load(restored/'latest.pt',weights_only=False)))
            self.assertTrue((restored/f"checkpoint-{receipt['selected_update']:06d}.pt").exists())
            from .training import Trainer
            from .data import Packed
            dd=Packed(packed);first=Trainer(dd,config,subset).restore(root/'offline/latest.pt');first.step();expected=copy.deepcopy(first.state())
            recovered=Trainer(dd,config,subset).restore(restored/'latest.pt');recovered.step();self.assertTrue(equal(expected,recovered.state()));dd.close()
            (restored/'checkpoint.pt').write_bytes(b'corrupted')
            with self.assertRaises(ValueError):restore_recovery(restored,root/'bad')
            identity=json.loads((root/'offline/wandb-run.json').read_text());events=[json.loads(l) for l in (root/'offline/wandb-artifacts.jsonl').read_text().splitlines()];self.assertEqual([e['update'] for e in events],[2,3]);self.assertTrue((root/'offline/wandb-finished.json').exists());self.assertTrue(list((root/'offline').glob('**/offline-run-*/run-*.wandb')))
            run_fit(root/'config.json',root/'offline',resume=root/'offline/latest.pt',tracking=Options(mode='offline',log_every=1));self.assertEqual(identity['id'],json.loads((root/'offline/wandb-run.json').read_text())['id'])
            with self.assertRaises(ValueError):Tracker(root/'offline',Options(mode='offline',project='different-project'),config,'test',b['code_sha256'])
    def test_remote_credential_is_only_in_stdin_payload(self):
        from . import ssh_transport
        class API:
            api_key='synthetic-test-key'
            settings={'base_url':'https://api.example.test'}
            default_entity='test-team'
        with patch.object(ssh_transport,'load',return_value=dict(data_verified=True,control='/tmp/test-control')),patch('wandb.login',return_value=True),patch('wandb.Api',return_value=API()),patch('subprocess.run') as run:
            run.return_value.returncode=0;ssh_transport.run('unused',tracking=Options())
            call=run.call_args;self.assertNotIn(API.api_key,str(call.args[0]));payload=json.loads(call.kwargs['input']);self.assertEqual(payload['env']['WANDB_API_KEY'],API.api_key);self.assertEqual(payload['env']['WANDB_ENTITY'],'test-team')
if __name__=='__main__':unittest.main()
