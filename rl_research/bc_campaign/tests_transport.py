"""Actual tar bytes and portable recipe fixtures; SSH/GPU/training are mocked."""
import io
import json
from pathlib import Path, PurePosixPath
import posixpath
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import torch

from rl_research.bc_production_training.data import save,sha
from . import control,gpu_job


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.report=self.root/'report';self.bulk=self.root/'bulk';self.remote=self.root/'remote'
        for p in (self.report,self.bulk,self.remote):p.mkdir()
        self.campaign=dict(report=str(self.report),bulk=str(self.bulk))
        self.entries=[];self.transfer_count=0
        self.parents=self.bulk/'parents';self.parents.mkdir()
        for n in ('parent.pt','selected.pt','best-export.pt'):
            torch.save(dict(model={'weight':torch.ones(2)},optimizer={'step':12},sampler={'rng':'unchanged'},name=n),self.parents/n)
        save(self.parents/'best.json',dict(update=12,excess_ce=.5))
        self.base=self.bulk/'base';self.base.mkdir();save(self.base/'manifest.json',dict(base=True))
        self.delta=self.bulk/'delta';self.delta.mkdir();(self.delta/'obs.zlib').write_bytes(b'lossless frames')
        save(self.delta/'manifest.json',dict(files={'obs.zlib':dict(sha256=sha(self.delta/'obs.zlib'))}))
        recipes={};files={}
        for branch in ('A','B'):
            configs=self.report/'configs';configs.mkdir(exist_ok=True)
            subset=configs/f'subset-{branch}.json';save(subset,dict(episode_indices=[1,2]))
            config=configs/(branch+'.json');save(config,dict(subset=subset.name,packed='/old/VPS/composite-'+branch))
            composite=self.bulk/('composite-'+branch);save(composite/'manifest.json',dict(original_paths=True))
            recipe=dict(config=str(config),composite=str(composite),component_roots=[str(self.base)]+([str(self.delta)] if branch=='B' else []),
                        parent_checkpoint=str(self.parents/'parent.pt'),eligible_checkpoint=str(self.parents/'selected.pt'),
                        eligible_export=str(self.parents/'best-export.pt'),eligible_selection=str(self.parents/'best.json'))
            recipes[branch]=recipe
            for path in (config,subset,composite/'manifest.json',*self.parents.iterdir()):files[str(path)]=sha(path)
        self.prepared=dict(round=1,status='prepared',recipes=recipes,files=files)
        self.prepared_path=self.report/'round-1-prepared.json';save(self.prepared_path,self.prepared)

    def tearDown(self):self.tmp.cleanup()

    def remote_path(self,name):
        name=str(name)
        if name.startswith('/content/'):
            path=(self.remote/name[len('/content/'):]).resolve()
            if not path.is_relative_to(self.remote):raise ValueError('remote traversal')
            return path
        return Path(name)

    def transfer(self,connection,command,stream,timeout):
        self.transfer_count+=1;self.assertEqual(command,'tar -xzf - -C /content')
        stream.seek(0)
        with tarfile.open(fileobj=stream,mode='r:gz') as tar:
            self.entries=[(i.name,i.issym(),i.islnk()) for i in tar.getmembers()]
            self.assertTrue(all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n,_,_ in self.entries))
            tar.extractall(self.remote,filter='data')

    def verify(self,connection,code,timeout):
        # Execute the actual generated remote checksum program inside a mapped
        # /content sandbox, rather than replacing verification with a True stub.
        fake_pathlib=types.SimpleNamespace(Path=self.remote_path)
        output=io.StringIO()
        with patch.dict('sys.modules',{'pathlib':fake_pathlib}),redirect_stdout(output):exec(code,{})
        return json.loads(output.getvalue())

    def stage(self):
        with patch.object(control.ssh,'remote',side_effect=self.transfer),patch.object(control,'command',side_effect=self.verify):
            control.stage_round({},self.campaign,1)
        return json.loads((self.remote/'bc-prep/round-inputs/round-1/recipes.json').read_text())

    def test_actual_tar_portable_recipes_verified_fresh_dispatch_and_full_resume(self):
        old=self.bulk/'refits/round-1/A';old.mkdir(parents=True)
        full=dict(model={'w':torch.ones(3)},optimizer={'moments':torch.arange(3)},sampler={'rng':314},updates=1000)
        torch.save(full,old/'latest.pt');torch.save(dict(selected=True),old/'selected-checkpoint.pt')
        save(old/'wandb-run.json',dict(id='stable-refit-A',group='campaign'))
        recipe=self.stage()
        names={n for n,_,_ in self.entries}
        self.assertTrue(all(not link and not hard for _,link,hard in self.entries))
        self.assertNotIn('bc-prep/packed/manifest.json',names)
        self.assertIn('bc-prep/delta/round-1/obs.zlib',names)
        self.assertIn('bc-campaign/refits/round-1/A/latest.pt',names)
        self.assertEqual(recipe['recipes']['A']['component_roots'],['/content/bc-prep/packed'])
        self.assertEqual(recipe['recipes']['B']['component_roots'],['/content/bc-prep/packed','/content/bc-prep/delta/round-1'])
        for branch in ('A','B'):
            target=self.remote_path(recipe['recipes'][branch]['config_path'])
            self.assertEqual(target.read_bytes(),Path(self.prepared['recipes'][branch]['config']).read_bytes())
            parent=self.remote_path(recipe['recipes'][branch]['parent_checkpoint'])
            self.assertEqual(sha(parent),sha(self.parents/'parent.pt'))
        restored=torch.load(self.remote/'bc-campaign/refits/round-1/A/latest.pt',weights_only=False)
        self.assertTrue(torch.equal(restored['optimizer']['moments'],full['optimizer']['moments']))
        self.assertEqual(restored['sampler'],full['sampler'])
        self.assertEqual(json.loads((self.remote/'bc-campaign/refits/round-1/A/wandb-run.json').read_text())['id'],'stable-refit-A')
        calls=[]
        def run(**kwargs):calls.append(kwargs)
        with patch.object(gpu_job,'Path',side_effect=self.remote_path),patch('rl_research.bc_campaign.refit.run',side_effect=run),patch('rl_research.bc_campaign.refit_probe.run') as probe:
            gpu_job.main('unused',self.remote/'bc-campaign','stable-group',stage='refit-1')
            probe.assert_called_once()
        self.assertEqual(len(calls),2)
        self.assertEqual(calls[0]['resume'],self.remote/'bc-campaign/refits/round-1/A/latest.pt')
        self.assertNotIn('resume',calls[1]);self.assertEqual(calls[0]['tracking'].group,'stable-group')
        self.assertTrue(all(k in calls[0] for k in ('parent_checkpoint','eligible_checkpoint','eligible_export','eligible_selection','component_roots','composite')))

    def test_stable_identity_transfers_before_first_scheduled_checkpoint(self):
        old=self.bulk/'refits/round-1/B';old.mkdir(parents=True)
        save(old/'wandb-run.json',dict(id='stable-pre-checkpoint'))
        self.stage()
        path=self.remote/'bc-campaign/refits/round-1/B/wandb-run.json'
        self.assertEqual(json.loads(path.read_text())['id'],'stable-pre-checkpoint')
        self.assertFalse((path.parent/'latest.pt').exists())

    def test_local_hash_and_remote_transfer_corruption_reject(self):
        original=Path(self.prepared['recipes']['A']['config']);original.write_bytes(b'changed')
        with patch.object(control.ssh,'remote') as remote:
            with self.assertRaisesRegex(ValueError,'changed'):control.stage_round({},self.campaign,1)
            remote.assert_not_called()
        # Restore valid local identity, then mutate transferred bytes before the
        # actual remote verification program runs.
        save(original,dict(subset='subset-A.json',packed='/old/VPS/composite-A'))
        self.prepared['files'][str(original)]=sha(original);save(self.prepared_path,self.prepared)
        def corrupt(*args):
            self.transfer(*args)
            (self.remote/'bc-prep/delta/round-1/obs.zlib').write_bytes(b'corrupted in transit')
        with patch.object(control.ssh,'remote',side_effect=corrupt),patch.object(control,'command',side_effect=self.verify):
            with self.assertRaises(AssertionError):control.stage_round({},self.campaign,1)
        self.assertFalse((self.report/'round-1-gpu-transfer.json').exists())

    def test_subset_traversal_and_symlinks_refused_before_upload(self):
        config=Path(self.prepared['recipes']['A']['config'])
        save(config,dict(subset='../escape.json'));self.prepared['files'][str(config)]=sha(config);save(self.prepared_path,self.prepared)
        with patch.object(control.ssh,'remote') as remote:
            with self.assertRaisesRegex(ValueError,'Subset'):control.stage_round({},self.campaign,1)
            remote.assert_not_called()
        save(config,dict(subset='subset-A.json'));self.prepared['files'][str(config)]=sha(config);save(self.prepared_path,self.prepared)
        link=self.delta/'linked.pt';link.symlink_to(self.parents/'parent.pt')
        with patch.object(control.ssh,'remote') as remote:
            with self.assertRaises(ValueError):control.stage_round({},self.campaign,1)
            remote.assert_not_called()

    def test_pull_filter_prevents_archive_traversal(self):
        data=io.BytesIO()
        with tarfile.open(fileobj=data,mode='w:gz') as tar:
            info=tarfile.TarInfo('../escape');info.size=3;tar.addfile(info,io.BytesIO(b'bad'))
        def command(*args,**kwargs):kwargs['stdout'].write(data.getvalue());return types.SimpleNamespace(returncode=0,stderr=b'')
        with patch.object(control.ssh,'client',return_value=['mock-ssh']),patch.object(control.subprocess,'run',side_effect=command):
            with self.assertRaises(tarfile.FilterError):control.pull({},'/remote/recovery',self.root/'extraction')
        self.assertFalse((self.root/'escape').exists())


if __name__=='__main__':unittest.main()
