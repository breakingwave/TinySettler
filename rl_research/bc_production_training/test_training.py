import copy,json,tempfile,unittest,zlib
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import numpy as np
from .data import Packed,VALUE,POLICY,VERSION,save,sha
from .sampler import Sampler
from .training import Trainer,metrics
from .smoke import equal
from rl_research.bc_dagger_stage1.core import CONTRACT
from rl_research.bc_dagger_stage1.fit import atomic_save

def fixture(root):
    root=Path(root);eps=[];vs=[];ps=[];offsets=[0];blobs=[];best=[]
    rng=np.random.default_rng(1)
    for i in range(24):
        count=2+i%3;vstart=len(vs);pstart=len(ps)
        for j in range(count):
            mask=np.zeros(332,np.uint8);mask[:3]=1;x=rng.normal(0,.1,(2,884)).astype('<f4')
            for k in range(2):
                blob=zlib.compress(x[k].tobytes(),1);blobs.append(blob);offsets.append(offsets[-1]+len(blob));vs.append((i,j,j%4,k,k==0,k,float(k*2-1)))
            ps.append((vstart+2*j,i,j,np.packbits(mask,bitorder='little'),len(best),2,j%4,j%2,0));best.extend([0,1])
        eps.append(dict(episode_id=str(i),board_id=i//3,split='development' if i%3==2 else 'train',policy_start=pstart,policy_count=count,value_start=vstart,value_count=2*count))
    (root/'obs.zlib').write_bytes(b''.join(blobs));np.asarray(offsets,'<u8').tofile(root/'offsets.u64');np.asarray(vs,VALUE).tofile(root/'value.bin');np.asarray(ps,POLICY).tofile(root/'policy.bin');np.asarray(best,'<u2').tofile(root/'best.u16')
    files={n:dict(sha256=sha(root/n),bytes=(root/n).stat().st_size) for n in ('obs.zlib','offsets.u64','value.bin','policy.bin','best.u16')}
    save(root/'manifest.json',dict(format=VERSION,episodes=eps,files=files,policy_labels=len(ps),value_views=len(vs),contract=CONTRACT,teacher_hash='test',families=['a','b'],dataset=str(root)))
    return Packed(root)
class Tests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.d=fixture(self.tmp.name);self.train=[i for i,e in enumerate(self.d.episodes) if e['split']=='train']
    def tearDown(self):self.d.close();self.tmp.cleanup()
    def test_packed_shapes_sparse_ties_and_bounded_cache(self):
        x,m,t=self.d.policy([0,1,0]);self.assertEqual(x.dtype,np.float32);self.assertEqual(x.shape,(3,884));self.assertTrue(np.array_equal(x[0],x[2]));self.assertTrue(np.all(t[:,:2]==.5));self.assertTrue(np.all(m[:,:3]));self.assertLessEqual(len(self.d.cache),self.d.cache_limit)
    def test_content_corruption_rejected(self):
        with (Path(self.tmp.name)/'best.u16').open('ab') as f:f.write(b'bad')
        with self.assertRaises(ValueError):Packed(self.tmp.name,verify=True)
    def test_train_only(self):
        with self.assertRaises(ValueError):Sampler(self.d,[2],17)
        s=Sampler(self.d,self.train,17);pi,vi=s.draw(5000);self.assertTrue(set(self.d.p[pi]['episode']).issubset(self.train));self.assertTrue(set(self.d.v[vi]['episode']).issubset(self.train))
    def test_frequency_and_no_weight_rebuild(self):
        s=Sampler(self.d,self.train,17)
        with patch('numpy.cumsum',side_effect=AssertionError('dataset weights rebuilt')):pi,vi=s.draw(200000)
        counts=np.bincount(pi,minlength=len(self.d.p))[s.pids];expected=(.75*s.natural+.25*s.balanced)*len(pi);self.assertTrue(np.all(np.abs(counts-expected)<6*np.sqrt(expected)+4));self.assertLess(abs(s.counts['policy_natural']/len(pi)-.75),.005)
        ec=Counter(self.d.v[vi]['episode']);self.assertTrue(all(abs(v-len(vi)/len(self.train))<6*np.sqrt(len(vi)/len(self.train)) for v in ec.values()))
    def test_sampler_resume_independent_streams(self):
        s=Sampler(self.d,self.train,17);s.draw(12);state=s.state();a=s.draw(200);u=Sampler(self.d,self.train,99);u.restore(state);b=u.draw(200);self.assertTrue(equal(a,b));self.assertEqual(s.state(),u.state())
        u.restore(state);u.vrng.random(200);self.assertTrue(np.array_equal(u.draw(200)[0],a[0]))
    def test_ssh_master_uses_file_descriptors_and_preserves_existing_sessions(self):
        import shutil,subprocess
        from . import ssh_transport
        root=Path(self.tmp.name);archive=root/'code.tar.gz';archive.write_bytes(b'test archive');(root/'bootstrap.py').write_text('pass\n')
        bundle=root/'bundle.json';save(bundle,dict(code_config=dict(local=str(archive),sha256=sha(archive)),data=[dict(local=str(root/'obs.zlib'),remote='packed/obs.zlib',sha256=sha(root/'obs.zlib'))]))
        with patch('subprocess.check_output',return_value='existing-task-session'),patch('subprocess.run') as commands:
            with self.assertRaises(ValueError):ssh_transport.setup(bundle,'existing-task-session',root/'connection.json')
            commands.assert_not_called()
        with patch('subprocess.check_output',return_value=''),patch('subprocess.run',return_value=subprocess.CompletedProcess([],0)) as commands,patch('subprocess.Popen') as popen,patch.object(ssh_transport,'remote'),patch.object(ssh_transport,'packed_stream'):
            popen.return_value.pid=123456789
            c=ssh_transport.setup(bundle,'fresh-test-session',root/'connection.json')
            try:
                master=next(call for call in commands.call_args_list if call.args[0][0]=='ssh' and '-N' in call.args[0]);self.assertEqual(master.kwargs['stdout'],subprocess.DEVNULL);self.assertNotEqual(master.kwargs['stderr'],subprocess.PIPE);self.assertTrue(c['data_verified'])
            finally:shutil.rmtree(c['work'])

    def test_failed_remote_child_still_packages_diagnostics(self):
        import io,os,subprocess,tarfile
        from contextlib import redirect_stdout
        from .transport import build
        root=Path(self.tmp.name);report=root/'report';out=root/'transport';remote=root/'remote';remote.mkdir()
        save(root/'boards.json',dict(boards=[]));save(report/'cpu-smoke/smoke.json',dict(passed=True,packed_manifest_sha256=self.d.identity));save(report/'dataset-verification.json',dict(passed=True));save(report/'configs/test.json',dict(test=True))
        build(report,root,out)
        script=(out/'gpu-smoke.py').read_text().replace('/content/bc-prep',str(remote))
        def failed(args,**kwargs):
            kwargs['stdout'].write('synthetic CUDA child failure retained in log\n');kwargs['stdout'].flush()
            return subprocess.CompletedProcess(args,1)
        previous=os.getcwd()
        try:
            with patch('subprocess.run',side_effect=failed),redirect_stdout(io.StringIO()):exec(compile(script,'gpu-smoke-test.py','exec'),{})
        finally:os.chdir(previous)
        status=json.loads((remote/'cuda-smoke/status.json').read_text());self.assertFalse(status['smoke_passed']);self.assertIn('child exit 1',status['error'])
        with tarfile.open(str(remote)+'-cuda-artifacts.tar.gz') as tar:
            log=tar.extractfile('cuda-smoke/command.log').read();self.assertIn(b'synthetic CUDA child failure',log);self.assertIsNotNone(tar.extractfile('cuda-smoke/status.json'))

    def test_nested_subsets_and_disjoint_screening_seeds(self):
        from .prepare import prepare
        class Fake:
            identity='immutable-test'
            episodes=[dict(episode_id=f'e{b:04d}-{j}',board_id=b,episode_seed=10**15+b*10+j,policy_count=2,value_count=8,split='development' if j==9 else 'train') for b in range(1000) for j in range(10)]
            def close(self):pass
        out=Path(self.tmp.name)/'configs'
        with patch('rl_research.bc_production_training.prepare.Packed',return_value=Fake()):prepare('unused',out,20000)
        subsets=[json.loads((out/f'subset-{n}.json').read_text()) for n in (1000,3000,9000)]
        self.assertTrue(set(subsets[0]['episode_indices'])<set(subsets[1]['episode_indices'])<set(subsets[2]['episode_indices']))
        for n,s in zip((1,3,9),subsets):
            self.assertEqual(set(Counter(Fake.episodes[i]['board_id'] for i in s['episode_indices']).values()),{n});self.assertFalse(set(s['episode_indices'])&set(s['development_indices']));self.assertEqual(len(s['development_indices']),1000)
        panel=json.loads((out/'play-panel.json').read_text())['games'];self.assertEqual(len(panel),256);self.assertEqual(len({g['episode_seed'] for g in panel}),256);self.assertEqual(set(Counter(g['board_id'] for g in panel).values()),{2});self.assertTrue(all(g['episode_seed'] not in {e['episode_seed'] for e in Fake.episodes} for g in panel))

    def test_trainer_exact_restore_and_diagnostic_value_head(self):
        c=dict(seed=17,packed_manifest_sha256=self.d.identity,lr=.0003,batch_size=8,value_coefficient=1);sub=dict(episode_indices=self.train,development_indices=[2,5],packed_manifest_sha256=self.d.identity);t=Trainer(self.d,c,sub);t.step();path=Path(self.tmp.name)/'checkpoint.pt';atomic_save(t.state(),path);t.step();expected=copy.deepcopy(t.state());u=Trainer(self.d,c,sub).restore(path);u.step();self.assertTrue(equal(expected,u.state()))
        c2={**c,'value_coefficient':0};v=Trainer(self.d,c2,sub);before=copy.deepcopy(v.model.value.state_dict());v.step();self.assertTrue(equal(before,v.model.value.state_dict()))
        with self.assertRaises(ValueError):v.restore(path)
    def test_metrics_supports_and_baselines(self):
        c=dict(seed=17,packed_manifest_sha256=self.d.identity,lr=.0003,batch_size=8,value_coefficient=1);sub=dict(episode_indices=self.train,packed_manifest_sha256=self.d.identity);t=Trainer(self.d,c,sub);r=metrics(t,[2,5]);self.assertEqual(r['policy/all']['support'],8);self.assertEqual(r['value/all']['support'],16);self.assertAlmostEqual(r['value/all']['constant_bce'],np.log(2));self.assertEqual(r['value/all']['constant_brier'],.25);self.assertEqual(r['value/macro']['episodes'],2)
if __name__=='__main__':unittest.main()
