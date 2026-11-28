"""Synthetic fixtures only: no production games, training campaign or GPU."""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from rl_research.bc_production_training.test_training import fixture
from rl_research.bc_production_training.data import Packed,save,sha
from rl_research.bc_production_training.training import Trainer
from rl_research.bc_production_training.sampler import Sampler
from rl_research.bc_production_training.smoke import equal
from rl_research.bc_dagger_stage1.core import CONTRACT,TABLE
from rl_research.bc_dagger_stage1.fit import atomic_save,load_model
from .data import pack_delta,create_composite,Composite,training_subset,IndexedUnion
from .continuation import CampaignTrainer,initialize_parent


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.base=self.root/'base';self.base.mkdir();d=fixture(self.base);d.close()
        m=json.loads((self.base/'manifest.json').read_text());m['families']=sorted({a[0].value for a in TABLE});save(self.base/'manifest.json',m)
        self.basehash=sha(self.base/'manifest.json');self.policy_hash='a'*64
    def tearDown(self):self.tmp.cleanup()
    def episode(self,eid='dagger-1',round_index=1):
        rows=[];rng=np.random.default_rng(6)
        for i,(actor,source,forced) in enumerate([('RED','learner',False),('BLUE','teacher',False),('RED','forced',True),('RED','teacher',False)]):
            obs=rng.normal(0,.1,(2,884)).astype(np.float32);mask=[False]*332;mask[0]=True;mask[1]=not forced
            learner=actor=='RED' and not forced;target=None
            if learner:target=[0.]*332;target[0]=target[1]=.5
            rows.append(dict(event_id=f'{eid}:{i}',episode_id=eid,board_id=0,terminal=True,split='train',learner_color='RED',actor=actor,mask=mask,legal_ids=[0] if forced else [0,1],x=obs[0 if actor=='RED' else 1].tolist(),executed=0,behavior_source=source,teacher_complete=None if forced else True,teacher_hash='test',teacher_depth=2,score_ids=[0,1],scores=[3.,3.],best=[0,1],value_views=[dict(x=obs[0].tolist(),color='RED',is_actor=actor=='RED',z=1),dict(x=obs[1].tolist(),color='BLUE',is_actor=actor=='BLUE',z=0)],phase='early',target=target))
        return dict(contract=CONTRACT,source='dagger',round=round_index,incoming_policy_hash=self.policy_hash,teacher_hash='test',summary=dict(episode_id=eid,board_id=0,seat=0,split='train',terminal=True,truncated=False,error=None,accepted=True,winner='RED',actions=len(rows)),rows=rows)
    def write_episode(self,ep,name='episode.json.gz'):
        p=self.root/name;p.write_bytes(gzip.compress(json.dumps(ep).encode(),mtime=0));return p
    def packed(self,ep=None,name='delta'):
        p=self.write_episode(ep or self.episode(),name+'.json.gz');out=self.root/name
        pack_delta([dict(shard=str(p),sha256=sha(p))],out,base_packed=self.base,round_index=(ep or {}).get('round',1),incoming_policy_sha256=self.policy_hash)
        return out
    def composite(self,delta=True):
        ds=[self.packed()] if delta else [];out=self.root/('composite' if delta else 'onlybase');create_composite(self.base,ds,out);return Composite(out,cache_mb=.01,verify=True)
    def test_delta_exact_fp32_ties_both_terminal_views_and_provenance(self):
        ep=self.episode();path=self.packed(ep);d=Packed(path,cache_mb=.01,verify=True)
        try:
            x,mask,target=d.policy([0,1]);self.assertEqual(len(d.p),2);self.assertEqual(len(d.v),8)
            self.assertTrue(np.array_equal(x[0],np.asarray(ep['rows'][0]['x'],np.float32)))
            self.assertTrue(np.array_equal(x[1],np.asarray(ep['rows'][3]['x'],np.float32)))
            self.assertTrue(np.all(target[:,:2]==.5));self.assertTrue(np.all(target[:,2:]==0));self.assertTrue(np.all(mask[:,:2]))
            vx,z=d.values(range(8));self.assertTrue(np.array_equal(z,[1,0]*4));self.assertTrue(np.array_equal(vx[4],ep['rows'][2]['value_views'][0]['x']))
            meta=[json.loads(x) for x in (path/'events.jsonl').read_text().splitlines()];self.assertEqual(len(meta),4);self.assertEqual(sum(m['policy_label'] for m in meta),2);self.assertTrue(all(m['incoming_policy_hash']==self.policy_hash for m in meta))
            with self.assertRaises(ValueError):pack_delta([],path,base_packed=self.base,round_index=1,incoming_policy_sha256=self.policy_hash)
        finally:d.close()
    def test_bad_shards_rejected(self):
        mutations=[lambda e:e['summary'].update(terminal=False),lambda e:e['summary'].update(split='development'),lambda e:e['rows'][0].update(teacher_complete=False),lambda e:e['rows'][0].update(behavior_source='fallback_legal_first'),lambda e:e['rows'][0]['value_views'][0].update(z=0),lambda e:e['rows'][1].update(target=[.5,.5]+[0.]*330),lambda e:e['rows'][0].update(scores=[float('nan'),3.]),lambda e:e['rows'][0].update(target=[1.,0.]+[0.]*330),lambda e:e['rows'][0].update(executed=331)]
        for i,mutate in enumerate(mutations):
            ep=self.episode();mutate(ep);p=self.write_episode(ep,f'bad{i}.json.gz')
            with self.assertRaises(ValueError):pack_delta([p],self.root/f'bad{i}',base_packed=self.base,round_index=1,incoming_policy_sha256=self.policy_hash)
    def test_lazy_composite_membership_and_source_sampling(self):
        c=self.composite()
        try:
            self.assertEqual(sha(self.base/'manifest.json'),self.basehash);self.assertIsInstance(c.p,IndexedUnion);self.assertEqual(len(c.episodes),25)
            sub=training_subset(c);self.assertEqual(sub['training_games'],17);self.assertEqual(sub['development_games'],8);self.assertFalse(set(sub['episode_indices'])&set(sub['development_indices']))
            self.assertEqual(c.manifest['source_episode_counts'],{'expert_bc/train':16,'expert_bc/development':8,'dagger/train':1})
            pi=[0,len(c.parts[0].p),1,len(c.p)-1];px,pm,pt=c.policy(pi)
            self.assertTrue(np.array_equal(px[1],c.parts[1].policy([0])[0][0]));self.assertEqual(int(c.p[pi][1]['episode']),24);self.assertEqual(int(c.v[-1]['episode']),24)
            self.assertEqual(int(c.p[pi][1]['observation']),len(c.parts[0].v))
            from .continuation import CampaignSampler
            a=CampaignSampler(c,sub['episode_indices'],17);b=Sampler(c,sub['episode_indices'],17);ai,av=a.draw(5000);bi,bv=b.draw(5000)
            self.assertTrue(np.array_equal(ai,bi));self.assertTrue(np.array_equal(av,bv));self.assertEqual(a.counts['source:dagger'],int(np.count_nonzero(c.p[ai]['episode']==24)))
            self.assertEqual(a.counts['policy_source:expert_bc']+a.counts['policy_source:dagger'],5000);self.assertEqual(a.counts['value_source:expert_bc']+a.counts['value_source:dagger'],5000)
            self.assertTrue(set(c.v[av]['episode']).issubset(sub['episode_indices']));self.assertTrue(all(len(d.cache)<=d.cache_limit for d in c.parts))
        finally:c.close()
    def test_immutable_component_rejection(self):
        c=self.composite();root=c.root;c.close();m=json.loads((self.base/'manifest.json').read_text());m['extra']='tampered';save(self.base/'manifest.json',m)
        with self.assertRaises(ValueError):Composite(root,verify=True)
    def test_continuation_exact_resume_parent_optimizer_and_export(self):
        base=Packed(self.base);sub=dict(episode_indices=[i for i,e in enumerate(base.episodes) if e['split']=='train'],development_indices=[2],packed_manifest_sha256=base.identity)
        config=dict(seed=17,packed_manifest_sha256=base.identity,lr=.0003,batch_size=4,value_coefficient=1,updates=20000)
        parent=Trainer(base,config,sub);parent.step();parent_path=self.root/'parent.pt';atomic_save(parent.state(),parent_path);parent_state=copy.deepcopy(parent.state())
        c=self.composite()
        try:
            ss=training_subset(c);cc={**config,'seed':417,'packed_manifest_sha256':c.identity,'updates':5000}
            a=CampaignTrainer(c,cc,ss);initialize_parent(a,parent_path,expected_parent_sha256=sha(parent_path),expected_parent_code_sha256=parent.code_identity,branch='dagger',round_index=1,collection_policy_sha256=self.policy_hash)
            control_root=self.root/'control-composite';create_composite(self.base,[],control_root);control_data=Composite(control_root,cache_mb=0)
            try:
                control_subset=training_subset(control_data);control_config={**cc,'packed_manifest_sha256':control_data.identity}
                control=CampaignTrainer(control_data,control_config,control_subset)
                initialize_parent(control,parent_path,expected_parent_sha256=sha(parent_path),expected_parent_code_sha256=parent.code_identity,branch='continued-bc',round_index=1)
                self.assertTrue(equal(control.state()['model'],a.state()['model']));self.assertTrue(equal(control.state()['optimizer'],a.state()['optimizer']))
            finally:control_data.close()
            self.assertTrue(equal(parent_state['model'],a.state()['model']));self.assertTrue(equal(parent_state['optimizer'],a.state()['optimizer']));self.assertEqual(a.updates,0);self.assertEqual(a.state()['total_updates'],1);self.assertFalse(a.sampler.counts)
            a.step();path=self.root/'resume.pt';atomic_save(a.state(),path);a.step();expected=copy.deepcopy(a.state());b=CampaignTrainer(c,cc,ss).restore(path);b.step();self.assertTrue(equal(expected,b.state()))
            export=self.root/'export.pt';b.export(export);loaded=load_model(export);x=torch.from_numpy(c.policy([0,1])[0]);
            with torch.no_grad():self.assertTrue(equal(loaded(x),b.model(x)))
            bad=CampaignTrainer(c,{**cc,'seed':418},ss)
            with self.assertRaises(ValueError):bad.restore(path)
            with self.assertRaises(ValueError):CampaignTrainer(c,cc,ss).restore(parent_path)
            # Ordinary original Trainer resume remains strict on changed data.
            with self.assertRaises(ValueError):Trainer(c,cc,ss).restore(parent_path)
            with self.assertRaises(ValueError):initialize_parent(CampaignTrainer(c,cc,ss),parent_path,expected_parent_sha256='0'*64,expected_parent_code_sha256=parent.code_identity,branch='dagger',round_index=1)
        finally:c.close();base.close()


    def test_collection_delta_continuation_recovery_integration(self):
        # Real engine observations/actions with an explicitly artificial terminal
        # fixture. This tests plumbing, not teacher strength or game outcomes.
        from unittest.mock import patch
        from . import collection
        from .tests_collection import board_fixture,fake_teacher,terminal_game,identity_fixture
        from rl_research.bc_dagger_stage1 import core
        manifest=json.loads((self.base/'manifest.json').read_text())
        manifest['teacher_hash']=collection.EXPECTED_TEACHER;save(self.base/'manifest.json',manifest)
        base=Packed(self.base);sub=dict(episode_indices=[i for i,e in enumerate(base.episodes) if e['split']=='train'],packed_manifest_sha256=base.identity)
        config=dict(seed=17,packed_manifest_sha256=base.identity,lr=.0003,batch_size=4,value_coefficient=1,updates=20000)
        parent=Trainer(base,config,sub);parent.step();parent_path=self.root/'integration-parent.pt';atomic_save(parent.state(),parent_path)
        selected=self.root/'integration-export.pt';parent.export(selected);policy_hash=sha(selected)
        board=board_fixture();job=collection.make_jobs([board],master_seed=17,campaign_id='synthetic-data-integration',round_index=1,incoming_policy_hash=policy_hash,require_1000=False)[0]
        game=terminal_game(board,job['episode_seed'],after_actions=1)
        with patch.object(collection.core,'make_game',return_value=game):
            receipt=collection.run_episode(board,job,self.root/'collected',model=parent.model,identity=identity_fixture(policy_hash),teacher_fn=fake_teacher)
        self.assertTrue(receipt['accepted'])
        delta=self.root/'integration-delta';pack_delta([receipt],delta,base_packed=self.base,round_index=1,incoming_policy_sha256=policy_hash,expected_jobs=[job])
        composite=self.root/'integration-composite';create_composite(self.base,[delta],composite);d=Composite(composite,cache_mb=.01,verify=True)
        try:
            subset=training_subset(d);cfg={**config,'seed':10017,'packed_manifest_sha256':d.identity,'updates':5000}
            t=CampaignTrainer(d,cfg,subset);initialize_parent(t,parent_path,expected_parent_sha256=sha(parent_path),expected_parent_code_sha256=parent.code_identity,branch='dagger',round_index=1,collection_policy_sha256=policy_hash)
            self.assertEqual(d.manifest['source_episode_counts']['dagger/train'],1)
            t.step();checkpoint=self.root/'integration-recovery.pt';atomic_save(t.state(),checkpoint);t.step();expected=copy.deepcopy(t.state())
            u=CampaignTrainer(d,cfg,subset).restore(checkpoint);u.step();self.assertTrue(equal(expected,u.state()))
            exported=self.root/'integration-refit-export.pt';u.export(exported);model=load_model(exported)
            px,mask,_=d.policy([len(d.p)-1]);obs=torch.from_numpy(px)
            with torch.no_grad():
                q,v=u.model(obs);q2,v2=model(obs)
            self.assertTrue(torch.equal(q,q2));self.assertTrue(torch.equal(v,v2))
            greedy=int(q.masked_fill(~torch.from_numpy(mask),-1e9).argmax(-1)[0]);self.assertTrue(mask[0,greedy])
        finally:d.close();base.close()


    def test_value_phases_are_color_relative_and_match_base_layout(self):
        ep=self.episode();row=ep['rows'][0]
        a=np.asarray(row['value_views'][0]['x'],np.float32);b=np.asarray(row['value_views'][1]['x'],np.float32)
        a[864]=b[864]=0;a[362]=.2;b[362]=.8
        a[377]=.6;a[397]=.1;b[377]=.1;b[397]=.6
        row['value_views'][0]['x']=a.tolist();row['value_views'][1]['x']=b.tolist();row['x']=a.tolist()
        path=self.packed(ep);d=Packed(path,verify=True)
        try:
            self.assertEqual(list(d.v[:2]['phase']),[1,3])
            self.assertTrue(np.allclose(d.v[:2]['vp_delta'],[5.,-5.]))
            self.assertEqual(list(d.v[:2]['actor']),[1,0])
        finally:d.close()

if __name__=='__main__':unittest.main()
