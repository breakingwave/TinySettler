"""Synthetic stopped-prefix tests; no rollout, network, worker or GPU work."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from rl_research.bc_dagger_stage1 import core,teacher
from . import collection as c,partial_collection as p,cpu_stages as stages


def stopped_fixture(root,observed=3,rejected=(1,)):
    root=Path(root);out=root/'collection';out.mkdir(parents=True);(out/'round.lock').touch()
    incoming=__import__('hashlib').sha256(b'policyB').hexdigest()
    boards=[dict(id=i,sha256=f'{i:064x}') for i in range(1000)]
    jobs=c.make_jobs(boards,master_seed=1337,campaign_id='fixture',round_index=2,incoming_policy_hash=incoming)
    identity=dict(protocol=c.PROTOCOL,round=2,contract=core.CONTRACT,teacher_hash=teacher.TEACHER_HASH,
        engine_source_hash=teacher.ENGINE_SOURCE_HASH,collector_source_hash=c.sha(c.__file__),
        incoming_policy_hash=incoming,jobs_hash=core.digest(jobs),boards_hash=core.digest(boards))
    c.save(out/'identity.json',identity);c.save(out/'jobs.json',jobs)
    stage_jobs=root/'jobs.jsonl';stage_jobs.write_text(''.join(json.dumps(j,sort_keys=True)+'\n' for j in jobs))
    receipts=[];hashes={}
    for index,job in enumerate(jobs[:observed]):
        accepted=index not in rejected;directory=out/'games'/job['episode_id'];attempt=directory/'attempt-0001';attempt.mkdir(parents=True)
        event=job['episode_id']+':0';planning=core.stable_seed(job['planning_seed'],0,'teacher')
        x=[0.]*884;mask=[True,True]+[False]*330;target=[1.]+[0.]*331
        row=dict(event_id=event,episode_id=job['episode_id'],board_id=job['board_id'],source='dagger',round=2,
            incoming_policy_hash=incoming,actor='RED',learner_color='RED',seat=job['seat'],turn=0,phase='early',
            x=x,mask=mask,legal_ids=[0,1],executed=0,behavior_source='learner',beta=0.,
            target=target,teacher_complete=True,teacher_depth=2,teacher_hash=teacher.TEACHER_HASH,
            teacher_selected=0,score_ids=[0,1],scores=[1.,0.],best=[0],terminal=True,imitation_only=False,
            planning_seed=planning,value_views=[dict(color='RED',is_actor=True,x=x,z=1),dict(color='BLUE',is_actor=False,x=x,z=0)])
        summary=dict(episode_id=job['episode_id'],board_id=job['board_id'],seat=job['seat'],split='train',terminal=accepted,
            truncated=not accepted,error=None,winner='RED' if accepted else None,actions=1 if accepted else 0,
            accepted=accepted,counts=dict(teacher_queries=1,learner_label_queries=1) if accepted else {},seconds=2)
        raw=dict(schema=c.SCHEMA,source='dagger',round=2,contract=core.CONTRACT,teacher_hash=teacher.TEACHER_HASH,
            incoming_policy_hash=incoming,job=job,identity=identity,summary=summary,rows=[row] if accepted else [])
        shard=attempt/'episode.json.gz';c.save(shard,raw);calls=attempt/'teacher-calls.jsonl';calls.touch()
        if accepted:c.append(calls,dict(event_id=event,planning_seed=planning,complete=True,round=2,incoming_policy_hash=incoming,
            teacher_hash=teacher.TEACHER_HASH,depth=2,ids=[0,1],scores=[1.,0.],best=[0],selected=0,query_role='learner_label'))
        receipt=dict(job=job,identity=identity,accepted=accepted,failure_class=None if accepted else 'policy_or_game_limit',summary=summary,
            shard=str(shard.resolve()),shard_sha256=c.sha(shard),teacher_calls=str(calls.resolve()),teacher_calls_sha256=c.sha(calls),attempt=1,reused=False)
        c.save(directory/'receipt.json',receipt);receipts.append(receipt);hashes[str((directory/'receipt.json').resolve())]=c.sha(directory/'receipt.json')
    request=root/'user-request.json';c.save(request,dict(epoch=10,accepted_at_stop_request=1,user_instruction='stop collection and run training and evaluation with current data'))
    marker=root/'stop.json';c.save(marker,dict(version=p.VERSION,round=2,scheduled_games=1000,observed_games=observed,accepted_games=sum(r['accepted'] for r in receipts),
        unattempted_games=1000-observed,observed_job_ids=[j['episode_id'] for j in jobs[:observed]],accepted_job_ids=[r['job']['episode_id'] for r in receipts if r['accepted']],
        receipt_hashes=hashes,jobs_sha256=c.sha(stage_jobs),collection_identity_sha256=c.sha(out/'identity.json'),incoming_policy_sha256=incoming,
        user_request_path=str(request.resolve()),user_request_sha256=c.sha(request),reason='user stopped current collection',
        user_instruction=json.loads(request.read_text())['user_instruction'],frozen_epoch=11))
    return dict(out=out,stage_jobs=stage_jobs,marker=marker,jobs=jobs,boards=boards,identity=identity,incoming=incoming,receipts=receipts,request=request)


class PartialTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.f=stopped_fixture(self.root)
    def tearDown(self):self.tmp.cleanup()
    def finalize(self):return p.finalize_current_data(self.f['out'],self.f['stage_jobs'],self.f['marker'],expected_incoming_policy_sha256=self.f['incoming'],expected_jobs=self.f['jobs'])

    def test_exact_prefix_finalization_rejected_diagnostics_and_readonly_resume(self):
        immutable=[p for p in self.f['out'].rglob('*') if p.is_file()]+[self.f['marker'],self.f['stage_jobs'],self.f['request']]
        before={str(p):c.sha(p) for p in immutable}
        with patch.object(c,'collect_round',side_effect=AssertionError('no collection')),patch.object(teacher,'score',side_effect=AssertionError('no queries')):
            result=self.finalize()
        self.assertEqual((result['scheduled_games'],result['observed_games'],result['accepted_games'],result['rejected_games'],result['unattempted_games']),(1000,3,2,1,997))
        self.assertFalse(result['all_scheduled_accounted']);self.assertTrue(result['all_current_data_accounted']);self.assertTrue(result['no_further_collection'])
        self.assertEqual(result['newly_executed_games'],0);self.assertEqual(before,{str(p):c.sha(p) for p in immutable})
        outputs=[self.f['out']/'summary.json',self.f['out']/'collection-manifest.json'];state=[(c.sha(q),q.stat().st_mtime_ns) for q in outputs]
        self.assertEqual(self.finalize(),result);self.assertEqual(state,[(c.sha(q),q.stat().st_mtime_ns) for q in outputs])

    def test_dry_validation_publishes_nothing(self):
        before={str(q):c.sha(q) for q in self.f['out'].rglob('*') if q.is_file()}
        result=p.finalize_current_data(self.f['out'],self.f['stage_jobs'],self.f['marker'],expected_incoming_policy_sha256=self.f['incoming'],expected_jobs=self.f['jobs'],publish=False)
        self.assertEqual(result['accepted_games'],2)
        self.assertFalse((self.f['out']/'summary.json').exists());self.assertFalse((self.f['out']/'collection-manifest.json').exists())
        self.assertEqual(before,{str(q):c.sha(q) for q in self.f['out'].rglob('*') if q.is_file()})

    def test_marker_tamper_wrong_incoming_and_nonprefix_reject(self):
        original=self.f['marker'].read_bytes()
        for change in [dict(accepted_games=3),dict(observed_job_ids=[self.f['jobs'][1]['episode_id']]*3),dict(incoming_policy_sha256='0'*64),dict(user_instruction='continue collecting')]:
            bad=json.loads(original);bad.update(change);c.save(self.f['marker'],bad)
            with self.assertRaises(ValueError):self.finalize()
        self.f['marker'].write_bytes(original)
        self.f['request'].write_text('changed authorization')
        with self.assertRaisesRegex(ValueError,'request changed'):self.finalize()

    def test_raw_shard_query_or_late_receipt_mutation_reject(self):
        receipt=self.f['receipts'][0];query=Path(receipt['teacher_calls']);original=query.read_bytes();query.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'artifact'):self.finalize()
        query.write_bytes(original)
        late=self.f['out']/'games'/self.f['jobs'][3]['episode_id']/'receipt.json';c.save(late,dict(accepted=True))
        with self.assertRaisesRegex(ValueError,'appeared after freeze'):self.finalize()

    def test_real_delta_packer_admits_only_accepted_stopped_rows(self):
        from rl_research.bc_production_training.test_training import fixture
        from rl_research.bc_production_training.data import Packed
        from .data import pack_delta
        base=self.root/'base';base.mkdir();d=fixture(base);d.close();manifest=json.loads((base/'manifest.json').read_text())
        manifest.update(teacher_hash=teacher.TEACHER_HASH,families=sorted({a[0].value for a in core.TABLE}));c.save(base/'manifest.json',manifest)
        result=self.finalize();receipts=json.loads((self.f['out']/'collection-manifest.json').read_text())['receipts'];accepted=[r for r in receipts if r['accepted']]
        out=self.root/'delta';packed=pack_delta(accepted,out,base_packed=base,round_index=2,incoming_policy_sha256=self.f['incoming'],expected_jobs=[r['job'] for r in accepted])
        self.assertEqual(len(packed['episodes']),2);self.assertEqual(packed['policy_labels'],2);self.assertEqual(packed['value_views'],4)
        d=Packed(out,verify=True)
        try:self.assertEqual(d.values([0,1,2,3])[1].tolist(),[1,0,1,0])
        finally:d.close()

    def test_partial_preparation_never_rolls_out_and_keeps_latest_optimizer_parent(self):
        report=self.root/'report';bulk=self.root/'bulk';dataset=self.root/'dataset';base=self.root/'base'
        for q in (report,bulk,dataset,base):q.mkdir()
        stage=bulk/'rounds/round-2';stage.mkdir(parents=True)
        # Move the synthetic collection into the exact production layout and
        # update fixture paths by generating it directly there.
        f=stopped_fixture(stage,observed=514,rejected=());incoming=f['incoming']
        c.save(report/'campaign.json',dict(id='fixture',group='fixture',bulk=str(bulk),dataset=str(dataset),packed=str(base),workers=1,collection_seed=1337))
        c.save(report/'bc-screen.json',dict(state='complete'));c.save(report/'parent.json',dict(arm='bc-9k'))
        c.save(report/'round-1-evaluation.json',dict(round=1));c.save(report/'panels/dagger-development.json',dict(games=[]))
        c.save(report/'configs/subset-9000.json',dict(episode_indices=[0],development_indices=[1]));c.save(dataset/'boards.json',dict(boards=f['boards']))
        c.save(base/'manifest.json',dict(episodes=[dict(episode_id='train'),dict(episode_id='dev')]))
        reg=stage/'seed-registry';reg.mkdir();(reg/'seeds.u64').write_bytes((123).to_bytes(8,'little'));c.save(reg/'registry.json',dict(sources={},file=dict(path=str(reg/'seeds.u64'),sha256=c.sha(reg/'seeds.u64'))))
        previous={}
        for branch in ('A','B'):
            folder=bulk/'refits/round-1'/branch;folder.mkdir(parents=True)
            latest=folder/'latest.pt';selected=folder/'selected-checkpoint.pt';export=folder/'best-export.pt';selection=folder/'best.json'
            torch.save(dict(code_sha256='code',total_updates=25000),latest);torch.save(dict(code_sha256='code',total_updates=24000),selected)
            export.write_bytes(b'policyB' if branch=='B' else b'policyA');c.save(selection,dict(update=24000,excess_ce=.2))
            previous[branch]=dict(latest=str(latest),checkpoint=str(selected),checkpoint_sha256=c.sha(selected),export=str(export),export_sha256=c.sha(export),selection=str(selection),selection_sha256=c.sha(selection))
        self.assertEqual(previous['B']['export_sha256'],incoming)
        r1=bulk/'rounds/round-1/delta';c.save(r1/'manifest.json',dict(round=1,episodes=1000));original_r1=c.sha(r1/'manifest.json')
        compositions={}
        def pack(receipts,out,**kwargs):
            self.assertEqual(len(receipts),514);c.save(Path(out)/'manifest.json',dict(incoming_policy_hash=incoming))
        def composite(base,deltas,out):
            compositions[Path(out).name]=list(map(str,deltas));c.save(Path(out)/'manifest.json',dict(components=[dict(path=str(base))]+[dict(path=str(x)) for x in deltas]))
        class Fake:
            def __init__(obj,path,**kw):obj.identity=c.sha(Path(path)/'manifest.json');obj.manifest=json.loads((Path(path)/'manifest.json').read_text())
            def close(obj):pass
        def subset(data):return dict(episode_indices=[0] if len(data.manifest['components'])==1 else [0,2,3],development_indices=[1],packed_manifest_sha256=data.identity)
        with patch.object(stages,'fit_artifacts',side_effect=lambda folder,n:previous[Path(folder).name]),patch.object(stages.collection,'collect_round',side_effect=AssertionError('no rollout')),patch.object(stages,'monitored',side_effect=AssertionError('no collection observer')),patch.object(stages,'pack_delta',side_effect=pack),patch.object(stages,'create_composite',side_effect=composite),patch.object(stages,'Composite',Fake),patch.object(stages,'training_subset',side_effect=subset):
            prepared=stages.prepare_dagger_round(report,2,current_data_stop=f['marker'])
        self.assertEqual(prepared['unattempted_games'],486);self.assertEqual(prepared['rejected_games'],0);self.assertEqual(prepared['accepted_games'],514)
        self.assertEqual(compositions['composite-A'],[]);self.assertEqual(compositions['composite-B'],[str(r1),str(stage/'delta')])
        self.assertEqual(c.sha(r1/'manifest.json'),original_r1)
        event=json.loads((report/'cpu-stages.jsonl').read_text().splitlines()[-1])
        self.assertEqual(event['observed'],514);self.assertEqual(event['rejected'],0);self.assertEqual(event['unattempted'],486);self.assertTrue(event['intentionally_stopped'])
        for branch in ('A','B'):
            recipe=prepared['recipes'][branch];config=json.loads(Path(recipe['config']).read_text())
            self.assertEqual(recipe['parent_checkpoint'],previous[branch]['latest']);self.assertEqual(recipe['eligible_checkpoint'],previous[branch]['checkpoint'])
            self.assertEqual(config['updates'],5000);self.assertEqual(config['continuation']['parent_checkpoint_sha256'],c.sha(previous[branch]['latest']))


if __name__=='__main__':unittest.main()
