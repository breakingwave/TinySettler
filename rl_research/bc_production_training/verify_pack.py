"""Independently verify the entire accepted dataset and stream lossless packing."""
import argparse,gzip,hashlib,importlib.util,json,os,resource,shutil,time,zlib,sys
from pathlib import Path
from collections import Counter
import numpy as np
from .data import VERSION,PHASES,POLICY,VALUE,sha,save,lines
EXPECTED={'collection-manifest.jsonl':'ae72d44fb93539646f95ea7e9dbe0712e85eb4496b0d7d69f27772ce153b5570','jobs.jsonl':'641a1f1af3a591964947fdd18b3169256f333e737a4aad30b09dbcde4de00949'}
TEACHER='bd4cfd1870099647836d521a0f43eea634faf79b7d6a4ec7890f2a70ee51156c'
def require(condition,message):
    if not condition:raise ValueError(message)
def contained(root,rel):
    p=(root/rel).resolve();require(p.is_relative_to(root),'path traversal');return p
def verify_pack(dataset,out,report):
    start=time.monotonic();dataset=Path(dataset).resolve();out=Path(out).resolve();report=Path(report);report.mkdir(parents=True,exist_ok=True)
    require(not (out/'manifest.json').exists(),'immutable output exists; use a new destination')
    config=json.loads((dataset/'config.json').read_text());summary=json.loads((dataset/'summary.json').read_text());contract=config['contract'];hashes={}
    for rel,expected in {**config['input_hashes'],**EXPECTED}.items():
        actual=sha(contained(dataset,rel));require(actual==expected,'input hash '+rel);hashes[rel]=actual
    for rel,expected in json.loads((dataset/'source-hashes.json').read_text()).items():
        actual=sha(contained(dataset,'source/'+rel));require(actual==expected,'frozen source '+rel);hashes['source/'+rel]=actual
    require(json.loads((dataset/'reference-teacher.json').read_text())['sha256']==TEACHER,'teacher identity')
    # Import only portable definitions; controller's main and Mac process manager never run.
    spec=importlib.util.spec_from_file_location('frozen_controller',dataset/'controller.py');controller=importlib.util.module_from_spec(spec);previous_bytecode=sys.dont_write_bytecode;sys.dont_write_bytecode=True
    try:spec.loader.exec_module(controller)
    finally:sys.dont_write_bytecode=previous_bytecode
    from rl_research.bc_dagger_stage1 import core,teacher
    require(core.CONTRACT==contract,'installed encoder/action contract');require(teacher.ENGINE_SOURCE_HASH==json.loads((dataset/'reference-teacher.json').read_text())['config']['engine_source_hash'],'engine source mismatch: use archived engine')
    boards=controller.get_boards(dataset);jobs=list(lines(dataset/'jobs.jsonl'));require(jobs==list(controller.make_jobs(boards,core.stable_seed)),'job schedule')
    require(len(jobs)==10000 and len({j['episode_seed'] for j in jobs})==10000 and len({j['episode_id'] for j in jobs})==10000,'unique episodes/seeds')
    require(all(core.digest(b['layout'])==b['sha256'] for b in boards.values()),'board fingerprints')
    # Frozen source equals current semantic implementation, except unrelated doc changes are allowed.
    for rel in ('core.py','collection.py','teacher.py'):
        require(sha(dataset/'source/rl_research/bc_dagger_stage1'/rel)==sha(Path('rl_research/bc_dagger_stage1')/rel),'runtime semantic source '+rel)
    out.mkdir(parents=True,exist_ok=True);require(shutil.disk_usage(out).free>1_200_000_000,'need at least 1.2 GB free for row-compressed arrays')
    streams={name:open(out/name,'wb') for name in ('obs.zlib','offsets.u64','value.bin','policy.bin','best.u16')}
    streams['offsets.u64'].write(np.asarray([0],'<u8').tobytes());offset=0;best_offset=0;vr=0;pr=0;total_bytes=0;episodes=[];coverage=Counter();splits=Counter();family_names=sorted({a[0].value for a in core.TABLE});family_index={a:i for i,a in enumerate(family_names)}
    input_receipts=list(lines(dataset/'collection-manifest.jsonl'));require(len(input_receipts)==10000,'receipt count')
    try:
        for ei,(job,receipt) in enumerate(zip(jobs,input_receipts)):
            require(receipt['job']==job,'manifest ordering/identity');shard=contained(dataset,receipt['shard']);require(sha(shard)==receipt['sha256'],'shard hash '+str(shard));total_bytes+=shard.stat().st_size
            require(json.loads((dataset/'games'/job['episode_id']/'accepted.json').read_text())==receipt,'accepted receipt')
            episode=json.loads(gzip.decompress(shard.read_bytes()))
            # Portable original acceptance validation, using this already-decoded object.
            class Cached:
                DATASET_SCHEMA='open-resources-884-stage1-dataset-v1'
                @staticmethod
                def read_episode(path):return episode
            controller.verify(dataset,job,receipt,Cached,contract)
            rows=episode['rows'];pn0=pr;vn0=vr;bs0=best_offset;episode_start=time.monotonic()
            for ri,row in enumerate(rows):
                ids=row['legal_ids'];require(ids and len(ids)==len(set(ids)) and all(type(i)is int and 0<=i<332 for i in ids),'legal IDs')
                mask=np.asarray(row['mask']);require(mask.shape==(332,) and np.isin(mask,[0,1]).all() and np.array_equal(np.flatnonzero(mask),sorted(ids)),'mask')
                require(row['executed'] in ids and row['terminal'] and not row['imitation_only'],'behavior/terminal')
                require(row['action_type']==core.TABLE[row['executed']][0].value,'action family')
                views=row['value_views'];x=np.asarray([v['x'] for v in views],dtype='<f4');actor=np.asarray(row['x'],dtype='<f4')
                require(x.shape==(2,884) and actor.shape==(884,) and np.isfinite(x).all() and np.isfinite(actor).all(),'finite observations')
                actor_index=next(i for i,v in enumerate(views) if v['is_actor']);require(np.array_equal(x[actor_index],actor),'actor/value observation identity')
                require(all(len(v['x'])==884 for v in views),'value shape')
                for vi,view in enumerate(views):
                    raw=x[vi].tobytes();blob=zlib.compress(raw,1);streams['obs.zlib'].write(blob);offset+=len(blob);streams['offsets.u64'].write(np.asarray([offset],'<u8').tobytes())
                    phase=0 if x[vi,864] else 1 if x[vi,362]<.4 else 2 if x[vi,362]<.7 else 3
                    value=np.zeros(1,VALUE);value[0]=(ei,ri,phase,view['color']=='BLUE',view['is_actor'],view['z'],(x[vi,377]-x[vi,397])*10);streams['value.bin'].write(value.tobytes())
                if len(ids)>1:
                    score_ids=row['score_ids'];scores=np.asarray(row['scores'],np.float64);best=row['best']
                    require(len(score_ids)==len(ids) and set(score_ids)==set(ids) and scores.shape==(len(ids),) and np.isfinite(scores).all(),'complete float64 root scores')
                    exact=sorted(int(score_ids[i]) for i in np.flatnonzero(scores==scores.max()));require(sorted(best)==exact and len(best)==len(set(best)),'exact best ties')
                    require(row['planning_seed']==core.stable_seed(20261116,'mac-bc-10000-v1',job['board_id'],job['episode_index'],job['seat'],'planning',ri),'planning seed')
                    p=np.zeros(1,POLICY);p[0]=(vr+actor_index,ei,ri,np.packbits(mask.astype(np.uint8),bitorder='little'),best_offset,len(best),PHASES.index(row['phase']),family_index[core.TABLE[min(best)][0].value],row['executed']);streams['policy.bin'].write(p.tobytes());streams['best.u16'].write(np.asarray(sorted(best),'<u2').tobytes());best_offset+=len(best);pr+=1
                else:require(row['teacher_complete'] is None,'forced teacher query')
                vr+=2
            episodes.append(dict(job,shard=receipt['shard'],sha256=receipt['sha256'],policy_start=pn0,policy_count=pr-pn0,value_start=vn0,value_count=vr-vn0,best_start=bs0,best_count=best_offset-bs0,winner=receipt['summary']['winner']))
            coverage[job['board_id'],job['seat']]+=1;splits[job['board_id'],job['split']]+=1
            if ei%100==99:
                progress=dict(games=ei+1,policy_labels=pr,value_views=vr,seconds=time.monotonic()-start,compressed_observation_bytes=offset,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                save(report/'verification-progress.json',progress);print(json.dumps(progress),flush=True)
        require(all(coverage[b,s]==5 for b in range(1000) for s in (0,1)),'seat coverage');require(all(splits[b,'train']==9 and splits[b,'development']==1 for b in range(1000)),'split coverage')
        require((pr,vr,total_bytes)==(969199,4277954,647553747),'expected aggregate counts/bytes')
        require(summary['policy_labels']==pr and summary['terminal_value_views']==vr and summary['completed_games']==10000 and summary['status']=='complete','summary totals')
    except BaseException as exc:
        save(report/'verification-failure.json',dict(error=repr(exc),accepted_games=len(episodes),seconds=time.monotonic()-start));raise
    finally:
        for f in streams.values():f.close()
    files={n:dict(sha256=sha(out/n),bytes=(out/n).stat().st_size) for n in streams}
    manifest=dict(format=VERSION,dataset=str(dataset),source_manifest_sha256=EXPECTED['collection-manifest.jsonl'],teacher_hash=TEACHER,contract=contract,families=family_names,phases=PHASES,episodes=episodes,policy_labels=pr,value_views=vr,files=files,packing='Independent lossless zlib frames of little-endian FP32 observations; actor observations index their verified identical value view; sparse uniform best IDs; bit masks; raw float64 scores retained in source shards.')
    save(out/'manifest.json',manifest)
    result=dict(passed=True,dataset=str(dataset),packed=str(out),games=10000,boards=1000,train_games=9000,development_games=1000,policy_labels=pr,value_views=vr,accepted_compressed_bytes=total_bytes,packed_bytes=sum(v['bytes'] for v in files.values())+(out/'manifest.json').stat().st_size,missing_or_corrupt=[],input_hashes=hashes,packed_manifest_sha256=sha(out/'manifest.json'),engine_source_hash=teacher.ENGINE_SOURCE_HASH,all_shard_hashes_verified=True,all_rows_semantically_verified=True,seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,uncompressed_fp32_observation_bytes=vr*884*4)
    save(report/'dataset-verification.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--out',required=True);p.add_argument('--report',required=True);a=p.parse_args();verify_pack(a.dataset,a.out,a.report)
