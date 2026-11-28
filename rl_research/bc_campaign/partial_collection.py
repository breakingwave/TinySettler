"""Explicit user-stop admission of an immutable fixed-schedule prefix.

No rollout, worker, model inference, teacher query or network call is made here.
Ordinary full-round collection remains unchanged. Existing raw artifacts stay
immutable; only stopped summary/manifest metadata is atomically finalized.
"""
from pathlib import Path
from contextlib import contextmanager
import fcntl
import json
import time
from . import collection
from rl_research.bc_dagger_stage1 import core,teacher

VERSION='user-current-data-stop-v1'


def read(path):return json.loads(Path(path).read_text())


@contextmanager
def _round_lock(out,publish):
    if publish:
        with collection.lock(out/'round.lock'):yield
    else:
        # Dry validation must work on a genuinely read-only artifact mount.
        # The collector already created this lock; never create or append it.
        with (out/'round.lock').open('r') as stream:
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:yield
            finally:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def finalize_current_data(out,stage_jobs,marker_path,*,expected_incoming_policy_sha256,expected_jobs=None,publish=True):
    out,stage_jobs,marker_path=map(lambda p:Path(p).resolve(),(out,stage_jobs,marker_path))
    start=time.monotonic()
    with _round_lock(out,publish):
        marker=read(marker_path)
        if marker.get('version')!=VERSION or marker.get('round')!=2 or marker.get('scheduled_games')!=1000:
            raise ValueError('Explicit frozen round-two current-data stop required')
        request_path=Path(marker['user_request_path']).resolve()
        if collection.sha(request_path)!=marker['user_request_sha256']:raise ValueError('Original user request changed')
        request=read(request_path)
        instruction=request.get('user_instruction','')
        if not instruction or instruction!=marker.get('user_instruction') or 'stop collection' not in instruction.lower() or 'current data' not in instruction.lower():
            raise ValueError('Stop marker does not match explicit user authorization')
        if not marker.get('reason') or marker.get('frozen_epoch',0)<request.get('epoch',0):raise ValueError('Invalid frozen stop provenance')
        if collection.sha(stage_jobs)!=marker['jobs_sha256'] or collection.sha(out/'identity.json')!=marker['collection_identity_sha256']:
            raise ValueError('Stopped collection schedule/identity changed')
        identity=read(out/'identity.json');jobs=read(out/'jobs.json')
        planned=[json.loads(line) for line in stage_jobs.read_text().splitlines() if line.strip()]
        if planned!=jobs or (expected_jobs is not None and jobs!=expected_jobs):raise ValueError('Frozen full job schedule changed')
        if len(jobs)!=1000 or len({j['episode_id'] for j in jobs})!=1000 or {j['board_id'] for j in jobs}!=set(range(1000)):
            raise ValueError('Original 1000 distinct fixed jobs required')
        if identity['jobs_hash']!=core.digest(jobs) or identity['round']!=2 or identity['contract']!=core.CONTRACT or identity['teacher_hash']!=teacher.TEACHER_HASH or identity['engine_source_hash']!=teacher.ENGINE_SOURCE_HASH:
            raise ValueError('Stopped collection protocol mismatch')
        if identity['collector_source_hash']!=collection.sha(collection.__file__):raise ValueError('Protected collector source changed')
        incoming=expected_incoming_policy_sha256
        if marker['incoming_policy_sha256']!=incoming or identity['incoming_policy_hash']!=incoming:
            raise ValueError('Incoming selected policy hash changed')
        count=marker['observed_games'];accepted_count=marker['accepted_games']
        if type(count) is not int or not 0<count<=1000 or not 0<accepted_count<=count or marker['unattempted_games']!=1000-count:
            raise ValueError('Invalid stopped scheduled/observed/accepted counts')
        if accepted_count<request.get('accepted_at_stop_request',0):raise ValueError('Frozen data omit accepted games present at stop request')
        observed=marker['observed_job_ids']
        if observed!=[j['episode_id'] for j in jobs[:count]]:raise ValueError('Observed data must be the original scheduled prefix; no seed sweeping')
        expected_paths={str((out/'games'/eid/'receipt.json').resolve()) for eid in observed}
        if set(marker['receipt_hashes'])!=expected_paths:raise ValueError('Frozen receipt membership differs from observed prefix')
        actual_paths={str(p.resolve()) for p in (out/'games').glob('*/receipt.json')}
        if actual_paths!=expected_paths:raise ValueError('Receipts appeared after freeze or frozen receipts are missing')
        unfinished=[str(p) for p in (out/'games').glob('*/attempt-*') if not (p.parent/'receipt.json').exists()]
        if unfinished:raise RuntimeError('Collection not fully drained: unfinished attempts remain; retain diagnostics and finalize after drain')
        receipts=[];query_seeds=set();accepted_ids=[]
        for job in jobs[:count]:
            path=out/'games'/job['episode_id']/'receipt.json'
            if collection.sha(path)!=marker['receipt_hashes'][str(path.resolve())]:raise ValueError('Frozen per-game receipt changed')
            receipt=read(path)
            if receipt['job']!=job or receipt['identity']!=identity:raise ValueError('Per-game job/incoming identity mismatch')
            if job['round']!=2 or job['beta']!=0 or job['split']!='train' or job['incoming_policy_hash']!=incoming or job['seat']!=1-job['board_id']%2:
                raise ValueError('Wrong round-two scheduled behavior')
            for field in ('shard','teacher_calls'):
                artifact=Path(receipt[field]).resolve()
                if not artifact.is_relative_to(path.parent.resolve()) or collection.sha(artifact)!=receipt[field+'_sha256']:
                    raise ValueError('Stopped shard/query artifact missing, escaped, or corrupted')
            raw=collection.read_shard(receipt['shard'])
            if raw['job']!=job or raw['identity']!=identity or raw['incoming_policy_hash']!=incoming or raw['round']!=2 or raw['teacher_hash']!=teacher.TEACHER_HASH or raw['contract']!=core.CONTRACT or raw['summary']!=receipt['summary']:
                raise ValueError('Shard metadata differs from frozen per-game receipt')
            if raw['summary'].get('accepted') is not receipt['accepted']:raise ValueError('Admission flag mismatch')
            queries={}
            with Path(receipt['teacher_calls']).open() as stream:
                for line in stream:
                    if not line.strip():continue
                    query=json.loads(line);event=query['event_id'];seed=query['planning_seed']
                    if event in queries or seed in query_seeds:raise ValueError('Duplicate event/query seed in stopped data')
                    queries[event]=query;query_seeds.add(seed)
                    index=int(event.rsplit(':',1)[1])
                    if event!=f"{job['episode_id']}:{index}" or seed!=core.stable_seed(job['planning_seed'],index,'teacher'):
                        raise ValueError('Recorded planning seed differs from fixed scheduled stream')
            if receipt['accepted']:
                collection.validate_episode(raw)
                nonforced=[r for r in raw['rows'] if len(r['legal_ids'])>1]
                if set(queries)!={r['event_id'] for r in nonforced}:raise ValueError('Accepted game query completeness mismatch')
                for row in nonforced:
                    q=queries[row['event_id']]
                    if not q['complete'] or q.get('teacher_hash')!=teacher.TEACHER_HASH or q.get('round')!=2 or q.get('incoming_policy_hash')!=incoming:
                        raise ValueError('Accepted game contains incomplete/wrong-source query')
                    if len(q['ids'])!=len(row['score_ids']) or len(set(q['ids']))!=len(q['ids']) or len(q['scores'])!=len(q['ids']) or dict(zip(q['ids'],q['scores']))!=dict(zip(row['score_ids'],row['scores'])) or set(q['best'])!=set(row['best']) or q['selected']!=row['teacher_selected']:
                        raise ValueError('Teacher-call scores differ from retained label')
                    if q['query_role']!=('learner_label' if row['actor']==row['learner_color'] else 'opponent_execution'):
                        raise ValueError('Teacher query role mismatch')
                accepted_ids.append(job['episode_id'])
            elif not receipt.get('failure_class'):
                raise ValueError('Rejected game lacks explicit diagnostic reason')
            receipts.append(receipt)
        if len(accepted_ids)!=accepted_count or marker['accepted_job_ids']!=accepted_ids:raise ValueError('Accepted stopped membership/count changed')
        stop=dict(path=str(marker_path),sha256=collection.sha(marker_path),user_request_path=str(request_path),user_request_sha256=marker['user_request_sha256'])
        summary=dict(identity=identity,scheduled_games=1000,observed_games=count,accepted_games=accepted_count,
            rejected_games=count-accepted_count,unattempted_games=1000-count,all_scheduled_accounted=count==1000,
            all_current_data_accounted=True,intentionally_stopped=True,no_further_collection=True,
            status='user_stopped_current_data',current_data_accepted_target=accepted_count,current_data_stop=stop,
            newly_executed_games=0,newly_charged_seconds=0,workers=1,
            collection_worker_seconds=sum(r.get('worker_wall_seconds',r['summary'].get('seconds',0)) for r in receipts),
            finalization_seconds=time.monotonic()-start,
            accepted_shards=[r['shard'] for r in receipts if r['accepted']],
            rejected_receipts=[str(out/'games'/r['job']['episode_id']/'receipt.json') for r in receipts if not r['accepted']],
            teacher_queries=sum(r['summary']['counts'].get('teacher_queries',0) for r in receipts),
            learner_label_queries=sum(r['summary']['counts'].get('learner_label_queries',0) for r in receipts),
            opponent_queries=sum(r['summary']['counts'].get('opponent_execution_queries',0) for r in receipts))
        old=read(out/'summary.json') if (out/'summary.json').exists() else None
        if old and old.get('current_data_stop')==stop:
            # Revalidation is read-only once finalized, including timing fields.
            comparable={k:v for k,v in summary.items() if k!='finalization_seconds'}
            if {k:v for k,v in old.items() if k!='finalization_seconds'}!=comparable or read(out/'collection-manifest.json')!=dict(identity=identity,receipts=receipts,current_data_stop=stop):
                raise ValueError('Finalized current-data metadata changed')
            return old
        if not publish:return summary
        collection.save(out/'collection-manifest.json',dict(identity=identity,receipts=receipts,current_data_stop=stop))
        collection.save(out/'summary.json',summary)
        return summary
