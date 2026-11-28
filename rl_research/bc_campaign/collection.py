"""Bounded, resumable greedy DAgger collection; imports never launch work.

A round contains one immutable job per fixed board. Rejected trajectories keep
all diagnostics and are never replaced by a different seed. Workers persist a
CPU model and own one thread; the parent publishes one authoritative receipt per
scheduled game. This module does not invoke old controllers or full-RAM fitting.
"""
from __future__ import annotations
import concurrent.futures as cf
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import resource
import time
from collections import Counter

import numpy as np
import torch
from rl_research.bc_dagger_stage1 import core, teacher

SCHEMA = 'open-resources-884-stage1-dataset-v1'
PROTOCOL = 'greedy-dagger-campaign-v1'
EXPECTED_TEACHER = 'bd4cfd1870099647836d521a0f43eea634faf79b7d6a4ec7890f2a70ee51156c'
_WORKER = {}


def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    if path.suffix == '.gz':
        data = gzip.compress(data, mtime=0)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def append(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False)+'\n')
        stream.flush()


def read_shard(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


@contextmanager
def lock(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def effective_cores():
    affinity = len(os.sched_getaffinity(0))
    try:
        limit, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        quota = affinity if limit == 'max' else int(limit)/int(period)
    except (OSError, ValueError):
        quota = affinity
    return min(affinity, quota)


def set_one_thread():
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass


def collision_registry(base_packed, bc_jobs, *, panel_paths=(), query_logs=(),
                       prior_collections=(), out=None, bc_master_seed=20261116,
                       bc_namespace='mac-bc-10000-v1'):
    """Derive all actual BC teacher seeds using packed metadata, without decoding x.

    Panel base streams and logged actual query seeds are added. Evaluation game
    receipts expose ``teacher_planning_seeds``; older outputs without that field
    must supply their original query log to claim actual-query coverage.
    """
    from rl_research.bc_production_training.data import POLICY
    root = Path(base_packed); manifest_path = root/'manifest.json'
    manifest = json.loads(manifest_path.read_text()); core.validate_contract(manifest['contract'])
    if manifest['teacher_hash'] != EXPECTED_TEACHER:
        raise ValueError('Base BC seed inventory teacher mismatch')
    if sha(root/'policy.bin') != manifest['files']['policy.bin']['sha256']:
        raise ValueError('Packed BC policy metadata hash changed')
    jobs = [json.loads(line) for line in Path(bc_jobs).read_text().splitlines() if line.strip()]
    by_id = {j['episode_id']:j for j in jobs}
    if len(by_id) != len(jobs) or len(manifest['episodes']) != len(jobs):
        raise ValueError('BC seed inventory episode membership')
    source_hashes = {str(manifest_path.resolve()):sha(manifest_path),
                     str(Path(bc_jobs).resolve()):sha(bc_jobs),
                     str((root/'policy.bin').resolve()):sha(root/'policy.bin')}
    seeds = set(); counts = Counter()
    keys = {'episode_seed','planning_seed','behavior_seed','policy_seed'}
    def add_fields(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key in keys and item is not None:
                    seeds.add(int(item))
                elif key in ('teacher_planning_seeds','planning_seeds') and isinstance(item,list):
                    seeds.update(map(int,item)); counts['logged_query_seeds'] += len(item)
                elif isinstance(item,(dict,list)):
                    add_fields(item)
        elif isinstance(value,list):
            for item in value:add_fields(item)
    for job in jobs:add_fields(job)
    policies = np.memmap(root/'policy.bin',mode='r',dtype=POLICY)
    for index, episode in enumerate(manifest['episodes']):
        job = by_id[episode['episode_id']]
        if episode['board_id'] != job['board_id']:
            raise ValueError('Packed episode/job board mismatch')
        begin=episode['policy_start']; rows=policies[begin:begin+episode['policy_count']]
        if not np.all(rows['episode']==index):
            raise ValueError('Packed policy episode metadata')
        for event in rows['event']:
            seeds.add(core.stable_seed(bc_master_seed,bc_namespace,job['board_id'],job['episode_index'],job['seat'],'planning',int(event)))
            counts['bc_teacher_queries'] += 1
        for stream in ('policy','mixture'):
            seeds.add(core.stable_seed(bc_master_seed,bc_namespace,job['board_id'],job['episode_index'],job['seat'],stream))
    if counts['bc_teacher_queries'] != manifest['policy_labels']:
        raise ValueError('BC query seed count differs from packed policy count')
    del policies
    paths = set(map(Path,panel_paths))
    for entry in [*query_logs,*prior_collections]:
        entry=Path(entry)
        if entry.is_dir():
            paths.update(p for p in entry.rglob('*') if p.suffix in ('.json','.jsonl') and not p.name.endswith('.tmp'))
        else:paths.add(entry)
    for path in sorted(paths):
        if not path.exists():raise ValueError('Missing declared seed inventory: '+str(path))
        source_hashes[str(path.resolve())]=sha(path)
        if path.suffix == '.jsonl':
            with path.open() as stream:
                for line in stream:
                    if line.strip():add_fields(json.loads(line))
        else:add_fields(json.loads(path.read_text()))
    if out is not None:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        if (out/'registry.json').exists():raise ValueError('Immutable seed registry already exists')
        temp=out/'seeds.u64.tmp';np.asarray(sorted(seeds),dtype='<u8').tofile(temp)
        os.replace(temp,out/'seeds.u64')
        save(out/'registry.json',dict(protocol=PROTOCOL,seeds=len(seeds),counts=dict(counts),
             sources=source_hashes,bc_namespace=bc_namespace,bc_master_seed=bc_master_seed,
             file=dict(path=str((out/'seeds.u64').resolve()),sha256=sha(out/'seeds.u64')),
             limitation='Actual evaluation query coverage requires teacher_planning_seeds in game receipts or supplied original query logs; panel base streams alone do not enumerate executed queries.'))
    return seeds


def make_jobs(boards, *, master_seed, campaign_id, round_index,
              incoming_policy_hash, forbidden_seeds=(), require_1000=True):
    if round_index not in (1, 2):
        raise ValueError('Only the authorized first two rounds exist')
    ids = [b['id'] for b in boards]
    if len(ids) != len(set(ids)) or any(type(i) is not int for i in ids):
        raise ValueError('Unique integer board IDs required')
    if require_1000 and (len(ids) != 1000 or set(ids) != set(range(1000))):
        raise ValueError('Exactly the fixed 1000 boards required')
    if len({b['sha256'] for b in boards}) != len(boards):
        raise ValueError('Duplicate fixed layouts')
    namespace = f'{PROTOCOL}:{campaign_id}:round-{round_index}'
    forbidden = set(map(int, forbidden_seeds)); seen = set(); jobs = []
    for board in sorted(boards, key=lambda b:b['id']):
        board_id = board['id']; seat = (board_id % 2) ^ (round_index-1)
        streams = {name:core.stable_seed(master_seed, namespace, board_id, 0, seat, name)
                   for name in ('gameplay', 'planning', 'behavior')}
        values = set(streams.values())
        if len(values) != 3 or values & forbidden or values & seen:
            raise ValueError('Episode/planning/behavior seed collision')
        seen.update(values)
        eid = core.digest([namespace, board_id, seat, streams['gameplay']])[:24]
        jobs.append(dict(episode_id=eid, board_id=board_id, board_hash=board['sha256'],
                         episode_index=0, episode_seed=streams['gameplay'],
                         planning_seed=streams['planning'], behavior_seed=streams['behavior'],
                         seat=seat, split='train', round=round_index,
                         beta=.25 if round_index == 1 else 0., namespace=namespace,
                         source='dagger', incoming_policy_hash=incoming_policy_hash))
    return jobs


def load_policy(checkpoint):
    state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    core.validate_contract(state['contract'])
    if state.get('teacher_hash',EXPECTED_TEACHER) != EXPECTED_TEACHER:
        raise ValueError('Incoming export teacher mismatch')
    model = core.Model(); model.load_state_dict(state['model']); return model.eval()


def greedy_masked_action(model, x, ids):
    ids = sorted(ids)
    with torch.inference_mode():
        logits, _ = model(torch.from_numpy(np.asarray(x, np.float32))[None])
        values = logits[0, ids]
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite learner logits')
        # The smallest semantic ID wins exact ties, matching prepared evaluation.
        return ids[int(values.argmax().item())]


def select_behavior(beta, rng, learner_action, teacher_action):
    if not 0 <= beta <= 1:
        raise ValueError('Invalid beta')
    if beta == 1 or (beta > 0 and rng.random() < beta):
        return int(teacher_action), 'teacher'
    return int(learner_action), 'learner'


def color_name(color):
    return color.value


def phase(x):
    return 'setup' if x[864] else 'early' if x[362] < .4 else 'middle' if x[362] < .7 else 'late'


def validate_episode(episode):
    """Strict admission; rejected rows can never become training by truncation."""
    if episode['contract'] != core.CONTRACT or episode['teacher_hash'] != EXPECTED_TEACHER:
        raise ValueError('Observation/action/teacher contract')
    summary = episode['summary']; rows = episode['rows']; seen = set()
    if not summary['terminal'] or summary['error'] or summary['truncated'] or not rows:
        raise ValueError('Nonterminal, empty or errored trajectory')
    winner = summary['winner']
    for event, row in enumerate(rows):
        if row['event_id'] != f"{summary['episode_id']}:{event}" or row['event_id'] in seen:
            raise ValueError('Event identity')
        seen.add(row['event_id'])
        if row['source'] != 'dagger' or row['round'] != episode['round'] or row['incoming_policy_hash'] != episode['incoming_policy_hash']:
            raise ValueError('Rollout provenance')
        ids = row['legal_ids']; mask = np.asarray(row['mask'])
        if not ids or len(set(ids)) != len(ids) or mask.shape != (332,) or not np.isin(mask,[0,1]).all() or not np.array_equal(np.flatnonzero(mask), sorted(ids)):
            raise ValueError('Legal mask')
        if row['executed'] not in ids:
            raise ValueError('Illegal behavior')
        actor_x = np.asarray(row['x'],np.float32); views = row['value_views']
        if actor_x.shape != (884,) or not np.isfinite(actor_x).all() or len(views) != 2:
            raise ValueError('Observation dimensions')
        if {v['color'] for v in views} != {'RED','BLUE'} or sum(v['is_actor'] for v in views) != 1:
            raise ValueError('Value color/actor flags')
        for view in views:
            x = np.asarray(view['x'],np.float32)
            if x.shape != (884,) or not np.isfinite(x).all() or view['z'] != int(view['color'] == winner):
                raise ValueError('Value perspective')
            if view['is_actor'] and (view['color'] != row['actor'] or not np.array_equal(x, actor_x)):
                raise ValueError('Actor/value observation parity')
        forced = len(ids) == 1
        if forced:
            if row['behavior_source'] != 'forced' or row['teacher_complete'] is not None or row['target'] is not None:
                raise ValueError('Forced action queried/labeled')
            continue
        if row['teacher_complete'] is not True or row['teacher_hash'] != EXPECTED_TEACHER or row['teacher_depth'] != 2:
            raise ValueError('Incomplete/nonreference query')
        scores = np.asarray(row['scores'],np.float64); score_ids = row['score_ids']; best = row['best']
        if set(score_ids) != set(ids) or len(score_ids) != len(ids) or scores.shape != (len(ids),) or not np.isfinite(scores).all():
            raise ValueError('Incomplete score vector')
        exact = sorted(score_ids[i] for i in np.flatnonzero(scores == scores.max()))
        if sorted(best) != exact or len(set(best)) != len(best) or row['teacher_selected'] != min(best):
            raise ValueError('Exact tied-best target')
        learner = row['actor'] == row['learner_color']
        if learner:
            y = np.asarray(row['target'],np.float64)
            expected = np.zeros(332,np.float64); expected[best] = 1/len(best)
            if y.shape != (332,) or not np.array_equal(y,expected):
                raise ValueError('Learner imitation target')
            if row['behavior_source'] not in ('learner','teacher'):
                raise ValueError('Unknown learner selector branch')
            if row['beta'] == 0 and row['behavior_source'] != 'learner':
                raise ValueError('Beta zero executed teacher')
            if row['beta'] == 1 and row['behavior_source'] != 'teacher':
                raise ValueError('Beta one executed learner')
        elif row['target'] is not None or row['behavior_source'] != 'teacher':
            raise ValueError('Opponent target or behavior contamination')
    return True


def run_episode(board, job, out, *, model, identity, teacher_fn=None,
                max_actions=20000, max_turns=1000, max_seconds=600., teacher_deadline=30.,
                forbidden_seeds=(), retry_infrastructure=False):
    """Persist exactly this scheduled game; no fallback and no policy seed sweep."""
    teacher_fn = teacher_fn or teacher.score
    game_dir = Path(out)/'games'/job['episode_id']
    receipt_path = game_dir/'receipt.json'
    with lock(game_dir/'game.lock'):
        if receipt_path.exists():
            old = json.loads(receipt_path.read_text())
            if old['job'] != job or old['identity'] != identity:
                raise ValueError('Resume job/incoming checkpoint identity differs')
            for key in ('shard','teacher_calls'):
                if sha(old[key]) != old[key+'_sha256']:
                    raise ValueError('Resume artifact corrupted: '+key)
            if not (retry_infrastructure and old['failure_class'] == 'infrastructure'):
                return dict(old, reused=True)
        attempt = len(list(game_dir.glob('attempt-*')))+1
        attempt_dir = game_dir/f'attempt-{attempt:04d}'; attempt_dir.mkdir()
        calls_path = attempt_dir/'teacher-calls.jsonl'; calls_path.touch()
        start = time.monotonic(); usage = resource.getrusage(resource.RUSAGE_SELF)
        append(game_dir/'attempts.jsonl',dict(event='started',attempt=attempt,job=job,identity=identity,started=time.time()))
        rows = []; counts = Counter(); timings = Counter(); latencies = []; error = None; reason = None; failure_class = None
        game = None; planning_seen = set(); forbidden = set(map(int,forbidden_seeds))
        try:
            if board['id'] != job['board_id'] or board['sha256'] != job['board_hash']:
                raise ValueError('Scheduled board hash')
            game = core.make_game(board,job['episode_seed'])
            learner = game.state.colors[job['seat']]
            mix = random.Random(job['behavior_seed'])
            while game.winning_color() is None:
                if len(rows) >= max_actions or game.state.num_turns >= max_turns or time.monotonic()-start >= max_seconds:
                    failure_class='policy_or_game_limit'; reason='action_limit' if len(rows)>=max_actions else 'turn_limit' if game.state.num_turns>=max_turns else 'wall_limit'; break
                actor = game.state.current_color(); legal = core.legal_actions(game); ids = sorted(legal)
                if not ids:
                    raise ValueError('Nonterminal state has no legal actions')
                x = core.encode(game,actor).tolist()
                views = [dict(color=color_name(c),is_actor=c==actor,
                              x=x if c==actor else core.encode(game,c).tolist(),z=None)
                         for c in game.state.colors]
                event_id=f"{job['episode_id']}:{len(rows)}"
                row=dict(event_id=event_id,episode_id=job['episode_id'],board_id=job['board_id'],
                    board_hash=job['board_hash'],split='train',source='dagger',round=job['round'],
                    incoming_policy_hash=job['incoming_policy_hash'],actor=color_name(actor),
                    learner_color=color_name(learner),seat=job['seat'],turn=game.state.num_turns,
                    phase=phase(x),x=x,mask=[i in legal for i in range(332)],legal_ids=ids,
                    value_views=views,target=None,teacher_complete=None,beta=job['beta'],
                    terminal=False,imitation_only=False,behavior_seed=job['behavior_seed'])
                if len(ids)==1:
                    selected=ids[0]; source='forced'; counts['forced']+=1
                else:
                    planning=core.stable_seed(job['planning_seed'],len(rows),'teacher')
                    if planning in planning_seen or planning in forbidden:
                        raise ValueError('Actual teacher planning seed collision')
                    planning_seen.add(planning)
                    role='learner_label' if actor==learner else 'opponent_execution'
                    counts['teacher_queries']+=1; counts[role+'_queries']+=1
                    tick=time.monotonic()
                    try:
                        result=teacher_fn(game,planning,deadline_seconds=min(teacher_deadline,max(0,max_seconds-(time.monotonic()-start))))
                    except Exception as exc:
                        append(calls_path,dict(event_id=event_id,planning_seed=planning,query_role=role,complete=False,error=repr(exc),elapsed=time.monotonic()-tick))
                        raise
                    append(calls_path,dict(result,event_id=event_id,planning_seed=planning,query_role=role,round=job['round'],incoming_policy_hash=job['incoming_policy_hash']))
                    timings['teacher_seconds']+=time.monotonic()-tick
                    latencies.append(result['elapsed']); counts['root_expansions']+=result['expansions']
                    counts['teacher_complete']+=int(result['complete'])
                    if not result['complete']:
                        failure_class='teacher_incomplete'; reason='incomplete_teacher'; break
                    if result['teacher_hash'] != identity['teacher_hash']:
                        raise ValueError('Query teacher source changed')
                    best=result['best']; target=[0.]*332
                    if actor==learner:
                        for aid in best:target[aid]=1/len(best)
                        row['target']=target
                        tick=time.monotonic(); greedy=greedy_masked_action(model,x,ids)
                        timings['learner_seconds']+=time.monotonic()-tick
                        selected,source=select_behavior(job['beta'],mix,greedy,result['selected'])
                        counts['learner_choices']+=1; counts['executed_'+source]+=1
                    else:
                        selected=int(result['selected']); source='teacher'; counts['opponent_choices']+=1
                    row.update(planning_seed=planning,teacher_complete=True,teacher_hash=result['teacher_hash'],
                        teacher_depth=result.get('depth',2),teacher_selected=result['selected'],
                        teacher_elapsed=result['elapsed'],score_ids=result['ids'],scores=result['scores'],best=best)
                if selected not in legal:
                    raise ValueError('Illegal selected action')
                row.update(executed=int(selected),behavior_source=source,action_type=legal[selected].action_type.value)
                tick=time.monotonic(); game.execute(legal[selected]); timings['engine_seconds']+=time.monotonic()-tick
                rows.append(row)
                counts['phase_'+row['phase']]+=1; counts['action_'+row['action_type']]+=1
        except (OSError, MemoryError) as exc:
            error=repr(exc); reason='infrastructure_error'; failure_class='infrastructure'
        except Exception as exc:
            error=repr(exc); reason='collection_error'; failure_class='policy_or_data_error'
        winner=game.winning_color() if game is not None else None
        terminal=winner is not None
        for row in rows:
            row['terminal']=terminal
            if terminal:
                for view in row['value_views']:view['z']=int(view['color']==color_name(winner))
        summary=dict(episode_id=job['episode_id'],board_id=job['board_id'],seat=job['seat'],
            split='train',round=job['round'],incoming_policy_hash=job['incoming_policy_hash'],
            episode_seed=job['episode_seed'],terminal=terminal,winner=color_name(winner) if terminal else None,
            truncated=not terminal and error is None,error=error,reason='winner' if terminal else reason,
            actions=len(rows),turns=game.state.num_turns if game is not None else 0,
            counts=dict(counts),timings=dict(timings),seconds=time.monotonic()-start,
            teacher_latency_p50=float(np.quantile(latencies,.5)) if latencies else None,
            teacher_latency_p95=float(np.quantile(latencies,.95)) if latencies else None,
            worker_pid=os.getpid(),torch_threads=torch.get_num_threads(),
            worker_initialization_seconds=_WORKER.get('initialization_seconds'),
            cpu_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime-usage.ru_utime-usage.ru_stime,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            learner_win=winner==learner if terminal else None)
        episode=dict(schema=SCHEMA,protocol=PROTOCOL,contract=core.CONTRACT,teacher_hash=identity['teacher_hash'],
            source='dagger',round=job['round'],incoming_policy_hash=job['incoming_policy_hash'],
            job=job,identity=identity,summary=summary,rows=rows)
        accepted=False
        if terminal and failure_class is None:
            try:accepted=validate_episode(episode)
            except ValueError as exc:
                error=repr(exc); failure_class='data_validation'; summary.update(error=error,reason='validation_rejected')
        summary['accepted']=accepted
        persistence_start=time.monotonic()
        shard=attempt_dir/'episode.json.gz'; save(shard,episode)
        receipt=dict(job=job,identity=identity,accepted=accepted,failure_class=failure_class,
            attempt=attempt,summary=summary,shard=str(shard.resolve()),shard_sha256=sha(shard),
            teacher_calls=str(calls_path.resolve()),teacher_calls_sha256=sha(calls_path),reused=False,
            persistence_seconds=time.monotonic()-persistence_start,worker_wall_seconds=time.monotonic()-start)
        save(attempt_dir/'receipt.json',receipt); save(receipt_path,receipt)
        append(game_dir/'attempts.jsonl',dict(event='finished',attempt=attempt,accepted=accepted,summary=summary))
        return receipt


def _initialize_worker(checkpoint,identity,options,forbidden_seeds):
    tick=time.monotonic(); set_one_thread()
    if teacher.TEACHER_HASH != EXPECTED_TEACHER or teacher.TEACHER_HASH != identity['teacher_hash']:
        raise ValueError('Audited teacher changed')
    if sha(checkpoint) != identity['incoming_policy_hash']:
        raise ValueError('Incoming policy changed')
    _WORKER.update(model=load_policy(checkpoint),identity=identity,options=options,forbidden=forbidden_seeds)
    _WORKER['initialization_seconds']=time.monotonic()-tick


def _worker_run(payload):
    board,job,out=payload
    return run_episode(board,job,out,model=_WORKER['model'],identity=_WORKER['identity'],
                       forbidden_seeds=_WORKER['forbidden'],**_WORKER['options'])


def collect_round(boards,checkpoint,out,*,campaign_id,round_index,master_seed,
                  workers=1,forbidden_seeds=(),max_actions=20000,max_turns=1000,
                  max_seconds=600.,teacher_deadline=30.,stop_after_accepted=None,
                  require_1000=True,on_result=None,retry_infrastructure=False):
    """Persistent CPU workers; first-50 blocks and restarts share the same jobs.

    ``stop_after_accepted=50`` measures the initial block without discarding it.
    Re-running with None resumes the remaining fixed jobs. Ordinary rejected jobs
    remain rejected; only explicit infrastructure retries reuse the same seed.
    """
    set_one_thread(); quota=effective_cores()
    if workers<1 or workers>max(1,math.floor(quota)):
        raise ValueError(f'workers={workers} exceeds effective CPU allocation {quota}')
    if teacher.TEACHER_HASH != EXPECTED_TEACHER:
        raise ValueError('Audited teacher source changed')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    incoming=sha(checkpoint); forbidden=set(map(int,forbidden_seeds))
    jobs=make_jobs(boards,master_seed=master_seed,campaign_id=campaign_id,round_index=round_index,
                   incoming_policy_hash=incoming,forbidden_seeds=forbidden,require_1000=require_1000)
    query_forbidden = forbidden | {j[key] for j in jobs for key in ('episode_seed','planning_seed','behavior_seed')}
    options=dict(max_actions=max_actions,max_turns=max_turns,max_seconds=max_seconds,
                 teacher_deadline=teacher_deadline,retry_infrastructure=retry_infrastructure)
    identity=dict(protocol=PROTOCOL,contract=core.CONTRACT,teacher_hash=teacher.TEACHER_HASH,
        engine_source_hash=teacher.ENGINE_SOURCE_HASH,incoming_policy_hash=incoming,
        boards_hash=core.digest(boards),jobs_hash=core.digest(jobs),campaign_id=campaign_id,
        round=round_index,master_seed=master_seed,options={k:v for k,v in options.items() if k!='retry_infrastructure'},
        collector_source_hash=sha(__file__),forbidden_seed_hash=core.digest(sorted(forbidden)))
    with lock(out/'round.lock'):
        if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=identity:
            raise ValueError('Immutable collection identity mismatch')
        if not (out/'identity.json').exists():
            save(out/'identity.json',identity)
            save(out/'jobs.json',jobs)
        if json.loads((out/'jobs.json').read_text())!=jobs:
            raise ValueError('Frozen job schedule changed')
        start=time.monotonic(); receipts={}; plans={}; pending=[]
        board_by_id={b['id']:b for b in boards}
        def record(receipt):
            eid=receipt['job']['episode_id']
            if eid in receipts:
                raise ValueError('Duplicate completed scheduled game')
            for line in Path(receipt['teacher_calls']).read_text().splitlines():
                query=json.loads(line); seed=query['planning_seed']
                if seed in plans and plans[seed]!=query['event_id']:
                    raise ValueError('Cross-game actual planning seed collision; stage cannot be admitted')
                if seed in query_forbidden:
                    raise ValueError('Prior-stage/reserved planning seed collision; stage cannot be admitted')
                plans[seed]=query['event_id']
            receipts[eid]=receipt
            append(out/'stage-ledger.jsonl',dict(event='game_reused' if receipt['reused'] else 'game_finished',episode_id=eid,accepted=receipt['accepted'],seconds=0 if receipt['reused'] else receipt['summary']['seconds'],attempt=receipt['attempt']))
            if on_result:on_result(receipt)
            save(out/'progress.json',dict(scheduled=len(jobs),observed=len(receipts),accepted=sum(r['accepted'] for r in receipts.values()),rejected=sum(not r['accepted'] for r in receipts.values()),seconds=time.monotonic()-start,effective_cores=quota,workers=workers))
        for job in jobs:
            receipt_path=out/'games'/job['episode_id']/'receipt.json'
            if receipt_path.exists():
                old=json.loads(receipt_path.read_text())
                if not(retry_infrastructure and old['failure_class']=='infrastructure'):
                    receipt=run_episode(board_by_id[job['board_id']],job,out,model=None,identity=identity,**options)
                    record(receipt);continue
            pending.append(job)
        accepted=lambda:sum(r['accepted'] for r in receipts.values())
        if pending and (stop_after_accepted is None or accepted()<stop_after_accepted):
            with cf.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                    initializer=_initialize_worker,initargs=(str(checkpoint),identity,options,query_forbidden)) as pool:
                iterator=iter(pending); active={}
                def submit():
                    try:job=next(iterator)
                    except StopIteration:return False
                    future=pool.submit(_worker_run,(board_by_id[job['board_id']],job,str(out)))
                    active[future]=job;return True
                for _ in range(workers):submit()
                while active:
                    done,_=cf.wait(active,return_when=cf.FIRST_COMPLETED)
                    for future in done:
                        job = active.pop(future)
                        try: result = future.result()
                        except BaseException as exc:
                            append(out/'stage-ledger.jsonl',dict(event='worker_interrupted',episode_id=job['episode_id'],failure_class='infrastructure',error=repr(exc)))
                            raise
                        record(result)
                        if stop_after_accepted is None or accepted()<stop_after_accepted:submit()
        ordered=[receipts[j['episode_id']] for j in jobs if j['episode_id'] in receipts]
        summary=dict(identity=identity,scheduled_games=len(jobs),observed_games=len(ordered),
            accepted_games=sum(r['accepted'] for r in ordered),rejected_games=sum(not r['accepted'] for r in ordered),
            unattempted_games=len(jobs)-len(ordered),all_scheduled_accounted=len(ordered)==len(jobs),
            newly_executed_games=sum(not r['reused'] for r in ordered),
            newly_charged_seconds=sum(r.get('worker_wall_seconds',r['summary']['seconds']) for r in ordered if not r['reused']),
            invocation_seconds=time.monotonic()-start,workers=workers,effective_cores=quota,
            accepted_shards=[r['shard'] for r in ordered if r['accepted']],
            rejected_receipts=[str((out/'games'/r['job']['episode_id']/'receipt.json').resolve()) for r in ordered if not r['accepted']],
            teacher_queries=sum(r['summary']['counts'].get('teacher_queries',0) for r in ordered),
            learner_label_queries=sum(r['summary']['counts'].get('learner_label_queries',0) for r in ordered),
            opponent_queries=sum(r['summary']['counts'].get('opponent_execution_queries',0) for r in ordered))
        save(out/'summary.json',summary)
        save(out/'collection-manifest.json',dict(identity=identity,receipts=ordered))
        return summary
