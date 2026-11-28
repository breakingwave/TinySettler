"""Resumable actor-only development play with bounded persistent CPU workers.

All failures remain in the fixed panel denominator. No teacher query is made on
learner decisions, and no incomplete reference query receives a fallback. Each
completed attempt publishes one immutable game receipt before notifying its
supervisor. Importing this module starts no games or workers.
"""
from __future__ import annotations

import argparse
import fcntl
import shlex
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from rl_research.bc_dagger_stage1 import core, teacher
from rl_research.bc_dagger_stage1.fit import load_model
from rl_research.bc_dagger_stage1.collection import append_json
from rl_research.bc_production_training.data import save, sha, lines

VERSION = 'campaign-actor-only-development-play-v1'
_WORKER = {}


def _json(path):
    return json.loads(Path(path).read_text())


def _job_id(entry):
    return core.digest([entry['board_id'], entry['seat'], entry['episode_seed'], entry['planning_seed']])[:24]


def cpu_worker_limit():
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.exists():
        count, period = quota.read_text().split()
        if count != 'max':
            affinity = min(affinity, max(1, math.floor(int(count) / int(period))))
    return max(1, affinity)


def _seed_inventory(dataset, extra_jobs=(), extra_panels=()):
    seeds = set()
    paths = [Path(dataset)/'jobs.jsonl', *map(Path, extra_jobs)]
    for path in paths:
        if not path.exists():
            raise ValueError(f'Missing seed inventory: {path}')
        for row in lines(path):
            for key in ('episode_seed', 'planning_seed', 'behavior_seed', 'policy_seed'):
                if row.get(key) is not None:
                    seeds.add(int(row[key]))
    namespaces = set()
    for path in extra_panels:
        panel = _json(path)
        namespaces.add(panel['namespace'])
        for row in panel['games']:
            seeds.update(int(row[k]) for k in ('episode_seed', 'planning_seed'))
    return seeds, namespaces


def freeze_panel(dataset, out, namespace, *, master_seed=20261117,
                 boards=128, exclude_panels=(), exclude_jobs=()):
    """Freeze both-seat jobs; stable layout selection never uses performance."""
    if not any(token in namespace for token in ('development-play','confirmation-play')) or 'final' in namespace.lower():
        raise ValueError('Use an explicit development-play namespace distinct from final testing')
    dataset, out = Path(dataset), Path(out)
    forbidden, namespaces = _seed_inventory(dataset, exclude_jobs, exclude_panels)
    if namespace in namespaces:
        raise ValueError('Evaluation namespace already belongs to another panel')
    available = _json(dataset/'boards.json')['boards']
    if not 1 <= boards <= len(available):
        raise ValueError('Invalid panel board count')
    selected = sorted((b['id'] for b in available), key=lambda b: core.stable_seed(master_seed, namespace, 'layout', b))[:boards]
    jobs, used = [], set()
    for board_id in selected:
        for seat in (0, 1):
            row = dict(board_id=board_id, seat=seat,
                       episode_seed=core.stable_seed(master_seed, namespace, 'episode', board_id, seat),
                       planning_seed=core.stable_seed(master_seed, namespace, 'planning', board_id, seat))
            pair = {row['episode_seed'], row['planning_seed']}
            if len(pair) != 2 or pair & (forbidden | used):
                raise ValueError('Panel seed collision; keep identity and investigate rather than reroll')
            used.update(pair)
            jobs.append(row)
    panel = dict(namespace=namespace, master_seed=master_seed, games=jobs,
                 selection='stable-hash layouts, both seats; independent of outcomes',
                 actor='greedy masked; lowest semantic ID exact ties',
                 teacher_on_learner_turn=False, source_seeds_disjoint=True,
                 excluded_panels=[dict(path=str(p), sha256=sha(p)) for p in exclude_panels],
                 excluded_jobs=[dict(path=str(p), sha256=sha(p)) for p in exclude_jobs])
    if out.exists() and _json(out) != panel:
        raise ValueError('Frozen panel identity differs')
    if not out.exists():
        save(out, panel)
    return panel


def validate_panel(panel, dataset):
    if not panel.get('namespace') or 'final' in panel['namespace'].lower():
        raise ValueError('Development panel namespace required')
    source_seeds, _ = _seed_inventory(dataset)
    jobs, pairs, seeds = panel['games'], set(), set()
    board_ids = {b['id'] for b in _json(Path(dataset)/'boards.json')['boards']}
    for row in jobs:
        pair = row['board_id'], row['seat']
        streams = {int(row['episode_seed']), int(row['planning_seed'])}
        if pair in pairs or row['board_id'] not in board_ids or row['seat'] not in (0, 1):
            raise ValueError('Duplicate/invalid board-seat pair')
        if len(streams) != 2 or streams & (seeds | source_seeds):
            raise ValueError('Source/panel seed collision')
        pairs.add(pair)
        seeds.update(streams)
    if not jobs or any((b, 1-s) not in pairs for b, s in pairs):
        raise ValueError('Panel requires both seats per board')
    return jobs


def greedy_action(model, observation, ids):
    ids = sorted(ids)
    if not ids:
        raise ValueError('No legal learner action')
    with torch.inference_mode():
        logits, _ = model(torch.from_numpy(np.asarray(observation, np.float32))[None])
        values = logits[0, ids]
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite learner legal logits')
        return ids[int(values.argmax())]


def _initialize_worker(checkpoint, boards, identity):
    tick = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    torch.set_num_threads(1)
    if (sha(checkpoint) != identity['checkpoint_sha256'] or teacher.TEACHER_HASH != identity['teacher_hash']
            or sha(__file__) != identity['evaluation_source_sha256']):
        raise ValueError('Worker immutable checkpoint/teacher identity changed')
    _WORKER.clear()
    _WORKER.update(model=load_model(checkpoint), boards=boards, identity=identity,
                   initialization_seconds=time.monotonic()-tick)


def _play_game(entry, *, depth, teacher_deadline, max_actions, max_turns,
               max_game_seconds=None):
    """One fixed attempt, exposed separately for deterministic fixture tests."""
    tick, usage = time.monotonic(), resource.getrusage(resource.RUSAGE_SELF)
    game, learner, winner = None, None, None
    counts, families, timings = Counter(), Counter(), Counter()
    latencies, expansions, planning_seeds, planning_indices = [], [], [], []
    error, reason, status = None, None, None
    try:
        game = core.make_game(_WORKER['boards'][entry['board_id']], entry['episode_seed'])
        learner = game.state.colors[entry['seat']]
        while game.winning_color() is None:
            if counts['actions'] >= max_actions or game.state.num_turns >= max_turns:
                status, reason = 'truncation', 'action_limit' if counts['actions'] >= max_actions else 'turn_limit'
                break
            remaining = None if max_game_seconds is None else max_game_seconds-(time.monotonic()-tick)
            if remaining is not None and remaining <= 0:
                status, reason = 'truncation', 'wall_limit'
                break
            mapping = core.legal_actions(game)
            ids = sorted(mapping)
            actor = game.state.current_color()
            if len(ids) == 1:
                selected, source = ids[0], 'forced'
            elif actor == learner:
                start = time.monotonic()
                selected = greedy_action(_WORKER['model'], core.encode(game, actor), ids)
                timings['learner_seconds'] += time.monotonic()-start
                source = 'learner'
            else:
                start = time.monotonic()
                planning_seed = core.stable_seed(entry['planning_seed'], counts['actions'])
                planning_seeds.append(planning_seed)
                planning_indices.append(counts['actions'])
                result = teacher.score(game, planning_seed,
                                       depth=depth, deadline_seconds=teacher_deadline if remaining is None else min(teacher_deadline, remaining))
                counts['teacher_queries'] += 1
                latencies.append(result['elapsed'])
                expansions.append(result['expansions'])
                timings['teacher_seconds'] += time.monotonic()-start
                if not result['complete']:
                    counts['teacher_incomplete'] += 1
                    raise RuntimeError('incomplete opponent teacher query; no fallback')
                counts['teacher_complete'] += 1
                selected, source = result['selected'], 'teacher'
            if selected not in mapping:
                raise ValueError('Selected action is not legal')
            counts[source] += 1
            phase = 'setup' if game.state.is_initial_build_phase else 'play'
            families[phase+'/'+source+'/'+core.TABLE[selected][0].value] += 1
            start = time.monotonic()
            game.execute(mapping[selected])
            timings['engine_seconds'] += time.monotonic()-start
            counts['actions'] += 1
        winner = game.winning_color()
        if status is None:
            status, reason = ('win' if winner == learner else 'loss'), 'winner'
    except Exception as exc:
        status, reason, error = 'error', 'exception', f'{type(exc).__name__}: {exc}'
        if game is not None:
            winner = game.winning_color()
    after = resource.getrusage(resource.RUSAGE_SELF)
    return dict(**entry, game_id=_job_id(entry), status=status, reason=reason,
                terminal=winner is not None, winner=getattr(winner, 'value', None),
                win=True if status == 'win' else False if status == 'loss' else None,
                error=error, actions=counts['actions'], turns=game.state.num_turns if game else 0,
                teacher_queries=counts['teacher_queries'], teacher_queries_on_learner_turns=0,
                learner_choices=counts['learner'], forced_actions=counts['forced'], counts=dict(counts),
                action_families=dict(families), timings=dict(timings),
                teacher_latencies=latencies, root_expansions=expansions,
                teacher_planning_seeds=planning_seeds,teacher_planning_action_indices=planning_indices,
                seconds=time.monotonic()-tick,
                cpu_seconds=(after.ru_utime+after.ru_stime)-(usage.ru_utime+usage.ru_stime),
                peak_rss_kib=after.ru_maxrss, worker_pid=os.getpid(),
                worker_initialization_seconds=_WORKER.get('initialization_seconds'))


def _worker_game(entry, path, options):
    result = _play_game(entry, **options)
    result['identity'] = _WORKER['identity']
    save(path, result)
    return result


def _bootstrap(clusters, seed=1717, iterations=5000):
    """Ratio estimator preserves the attempted-game denominator in partial panels."""
    values = np.asarray(clusters, dtype=np.float64)
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, iterations, 250):
        sample = values[rng.integers(len(values), size=(min(250, iterations-start), len(values)))]
        estimates.extend((sample[:, :, 0].sum(1)/sample[:, :, 1].sum(1)).tolist())
    return np.quantile(estimates, [.025, .975]).tolist()


def summarize(results, scheduled_games, *, workers=1, session_seconds=None):
    counts = Counter(r['status'] for r in results)
    terminal = counts['win']+counts['loss']
    groups = defaultdict(lambda: [0, 0])
    seats = {seat: Counter() for seat in (0, 1)}
    for row in results:
        groups[row['board_id']][0] += row['status'] == 'win'
        groups[row['board_id']][1] += 1
        seats[row['seat']][row['status']] += 1
    latencies = [v for row in results for v in row.get('teacher_latencies', [])]
    seconds = sum(r['seconds'] for r in results)
    return dict(scheduled_games=scheduled_games, games=len(results), attempted_games=len(results),
                pending_games=scheduled_games-len(results), wins=counts['win'], losses=counts['loss'],
                truncations=counts['truncation'], errors=counts['error'], terminal=terminal,
                terminal_rate=terminal/len(results) if results else None,
                win_rate_attempted=counts['win']/len(results) if results else None,
                win_rate_terminal=counts['win']/terminal if terminal else None,
                denominator='all fixed attempted games; errors and truncations count as nonwins',
                board_cluster_bootstrap95=_bootstrap(list(groups.values())) if groups else None,
                paired_boards=len(groups), both_seat_boards=sum(v[1] == 2 for v in groups.values()),
                by_seat={str(k):dict(v) for k,v in seats.items()},
                teacher_queries=sum(r.get('teacher_queries',0) for r in results),
                teacher_queries_on_learner_turns=sum(r.get('teacher_queries_on_learner_turns',0) for r in results),
                teacher_incomplete=sum(r.get('counts',{}).get('teacher_incomplete',0) for r in results),
                teacher_p50_seconds=float(np.quantile(latencies,.5)) if latencies else None,
                teacher_p95_seconds=float(np.quantile(latencies,.95)) if latencies else None,
                root_expansions=sum(sum(r.get('root_expansions',[])) for r in results),
                actions=sum(r.get('actions',0) for r in results),
                worker_game_seconds=seconds, cpu_seconds=sum(r.get('cpu_seconds',0) for r in results),
                workers=workers, session_seconds=session_seconds,
                effective_serial_games_per_second=len(results)/seconds if seconds else None,
                maximum_worker_peak_rss_kib=max((r.get('peak_rss_kib',0) for r in results),default=0),
                results=results)


def paired_difference(results, baseline, *, seed=1717):
    def keyed(rows):
        out = {_job_id(r):r for r in rows}
        if len(out) != len(rows):
            raise ValueError('Duplicate evaluation game')
        return out
    a, b = keyed(results), keyed(baseline)
    common = sorted(a.keys() & b.keys())
    if not common:
        raise ValueError('No paired evaluation games')
    grouped = defaultdict(lambda: [0,0])
    for job in common:
        x,y = a[job], b[job]
        grouped[x['board_id']][0] += int(x['status']=='win')-int(y['status']=='win')
        grouped[x['board_id']][1] += 1
    return dict(difference=sum(v[0] for v in grouped.values())/len(common),
                paired_board_bootstrap95=_bootstrap(list(grouped.values()),seed),
                paired_games=len(common), paired_boards=len(grouped),
                unpaired_candidate=len(a)-len(common), unpaired_baseline=len(b)-len(common),
                endpoint='fixed-attempt win indicator; errors/truncations are nonwins')


def _evaluate(checkpoint, panel, dataset, out, depth=2, workers=1, max_games=None, *,
             teacher_deadline=30.0, max_actions=20000, max_turns=1000,
             max_game_seconds=None, block_size=8):
    """Evaluate a frozen panel. max_games limits attempted prefix, never alters seeds."""
    if depth not in (1,2) or not 1 <= workers <= cpu_worker_limit():
        raise ValueError('Reference depth or CPU worker count exceeds declared bounds')
    if max_games is not None and max_games < 0:
        raise ValueError('max_games cannot be negative')
    checkpoint,panel,dataset,out = map(Path,(checkpoint,panel,dataset,out))
    out.mkdir(parents=True,exist_ok=True)
    panel_data = _json(panel)
    games = validate_panel(panel_data,dataset)
    reference = _json(dataset/'reference-teacher.json')
    if reference['sha256'] != teacher.TEACHER_HASH:
        raise ValueError('Audited teacher/engine source mismatch')
    options = dict(depth=depth, teacher_deadline=teacher_deadline, max_actions=max_actions,
                   max_turns=max_turns,max_game_seconds=max_game_seconds)
    identity = dict(version=VERSION,evaluation_source_sha256=sha(__file__),checkpoint_sha256=sha(checkpoint),panel_sha256=sha(panel),
                    boards_sha256=sha(dataset/'boards.json'),source_jobs_sha256=sha(dataset/'jobs.jsonl'),
                    depth=depth,teacher_hash=teacher.TEACHER_HASH,contract=core.CONTRACT,
                    actor='greedy masked; lowest semantic ID exact ties',options=options)
    state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    core.validate_contract(state['contract'])
    if state.get('teacher_hash') != teacher.TEACHER_HASH:
        raise ValueError('Checkpoint teacher identity mismatch')
    identity['value_trained'] = state.get('value_trained')
    del state
    identity_path = out/'identity.json'
    if identity_path.exists() and _json(identity_path) != identity:
        raise ValueError('Evaluation resume identity mismatch')
    if not identity_path.exists():
        save(identity_path,identity)
    limit = len(games) if max_games is None else min(max_games,len(games))
    targets = games[:limit]
    results, pending = {}, []
    for i,entry in enumerate(targets):
        path = out/f'game-{i:03d}.json'
        if path.exists():
            row = _json(path)
            if row.get('identity') != identity or row.get('game_id') != _job_id(entry):
                raise ValueError(f'Per-game resume identity mismatch: {path}')
            if row['status'] not in ('win','loss','error','truncation'):
                raise ValueError('Invalid saved evaluation status')
            results[i] = row
        else:
            pending.append((i,entry,path))
    start, newly_completed = time.monotonic(), []
    infrastructure_stop = None
    def publish():
        summary = summarize([results[i] for i in sorted(results)],len(games),workers=workers,
                            session_seconds=time.monotonic()-start)
        summary.update(identity=identity,panel=str(panel),checkpoint=str(checkpoint),
                       newly_executed_games=len(newly_completed),resumed_games=len(results)-len(newly_completed),
                       complete=len(results)==len(games),infrastructure_stop=infrastructure_stop)
        save(out/'summary.json',summary)
        return summary
    if pending:
        boards = {b['id']:b for b in _json(dataset/'boards.json')['boards']}
        # At most one task per persistent worker is in flight. A supervisor loss
        # leaves only bounded attempts, each atomically published by its worker.
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),
                                 initializer=_initialize_worker,initargs=(str(checkpoint),boards,identity)) as pool:
            active, cursor, pool_broken = {}, 0, False
            while cursor < len(pending) or active:
                while cursor < len(pending) and len(active) < workers and not pool_broken and not (out/'STOP').exists():
                    i,entry,path = pending[cursor]
                    append_json(out/'events.jsonl',dict(event='started',game_id=_job_id(entry),ordinal=i,time=time.time()))
                    active[pool.submit(_worker_game,entry,str(path),options)] = (i,entry,path)
                    cursor += 1
                if not active:
                    break
                finished,_ = wait(active,return_when=FIRST_COMPLETED)
                for future in finished:
                    i,entry,path = active.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        if isinstance(exc,BrokenProcessPool):
                            pool_broken = True
                            infrastructure_stop = f'{type(exc).__name__}: {exc}'
                        # Preserve crashed-worker attempts; never silently reroll.
                        result = dict(**entry,game_id=_job_id(entry),identity=identity,status='error',
                                      reason='worker_failure',error=f'{type(exc).__name__}: {exc}',
                                      terminal=False,winner=None,win=None,seconds=0.0,actions=0)
                        save(path,result)
                    results[i] = result
                    newly_completed.append(result)
                    append_json(out/'events.jsonl',dict(event='finished',game_id=_job_id(entry),ordinal=i,
                                                       status=result['status'],seconds=result['seconds'],time=time.time()))
                    summary = publish()
                    if len(newly_completed) == min(block_size,len(pending)):
                        elapsed = time.monotonic()-start
                        receipt = dict(games=len(newly_completed),workers=workers,wall_seconds=elapsed,
                                       worker_seconds=sum(r['seconds'] for r in newly_completed),
                                       games_per_second=len(newly_completed)/elapsed,
                                       remaining_games=len(games)-len(results),
                                       eta_remaining_seconds=(len(games)-len(results))*elapsed/len(newly_completed),
                                       includes_worker_startup=True,actual_quota_worker_limit=cpu_worker_limit(),
                                       uncertainty='first fixed block under current workload; no Mac throughput assumption')
                        first = out/'first-block.json'
                        if not first.exists():
                            save(first,receipt)
                        append_json(out/'block-measurements.jsonl',receipt)
    return publish()


def evaluate(checkpoint,panel,dataset,out,depth=2,workers=1,max_games=None,**options):
    """Exclusive, resumable persistent-worker play; see _evaluate for limits."""
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'evaluation.lock').open('a+') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another evaluation supervisor owns this output') from exc
        lock.seek(0);lock.truncate();lock.write(json.dumps(dict(pid=os.getpid(),time=time.time())));lock.flush()
        return _evaluate(checkpoint,panel,dataset,out,depth,workers,max_games,**options)


def _selected_metadata(fits,name):
    root = Path(fits)/name
    return root/'best-export.pt',_json(root/'best.json')


def rank_arms(summaries, metadata, names):
    for name in names:
        if summaries[name]['attempted_games'] != 256 or summaries[name]['pending_games']:
            raise ValueError(f'Incomplete fixed screening panel: {name}')
    return sorted(names,key=lambda name:(-summaries[name]['wins'],metadata[name]['excess_ce'],name))


def screen_bc(configs,fits,dataset,out,*,workers=1):
    configs,fits,out = map(Path,(configs,fits,out))
    names = _json(configs/'ablation.json')['fits']
    required = {'bc-1k','bc-3k','bc-9k','bc-9k-repeat','bc-9k-policy-only'}
    if len(names)!=5 or set(names)!=required:
        raise ValueError('Frozen five-arm BC schedule differs')
    summaries, metadata = {}, {}
    for name in names:
        checkpoint,metadata[name] = _selected_metadata(fits,name)
        summaries[name] = evaluate(checkpoint,configs/'play-panel.json',dataset,out/name/'depth-2',2,workers)
    ranking = rank_arms(summaries,metadata,names)
    shortlist = ranking[:2]
    for name in shortlist:
        checkpoint,_ = _selected_metadata(fits,name)
        evaluate(checkpoint,configs/'play-panel.json',dataset,out/name/'depth-1',1,workers)
    parent = rank_arms(summaries,metadata,['bc-9k','bc-9k-repeat'])[0]
    receipt = dict(depth_one_shortlist=shortlist,joint_parent=parent,
                   selection='depth-two fixed-panel wins, then development excess CE, then arm name',
                   depth_two={n:{k:v for k,v in s.items() if k!='results'} for n,s in summaries.items()},
                   differences_to_bc9k={n:paired_difference(s['results'],summaries['bc-9k']['results']) for n,s in summaries.items()},
                   interpretation='Development selection; depth two is not established stronger than depth one; actor-only wins do not validate planning values')
    save(out/'screening-summary.json',receipt)
    return receipt


def evaluate_dagger_milestone(checkpoints,parent_checkpoint,panel,dataset,out,round_index,*,workers=1):
    if round_index not in (1,2) or set(checkpoints)!={'A','B'}:
        raise ValueError('Require controlled A/B branches and round 1 or 2')
    out = Path(out)
    summaries = {}
    for depth in ((2,) if round_index==1 else (2,1)):
        parent = evaluate(parent_checkpoint,panel,dataset,out/'common-parent'/f'depth-{depth}',depth,workers)
        arms = {name:evaluate(path,panel,dataset,out/f'round-{round_index}'/name/f'depth-{depth}',depth,workers)
                for name,path in checkpoints.items()}
        for name,s in {'parent':parent,**arms}.items():
            if s['attempted_games'] != 256 or s['pending_games']:
                raise ValueError(f'Incomplete DAgger development panel: {name}')
        summaries[f'depth-{depth}'] = dict(parent=parent,A=arms['A'],B=arms['B'],
            A_minus_parent=paired_difference(arms['A']['results'],parent['results']),
            B_minus_parent=paired_difference(arms['B']['results'],parent['results']),
            B_minus_A=paired_difference(arms['B']['results'],arms['A']['results']))
    result = dict(round=round_index,panel_sha256=sha(panel),references=summaries,
                  interpretation='Post-refit checkpoints on paired development games; mixture rollout wins are collection diagnostics')
    save(out/f'round-{round_index}'/'evaluation-summary.json',result)
    return result


def prepare_followups(dataset,out,primary_arm,fits,confirmation_checkpoint,bc_panel,dagger_panel,*,exclude_jobs=(),round2_scheduled_games=1000,source_stop_marker=None):
    """Prepare excluded second-seed replication and independent confirmation only.

    This writes immutable specifications/seed panels and runnable preparation or
    confirmation commands. It never collects games, fits, or starts evaluation.
    """
    if primary_arm not in ('bc-9k','bc-9k-repeat'):
        raise ValueError('Primary parent must be a full-data joint arm')
    if type(round2_scheduled_games) is not int or not 1<=round2_scheduled_games<=1000:
        raise ValueError('Followup round-two fixed attempt count must be in1..1000')
    matched_scope=None
    if source_stop_marker is not None:
        from .replication import _matched_scope
        marker=Path(source_stop_marker).resolve();primary_report=marker.parent
        cap,matched_scope=_matched_scope(primary_report,_json(primary_report/'campaign.json'))
        if marker.name!='round-2-current-data-stop.json' or cap!=round2_scheduled_games:
            raise ValueError('Followup cap differs from frozen primary marker')
    out = Path(out)
    seed = 29 if primary_arm=='bc-9k' else 17
    parent_arm = 'bc-9k-repeat' if seed==29 else 'bc-9k'
    confirmation = out/'confirmation-1000-panel.json'
    replication = out/'replication-256-panel.json'
    freeze_panel(dataset,confirmation,'campaign-independent-confirmation-play-v1',boards=500,
                 exclude_panels=[bc_panel,dagger_panel],exclude_jobs=exclude_jobs)
    freeze_panel(dataset,replication,f'campaign-replication-seed-{seed}-development-play-v1',
                 master_seed=seed,boards=128,exclude_panels=[bc_panel,dagger_panel,confirmation],
                 exclude_jobs=exclude_jobs)
    plan = dict(status='prepared_unstarted_outside_bounded_first_comparison',
                independent_training_seed=seed,primary_arm=primary_arm,parent_arm=parent_arm,
                parent_fit_directory=str(Path(fits)/parent_arm),
                required_parent='that arm selected model plus matching full Adam state; resolve immutable artifact identity at execution',
                development_panel=str(replication),development_panel_sha256=sha(replication),
                branch_A='original 9000 BC train episodes',branch_B='original BC plus retained DAgger rounds',
                rounds=[dict(round=1,games=1000,beta=.25,learner_seat='board_id % 2',updates_per_branch=5000),
                        dict(round=2,games=round2_scheduled_games,beta=0.,learner_seat='1 - board_id % 2',updates_per_branch=5000)],
                collection_namespace=f'campaign-replication-seed-{seed}-collection-v1',
                sampler_namespace=f'campaign-replication-seed-{seed}-sampler-v1',
                teacher_hash=teacher.TEACHER_HASH,contract=core.CONTRACT,
                confirmation_panel=str(confirmation),confirmation_panel_sha256=sha(confirmation),
                confirmation_games=1000,confirmation_checkpoint=str(confirmation_checkpoint),
                confirmed_interpretation='independent confirmation, distinct from final 10000-game benchmark')
    if round2_scheduled_games!=1000 or matched_scope is not None:
        plan.update(round2_scheduled_games=round2_scheduled_games,replication_collection_scope=matched_scope,
                    round2_board_prefix_ids=list(range(round2_scheduled_games)),declared_before_collection=True,
                    attempt_policy='Fixed scheduled attempts; no accepted quota, replacements or seed sweeping',observed_games=0)
    plan_path = out/'replication-plan.json'
    if plan_path.exists() and _json(plan_path)!=plan:
        raise ValueError('Frozen followup plan identity differs')
    if not plan_path.exists():save(plan_path,plan)
    quote = shlex.quote
    confirmation_command = (f'{quote(sys.executable)} -m rl_research.bc_campaign.evaluation evaluate'
        f' --checkpoint {quote(str(confirmation_checkpoint))} --panel {quote(str(confirmation))}'
        f' --dataset {quote(str(dataset))} --out {quote(str(out/"confirmation-depth-2"))} --depth 2 --workers 1')
    prepare_command = (f'{quote(sys.executable)} -m rl_research.bc_campaign.evaluation prepare-followups'
        f' --dataset {quote(str(dataset))} --out {quote(str(out))} --primary-arm {quote(primary_arm)}'
        f' --fits {quote(str(fits))} --confirmation-checkpoint {quote(str(confirmation_checkpoint))}'
        f' --bc-panel {quote(str(bc_panel))} --dagger-panel {quote(str(dagger_panel))}')
    if round2_scheduled_games!=1000:prepare_command+=' --round2-scheduled-games '+str(round2_scheduled_games)
    if source_stop_marker is not None:prepare_command+=' --source-stop-marker '+quote(str(source_stop_marker))
    if exclude_jobs:
        prepare_command += ' --exclude-jobs '+' '.join(quote(str(p)) for p in exclude_jobs)
    commands = dict(replication_preparation_command=prepare_command,
                    replication_plan=str(plan_path),replication_training_execution='outside this bounded comparison; not launched by evaluation module',
                    confirmation_command=confirmation_command,executed=False)
    save(out/'commands.json',commands)
    return dict(plan=str(plan_path),**commands)


def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    play = sub.add_parser('evaluate')
    for name in ('checkpoint','panel','dataset','out'):
        play.add_argument('--'+name,required=True)
    play.add_argument('--depth',type=int,choices=[1,2],default=2)
    play.add_argument('--workers',type=int,default=1)
    play.add_argument('--max-games',type=int)
    panel = sub.add_parser('freeze-panel')
    panel.add_argument('--dataset',required=True);panel.add_argument('--out',required=True)
    panel.add_argument('--namespace',required=True)
    panel.add_argument('--boards',type=int,default=128)
    panel.add_argument('--master-seed',type=int,default=20261117)
    panel.add_argument('--exclude-panels',nargs='*',default=[])
    panel.add_argument('--exclude-jobs',nargs='*',default=[])
    screen = sub.add_parser('screen')
    for name in ('configs','fits','dataset','out'):
        screen.add_argument('--'+name,required=True)
    screen.add_argument('--workers',type=int,default=1)
    follow = sub.add_parser('prepare-followups')
    for name in ('dataset','out','primary-arm','fits','confirmation-checkpoint','bc-panel','dagger-panel'):
        follow.add_argument('--'+name,required=True)
    follow.add_argument('--exclude-jobs',nargs='*',default=[])
    follow.add_argument('--round2-scheduled-games',type=int,default=1000)
    follow.add_argument('--source-stop-marker')
    args = vars(parser.parse_args());command = args.pop('command')
    result = {'evaluate':evaluate,'freeze-panel':freeze_panel,'screen':screen_bc,'prepare-followups':prepare_followups}[command](**args)
    print(json.dumps({k:v for k,v in result.items() if k not in ('results','games','depth_two','references')},sort_keys=True))


if __name__=='__main__':
    main()
