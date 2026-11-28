"""Complete-game collection, atomic episode shards, and auditable DAgger rounds.

Importing this module performs no work. Policy targets are exact tied-best targets;
value targets are assigned only after a genuine engine terminal winner.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import time
from collections import Counter

from .core import CONTRACT, encode, legal_actions, make_game, stable_seed, validate_contract

DATASET_SCHEMA = 'open-resources-884-stage1-dataset-v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    data = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    if path.suffix == '.gz':
        data = gzip.compress(data, mtime=0)
    temp.write_bytes(data)
    os.replace(temp, path)


def append_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()


def read_episode(path):
    path = Path(path)
    data = path.read_bytes()
    if path.suffix == '.gz':
        data = gzip.decompress(data)
    result = json.loads(data)
    if result['schema'] != DATASET_SCHEMA:
        raise ValueError('Incompatible dataset schema')
    if 'contract' in result:
        validate_contract(result['contract'])
    for row in result['rows']:
        validate_row_contract(row)
    return result


def validate_row_contract(row):
    """Validate dataset-v1 physical shapes without rewriting preserved shards."""
    if len(row['x']) != 884 or not all(math.isfinite(v) for v in row['x']):
        raise ValueError('Incompatible observation schema')
    if len(row['mask']) != 332 or any(v not in (False, True) for v in row['mask']):
        raise ValueError('Incompatible legal mask schema')
    ids = row['legal_ids']
    if len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 or i >= 332 for i in ids):
        raise ValueError('Invalid semantic legal IDs')
    if set(ids) != {i for i, legal in enumerate(row['mask']) if legal}:
        raise ValueError('Legal IDs disagree with mask')
    if row['executed'] not in ids:
        raise ValueError('Illegal recorded behavior action')
    for view in row['value_views']:
        if len(view['x']) != 884 or not all(math.isfinite(v) for v in view['x']):
            raise ValueError('Incompatible value observation schema')
        if view['z'] is not None and view['z'] not in (0, 1):
            raise ValueError('Invalid value outcome')


def phase(game, color):
    if game.state.is_initial_build_phase:
        return 'setup'
    from catanatron.state_functions import player_key
    vp = game.state.player_state[player_key(game.state, color) + '_ACTUAL_VICTORY_POINTS']
    return 'early' if vp < 4 else 'middle' if vp < 7 else 'late'


def color_name(color):
    return str(getattr(color, 'value', color))


def load_policy(checkpoint):
    from .fit import load_model
    result = load_model(checkpoint)
    return result[0] if isinstance(result, tuple) else result


def policy_action(model, x, ids, sampling_rng):
    import numpy as np
    import torch
    with torch.no_grad():
        result = model(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0))
        logits = result[0] if isinstance(result, tuple) else result['logits']
        scores = logits[0, ids].cpu().numpy().astype(np.float64)
    scores -= scores.max()
    probs = np.exp(scores)
    probs /= probs.sum()
    # Sampling owns its own stream, distinct from simulation and planning.
    return int(sampling_rng.choices(ids, weights=probs.tolist(), k=1)[0])


def run_episode(board, out, *, master_seed=20261116, stage='bc-pilot',
                episode_index=0, seat=0, mode='bc', beta=1.0,
                policy=None, policy_checkpoint=None, teacher_deadline=30.0,
                max_actions=20000, max_turns=1000, max_seconds=None,
                split=None, teacher_fn=None, one_step_fn=None):
    """Run one owned episode to winner or an explicit administrative limit.

    mode=benchmark pits depth2 at ``seat`` against depth1; bc uses depth2 at
    both seats; dagger uses a sampled learner at ``seat`` and depth2 opponent.
    Existing immutable shards are returned without replay or duplicated work.
    """
    prepare_started=time.monotonic()
    if mode not in ('bc', 'dagger', 'benchmark') or not 0 <= beta <= 1:
        raise ValueError('Invalid mode or beta')
    if mode == 'dagger' and policy is None and policy_checkpoint is None:
        raise ValueError('DAgger requires an explicit immutable policy')
    from .teacher import score, one_step
    teacher_fn = teacher_fn or score
    one_step_fn = one_step_fn or one_step
    out = Path(out)
    board_id = board.get('id', board.get('board_id'))
    episode_seed = stable_seed(master_seed, stage, board_id, episode_index, seat, 'gameplay')
    policy_seed = stable_seed(master_seed, stage, board_id, episode_index, seat, 'policy')
    episode_id = hashlib.sha256(json.dumps([stage, board_id, episode_index, seat, episode_seed]).encode()).hexdigest()[:24]
    policy_hash = digest(policy_checkpoint) if policy_checkpoint else ('provided-in-memory' if policy is not None else None)
    config = dict(mode=mode, beta=beta, policy_hash=policy_hash, teacher_deadline=teacher_deadline,
                  max_actions=max_actions, max_turns=max_turns, max_seconds=max_seconds)
    shard = out / 'episodes' / (episode_id + '.json.gz')
    if shard.exists():
        old = read_episode(shard)
        # A resumed allocation has a different remaining wall budget. The saved
        # episode is immutable: reuse its outcome and original limit without
        # simulating or charging it again. Semantic policy/rule limits must match.
        semantic = lambda c: {k: v for k, v in c.items() if k != 'max_seconds'}
        if semantic(old['config']) != semantic(config):
            raise ValueError('Episode ID exists with different collection configuration')
        return dict(old['summary'], shard=str(shard), sha256=digest(shard), reused=True)
    if policy is None and policy_checkpoint:
        policy = load_policy(policy_checkpoint)
    if policy is not None:
        policy.eval()
    start = time.monotonic()
    usage_start = resource.getrusage(resource.RUSAGE_SELF)
    calls, rows = [], []
    counts = Counter()
    game = make_game(board, episode_seed)
    learner_color = game.state.colors[seat]
    mix_rng = random.Random(stable_seed(master_seed, stage, board_id, episode_index, seat, 'mixture'))
    sample_rng = random.Random(policy_seed)
    split = split or ('development' if stable_seed(master_seed, episode_id, 'split') % 10 == 0 else 'train')
    reason = None
    error = None
    append_json(out / 'games.jsonl', dict(event='started', episode_id=episode_id, config=config, episode_seed=episode_seed))
    try:
        while game.winning_color() is None:
            if len(rows) >= max_actions:
                reason = 'action_limit'
                break
            if game.state.num_turns >= max_turns:
                reason = 'turn_limit'
                break
            if max_seconds is not None and time.monotonic() - start >= max_seconds:
                reason = 'wall_limit'
                break
            actor = game.state.current_color()
            actions = legal_actions(game)
            ids = sorted(actions)
            if not ids:
                raise RuntimeError('Nonterminal state has no legal actions')
            event_id = f'{episode_id}:{len(rows)}'
            x = encode(game, actor).tolist()
            mask = [i in actions for i in range(332)]
            views = [dict(color=color_name(c), x=encode(game, c).tolist(), z=None,
                          is_actor=c == actor) for c in game.state.colors]
            row = dict(event_id=event_id, episode_id=episode_id, board_id=board_id,
                       board_hash=board.get('sha256'), split=split, turn=game.state.num_turns,
                       phase=phase(game, actor), seat=seat, actor=color_name(actor),
                       root_color=color_name(actor), learner_color=color_name(learner_color),
                       x=x, mask=mask, legal_ids=ids, target=None, value_views=views,
                       beta=beta, policy_seed=policy_seed, policy_hash=policy_hash,
                       schema=DATASET_SCHEMA, teacher_complete=None)
            if len(ids) == 1:
                selected = ids[0]
                source = 'forced'
            else:
                planning_seed = stable_seed(master_seed, stage, board_id, episode_index, seat, 'planning', len(rows))
                scorer = one_step_fn if mode == 'benchmark' and actor != learner_color else teacher_fn
                remaining = None if max_seconds is None else max(0, max_seconds - (time.monotonic() - start))
                deadline = teacher_deadline if remaining is None else min(teacher_deadline, remaining)
                result = scorer(game, planning_seed, deadline_seconds=deadline)
                # Log every query, including opponent queries and incomplete roots.
                call = dict(result, episode_id=episode_id, event_id=event_id, actor=color_name(actor),
                            retained=mode != 'dagger' or actor == learner_color,
                            planning_seed=planning_seed, depth=1 if scorer is one_step_fn else 2)
                calls.append(call)
                append_json(out / 'teacher-calls.jsonl', call)
                counts['teacher_queries'] += 1
                counts['teacher_complete'] += int(result['complete'])
                row.update(teacher_complete=result['complete'], teacher_depth=result.get('depth',2), teacher_elapsed=result['elapsed'],
                           scores=result['scores'], score_ids=result['ids'], best=result['best'],
                           teacher_selected=result['selected'], teacher_hash=result['teacher_hash'],
                           planning_seed=planning_seed)
                retained = mode != 'dagger' or actor == learner_color
                if result['complete'] and retained:
                    target = [0.0] * 332
                    for aid in result['best']:
                        target[int(aid)] = 1.0 / len(result['best'])
                    row['target'] = target
                use_learner = mode == 'dagger' and actor == learner_color and (beta == 0 or mix_rng.random() >= beta)
                if use_learner:
                    selected = policy_action(policy, x, ids, sample_rng)
                    source = 'learner'
                elif result['complete']:
                    selected = int(result['selected'])
                    source = 'teacher'
                else:
                    # A deterministic, explicitly named fallback is diagnostic only.
                    fallback_budget = 5.0 if max_seconds is None else min(5.0, max(0.0, max_seconds - (time.monotonic() - start)))
                    fallback = None
                    if fallback_budget > 0:
                        fallback = one_step_fn(game, planning_seed, deadline_seconds=fallback_budget)
                        append_json(out / 'teacher-calls.jsonl', dict(fallback, episode_id=episode_id, event_id=event_id, actor=color_name(actor), retained=False, planning_seed=planning_seed, depth=1, fallback=True))
                        counts['teacher_queries'] += 1
                        counts['teacher_complete'] += int(fallback['complete'])
                        counts['fallback_queries'] += 1
                    selected = int(fallback['selected']) if fallback and fallback['complete'] else ids[0]
                    source = 'fallback_one_step' if fallback and fallback['complete'] else 'fallback_legal_first'
                    counts['fallbacks'] += 1
            if selected not in actions:
                raise ValueError('Behavior selected an illegal semantic action')
            row.update(executed=selected, behavior_source=source, action_type=str(actions[selected].action_type.value))
            counts[source] += 1
            game.execute(actions[selected])
            rows.append(row)
    except Exception as exc:
        reason = 'error'
        error = f'{type(exc).__name__}: {exc}'
    winner = game.winning_color()
    terminal = winner is not None
    for row in rows:
        row['terminal'] = terminal
        row['imitation_only'] = not terminal and row['target'] is not None
    if terminal:
        for row in rows:
            for view in row['value_views']:
                view['z'] = int(view['color'] == color_name(winner))
    labels = sum(row['target'] is not None for row in rows)
    usage_end = resource.getrusage(resource.RUSAGE_SELF)
    summary = dict(episode_id=episode_id, board_id=board_id, episode_seed=episode_seed,
                   stage=stage, mode=mode, beta=beta, seat=seat, split=split,
                   terminal=terminal, truncated=not terminal and error is None, error=error,
                   reason='winner' if terminal else reason, winner=color_name(winner) if terminal else None,
                   root_win=winner == learner_color if terminal else None,
                   actions=len(rows), turns=game.state.num_turns, labels=labels,
                   terminal_value_views=2 * len(rows) if terminal else 0,
                   seconds=time.monotonic() - start, startup_seconds=start-prepare_started,
                   cpu_user_seconds=usage_end.ru_utime - usage_start.ru_utime,
                   cpu_system_seconds=usage_end.ru_stime - usage_start.ru_stime,
                   peak_rss_kib=usage_end.ru_maxrss, counts=dict(counts),
                   pure_teacher=mode == 'bc' and counts['fallbacks'] == 0)
    episode = dict(schema=DATASET_SCHEMA, config=config, summary=summary, rows=rows)
    atomic_json(shard, episode)
    summary.update(shard=str(shard), sha256=digest(shard), reused=False)
    append_json(out / 'games.jsonl', dict(event='finished', **summary))
    return summary


def collect(boards, out, *, games, master_seed=20261116, stage='bc-pilot', mode='bc',
            beta=1.0, policy_checkpoint=None, max_total_seconds=None, **kwargs):
    """Serial bounded runner. Every board gets both seats before advancing."""
    start = time.monotonic()
    summaries = []
    for index in range(games):
        remaining = None if max_total_seconds is None else max_total_seconds - (time.monotonic() - start)
        if remaining is not None and remaining <= 0:
            break
        job = dict(kwargs)
        if remaining is not None:
            job['max_seconds'] = min(job.get('max_seconds') or remaining, remaining)
        summary = run_episode(boards[(index // 2) % len(boards)], out, master_seed=master_seed,
                              stage=stage, episode_index=index // (2 * len(boards)), seat=index % 2,
                              mode=mode, beta=beta, policy_checkpoint=policy_checkpoint, **job)
        summaries.append(summary)
    result = dict(stage=stage, scheduled_games=games, attempted_games=len(summaries),
                  completed_games=sum(s['terminal'] for s in summaries),
                  reused_games=sum(s['reused'] for s in summaries),
                  newly_executed_games=sum(not s['reused'] for s in summaries),
                  newly_executed_episode_seconds=sum(s['seconds'] for s in summaries if not s['reused']),
                  seconds=time.monotonic() - start, games=summaries)
    atomic_json(Path(out) / f'{stage}-collection.json', result)
    return result


def aggregate(shard_paths, out, *, compact_for_fit=False):
    """Deduplicate by unique event IDs, enforcing episode splits and semantics."""
    rows, events, episodes = [], {}, {}
    teacher_hashes = set()
    for path in sorted(set(map(str, shard_paths))):
        episode = read_episode(path)
        summary = episode['summary']
        eid = summary['episode_id']
        descriptor = dict(path=path, sha256=digest(path), split=summary['split'], terminal=summary['terminal'])
        if eid in episodes:
            if episodes[eid]['sha256'] != descriptor['sha256']:
                raise ValueError('Conflicting immutable episode shards')
            continue
        episodes[eid] = descriptor
        for row in episode['rows']:
            if row.get('teacher_hash'):
                teacher_hashes.add(row['teacher_hash'])
                if len(teacher_hashes) > 1:
                    raise ValueError('Incompatible mixed teacher hashes')
            if row['split'] != summary['split']:
                raise ValueError('Episode split leakage')
            key = row['event_id']
            serial = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            if key in events:
                if events[key] != serial:
                    raise ValueError('Conflicting duplicate event')
                continue
            events[key] = serial
            if not summary['terminal'] and any(v['z'] is not None for v in row['value_views']):
                raise ValueError('Nonterminal BCE target')
            target = row['target']
            if target is not None:
                if len(target) != 332 or not all(math.isfinite(t) and t >= 0 for t in target):
                    raise ValueError('Nonfinite or malformed imitation target')
                if not row['teacher_complete'] or abs(sum(target) - 1) > 1e-6:
                    raise ValueError('Incomplete or unnormalized imitation target')
                if any(t and not m for t, m in zip(target, row['mask'])):
                    raise ValueError('Illegal imitation target')
            if compact_for_fit:
                from .core import compact_row
                compact_row(row)
            rows.append(row)
    manifest = dict(schema=DATASET_SCHEMA, contract=CONTRACT,
                    teacher_hash=next(iter(teacher_hashes), None),
                    episodes=episodes, events=len(rows),
                    policy_labels=sum(r['target'] is not None for r in rows),
                    complete_game_policy_labels=sum(r['target'] is not None and r['terminal'] for r in rows),
                    imitation_only_policy_labels=sum(r['imitation_only'] for r in rows),
                    terminal_value_views=sum(v['z'] is not None for r in rows for v in r['value_views']))
    atomic_json(out, manifest)
    return rows, manifest


def dagger_smoke(boards, bc_shards, checkpoint, out, *, games_per_round=2,
                 master_seed=20261116, fit_updates=50, fit_batch_size=64, fit_lr=3e-4,
                 fit_reserve_seconds=60.0, max_total_seconds=None, **kwargs):
    """Restore BC, collect beta=.25, aggregate/refit, then beta=0/refit."""
    from .fit import fit_smoke
    out = Path(out)
    all_shards = list(map(str, bc_shards))
    trace_path = out / 'dagger-trace.json'
    saved_trace = json.loads(trace_path.read_text()) if trace_path.exists() else {'rounds': []}
    saved_rounds = saved_trace['rounds']
    if [r['round'] for r in saved_rounds] != list(range(1, len(saved_rounds)+1)) or len(saved_rounds) > 2:
        raise ValueError('Invalid completed DAgger round sequence')
    trace = []
    start = time.monotonic()
    for round_index, beta in enumerate((0.25, 0.0), start=1):
        if round_index <= len(saved_rounds):
            saved = saved_rounds[round_index-1]
            if saved['beta'] != beta or digest(checkpoint) != saved['input_checkpoint_sha256']:
                raise ValueError('Completed DAgger round input checkpoint differs')
            round_out = out / f'round-{round_index}'
            collection_path = round_out / f'dagger-{round_index}-collection.json'
            aggregate_path = round_out / 'aggregate.json'
            for label, path, embedded in [('collection', collection_path, saved['collection']),
                                           ('aggregate', aggregate_path, saved['aggregate'])]:
                if not path.exists() or json.loads(path.read_text()) != embedded:
                    raise ValueError(f'Completed DAgger {label} artifact differs')
                if saved.get(label+'_sha256') is not None and digest(path) != saved[label+'_sha256']:
                    raise ValueError(f'Completed DAgger {label} hash differs')
            all_shards.extend(g['shard'] for g in saved['collection']['games'])
            recorded = {str(Path(v['path']).resolve()): v['sha256']
                        for v in saved['aggregate']['episodes'].values()}
            actual = {str(Path(path).resolve()): digest(path) for path in all_shards}
            if actual != recorded:
                raise ValueError('Completed DAgger aggregate input shards differ')
            for game_summary in saved['collection']['games']:
                if digest(game_summary['shard']) != game_summary['sha256']:
                    raise ValueError('Completed DAgger collection shard hash differs')
            next_checkpoint = saved['output_checkpoint']
            expected_output = saved.get('output_checkpoint_sha256')
            # Earlier completed traces recorded the same bytes in the following
            # round's input or final restored-gameplay receipt. Never infer an
            # absent expected hash from the file being checked.
            if expected_output is None and round_index < len(saved_rounds):
                expected_output = saved_rounds[round_index]['input_checkpoint_sha256']
            if expected_output is None and round_index == len(saved_rounds):
                expected_output = (saved_trace.get('restored_gameplay') or {}).get('checkpoint_sha256')
            if expected_output is None or digest(next_checkpoint) != expected_output:
                raise ValueError('Completed DAgger output checkpoint hash missing or changed')
            trace.append(saved)
            checkpoint = next_checkpoint
            continue

        remaining = None if max_total_seconds is None else max_total_seconds - (time.monotonic() - start)
        if remaining is not None and remaining <= 0:
            break
        round_out = out / f'round-{round_index}'
        # Reserve an equal share for every unexecuted integration round.
        round_budget = None if remaining is None else remaining / (3 - round_index)
        midpoint = max(1, len(boards) // 2)
        round_boards = boards[:midpoint] if round_index == 1 else (boards[midpoint:] or boards)
        collection = collect(round_boards, round_out, games=games_per_round, master_seed=master_seed,
                             stage=f'dagger-{round_index}', mode='dagger', beta=beta,
                             policy_checkpoint=checkpoint, max_total_seconds=None if round_budget is None else max(0,round_budget-min(fit_reserve_seconds,round_budget*.1)), **kwargs)
        all_shards.extend(g['shard'] for g in collection['games'])
        rows, manifest = aggregate(all_shards, round_out / 'aggregate.json', compact_for_fit=True)
        train_rows = [r for r in rows if r.get('split', 'train') == 'train']
        metrics = fit_smoke(train_rows, round_out / 'fit', updates=fit_updates,
                            batch_size=fit_batch_size, lr=fit_lr,
                            seed=stable_seed(master_seed, 'dagger-fit', round_index),
                            refit_checkpoint=checkpoint)
        next_checkpoint = str(round_out / 'fit' / 'checkpoint.pt')
        if not Path(next_checkpoint).exists():
            next_checkpoint = metrics.get('checkpoint', next_checkpoint)
        trace.append(dict(round=round_index, beta=beta, input_checkpoint=str(checkpoint),
                          input_checkpoint_sha256=digest(checkpoint), collection=collection,
                          aggregate=manifest, fit_rows=len(train_rows),
                          excluded_heldout_rows=len(rows) - len(train_rows),
                          fit=metrics, output_checkpoint=next_checkpoint,
                          output_checkpoint_sha256=digest(next_checkpoint),
                          collection_sha256=digest(round_out / f'dagger-{round_index}-collection.json'),
                          aggregate_sha256=digest(round_out / 'aggregate.json')))
        checkpoint = next_checkpoint
        atomic_json(out / 'dagger-trace.json', dict(rounds=trace, last_checkpoint=checkpoint))
    verification = saved_trace.get('restored_gameplay') if len(trace) == 2 and len(saved_rounds) == 2 else None
    if verification is not None and verification.get('checkpoint_sha256') != digest(checkpoint):
        raise ValueError('Final restored gameplay checkpoint hash differs')
    if verification is None and len(trace) == 2:
        verification = restored_gameplay_check(boards[0], checkpoint, master_seed)
    result = dict(rounds=trace, last_checkpoint=checkpoint, restored_gameplay=verification)
    atomic_json(out / 'dagger-trace.json', result)
    return result


def restored_gameplay_check(board, checkpoint, master_seed=20261116, actions=8):
    """Bounded legal execution check of the final immutable refit, no new labels."""
    model = load_policy(checkpoint)
    seed = stable_seed(master_seed, 'final-restored-gameplay')
    game = make_game(board, seed)
    rng = random.Random(stable_seed(master_seed, 'final-restored-policy'))
    executed = []
    for _ in range(actions):
        if game.winning_color() is not None:
            break
        actor = game.state.current_color()
        legal = legal_actions(game)
        selected = policy_action(model, encode(game, actor), sorted(legal), rng)
        game.execute(legal[selected])
        executed.append(selected)
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                episode_seed=seed, executed=executed, legal=True, verification_only=True,
                terminal=game.winning_color() is not None)
