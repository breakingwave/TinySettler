"""Replay and certify existing v2 BC labels against the v3 public-history belief.

This command creates no new games for collection. It deterministically replays
recorded actions and reconstructs both beliefs at every labeled root before
rescoring any vectors. Migration requires exact semantic-ID keyed full-vector parity at every
complete query (--verify-score-stride 1). Original artifacts remain immutable.
Executed v2 source bytes are absent; raw v2 score vectors provide the reference.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import pickle
import resource
import time
from unittest.mock import patch

import numpy as np
from catanatron.models.enums import ActionType, DEVELOPMENT_CARDS
from catanatron.state_functions import player_key
from . import teacher
from .core import CONTRACT, encode, legal_actions, make_game
from .collection import atomic_json, append_json, read_episode, digest, aggregate, color_name


def world_physical(world):
    """Include private eligibility and RNG, which the older world ID omits."""
    return pickle.dumps((world.state.player_state, world.state.development_listdeck,
                         world.random.getstate(), world.state.random.getstate(),
                         world.playable_actions))


def semantic_vectors_equal(actual, reference):
    """Exact full vectors keyed by semantic IDs; upstream action order is unstable."""
    def keyed(result):
        ids, scores = result['ids'], result['scores']
        if len(ids) != len(scores) or len(set(ids)) != len(ids):
            raise ValueError('Duplicate IDs or malformed root score vector')
        return dict(zip(ids, scores))
    return (actual['complete'] and keyed(actual) == keyed(reference)
            and set(actual['best']) == set(reference['best'])
            and actual['selected'] == reference['selected'])


def audit(dataset, boards_path, out, *, migrate_out=None, verify_score_stride=0,
          expected_games=None, provenance_path=None, max_seconds=1800):
    dataset, out = Path(dataset), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    def check_budget():
        if max_seconds is not None and time.monotonic() - start >= max_seconds:
            raise TimeoutError('Audit total wall deadline exceeded')
    cpu_start = resource.getrusage(resource.RUSAGE_SELF)
    boards_path = Path(boards_path)
    boards = {b['id']: b for b in json.loads(boards_path.read_text())['boards']}
    shards = sorted((dataset/'episodes').glob('*.json.gz'))
    calls_path = dataset/'teacher-calls.jsonl'
    games_path = dataset/'games.jsonl'
    provenance_path = Path(provenance_path or dataset.parent/'provenance.json')
    original_hashes = {str(p): digest(p) for p in [boards_path, calls_path, games_path, provenance_path, *shards] if p.exists()}
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else None
    calls = [json.loads(line) for line in calls_path.read_text().splitlines() if line.strip()]
    by_event = {}
    for call in calls:
        if not call.get('fallback'):
            by_event.setdefault(call['event_id'], []).append(call)
    failures, events_checked, roots_checked = [], set(), set()
    raw_teacher_hashes = set()
    counts = dict(episodes=0, actions=0, complete_roots=0, score_vectors=0,
                  cap_comparisons=0, world_pairs=0)
    if expected_games is not None and len(shards) != expected_games:
        failures.append(dict(kind='episode_count', actual=len(shards), expected=expected_games))
    root_audit_path = out/'roots.jsonl'
    if root_audit_path.exists():
        raise ValueError('Choose a new audit output; existing root evidence must remain immutable')
    for shard in shards:
        episode = read_episode(shard)
        summary = episode['summary']
        game = make_game(boards[summary['board_id']], summary['episode_seed'])
        caps = {c: 0 for c in game.state.colors}
        episode_bad = False
        try:
            for row in episode['rows']:
                check_budget()
                eid = row['event_id']
                if eid in events_checked:
                    raise ValueError('Duplicate event across shards')
                events_checked.add(eid)
                actor = game.state.current_color()
                legal = legal_actions(game)
                if color_name(actor) != row['actor'] or sorted(legal) != sorted(row['legal_ids']):
                    raise ValueError(f'Actor/legal mismatch at {eid}')
                if not np.array_equal(encode(game, actor), np.asarray(row['x'], dtype=np.float32)):
                    raise ValueError(f'Encoded observation mismatch at {eid}')
                if row.get('teacher_complete'):
                    matching = by_event.get(eid, [])
                    if len(matching) != 1:
                        raise ValueError(f'Expected exactly one logged teacher query at {eid}, got {len(matching)}')
                    call = matching[0]
                    if not call['complete'] or call['scores'] != row['scores'] or call['best'] != row['best'] or call['selected'] != row['teacher_selected']:
                        raise ValueError(f'Teacher row/log mismatch at {eid}')
                    if call['teacher_hash'] != row['teacher_hash']:
                        raise ValueError(f'Teacher hash mismatch at {eid}')
                    if row['target'] is not None:
                        expected_target = [1/len(call['best']) if i in call['best'] else 0.0 for i in range(332)]
                        if row['target'] != expected_target:
                            raise ValueError(f'Tie target disagrees with complete scores at {eid}')
                    raw_teacher_hashes.add(call['teacher_hash'])
                    seed = call['planning_seed']
                    # Reconstruct v2 exactly by disabling only the new historical
                    # VP cap. Its preexisting current-terminal rejection remains.
                    with patch.object(teacher, 'public_development_vp_caps', lambda g, check=lambda:None: {c:5 for c in g.state.colors}):
                        old_worlds = list(teacher.sample_worlds(game, actor, seed, check=check_budget))
                    old_ids = [i for _, i in old_worlds]
                    if old_ids != call['world_ids']:
                        raise ValueError(f'Reconstructed v2 world IDs mismatch at {eid}')
                    replay_caps = teacher.public_development_vp_caps(game, check_budget)
                    counts['cap_comparisons'] += 1
                    if replay_caps != caps:
                        raise ValueError(f'Public replay caps disagree with online caps at {eid}')
                    new_worlds = list(teacher.sample_worlds(game, actor, seed, check=check_budget))
                    new_ids = [i for _, i in new_worlds]
                    if new_ids != old_ids:
                        raise ValueError(f'v3 changes logged v2 worlds at {eid}')
                    if any(world_physical(a) != world_physical(b) for (a,_),(b,_) in zip(old_worlds,new_worlds)):
                        raise ValueError(f'World physical/eligibility/RNG mismatch at {eid}')
                    # Constraint validation is independent of the v3 sampler test.
                    for world, _ in new_worlds:
                        for color in game.state.colors:
                            if color != actor:
                                hidden_vp = world.state.player_state[player_key(world.state,color)+'_VICTORY_POINT_IN_HAND']
                                if hidden_vp > caps[color]:
                                    raise ValueError(f'Historical hidden-VP cap violated at {eid}')
                    counts['world_pairs'] += len(new_worlds)
                    roots_checked.add(eid)
                    counts['complete_roots'] += 1
                    append_json(root_audit_path, dict(event_id=eid, planning_seed=seed,
                        worlds_identical=True, world_ids=new_ids, rescore_exact=False,
                        caps={color_name(c): v for c,v in caps.items()}))
                action = legal[row['executed']]
                game.execute(action)
                if action.action_type == ActionType.BUY_DEVELOPMENT_CARD:
                    caps[action.color] += 1
                # Independent online update from actual public points after each
                # action; retained hidden VPs cannot disappear after award loss.
                for color in game.state.colors:
                    public = game.state.player_state[player_key(game.state,color)+'_VICTORY_POINTS']
                    caps[color] = min(5, caps[color], game.vps_to_win - 1 - public)
                counts['actions'] += 1
            winner = game.winning_color()
            if (winner is not None) != summary['terminal'] or (winner is not None and color_name(winner) != summary['winner']):
                raise ValueError('Replayed terminal winner differs from recorded summary')
        except Exception as exc:
            episode_bad = True
            failures.append(dict(shard=str(shard), error=f'{type(exc).__name__}: {exc}'))
        counts['episodes'] += 1
        append_json(out/'episodes.jsonl', dict(shard=str(shard), passed=not episode_bad,
                    original_sha256=original_hashes[str(shard)]))
        atomic_json(out/'audit-progress.json', dict(phase='world_replay', counts=counts, failures=failures, seconds=time.monotonic()-start))
        if episode_bad:
            break  # Fail fast; never rescore or migrate a changed dataset.
    phase1_seconds = time.monotonic() - start
    phase2_start = time.monotonic()
    if not failures and verify_score_stride > 0:
        ordinal = 0
        for shard in shards:
            episode = read_episode(shard)
            summary = episode['summary']
            game = make_game(boards[summary['board_id']], summary['episode_seed'])
            try:
                for row in episode['rows']:
                    check_budget()
                    if row.get('teacher_complete'):
                        call = by_event[row['event_id']][0]
                        if ordinal % verify_score_stride == 0:
                            remaining = 120 if max_seconds is None else min(120, max_seconds - (time.monotonic()-start))
                            actual = teacher.score(game, call['planning_seed'], deadline_seconds=remaining, depth=call.get('depth',2))
                            exact = semantic_vectors_equal(actual, call)
                            append_json(out/'score-vectors.jsonl', dict(event_id=row['event_id'], exact=exact, complete=actual['complete'], elapsed=actual['elapsed'], expansions=actual['expansions']))
                            if not exact:
                                raise ValueError(f"Rescored float64 vector/ties/selected mismatch at {row['event_id']}")
                            counts['score_vectors'] += 1
                        ordinal += 1
                    game.execute(legal_actions(game)[row['executed']])
            except Exception as exc:
                failures.append(dict(shard=str(shard), phase='score_vectors', error=f'{type(exc).__name__}: {exc}'))
                break
            atomic_json(out/'audit-progress.json', dict(phase='score_vectors', counts=counts, failures=failures, seconds=time.monotonic()-start))
    phase2_seconds = time.monotonic()-phase2_start
    if len(raw_teacher_hashes) != 1:
        failures.append(dict(kind='teacher_hashes', actual=sorted(raw_teacher_hashes)))
    orphan = [c['event_id'] for c in calls if c.get('complete') and not c.get('fallback') and c['event_id'] not in roots_checked]
    if orphan:
        failures.append(dict(kind='uncertified_complete_calls', event_ids=orphan))
    for path, sha in original_hashes.items():
        if digest(path) != sha:
            failures.append(dict(kind='source_changed_during_audit', path=path))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    receipt = dict(passed=not failures, failures=failures, counts=counts,
        dataset=str(dataset.resolve()), boards=str(boards_path.resolve()),
        source_hashes=original_hashes, original_provenance=provenance,
        original_teacher_hashes=sorted(raw_teacher_hashes),
        current_teacher_hash=teacher.TEACHER_HASH, current_teacher_config=teacher.CONFIG,
        audit_source_sha256=digest(__file__), seconds=time.monotonic()-start,
        phase1_world_replay_seconds=phase1_seconds, phase2_vector_rescore_seconds=phase2_seconds,
        score_equivalence_certified=not failures and counts['complete_roots'] > 0 and counts['score_vectors'] == counts['complete_roots'],
        cpu_seconds=usage.ru_utime+usage.ru_stime-cpu_start.ru_utime-cpu_start.ru_stime,
        method='Phase1 replays every recorded action and encoded actor view, reconstructs v2 using v3 sampler with historical cap disabled, compares every logged complete-root world ID and full reconstructed world physical state with v3, and checks independent online history caps. Only after zero phase1 failures does phase2 perform exact semantic-ID keyed float64 score-vector/tie-set/selection rechecks at the configured stride; migration requires stride1 full coverage.',
        qualification='Executed v2 source bytes unavailable; reconstructed-v2 world check is disclosed as reconstruction. Migration requires full semantic-ID keyed v3 score-vector, exact tie-set and selected-action parity against every raw complete v2 query, so score equivalence does not rely on unavailable v2 source bytes. Original provenance source hashes retained verbatim.',
        score_verification_stride=verify_score_stride)
    receipt_path = out/'receipt.json'
    atomic_json(receipt_path, receipt)
    atomic_json(out/'audit-progress.json', dict(phase='finished', counts=counts, failures=failures, seconds=receipt['seconds'], passed=receipt['passed']))
    if migrate_out is not None:
        if failures or not receipt['score_equivalence_certified']:
            raise RuntimeError('Audit failed or full-vector certification incomplete; migration prohibited; see receipt.json')
        migrate(dataset, Path(migrate_out), shards, calls, receipt_path)
    return receipt


def migrate(dataset, destination, shards, calls, receipt_path):
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Migration destination must be empty; original and migrated artifacts are immutable')
    destination.mkdir(parents=True, exist_ok=True)
    certificate = dict(path=str(receipt_path.resolve()), sha256=digest(receipt_path))
    summaries, paths = [], []
    for source in shards:
        ep = read_episode(source)
        origin = dict(path=str(source.resolve()), sha256=digest(source))
        hashes = {r['teacher_hash'] for r in ep['rows'] if r.get('teacher_hash')}
        ep.update(contract=CONTRACT, teacher_hash=teacher.TEACHER_HASH,
                  original_teacher_hashes=sorted(hashes), original_artifact=origin,
                  certification=certificate)
        for row in ep['rows']:
            if row.get('teacher_hash'):
                row['original_teacher_hash'] = row['teacher_hash']
                row['teacher_hash'] = teacher.TEACHER_HASH
        ep['summary']['certified_migration'] = dict(original=origin, certification=certificate)
        target = destination/'episodes'/source.name
        atomic_json(target, ep)
        paths.append(target)
        summaries.append(dict(ep['summary'], shard=str(target), sha256=digest(target), reused=True))
    for call in calls:
        updated = copy.deepcopy(call)
        updated['original_teacher_hash'] = updated['teacher_hash']
        updated['teacher_hash'] = teacher.TEACHER_HASH
        updated['original_call_sha256'] = hashlib.sha256(json.dumps(call,sort_keys=True).encode()).hexdigest()
        updated['certification'] = certificate
        append_json(destination/'teacher-calls.jsonl', updated)
    by_episode = {s['episode_id']:s for s in summaries}
    for line in (dataset/'games.jsonl').read_text().splitlines():
        record = json.loads(line)
        if record.get('event') == 'finished' and record['episode_id'] in by_episode:
            record.update(by_episode[record['episode_id']])
        record['certification'] = certificate
        append_json(destination/'games.jsonl', record)
    result = dict(stage='bc', scheduled_games=len(summaries), attempted_games=len(summaries),
        completed_games=sum(s['terminal'] for s in summaries), games=summaries,
        seconds=sum(s['seconds'] for s in summaries), reused_games=len(summaries),
        newly_executed_games=0, newly_executed_episode_seconds=0,
        certified_migration=certificate, collection_time_is_original_v2=True)
    atomic_json(destination/'bc-collection.json', result)
    aggregate(paths, destination/'manifest.json')
    atomic_json(destination/'migration.json', dict(certification=certificate,
                source=str(dataset.resolve()), destination=str(destination.resolve()),
                original_games=sum(s['terminal'] for s in summaries), new_games=0,
                migrated_shards={str(p):digest(p) for p in paths}))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--boards', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--migrate-out')
    parser.add_argument('--provenance')
    parser.add_argument('--verify-score-stride', type=int, default=0)
    parser.add_argument('--expected-games', type=int)
    parser.add_argument('--max-seconds', type=float, default=1800)
    args = parser.parse_args()
    result = audit(args.dataset, args.boards, args.out, migrate_out=args.migrate_out,
                   provenance_path=args.provenance, expected_games=args.expected_games,
                   verify_score_stride=args.verify_score_stride, max_seconds=args.max_seconds)
    print(json.dumps(dict(passed=result['passed'], counts=result['counts'], failures=result['failures'], seconds=result['seconds'])))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
