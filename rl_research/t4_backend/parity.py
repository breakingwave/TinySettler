"""Replay the 5,521 certified root calls keyed by event and semantic action ID."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import numpy as np
from rl_research.bc_alpha_ppo import rollout
from rl_research.bc_dagger_stage1 import core, teacher
from .backend import Backend, Batch, sample
from .layout import board_array, state_array, D, R, STATE

DATA = Path('rl_research/results/bc-dagger-stage1-preflight-20261116T204000Z-v3')


def result_code(action, result):
    if action==331:
        return sum(result)
    if action==180:
        return D.index(result)
    if 247<=action<304 and result is not None:
        return R.index(result)
    return -1


def difference(actual, expected, label):
    if not np.array_equal(actual,expected):
        a, e = np.asarray(actual), np.asarray(expected)
        idx = tuple(np.argwhere(a!=e)[0]) if a.shape else ()
        raise AssertionError(f'{label}{idx}: {a[idx]} != {e[idx]}')


def run(args):
    if teacher.TEACHER_HASH!=rollout.TEACHER_SHA:
        raise ValueError("Pinned engine mismatch")
    b = Backend(args.device)
    boards = rollout.load_boards(DATA/'boards.json')
    calls = {c['event_id']:c for line in (DATA/'bc/teacher-calls.jsonl').open()
             if (c:=json.loads(line))['complete']}
    if len(calls)!=5521:
        raise ValueError("Expected 5521 original queries")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    seen = set()
    started = time.perf_counter()
    for path in sorted((DATA/'bc/episodes').glob('*.json.gz')):
        with gzip.open(path,'rt') as f:
            episode = json.load(f)
        meta = episode['summary']
        game = core.make_game(boards[meta['board_id']],meta['episode_seed'])
        board = board_array(game)
        batch = Batch(b,[board],[state_array(game)])
        history = []
        buys = [0,0]
        fresh = [0,0]
        caps = {c:0 for c in game.state.colors}
        for row in episode['rows']:
            event = row['event_id']
            id = row['executed']
            p = game.state.current_player_index
            before = batch.snapshot()[0].copy()
            try:
                mask = batch.masks()[0]
                ids = np.flatnonzero(mask)
                difference(ids,sorted(core.legal_actions(game)),'legal')
                difference(mask,row['mask'],'stored_mask')
                for seat in (0,1):
                    obs = b.download(batch.obs([0],[seat]))[0]
                    difference(obs,core.encode(game,game.state.colors[seat]),f'obs seat {seat}')
                    if seat==p:
                        difference(obs,np.asarray(row['x'],np.float32),'recorded_obs')
                if event in calls:
                    call = calls[event]
                    values, worlds = batch.score([0],[ids],[call['planning_seed']],True)
                    difference(worlds[0],call['world_ids'],'sampled_world_hashes')
                    # Hashes omit age flags. Compare the physical sampled states
                    # against the pinned sampler as well as the archived hashes.
                    sampled,_ = sample(before,call['planning_seed'],False)
                    refs = teacher.sample_worlds(game,game.state.current_color(),call['planning_seed'])
                    for native,(reference,_) in zip(sampled,refs,strict=True):
                        physical = state_array(reference)
                        for key in STATE.names:
                            if key not in ('buys','cap','newcards'):
                                difference(native[key],physical[key],'sample '+key)
                        counts['physical_worlds']+=1
                    expected = dict(zip(call['ids'],call['scores'],strict=True))
                    difference(ids,sorted(expected),'score IDs')
                    difference(values[0],[expected[j] for j in ids],'scores')
                    best = ids[values[0]==values[0].max()]
                    difference(best,sorted(call['best']),'ties')
                    difference(best.min(),call['selected'],'selection')
                    counts['roots']+=1
                    counts['worlds']+=2
                    seen.add(event)
                record = game.execute(core.legal_actions(game)[id])
                chance = result_code(id,record.result)
                batch.step([id],[chance])
                history.append([id,chance])
                ref, actual = state_array(game),batch.snapshot()[0]
                for key in STATE.names:
                    if key not in ('cap','buys','newcards'):
                        difference(actual[key],ref[key],key)
                if id==180:
                    buys[p]+=1
                    fresh[p]+=1
                if id==186:
                    fresh[p]=0
                difference(actual['buys'],buys,'public purchases')
                difference(actual['newcards'],fresh,'purchases since last END_TURN')
                winner = game.winning_color()
                if winner is None:
                    caps=teacher.advance_vp_caps(caps,
                        {c:game.state.player_state[f'P{j}_VICTORY_POINTS'] for j,c in enumerate(game.state.colors)},
                        game.state.colors[p] if id==180 else None)
                    difference(actual['cap'],[caps[c] for c in game.state.colors],'historical VP caps')
                else:
                    difference(winner.value, meta['winner'],'recorded winner')
                    difference(np.flatnonzero(batch.masks()[0]),sorted(core.legal_actions(game)),'terminal mask')
                    for seat,c in enumerate(game.state.colors):
                        difference(b.download(batch.obs([0],[seat]))[0],core.encode(game,c),'terminal observation')
                    counts['terminal_states']+=1
                wins = np.flatnonzero(actual['vp']+actual['dev'][:,4]>=10)
                difference(wins[-1] if len(wins) else -1,
                           game.state.colors.index(winner) if winner else -1,'winner')
                counts['actions']+=1
                counts['out_of_turn_discards']+=int(181<=id<186 and p!=before['turn'])
                counts['thefts']+=int(247<=id<304 and chance>=0)
                counts['road_award_changes']+=int(actual['award']!=before['award'])
                counts['dev_purchases']+=int(id==180)
                counts['dev_plays']+=int(304<=id<331)
            except Exception as exc:
                fixture = dict(board_id=meta['board_id'],episode_seed=meta['episode_seed'],
                               event=event, executed=id, history=history, error=str(exc),
                               source=str(path), call=calls.get(event), device=args.device)
                target = out/'first-divergence.json'
                if not target.exists():
                    target.write_text(json.dumps(fixture,indent=2)+'\n')
                raise RuntimeError(f'{event}: {exc}') from exc
            if args.limit and counts['roots']>=args.limit:
                break
        else:
            counts['episodes']+=1
        if args.limit and counts['roots']>=args.limit:
            break
    if not args.limit and (seen!=set(calls) or counts['actions']!=12794 or counts['episodes']!=60):
        raise AssertionError(counts)
    report=dict(device=args.device,counts=counts,seconds=time.perf_counter()-started,
                teacher_hash=teacher.TEACHER_HASH,passed=True)
    (out/'parity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],required=True)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
