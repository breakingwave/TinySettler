"""Replay second-seat test games and pair terminal PPO continuations at actual disagreements."""
import csv
import hashlib
import json
import os
import pickle
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rl_research.astra_duel import paired_continuations as paired, evaluator_panel as evaluator
from rl_research.astra_duel.kimi_paired_continuations import category, write_csv
from . import qwen3_eval_games as games

duel = games.duel
OUT = games.OUT / "second-seat-paired"
REPS = 512


def key_of(m):
    state=m.state
    raw=b''.join(state[k].tobytes() for k in state.dtype.names)
    return hashlib.sha256(raw+pickle.dumps((m.dice.getstate(),m.theft.getstate()),protocol=4)).hexdigest()


def run_fixture(row):
    duel.torch.set_num_threads(1)
    seed,b,seat=int(row['panel_seed']),int(row['board']),int(row['seat'])-1
    assert seat==1
    folder=OUT/f'{seed}-{b}'
    folder.mkdir(parents=True,exist_ok=True)
    manifest=evaluator.panel_manifest(seed)
    models,boards,entries=duel.actor_and_boards(seed,len(manifest['boards']))
    board,engine=boards[b-1],duel.Backend("cpu")
    assert entries==manifest['boards'] and board.sha==row['board_sha256']
    labels=board.labels[duel.core.COLORS[0]]
    name=f'board-{b}-actor-qwen-seat-{seat}'
    paths={'qwen':games.OUT/'tuned'/str(seed)/name/(name+'.json'),
           'kimi':duel.ROOT/row['kimi_game'],'evaluator':duel.ROOT/row['evaluator_game']}
    states={}; observed={}; rows=[]; jobs={}; trajectory=[]
    for player,path in paths.items():
        record=duel.read(path)
        assert record['identity']['checkpoint_sha256']==duel.ACTOR_SHA and record['identity']['initial_settlements']=='ppo'
        settings={k:v for k,v in record['identity'].items() if k not in ('board_id','episode_seed','board_sha256','opponent',player+'_seat')}
        m=duel.Match(board,engine,seat,"actor",player=player,player_settings=settings)
        observed[player]={}
        for i,r in enumerate(record['moves']):
            legal=m.legal();move=r['move'];source=r['source'];menu=list(legal)
            assert duel.decision_source(m,legal)==source and move in menu
            if int(m.state['actor'])==seat:
                trajectory.append(dict(player=player,turn=r['turn'],event=i+1,source=source,move=labels[move],points=m.scores()[seat],opponent=m.scores()[1-seat]))
            if source==player:
                assert menu==r['menu']
                key=key_of(m)
                if key not in states:
                    states[key]=(m.state.copy(),m.dice.getstate(),m.theft.getstate())
                ranked=games.tools.trade_or_build_menu(menu)
                if player=='evaluator':
                    alternative=move
                elif ranked:
                    table=next((c['result']['all_legal_action_rollouts'] for c in r['planning'] if 'all_legal_action_rollouts' in c['result']),None)
                    values=evaluator.scores(m,models[0],legal,table)
                    alternative=evaluator.pick(menu,values)
                else:
                    alternative=m.opponent(models,legal)[0]
                assert key not in observed[player]
                observed[player][key]=(move,alternative,ranked,i,r['turn'])
            detail={k:v for k,v in r.items() if k not in ('menu','source','turn','seat','move','chance')}
            assert m.play(move,source,legal,detail)==r
        assert m.record()==record
    def compare(left,right,key,move,other,ranked,i,turn):
        meta=dict(panel=seed,board=b,seat=seat+1,comparison=f'{left}-vs-{right}',event=i+1,turn=turn,
                  position=key,move=labels[move],alternative=labels[other],same=(move==other))
        meta['category']=category(dict(rule='rollout' if ranked else 'ppo',kimi=labels[move],evaluator=labels[other]))
        rows.append(meta)
        if move==other:return
        low,high=sorted([move,other])
        pair=(key,low,high)
        if pair not in jobs:
            root_meta=dict(board=b,seat=seat,row=key,action=low,actor=high)
            jobs[pair]=((root_meta,board.native,*states[key]),[])
        jobs[pair][1].append((meta,move==low))
    for left in ('qwen','kimi'):
        for key,(move,alternative,ranked,i,turn) in observed[left].items():
            compare(left,'evaluator-policy',key,move,alternative,ranked,i,turn)
            if key in observed['evaluator']:
                assert observed['evaluator'][key][0]==alternative
            if left=='qwen' and key in observed['kimi']:
                other=observed['kimi'][key][0]
                compare(left,'kimi-shared',key,move,other,ranked,i,turn)
    print(seed,b,'roots',len(jobs),'comparisons',len(rows),flush=True)
    write_csv(folder/'trajectory.csv',trajectory)
    roots=[j[0] for j in jobs.values()]
    parallels=list(jobs.values())
    desc=[[k,a,h] for k,a,h in jobs]
    if (folder/'roots.json').exists():assert duel.read(folder/'roots.json')==desc
    else:duel.save(folder/'roots.json',desc)
    for start in [-1,*range(0,REPS,32)]:
        path=folder/f'reps-{start}.json'
        if path.exists():continue
        reps=[-1] if start==-1 else range(start,start+32)
        todo=[(r,k) for r in roots for k in reps]
        outcomes=[]
        for j in range(0,len(todo),192):
            outcomes.extend(paired.play(todo[j:j+192],engine,models[0],seed_namespace=f'qwen-heldout-paired-v1/{seed}'))
        duel.save(path,outcomes)
        if start in (-1,224,480): print(seed,b,'rep block',start,flush=True)
    original=duel.read(folder/'reps--1.json')
    counters=[Counter() for _ in roots]
    for start in range(0,REPS,32):
        data=duel.read(folder/f'reps-{start}.json')
        assert len(data)==len(roots)*32
        for i,result in enumerate(data):counters[i//32][tuple(result)]+=1
    for idx,((_,links),c) in enumerate(zip(parallels,counters)):
        assert sum(c.values())==REPS
        for meta,forward in links:
            a,l=(1,0) if forward else (0,1)
            x,y=original[idx][a^1],original[idx][l^1]
            meta.update(only_move=c[a,l],only_alt=c[l,a],both_win=c[1,1],both_lose=c[0,0],
                        move_wins=c[a,l]+c[1,1],alt_wins=c[l,a]+c[1,1],
                        delta_pp=100*(c[a,l]-c[l,a])/REPS,original_move_win=x,original_alt_win=y)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (folder/'comparisons.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)
    return rows

if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    fixtures=[r for r in games.fixtures() if r['seat']=='2']
    with ProcessPoolExecutor(max_workers=len(fixtures)) as pool:
        rows=[r for part in pool.map(run_fixture,fixtures) for r in part]
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/'comparisons.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)
    print('Finished',len(rows),'comparisons',flush=True)
