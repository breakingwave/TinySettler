"""Compare replay-verified Qwen games with the two archived opponents on the same fixtures."""
from collections import Counter
import csv
import json
from . import qwen3_eval_games as game

def summarize(arm, row, path):
    archive=game.duel.read(path)
    p='qwen' if arm in ('tuned','stock') else arm
    assert archive['identity']['board_sha256']==row['board_sha256']
    assert archive['identity'][p+'_seat']==int(row['seat'])-1
    assert archive['winner'] in (p,'actor')
    data=Counter()
    data['wins']=int(archive['winner']==p)
    data['losses']=1-data['wins']
    data['points']=archive[p+'_points']
    data['opponent_points']=archive['opponent_points']
    if arm=='kimi':
        receipts={r['id']:r for r in (game.duel.read(f) for f in (path.parent/'responses').glob('*.json'))}
    for move in archive['moves']:
        if move['source']!=p:continue
        data['decisions']+=1
        assert move['move'] in move['menu']
        if p=='evaluator':
            data['rollout_decisions']+=int('scores' in move)
            continue
        calls=move['planning']
        data['tool_decisions']+=bool(calls)
        data['calls']+=len(calls)
        for call in calls:
            data['calls_'+call['tool']]+=1
            data['tool_errors']+=('error' in call['result'])
        if arm=='kimi':
            kinds=[]
            for rid in move['response_ids']:
                r=receipts[rid]
                if r['status']!='completed':
                    data['provider_failures']+=1
                    continue
                if any(x['type']=='function_call' for x in r['output']):kinds.append('calls')
                else:
                    text=''.join(t['text'] for x in r['output'] if x['type']=='message' for t in x['content'] if t['type']=='output_text')
                    kinds.append(game.parse_answer(text,len(move['menu']))[0])
            assert kinds[-1]=='action'
        else:
            kinds=[r['kind'] for r in move['rounds']]
            assert kinds[-1]=='action'
            data['fourth_round_decisions']+=len(kinds)==4
        data['assistant_replies']+=len(kinds)
        for kind in kinds:
            if kind.startswith('invalid'):data[kind]+=1
        data['decisions_with_invalid_reply']+=any(k.startswith('invalid') for k in kinds)
    return dict(data)

def run(archived_only=False, tuned_only=False):
    rows=game.fixtures()
    totals={}; table=[]
    arms=['kimi','evaluator'] if archived_only else (['tuned','kimi','evaluator'] if tuned_only else ['stock','tuned','kimi','evaluator'])
    for r in rows:
        for arm in arms:
            seed,b,s=int(r['panel_seed']),int(r['board']),int(r['seat'])
            name=f'board-{b}-actor-qwen-seat-{s-1}'
            if arm in ('stock','tuned'):
                directory=game.OUT/arm/str(seed)/name
                assert (directory/'verified.json').is_file()
                path=directory/(name+'.json')
            else:path=game.duel.ROOT/r[arm+'_game']
            one=summarize(arm,r,path)
            table.append(dict(panel=seed,board=b,seat=s,arm=arm,**one))
            total=totals.setdefault(arm,Counter());total.update(one)
            total['seat'+str(s)+'_wins']+=one['wins']
    print(json.dumps(totals,indent=2))
    if not archived_only:
        game.duel.save(game.OUT/'summary.json',totals)
        with (game.OUT/'per-game.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in table for k in r)))
            w.writeheader();w.writerows(table)
if __name__=='__main__':
    import sys
    run('--archives-only' in sys.argv, '--tuned-only' in sys.argv)
