"""Bounded public-history diagnostic; no new features or teacher labels."""
import gzip,json,time
from collections import Counter
from pathlib import Path
import numpy as np
from catanatron.models.enums import ActionType,DEVELOPMENT_CARDS
from catanatron.state_functions import player_key
from .data import lines,save
from rl_research.bc_dagger_stage1 import core,teacher

def diagnose(dataset,out,games=12):
    start=time.monotonic();root=Path(dataset);jobs=list(lines(root/'collection-manifest.jsonl'));boards={b['id']:b for b in json.loads((root/'boards.json').read_text())['boards']};counts=Counter();caps_hist=Counter();age_hist=Counter();examples=[]
    chosen=sorted(jobs,key=lambda r:core.stable_seed(17,'public-history-diagnostic',r['job']['episode_id']))[:games]
    for receipt in chosen:
        job=receipt['job'];raw=json.load(gzip.open(root/receipt['shard'],'rt'));game=core.make_game(boards[job['board_id']],job['episode_seed']);buys=Counter();new=Counter()
        for ri,row in enumerate(raw['rows']):
            actor=game.state.current_color();opp=next(c for c in game.state.colors if c!=actor);key=player_key(game.state,opp)
            if not np.array_equal(core.encode(game,actor),np.asarray(row['x'],np.float32)):raise AssertionError('diagnostic replay encoder mismatch')
            mapping=core.legal_actions(game)
            if set(mapping)!=set(row['legal_ids']):raise AssertionError('diagnostic replay legality')
            if len(mapping)>1:
                caps=teacher.public_development_vp_caps(game);vp=game.state.player_state[key+'_VICTORY_POINTS'];held=buys[opp]-sum(game.state.player_state[key+'_PLAYED_'+d] for d in DEVELOPMENT_CARDS);current_bound=min(5,held,9-vp);history_bound=min(held,caps[opp]);counts['choice_states']+=1;counts['opponent_holds_development']+=int(held>0);counts['opponent_new_purchase_slots_positive']+=int(new[opp]>0);counts['historical_bound_stricter_than_current_vp_and_holdings']+=int(history_bound<current_bound);caps_hist[str(history_bound)]+=1;age_hist[str(new[opp])]+=1
                if history_bound<current_bound and len(examples)<10:examples.append(dict(episode_id=job['episode_id'],event=ri,current_bound=current_bound,historical_bound=history_bound,public_vp=vp,public_held_cards=held))
            a=mapping[row['executed']]
            if a.action_type==ActionType.BUY_DEVELOPMENT_CARD:buys[actor]+=1;new[actor]+=1
            elif a.action_type==ActionType.END_TURN:new[actor]=0
            game.execute(a);counts['replayed_actions']+=1
        if getattr(game.winning_color(),'value',None)!=raw['summary']['winner']:raise AssertionError('diagnostic terminal mismatch')
    result=dict(games=games,counts=dict(counts),hidden_vp_cap_histogram=dict(caps_hist),opponent_new_purchase_slots_histogram=dict(age_hist),examples=examples,seconds=time.monotonic()-start,encoder_changed=False,interpretation='Teacher uses public purchase timing and historical nonterminal VP constraints absent as explicit 884 features. Frequencies describe exposure in a bounded replay sample; no observation-equivalence collision or causal accuracy ceiling has been established.')
    save(out,result);return result
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--out',required=True);p.add_argument('--games',type=int,default=12);a=p.parse_args();print(json.dumps(diagnose(**vars(a))))
