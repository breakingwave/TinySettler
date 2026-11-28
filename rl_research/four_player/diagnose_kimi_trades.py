"""Compare recorded Kimi choices to the original PPO policy from identical observed positions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import time
import torch
from . import llm_panel as panel, trade_game as game
from .trading import Action
from rl_research.procedural.protocol import read, atomic

ROLES = {"pass":"offer","offer":"offer","accept":"reply","decline":"reply","counter":"reply","confirm":"confirm","cancel":"confirm"}

def group(move):
    if move["action"]=="trade":
        return ROLES[move["kind"]]
    if all(game.l.ROBBER<=a<game.l.KNIGHT for a in move["menu"]):
        return "robber"
    if all(game.l.DISCARD<=a<game.l.END for a in move["menu"]):
        return "discard"
    return "board_before_turn_40" if move["turn"]<40 else "board_from_turn_40"

@torch.inference_mode()
def audit(job):
    out, file = job
    dataset = read(file)
    result = dataset["result"]
    manifest = read(out/"manifest.json")
    idx, seat = result["board"],result["seat"]-1
    match = panel.new_match(manifest,idx,seat,game.BOARD_NET,"kimi")
    control = read(out/"ppo"/file.name)
    assert control["moves"][:16]==dataset["moves"][:16]
    assert all(m["source"] in ("ppo","forced") for m in dataset["moves"][:16])
    roots = defaultdict(list)
    for event, move in enumerate(dataset["moves"]):
        if move["source"]=="kimi":
            roots[group(move)].append(event)
    # Uniform deterministic root per game and category, selected without consulting scores or outcomes.
    chosen = {min(events,key=lambda e:game.seed("matched-diagnosis",idx,seat,k,e)) for k,events in roots.items()}
    counts=Counter(); scores=[]
    def compare(current,menu,move):
        event=len(current.history)
        category=group(move)
        w=current.table.window
        if w:
            options,gains=w.menu(current.board,current.state)  # Original PPO menu, including its usual suggestions.
            other=options[current.table.trade_choice(options,gains)]
            teacher=Action(move["kind"],tuple(move["terms"]),move["partner"])
        else:
            teacher=move["action"]
            other=panel.automatic(current,menu)
        counts[category+":decisions"]+=1
        counts[category+":disagree"]+=int(teacher!=other)
        if event not in chosen:
            return
        row=dict(group=category,event=event,turn=move["turn"],agreed=teacher==other,
                 kimi=teacher,ppo=other,kimi_wins=0,ppo_wins=0,pairs=0)
        scores.append(row)
        if teacher==other:
            return
        for i in range(32):
            seed=game.seed("matched-diagnosis-future",idx,seat,event,i)
            for action,key in ((teacher,"kimi_wins"),(other,"ppo_wins")):
                branch=current.table.fork(seat,seed)
                if w:
                    branch.choose(action)
                else:
                    branch.apply_board(action)
                outcome=game.continue_game(branch,("heuristic",)*4)
                assert branch.trade_head is not None and outcome=="terminal"
                row[key]+=int(branch.winner()==seat)
            row["pairs"]+=1
    panel.replay(match,"kimi",dataset["moves"],on_decision=compare)
    assert match.finished() and int(match.table.winner())+1==result["winner"]
    assert len(scores)==len(roots)
    atomic(out/"diagnosis"/file.name,dict(board=idx,seat=seat+1,counts=dict(counts),scores=scores))
    return file.name

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--follow",action="store_true")
    args=parser.parse_args()
    out=args.run.resolve()
    (out/"diagnosis").mkdir(exist_ok=True)
    schedule=[out/"kimi"/f"board-{b['index']}-seat-{s+1}.json" for b in read(out/"manifest.json")["boards"] for s in b["seats"]]
    with ProcessPoolExecutor(args.workers,initializer=game.initialize) as pool:
        while True:
            remaining=[f for f in schedule if not (out/"diagnosis"/f.name).is_file()]
            if not remaining:break
            ready=[(out,f) for f in remaining if f.is_file() and read(f)["status"]=="complete"]
            for filename in pool.map(audit,ready):print(filename,flush=True)
            if not args.follow:break
            if not ready:time.sleep(45)
if __name__=="__main__":
    main()
