"""Deploy a frozen action critic on native simulator positions, with learner-view belief sampling."""
from common import *
import base64,random
import native as n
from sim import b,model_at,observed,qdepth
import numpy as np
import torch

def policy_for(selection,d):
    entry=selection if d in (2,3) else selection["depth5"]
    return model_at(entry["path"]),entry["margin"]

@torch.inference_mode()
def decision(board,public,learner,d,selection,candidates=None):
    model,margin=policy_for(selection,d)
    ranked,x,_=observed(board,public,learner)
    assert len(ranked)>1
    legal={int(a) for a in ranked};top=ranked[:4].tolist()
    requested=top if candidates is None else list(dict.fromkeys([int(a) for a in candidates]+[int(ranked[0])]))
    if any(a not in legal for a in requested):raise ValueError("Illegal candidate")
    Q=model(torch.from_numpy(x[None]),qdepth(model,d)).sigmoid()[0].numpy()
    greedy=int(ranked[0]);V=float(Q[greedy]);best=max(top,key=lambda a:Q[a])
    return dict(depth=d,head=qdepth(model,d),value=V,actor=greedy,recommendation=int(best if Q[best]-V>margin else greedy),
        moves=[dict(action=a,q=float(Q[a]),delta=float(Q[a])-V,in_actor_top_four=a in top) for a in requested])

@torch.inference_mode()
def position(board,state,learner,d,selection,draws=32,key=0):
    """Accept the simulator's adjudicated position; reveal only learner-view state to Q or opponent-view state to search."""
    if d not in (2,3,5):raise ValueError("Unsupported depth")
    n.depth=d
    win=int(b.winner_rows(np.array([state],b.STATE))[0])
    if win>=0:return dict(depth=d,value=float(win==learner),terminal=True)
    actor=int(state["actor"])
    red=state.copy();red["actor"]=learner;red=b.public_state(red,learner)
    if actor==learner and b.Batch(n.base,[board],[red]).masks()[0].sum()>1:
        return decision(board,b.pack(red),learner,d,selection)
    if draws<1:raise ValueError("draws must be positive")
    values=[]
    for rep in range(draws):
        root_seed=seed("transfer","score",key,d,rep)
        physical=b.sample(red,root_seed,False)[0][0];physical["actor"]=actor
        sim=b.Batch(n.base,[board],[physical]);rng=random.Random(b.step_seed(root_seed,1))
        for ply in range(20000):
            state=sim.snapshot()[0];w=int(b.winner_rows(sim.snapshot())[0]);p=int(state["actor"])
            if w>=0:
                values.append(float(w==learner));break
            opts=sim.masks()[0].nonzero()[0]
            if len(opts)>1 and p==learner:
                values.append(decision(board,b.pack(b.public_state(state,p)),p,d,selection)["value"]);break
            a=int(opts[0]) if len(opts)==1 else int(opts[np.argmax(n.scores([board],[state],[opts],[b.step_seed(root_seed,ply+2)])[0])])
            outcome=b.live_outcome(state,board,a,rng);sim.step([a],[outcome])
        else:raise RuntimeError("No terminal or learner decision within step limit")
    return dict(depth=d,value=float(np.mean(values)),samples=draws)

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=int,default=0);parser.add_argument("--depth",type=int,choices=[2,3,5],default=2);args=parser.parse_args()
    n.initialize();sel=json.loads((OUT/"selection.json").read_text())
    from storage import rows
    r=next(x for x in rows("finalroot",args.depth) if x["index"]==args.root)
    game=b.core.make_game(b.LAYOUTS[r["board"]],r["episode"]);board=b.board_array(game);public=base64.b64decode(r["public"])
    print(json.dumps(decision(board,public,r["seat"],args.depth,sel),indent=2))
if __name__=="__main__":main()
