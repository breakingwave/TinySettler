from common import *
import gzip
import native as n
from native import b
import numpy as np
from rl_research.t4_backend.layout import R
from catanatron.models.actions import generate_playable_actions
from checks import result_code,terminal_fixture

def fixture(phase):
    for idx in range(160):
        with gzip.open(ARCH/"records"/f"{idx:04d}.json.gz","rt") as f:r=json.load(f)["root"]
        if phase!="forced" and r["phase"]!=phase:continue
        game=b.core.make_game(b.LAYOUTS[r["board"]],r["episode_seed"])
        board=b.board_array(game);batch=b.Batch(n.base,[board],[b.state_array(game)])
        for a,k in r["prefix"]:
            if phase=="forced" and len(game.playable_actions)==1:return game,board,batch.snapshot()[0].copy()
            actual=game.execute(b.core.legal_actions(game)[a])
            assert result_code(a,actual.result)==k
            batch.step([a],[k])
        if phase!="forced" and 2<=len(game.playable_actions)<=4:return game,board,batch.snapshot()[0].copy()
    raise RuntimeError(phase)

def verify(game,board,s,d,label):
    n.depth=d;p=int(s["actor"]);color=game.state.colors[p];opts=sorted(b.core.legal_actions(game))
    public=b.public_state(s,p);safe=b.Batch(n.base,[board],[public])
    assert np.array_equal(safe.masks()[0].nonzero()[0],opts)
    assert np.array_equal(b.core.encode(game,color),safe.obs([0],[p])[0])
    key=seed("pilot","python-fixture",label)
    t=time.perf_counter();v=n.scores([board],[s],[opts],[key])[0];wall=time.perf_counter()-t
    py=b.teacher.score(game,key,deadline_seconds=90,depth=d)
    assert py["complete"],(label,d,"timeout")
    ref=dict(zip(py["ids"],py["scores"]));ref=np.array([ref[a] for a in opts])
    diff=float(abs(ref-v).max());best=[a for a,x in zip(opts,v) if x==v.max()]
    assert np.array_equal(v,ref) and best==sorted(py["best"]) and min(best)==py["selected"],(d,label,diff,v,ref,best,py["best"])
    for w in b.sample(public,key,False)[0]:
        assert b.pack(b.public_state(w,p))==b.pack(public)
    return dict(label=label,depth=d,seat=p,legal=len(opts),best=best,max_error=diff,python_seconds=py["elapsed"],native_seconds=wall,nodes=py["expansions"])

def accounting():
    game=b.core.make_game(b.LAYOUTS[0],seed("pilot","production-fixture"));board=b.board_array(game);initial=b.state_array(game)
    tile=next(t for t in range(19) if board["res"][t]>=0)
    nodes=[i for i in range(54) if int(board["around"][tile])>>i&1]
    res=int(board["res"][tile]);total=int(board["number"][tile])
    initial["building"].fill(0);initial["building"][nodes[0]]=1;initial["building"][nodes[3]]=4;initial["prompt"]=2
    for scenario in ["normal","short","robber"]:
        s=initial.copy();s["robber"]=tile if scenario=="robber" else next(i for i in range(19) if board["res"][i]<0)
        if scenario=="short":s["bank"][res]=2
        outcomes=np.arange(2,13);batch=b.Batch(n.base,[board]*11,[s]*11)
        out=n.payout(batch,outcomes);before=batch.snapshot()["hand"].copy();batch.step([331]*11,outcomes)
        assert np.array_equal(batch.snapshot()["hand"].astype(int)-before,out[:,1])
        assert (out[5,1]==0).all() and np.allclose(np.average(out[:,1]-out[:,0],axis=0,weights=6-abs(7-outcomes)),0,atol=1e-14)
        if scenario=="normal":assert out[total-2,1,0,res]>=1 and out[total-2,1,1,res]>=2
        elif scenario=="short":assert not out[total-2,1,:,res].any()
        else:assert out[total-2,1,0,res]==0 and out[total-2,1,1,res]==0
        delta=out[:,1].sum(2)-out[:,0].sum(2)
        assert np.array_equal(delta[:,1]-delta[:,0],-(delta[:,0]-delta[:,1]))
    return ["two seats on same roll","city and settlement","robber","bank shortage","seven","engine hand deltas across eleven totals","conditional mean zero","seat sign reversal"]

def main():
    n.initialize();rows=[]
    for phase in ["early","opening","late","forced"]:
        game,board,state=fixture(phase)
        for d in (2,3):rows.append(verify(game,board,state,d,phase))
    for mult in [False,True]:
        game,board,s=fixture("early");p=int(s["actor"]);st=game.state
        st.current_prompt=b.core.ActionPrompt.DISCARD;st.is_discarding=True;st.discard_counts[p]=6
        for j,r in enumerate(R):
            count=(8 if mult else 12) if j==0 else (4 if mult and j==1 else 0)
            name=f"P{p}_{r}_IN_HAND";st.resource_freqdeck[j]+=st.player_state[name]-count;st.player_state[name]=count
        game.playable_actions=generate_playable_actions(st)
        state=b.state_array(game)
        for k in ["buys","newcards","cap"]:state[k]=s[k]
        rows.append(verify(game,board,state,5,"multi-discard" if mult else "forced-discard"))
    payout=accounting()
    with gzip.open(ARCH/"seed-plan.jsonl.gz","rt") as f:job=json.loads(next(f))
    with gzip.open(ARCH/"records/0000.json.gz","rt") as f:root=json.load(f)["root"]
    n.depth=2;terminal_fixture(job,{"root":root})
    atomic(OUT/"receipts"/"correctness.json",dict(parity=rows,payout=payout,terminal_perspective="both seats, exact win/loss",hidden_world_invariance=True))
    print("parity and production passed",flush=True)
if __name__=="__main__":main()
