"""Compare the two archived students on exact shared states and on their own trajectories."""
import argparse
import functools
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from rl_research.astra_duel import evaluator_panel, paired_continuations, run as duel
from . import heldout_300 as panel
from .heldout_300_report import board_for
from .qwen3_paired import key_of
from .qwen3_eval_games import tools

OUT = panel.OUT / "second-seat-paired"
DIRECT = 512
OVERRIDE = 64


@functools.lru_cache(maxsize=1)
def runtime():
    duel.torch.set_num_threads(1)
    models, _, _ = duel.actor_and_boards(board_count=1)
    return models,duel.Backend("cpu")


def group(phase,labels,ranked):
    verbs = {s.split()[0] for s in labels}
    if phase == "BUILD_INITIAL_ROAD":
        return "Opening road"
    if "play_knight_card" in verbs:
        return "Knight timing"
    if verbs == {"move_robber"}:
        return "Robber"
    if verbs == {"discard"}:
        return "Discard"
    return "Trade/build" if ranked else "Other"


def fixture(row, mode):
    seed,idx=int(row["panel_seed"]),int(row["board"])
    board=board_for(seed,idx)
    assert row["seat"]=="2" and board.sha==row["board_sha256"]
    models,engine=runtime()
    folder=OUT/f"{seed}-{idx}"
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/f"{mode}.json").exists():
        return
    labels=board.labels[duel.core.COLORS[0]]
    decisions={}
    states={}
    records={}
    for agent in ("qwen3","qwen35"):
        name=f"board-{idx}-actor-qwen-seat-1"
        game=duel.read(panel.OUT/agent/"tuned"/str(seed)/name/(name+".json"))
        identity=game["identity"]
        assert identity["checkpoint_sha256"]==duel.ACTOR_SHA and identity["board_sha256"]==board.sha
        assert identity["model"]==panel.STUDENTS[agent][0] and identity["initial_settlements"]=="ppo"
        settings={k:v for k,v in identity.items() if k not in {"board_id","episode_seed","board_sha256","opponent","qwen_seat"}}
        m=duel.Match(board,engine,1,"actor",player="qwen",player_settings=settings)
        assert m.identity==identity
        decisions[agent]={}
        records[agent]={"win":game["winner"]=="qwen","score":[game["qwen_points"],game["opponent_points"]]}
        for i,r in enumerate(game["moves"]):
            legal=m.legal()
            source=r["source"]
            move=r["move"]
            assert duel.decision_source(m,legal)==source
            if source=="qwen":
                menu=list(legal)
                assert menu==r["menu"] and menu[r["actionId"]]==move
                key=key_of(m)
                assert key not in decisions[agent]
                calls=r["planning"]
                phase=m.python.state.current_prompt.name
                ranked=tools.trade_or_build_menu(menu)
                table=next((c["result"]["all_legal_action_rollouts"] for c in calls if "all_legal_action_rollouts" in c["result"]),None)
                assert ranked or not table
                ppo=m.opponent(models,legal)[0]
                vals=evaluator_panel.scores(m,models[0],legal,table) if ranked else None
                alt=evaluator_panel.pick(menu,vals) if ranked else ppo
                tent=next((c["arguments"].get("tentative") for c in calls if type(c["arguments"].get("tentative")) is int),None)
                seen={c["arguments"].get("first_action",c["arguments"].get("action_id")) for c in calls}
                ds=dict(position=key,event=i+1,turn=r["turn"],phase=phase,move=move,label=labels[move],
                        alt=alt,alt_label=labels[alt],ppo=ppo,ranked=ranked,category=group(phase,[labels[move],labels[alt]],ranked),
                        calls=len(calls),position_calls=sum(c["tool"]=="evaluate_position" for c in calls),
                        goal_calls=sum(bool(c["arguments"].get("goals")) for c in calls),
                        errors=sum("error" in c["result"] for c in calls),table=table is not None,
                        chose_top=vals is not None and vals[r["actionId"]]==max(vals),
                        chosen_score=vals[r["actionId"]] if vals else None,top_score=max(vals) if vals else None,
                        tentative=menu[tent] if tent in range(len(menu)) else None,
                        asked_chosen=r["actionId"] in seen,invalid=sum(t["kind"].startswith("invalid") for t in r["rounds"]),
                        final_round=len(r["rounds"])==4)
                decisions[agent][key]=ds
                states.setdefault(key,(m.state.copy(),m.dice.getstate(),m.theft.getstate()))
            event=m.play(move,source,legal,{})
            assert event["chance"]==r["chance"] and event["seat"]==r["seat"]
        assert m.outcome()==game["winner"]
    shared=[k for k in decisions["qwen3"] if k in decisions["qwen35"]]
    if mode=="decisions":
        duel.save(folder/"decisions.json",dict(board=idx,seed=seed,split=row["split"],records=records,
                         decisions={a:list(d.values()) for a,d in decisions.items()},shared=shared))
        return
    jobs={}
    def add(key,a,b,agent,cat):
        if a==b:return
        lo,hi=sorted((a,b))
        p=(key,lo,hi)
        if p not in jobs:
            meta=dict(board=idx,seat=1,row=key,action=lo,actor=hi)
            jobs[p]=dict(root=(meta,board.native,*states[key]),links=[],counts=[0,0,0,0])
        jobs[p]["links"].append([agent,a==lo,cat])
    if mode=="direct":
        for k in shared:
            a=decisions["qwen3"][k]
            b=decisions["qwen35"][k]
            add(k,a["move"],b["move"],"direct",group(a["phase"],[a["label"],b["label"]],a["ranked"]))
    else:
        for agent,observed in decisions.items():
            for k,r in observed.items():
                alternative=r["ppo"] if mode in ("original_ppo","knights_ppo") else r["alt"]
                cat=group(r["phase"],[r["label"],labels[alternative]],r["ranked"])
                if mode!="knights_ppo" or cat=="Knight timing":
                    add(k,r["move"],alternative,agent,cat)
    reps=DIRECT if mode in ("direct","overrides512","knights_ppo") else OVERRIDE
    namespace=f"heldout-300-second-seat-v1/{seed}"
    indexed=list(jobs.items())
    if mode=="original_ppo": reps=0
    seeds=[-1,*range(reps)]
    if mode=="overrides512":
        previous={(r["agent"],r["position"]):r for r in duel.read(folder/"overrides.json")}
        for (key,lo,hi),obj in indexed:
            agent,forward,_=obj["links"][0]
            old=previous[agent,key]
            assert old["reps"]==OVERRIDE and old["move"]==labels[lo if forward else hi]
            wins,losses=old["only_move"],old["only_other"]
            obj["counts"]=[old["neither"],losses if forward else wins,wins if forward else losses,old["both"]]
            obj["original"]=old["original"] if forward else old["original"][::-1]
        seeds=range(OVERRIDE,reps)
    batch_jobs=[(j,z) for j in range(len(indexed)) for z in seeds]
    for start in range(0,len(batch_jobs),192):
        subset=batch_jobs[start:start+192]
        outcomes=paired_continuations.play([(indexed[j][1]["root"],z) for j,z in subset],engine,models[0],seed_namespace=namespace)
        for (j,z),(left,right) in zip(subset,outcomes,strict=True):
            obj=indexed[j][1]
            if z == -1:obj["original"]=[left,right]
            else:obj["counts"][2*left+right]+=1
    out=[]
    for (key,lo,hi),obj in indexed:
        assert sum(obj["counts"])==reps
        for agent,forward,cat in obj["links"]:
            neither,only_hi,only_lo,both=obj["counts"]
            orig=obj["original"]
            out.append(dict(seed=seed,board=idx,position=key,agent=agent,category=cat,
                          move=labels[lo if forward else hi],other=labels[hi if forward else lo],
                          only_move=only_lo if forward else only_hi,only_other=only_hi if forward else only_lo,
                          both=both,neither=neither,original=orig if forward else orig[::-1],reps=reps))
    if mode=="original_ppo":
        baselines=[]
        for agent,moves in decisions.items():
            order={k:r["event"] for k,r in moves.items()}
            changes=sorted((r for r in out if r["agent"]==agent),key=lambda r:order[r["position"]])
            result=int(records[agent]["win"])
            baseline=changes[0]["original"][1] if changes else result
            previous=baseline
            for r in changes:
                assert r["original"][1]==previous,(idx,agent,order[r["position"]],r["original"],previous)
                previous=r["original"][0]
            assert previous==result,(seed,idx,agent,previous,result)
            baselines.append(baseline)
        assert baselines[0]==baselines[1]
    duel.save(folder/f"{mode}.json",out)
    print(mode,seed,idx,len(out),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["decisions","direct","overrides","overrides512","original_ppo","knights_ppo"])
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    assert os.environ["PYTHONHASHSEED"]=="0"
    rows=[r for r in panel.fixtures() if r["seat"]=="2"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(fixture,r,args.mode) for r in rows]
        for f in as_completed(futures): f.result()
