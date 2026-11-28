"""Rescore recorded boards under both planning rules without any teacher inference."""
import argparse
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import trade_board_planner as planner, trade_game as g, llm_panel as p
from .llm_trade import PrivateBoardEvaluator
from rl_research.procedural.protocol import read,atomic

def rescore(job):
    old, output, filename = job
    saved=read(filename); r=saved["result"]
    manifest=read(old/"manifest.json")
    actor=p.new_match(manifest,r["board"],r["seat"]-1,g.BOARD_NET,"kimi")
    cases=[]; counts=Counter()
    def at_root(m,menu,move):
        if m.table.window: return
        live=planner.TradeBoardEvaluator(m,menu)
        legacy=PrivateBoardEvaluator(m,menu)
        state=m.state.tobytes(); history=m.table.history.copy()
        sets=defaultdict(dict)
        for t in move["decision"]["tools"]:
            name,args=t["name"],t["arguments"]
            if name not in ("evaluate_action","evaluate_position"):continue
            counts["calls"]+=1
            if t["result"].get("estimated_value") is None:continue
            baseline=legacy.call(name,args)
            assert baseline==t["result"]
            result=live.call(name,args)
            assert result["scored_worlds"]==result["worlds"] and result["estimated_value"] is not None
            assert m.state.tobytes()==state and (m.table.history==history).all()
            counts[name+"_valid"]+=1
            counts[name+"_with_deals"]+=int(result["simulated_completed_trades"]>0)
            a=args.get("first_action",args.get("action_id"))
            if a<0:continue
            sets[name,tuple(args.get("goals",[]))][a]=[baseline["estimated_value"],result["estimated_value"]]
        for (name,goals),scores in sets.items():
            if len(scores)<2:continue
            ranks=[{a for a,v in scores.items() if v[i]==max(x[i] for x in scores.values())} for i in (0,1)]
            cases.append(dict(event=len(m.history),opening=int(m.state['prompt'])<2,tool=name,goals=list(goals),scores=scores,
                              changed=ranks[0]!=ranks[1],disjoint=ranks[0].isdisjoint(ranks[1])))
    p.replay(actor,"kimi",saved["moves"],on_decision=at_root)
    atomic(output/filename.name,dict(counts=dict(counts),comparisons=cases))
    return filename.name
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--old",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    jobs=[(args.old,args.out,f) for f in sorted((args.old/"kimi").glob("board*.json")) if read(f)["status"]=="complete" and not (args.out/f.name).exists()]
    with ProcessPoolExecutor(args.workers,initializer=g.initialize) as pool:
        for name in pool.map(rescore,jobs): print(name,flush=True)
if __name__=="__main__":main()
