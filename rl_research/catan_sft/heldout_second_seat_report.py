"""Summarize terminal continuations and verify the board-level win decomposition."""
import csv
import math
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from .heldout_second_seat import OUT, duel


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    n=len(rows)
    delta=np.array([(r["only_move"]-r["only_other"])/r["reps"] for r in rows])
    original=[r["original_move"]-r["original_other"] for r in rows]
    return dict(positions=n,mean_pp=100*float(delta.mean()),better=int(sum(delta>0)),
                worse=int(sum(delta<0)),tied=int(sum(delta==0)),original_gain=original.count(1),
                original_loss=original.count(-1))


def main():
    decisions=[]
    results=[]
    games=[]
    dirs=sorted(OUT.glob("*/decisions.json"))
    assert len(dirs)==60
    for path in dirs:
        directory=path.parent
        d=duel.read(path)
        by_agent={agent:{r["position"]:r for r in values} for agent,values in d["decisions"].items()}
        for agent,ix in by_agent.items():
            for r in ix.values():
                decisions.append(dict(seed=d["seed"],board=d["board"],agent=agent,shared=r["position"] in d["shared"],**r))
        net=Counter()
        for mode in ("original_ppo","direct","knights_ppo","overrides512"):
            for item in duel.read(directory/f"{mode}.json"):
                r=item.copy()
                agent=r["agent"]
                entry=by_agent["qwen3" if mode=="direct" else agent][r["position"]]
                r.update(turn=entry["turn"],event=entry["event"],mode=mode,calls=entry["calls"],
                         split=d["split"],qwen3_win=int(d["records"]["qwen3"]["win"]),
                         qwen35_win=int(d["records"]["qwen35"]["win"]))
                r["original_move"],r["original_other"]=r.pop("original")
                if mode=="original_ppo":
                    net[agent]+=r["original_move"]-r["original_other"]
                results.append(r)
        baseline=[int(d["records"][a]["win"])-net[a] for a in ("qwen3","qwen35")]
        assert baseline[0]==baseline[1] and baseline[0] in (0,1)
        games.append(dict(seed=d["seed"],board=d["board"],ppo_win=baseline[0],
                          qwen3_win=int(d["records"]["qwen3"]["win"]),qwen35_win=int(d["records"]["qwen35"]["win"])))
    write_csv(OUT/"paired-moves.csv",results)
    write_csv(OUT/"board-outcomes.csv",games)
    write_csv(OUT/"tool-decisions.csv",decisions)
    summary={}
    for mode in ("direct","original_ppo","knights_ppo","overrides512"):
        rr=[r for r in results if r["mode"]==mode]
        def attributes(r):
            return r["agent"],r["category"]
        stats={}
        for (agent,category),group in groupby(sorted(rr,key=attributes),key=attributes):
            rows=list(group)
            if mode=="original_ppo":
                original=[r["original_move"]-r["original_other"] for r in rows]
                value=dict(positions=len(rows),net=sum(original),gains=original.count(1),losses=original.count(-1))
            else:
                value=summarize(rows)
            stats.setdefault(agent,{})[category]=value
        summary[mode]=stats
    rng=np.random.default_rng(20261124)
    samples=rng.integers(len(games),size=(20000,len(games)))
    diffs=np.array([r["qwen3_win"]-r["qwen35_win"] for r in games])
    summary["actual_difference_ci_pp"]=(100*np.quantile(diffs[samples].mean(axis=1),[.025,.975])).tolist()
    board_index={(r["seed"],r["board"]):i for i,r in enumerate(games)}
    def board_values(rows):
        total=np.zeros(len(games)); count=np.zeros(len(games))
        for r in rows:
            i=board_index[r["seed"],r["board"]]
            total[i]+=100*(r["only_move"]-r["only_other"])/r["reps"]
            count[i]+=1
        return total,count
    direct=[r for r in results if r["mode"]=="direct"]
    val,n=board_values(direct)
    summary["all_shared_disagreements"]=dict(**summarize(direct),
        mean_pp_board_cluster_ci=np.quantile(val[samples].sum(axis=1)/n[samples].sum(axis=1),[.025,.975]).tolist())
    knight=[r for r in results if r["mode"]=="knights_ppo"]
    rates=[]
    for agent in ("qwen3","qwen35"):
        val,n=board_values([r for r in knight if r["agent"]==agent])
        rates.append(val[samples].sum(axis=1)/n[samples].sum(axis=1))
    summary["knight_mean_delta_difference_ci_pp"]=np.quantile(rates[0]-rates[1],[.025,.975]).tolist()
    a,b=int(sum(diffs==1)),int(sum(diffs==-1))
    summary["discordant_boards"]=[a,b]
    summary["paired_exact_p"]=min(1,2*sum(math.comb(a+b,i) for i in range(min(a,b)+1))/2**(a+b))
    summary["baseline_ppo_wins"]=sum(r["ppo_win"] for r in games)
    duel.save(OUT/"summary.json",summary)


if __name__=="__main__":
    main()
