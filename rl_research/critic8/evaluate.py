from common import *
import math
import native as n
from storage import *
from metrics import *

def flatten(result,prefix):
    out={}
    for key,val in result.items():
        name=f"{prefix}/{key}"
        if isinstance(val,dict):out.update(flatten(val,name))
        elif isinstance(val,(int,float)):out[name]=val
        elif key=="ci95" and isinstance(val,list):
            out[name+"_low"],out[name+"_high"]=val
    return out

def run():
    design=json.loads((OUT/"coverage-lock.json").read_text());sel=json.loads((OUT/"selection.json").read_text())
    n.initialize();deadline=run_clock()["deadline"]-12
    expected={2:10000,3:10000}
    paths={2:sel["path"],3:sel["path"]};margins={2:sel["margin"],3:sel["margin"]}
    if design["depth5_games"]:
        expected[5]=design["depth5_scenarios"];paths[5]=sel["depth5"]["path"];margins[5]=sel["depth5"]["margin"]
    assert hashlib.sha256(Path(sel["path"]).read_bytes()).hexdigest()==sel["sha256"]
    roots={2:1000,3:1000}
    if design["depth5_root_probe_count"]:roots[5]=design["depth5_root_probe_count"]
    from sim import game_task
    receipt={}
    for depth in (2,3):
        test=dict(split="pilot",depth=depth,scenarios=[[100,0,0],[100,1,0]],audit_trace=True)
        on=game_task(dict(test,luck=True,audit=True));off=game_task(dict(test,luck=False))
        assert on["trace"]==off["trace"]
        receipt[depth]=on["trace"]
    atomic(OUT/"receipts"/"full-replay-identity.json",receipt)
    tick=time.monotonic();event("final_started",**{"design/evaluation_minutes_remaining":(deadline-tick)/60,"selection/final_seed_hash":design["game_seeds_sha256"]})
    with pool() as p:
        # Complete both primary playing-strength panels before the more expensive exploratory work.
        for d in [2,3]+([5] if 5 in expected else []):
            boards=game_boards("finalgame")[:1000 if d!=5 else expected[d]//2]
            reps=5 if d!=5 else 1
            game_panel(p,"finalgame",d,"finalgame",boards,reps,deadline,block=4 if d!=5 else 1,path=paths[d],margin=margins[d])
            if d==5 and design["depth5_train"]:
                game_panel(p,"finalgame",5,"finalgame-transfer",boards,1,deadline,block=1,path=sel["path"],margin=sel["margin"])
            event("final_game_panel_complete",**{f"final/depth{d}/scheduled_pairs":expected[d],f"final/depth{d}/completed_pairs":expected[d]})
        for d,count in roots.items():
            opts=dict(reps=32,compare=True,selected_only=True,archived=d==2,path=paths[d],margin=margins[d])
            if d==5 and design["depth5_train"]:opts.update(transfer=sel["path"],transfer_margin=sel["margin"])
            for start in range(0,count,30 if d!=5 else 10):
                root_batch(p,"finalroot",d,start,min(30 if d!=5 else 10,count-start),deadline,**opts)
            event("final_root_panel_complete",**{f"final/depth{d}/completed_roots":count})
    report(design,sel,expected,roots,tick)

def report(design,sel,expected,root_counts,tick):
    result={"games":{},"roots":{},"verdict":{},"counts":{},"transfer":{}}
    mats={};boardsets={};panels={}
    for d in expected:
        rr=list(rows("finalroot",d));games=full_records("finalgame",d)
        ids,mat=paired_games(games,sel["beta"][str(d)]);boardsets[d]=ids;mats[d]=mat;panels[d]=rr
        assert len(games)==expected[d]*2 and len(rr)==root_counts[d] and len({r["board"] for r in rr})==len(rr)
        assert all(len(v)==32 for r in rr for v in r["outcomes"].values())
        assert all(r["actor"] in r["actions"] and r["old_rec"] in r["actions"] and r["q_rec"] in r["actions"] for r in rr)
        result["games"][d]=game_stats(mat);rs=summarize_roots(rr,sel["base"][str(d)]);result["roots"][d]=rs
        value=rs["all"]["value_comparison"]
        calibrated=all(v["brier_reduction"]["ci95"][0]>0 and v["logloss_reduction"]["mean"]>0 for v in value.values())
        deploy=result["games"][d]["raw_gain"]["ci95"][0]>0
        result["verdict"][d]="rerank" if deploy else "board value only" if calibrated else "greedy actor"
        result["counts"][d]=dict(scheduled_pairs=expected[d],completed_pairs=len(games)//2,failed_pairs=0,boards=len(ids),scheduled_roots=root_counts[d],completed_roots=len(rr),failed_roots=0,
            total_scored_continuations=sum(len(r["outcomes"])*32 for r in rr),fresh_continuations=sum(r["new_continuations"] for r in rr),
            fewer_than_four=sum(len(r["actions"])<4 for r in rr),beta=sel["beta"][str(d)],
            actor_match_decisions=sum(r["choices"] for r in games if r["arm"]=="actor"),critic_match_decisions=sum(r["choices"] for r in games if r["arm"]=="critic"),
            fullgame_overrides=sum(r["overrides"] for r in games if r["arm"]=="critic"))
        event("final",**flatten(result["games"][d],f"final/depth{d}/fullgame"),**flatten(rs["all"],f"final/depth{d}/root"),**flatten(result["counts"][d],f"final/depth{d}/counts"),**{f"final/depth{d}/verdict":result["verdict"][d]})
    assert boardsets[2]==boardsets[3]
    result["games"]["equal_primary"]=game_stats((mats[2]+mats[3])/2)
    # Board-level ranking paired across depths uses the same indices and equal depth weight.
    ordered={d:sorted(panels[d],key=lambda r:r["board"]) for d in (2,3)}
    assert [r["board"] for r in ordered[2]]==[r["board"] for r in ordered[3]]
    agg={}
    for key in ["old_rec","q_rec"]:
        ds=[np.array([np.mean(r["outcomes"][str(r[key])])-np.mean(r["outcomes"][str(r["actor"])]) for r in ordered[d]]) for d in (2,3)]
        vals=(ds[0]+ds[1])/2;agg[key]=dict(mean=float(vals.mean()),ci95=interval(boot_matrix(vals[:,None])[:,0]))
    result["equal_primary_ranking"]=agg
    summary={}
    for phase in ("all","opening","early","late"):
        phase_stats={}
        for predictor in ("critic","prior","phase"):
            by_depth=[]
            for depth in (2,3):
                rr=[r for r in ordered[depth] if phase=="all" or r["phase"]==phase]
                truth=np.array([np.mean(r["outcomes"][str(r["actor"])]) for r in rr])
                pred=np.array([r["q"][0] if predictor=="critic" else r["old_v"] if predictor=="prior" else sel["base"][str(depth)][r["phase"]] for r in rr])
                bv,ll=score(truth,pred)
                by_depth.append(np.column_stack([bv,ll,pred,truth]))
            mat=(by_depth[0]+by_depth[1])/2
            bs=boot_matrix(mat)
            phase_stats[predictor]={k:{"mean":float(mat[:,i].mean()),"ci95":interval(bs[:,i])} for i,k in enumerate(("brier","log_loss","mean_v","observed"))}
        summary[phase]=phase_stats
    result["equal_primary_value"]=summary
    if design["depth5_train"] and 5 in expected:
        games=full_records("finalgame-transfer",5);ids,mat=paired_games(games,sel["beta"]["5"])
        assert ids==boardsets[5] and np.array_equal(mats[5][:,[0,2,6,8]],mat[:,[0,2,6,8]])
        transfer_rows=[dict(r,q=r["transfer_q"],q_rec=r["transfer_rec"],lat_ms=dict(r["lat_ms"],q=r["transfer_ms"])) for r in panels[5]]
        result["transfer"]=dict(assumed_depth=3,actual_depth=5,games=game_stats(mat),roots=summarize_roots(transfer_rows,sel["base"]["5"]),pairs=len(games)//2)
        event("final",**flatten(result["transfer"]["games"],"final/depth5_transfer/fullgame"))
    event("final",**flatten(result["games"]["equal_primary"],"final/equal_primary/fullgame"),**flatten(agg,"final/equal_primary/ranking"),**flatten(summary["all"],"final/equal_primary/value"))
    result["elapsed_seconds"]=elapsed();result["evaluation_seconds"]=time.monotonic()-tick
    atomic(OUT/"final.json",result)
    event("complete",**{"final/elapsed_minutes":elapsed()/60,"final/test_minutes":result["evaluation_seconds"]/60,"final/checkpoint_sha256":sel["sha256"]})
    print("final metrics saved",flush=True)

if __name__=="__main__":run()
