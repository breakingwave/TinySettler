from common import *
import copy
import numpy as np
from collections import Counter
import native as n
from native import b
from storage import *
from fit import Fit,Bank
from metrics import *
from sim import dec
from model import ActionCritic,save
import torch

DESIGN=OUT/"coverage-lock.json"
def logs(dev):
    vals={}
    for d,items in dev.items():
        for name,v in items.items():
            if name=="controls":
                for k in ("old","phase"):
                    for m in ("brier","log_loss","ece"):vals[f"dev/depth{d}/{k}/{m}"]=v[k][m]
            else:
                for f in ["gain","override"]:vals[f"dev/depth{d}/{name}/{f}"]=v[f]
                vals[f"dev/depth{d}/{name}/opening_override"]=v["phases"]["opening"]["override"]
                for m in ("brier","log_loss","ece"):vals[f"dev/depth{d}/{name}/{m}"]=v["value"][m]
    return vals

def by_counts(dev,allow=None):
    keys=[k for k in dev[2] if k!="controls" and (allow is None or k in allow)]
    gains={k:sum(dev[d][k]["gain"] for d in (2,3))*.5 for k in keys}
    candidates=[k for k in keys if gains[k]>=max(gains.values())-.0025]
    return min(candidates,key=lambda k:(sum(dev[d][k]["override"] for d in (2,3)),not k.startswith("head"),k))

def main():
    design=json.loads(DESIGN.read_text());n.initialize()
    primary=(2,3);deadline=run_clock()["start"]+20700
    target=design["training_unique_target_per_primary"];adaptive=design["provisional_per_primary"];chunk=120
    banks={d:Bank(target+adaptive+32) for d in primary};dev={d:[] for d in primary}
    fit=Fit();hashes={};totals=Counter();search_time=Counter();search_count=Counter();phasecounts=Counter();last_save=0;last_log=0
    def ingest(path,training):
        rs=list(read(path));key=str(path.relative_to(OUT));hashes[key]=hashlib.sha256(path.read_bytes()).hexdigest()
        for r in rs:
            d=r["depth"];dest="train" if training else "dev"
            if training:
                assert r["split"] in ("train","provisional");banks[d].add(r)
            else:dev[d].append(r)
            totals[(d,dest)]+=r["new_continuations"];search_time[d]+=r["search_seconds"];search_count[d]+=r["search_calls"]
            phasecounts[(d,r["phase"],dest)]+=1
        return rs
    def status(stage,force=False,checkpoint=False):
        nonlocal last_save,last_log
        now=elapsed()
        if not(force or now-last_log>=300 or checkpoint):return
        metrics={}
        for d in primary:
            for k,v in [("train_roots",len(banks[d])),("dev_roots",len(dev[d])),("train_continuations",totals[d,"train"]),("dev_continuations",totals[d,"dev"]),("search_queries",search_count[d]),("searches_per_worker_search_second",search_count[d]/max(.001,search_time[d])),("outside_top4_roots",banks[d].outside)]:
                metrics[f"collection/depth{d}/{k}"]=v
        prev=json.loads((OUT/"progress.json").read_text()) if (OUT/"progress.json").exists() else {}
        prev_elapsed=prev.get("elapsed_seconds",now)
        for d in primary:
            count=totals[d,"train"]+totals[d,"dev"];prevcount=sum(prev.get(f"collection/depth{d}/{k}",0) for k in ("train_continuations","dev_continuations"))
            if now>prev_elapsed and count>=prevcount:metrics[f"collection/depth{d}/recent_terminal_labels_per_s"]=(count-prevcount)/(now-prev_elapsed)
        if checkpoint or now-last_save>=1800 or (force and fit.steps):
            ds=digest(hashes);cursor={d:len(banks[d]) for d in primary}
            for k in fit.nets:
                fit.snapshot(k,OUT/"checkpoints"/f"{stage}-{k}-{fit.steps:07d}.pt",cursor,ds)
            if all(len(dev[d])>=6 for d in primary):
                v=fit.dev(dev);atomic(OUT/"receipts"/f"dev-{stage}-{fit.steps:07d}.json",v);metrics.update(logs(v))
            last_save=now
        event(stage,updates=fit.steps,**metrics)
        atomic(OUT/"progress.json",dict(phase=stage,elapsed_seconds=now,updates=fit.steps,**metrics));last_log=now
    def get_beta(p,d,boards,split="devbeta"):
        game_panel(p,split,d,split,game_boards(split)[:boards],1,deadline,arms=["actor"])
        games=full_records(split,d);beta=coef(games);assert len(games)==boards*2
        atomic(OUT/"receipts"/f"beta-{d}.json",dict(depth=d,games=len(games),beta=beta,mean_raw=float(np.mean([r["win"] for r in games])),mean_luck=float(np.mean([r["luck"] for r in games]))))
        return beta
    with pool() as p:
        for pos in range(0,design["dev_roots_per_primary"],chunk):
            for d in primary:
                z=min(chunk,design["dev_roots_per_primary"]-pos)
                ingest(root_batch(p,"dev",d,pos,z,deadline,reps=design["dev_reps"]),False)
            status("development_collection")
        beta={d:get_beta(p,d,design["dev_beta_games_per_primary"]//2) for d in primary}
        if design["depth5_games"]:beta[5]=get_beta(p,5,128)
        # Collect the depth-5 raw labels within the time set aside by the pilot, before any fit sees them.
        fork_at=(target//3//chunk)*chunk
        for pos in range(0,target,chunk):
            if pos==fork_at:
                status("fork",True,True);fit.fork();status("forked",True,True)
            for d in primary:ingest(root_batch(p,"train",d,pos,chunk,deadline,reps=8),True)
            fit.update(banks,8)
            # Interleave a bounded optional slice with primary collection. Only the later isolated head fit can consume it.
            if design["depth5_train"] and pos>=fork_at:
                q=(pos-fork_at)//chunk
                if q%4==0 and q//4*20<1000:
                    i=q//4*20;root_batch(p,"d5train",5,i,20,deadline,reps=8)
                if q%8==0 and q//8*12<180:
                    i=q//8*12;root_batch(p,"d5dev",5,i,12,deadline,reps=16)
            status("mixed_fit" if pos>=fork_at else "head_fit")
        interim=fit.dev(dev);key=by_counts(interim);kind,m=key.split("-");m=float(m)
        pref=OUT/"checkpoints"/"provisional.pt";fit.snapshot(kind,pref,{d:len(banks[d]) for d in primary},digest(hashes),margin=m)
        # Extra repeats favor overlapping, nondegenerate empirical comparisons of the best supported candidates.
        order={}
        for d in primary:
            picks=[]
            for path in files("train",d):
                for r in read(path):
                    candidate=r["actions"][:4];w=np.array([np.mean(r["outcomes"][str(a)]) for a in candidate]);rank=np.argsort(-w,kind="stable")[:2]
                    gap=float(w[rank[0]]-w[rank[1]]);var=float(np.sum(w[rank]*(1-w[rank])))
                    picks.append((gap/(.125+np.sqrt(var/8)),seed("extra",d,r["index"]),r["index"],[candidate[i] for i in rank]))
            order[d]=[(i,acts) for _,_,i,acts in sorted(picks)[:design["uncertain_roots_per_primary"]]]
        for pos in range(0,adaptive,chunk):
            for d in primary:
                ingest(root_batch(p,"provisional",d,pos,chunk,deadline,reps=8,path=str(pref),margin=m),True)
                todo=order[d][pos:pos+chunk];parts={}
                for i,acts in todo:
                    k=i//chunk*chunk
                    if k not in parts:parts[k]=list(read(OUT/"batches"/"train"/str(d)/f"{k:07d}.jsonl.gz"))
                jobs=[dict(split="train",depth=d,index=i,existing=parts[i//chunk*chunk][i%chunk],reps=design["extra_repeats"],offset=8,target_actions=acts) for i,acts in todo]
                ingest(root_batch(p,"train",d,pos,len(jobs),deadline,folder="extra",custom=jobs),True)
            fit.update(banks,18);status("adaptive_fit")
        status("preselection",True,True);v=fit.dev(dev);atomic(OUT/"development-rankings.json",v)
        by_model={}
        for kind in fit.nets:
            path=OUT/"checkpoints"/f"candidate-{kind}.pt";fit.snapshot(kind,path,{d:len(banks[d]) for d in primary},digest(hashes))
            for m in [0.,.02]:
                key=f"{kind}-{m}";by_model[key]={};mats=[]
                for d in primary:
                    folder="devgame-"+key
                    game_panel(p,"devgame",d,folder,game_boards("devgame")[:design["dev_selector_scenarios_per_primary"]//2],1,deadline,path=str(path),margin=m)
                    ids,mat=paired_games(full_records(folder,d),beta[d]);mats.append(mat)
                    stat=game_stats(mat);by_model[key][d]=stat
                    event("dev_full_games",**{f"devgame/{key}/depth{d}/{k}":stat[k]["mean"] for k in ["actor_raw","critic_raw","actor_adj","critic_adj","raw_gain","adjusted_gain"]})
                by_model[key]["equal_primary"]=game_stats((mats[0]+mats[1])/2)
        allowed=[k for k,g in by_model.items() if g["equal_primary"]["raw_gain"]["ci95"][1]>=0]
        key=by_counts(v,allowed or None);kind,margin=key.split("-");margin=float(margin)
        path=OUT/"checkpoints"/"selected-primary.pt"
        fit.snapshot(kind,path,{d:len(banks[d]) for d in primary},digest(hashes),margin=margin,actor_sha256=design["actor_sha256"],opponents=design["opponents"])
        selection=dict(variant=kind,margin=margin,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),fullgame_vetoed=[k for k in by_model if k not in allowed],
            dev_games=by_model,beta=beta,base={d:v[d]["controls"]["phase_rates"] for d in primary},actual_roots={d:len(banks[d]) for d in primary},
            outside_top4={d:banks[d].outside for d in primary},continuations={d:totals[d,"train"] for d in primary},steps=fit.steps,dataset_sha256=digest(hashes))
        atomic(OUT/"primary-selection.json",selection);atomic(OUT/"dataset-hashes.json",hashes)
        event("primary_selected",**{"selection/variant":kind,"selection/margin":margin,"selection/checkpoint":selection["sha256"],
            **{f"selection/depth{d}/dev_gain":v[d][key]["gain"] for d in primary}})
        if design["depth5_games"]:optional(p,design,selection,deadline)
        atomic(OUT/"selection.json",selection)
    print("selected",kind,margin,flush=True)

def optional(p,design,sel,deadline):
    d=5;pre=sel["path"];margin=sel["margin"]
    # Independent exploratory panel before fitting any depth-5 labels.
    game_panel(p,"transfer",5,"dev-transfer5",game_boards("transfer")[:64],1,deadline,block=2,path=pre,margin=margin)
    _,mat=paired_games(full_records("dev-transfer5",5),sel["beta"][5]);transfer=game_stats(mat)
    event("depth5_transfer",**{f"devgame/depth5_transfer/{k}":transfer[k]["mean"] for k in ["actor_raw","critic_raw","actor_adj","critic_adj","raw_gain","adjusted_gain"]})
    devcount=design["depth5_dev_roots"] or 120
    for pos in range(0,devcount,12):root_batch(p,"d5dev",5,pos,min(12,devcount-pos),deadline,reps=16)
    dev=list(rows("d5dev",5));sel["base"][5]={phase:float(np.mean([np.mean(r["outcomes"][str(r["actor"])]) for r in dev if r["phase"]==phase])) for phase in b.PHASES}
    sel["depth5"]=dict(variant="depth3_transfer",path=pre,margin=margin,dev_transfer_game=transfer,training_roots=0)
    if not design["depth5_train"]:return
    for pos in range(0,1000,20):root_batch(p,"d5train",5,pos,20,deadline,reps=8)
    bank=Bank(1000)
    for r in rows("d5train",5):bank.add(r)
    assert len(bank)==1000
    primary=torch.load(pre,weights_only=True,map_location="cpu")
    net=ActionCritic(b.MODEL,[2,3,5]);net.load_state_dict(primary["model"],strict=False);net.requires_grad_(False);net.heads["5"].requires_grad_(True)
    fit=Fit((5,));fit.nets={"head":net};fit.opts={"head":torch.optim.Adam(net.heads["5"].parameters(),lr=.001)}
    comparison={}
    for block in range(1,9):
        fit.update({5:bank},32)
        val=fit.dev({5:dev})[5];comparison[block]=val
        fit.snapshot("head",OUT/"checkpoints"/f"d5-{block:02d}.pt",{5:1000},digest(training_sha("d5train",5)),primary=sel["sha256"])
    top=max(float(v[k]["gain"]) for v in comparison.values() for k in ["head-0.0","head-0.02"])
    items=[(v[k]["override"],block,k) for block,v in comparison.items() for k in ["head-0.0","head-0.02"] if v[k]["gain"]>=top-.0025]
    _,block,key=min(items);m=float(key.split("-")[1]);path=OUT/"checkpoints"/"selected-depth5.pt"
    st=torch.load(OUT/"checkpoints"/f"d5-{block:02d}.pt",weights_only=True);st.update(depths=[2,3,5],margin=m,actor_sha256=design["actor_sha256"],opponents=design["opponents"])
    for k,tensor in primary["model"].items():assert torch.equal(tensor,st["model"][k])
    save(path,st)
    # Compare the optional depth-specific fit with transfer on the same independent development roots.
    old=ActionCritic(b.MODEL,[2,3]);old.load_state_dict(primary["model"])
    fit_transfer=Fit((5,));nt=copy.deepcopy(net);nt.heads["5"].load_state_dict(old.heads["3"].state_dict());fit_transfer.nets={"transfer":nt}
    tv=fit_transfer.dev({5:dev})[5]
    folder="devgame-depth5-trained"
    game_panel(p,"transfer",5,folder,game_boards("transfer")[:64],1,deadline,block=2,path=str(path),margin=m)
    _,after=paired_games(full_records(folder,5),sel["beta"][5])
    sel["depth5"].update(variant="separate_head",path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),margin=m,training_roots=1000,
        development_roots=devcount,transfer_development=tv,trained_development=comparison[block],dev_trained_game=game_stats(after),unchanged_primary_heads_and_encoder=True)
    atomic(OUT/"receipts/depth5-training.json",comparison)
    event("depth5_selected",**{"selection/depth5/margin":m,"selection/depth5/dev_gain":comparison[block][key]["gain"]})

if __name__=="__main__":main()
