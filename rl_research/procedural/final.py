"""Locked paired evaluation and independent audit of the procedural study."""
from protocol import *
import itertools
import numpy as np
from panels import eval_arm,write_rows
from metrics import boot_matrix,value_stats

ARMS=("bc","ppo","9962")
def audit(out,db,bc,ppo):
    counts=dict(db.execute("select split,count(*) from layouts group by split"))
    both={a+"/"+b:0 for a,b in itertools.combinations(sorted(counts),2)}
    # A single covering-index pass checks every split, including every training game.
    duplicates=db.execute("select fingerprint,count(*) from layouts group by fingerprint having count(*)>1")
    for fingerprint,multiplicity in duplicates:
        memberships=[r[0] for r in db.execute("select distinct split from layouts where fingerprint=? order by split",(fingerprint,))]
        for a,b in itertools.combinations(memberships,2):both[a+"/"+b]+=1
        if len(memberships)<multiplicity:raise ValueError("repeated layout within a split")
    n=sum(counts.values())
    nd=db.execute("select count(*) from (select distinct fingerprint from layouts)").fetchone()[0]
    assert n==nd and max(both.values())==0
    depths=[dict(requested_depth=d,actual_depth=z,seat=s,games=g) for d,z,s,g in db.execute("select requested_depth,actual_depth,seat,count(*) from ppo_games where failed=0 group by requested_depth,actual_depth,seat")]
    uses=db.execute("select count(*),count(distinct idx),sum(choices) from ppo_games where failed=0").fetchone()
    assert uses==(ppo["total_games"],ppo["total_games"],ppo["total_decisions"])
    assert all(x["requested_depth"]==x["actual_depth"] for x in depths)
    assert counts["bc"]==bc["games"]+bc["failed"] and counts["ppo"]==ppo["total_games"]+ppo["failed"]
    gaps=int(db.execute("select max(idx)+1-count(*) from ppo_games").fetchone()[0]);assert gaps==0
    assert sha(CONTROL)==CONTROL_SHA and sha(out/bc["file"])==bc["sha256"] and sha(out/ppo["file"])==ppo["sha256"] and ppo["parent_sha256"]==bc["sha256"]
    result=dict(unique_per_split=counts,total_registered=n,unique_fingerprints=nd,pairwise_overlap=both,training_internal_duplicates=0,training_to_development_overlap=0,training_to_final_overlap=0,historical_to_primary_overlap=0,bc_to_ppo_overlap=both["bc/ppo"],collision_retries=db.execute("select sum(retry) from layouts").fetchone()[0],ppo_dispatch_index_gaps=gaps,ppo_games_by_requested_actual_depth_and_seat=depths,training_games_without_terminal=ppo["failed"]+bc["failed"],seeds_reconstruction="layouts.sqlite identifies split, index, retry, generation seed, SHA-256; per-game streams are procedural.protocol.entry with the recorded seat",restart_proof=read(out/"pilot-receipt.json")["reconstructed"])
    atomic(out/"split-audit.json",result)
    return result

def panel_baselines(rows):
    result={}
    for phase in PHASES:
        reached=[r["win"] for r in rows if not r["failed"] and phase in r["values"]]
        assert reached
        result[phase]=dict(p=float(np.mean(reached)),n=len(reached))
    return result

def value_results(rows,baseline):
    result={}
    for ph in PHASES:
        rr=[r for r in rows if not r["failed"] and ph in r["values"]]
        y=np.array([r["win"] for r in rr]);p=np.array([r["values"][ph] for r in rr])
        result[ph]=dict(n=len(y),model=value_stats(y,p),baseline=value_stats(y,np.full(len(y),baseline[ph]["p"])))
    return result

def strength(data,beta,count):
    matrix=[];excluded=[];per_arm={}
    indexed={}
    for arm,rows in data.items():
        assert len(rows)==2*count
        per_arm[arm]=dict(attempted=len(rows),completed=sum(not r["failed"] for r in rows),failed=sum(r["failed"] for r in rows))
        indexed[arm]={(r["entry"]["index"],r["entry"]["seat"]):r for r in rows}
        assert len(indexed[arm])==len(rows)
    failed_scenarios=0
    for i in range(count):
        group=[]
        for seat in (0,1):
            rows=[indexed[a][i,seat] for a in ARMS]
            assert all(rows[0]["entry"]==r["entry"] for r in rows)
            if any(r["failed"] for r in rows):
                failed_scenarios+=1
                continue
            y=np.array([r["win"] for r in rows]);adj=y-beta*np.array([r["luck"] for r in rows])
            group.append(np.concatenate([y,adj,[y[1]-y[0],y[1]-y[2],adj[1]-adj[0],adj[1]-adj[2]]]))
        if len(group)==2:matrix.append(np.mean(group,axis=0))
        else:excluded.append(i)
    mat=np.array(matrix);bs=boot_matrix(mat);means=mat.mean(0)
    cols=["bc_raw","ppo_raw","9962_raw","bc_adjusted","ppo_adjusted","9962_adjusted","ppo_minus_bc_raw","ppo_minus_9962_raw","ppo_minus_bc_adjusted","ppo_minus_9962_adjusted"]
    stats={k:dict(mean=float(means[i]),ci95=np.quantile(bs[:,i],[.025,.975]).tolist()) for i,k in enumerate(cols)}
    se=bs.std(0,ddof=1)
    ratios={k:float(se[j]/se[i]) if se[i] else None for k,i,j in [("bc",0,3),("ppo",1,4),("9962",2,5),("ppo_minus_bc",6,8),("ppo_minus_9962",7,9)]}
    verdict={}
    for label,key,threshold in (("beats_heuristic","ppo_raw",.5),("improves_over_bc","ppo_minus_bc_raw",0),("beats_9962","ppo_minus_9962_raw",0)):
        lo,hi=stats[key]["ci95"]
        verdict[label]="yes" if lo>threshold else "below" if hi<threshold else "inconclusive"
    return dict(arms=per_arm,complete_boards=len(mat),excluded_boards=excluded,failed_scenarios=failed_scenarios,beta=beta,statistics=stats,adjusted_to_raw_se=ratios,verdict=verdict)

def evaluate(out,pool,reg,lock,bc,ppo):
    if (out/"finished.json").exists():return
    models={"bc":(out/bc["file"],bc["version"]),"ppo":(out/ppo["file"],ppo["version"]),"9962":("9962",9962)}
    defs={"bc":bc["sha256"],"ppo":ppo["sha256"],"9962":CONTROL_SHA}
    path=out/"selection.json"
    if not path.exists():
        base={}
        for d in (2,3):
            base[str(d)]={}
            for arm,(file,v) in models.items():
                tag=f"ppo-{v:06d}" if arm=="ppo" else arm
                rows=eval_arm(out,pool,reg,"selection",256,d,tag,file,v)
                base[str(d)][arm]=panel_baselines(rows)
        atomic(path,dict(bc=bc,ppo=ppo,control=dict(file=str(CONTROL),sha256=CONTROL_SHA),baselines=base,lock_sha256=sha(out/"coverage-lock.json"),luck_lock_sha256=sha(out/"luck-lock.json"),time=time.time()))
    sel=read(path);assert sel["bc"]["sha256"]==defs["bc"] and sel["ppo"]["sha256"]==defs["ppo"]
    split=audit(out,reg.db,bc,ppo)
    event(out,"final_evaluation",selected_ppo_iteration=ppo["version"],selected_bc_update=bc["version"],locked_boards=lock["final_boards"])
    from pack_receipt import ensure_packs
    packs=ensure_packs(out)
    from games import native,torch
    ppo_state=torch.load(out/"ppo-latest.pt",weights_only=True,map_location="cpu")
    journal=[json.loads(line) for line in (out/"events.jsonl").read_text().splitlines()]
    ppo_events=[r for r in journal if r["stage"]=="ppo_development"]
    trained_until=read(out/"clock.json")["start"]+ppo_events[-1]["elapsed_minutes"]*60
    ppo_duration=trained_until-ppo_state["started"]
    del ppo_state
    start=time.time()
    results={};all_rows=[];value={};luck=read(out/"luck-lock.json")
    for d in (2,3):
        data={};value[str(d)]={}
        for arm,(file,v) in models.items():
            data[arm]=eval_arm(out,pool,reg,"final",lock["final_boards"],d,arm,file,v)
            all_rows.extend(dict(arm=arm,model_sha256=defs[arm],**r) for r in data[arm])
            value[str(d)][arm]=value_results(data[arm],sel["baselines"][str(d)][arm])
            event(out,"final_arm_complete",depth=d,arm=arm,games=len(data[arm]))
        results[str(d)]=strength(data,luck["depths"][str(d)]["beta"],lock["final_boards"])
    write_rows(out/"per-game.jsonl.gz",all_rows)
    measured=dict(start_unix=read(out/"clock.json")["start"],preparation_seconds=read(out/"clock.json")["preparation_seconds"],experiment_seconds=time.time()-read(out/"clock.json")["start"],ppo_stage_seconds=ppo_duration,ppo_average_decisions_per_second=ppo["total_decisions"]/ppo_duration,archive_pack=packs,final_seconds=time.time()-start,completed_final_games=sum(not r["failed"] for r in all_rows),per_game_sha256=sha(out/"per-game.jsonl.gz"))
    if (out/"resources.jsonl").exists():
        samples=[json.loads(line) for line in (out/"resources.jsonl").read_text().splitlines() if line]
        train_cpu=[r for r in samples if r["stage"]=="ppo"]
        if train_cpu:
            measured["ppo_cpu"]=dict(samples=len(train_cpu),mean_process_tree_cores=float(np.mean([r["cpu_cores"] for r in train_cpu])),mean_system_percent=float(np.mean([r["system_cpu_percent"] for r in train_cpu])),mean_experiment_host_percent=float(np.mean([r["host_capacity_percent"] for r in train_cpu])),peak_experiment_resident_bytes=max(r["experiment_resident_bytes"] for r in train_cpu))
    atomic(out/"results.json",dict(strength=results,value=value,time=measured))
    sources=[*HERE.glob("*.py"),ROOT/"rl_research/critic8/search.cpp",ROOT/"rl_research/t4_backend/rules.cpp",ROOT/"rl_research/critic8/native.py",ROOT/"rl_research/critic8/metrics.py",ROOT/"rl_research/t4_backend/backend.py",ROOT/"rl_research/t4_backend/layout.py",ROOT/"rl_research/bc_alpha_ppo/optimization.py",ROOT/"rl_research/bc_dagger_stage1/core.py",ROOT/"rl_research/bc_dagger_stage1/teacher.py"]
    sources.extend(ROOT/"rl_research"/v for v in ("critic_benchmark/benchmark.py","critic8/common.py","critic8/sim.py","critic8/storage.py","critic8/model.py","bc_alpha_ppo/rollout.py","t4_backend/rollout.py","t4_backend/parity.py","bc_dagger_stage1/collection.py"))
    atomic(out/"source-hashes.json",dict(files={str(src.relative_to(ROOT)):sha(src) for src in sources},compiled_search_sha256=hashlib.sha256(native.SOURCE.encode()).hexdigest(),torch=torch.__version__,python=sys.version,numpy=np.__version__))
    import zipfile
    with zipfile.ZipFile(out/"experiment-source.zip","w",compression=zipfile.ZIP_DEFLATED) as archive:
        for src in sources+[ROOT/"mac-overnight-procedural-bc-ppo.md"]:archive.write(src,src.relative_to(ROOT))
    from procedural_report import write_report
    write_report(out,sel,split,results,value,measured)
    summary=dict(bc_sha256=defs["bc"],ppo_sha256=defs["ppo"],control_sha256=defs["9962"],final_games=measured["completed_final_games"],bc_training_layouts=bc["games"],ppo_training_layouts=ppo["total_games"],train_test_overlap=0,train_dev_overlap=0,bc_ppo_overlap=0,ppo_total_decisions=ppo["total_decisions"],ppo_optimizer_steps=ppo["optimizer_steps"],bc_heldout_excess_ce=bc["excess_ce"],bc_heldout_agreement=bc["tied_best_agreement"],bc_heldout_brier=bc["value_brier"])
    for d,r in results.items():
        for key,v in r["statistics"].items():
            summary[f"final/d{d}/{key}"]=v["mean"]
            summary[f"final/d{d}/{key}/low"],summary[f"final/d{d}/{key}/high"]=v["ci95"]
        for key,v in r["verdict"].items():summary[f"final/d{d}/{key}"]=v
        for arm in ARMS:
            for ph,rval in value[d][arm].items():
                for k in ("brier","log_loss","ece"):summary[f"value/d{d}/{arm}/{ph}/{k}"]=rval["model"][k]
    event(out,"complete",**summary)
    atomic(out/"finished.json",dict(online_summary=summary,completed=time.time()))
