from protocol import *
import copy
import math
import shutil
import numpy as np
import torch
from cloning import Pack,raw_shard,bc_updates,assess,export,load_bc
from games import core,optimization
from panels import eval_arm,matched_rate,collect
import multiprocessing as mp
from games import initialize

def pool_new(workers):
    return mp.get_context("spawn").Pool(workers,initializer=initialize)
from rl_research.bc_alpha_ppo import rollout

def log_stats(out,stage,data,**extra):
    event(out,stage,**{f"{stage}/{k}":v for k,v in data.items()},**extra)

def reserve_teacher(pool,reg,out,name,start,count):
    rows=reg.reserve(pool,name,start,count)
    folder=out/"raw"/name;folder.mkdir(parents=True,exist_ok=True)
    jobs=[(folder/f"g-{r[0]['index']:06d}-{len(r):02d}.npz",[entry(x,x["index"]%2,2) for x in r]) for i in range(0,count,12) if (r:=rows[i:i+12])]
    return pool.map(raw_shard,jobs,chunksize=1)

def state_save(path,model,opt,**s):
    checkpoint(path,dict(**s,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),protocol=PROTOCOL))

def restore(path,model,opt):
    s=torch.load(path,map_location="cpu",weights_only=True)
    if s.pop("protocol")!=PROTOCOL:raise ValueError("wrong resume protocol")
    model.load_state_dict(s.pop("model"));opt.load_state_dict(s.pop("optimizer"));torch.set_rng_state(s.pop("rng"))
    return s

def baseline(out,pool,reg,name,file,v):
    wins={}
    for d in (2,3):
        rows=eval_arm(out,pool,reg,"monitor",64,d,name,file,v)
        wins[str(d)]=matched_rate(rows)
    return wins

def cloning(out,pool,reg,lock):
    if (out/"bc-selection.json").exists():return read(out/"bc-selection.json")
    tr=Pack(out,"bc");dev=Pack(out,"teacher-dev")
    if not dev.meta["rows"]:dev.append(reserve_teacher(pool,reg,out,"teacher-dev",0,256))
    net=core.Model();opt=torch.optim.Adam(net.parameters(),lr=.0003)
    resume=out/"bc-latest.pt";s=dict(index=0,version=0,best=None)
    if resume.exists():s=restore(resume,net,opt)
    def commit():state_save(resume,net,opt,**s)
    def validate():
        metrics=assess(net,dev);v=s["version"];old=s["best"]
        keep=old is None or metrics["excess_ce"]<old["excess_ce"]
        if old and metrics["excess_ce"]==old["excess_ce"] and v!=old["version"]:
            trial=out/"bc-tie.pt";export(net,trial,v,"bc")
            def win(path,ver):
                return matched_rate(eval_arm(out,pool,reg,"monitor",64,2,"bc-tie-"+str(ver),path,ver))
            keep=win(trial,v)>win(out/old["file"],old["version"])
        if keep:
            file=f"bc-candidate-{v:06d}.pt";export(net,out/file,v,"bc")
            s["best"]=dict(**metrics,version=v,file=file)
        commit()
        if keep and old and old["file"]!=s["best"]["file"]:(out/old["file"]).unlink(missing_ok=True)
        log_stats(out,"bc_validation",metrics,bc_updates=v,bc_unique_layouts=tr.meta["games"])
    fixed_file=out/"reproduce-schedule.json"
    fixed=read(fixed_file) if fixed_file.exists() else None
    target=fixed["bc_game_attempts"] if fixed else lock["bc_games_target"]
    update_target=fixed["bc_updates"] if fixed else lock["bc_max_updates"]
    # Shorten fitting first when the overnight preparation overlaps the run window.
    t0=read(out/"clock.json")["start"]
    while s["index"]<target and (fixed or time.time()<t0+2.25*3600):
        first=s["index"];take=min(120,target-first)
        files=reserve_teacher(pool,reg,out,"bc",first,take)
        tr.append(files)
        n=min(60,max(0,lock["bc_max_updates"]-s["version"]))
        if n:bc_updates(net,opt,tr,s["version"],n)
        s["version"]+=n;s["index"]+=take;commit()
        if first==0 or (first//120)%8==7:validate()
        if (first//120)%4==0:event(out,"bc_collection",completed_games=tr.meta["games"],unique_layouts=tr.meta["games"],teacher_labels=tr.meta["rows"],failed=tr.meta["failed"],bc_updates=s["version"])
    assert tr.meta["games"]>0
    while s["version"]<update_target and (fixed or time.time()<t0+3*3600-90):
        n=min(250,update_target-s["version"])
        loss=bc_updates(net,opt,tr,s["version"],n);s["version"]+=n;commit()
        if s["version"]//1000!=(s["version"]-n)//1000:validate()
    validate()
    selected=dict(s["best"]);source=out/selected["file"];dest=out/"selected-bc.pt"
    shutil.copyfile(source,dest)
    selected.update(file=dest.name,sha256=sha(dest),last_version=s["version"],games=tr.meta["games"],labels=tr.meta["rows"],failed=tr.meta["failed"],validation_games=dev.meta["games"],validation_labels=dev.meta["rows"],pack_manifest_sha256=sha(tr.manifest),packed_bytes=tr.path.stat().st_size)
    selected["monitor"]=baseline(out,pool,reg,"bc",dest,selected["version"])
    atomic(out/"bc-selection.json",selected);event(out,"bc_frozen",bc_sha256=selected["sha256"],bc_updates=selected["version"],bc_unique_layouts=selected["games"],bc_labels=selected["labels"],**{"dev/bc/depth"+k:v for k,v in selected["monitor"].items()})
    return selected

def develop_control(out,pool,reg):
    if (out/"luck-lock.json").exists():return
    rates=baseline(out,pool,reg,"9962","9962",9962)
    from metrics import coef
    beta={}
    for d in (2,3):
        rows=eval_arm(out,pool,reg,"luck",500,d,"9962","9962",9962)
        assert len(rows)==1000 and all(not x["failed"] for x in rows)
        beta[str(d)]=dict(beta=coef(rows),games=len(rows))
    atomic(out/"luck-lock.json",dict(depths=beta,control_sha256=sha(CONTROL),time=time.time(),control_dev=rates))
    event(out,"control_dev",**{"dev/9962/depth"+k:v for k,v in rates.items()},**{"luck/beta_depth"+k:v["beta"] for k,v in beta.items()})

def ledger(reg,s):
    with reg.db:
        reg.db.executemany("insert or ignore into ppo_games values (?,?,?,?,?,?,?,?)",s.get("pending",[]))

def ppo(out,pool,reg,lock,bc):
    if (out/"ppo-selection.json").exists():return read(out/"ppo-selection.json")
    reg.db.execute("create table if not exists ppo_games(idx integer primary key, iteration integer, seat integer, requested_depth integer, actual_depth integer, game_seed integer, choices integer, failed integer)")
    ref=load_bc(out/bc["file"],bc["sha256"]).eval().requires_grad_(False)
    net=copy.deepcopy(ref).requires_grad_(True);optimization.reset_value(net)
    opt=torch.optim.Adam(net.parameters(),lr=3e-5)
    before=time.time()
    s=dict(parent=bc["sha256"],version=0,index=0,games=0,decisions=0,optimizer_steps=0,attempted_steps=0,rollbacks=0,failed=0,started=before,next_dev=before,next_hour=before+3600,rankings=[],pending=[])
    resume=out/"ppo-latest.pt"
    if resume.exists():s=restore(resume,net,opt)
    assert s["parent"]==bc["sha256"]
    ledger(reg,s)
    working=out/"ppo-collector.pt"
    def commit():state_save(resume,net,opt,**s)
    def monitor():
        v=s["version"];name=f"ppo-{v:06d}";file=out/(name+".pt")
        export(net,file,v,"ppo",parent=s["parent"])
        wins=baseline(out,pool,reg,name,file,v)
        row=dict(version=v,file=file.name,monitor=wins,score=sum(wins.values())/2,decisions=s["decisions"])
        if not any(r["version"]==v for r in s["rankings"]):s["rankings"].append(row)
        s["next_dev"]=s["started"]+(1+max(0,int((time.time()-s["started"])//900)))*900
        commit()
        event(out,"ppo_development",iteration=v,decisions=s["decisions"],**{"dev/ppo/depth"+k:z for k,z in wins.items()})
    # Separately reserve time for the disjoint four-candidate confirmation panel.
    pilot=read(out/"pilot-receipt.json")
    per_board=sum(pilot["paired_three_arm_seconds_per_64_boards"].values())/64
    stop=lock["ppo_stop"]-max(60,per_board*256*6/3*1.25)
    reproduce=out/"reproduce-schedule.json"
    fixed=read(reproduce) if reproduce.exists() else None
    while s["version"]<fixed["final_iteration"] if fixed else time.time()<stop:
        tick=time.monotonic()
        version=s["version"];export(net,working,version,"ppo",parent=s["parent"])
        d3=lock["ppo_depth3_games"]
        todo=[(i%2,2 if i<64-d3 else 3) for i in range(64)]
        accepted=[];pending=[];index=s["index"]
        while todo:
            alloc=reg.reserve(pool,"ppo",index,len(todo));index+=len(todo)
            es=[entry(r,p,d) for r,(p,d) in zip(alloc,todo,strict=True)]
            gs=collect(pool,es,"ppo",working,version,max(1,math.ceil(len(es)/lock["workers"])))
            todo=[]
            for g in gs:
                e=g["entry"];assert e["split"]=="ppo" and e["depth"]==g["actual_depth"]
                pending.append((e["index"],version+1,e["seat"],e["depth"],g["actual_depth"],e["episode_seed"],g["choices"],int(g["failed"])))
                if g["failed"]:todo.append((e["seat"],e["depth"]))
                else:accepted.append(g)
        assert len(accepted)==64
        metrics=optimization.update(net,ref,opt,accepted,device="cpu",seed=seed("ppo","minibatch",version),warmup=version<4)
        s["version"]+=1;s["index"]=index;s["games"]+=64
        n=sum(g["choices"] for g in accepted);s["decisions"]+=n
        s["failed"]+=len(pending)-64;s["optimizer_steps"]+=metrics["optimizer_steps"];s["attempted_steps"]+=metrics["optimizer_steps_attempted"];s["rollbacks"]+=metrics["rollback"]
        s["pending"]=pending;commit();ledger(reg,s)
        wall=time.monotonic()-tick
        if s["version"]%20==1:
            log_stats(out,"ppo",metrics,iteration=s["version"],unique_layouts=s["games"],decisions=s["decisions"],total_optimizer_steps=s["optimizer_steps"],total_rollbacks=s["rollbacks"],decisions_per_second=n/wall,depth2_games_per_batch=64-d3,depth3_games_per_batch=d3)
        if time.time()>=s["next_hour"]:
            export(net,out/f"hour-{int((time.time()-s['started'])/3600):02d}.pt",s["version"],"ppo",parent=s["parent"])
            s["next_hour"]+=3600;commit()
        if (s["version"] in fixed["monitor_iterations"] if fixed else time.time()>=s["next_dev"]):monitor()
    if not s["rankings"] or s["rankings"][-1]["version"]!=s["version"]:monitor()
    final=s["rankings"][-1]
    candidates=sorted(s["rankings"],key=lambda r:(-r["score"],r["version"]))[:3]
    if final not in candidates:candidates.append(final)
    ranking=[]
    for c in candidates:
        wins={str(d):matched_rate(eval_arm(out,pool,reg,"selection",256,d,f"ppo-{c['version']:06d}",out/c["file"],c["version"])) for d in (2,3)}
        ranking.append(dict(**c,large=wins,large_score=sum(wins.values())/2))
    best=sorted(ranking,key=lambda r:(-r["large_score"],r["version"]))[0]
    dest=out/"selected-ppo.pt";shutil.copyfile(out/best["file"],dest)
    selected=dict(best,file=dest.name,sha256=sha(dest),parent_sha256=s["parent"],iteration_last=s["version"],final_file=final["file"],last_sha256=sha(out/final["file"]),total_decisions=s["decisions"],total_games=s["games"],failed=s["failed"],optimizer_steps=s["optimizer_steps"],attempted_steps=s["attempted_steps"],rollbacks=s["rollbacks"],all_monitors=s["rankings"],large_ranking=ranking)
    atomic(out/"ppo-selection.json",selected)
    return selected

def main(out):
    lockfile=writer(out/"training.lock")
    torch.set_num_threads(1);torch.manual_seed(MASTER)
    lock=read(out/"coverage-lock.json");reg=Registry(out)
    with pool_new(lock["workers"]) as pool:
        bc=cloning(out,pool,reg,lock)
        develop_control(out,pool,reg)
        selected=ppo(out,pool,reg,lock,bc)
        from final import evaluate
        evaluate(out,pool,reg,lock,bc,selected)
if __name__=="__main__":main(Path(sys.argv[1]))
