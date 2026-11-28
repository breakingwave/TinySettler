from protocol import *
import copy
import multiprocessing as mp
import shutil
import numpy as np
import torch
from cloning import Pack,raw_shard,bc_updates,export,load_bc,core
from games import initialize,fresh,backend,b,native,teacher,board_array,state_array,optimization
from panels import collect,panel

def pool_new(workers):
    return mp.get_context("spawn").Pool(workers,initializer=initialize)

def worker_id(_):
    time.sleep(.05)
    return os.getpid()

def parity(row):
    from rl_research.t4_backend.parity import result_code
    e=entry(row,row["index"]%2,2);g=fresh(e);board=board_array(g)
    batch=backend.Batch(native.base,[board],[state_array(g)])
    checks={};views=0
    for ply in range(20000):
        s=batch.snapshot()[0];winner=int(b.winner_rows(batch.snapshot())[0]);color=g.winning_color()
        assert winner==(-1 if color is None else g.state.colors.index(color))
        for seat,c in enumerate(g.state.colors):
            assert np.array_equal(batch.obs([0],[seat])[0],core.encode(g,c)),(ply,seat)
            views+=1
        if winner>=0:return dict(winner=winner,plies=ply,views=views,exact=checks)
        opts=sorted(core.legal_actions(g))
        assert np.array_equal(np.flatnonzero(batch.masks()[0]),opts)
        k=b.step_seed(e["planning_seed"],ply)
        native.depth=2
        vs=native.scores([board],[s],[opts],[k])[0] if len(opts)>1 else np.array([0])
        a=opts[int(np.argmax(vs))]
        if 2<=len(opts)<=4:
            for d in (2,3):
                key=f"d{d}-seat{int(s['actor'])}"
                if key in checks:continue
                native.depth=d
                v=native.scores([board],[s],[opts],[k])[0]
                ref=teacher.score(g,k,depth=d,deadline_seconds=120)
                by=dict(zip(ref["ids"],ref["scores"],strict=True))
                assert ref["complete"] and np.array_equal(v,[by[o] for o in opts])
                best=[o for o,z in zip(opts,v) if z==v.max()]
                assert best==sorted(ref["best"]) and min(best)==ref["selected"]
                checks[key]=dict(ply=ply,best=best,legal=opts)
        actual=g.execute(core.legal_actions(g)[a])
        batch.step([a],[result_code(a,actual.result)])
    raise ValueError("parity cap")

def main(out):
    if (out/"coverage-lock.json").exists():return
    lockfile=writer(out/"pilot.lock")
    torch.set_num_threads(1);torch.manual_seed(MASTER)
    workers=read(out/"identity.json")["workers"]
    reg=Registry(out);work=out/"pilot";work.mkdir(exist_ok=True)
    event(out,"pilot",workers=workers)
    with pool_new(workers) as pool:
        pids1=set(pool.map(worker_id,range(3*workers),chunksize=1))
        r1=reg.reserve(pool,"restart",0,544)
        t=time.monotonic();pool.map(fingerprint,[("restart",i,0) for i in range(544)],chunksize=8);tgen=time.monotonic()-t
    with pool_new(workers) as pool:
        pids2=set(pool.map(worker_id,range(3*workers),chunksize=1))
        assert pids1.isdisjoint(pids2)
        r2=reg.reserve(pool,"restart",544,544)
        rebuilt=pool.map(fingerprint,[(r["split"],r["index"],r["retry"]) for r in r1+r2],chunksize=12)
        assert [r[-1] for r in rebuilt]==[r["fingerprint"] for r in r1+r2] and len(set(r[-1] for r in rebuilt))==1088
        splits={}
        for name,n in (("teacher-dev",256),("monitor",64),("selection",256),("luck",500),("final",5000)):
            rows=reg.reserve(pool,name,0,n)
            splits[name]=dict(layouts=n,manifest_sha256=digest(rows))
            atomic(out/(name+"-layouts.json"),rows)
        exclusions=ROOT/"rl_research/results/critic-benchmark-9962-v1"
        atomic(out/"split-lock.json",dict(splits=splits,master=MASTER,protocol=PROTOCOL,seed_prefixes=PREFIX,excluded_legacy_sha256=sha(HIST),control_sha256=sha(CONTROL),exclusion_hashes={p:sha(exclusions/p) for p in ("EVALUATION_ONLY.json","training-exclusions.jsonl.gz")},prior_critic_seeds=sha(ROOT/"rl_research/results/critic8-20261118T045030Z/coverage-lock.json"),phase="first genuine learner decision during setup, after setup with max public VP below 7, and at max public VP >=7"))
        assert sha(CONTROL)==CONTROL_SHA
        checks=pool.map(parity,reg.reserve(pool,"parity",0,2))
        assert all(len(x["exact"])==4 for x in checks)
        t=time.monotonic()
        rows=reg.reserve(pool,"pilot-bc",0,96)
        jobs=[(work/f"bc-{os.getpid()}-{i:04d}.npz",[entry(r,r["index"]%2,2) for r in rows[i:i+8]]) for i in range(0,len(rows),8)]
        files=pool.map(raw_shard,jobs,chunksize=1);bct=time.monotonic()-t
        pack=Pack(work,"pilot-"+str(os.getpid()));pack.append(files)
        assert pack.meta["games"]>0
        net=core.Model();opt=torch.optim.Adam(net.parameters(),lr=.0003)
        t=time.monotonic();bc_updates(net,opt,pack,0,24);update_t=time.monotonic()-t
        bc=work/"parent.pt";export(net,bc,24,"bc")
        ref=load_bc(bc,sha(bc)).eval().requires_grad_(False)
        model=copy.deepcopy(ref).requires_grad_(True);optimization.reset_value(model)
        optimizer=torch.optim.Adam(model.parameters(),lr=3e-5)
        path=work/"actor.pt";export(model,path,0,"ppo",parent=sha(bc))
        timings={};last=None
        for label,d3 in (("d2",0),("mixed",16)):
            t=time.monotonic()
            rr=reg.reserve(pool,"pilot-ppo",0 if d3==0 else 64,64)
            es=[entry(r,i%2,3 if i>=64-d3 else 2) for i,r in enumerate(rr)]
            gs=collect(pool,es,"ppo",path,0,7)
            assert all(not r["failed"] and r["requested_depth"]==r["actual_depth"] for r in gs)
            elapsed=time.monotonic()-t
            timings[label]=dict(seconds=elapsed,decisions=sum(g["choices"] for g in gs))
            last=gs
        def step(m,o,index):
            return optimization.update(m,ref,o,last,device="cpu",seed=seed("pilot-ppo","update",index),warmup=True)
        m1=step(model,optimizer,0)
        resume=work/"resume.pt";checkpoint(resume,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),next_iteration=1,next_index=128,rng=torch.get_rng_state()))
        next_path=work/"next-actor.pt";export(model,next_path,1,"ppo",parent=sha(bc))
        rr=reg.reserve(pool,"pilot-ppo",128,64)
        last=collect(pool,[entry(r,i%2,3 if i>=48 else 2) for i,r in enumerate(rr)],"ppo",next_path,1,7)
        assert all(not r["failed"] for r in last)
        m2=step(model,optimizer,1)
        other=load_bc(bc,sha(bc));other_opt=torch.optim.Adam(other.parameters(),lr=3e-5)
        saved=torch.load(resume,weights_only=True);other.load_state_dict(saved["model"]);other_opt.load_state_dict(saved["optimizer"]);torch.set_rng_state(saved["rng"])
        m3=step(other,other_opt,saved["next_iteration"])
        assert saved["next_index"]==128 and all(torch.equal(v,other.state_dict()[k]) for k,v in model.state_dict().items()) and m3["optimizer_steps"]==m2["optimizer_steps"] and m1["optimizer_steps"]>0
        pp=work/"ppo.pt";export(other,pp,2,"ppo",parent=sha(bc))
        per={}
        for d in (2,3):
            t=time.monotonic()
            for file,v in ((bc,24),(pp,2),("9962",9962)):
                panel_rows=panel(pool,reg,"pilot-eval",0,64,d,file,v,13)
                assert len(panel_rows)==128 and all(not x["failed"] and np.isfinite(x["luck"]) for x in panel_rows)
            per[d]=time.monotonic()-t
        rtime=read(out/"clock.json")
        margin=1.25
        budget=min(75*60,(rtime["deadline"]-time.time())*.22)
        seconds_per_board=sum(per.values())/64
        # Keep five minutes for consolidation and remote readback within the final reserve.
        boards=min(5000,max(1,int((budget-300)/(margin*seconds_per_board))))
        reserve=300+margin*seconds_per_board*boards
        ppo_stop=min(rtime["start"]+6.75*3600,rtime["deadline"]-reserve)
        lock=dict(protocol=PROTOCOL,locked_time=time.time(),workers=workers,splits=splits,final_boards=boards,final_scenarios_per_arm_depth=boards*2,depths=[2,3],arms=["bc","ppo","9962"],timing_margin=margin,final_projected_seconds=boards*seconds_per_board,final_reserved_seconds=reserve,ppo_stop=ppo_stop,ppo_depth3_games=8 if timings["mixed"]["seconds"]>2*timings["d2"]["seconds"] else 16,bc_games_target=min(10000,int((105*60)/max(1,bct)*len(rows))),bc_max_updates=20000,monitor_every_seconds=900,bc_lr=.0003,bc_value_weight=1,bc_gradient_clip=1,bc_batch=1024,bc_sampling="uniform shuffled genuine decision rows, joint acting-player outcomes",ppo_lr=3e-5,seed=MASTER,final_subset="first N iid procedural draws in the precommitted final namespace",selection="equally weighted dev depth-2/3 win rates, top three monitored plus final on disjoint larger panel, ties earlier",bc_selection="lowest teacher validation excess CE, exact ties resolved by matched depth-2 monitor win rate",calibration="model-specific mean outcome by reached phase and depth on disjoint selection games before final",beta="9962 only, 500 distinct luck boards both seats per depth, OLS intercept",bootstrap="5000 paired whole-board resamples, 2.5 and 97.5 percentiles")
        receipt=dict(restart_layouts=1088,pids_before=sorted(pids1),pids_after=sorted(pids2),map_generation_per_second=544/tgen,reconstructed=1088,parity=checks,split_overlap=0,bc_complete=pack.meta["games"],bc_seconds=bct,bc_labels=pack.meta["rows"],bc_labels_per_second=pack.meta["rows"]/bct,bc_raw_bytes=sum(os.path.getsize(f) for f in files),bc_pack_bytes=pack.path.stat().st_size,bc_update_seconds=update_t/24,ppo_update_seconds=m1["update_seconds"],ppo_batch_timings=timings,ppo_mixed_decisions_per_second=timings["mixed"]["decisions"]/(timings["mixed"]["seconds"]+m1["update_seconds"]),paired_three_arm_seconds_per_64_boards=per,paired_three_arm_scenarios_per_minute={d:128*60/t for d,t in per.items()},restored_optimizer_matches=True,parent_hash=sha(bc))
        atomic(out/"pilot-receipt.json",receipt);atomic(out/"coverage-lock.json",lock)
        event(out,"coverage_locked",final_boards=boards,estimated_final_minutes=reserve/60,ppo_mixed_decisions_per_second=receipt["ppo_mixed_decisions_per_second"],bc_labels_per_second=receipt["bc_labels_per_second"],**{f"pilot/depth{d}/matched_scenarios_per_minute":128*60/t for d,t in per.items()})
if __name__=="__main__":main(Path(sys.argv[1]))
