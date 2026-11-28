from common import *
import base64,gzip,random,sys
import numpy as np
import torch
import native as n
from native import b
from model import ActionCritic,policy_choices
Q_CACHE={}

def model_at(path):
    if path is None: return None
    if path not in Q_CACHE:
        data=torch.load(path,map_location="cpu",weights_only=True)
        model=ActionCritic(b.MODEL,data.get("depths",[2,3]))
        model.load_state_dict(data["model"]);model.eval().requires_grad_(False)
        if len(Q_CACHE)>=4:Q_CACHE.pop(next(iter(Q_CACHE)))
        Q_CACHE[path]=model
    return Q_CACHE[path]

def qdepth(q,d):
    return d if str(d) in q.heads else 3

def condition(split,d,i):
    # Common permutation and phase/seat assignment across depths for final root pairing.
    namespace="archived" if split=="finalroot" else split
    if namespace=="archived":
        if not hasattr(condition,"archived"):
            with gzip.open(ARCH/"seed-plan.jsonl.gz","rt") as f:
                condition.archived=[json.loads(line) for line in f]
        r=condition.archived[i]
        return r["board"],r["phase"],r["seat"],r["occurrence"]
    key=(split,i//1000)
    if key not in n.tables:
        n.tables[key]=sorted(b.LAYOUTS,key=lambda board:seed(split,"boards",i//1000,board))
    board=n.tables[key][i%1000]
    phase,seat=b.CYCLE[i%6]
    return board,phase,seat,1+seed(split,"index",i)%(6 if phase=="early" else 4)

def enc(x):
    return base64.b64encode(np.asarray(x,np.float32).tobytes()).decode()

def dec(s):
    return np.frombuffer(base64.b64decode(s),np.float32)

def seeds(split,d,i,count,offset=0,purpose="label"):
    return [[seed(split,d,i,purpose,j,k) for k in ("world","chance","planning")] for j in range(offset,offset+count)]

def source_root(split,d,i,policy=None,margin=0.):
    board_id,phase,seat,occ=condition(split,d,i)
    for attempt in range(200):
        episode=seed(split,d,i,attempt,"source")
        opponent=seed(split,d,i,attempt,"source-search")
        game=b.core.make_game(b.LAYOUTS[board_id],episode)
        board=b.board_array(game);batch=b.Batch(n.base,[board],[b.state_array(game)])
        seen=0
        for ply in range(20000):
            s=batch.snapshot()[0]
            if b.winner_rows(batch.snapshot())[0]>=0: break
            if s["turns"]>=1000: raise RuntimeError("nonterminal source turn cap")
            opts=np.flatnonzero(batch.masks()[0]);p=int(s["actor"])
            if len(opts)>1 and p==seat and b.eligible(phase,s,opts):
                seen+=1
                if seen==occ:
                    public=b.pack(b.public_state(s,seat))
                    safe=b.Batch(n.base,[board],[np.frombuffer(public,b.STATE)[0]])
                    assert np.array_equal(safe.masks(),batch.masks()) and np.array_equal(safe.obs([0],[seat]),batch.obs([0],[seat]))
                    return board,public,dict(board=board_id,phase=phase,seat=seat,episode=episode,attempt=attempt,source_ply=ply)
            if len(opts)==1: a=int(opts[0])
            elif p==seat:
                x=batch.obs([0],[seat]); logits=b.MODEL(torch.from_numpy(x))[0][0].numpy()
                vals=None if policy is None else policy(torch.from_numpy(x),qdepth(policy,d)).sigmoid()[0].numpy()
                _,a=policy_choices(logits,opts,vals,margin)
            else:
                a=int(opts[np.argmax(n.scores([board],[s],[opts],[b.step_seed(opponent,ply)])[0])])
            outcome=b.live_outcome(s,board,a,game.random);batch.step([a],[outcome])
    raise RuntimeError("source failed phase eligibility")

def observed(board,public,seat):
    batch=b.Batch(n.base,[board],[np.frombuffer(public,b.STATE)[0]])
    opts=np.flatnonzero(batch.masks()[0]);x=batch.obs([0],[seat])
    logits,old=b.MODEL(torch.from_numpy(x))
    ranked=opts[np.argsort(-logits[0,opts].numpy(),kind="stable")]
    return ranked,x[0],old.sigmoid().item()

def branch(board,public,seat,actions,draws,cutoff):
    val,done=b.simulate(board,public,seat,actions,draws,cutoff=cutoff)
    if not cutoff: assert done.all() and np.isin(val,[0.,1.]).all()
    return val

@torch.inference_mode()
def root_task(job):
    split,d,i,reps=job["split"],job["depth"],job["index"],job["reps"]
    n.depth=d
    before=(n.calls,n.seconds);t0=time.perf_counter()
    policy=model_at(job.get("path"));margin=job.get("margin",0.)
    prior=None
    if job.get("archived"):
        assert d==2 and split=="finalroot"
        with gzip.open(ARCH/"records"/f"{i:04d}.json.gz","rt") as f: prior=json.load(f)
        r=prior["root"];assert condition(split,d,i)[:3]==(r["board"],r["phase"],r["seat"]);board,_=b.replay(r);public=base64.b64decode(r["public_state_b64"])
        meta={k:r[k] for k in ("board","phase","seat","attempt")};meta["episode"]=r["episode_seed"]
    elif "existing" in job:
        old=job["existing"];meta={k:old[k] for k in ("board","phase","seat","attempt","episode")}
        game=b.core.make_game(b.LAYOUTS[meta["board"]],meta["episode"])
        board=b.board_array(game);public=base64.b64decode(old["public"])
    else:
        board,public,meta=source_root(split,d,i,policy if split=="provisional" else None,margin)
    seat=meta["seat"];tick=time.perf_counter_ns()
    ranked,x,oldv=observed(board,public,seat);actions=ranked[:4].astype(int).tolist()
    shared=(time.perf_counter_ns()-tick)/1e6
    if split=="train" and len(ranked)>4 and i%4==0:
        actions.append(int(ranked[4+seed(split,d,i,"outside")%min(4,len(ranked)-4)]))
    tick=time.perf_counter_ns()
    newq=None if policy is None else policy(torch.from_numpy(x[None]),qdepth(policy,d)).sigmoid()[0,actions].tolist()
    qms=(time.perf_counter_ns()-tick)/1e6
    alabel=actions[0]; oldrec=None; qrec=None
    archived_eval_seeds=condition.archived[i]["evaluation"] if prior else None
    if job.get("compare"):
        if prior:
            assert prior["selection"]["candidates"]==actions
            oldrec=prior["selection"]["choices"]["B"];oldms=prior["selection"]["latency_ms"]["B"]
        else:
            oldstart=time.perf_counter_ns()
            val=branch(board,public,seat,actions,seeds(split,d,i,8,purpose="oldlook"),True)
            oldrec=actions[int(val.mean(axis=1).argmax())];oldms=(time.perf_counter_ns()-oldstart)/1e6+shared
        if newq is not None:
            j=int(np.argmax(newq));qrec=actions[j] if newq[j]-newq[0]>margin else alabel
    transfer_q=None;transfer_rec=None;transfer_ms=None
    if job.get("transfer"):
        transferred=model_at(job["transfer"])
        tick=time.perf_counter_ns()
        transfer_q=transferred(torch.from_numpy(x[None]),3).sigmoid()[0,actions].tolist()
        j=int(np.argmax(transfer_q))
        transfer_rec=actions[j] if transfer_q[j]-transfer_q[0]>job["transfer_margin"] else alabel
        transfer_ms=shared+(time.perf_counter_ns()-tick)/1e6
    chosen=actions
    if job.get("selected_only"):
        chosen=list(dict.fromkeys([alabel,oldrec,qrec if qrec is not None else actions[-1]]))
        if transfer_rec is not None and transfer_rec not in chosen:chosen.append(transfer_rec)
    if "target_actions" in job: chosen=job["target_actions"]
    draws=archived_eval_seeds or seeds(split,d,i,reps,job.get("offset",0))
    recorded={}
    missing=[]
    for a in chosen:
        if prior is not None and str(a) in prior["outcomes"]:
            recorded[str(a)]=prior["outcomes"][str(a)][:reps]
        else: missing.append(a)
    if missing:
        val=branch(board,public,seat,missing,draws[:reps],False)
        recorded.update({str(a):v.astype(int).tolist() for a,v in zip(missing,val,strict=True)})
    return dict(**meta,split=split,depth=d,index=i,x=enc(x),public=base64.b64encode(public).decode(),
                actions=actions,actor=alabel,old_v=oldv,old_rec=oldrec,q=newq,q_rec=qrec,
                transfer_q=transfer_q,transfer_rec=transfer_rec,transfer_ms=transfer_ms,
                lat_ms={"actor":shared,"q":shared+qms,"old":oldms if job.get("compare") else None},
                outcomes=recorded,draws=reps,offset=job.get("offset",0),new_continuations=len(missing)*reps,
                search_calls=n.calls-before[0],search_seconds=n.seconds-before[1],wall=time.perf_counter()-t0)

@torch.inference_mode()
def game_task(job):
    split,d,scenes=job["split"],job["depth"],job["scenarios"];n.depth=d
    policy=model_at(job.get("path"));margin=job.get("margin",0.)
    mode=job.get("arms",["actor","critic"])
    states=[];boards=[];seats=[];arms=[];dice=[];theft=[];search=[];ident=[]
    for board_id,seat,rep in scenes:
        root_seed=seed(split,d,board_id,seat,rep,"initial")
        game=b.core.make_game(b.LAYOUTS[board_id],root_seed);board=b.board_array(game);s=b.state_array(game)
        deck=b.np.repeat(np.arange(5),[14,2,2,2,5]).tolist()
        random.Random(seed(split,d,board_id,seat,rep,"deck")).shuffle(deck);s["deck"][:25]=deck
        for arm in mode:
            states.append(s.copy());boards.append(board);seats.append(seat);arms.append(arm);ident.append((board_id,seat,rep))
            dice.append(random.Random(seed(split,d,board_id,seat,rep,"dice")))
            theft.append(random.Random(seed(split,d,board_id,seat,rep,"theft")))
            search.append(seed(split,d,board_id,seat,rep,"planning"))
    seats=np.array(seats);N=len(seats);batch=b.Batch(n.base,boards,states);expected=np.zeros((N,2,5));real=expected.copy()
    roots=np.zeros(N,int);over=roots.copy();opp=roots.copy();rolls=roots.copy()
    trace=hashlib.sha256() if job.get("audit_trace",False) else None
    start=time.perf_counter();before=(n.calls,n.seconds)
    for ply in range(20000):
        ss=batch.snapshot();winner=b.winner_rows(ss);active=np.flatnonzero(winner<0)
        if not len(active):break
        if np.any(ss["turns"][active]>=1000):raise RuntimeError("nonterminal game cap")
        masks=batch.masks();ids=np.full(N,-1,np.int32)
        forced=masks.sum(axis=1)==1; f=active[forced[active]];ids[f]=masks[f].argmax(axis=1)
        choice=active[~forced[active]]; learner=choice[ss["actor"][choice]==seats[choice]]; opposition=choice[ss["actor"][choice]!=seats[choice]]
        if len(learner):
            x=torch.from_numpy(batch.obs(learner,seats[learner]));logits=b.MODEL(x)[0].numpy()
            vals=policy(x,qdepth(policy,d)).sigmoid().numpy() if policy is not None else None
            for j,k in enumerate(learner):
                ranked,a=policy_choices(logits[j],np.flatnonzero(masks[k]),vals[j] if vals is not None and arms[k]=="critic" else None,margin)
                if split=="pilot" and arms[k]=="critic" and vals is None and roots[k]%5==2:a=int(ranked[1])
                ids[k]=a;roots[k]+=1;over[k]+=a!=ranked[0]
        if len(opposition):
            opts=[np.flatnonzero(masks[k]) for k in opposition]
            scores=n.scores([boards[k] for k in opposition],ss[opposition],opts,[b.step_seed(search[k],int(opp[k])) for k in opposition])
            for k,o,score in zip(opposition,opts,scores,strict=True):ids[k]=o[score.argmax()];opp[k]+=1
        assert masks[active,ids[active]].all()
        outcomes=np.full(N,-1,np.int32)
        for k in active:
            outcomes[k]=b.live_outcome(ss[k],boards[k],ids[k],dice[k] if ids[k]==331 else theft[k])
        rolled=np.where(ids==331,outcomes,-1)
        if np.any(rolled>=2) and job.get("luck",True):
            prod=n.payout(batch,rolled);expected+=prod[:,0];real+=prod[:,1];rolls+=rolled>=2
            if job.get("audit"):hand=ss["hand"].copy()
        if trace is not None:
            for a in (ids,outcomes):trace.update(a.tobytes())
            for state in ss:trace.update(b.pack(state))
        batch.step(ids,outcomes)
        if job.get("audit") and np.any(rolled>=2) and job.get("luck",True):
            diff=batch.snapshot()["hand"].astype(int)-hand
            assert np.array_equal(diff[rolled>=2],prod[rolled>=2,1])
    else:raise RuntimeError("nonterminal game step cap")
    rows=[]
    for k,(board,seat,rep) in enumerate(ident):
        R=real[k]-expected[k];L=float(R[seat].sum()-R[1-seat].sum())
        rows.append(dict(board=board,seat=seat,rep=rep,arm=arms[k],win=int(winner[k]==seat),
            luck=L,expected_adv=float(expected[k,seat].sum()-expected[k,1-seat].sum()),
            expected=expected[k].tolist(),residual=R.tolist(),rolls=int(rolls[k]),choices=int(roots[k]),overrides=int(over[k])))
    return dict(split=split,depth=d,games=rows,trace=trace.hexdigest() if trace else None,wall=time.perf_counter()-start,search_calls=n.calls-before[0],search_seconds=n.seconds-before[1])
