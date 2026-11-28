from common import *
from collections import defaultdict
import numpy as np
from storage import rows

def coef(data):
    y=np.array([r["win"] for r in data]);L=np.array([r["luck"] for r in data])
    return float(np.mean((y-y.mean())*(L-L.mean()))/L.var()) if L.var()>0 else 0.

def interval(sample):
    return np.quantile(sample,[.025,.975]).tolist()

def score(y,p):
    p=np.clip(p,1e-7,1-1e-7)
    return (p*p+y*(1-2*p),-y*np.log(p)-(1-y)*np.log1p(-p))

def full_records(split,d):
    return [r for block in rows(split,d) for r in block["games"]]

def paired_games(records,beta):
    by=defaultdict(dict)
    for r in records:
        key=(r["board"],r["seat"],r["rep"])
        assert r["arm"] not in by[key];by[key][r["arm"]]=r
    data=defaultdict(list)
    for (board,seat,rep),pair in sorted(by.items()):
        a,c=pair["actor"],pair["critic"]
        data[board].append([a["win"],c["win"],a["win"]-beta*a["luck"],c["win"]-beta*c["luck"],c["win"]-a["win"],c["win"]-a["win"]-beta*(c["luck"]-a["luck"]),a["luck"],c["luck"],a["expected_adv"],c["expected_adv"]])
    ids=sorted(data);assert len({len(data[i]) for i in ids})==1
    return ids,np.array([np.mean(data[i],axis=0) for i in ids])

def boot_matrix(mat,random=892003,nboot=5000):
    rng=np.random.default_rng(random);n=len(mat);out=[]
    for size in range(0,nboot,100):
        ind=rng.integers(n,size=(min(100,nboot-size),n))
        out.append(mat[ind].mean(axis=1))
    return np.concatenate(out)

def game_stats(mat):
    bs=boot_matrix(mat);keys=("actor_raw","critic_raw","actor_adj","critic_adj","raw_gain","adjusted_gain","actor_luck","critic_luck","actor_expected_adv","critic_expected_adv")
    means=mat.mean(axis=0);s=bs.std(axis=0,ddof=1)
    out={k:dict(mean=float(means[i]),ci95=interval(bs[:,i])) for i,k in enumerate(keys)}
    out["se_ratio"]={k:float(s[j]/s[i]) if s[i] else None for k,i,j in [("actor",0,2),("critic",1,3),("gain",4,5)]}
    return out

def value_stats(y,p):
    b,l=score(y,p);bins=[]
    for k in range(10):
        mask=np.clip((10*p).astype(int),0,9)==k
        if mask.any():bins.append(dict(bin=k,n=int(mask.sum()),prediction=float(p[mask].mean()),observed=float(y[mask].mean())))
    return dict(brier=float(b.mean()),log_loss=float(l.mean()),observed=float(y.mean()),mean_v=float(p.mean()),calibration=bins,
                ece=float(sum(t["n"]*abs(t["prediction"]-t["observed"]) for t in bins)/len(y)))

def summarize_roots(data,base):
    result={}
    for phase in ["all","opening","early","late"]:
        rr=[r for r in data if phase=="all" or r["phase"]==phase]; rr.sort(key=lambda r:r["board"])
        assert len({r["board"] for r in rr})==len(rr)
        y=np.array([np.mean(r["outcomes"][str(r["actor"])]) for r in rr])
        preds={k:np.array([f(r) for r in rr]) for k,f in {
            "critic":lambda r:r["q"][0],"prior":lambda r:r["old_v"],"phase":lambda r:base[r["phase"]]}.items()}
        value={k:value_stats(y,p) for k,p in preds.items()}
        comparisons={}
        brier,loss=score(y,preds["critic"])
        for k in ["prior","phase"]:
            bv,lv=score(y,preds[k]);m=np.column_stack([bv-brier,lv-loss]);bs=boot_matrix(m)
            comparisons[k]={key:dict(mean=float(m[:,i].mean()),ci95=interval(bs[:,i])) for i,key in enumerate(["brier_reduction","logloss_reduction"])}
        rankings={}
        for k,field,lat in [("actor","actor","actor"),("lookahead","old_rec","old"),("critic","q_rec","q")]:
            W=np.array([np.mean(r["outcomes"][str(r[field])]) for r in rr]);A=np.array([r[field]!=r["actor"] for r in rr])
            D=W-y;m=np.column_stack([W,D,A]);bs=boot_matrix(m)
            cond=bs[:,1]/np.where(bs[:,2]>0,bs[:,2],np.nan);times=[r["lat_ms"][lat] for r in rr]
            rankings[k]=dict(win=float(W.mean()),gain=float(D.mean()),ci95=interval(bs[:,1]),override=float(A.mean()),on_override=float(D[A].mean()) if A.any() else None,
                on_override_ci95=interval(cond[np.isfinite(cond)]) if np.isfinite(cond).any() else None,latency_ms=np.quantile(times,[.5,.95]).tolist())
        result[phase]=dict(n=len(rr),value=value,value_comparison=comparisons,ranking=rankings)
    return result
