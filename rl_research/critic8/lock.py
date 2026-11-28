"""Freeze the panel using only timings, sample counts and deterministic source identities."""
from common import *
import numpy as np
from storage import dump,game_boards
import native as n
from native import b

def pilot(name):
    return json.loads((OUT/"pilots"/(name+".json")).read_text())

def rate(d):
    g=pilot("game"+str(d));assert g["complete"]
    return sum(x["pairs"] for x in g["rows"])/g["wall"]

def root_time(d,reps):
    p=pilot("root"+str(reps)+str(d))
    return p["wall"]/p["completed"] if p["complete"] else float("inf")

def main():
    n.initialize()
    prior=json.loads((ARCH/"design.json").read_text());spec=json.loads((b.RUN/"launch.json").read_text())
    for rel,h in spec["source_sha256"].items():assert b.sha((b.RUN/"source"/rel).read_bytes())==h
    assert b.sha((REPO/prior["checkpoint"]).read_bytes())==prior["checkpoint_sha256"]
    assert json.loads((OUT/"receipts/correctness.json").read_text())["hidden_world_invariance"] and pilot("audit")["complete"]
    actors={str(d):n.opponent(d) for d in [2,3,5]}
    costs={str(d):{} for d in [2,3,5]}
    for d in [2,3,5]:
        game=pilot("game"+str(d));lat=pilot("lat"+str(d));r8=pilot("root8"+str(d))
        vals=costs[str(d)]
        vals["paired_scenarios_per_min"]=60*rate(d);vals["completed_game_pairs"]=sum(r["pairs"] for r in game["rows"])
        vals["phase"]={}
        for phase in b.PHASES:
            pts=[1000*r["wall"] for r in lat["rows"] if r["phase"]==phase]
            rs=[r for r in r8["rows"] if r["phase"]==phase]
            total_cpu=sum(r["wall"] for r in r8["rows"])
            apportioned=r8["wall"]*sum(r["wall"] for r in rs)/total_cpu if total_cpu else 0
            vals["phase"][phase]=dict(search_median_ms=float(np.median(pts)),search_p95_ms=float(np.quantile(pts,.95)),
                labels_per_second=sum(r["new_continuations"] for r in rs)/apportioned if apportioned else None,measured_roots=len(rs))
        vals["root8_completed"]=r8["completed"];vals["root8_scheduled"]=r8["total"];vals["root8_seconds"]=r8["wall"]
    primary_seconds=1.25*sum(10000/rate(d)+1000*root_time(d,32) for d in [2,3])
    assert primary_seconds<8100
    budget5=2880
    # Never attribute a fast partial game or a timed-out search to exact play.
    panel5=256 if 1.25*(256*2/rate(5))<budget5 and primary_seconds+1.25*256*2/rate(5)<8100 else 128
    admit=1.25*panel5/rate(5)<budget5 and primary_seconds+1.25*panel5/rate(5)<8100
    d5roots=root_time(5,8)
    dev_p=OUT/"pilots/root165.json"
    devcost=root_time(5,16) if dev_p.exists() else float("inf")
    # Protect primary collection, matched fitting, development, adaptive repeats, and the full final reservation.
    primary_cost=root_time(2,8)+root_time(3,8)
    train5_est=1.25*(1000*d5roots+180*devcost)
    available=20700-elapsed()-1.25*60000*primary_cost-3600
    train5=admit and train5_est<min(5400,available)
    probe5=90 if admit and primary_seconds+1.25*(512/rate(5)+90*4*d5roots)<8100 else 0
    final_sec=primary_seconds+(1.25*panel5*(2 if train5 else 1)/rate(5) if admit else 0)
    final_sec+=1.25*probe5*4*d5roots if probe5 else 0
    assert final_sec<8100
    # Fix targets conservatively using measured mixed-phase costs, reserving fitting and development time.
    target=min(115200, max(1200,int((20700-elapsed()-3600-(train5_est if train5 else 0))/(1.25*primary_cost)//120)*120))
    design=dict(clock=run_clock(),backend="native CPU",workers=10,actor=prior["checkpoint"],actor_sha256=prior["checkpoint_sha256"],
        actor_decompressed=prior["decompressed_sha256"],opponents=actors,boards_sha256=prior["board_manifest_sha256"],
        archived_seed_sha256=prior["seeds_sha256"],archived_exclusions=str(ARCH/"EVALUATION_ONLY.json"),
        master=MASTER,seed_prefixes=TAGS,seed_algorithm="(split prefix << 48) | first 48 bits SHA256 compact JSON [master,split,*tokens]",
        exclusion="All descendants including source retries stay in their split. Training whitelist train, provisional, and matched repeats on the same training root; depth-5 train separate.",
        no_50min_results=True,pilot=costs,
        projected_final_seconds_with_25pct_margin=final_sec,primary_final_seconds_with_25pct_margin=primary_seconds,
        reserved_final_minutes=135,training_unique_target_per_primary=target,dev_roots_per_primary=1500,dev_reps=16,dev_beta_games_per_primary=1000,dev_selector_scenarios_per_primary=1000,
        provisional_per_primary=3600,uncertain_roots_per_primary=3600,extra_repeats=16,final_roots_per_primary=1000,final_shared_futures=32,
        fullgame_reps_primary=5,fullgame_scenarios_primary=10000,depth5_games=admit,depth5_train=train5,depth5_scenarios=panel5 if admit else 0,
        depth5_train_roots=1000 if train5 else 0,depth5_dev_roots=180 if train5 else 0,depth5_root_probe_count=probe5,
        depth5_projected_training_seconds=1.25*(1000*d5roots+180*devcost) if np.isfinite(d5roots+devcost) else None,
        depth5_beta="independent 256 greedy development games" if admit else None,depth5_testing_seconds_128_pairs_margin=1.25*128/rate(5),
        selection="equal mean of depth 2/3 single-root development gains; within 0.0025 prefer lower override rate then head-only. Dev full-game safety veto only if upper 95% pooled raw gain <0; if all vetoed select original top dev critic for locked assessment and retain actor fallback.",
        depth5_rule="use primary margin with depth-3 predictions for transfer; if trained, separate depth-5 head only with primary encoder frozen, select depth-5 margin on depth-5 dev.",
        deploy="rerank only if raw paired gain 95% board-bootstrap lower bound >0 for that depth; else board value only if both Brier reductions have positive lower 95% bounds over old value and dev-fitted phase baseline, and log loss improves over both.",
        development="source games and paired branch outcomes keyed by split, depth, root, purpose and attempt; both model variants see identical updates after fork",
        final_game_seeds="final-game-seeds.jsonl.gz",final_root_seeds="final-root-seeds.jsonl.gz",archive_public="existing depth-2 panel had previously been reported; evaluations use original independent labels exclusively.",
        bootstrap="5000 paired whole-board resamples; equal board weight, identical bootstrap indices across depths for the primary mean")
    from sim import condition,seeds
    roots=[]
    for d in [2,3]+([5] if probe5 else []):
        for i in range(probe5 if d==5 else 1000):
            board,phase,seat,occ=condition("finalroot",d,i)
            roots.append(dict(depth=d,index=i,board=board,phase=phase,seat=seat,occurrence=occ,
                source="archived" if d==2 else seed("finalroot",d,i,0,"source"),
                evaluation=condition.archived[i]["evaluation"] if d==2 else seeds("finalroot",d,i,32)))
    dump(OUT/design["final_root_seeds"],roots)
    games=[]
    for d in [2,3]+([5] if admit else []):
        for board in game_boards("finalgame")[:1000 if d!=5 else panel5//2]:
            for seat in (0,1):
                for rep in range(5 if d!=5 else 1):
                    games.append(dict(depth=d,board=board,seat=seat,rep=rep,**{tag:seed("finalgame",d,board,seat,rep,tag) for tag in ("initial","deck","dice","theft","planning")}))
    dump(OUT/design["final_game_seeds"],games)
    design["game_seeds_sha256"]=digest(games);design["root_seeds_sha256"]=digest(roots)
    design["locked_elapsed_seconds"]=elapsed()
    assert not (OUT/"coverage-lock.json").exists()
    atomic(OUT/"coverage-lock.json",design)
    event("coverage_locked",**{"design/target_pairs_per_primary":10000,"design/target_roots_per_primary":1000,"design/primary_train_quota":target,
        "design/d5_train":bool(train5),"design/d5_pairs":design["depth5_scenarios"],"design/projected_final_minutes":final_sec/60,"design/final_seed_hash":design["game_seeds_sha256"],
        **{f"pilot/depth{d}/pairs_per_min":rate(d)*60 for d in (2,3,5)}})
    print(json.dumps({k:design[k] for k in ("training_unique_target_per_primary","depth5_train","depth5_scenarios","depth5_projected_training_seconds","projected_final_seconds_with_25pct_margin")}),flush=True)
if __name__=="__main__":main()
