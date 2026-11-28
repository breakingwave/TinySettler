"""Recompute published rates from individual games and replay a batch from each arm/depth."""
from protocol import *
import gzip
import math
from collections import defaultdict
from panels import read_rows
from games import initialize,play
def verify(out):
    results=read(out/"results.json");selection=read(out/"selection.json");lock=read(out/"coverage-lock.json");audit=read(out/"split-audit.json")
    assert selection["time"]<min(p.stat().st_mtime for p in (out/"evaluations/final").rglob("*.gz"))
    assert sha(out/"per-game.jsonl.gz")==results["time"]["per_game_sha256"]
    groups=defaultdict(dict)
    with gzip.open(out/"per-game.jsonl.gz","rt") as f:
        for l in f:
            x=json.loads(l);e=x["entry"]
            other=groups[e["depth"],e["index"],e["seat"]]
            assert x["arm"] not in other and (not other or e==next(iter(other.values()))["entry"])
            other[x["arm"]]=x
    assert len(groups)==4*lock["final_boards"]
    checks={}
    for d in (2,3):
        reference=results["strength"][str(d)];beta=reference["beta"]
        complete=[i for i in range(lock["final_boards"]) if all(len(groups[d,i,s])==3 and all(not x["failed"] for x in groups[d,i,s].values()) for s in (0,1))]
        assert len(complete)==reference["complete_boards"]
        sums=defaultdict(list)
        for i in complete:
            for seat in (0,1):
                data=groups[d,i,seat]
                for arm,x in data.items():
                    game_prod=x["residual"];luck=math.fsum(game_prod[seat])-math.fsum(game_prod[1-seat])
                    assert abs(luck-x["luck"])<1e-10
                    sums[arm+"_raw"].append(x["win"]);sums[arm+"_adjusted"].append(x["win"]-beta*luck)
        av={k:math.fsum(a)/len(a) for k,a in sums.items()}
        for m in ("raw","adjusted"):
            for opponent in ("bc","9962"):av["ppo_minus_"+opponent+"_"+m]=av["ppo_"+m]-av[opponent+"_"+m]
        for k,v in av.items():assert abs(v-reference["statistics"][k]["mean"])<1e-10,(d,k)
        count=0
        for arm in ("bc","ppo","9962"):
            block=read_rows(out/"evaluations/final"/arm/f"d{d}"/"00000.jsonl.gz")[:10]
            path,version=("9962",9962) if arm=="9962" else (str(out/selection[arm]["file"]),selection[arm]["version"])
            restored=play(("eval",[r["entry"] for r in block],path,version))
            assert restored==block,(d,arm)
            count+=len(block)
        checks[str(d)]=dict(agreed_rates_and_differences=len(av),terminal_games_replayed=count,paired_boards=len(complete))
    assert max(audit["pairwise_overlap"].values())==0
    atomic(out/"delivery-verification.json",dict(depths=checks,selection_before_final=True,per_game_hash_verified=True,frozen_control_verified=sha(CONTROL)==CONTROL_SHA))
if __name__=="__main__":
    initialize();verify(Path(sys.argv[1]).resolve())
