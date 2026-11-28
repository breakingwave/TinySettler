"""Verify completed records, export the benchmark, and compute paired board-bootstrap intervals."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import benchmark as b
from run import DEFAULT, dump_gz
from rl_research.bc_alpha_ppo.storage import atomic_json


def analyze(rows, name, bootstrap_seed):
    n = len(rows)
    p = np.array([[np.mean(r["outcomes"][str(r["selection"]["choices"][s])])
                   for s in "ABC"] for r in rows])
    recs = np.array([[r["selection"]["choices"][s] for s in "ABC"] for r in rows])
    times = np.array([[r["selection"]["latency_ms"][s] for s in "ABC"] for r in rows])
    # Resample whole boards (all common seeds and actions together), preserving the design strata.
    rng = np.random.default_rng(bootstrap_seed)
    groups = {}
    for i,r in enumerate(rows):
        groups.setdefault((r["root"]["phase"],r["root"]["seat"]),[]).append(i)
    count = Counter(len(r["selection"]["candidates"]) for r in rows)
    metrics = dict(roots=n,seat0=sum(r["root"]["seat"]==0 for r in rows),
        seat1=sum(r["root"]["seat"]==1 for r in rows),candidate_counts=dict(sorted(count.items())),
        fewer_than_four=sum(v for k,v in count.items() if k<4),
        terminal_continuations=sum(sum(map(len,r["outcomes"].values())) for r in rows),
        selection_branches=sum(8*len(r["selection"]["candidates"]) for r in rows),selectors={})
    difference = p-p[:,0:1]
    disagreement = recs!=recs[:,0:1]
    mean_draws, conditional_draws = [], []
    for _ in range(100):
        ix = np.concatenate([rng.choice(g,size=(100,len(g)),replace=True) for g in groups.values()],axis=1)
        d = difference[ix].sum(axis=1)
        ndis = disagreement[ix].sum(axis=1)
        mean_draws.append(d/n)
        cond = np.full(d.shape,np.nan)
        np.divide(d,ndis,out=cond,where=ndis>0)
        conditional_draws.append(cond)
    intervals = np.quantile(np.concatenate(mean_draws),[.025,.975],axis=0)
    conditional = np.concatenate(conditional_draws)
    for i,s in enumerate("ABC"):
        dis = disagreement[:,i]
        conditional_ci = np.nanquantile(conditional[:,i],[.025,.975]).tolist() if dis.any() else None
        metrics["selectors"][s]=dict(win_probability=float(p[:,i].mean()),
            paired_gain=float(difference[:,i].mean()),gain_ci95=intervals[:,i].tolist(),
            disagreements=int(dis.sum()),disagreement_rate=float(dis.mean()),
            gain_on_disagreements=float(difference[dis,i].mean()) if dis.any() else None,
            disagreement_gain_ci95=conditional_ci,latency_median_ms=float(np.median(times[:,i])),
            latency_p95_ms=float(np.quantile(times[:,i],.95)))
    return metrics


def csv_write(path, rows):
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path,"wt",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


def hashes(out,design,records):
    import torch,io
    raw=gzip.decompress((b.REPO/design["checkpoint"]).read_bytes())
    assert b.sha(raw)==design["decompressed_sha256"]
    weights=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)["model"]
    def weights_hash(prefixes):
        return b.core.digest([(k,list(t.shape),str(t.dtype),b.sha(t.contiguous().numpy().tobytes()))
                              for k,t in sorted(weights.items()) if k.startswith(prefixes)])
    return dict(checkpoint_file_sha256=design["checkpoint_sha256"],checkpoint_contents_sha256=b.sha(raw),
        actor_with_shared_trunk_sha256=weights_hash(("body.","policy.")),
        critic_with_shared_trunk_sha256=weights_hash(("body.","value.")),
        opponent_sha256=design["opponent_sha256"],native_kernel_source_sha256=design["native_source_sha256"],
        board_manifest_sha256=design["board_manifest_sha256"],canonical_seed_plan_sha256=design["seeds_sha256"],
        actual_source_games_sha256=b.core.digest([[r["root"]["board"],r["root"]["episode_seed"],
                                                 r["root"]["source_opponent_seed"]] for r in records]),
        on_disk_seed_plan_uncompressed_sha256=b.sha(gzip.decompress((out/"seed-plan.jsonl.gz").read_bytes())),
        results_excluding_timing_sha256=b.core.digest([dict(root=r["root"],outcomes=r["outcomes"],
            selection={k:v for k,v in r["selection"].items() if k!="latency_ms"}) for r in records]))


def fmt_pct(v):
    return f"{100*v:.2f}%"


def pp(v):
    return f"{100*v:+.2f}"


def write_report(out,summary,design):
    m=summary["groups"]["all"]
    pilot=summary["timing"]["pilot"]
    full=summary["timing"]["full"]
    fields=["# Frozen PPO critic decision benchmark","",
        f"Checkpoint {design['iteration']:,} had the highest win rate of the nine PPO checkpoints evaluated on the common 10,000-game panel. Its shared-trunk actor and critic were frozen throughout. The opponent was {design['opponent_name']} with depth two and two sampled worlds, running on native Mac CPU.","",
        f"The benchmark contains {m['roots']:,} learner decisions, one per fixed training board, and {m['terminal_continuations']:,} terminal label continuations, using seeds independent of move selection. The learner played each seat on 500 boards. Exactly {m['fewer_than_four']} roots had fewer than four legal actions (183 had two and 183 had three). The 32 common outcome samples per distinct recommendation were reused wherever selectors agreed. The critic used a separate {m['selection_branches']:,} short selection branches. Validation reruns are excluded from these counts.","",
        "| Phase | Selector | Roots | Win probability | Gain vs actor, pp (95% CI) | Disagreement | Gain on disagreements, pp | Median / p95 latency, ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    labels={"all":"All","opening":"Opening","early":"Early economy","late":"Late game"}
    for phase,group in summary["groups"].items():
        for s,d in group["selectors"].items():
            a,z=d["gain_ci95"]
            conditional=pp(d["gain_on_disagreements"]) if d["gain_on_disagreements"] is not None else "—"
            fields.append(f"| {labels[phase]} | {dict(A='Greedy actor',B='Critic',C='AlphaBeta control')[s]} | {group['roots']} | {fmt_pct(d['win_probability'])} | {pp(d['paired_gain'])} [{pp(a)}, {pp(z)}] | {fmt_pct(d['disagreement_rate'])} | {conditional} | {d['latency_median_ms']:.3f} / {d['latency_p95_ms']:.3f} |")
    fields.extend(["","Each estimate changes one move. All subsequent genuine learner moves use the frozen greedy actor. The primary estimates average the balanced benchmark mixture on familiar layouts. Intervals are pointwise 95% percentiles from 10,000 stratified, paired whole-board bootstrap draws. Gain on disagreements conditions on roots where the selector changed the actor’s move. Catan chance and hidden worlds introduce Monte Carlo uncertainty.","",
        "## Root and selector protocol","",
        "A seeded board permutation and six-step phase/seat cycle were fixed before scoring. Opening uses a genuine setup settlement or road. Early economy requires the normal post-roll prompt, a public leader at four VP or fewer, and at least one legal build, purchase or trade. Late game starts when either player has at least seven public VP outside setup. A seeded occurrence index selects the first through fourth eligible decision (first through sixth for early economy). A fresh game is tried on the same board and seat if necessary. Selection uses no eventual game result.","",
        "Each selector receives the frozen actor’s top four legal actions, or all available legal actions. Tied policy logits use the lowest action ID. B forces each move on eight shared draws and averages terminal win indicators or the sigmoid value at the next nonforced learner choice. Critic ties use actor rank. C uses the pinned depth-two scores over exactly those candidates and breaks ties by lowest action ID. Forced actions are executed directly. Terminal detection precedes value lookup, including when the opponent wins before the learner gets another choice.","",
        "Root generation runs on a physical game. Selector inputs strip opponent card types, age flags and deck order, retaining own cards and public counts. The pinned belief sampler redraws the remaining deck and opponent hand conditional on purchases, public plays, eligibility and historical nonterminal VP constraints. Branch sampling uses a fresh world, chance stream and opponent planning stream shared by replicate across actions. Evaluation has its own seed family. Prefix traces and source RNG seeds are stored for audit only. No future source RNG reaches a selector.","",
        "Latency is per-root wall time on one single-threaded worker under ten-way load, including the shared observation, action ranking and candidate construction for each selector. Independent label rollouts and root collection are excluded. B batches that root’s candidate samples. The absolute latencies depend on hardware and concurrency.","",
        "## Pilot and integrity","",
        f"The initial 64-root pass completed {pilot['timed_continuations']:,} continuations in {pilot['wall_seconds']:.2f} s ({pilot['roots_per_second']:.2f} roots/s, {pilot['continuations_per_second']:.1f} continuations/s). Independent checks and repeats took another {pilot['verification_seconds']:.2f} s. The remaining-root ETA reported before scaling was {pilot['remaining_estimate_seconds']:.1f} s. The remaining {full['completed_roots']} roots took {full['wall_seconds']:.2f} s.","",
        "The pilot replayed all 64 prefixes in the reference engine, compared legal masks and seat-specific observations, perturbed hidden worlds, checked root immutability and reproduced all scores, recommendations and terminal outcomes. Six phase/seat cases also used the separate Python AlphaBeta and simulator to check candidate scores, next-decision values and terminal labels. Controlled immediate-win and opponent-win fixtures covered both learner seats.","",
        "The holdout manifest covers all source episodes, retries and descendant branches. The dedicated 64-bit seed prefixes are disjoint from training’s 60-bit seeds. The benchmark is stored outside training inputs. The current PPO batch preparation rejects source or planning seeds in the reserved families, including explicitly marked evaluation-only records. The independently sampled continuations are a separate diagnostic from the reserved policy final panel.","",
        "## Reproduction","",
        "From the TinySettler project root, run the following commands. A fresh output directory recreates the benchmark and measures new timings.","","\u0060\u0060\u0060sh",
        ".venv-mac-collection/bin/python rl_research/critic_benchmark/run.py pilot --out /private/tmp/tinysettler-critic-reproduction",
        ".venv-mac-collection/bin/python rl_research/critic_benchmark/run.py full --out /private/tmp/tinysettler-critic-reproduction",
        ".venv-mac-collection/bin/python rl_research/critic_benchmark/report.py --out /private/tmp/tinysettler-critic-reproduction",
        "\u0060\u0060\u0060","",
        "Replay one saved root and compare all three recommendations and all terminal outcomes using the command below (board 0 shown).","","\u0060\u0060\u0060sh",
        ".venv-mac-collection/bin/python rl_research/critic_benchmark/replay.py --board 0","\u0060\u0060\u0060","",
        "Saved data include [replayable roots](roots.jsonl.gz), [candidate scores and all critic samples](candidates.csv.gz), [recommendations and timings](recommendations.csv), [per-replicate terminal outcomes](outcomes.csv.gz), the [seed plan](seed-plan.jsonl.gz), and [training exclusions](training-exclusions.jsonl.gz). Detailed subgroup counts and conditional intervals are in [summary.json](summary.json). See [hashes.json](hashes.json), [holdout manifest](EVALUATION_ONLY.json) and [pilot receipt](pilot.json)."])
    (out/"report.md").write_text("\n".join(fields)+"\n")


def main(out):
    design=json.loads((out/"design.json").read_text())
    with gzip.open(out/"seed-plan.jsonl.gz","rt") as f:
        plan=[json.loads(line) for line in f]
    assert b.core.digest(plan)==design["seeds_sha256"]
    with_list=[json.load(gzip.open(p,"rt")) for p in sorted((out/"records").glob("*.json.gz"))]
    assert len(with_list)==len(plan)==len({r["root"]["board"] for r in with_list})==1000
    actions,choices,outcomes,exclusions=[],[],[],[]
    actual_source_seeds=set()
    for job,r in zip(plan,with_list,strict=True):
        root,s,user_out=r["root"],r["selection"],r["outcomes"]
        assert (root["index"],root["board"],root["phase"],root["seat"]) == (job["index"],job["board"],job["phase"],job["seat"])
        cands=s["candidates"]
        assert len(cands)==len(set(cands))==min(4,len(s["legal"])) and len(cands)>=2 and set(cands)<=set(s["legal"])
        assert s["choices"]["A"]==cands[0] and set(map(int,user_out))==set(s["choices"].values())
        assert s["choices"]["B"]==cands[int(np.argmax(s["critic_means"]))]
        assert s["choices"]["C"]==min(a for a,v in zip(cands,s["heuristic_scores"]) if v==max(s["heuristic_scores"]))
        base=dict(board=root["board"],phase=root["phase"],learner_seat=root["seat"])
        for attempt in range(root["attempt"]+1):
            ep=b.seed("source",root["board"],attempt,"game")
            op=b.seed("source",root["board"],attempt,"opponent")
            assert ep not in actual_source_seeds
            actual_source_seeds.add(ep)
            exclusions.append(dict(**base,attempt=attempt,source_seed=ep,opponent_seed=op,exclude_all_descendants=True))
        assert ep==root["episode_seed"] and op==root["source_opponent_seed"]
        for i,a in enumerate(cands):
            v=np.array(s["critic_samples"][i])
            terminal=np.array(s["critic_terminal"][i],bool)
            assert len(v)==8 and v.min()>=0 and v.max()<=1 and np.isin(v[terminal],[0,1]).all()
            assert s["critic_means"][i]==v.mean()
            actions.append(dict(**base,rank=i+1,action=a,action_name=str(b.core.TABLE[a]),logit=s["actor_logits"][i],
                critic_mean=v.mean(),heuristic_score=s["heuristic_scores"][i],critic_samples=json.dumps(v.tolist()),
                terminal_flags=json.dumps(terminal.astype(int).tolist())))
        for sel,a in s["choices"].items():
            choices.append(dict(**base,selector=sel,action=a,latency_ms=s["latency_ms"][sel],wins=sum(user_out[str(a)]),n=32))
        for a,vals in user_out.items():
            assert len(vals)==32 and set(vals)<={0,1}
            for i,(world,chance,opponent) in enumerate(job["evaluation"]):
                outcomes.append(dict(**base,action=int(a),replicate=i,learner_win=vals[i],
                                     world_seed=world,chance_seed=chance,opponent_seed=opponent))
    dump_gz(out/"roots.jsonl.gz",[dict(evaluation_only=True,**r["root"]) for r in with_list])
    csv_write(out/"candidates.csv.gz",actions)
    csv_write(out/"recommendations.csv",choices)
    csv_write(out/"outcomes.csv.gz",outcomes)
    dump_gz(out/"training-exclusions.jsonl.gz",exclusions)
    groups={"all":analyze(with_list,"all",2026111804)}
    for i,phase in enumerate(b.PHASES):
        groups[phase]=analyze([r for r in with_list if r["root"]["phase"]==phase],phase,2026111805+i)
    assert groups["all"]["seat0"]==groups["all"]["seat1"]==500
    assert len(outcomes)==groups["all"]["terminal_continuations"]==sum(groups[k]["terminal_continuations"] for k in b.PHASES)
    digest=hashes(out,design,with_list)
    atomic_json(out/"hashes.json",digest)
    summary=dict(groups=groups,source_games=len(exclusions),seed_namespace=b.NAMESPACE,
        bootstrap=dict(draws=10000,seed_all=2026111804,unit="board",strata=["phase","seat"]),
        timing={k:json.loads((out/f"{k}.json").read_text()) for k in ("pilot","full")})
    atomic_json(out/"summary.json",summary)
    write_report(out,summary,design)
    print(json.dumps(groups["all"],indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=DEFAULT)
    main(ap.parse_args().out.resolve())
