from common import *
from storage import dump,rows
from metrics import full_records
import gzip,shlex

def fmt(v):return "—" if v is None else f"{100*v:.2f}"
def ci(item):return f"{fmt(item['mean'])} [{fmt(item['ci95'][0])}, {fmt(item['ci95'][1])}]"
def write_report():
    final=json.loads((OUT/"final.json").read_text());design=json.loads((OUT/"coverage-lock.json").read_text());sel=json.loads((OUT/"selection.json").read_text());url=json.loads((OUT/"publisher.json").read_text())["url"]
    depths=sorted(map(int,final["verdict"]));game_path=OUT/"per-game.jsonl.gz";root_path=OUT/"per-root.jsonl.gz"
    def games():
        for d in depths:
            for r in full_records("finalgame",d):yield dict(depth=d,panel="selected",**r)
        if final["transfer"]:
            for r in full_records("finalgame-transfer",5):yield dict(depth=5,panel="depth3-transfer",**r)
    def roots():
        for d in depths:
            for r in rows("finalroot",d):
                r["delta_q"]=[v-r["q"][0] for v in r["q"]];yield r
    dump(game_path,games());dump(root_path,roots())
    a=[ "# Mac planning critic", "",f"Frozen greedy PPO actor 9962. Native CPU search used two conditional hidden worlds at each opponent decision. The eight-hour budget included all setup, pilots, labeling, fitting and final evaluation. Timed wall time was {final['elapsed_seconds']/3600:.2f} hours through computation of the results. Pre-clock setup was {run_clock()['setup_before_clock_seconds']} seconds. Final evaluation took {final['evaluation_seconds']/60:.1f} minutes.",
        "",f"W&B run [{run_clock()['run_id']}]({url}). See the [coverage and seed lock](coverage-lock.json), [exact-search and production fixtures](receipts/correctness.json), [selected critic](checkpoints/selected-primary.pt), [deployment manifest](deployment.json), [per-game results](per-game.jsonl.gz), [per-root decisions and continuations](per-root.jsonl.gz), and [full metrics](final.json).",
        "", "## Full games", "", "Rates are percentages. Paired gains are percentage points. Brackets give 95% whole-board bootstrap intervals.", "",
        "| Opponent | Matched scenarios | Greedy raw | Selected raw | Greedy adjusted | Selected adjusted | Raw gain | Adjusted gain | Verdict |","|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for d in map(str,depths):
        g=final["games"][d];a.append("| "+" | ".join([d,str(final["counts"][d]["completed_pairs"])]+[ci(g[k]) for k in ("actor_raw","critic_raw","actor_adj","critic_adj","raw_gain","adjusted_gain")]+[final["verdict"][d]])+" |")
    g=final["games"]["equal_primary"];a.append("| Equal depths 2 and 3 | — | "+" | ".join(ci(g[k]) for k in ("actor_raw","critic_raw","actor_adj","critic_adj","raw_gain","adjusted_gain"))+" | — |")
    if final["transfer"]:
        g=final["transfer"]["games"];a.append("| Depth 5 using depth-3 head | "+str(final["transfer"]["pairs"])+" | "+" | ".join(ci(g[k]) for k in ("actor_raw","critic_raw","actor_adj","critic_adj","raw_gain","adjusted_gain"))+" | Exploratory transfer |")
    a+=["","## Value prediction","","Brier and log loss use raw binary terminal wins after the greedy move. The phase baseline uses rates fitted on separate development roots. Calibration bins and paired improvement intervals are in the full metrics file.","","| Depth | Phase | Roots | Brier, new / old / phase | Log loss, new / old / phase | New mean prediction / observed | New calibration error |","|---|---|---:|---|---|---|---:|"]
    for d in map(str,depths):
        for phase,r in final["roots"][d].items():
            v=r["value"];a.append(f"| {d} | {phase} | {r['n']} | "+" / ".join(f"{v[k]['brier']:.4f}" for k in ("critic","prior","phase"))+" | "+" / ".join(f"{v[k]['log_loss']:.4f}" for k in ("critic","prior","phase"))+f" | {fmt(v['critic']['mean_v'])} / {fmt(v['critic']['observed'])} | {fmt(v['critic']['ece'])} |")
    a+=["","## Single-decision ranking","","Each distinct recommendation received 32 matched terminal continuations. Depth 2 reused the previously reported archived decision panel and its independent outcome seeds. Depths 3 and 5 used fresh source games. Depth-2 lookahead latency is the archived measurement. New action-score times include candidate ranking and the value pass. The complete root files include candidate scores, actions, seeds by manifest reference, and every terminal outcome.","","| Depth | Phase | Selector | Gain, pp [95% interval] | Override, % | Gain on overrides, pp | Median / p95 decision time, ms |","|---|---|---|---:|---:|---:|---:|"]
    for d in map(str,depths):
        for phase,r in final["roots"][d].items():
            for k,s in r["ranking"].items():
                a.append(f"| {d} | {phase} | {k} | {ci(dict(mean=s['gain'],ci95=s['ci95']))} | {fmt(s['override'])} | {fmt(s['on_override'])} | {s['latency_ms'][0]:.4f} / {s['latency_ms'][1]:.4f} |")
    a+=["","## Production luck","","Coefficients came from separate greedy development games. Expected production and realized-minus-expected residuals remain available for both seats and all five resources on every game row. The adjustment is unclipped.","","| Depth | Development games | Coefficient | Mean luck, greedy / selected | Expected production advantage, greedy / selected | Adjusted/raw SE, greedy / selected / gain |","|---|---:|---:|---:|---:|---:|"]
    for d in map(str,depths):
        g=final["games"][d];c=json.loads((OUT/"receipts"/f"beta-{d}.json").read_text())
        a.append(f"| {d} | {c['games']} | {c['beta']:.6f} | {g['actor_luck']['mean']:.3f} / {g['critic_luck']['mean']:.3f} | {g['actor_expected_adv']['mean']:.3f} / {g['critic_expected_adv']['mean']:.3f} | "+" / ".join(f"{g['se_ratio'][k]:.3f}" if g['se_ratio'][k] is not None else "—" for k in ("actor","critic","gain"))+" |")
    a+=["","## Collection and selection","",f"Selected {sel['variant']} with override margin {sel['margin']:.2f} after {sel['steps']:,} primary updates. Both variants received the same raw labels and minibatches after the fork. Primary SHA-256 is `{sel['sha256']}`. The depth-5 arm is exploratory. Each deployment verdict uses the predeclared raw paired interval and, where applicable, held-out value comparisons.",
        "","| Depth | Train roots | Train continuations | Dev roots | Test roots | Newly simulated / total scored test continuations | Fewer than four candidates | Scheduled / completed / failed pairs |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i in depths:
        d=str(i);c=final["counts"][d]
        t=sel["actual_roots"].get(d,sel.get("depth5",{}).get("training_roots",0))
        count=sel["continuations"].get(d)
        if count is None:count=sum(r["new_continuations"] for r in rows("d5train",5))
        a.append(f"| {i} | {t:,} | {count:,} | {design['dev_roots_per_primary'] if i!=5 else sel['depth5'].get('development_roots',120)} | {c['completed_roots']} | {c['fresh_continuations']:,} / {c['total_scored_continuations']:,} | {c['fewer_than_four']} | {c['scheduled_pairs']} / {c['completed_pairs']} / {c['failed_pairs']} |")
    limit=OUT/"worker-limit.json"
    if limit.exists():
        conf=json.loads(limit.read_text());a+=["",f"The pilot used ten workers. The production pool changed to {conf['workers']} single-threaded workers at minute {conf['changed_at_elapsed_seconds']/60:.1f} at the user's request. The original coverage and seed lock remained in force."]
    a+=["",f"Outside-top-four training support spanned {sel['outside_top4']['2']:,} depth-2 roots and {sel['outside_top4']['3']:,} depth-3 roots. The evaluation candidates always used the actor-ranked top four or all legal actions when fewer were available.","","## Timing and replay","",
        f"The timing pilot projected {design['projected_final_seconds_with_25pct_margin']/60:.1f} minutes for final evaluation including a 25% margin. Its matched-scenario rates were "+", ".join(f"{design['pilot'][str(d)]['paired_scenarios_per_min']:,.0f}/min at depth {d}" for d in (2,3,5))+". The [pilot files](pilots) contain completion counts, phase-specific throughput and search latencies. The board-level bootstrap used 5,000 resamples shared across arms and primary depths.",
        "", "The [reproduction commands](commands.md) use the original clock and run ID for resumption. The [scoring example](scoring-example.json) returns the learner's greedy value and deltas for each candidate. For unknown opponent depth, call the scorer separately for each supported depth.",""]
    (OUT/"report.md").write_text("\n".join(a))
    source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*") if p.suffix in (".py",".cpp")}
    atomic(OUT/"deployment.json",dict(actor=design["actor"],actor_sha256=design["actor_sha256"],opponents=design["opponents"],inputs=source_files,selection=sel["path"],primary_sha256=sel["sha256"],primary_margin=sel["margin"],depth5=sel.get("depth5",{}).get("path"),verdict=final["verdict"],fullgame_seeds_sha256=design["game_seeds_sha256"],root_seeds_sha256=design["root_seeds_sha256"],output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (game_path,root_path,OUT/"final.json")}))
if __name__=="__main__":write_report()
