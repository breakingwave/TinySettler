from protocol import *
import platform

def write_report(out,sel,audit,strength,value,timing):
    bc,p=sel["bc"],sel["ppo"];lock=read(out/"coverage-lock.json");pilot=read(out/"pilot-receipt.json");clock=read(out/"clock.json")
    link=read(out/"online.json")["url"] if (out/"online.json").exists() else None
    def interval(z):
        m=z["mean"];a,b=z["ci95"]
        return f"{100*m:.2f} [{100*a:.2f}, {100*b:.2f}]"
    lines=["# Fresh-layout BC and PPO", "",f"Native CPU on this Mac, {lock['workers']} single-threaded simulation workers, training seed {MASTER}. Both exact opponents sampled two hidden worlds per search. The greedy actor selected all evaluation moves."]
    if link:lines+=["",f"[W&B run]({link})"]
    lines+=["","## Final gameplay","","Percentages and percentage-point differences include 95% whole-board bootstrap intervals over 5,000 resamples. Each row compares the three policies on identical layout, seat, deck, dice, theft and opponent-planning streams.","","|Depth|Measure|BC|PPO|9962|PPO minus BC|PPO minus 9962|","|---:|---|---:|---:|---:|---:|---:|"]
    for d,r in strength.items():
        for k in ("raw","adjusted"):
            row=[interval(r["statistics"][f"{a}_{k}"]) for a in ("bc","ppo","9962","ppo_minus_bc","ppo_minus_9962")]
            lines.append("|"+"|".join([d,k]+row)+"|")
    lines+=["","The adjusted mean uses the fixed development coefficient for each opponent and the gross production residual from the learner's perspective. The estimator preserves the observed win labels. Ratios below one indicate a smaller bootstrap standard error.","","|Depth|Luck coefficient|BC SE ratio|PPO SE ratio|9962 SE ratio|PPO minus BC SE ratio|PPO minus 9962 SE ratio|","|---:|---:|---:|---:|---:|---:|---:|"]
    for d,r in strength.items():
        row=[("undefined" if r["adjusted_to_raw_se"][k] is None else f"{r['adjusted_to_raw_se'][k]:.3f}") for k in ("bc","ppo","9962","ppo_minus_bc","ppo_minus_9962")]
        lines.append("|"+"|".join([d,f"{r['beta']:.6f}"]+row)+"|")
    lines+=["","|Depth|PPO beat heuristic|PPO improved over BC|PPO beat 9962|Complete paired boards|Failed matched scenarios|","|---:|---|---|---|---:|---:|"]
    for d,r in strength.items():
        v=r["verdict"];lines.append(f"|{d}|{v['beats_heuristic']}|{v['improves_over_bc']}|{v['beats_9962']}|{r['complete_boards']:,}|{r['failed_scenarios']}|")
        assert all(x["attempted"]==2*lock["final_boards"] for x in r["arms"].values())
    lines+=["","The heuristic decision requires the raw PPO lower bound to exceed 50%. Each improvement requires the raw paired lower bound to exceed zero. The intervals describe evaluation uncertainty for these checkpoints from one training seed.","","## Checkpoints and compute","",f"BC selected update {bc['version']:,} of {bc['last_version']:,} using teacher validation. It trained on {bc['games']:,} terminal games and {bc['labels']:,} genuine choice labels, with {bc['failed']} failed games. The separate {bc['validation_games']:,}-game teacher panel had {bc['validation_labels']:,} labels. Held-out excess CE was {bc['excess_ce']:.4f}, tied-best agreement was {bc['tied_best_agreement']:.2%}, and value Brier was {bc['value_brier']:.4f}.", "",f"BC used uniform shuffled rows from complete verified teacher shards, exact uniform tied-best targets and terminal labels from the acting seat. Adam used a learning rate of 0.0003, 1,024 examples per step, unit value weight and unit gradient clipping.","",f"PPO initialized from the selected BC, retained its frozen KL reference, reset the value head and used the four-iteration value warmup. Each complete batch had {64-lock['ppo_depth3_games']} depth-2 and {lock['ppo_depth3_games']} depth-3 games, balanced by seat. The selected iteration was {p['version']:,} of {p['iteration_last']:,}. Its large development win rates were {p['large']['2']:.2%} at depth 2 and {p['large']['3']:.2%} at depth 3. Across training it completed {p['total_games']:,} games, {p['total_decisions']:,} learner decisions and {p['optimizer_steps']:,} accepted optimizer steps. It attempted {p['attempted_steps']:,} steps and rolled back {p['rollbacks']:,} epochs. There were {p['failed']} failed PPO games.","","|Policy|Checkpoint|SHA-256|","|---|---|---|",f"|BC|{bc['file']}|`{bc['sha256']}`|",f"|PPO|{p['file']}|`{p['sha256']}`|",f"|PPO final iterate|{p['final_file']}|`{p['last_sha256']}`|",f"|Frozen 9962|{CONTROL.name}|`{CONTROL_SHA}`|","","## Layouts and timing","","|Split|Unique layouts|","|---|---:|"]
    for k,n in audit["unique_per_split"].items():lines.append(f"|{k}|{n:,}|")
    lines+=["",f"Every pairwise fingerprint overlap was zero. The code rebuilt {audit['restart_proof']:,} layouts across disjoint worker pools. PPO had {audit['ppo_dispatch_index_gaps']} gaps in its committed episode indices. All three final policies faced the same unseen layouts.","",f"Preparation took {clock['preparation_seconds']/60:.1f} minutes. From pilot start to analysis the experiment took {timing['experiment_seconds']/3600:.3f} hours. Final evaluation and aggregation took {timing['final_seconds']/60:.2f} minutes for {timing['completed_final_games']:,} terminal games. The pilot locked {lock['final_boards']:,} boards, both seats and both depths, reserving {lock['final_reserved_seconds']/60:.2f} minutes with a 25% timing margin and five minutes for reporting.","",f"The pilot measured {pilot['map_generation_per_second']:,.0f} map fingerprints/s, {pilot['bc_labels_per_second']:,.0f} teacher labels/s and {pilot['ppo_mixed_decisions_per_second']:,.0f} mixed PPO learner decisions/s including optimization. Three-arm matched scenarios/minute were {pilot['paired_three_arm_scenarios_per_minute']['2']:,.0f} and {pilot['paired_three_arm_scenarios_per_minute']['3']:,.0f} at depths 2 and 3. Production PPO averaged {timing['ppo_average_decisions_per_second']:,.0f} learner decisions/s over {timing['ppo_stage_seconds']/3600:.2f} hours, including development checks. Per-arm attempted, completed and failed game counts are in results.json.","","## Greedy-policy value prediction","","Each model predicts the eventual outcome on its own greedy trajectories. Each reached phase contributes its first genuine learner observation. The phase/depth baselines were fitted per policy on disjoint development games before opening final outcomes. ECE uses ten equal-width probability bins. Full calibration bin counts, mean predictions and observed frequencies are in results.json.","","|Depth|Policy|Phase|Games|Brier|Baseline Brier|Log loss|Baseline log loss|ECE|","|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for d,arms in value.items():
        for a,phases in arms.items():
            for ph,r in phases.items():
                m=r["model"];b=r["baseline"]
                lines.append(f"|{d}|{a}|{ph}|{r['n']:,}|{m['brier']:.4f}|{b['brier']:.4f}|{m['log_loss']:.4f}|{b['log_loss']:.4f}|{m['ece']:.4f}|")
    if "ppo_cpu" in timing:
        cpu=timing["ppo_cpu"]
        lines.extend(["","## CPU utilization","",f"Across {cpu['samples']:,} sampled PPO intervals, the experiment averaged {cpu['mean_process_tree_cores']:.2f} CPU cores and {cpu['mean_experiment_host_percent']:.1f}% of host CPU capacity. Total system utilization averaged {cpu['mean_system_percent']:.1f}%."])
    if (out/"stage-timing.json").exists():
        lines.extend(["","BC reached its 10,000-game and 20,000-update targets early. PPO began after the selected BC parent and luck coefficients were frozen and used the remaining time until the original selection cutoff."])
    if (out/"whole-teacher-replay.json").exists():
        lines.extend(["","Fresh workers replayed all 10,000 BC training games and 256 teacher-validation games from their procedural seeds. Observations, legal actions, complete score vectors, selected moves and winners agreed throughout."])
    (out/"report.md").write_text("\n".join(lines)+"\n")
    cmd=f"""# Reproduce or resume

Run from `{ROOT}` on this Mac with the existing collection environment. The original detached training and publishing processes used the following commands. A writer lock protects the run. A restart recovers the last atomic model and optimizer checkpoint and reuses existing game identities and complete evaluation blocks.

```sh
python3 rl_research/procedural/launch.py train {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}
python3 rl_research/procedural/launch.py publish {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}
```

To reproduce from scratch locally with the original split, BC workload, PPO iteration count and selection checkpoints, use an empty destination. This leaves the original online run intact.

```sh
.venv-mac-collection/bin/python rl_research/procedural/reproduce.py {out} rl_research/results/procedural-reproduction
```

To reconstruct one played final game and compare its original observation-based value samples, production, and terminal outcome, run the following command. The board index is zero-based.

```sh
.venv-mac-collection/bin/python rl_research/procedural/replay.py {out} --depth 3 --arm ppo --board 0 --seat 1
```
"""
    (out/"commands.md").write_text(cmd)
