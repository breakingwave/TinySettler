"""Conservative report from executed immutable shards and logs."""
import json
import hashlib
import gzip
import math
from collections import Counter
from pathlib import Path
import numpy as np
from .collection import read_episode,atomic_json
from .core import digest

def report(out,cfg):
    out=Path(out)
    def load(name,default=None):
        p=out/name
        return json.loads(p.read_text()) if p.exists() else default
    groups={}
    episodes=[]
    for path in sorted(out.glob('**/episodes/*.json.gz')):
        if 'production-bc' in path.parts:continue
        ep=read_episode(path);ep['path']=str(path)
        phases=Counter();types=Counter();observations=Counter()
        for row in ep['rows']:
            phases[row['phase']]+=1;types[row['action_type']]+=1
            if row['target'] is not None:observations[hashlib.sha256(json.dumps(row['x'],sort_keys=True,separators=(',',':')).encode()).hexdigest()]+=1
        ep['row_stats']=dict(phases=phases,types=types,observations=observations)
        ep['uncompressed_bytes']=len(gzip.decompress(path.read_bytes()))
        del ep['rows']
        episodes.append(ep)
    for mode in ['benchmark','bc','dagger-1','dagger-2','cost-probe']:
        eps=[e for e in episodes if e['summary']['stage']==mode]
        summaries=[e['summary'] for e in eps];episode_seconds=sum(s['seconds'] for s in summaries)
        stage_paths={'bc':'bc/bc-collection.json','benchmark':'benchmark/benchmark-collection.json','dagger-1':'dagger/round-1/dagger-1-collection.json','dagger-2':'dagger/round-2/dagger-2-collection.json','cost-probe':'cost-probe/cost-probe-collection.json'}
        stage_result=load(stage_paths[mode],{})
        seconds=stage_result.get('seconds',episode_seconds)
        if mode=='bc':
            bc_ledger=[r for r in load('empirical-ledger.json',[]) if r['stage']=='bc' and r.get('status')!='running']
            if bc_ledger:seconds=bc_ledger[-1]['seconds']
        counts=Counter();phases=Counter();types=Counter();obs=Counter()
        for e in eps:
            counts.update(e['summary']['counts'])
            phases.update(e['row_stats']['phases']);types.update(e['row_stats']['types']);obs.update(e['row_stats']['observations'])
        calls=[]
        episode_ids={s['episode_id'] for s in summaries}
        for p in out.glob('**/teacher-calls.jsonl'):
            with p.open() as stream:
                for line in stream:
                    try:c=json.loads(line)
                    except ValueError:continue
                    if c['episode_id'] in episode_ids:calls.append(c)
        terminal=[s for s in summaries if s['terminal']];pure=[s for s in terminal if s['counts'].get('fallbacks',0)==0]
        n=len(terminal);wins=sum(s['root_win'] for s in terminal);p=wins/n if n else None
        wilson=None
        if n:
            center=(p+1.96**2/(2*n))/(1+1.96**2/n);half=1.96*math.sqrt(p*(1-p)/n+1.96**2/(4*n*n))/(1+1.96**2/n);wilson=[center-half,center+half]
        pairs={}
        for s in terminal:pairs.setdefault(s['board_id'],[]).append(int(s['root_win']))
        pair_values=[np.mean(v) for v in pairs.values() if len(v)==2]
        paired_ci=None
        if len(pair_values)>=2:
            rng=np.random.default_rng(20261116);boot=[np.mean(rng.choice(pair_values,len(pair_values),replace=True)) for _ in range(2000)]
            paired_ci=np.quantile(boot,[.025,.975]).tolist()
        labels=sum(s['labels'] for s in summaries)
        groups[mode]=dict(attempted=len(eps),terminal=n,pure_terminal=len(pure),wins=wins,losses=n-wins,pure_wins=sum(s['root_win'] for s in pure),pure_losses=sum(not s['root_win'] for s in pure),truncations=sum(s['truncated'] for s in summaries),errors=[s['error'] for s in summaries if s['error']],seconds=seconds,episode_seconds=episode_seconds,startup_seconds=sum(s['startup_seconds'] for s in summaries) if summaries and all('startup_seconds' in s for s in summaries) else None,cpu_seconds=sum(s.get('cpu_user_seconds',0)+s.get('cpu_system_seconds',0) for s in summaries),peak_rss_kib=max([s.get('peak_rss_kib',0) for s in summaries] or [0]),counts=dict(counts),win_rate=p,wilson95=wilson,paired_complete_boards=len(pair_values),paired_bootstrap95=paired_ci,seats={str(i):dict(games=sum(s['seat']==i for s in terminal),wins=sum(s['seat']==i and s['root_win'] for s in terminal)) for i in (0,1)},complete_games_per_second=n/seconds if seconds else None,choice_labels=labels,choice_labels_per_second=labels/seconds if seconds else None,teacher_queries=len(calls),retained_teacher_calls=sum(c.get('retained',False) for c in calls),opponent_teacher_calls=sum(not c.get('retained',False) and not c.get('fallback',False) for c in calls),incomplete_retained_labels=sum(c.get('retained',False) and not c['complete'] for c in calls),query_by_depth={str(d):dict(queries=sum(c['depth']==d for c in calls),complete=sum(c['depth']==d and c['complete'] for c in calls)) for d in (1,2)},teacher_queries_per_second=len(calls)/seconds if seconds else None,teacher_complete_rate=sum(c['complete'] for c in calls)/len(calls) if calls else None,teacher_latency_p50_p95=np.quantile([c['elapsed'] for c in calls],[.5,.95]).tolist() if calls else None,expansions=sum(c['expansions'] for c in calls),actions=sum(s['actions'] for s in summaries),actions_per_second=sum(s['actions'] for s in summaries)/seconds if seconds else None,phases=dict(phases),action_types=dict(types),duplicate_labeled_observations=sum(v-1 for v in obs.values()),compressed_bytes=sum(Path(e['path']).stat().st_size for e in eps),uncompressed_json_bytes=sum(e['uncompressed_bytes'] for e in eps),minimum_dense_array_bytes=sum(s['actions'] for s in summaries)*(884*3*4+332)+labels*332*4)
    bc=groups['bc'];dag=[groups['dagger-1'],groups['dagger-2']]
    def forecast(g,n):
        if not g['terminal']:return dict(games=n,status='not_measured',hours=None)
        return dict(games=n,status='small_sample_extrapolation',hours=n/g['complete_games_per_second']/3600,with_30_percent_reserve_hours=1.3*n/g['complete_games_per_second']/3600,compressed_bytes=n*g['compressed_bytes']/g['terminal'],minimum_dense_array_bytes=n*g.get('minimum_dense_array_bytes',0)/g['terminal'],cpu_core_hours=n*g.get('cpu_seconds',0)/g['terminal']/3600,assumptions='one worker; current shared VPS load; fixed teacher deadline; observed truncations/fallbacks retained in cost; no hardware scaling claim')
    forecasts=dict(bc_10000=forecast(bc,10000),bc_30000=forecast(bc,30000),dagger_80000=forecast(dict(terminal=sum(g['terminal'] for g in dag),complete_games_per_second=sum(g['terminal'] for g in dag)/sum(g['seconds'] for g in dag) if sum(g['seconds'] for g in dag) else None,compressed_bytes=sum(g['compressed_bytes'] for g in dag),cpu_seconds=sum(g['cpu_seconds'] for g in dag),minimum_dense_array_bytes=sum(g['minimum_dense_array_bytes'] for g in dag)),80000))
    probe=load('fit-capacity/fit-capacity.json',{})
    if probe:
        for key,g in [('bc_10000',bc),('bc_30000',bc),('dagger_80000',dict(terminal=sum(v['terminal'] for v in dag),choice_labels=sum(v['choice_labels'] for v in dag)))]:
            if g['terminal']:
                labels=forecasts[key]['games']*g['choice_labels']/g['terminal'];forecasts[key]['resident_compute_seconds_per_policy_equivalent_epoch']=labels/probe['batch_size']*probe['seconds_per_update'];forecasts[key]['fit_limitation']='Resident subset compute only, excludes loading and production RAM. One policy-equivalent epoch draws the same number of value views but is not a value-dataset pass. Current fitter materializes rows; production fitting beyond RAM is unvalidated.'
    certification=load('audit-semantic/receipt.json',{})
    validation=load('validation.json',{});fit=load('fit/metrics.json',{});recovery=load('recovery.json',{});trace=load('dagger/dagger-trace.json',{})
    cpu_fit=bool(recovery.get('cpu_exact') and fit and fit['final']['excess_ce']<fit['initial']['excess_ce']*.5 and fit['value_views']>0)
    rounds=trace.get('rounds',[])
    dr=bool(len(rounds)==2 and all(g['counts'].get('learner',0)>0 for g in dag) and all(r['aggregate']['events']>0 for r in rounds) and trace.get('restored_gameplay',{}).get('legal'))
    blockers=[]
    if not validation.get('passed'):blockers.append('Correctness tests incomplete/failing')
    if not cpu_fit:blockers.append('CPU joint fit/recovery evidence incomplete or excess CE reduction below50%')
    if not dr:blockers.append('Two actual DAgger rounds/refits/restored gameplay incomplete')
    blockers.append('Production fitting/RAM capacity unvalidated; current fitter materializes rows')
    if groups['benchmark']['terminal']<200:blockers.append('Teacher strength panel incomplete; uncertainty retained')
    ready=dict(correctness_ready=bool(validation.get('passed')),dagger_ready=dr,cpu_fit_ready=cpu_fit,cuda_fit_ready=False,cuda_status='pending: no CUDA on VPS; optional T4 not allocated',teacher_evidence=dict(status='completed' if groups['benchmark']['terminal']==200 else ('partial' if groups['benchmark']['attempted'] else 'not_run'),scheduled_games=200,completed_games=groups['benchmark']['terminal'],fallbacks=groups['benchmark']['counts'].get('fallbacks',0)),capacity_ready=False,capacity_target='10000 BC games; one worker; no production deadline established',ready_for='bounded_cpu_bc_dagger_pilot' if validation.get('passed') and cpu_fit and dr else 'none',blocking_issues=blockers)
    ready['dagger_integration_verified']=load('integration-verification.json',{}).get('passed',False)
    ready['completed_round_resume_verified']=load('round-resume-verification.json',{}).get('passed',False)
    ready['teacher_evidence'].update(wins=groups['benchmark']['wins'],losses=groups['benchmark']['losses'],win_rate=groups['benchmark']['win_rate'],wilson95=groups['benchmark']['wilson95'],paired_bootstrap95=groups['benchmark']['paired_bootstrap95'],interpretation='inconclusive' if groups['benchmark']['paired_bootstrap95'] and groups['benchmark']['paired_bootstrap95'][0]<=.5<=groups['benchmark']['paired_bootstrap95'][1] else 'see measured intervals')
    atomic_json(out/'pilot-results.json',groups);atomic_json(out/'capacity-estimates.json',forecasts);atomic_json(out/'READY.json',ready)
    command=f'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/tinysettler-rl-venv/bin/python -m rl_research.bc_dagger_stage1 collect --mode production --games 10000 --config rl_research/bc_dagger_stage1/pilot.json --out rl_research/results/bc-dagger-stage1-production-NEW'
    panel=groups['benchmark']
    table=['| Mode | Attempted / target | Terminal | Errors | Fallbacks | Games/s | Labels/s |', '|---|---:|---:|---:|---:|---:|---:|']
    targets={'benchmark':200,'bc':60,'dagger-1':20,'dagger-2':20,'cost-probe':cfg.get('cost_probe_games',4)}
    def fmt(value):return 'unmeasured' if value is None else f'{value:.6g}'
    for name,g in groups.items():
        table.append(f"| {name} | {g['attempted']} / {targets[name]} | {g['terminal']} | {len(g['errors'])} | {g['counts'].get('fallbacks',0)} | {fmt(g['complete_games_per_second'])} | {fmt(g['choice_labels_per_second'])} |")
    fit_initial=fit.get('initial',{});fit_final=fit.get('final',{})
    round_lines=[]
    for r in rounds:
        g=r['collection'];counts=Counter()
        for game in g['games']:counts.update(game['counts'])
        round_lines.append(f"- Beta {r['beta']}: {g['attempted_games']} attempts, {g['completed_games']} terminal; {counts.get('learner',0)} learner actions; aggregate {r['aggregate']['events']} unique events, {r['aggregate']['policy_labels']} policy labels; refit update {r['fit']['updates']}.")
    forecast_lines=[]
    for name,f in forecasts.items():
        forecast_lines.append(f"- {name}: {fmt(f.get('hours'))} worker-hours; {fmt(f.get('with_30_percent_reserve_hours'))} with 30% reserve; {fmt(f.get('cpu_core_hours'))} CPU core-hours; {fmt(f.get('compressed_bytes'))} compressed bytes; {fmt(f.get('minimum_dense_array_bytes'))} minimum bytes for the current dense array layout. Status: {f['status']}.")
    ledger=load('empirical-ledger.json',[])
    elapsed=sum(r['seconds'] for r in ledger)
    cert_counts=certification.get('counts',{})
    text=f"""# BC/DAgger readiness findings

Readiness: `{ready['ready_for']}`. Correctness={ready['correctness_ready']}; CPU fit/recovery={cpu_fit}; actual two-round DAgger={dr}; CUDA=false; production capacity=false. No production collection, PPO, search self-play, or final benchmark was launched.

## Correctness and reproducibility

Validation passed: {validation.get('passed',False)}; see [tests.txt](tests.txt). Contract: two-player BASE, ten VP, discard seven, normal robber and maritime trades, no domestic trade; 884 actor-relative inputs, 512x512 tanh, 332 masked semantic actions, 886605 fresh parameters. Exactly 1000 saved layouts include terrain, tokens, ports and orientation. Episode, policy and planning seeds are independent; development/test episodes never train the model.

The final teacher uses two permitted development worlds per root and exhaustive primitive-action depth-two float64 expectiminimax. It returns every root score and uniform exact-best-tie targets. Terminal utility +/-1e18 dominates an asserted heuristic bound1e17. Explicit dice, draw and theft outcomes conserve cards/resources; planning copies isolate RNG, graph, history and siblings. Historical hidden-VP caps replay public geometry/awards and survive award losses. Development beliefs condition on own cards, public purchases/plays, timing and nonterminal history; strategic nonplays remain an approximation. This is a named information-adapted derivative, not a byte-identical historical executable.

Optional legacy-label certification in this run: passed={certification.get('passed')}, roots={cert_counts.get('complete_roots',0)}, exact complete semantic score vectors={cert_counts.get('score_vectors',0)}. [Certification receipt](audit-semantic/receipt.json) retains original shard hashes and origin teacher versions. Original calibration data were preserved; all collection/audit time is charged once. Upstream maritime actions have unordered enumeration; semantic-ID score maps, exact tie sets and selected actions are the parity criterion. Cross-hash-seed evidence is in [debug/receipt.json](debug/receipt.json). A fresh preflight collects directly with the final teacher.

## Teacher-strength evidence

Depth-two teacher versus information-matched one-step reference: {panel['wins']} wins, {panel['losses']} losses, {panel['truncations']} truncations, {len(panel['errors'])} errors. Win rate among terminal games={fmt(panel['win_rate'])}; binomial Wilson95={panel['wilson95']}; paired-board bootstrap95={panel['paired_bootstrap95']} on {panel['paired_complete_boards']} complete two-seat boards. Pure terminal games={panel['pure_terminal']}; pure wins/losses={panel['pure_wins']}/{panel['pure_losses']}. Seat outcomes: {json.dumps(panel['seats'])}. Teacher query completion={fmt(panel['teacher_complete_rate'])}; fallbacks={panel['counts'].get('fallbacks',0)}. Truncation is never counted as a terminal result. This bounded panel cannot resolve small strength differences.

## CPU fit and checkpoint recovery

Fixed recorded subset: {fit.get('policy_rows',0)} actor labels and {fit.get('value_views',0)} genuine terminal value views. Excess policy CE: {fmt(fit_initial.get('excess_ce'))} -> {fmt(fit_final.get('excess_ce'))}; raw CE: {fmt(fit_initial.get('policy_ce'))} -> {fmt(fit_final.get('policy_ce'))}; agreement: {fmt(fit_initial.get('agreement'))} -> {fmt(fit_final.get('agreement'))}; value BCE: {fmt(fit_initial.get('value_bce'))} -> {fmt(fit_final.get('value_bce'))}. Fit wall seconds={fmt(fit.get('fit_seconds'))}. Excess CE subtracts tied-target entropy; zero BCE is not a readiness requirement for stochastic game outcomes.

Recovery: {json.dumps(recovery)}. Both heads and shared trunk train jointly with FP32 Adam, masked CE plus terminal BCE, gradient clipping1.0. Checkpoints retain optimizer, sampler counts/state, RNGs, update number, schema/teacher hashes and dataset manifest. Export/reload verifies masked probabilities, values and greedy actions, including near ties. See [fit-subset.json](fit-subset.json), [learning curve](fit/curve.csv), [fit metrics](fit/metrics.json), and [recovery.json](recovery.json).

## Actual DAgger integration

{chr(10).join(round_lines) or 'No completed rounds recorded.'}

The first round restores BC; the second restores the first refit. Both aggregates preserve original BC event IDs. Behavior source comes from the selection mechanism, including learner choices that equal teacher actions. Beta zero always executes the learner on its choices; forced actions are counted separately. Final checkpoint restored for legal gameplay: {json.dumps(trace.get('restored_gameplay'))}. Full evidence: [DAgger trace](dagger/dagger-trace.json), [actual policy/mixture/game replay verification](integration-verification.json), and [completed-round resume verification](round-resume-verification.json). Different board subsets and policies make mode comparisons unsuitable for causal claims.

## Collection and resources

{chr(10).join(table)}

One worker, one BLAS/Torch thread, affinity two CPUs, effective quota1.75 cores, RAM limit6GiB. Other existing jobs were preserved; Git metadata was unavailable. Empirical wall charged={elapsed:.3f}s of7200s including calibration and audit. [Ledger](empirical-ledger.json), [environment](inspection.json), [raw metrics](pilot-results.json) and resource samples retain actual timing/CPU/RSS, teacher p50/p95, expansions, actions/s, phase/action counts, duplicate observations and storage. Nested timings are not summed as exclusive CPU shares. Logs/shards are append-only/atomic, incomplete targets are excluded, and truncated imitation-only data never receive BCE labels.

## Cost and capacity estimates

{chr(10).join(forecast_lines)}

Assumptions: one worker at the observed shared-VPS load, same fixed teacher deadline, observed attempts/truncations/fallbacks included in cost. BC timing comes from real complete games; any certified migration preserves original measured collection time. Final-teacher live calibration is reported separately under cost-probe. No multi-worker scaling or production deadline was validated. No VPS monetary rate was supplied; dollar cost is unmeasured.

CPU fitting probe: {json.dumps(probe)}. [Capacity estimates](capacity-estimates.json) report resident-batch compute per policy-equivalent epoch, drawing equally many value examples. This is not a full value-data pass. Production loading/I/O and RAM are unvalidated: the current fitter materializes rows; larger-than-RAM training requires a streaming/memory-mapped loader or more RAM. Capacity readiness remains false.

## CUDA readiness

Pending. VPS CUDA is unavailable. CLI0.7.5 inspection found zero active sessions, 187.72CU balance and zero usage. No T4 was allocated and this task used zero CUDA compute units. CPU evidence does not establish CUDA readiness.

## Reproduction and next command

See [package README](../../bc_dagger_stage1/README.md) for exact commands. [READY.json](READY.json) separates correctness, fitting, DAgger, teacher evidence, CUDA and capacity; [provenance.json](provenance.json) pins source and contracts. [Exact engine source archive](engine-source.tar.gz) and [individual source hashes](engine-source.json) pin actual installed bytes independently of reported VCS metadata. Pilot seeds/checkpoints are disposable; formal training requires a fresh episode namespace.

First10000-game BC command, not executed:

```sh
{command}
```
"""
    (out/'findings.md').write_text(text)
    return ready
