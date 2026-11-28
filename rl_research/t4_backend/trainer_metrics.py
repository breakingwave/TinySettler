"""Summarize one uninterrupted bounded campaign run, including commit and archive I/O."""
import argparse
import json
from pathlib import Path


def summary(out):
    paths=sorted((out/'events').glob('*.json'))
    events=[json.loads(p.read_text()) for p in paths]
    stop=json.loads((out/'stopped.json').read_text())
    last=stop['iteration']
    if last!=len(events)-1 or stop['reason']!='iteration_limit':
        raise ValueError("Incomplete bounded campaign")
    # Version zero's event is visible after the frozen-parent evaluation and
    # initial archive. The stop receipt follows the final checkpoint and archive.
    seconds=((out/'stopped.json').stat().st_mtime_ns-paths[0].stat().st_mtime_ns)/1e9
    # Resumes re-emit the prior checkpoint event. This wall-clock measurement
    # is meaningful for a single uninterrupted invocation on the original files.
    samples=events[1:]
    def total(key):
        return sum(row[key] for row in samples)
    choices=total('rollout/choices')
    roots=total('rollout/opponent_queries')
    stages={k.removeprefix('worker_seconds/'):total(k) for k in samples[0] if k.startswith('worker_seconds/')}
    return dict(iterations=last,games=total('rollout/games'),choices=choices,roots=roots,
                rollout_transfer_seconds=sum(row['rollout/transfer_seconds'] for row in samples)
                if all('rollout/transfer_seconds' in row for row in samples) else None,
                seconds=seconds,decisions_per_second=choices/seconds,iterations_per_hour=3600*last/seconds,
                rollout_seconds=total('rollout/wall_seconds'),
                rollout_decisions_per_second=choices/total('rollout/wall_seconds'),
                search_roots_per_search_second=roots/stages['search'],rollout_stages=stages,
                update_seconds=total('ppo/update_seconds'),evaluation_seconds=total('time/evaluation_seconds'),
                evaluations=[{'iteration':r['train/iteration'],'games':r['eval_small/games']} for r in samples if r['time/evaluation_seconds']],
                initial_evaluation_seconds=events[0]['time/baseline_seconds'],
                max_logp_error=max(r['ppo/behavior_logp_max_error'] for r in samples),
                max_value_error=max(r['ppo/behavior_value_max_error'] for r in samples))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    print(json.dumps(summary(args.out),indent=2))
