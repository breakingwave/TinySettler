"""Bounded ten-iteration comparison with the recorded M2 panel at iteration six."""
import argparse
import copy
import fcntl
import json
import subprocess
import threading
from pathlib import Path
import time

import torch
from rl_research.bc_alpha_ppo import optimization, rollout as reference, train
from rl_research.bc_dagger_stage1 import core
from .backend import Backend
from .rollout import collect


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'benchmark.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args)


def run_locked(args):
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    latest = out/'bench-latest.pt'
    if (latest.exists() and not args.resume) or (args.resume and not latest.exists()):
        raise ValueError("Resume flag must match benchmark checkpoint presence")
    if (out/'latest.pt').exists() or (out/'run.json').exists():
        raise ValueError("Choose a dedicated benchmark directory")
    layouts = reference.load_boards(args.boards)
    backend = Backend(args.device)
    parent = reference.load_parent(args.parent).to(args.device)
    model = copy.deepcopy(parent)
    optimization.reset_value(model)
    opt = torch.optim.Adam(model.parameters(),lr=3e-5)
    if args.device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    version, events = 0, []
    identity = dict(parent=reference.PARENT_SHA,teacher=reference.TEACHER_SHA,boards=reference.BOARD_SHA,
                    seed=171119,batch=64,device=args.device,eval_iterations=[6],schema=1)
    if args.resume:
        saved = torch.load(latest,map_location=args.device,weights_only=True)
        if saved['identity'] != identity:
            raise ValueError("Resume identity mismatch")
        version, events = saved['version'], saved['events']
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        del saved
        for event in events:
            path = out/f"iteration-{event['iteration']:02d}.json"
            if not path.exists():
                train.atomic_json(path,event)
    cold = time.perf_counter()-start
    with (out/'startup.jsonl').open('a') as f:
        f.write(json.dumps(dict(resumed=args.resume,seconds=cold,version=version))+'\n')
    for v in range(version,args.until):
        tick = time.perf_counter()
        entries = reference.schedule(layouts,171119,'ppo-train-v1',64*v,64)
        games, stats = collect(backend,layouts,entries,model)
        choices = sum(g['choices'] for g in games)
        learning = optimization.update(model,parent,opt,games,device=args.device,
                                       seed=core.stable_seed(171119,'ppo-minibatch',v),warmup=v<4)
        evaluation = {}
        if v+1==6:
            panel, evaluation = collect(backend,layouts,train.dev_panel(layouts,16),model,greedy=True)
            evaluation['wins'] = sum(g['win'] for g in panel)
        event = dict(iteration=v+1,choices=choices,rollout=stats,learning=learning,evaluation=evaluation)
        # The checkpoint contains recoverable telemetry if interrupted between
        # the atomic model commit and the per-iteration report.
        event['seconds'] = time.perf_counter()-tick
        events.append(event)
        train.save_weights(dict(identity=identity,version=v+1,events=events,model=model.state_dict(),
                                optimizer=opt.state_dict()),latest)
        event['seconds'] = time.perf_counter()-tick
        train.atomic_json(out/f'iteration-{v+1:02d}.json',event)
        print(v+1,choices,round(event['seconds'],2),flush=True)
        del games
    reports = [json.loads((out/f'iteration-{v:02d}.json').read_text()) for v in range(1,args.until+1)]
    choices = sum(r['choices'] for r in reports)
    elapsed = sum(r['seconds'] for r in reports)
    stages = {k:sum(r['rollout'][k] for r in reports) for k in reports[0]['rollout']}
    evaluation = sum(r['evaluation'].get('wall',0) for r in reports)
    summary = dict(identity=identity,iterations=len(reports),decisions=choices,seconds=elapsed,
                   decisions_per_second=choices/elapsed,iterations_per_hour=len(reports)*3600/elapsed,
                   rollout_decisions_per_second=choices/stages['wall'],
                   search_roots_per_search_second=stages['roots']/stages['search'],
                   search_roots_per_rollout_second=stages['roots']/stages['wall'],
                   rollout_stages=stages,optimizer_seconds=sum(r['learning']['update_seconds'] for r in reports),
                   evaluation_seconds=evaluation,logp_error=max(r['learning']['behavior_logp_max_error'] for r in reports),
                   value_error=max(r['learning']['behavior_value_max_error'] for r in reports))
    if args.device=='cuda':
        summary['peak_torch_reserved_bytes']=torch.cuda.max_memory_reserved()
        summary['cupy_pool_reserved_bytes']=backend.cp.get_default_memory_pool().total_bytes()
        summary['estimated_compute_usd_per_million']=1e6*(.000164+2*.0000131+8*.00000222)/summary['decisions_per_second']
    train.atomic_json(out/'benchmark.json',summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--until',type=int,choices=range(1,11),default=10)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--boards',default=reference.DEFAULT_BOARDS)
    parser.add_argument('--parent',default='bc-9k-seed17-20k.pt.gz')
    args = parser.parse_args()
    if args.device == 'cpu':
        run(args)
    else:
        # Includes PyTorch, CuPy, context and JIT allocations on the single T4.
        proc = subprocess.Popen(['nvidia-smi','-i','0','--query-gpu=memory.used',
                                 '--format=csv,noheader,nounits','--loop-ms=50'],
                                stdout=subprocess.PIPE,text=True)
        used = []
        def read_memory():
            for line in proc.stdout:
                if line.strip().isdigit():
                    used.append(int(line.strip()))
        thread = threading.Thread(target=read_memory)
        thread.start()
        try:
            run(args)
        finally:
            proc.terminate()
            proc.wait()
            thread.join()
        if not used:
            raise RuntimeError('GPU memory sampler returned no measurements')
        summary = args.out/'benchmark.json'
        data = json.loads(summary.read_text())
        samples = args.out/'memory.jsonl'
        with samples.open('a') as f:
            f.write(json.dumps(dict(samples=len(used),max_mib=max(used)))+'\n')
        data['peak_sampled_gpu_used_mib'] = max(json.loads(line)['max_mib'] for line in samples.read_text().splitlines())
        data['memory_sample_period_ms'] = 50
        train.atomic_json(summary,data)
