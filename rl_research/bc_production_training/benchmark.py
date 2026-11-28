"""Bounded loader and held-out pass timings, no optimizer or model fitting."""
import argparse,json,resource,time
from pathlib import Path
import numpy as np
import torch
from .data import Packed,save
from .sampler import Sampler
from .training import Trainer,metrics

def benchmark(config_path,out,batches=30,device='cpu',packed=None):
    start=time.monotonic();c=json.loads(Path(config_path).read_text());s=json.loads((Path(config_path).parent/c['subset']).read_text());d=Packed(packed or c['packed']);t0=time.monotonic();sampler=Sampler(d,s['episode_indices'],c['seed']);setup=time.monotonic()-t0;draw=[];load=[]
    for _ in range(batches):
        t0=time.perf_counter();pi,vi=sampler.draw(c['batch_size']);t1=time.perf_counter();d.policy(pi);d.values(vi);t2=time.perf_counter();draw.append(t1-t0);load.append(t2-t1)
    t=Trainer(d,c,s,device);t.fit_baseline();devstart=time.monotonic();dev=metrics(t,s['development_indices']);devseconds=time.monotonic()-devstart;train_ids=sorted(s['episode_indices'],key=lambda i:d.episodes[i]['episode_id'])[:100];trainstart=time.monotonic();tr=metrics(t,train_ids);trainseconds=time.monotonic()-trainstart
    result=dict(passed=True,device=device,config=str(config_path),batch_size=c['batch_size'],sampler_setup_seconds=setup,draw_seconds=draw,loader_seconds=load,draw_mean_seconds=float(np.mean(draw)),loader_mean_seconds=float(np.mean(load)),loader_p95_seconds=float(np.quantile(load,.95)),development_pass_seconds=devseconds,training_fixed_100_episode_panel_seconds=trainseconds,development=dev,training_fixed_100_episode_panel=tr,source='fresh model for timing; these are not trained ablation results',source_counts=dict(sampler.counts),decoded_rows=d.read_rows,cache_hits=d.cache_hits,cache_limit_bytes=d.cache_limit*3536,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,total_seconds=time.monotonic()-start)
    save(out,result);d.close();return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',dest='config_path',required=True);p.add_argument('--out',required=True);p.add_argument('--batches',type=int,default=30);p.add_argument('--device',default='cpu');p.add_argument('--packed');a=p.parse_args();print(json.dumps(benchmark(**vars(a))))
