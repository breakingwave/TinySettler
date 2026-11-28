"""Disposable CPU batch-cost measurement, not production model training."""
import argparse,json,time,resource
from pathlib import Path
from .collection import aggregate,atomic_json
from .fit import Trainer

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--subset',required=True);p.add_argument('--out',required=True);p.add_argument('--batch-size',type=int,default=1024);p.add_argument('--updates',type=int,default=20);a=p.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 rows,_=aggregate(Path(a.dataset).glob('episodes/*.json.gz'),out/'probe-manifest.json');lookup={r['event_id']:r for r in rows};ids=json.loads(Path(a.subset).read_text())['events'];rows=[lookup[i] for i in ids]
 t=Trainer(rows,seed=20261116);t.step(a.batch_size);start=time.monotonic();before=resource.getrusage(resource.RUSAGE_SELF);metrics=[]
 for _ in range(a.updates):metrics.append(t.step(a.batch_size))
 elapsed=time.monotonic()-start;after=resource.getrusage(resource.RUSAGE_SELF)
 atomic_json(out/'fit-capacity.json',dict(device='cpu',batch_size=a.batch_size,updates=a.updates,seconds=elapsed,seconds_per_update=elapsed/a.updates,cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,policy_rows=len(t.p),terminal_value_views=len(t.v),final=metrics[-1],limitations='Warm resident recorded512-example subset; sampling with replacement. Excludes production loading/I/O; larger-than-RAM fitting not validated. No checkpoint retained.'))
if __name__=='__main__':main()
