"""Optional read-only shared-VPS resource sampler, explicitly started by CLI."""
import argparse,json,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seconds',type=float,default=7200);a=p.parse_args()
 out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 with out.open('a') as f:
  while time.monotonic()-start<a.seconds and not out.with_suffix('.stop').exists():
   row=dict(utc=time.time(),elapsed=time.monotonic()-start)
   for name in ['cpu.max','cpu.stat','memory.current','memory.events','memory.peak']:
    try:row[name]=Path('/sys/fs/cgroup',name).read_text().strip()
    except OSError:row[name]=None
   f.write(json.dumps(row)+'\n');f.flush();time.sleep(30)
if __name__=='__main__':main()
