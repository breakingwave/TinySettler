"""Sample CPU time and resident memory only for this experiment's detached workers."""
from protocol import *
import psutil
out=Path(sys.argv[1]);lock=writer(out/"meter.lock")
def sample():
    pid=read(out/"train-pid.json")["pid"];root=psutil.Process(pid)
    family=[root]+root.children(recursive=True)
    total=0.;rss=0
    for item in family:
        try:
            cpu=item.cpu_times();total+=cpu.user+cpu.system;rss+=item.memory_info().rss
        except psutil.NoSuchProcess:continue
    return pid,total,rss,len(family)
last=None
while not (out/"finished.json").exists():
    try:
        now=time.monotonic();pid,total,rss,children=sample()
        if last and last[0]==pid:
            ncpu=psutil.cpu_count()
            cpu=max(0,total-last[2])/(now-last[1])
            row=dict(unix=time.time(),stage=read(out/"progress.json")["stage"],cpu_cores=cpu,host_capacity_percent=100*cpu/ncpu,total_cores=ncpu,system_cpu_percent=psutil.cpu_percent(),experiment_resident_bytes=rss,experiment_process_count=children)
            with (out/"resources.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
        else:psutil.cpu_percent()
        last=(pid,now,total)
    except (FileNotFoundError,psutil.NoSuchProcess):last=None
    time.sleep(30)
