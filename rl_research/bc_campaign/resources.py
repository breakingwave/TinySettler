"""Periodic disk/RAM receipts and safe cleanup of completed task-owned caches."""
import fcntl,json,shutil,time,threading
from pathlib import Path
from .control import append,read


def clean_completed_caches(report):
    report=Path(report);removed=[]
    for status in (report/'cpu-tracking').glob('**/status.json'):
        folder=status.parent
        if read(status).get('state')!='synced' or not (folder/'observer-stop.json').exists():continue
        with (folder/'monitor.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            for name in ('cache','data'):
                path=folder/'.wandb'/name
                if path.exists() and not path.is_symlink():shutil.rmtree(path);removed.append(str(path))
    return removed


def sample(report):
    report=Path(report);free=shutil.disk_usage('/').free;removed=[]
    if free<4*1024**3:removed=clean_completed_caches(report)
    record=dict(stage='periodic-monitor',disk_free_bytes=shutil.disk_usage('/').free,removed_task_cache_paths=removed)
    for filename,key in [('memory.current','cgroup_memory_bytes'),('memory.max','cgroup_memory_max'),('cpu.stat','cgroup_cpu_stat')]:
        path=Path('/sys/fs/cgroup')/filename
        if path.exists():record[key]=path.read_text().strip()
    append(report/'resources.jsonl',record)
    if record['disk_free_bytes']<2*1024**3:
        from rl_research.bc_production_training.data import save
        save(report/'disk-low.json',dict(**record,epoch=time.time(),action='pause at next scientific stage boundary; preserve source data and checkpoints'))
    return record


def start(report):
    stopped=threading.Event()
    def loop():
        while not stopped.is_set():
            try:sample(report)
            except Exception as exc:append(Path(report)/'resources.jsonl',dict(stage='resource-monitor',error=repr(exc)))
            stopped.wait(60)
    thread=threading.Thread(target=loop,name='task-disk-monitor',daemon=True);thread.start();return stopped
