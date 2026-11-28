from protocol import *
import argparse
import subprocess
import uuid
p=argparse.ArgumentParser()
p.add_argument("task",choices=["init","pilot","train","publish","meter"])
p.add_argument("directory",type=Path)
p.add_argument("--preparation-start",type=float)
a=p.parse_args();out=a.directory.resolve()
if a.task=="init":
    out.mkdir(parents=True,exist_ok=False)
    atomic(out/"identity.json",dict(protocol=PROTOCOL,master=MASTER,id=uuid.uuid4().hex[:16],preparation_start=a.preparation_start or time.time(),workers=10))
    sys.exit()
if a.task=="pilot" and not (out/"clock.json").exists():
    start=time.time()
    prep=read(out/"identity.json")["preparation_start"]
    atomic(out/"clock.json",dict(start=start,monotonic=time.monotonic(),deadline=min(start+28800,prep+28800),preparation_seconds=start-prep))
interpreter=str(ROOT/".venv-mac-collection/bin/python") if a.task!="publish" else "/opt/homebrew/opt/python@3.11/bin/python3.11"
file={"train":"run.py","pilot":"pilot.py","publish":"publish.py","meter":"meter.py"}[a.task]
with (out/(a.task+".log")).open("ab",buffering=0) as log:
    proc=subprocess.Popen([interpreter,"-u",str(HERE/file),str(out)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    atomic(out/(a.task+"-pid.json"),dict(pid=proc.pid,started=time.time()))
    if a.task in ("pilot","train"):
        subprocess.Popen(["/usr/bin/caffeinate","-i","-w",str(proc.pid)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    print(a.task,proc.pid,out)
