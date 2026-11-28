"""Bounded parallel resume of independent Colab data parts; atomic assembly."""
import argparse,concurrent.futures,hashlib,json,math,os,subprocess,tempfile,threading,time
from pathlib import Path

def run(bundle,session,deadline_file,report,workers=4):
    b=json.loads(Path(bundle).read_text());report=Path(report);report.mkdir(parents=True,exist_ok=True);chunk=b['transport_chunk_bytes'];lock=threading.Lock();start=time.monotonic()
    def check():
        if time.time()+300>=json.loads(Path(deadline_file).read_text())['deadline_epoch']:raise TimeoutError('reserve five minutes for CUDA verification/retrieval')
    def cli(args,timeout=120):
        check();r=subprocess.run(['colab',*args],capture_output=True,text=True,timeout=timeout)
        if r.returncode:raise RuntimeError(r.stdout[-2000:]+r.stderr[-2000:])
        return r.stdout
    listing=cli(['ls','--session',session,'content/bc-prep/packed']);existing=set(listing.splitlines());events=[]
    for e in b['data']:
        source=Path(e['local']);remote='content/bc-prep/'+e['remote'];name=source.name
        if e['bytes']<=chunk:
            if name not in existing:cli(['upload','--session',session,str(source),remote])
            continue
        total=math.ceil(e['bytes']/chunk);present=[i for i in range(total) if name+f'.part{i:05d}' in existing]
        first=max(0,max(present)-1) if present else 0
        if name in existing:first=total
        fd=os.open(source,os.O_RDONLY)
        def part(i):
            data=os.pread(fd,min(chunk,e['bytes']-i*chunk),i*chunk);digest=hashlib.sha256(data).hexdigest();t=time.monotonic()
            with tempfile.NamedTemporaryFile(prefix='bc-resume-',suffix='.part') as f:
                f.write(data);f.flush();cli(['upload','--session',session,f.name,remote+f'.part{i:05d}'])
            event=dict(file=name,part=i,bytes=len(data),sha256=digest,seconds=time.monotonic()-t)
            with lock:
                events.append(event)
                with (report/'parts.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                print(json.dumps(event),flush=True)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures=[pool.submit(part,i) for i in range(first,total)]
                for f in concurrent.futures.as_completed(futures):f.result()
        finally:os.close(fd)
        if first<total:
            code='import pathlib,hashlib,os\np=pathlib.Path('+repr('/'+remote)+')\ntmp=pathlib.Path(str(p)+".assembling")\nh=hashlib.sha256()\nwith tmp.open("wb") as out:\n for i in range('+str(total)+'):\n  with pathlib.Path(str(p)+f".part{i:05d}").open("rb") as src:\n   while data:=src.read(1048576):out.write(data);h.update(data)\nassert h.hexdigest()=='+repr(e['sha256'])+'\nos.replace(tmp,p)\nfor i in range('+str(total)+'):pathlib.Path(str(p)+f".part{i:05d}").unlink()\nprint("BC_ASSEMBLED",p)\n'
            with tempfile.NamedTemporaryFile(mode='w',suffix='.py') as f:
                f.write(code);f.flush();out=cli(['exec','--session',session,'--file',f.name,'--timeout','120'],150)
                if 'BC_ASSEMBLED' not in out:raise RuntimeError('assembly failed: '+out[-4000:])
    code='import hashlib,pathlib\n'
    for e in b['data']:code+='with pathlib.Path('+repr('/content/bc-prep/'+e['remote'])+').open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()=='+repr(e['sha256'])+'\n'
    code+='print("BC_ALL_PACKED_HASHES_VERIFIED")\n'
    with tempfile.NamedTemporaryFile(mode='w',suffix='.py') as f:
        f.write(code);f.flush();out=cli(['exec','--session',session,'--file',f.name,'--timeout','120'],150)
        if 'BC_ALL_PACKED_HASHES_VERIFIED' not in out:raise RuntimeError('final remote hashes failed: '+out[-4000:])
    (report/'receipt.json').write_text(json.dumps(dict(passed=True,seconds=time.monotonic()-start,parts_uploaded=len(events),workers=workers,all_packed_hashes_verified=True),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--session',required=True);p.add_argument('--deadline-file',required=True);p.add_argument('--report',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();run(**vars(a))
