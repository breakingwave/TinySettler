"""Content-addressed logical bundle; bounded uploads for CLI 0.7.5.

CLI upload reads and base64 encodes a whole file. Split at 16 MiB so transport
never loads the 1.6 GB observation blob into memory. Originals are untouched.
"""
import argparse,hashlib,json,os,shutil,subprocess,tarfile,tempfile
from pathlib import Path
from .data import save,sha

def build(report,packed,out,config_dir=None):
    report=Path(report).resolve();packed=Path(packed).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    archive=out/'code-config.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for folder in ('rl_research/bc_production_training','rl_research/bc_dagger_stage1','rl_research/bc_campaign'):
            for p in sorted(Path(folder).rglob('*')):
                if p.is_file() and '__pycache__' not in p.parts:tar.add(p,arcname=str(p),recursive=False)
        for p in sorted((Path(config_dir) if config_dir else report/'configs').glob('*.json')):tar.add(p,arcname='configs/'+p.name)
        tar.add(Path(json.loads((packed/'manifest.json').read_text())['dataset'])/'boards.json',arcname='boards.json');tar.add(report/'cpu-smoke/smoke.json',arcname='cpu-smoke.json');tar.add(report/'dataset-verification.json',arcname='dataset-verification.json')
        engine=Path('rl_research/results/bc-dagger-stage1-preflight-20261116T204000Z-v3/engine-source.tar.gz')
        if not engine.exists():engine=report.parent/'bc-dagger-stage1-preflight-20261116T204000Z-v3/engine-source.tar.gz'
        tar.add(engine,arcname='engine-source.tar.gz')
    files=[]
    for p in sorted(packed.iterdir()):
        if p.is_file():files.append(dict(local=str(p),remote='packed/'+p.name,bytes=p.stat().st_size,sha256=sha(p)))
    descriptor=dict(format='bc-logical-bundle-v1',code_config=dict(local=str(archive),bytes=archive.stat().st_size,sha256=sha(archive)),data=files,source_archive_included=False,raw_dataset=str(json.loads((packed/'manifest.json').read_text())['dataset']),transport_chunk_bytes=16*1024**2)
    descriptor['content_sha256']=hashlib.sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest();save(out/'bundle.json',descriptor)
    bootstrap="""import os,sys,subprocess,tarfile,pathlib
root=pathlib.Path('/content/bc-prep');root.mkdir(parents=True,exist_ok=True)
with tarfile.open('/content/bc-prep-code.tar.gz') as t:t.extractall(root,filter='data')
(root/'packed').mkdir(exist_ok=True);(root/'pinned-engine').mkdir(exist_ok=True)
with tarfile.open(root/'engine-source.tar.gz') as t:t.extractall(root/'pinned-engine',filter='data')
subprocess.run([sys.executable,'-m','pip','install','gymnasium==1.2.2','networkx==3.7','click==8.5.0','rich==15.0.0','wandb==0.31.0'],check=True)
print('BC_BOOTSTRAP_READY: exact code extracted; packed uploads may begin; existing CUDA Torch retained.')
"""
    bootstrap='import hashlib\nwith open("/content/bc-prep-code.tar.gz","rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()=='+repr(descriptor['code_config']['sha256'])+'\n'+bootstrap
    (out/'bootstrap.py').write_text(bootstrap)
    gpu="""import os,sys,subprocess,pathlib,tarfile,json,importlib.metadata,traceback
root=pathlib.Path('/content/bc-prep');os.chdir(root)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONPATH=str(root/'pinned-engine')+':'+str(root))
(root/'cuda-smoke').mkdir(exist_ok=True)
status=dict(smoke_passed=False,benchmark_passed=False)
try:
 with (root/'cuda-smoke/command.log').open('w') as f:
  result=subprocess.run([sys.executable,'-m','rl_research.bc_production_training','smoke','--config','configs/bc-9k.json','--out','cuda-smoke','--packed','packed','--device','cuda','--updates','30','--cpu-receipt','cpu-smoke.json','--boards','boards.json'],env=env,stdout=f,stderr=subprocess.STDOUT,check=False,timeout=600)
 if result.returncode:raise RuntimeError('CUDA smoke child exit '+str(result.returncode))
 status['smoke_passed']=json.loads((root/'cuda-smoke/smoke.json').read_text())['passed']
 if not status['smoke_passed']:raise RuntimeError('CUDA smoke receipt failed')
 with (root/'cuda-smoke/benchmark-command.log').open('w') as f:
  result=subprocess.run([sys.executable,'-m','rl_research.bc_production_training.benchmark','--config','configs/bc-9k.json','--out','cuda-smoke/loader-benchmark.json','--packed','packed','--device','cuda','--batches','30'],env=env,stdout=f,stderr=subprocess.STDOUT,check=False,timeout=300)
 if result.returncode:raise RuntimeError('CUDA benchmark child exit '+str(result.returncode))
 status['benchmark_passed']=True
except BaseException as exc:
 status['error']=repr(exc);status['outer_traceback']=traceback.format_exc()
 for name in ('command.log','benchmark-command.log'):
  p=root/'cuda-smoke'/name
  if p.exists():print(p.read_text()[-12000:])
finally:
 (root/'cuda-smoke/status.json').write_text(json.dumps(status,sort_keys=True))
 (root/'cuda-smoke/dependencies.json').write_text(json.dumps({d.metadata['Name']:d.version for d in importlib.metadata.distributions()},sort_keys=True))
 with tarfile.open('/content/bc-prep-cuda-artifacts.tar.gz','w:gz') as t:t.add(root/'cuda-smoke',arcname='cuda-smoke')
print('BC_CUDA_ARTIFACT_READY',json.dumps(status,sort_keys=True))
"""
    (out/'gpu-smoke.py').write_text(gpu)
    return descriptor

def upload(bundle,session,remote_root='content/bc-prep'):
    b=json.loads(Path(bundle).read_text());limit=b['transport_chunk_bytes']
    for entry in b['data']:
        p=Path(entry['local'])
        if sha(p)!=entry['sha256']:raise ValueError('transport source hash '+str(p))
        remote=remote_root+'/'+entry['remote']
        if p.stat().st_size<=limit:subprocess.run(['colab','upload','--session',session,str(p),remote],check=True)
        else:
            count=0
            with p.open('rb') as f:
                while True:
                    chunk=f.read(limit)
                    if not chunk:break
                    with tempfile.NamedTemporaryFile(prefix='bc-transport-',suffix='.part') as tmp:
                        tmp.write(chunk);tmp.flush();subprocess.run(['colab','upload','--session',session,tmp.name,remote+f'.part{count:05d}'],check=True)
                    count+=1
            code='import pathlib,hashlib\np=pathlib.Path('+repr('/'+remote)+')\nwith p.open("wb") as out:\n for i in range('+str(count)+'):\n  part=pathlib.Path(str(p)+f".part{i:05d}")\n  with part.open("rb") as src:\n   while data:=src.read(1048576):out.write(data)\n  part.unlink()\nwith p.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()=='+repr(entry['sha256'])+'\nprint("BC_TRANSFER_VERIFIED",p)\n'
            with tempfile.NamedTemporaryFile(mode='w',suffix='.py') as tmp:
                tmp.write(code);tmp.flush();result=subprocess.run(['colab','exec','--session',session,'--file',tmp.name,'--timeout','60'],check=True,capture_output=True,text=True)
                if 'BC_TRANSFER_VERIFIED' not in result.stdout:raise RuntimeError('Remote assembly/hash failed despite CLI exit zero: '+result.stdout[-12000:])
        print(json.dumps(dict(uploaded=entry['remote'],bytes=entry['bytes'],sha256=entry['sha256'])),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);q=s.add_parser('build');q.add_argument('--report',required=True);q.add_argument('--packed',required=True);q.add_argument('--out',required=True);q.add_argument('--config-dir');q=s.add_parser('upload');q.add_argument('--bundle',required=True);q.add_argument('--session',required=True);q.add_argument('--remote-root',default='content/bc-prep');q=s.add_parser('upload-file');q.add_argument('--local',required=True);q.add_argument('--remote',required=True);q.add_argument('--session',required=True);a=vars(p.parse_args());cmd=a.pop('cmd')
    if cmd=='build':build(**a)
    elif cmd=='upload':upload(**a)
    else:
        local=Path(a['local']).resolve()
        descriptor=dict(transport_chunk_bytes=16*1024**2,data=[dict(local=str(local),remote=a['remote'],bytes=local.stat().st_size,sha256=sha(local))])
        with tempfile.NamedTemporaryFile(mode='w',suffix='.json') as tmp:
            json.dump(descriptor,tmp);tmp.flush();upload(tmp.name,a['session'])
