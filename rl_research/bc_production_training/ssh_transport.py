"""Native CLI SSH streaming transport and foreground, resumable GPU fitting.

Uses task-local keys/known-hosts, a persistent SSH control connection, bounded
streaming I/O, and an optional independent allocation deadline. Never starts a
session or fit on import. The shell entry points must be invoked explicitly.
"""
import argparse,json,os,shlex,shutil,signal,subprocess,sys,tarfile,tempfile,time,re
from pathlib import Path
from .data import save,sha

def load(path):return json.loads(Path(path).read_text())
def client(c):return ['ssh','-S',c['control'],'-o','BatchMode=yes','root@colab-runtime']
def remote(c,command,stdin=None,timeout=None):
    p=subprocess.run(client(c)+[command],stdin=stdin,timeout=timeout)
    if p.returncode:raise RuntimeError('remote SSH command failed with exit '+str(p.returncode))
def stream(c,path,destination,timeout=600):
    with Path(path).open('rb') as f:remote(c,'cat > '+shlex.quote(destination),f,timeout)
def packed_stream(c,packed,timeout=600):
    p=subprocess.Popen(['tar','-C',str(packed),'-cf','-','.'],stdout=subprocess.PIPE)
    try:
        remote(c,'tar -xf - -C /content/bc-prep/packed',p.stdout,timeout);p.stdout.close()
        if p.wait(timeout=10):raise RuntimeError('local tar stream failed')
    finally:
        if p.poll() is None:p.terminate();p.wait()
def setup(bundle,session,connection,max_minutes=360,max_units=None):
    bundle=Path(bundle).resolve();b=load(bundle);record=Path(connection).resolve()
    if not 1<=max_minutes<=360:raise ValueError('allocation deadline must be 1..360 minutes')
    sessions=subprocess.check_output(['colab','sessions'],text=True)
    if session in sessions:raise ValueError('session already exists; use its saved connection/resume command')
    work=Path(tempfile.mkdtemp(prefix='tinysettler-ssh-'));key=work/'key';c=dict(session=session,control=str(work/'control'),work=str(work),key=str(key),bundle=str(bundle),created_epoch=time.time(),max_minutes=max_minutes,owned=True)
    owned=False
    try:
        subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',str(key)],check=True)
        deadline_file=work/'deadline.json';save(deadline_file,dict(deadline=time.time()+max_minutes*60-60))
        guard_code='import json,time,subprocess\nfrom pathlib import Path\np=Path('+repr(str(deadline_file))+')\nwhile True:\n left=json.loads(p.read_text())["deadline"]-time.time()\n if left<=0:break\n time.sleep(min(5,left))\nsubprocess.run(["colab","stop","--session",'+repr(session)+'],timeout=60)'
        guard=subprocess.Popen([sys.executable,'-c',guard_code],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True);c['guard_pid']=guard.pid
        owned=True;subprocess.run(['colab','new','--session',session,'--gpu','T4'],check=True)
        if max_units is not None:
            usage=subprocess.check_output(['colab','usage'],text=True);match=re.search(r'Usage rate:\s*([0-9.]+)\s*/hr',usage)
            if not match or float(match.group(1))<=0:raise RuntimeError('cannot establish allocation unit rate')
            limit=min(max_minutes*60,max_units/float(match.group(1))*3600);save(deadline_file,dict(deadline=c['created_epoch']+limit-60));c['max_units']=max_units
        proxy=shlex.join(['colab','ssh','--proxy-mode','--session',session,'--identity',str(key)])
        args=['ssh','-i',str(key),'-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile='+str(work/'known_hosts'),'-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','ControlPath='+c['control'],'-o','ProxyCommand='+proxy,'-M','-N','-f','root@colab-runtime']
        # A background master retains output descriptors. Never use PIPE here.
        with (work/'master.log').open('w') as log:subprocess.run(args,stdout=subprocess.DEVNULL,stderr=log,check=True,timeout=120)
        save(record,c);remote(c,'mkdir -p /content/bc-prep/packed')
        if sha(b['code_config']['local'])!=b['code_config']['sha256']:raise ValueError('code archive hash')
        stream(c,b['code_config']['local'],'/content/bc-prep-code.tar.gz')
        with (bundle.parent/'bootstrap.py').open('rb') as f:remote(c,'python3 -',f,180)
        # All packed files are in one immutable directory, pinned by the bundle.
        roots={str(Path(e['local']).parent) for e in b['data']}
        if len(roots)!=1:raise ValueError('expected one packed root')
        packed=Path(roots.pop());started=time.monotonic();packed_stream(c,packed);c['stream_seconds']=time.monotonic()-started
        code='import pathlib,hashlib\n'
        for e in b['data']:code+='with pathlib.Path('+repr('/content/bc-prep/'+e['remote'])+').open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()=='+repr(e['sha256'])+'\n'
        code+='print("ALL_PACKED_HASHES_VERIFIED")\n'
        with tempfile.TemporaryFile() as f:f.write(code.encode());f.seek(0);remote(c,'python3 -',f,120)
        c['data_verified']=True;save(record,c)
    except BaseException:
        if owned:subprocess.run(['colab','stop','--session',session],timeout=60)
        if 'guard_pid' in c:
            try:os.kill(c['guard_pid'],signal.SIGTERM)
            except ProcessLookupError:pass
        raise
    return c

def smoke(connection,out):
    from .cuda_verification import verify_retrieved
    c=load(connection);out=Path(out);out.mkdir(parents=True,exist_ok=True);bundle=Path(c['bundle']).parent
    try:
        with (bundle/'gpu-smoke.py').open('rb') as f:remote(c,'python3 -',f,600)
    finally:
        archive=out/'cuda-artifacts.tar.gz'
        with archive.open('wb') as f:p=subprocess.run(client(c)+['cat /content/bc-prep-cuda-artifacts.tar.gz'],stdout=f,timeout=120)
        if p.returncode:raise RuntimeError('CUDA artifact retrieval failed')
    return verify_retrieved(archive,out/'retrieved')

def run(connection,resume=False,tracking=None):
    from .tracking import Options
    c=load(connection);options=tracking or Options()
    if not c.get('data_verified'):raise ValueError('setup has not verified the data')
    args=['python3','-m','rl_research.bc_production_training.ablation','--configs','configs','--out','/content/bc-prep-fits','--packed','packed','--device','cuda','--wandb-mode',options.mode,'--wandb-project',options.project,'--wandb-log-every',str(options.log_every)]
    if resume:args.append('--resume')
    if options.entity:args.extend(['--wandb-entity',options.entity])
    if options.group:args.extend(['--wandb-group',options.group])
    payload=dict(args=args,env=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH='/content/bc-prep/pinned-engine:/content/bc-prep'))
    if options.mode=='online':
        import wandb
        if not wandb.login(prompt=False,verify=True,timeout=20):raise RuntimeError('Authenticate locally with python -m wandb login --verify')
        api=wandb.Api(timeout=20)
        if not api.api_key:raise RuntimeError('No API key available for task-owned Colab authentication')
        payload['env']['WANDB_API_KEY']=api.api_key;payload['env']['WANDB_BASE_URL']=api.settings['base_url']
        if not options.entity:payload['env']['WANDB_ENTITY']=api.default_entity
    # The credential travels only through the encrypted SSH stdin pipe into the
    # child environment: no command-line key, file, bundle, or shell history.
    wrapper="import json,os,subprocess,sys;p=json.load(sys.stdin);e=dict(os.environ,**p['env']);sys.exit(subprocess.call(p['args'],cwd='/content/bc-prep',env=e))"
    result=subprocess.run(client(c)+['python3 -c '+shlex.quote(wrapper)],input=json.dumps(payload).encode())
    if result.returncode:raise RuntimeError('remote fit failed with exit '+str(result.returncode))
def download(connection,out):
    c=load(connection);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    command="tar --exclude='*.tmp' --exclude='*/.wandb/cache' --exclude='*/.wandb/data' -czf - -C /content bc-prep-fits"
    with out.open('wb') as f:p=subprocess.run(client(c)+[command],stdout=f)
    if p.returncode:raise RuntimeError('checkpoint retrieval failed')
    save(out.with_suffix(out.suffix+'.json'),dict(sha256=sha(out),bytes=out.stat().st_size,session=c['session']))
def restore(connection,archive):
    c=load(connection);archive=Path(archive);receipt=load(archive.with_suffix(archive.suffix+'.json'))
    if sha(archive)!=receipt['sha256']:raise ValueError('checkpoint archive hash')
    with archive.open('rb') as f:remote(c,'tar -xzf - -C /content',f)
def stop(connection):
    c=load(connection);subprocess.run(['ssh','-S',c['control'],'-O','exit','root@colab-runtime'],capture_output=True,timeout=15);subprocess.run(['colab','stop','--session',c['session']],check=True,timeout=60)
    pid=c.get('guard_pid')
    if pid:
        try:
            cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
            if c['session'].encode() in cmd and b'time.sleep' in cmd:os.kill(pid,signal.SIGTERM)
        except (OSError,ProcessLookupError):pass
    work=Path(c['work'])
    if work.parent==Path('/tmp') and work.name.startswith('tinysettler-ssh-'):shutil.rmtree(work)
    c['stopped']=True;save(connection,c)
if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);q=s.add_parser('setup');q.add_argument('--bundle',required=True);q.add_argument('--session',required=True);q.add_argument('--connection',required=True);q.add_argument('--max-minutes',type=int,default=360);q.add_argument('--max-units',type=float)
    for name in ('run','download','restore','stop','smoke'):
        q=s.add_parser(name);q.add_argument('--connection',required=True)
        if name=='run':
            q.add_argument('--resume',action='store_true')
            from .tracking import add_arguments
            add_arguments(q)
        if name in ('download','smoke'):q.add_argument('--out',required=True)
        if name=='restore':q.add_argument('--archive',required=True)
    a=vars(p.parse_args());cmd=a.pop('cmd')
    if cmd=='run':
        from .tracking import options_from_kwargs
        a['tracking']=options_from_kwargs(a)
    globals()[cmd](**a)
