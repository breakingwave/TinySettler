"""Detached, disk-monitored GPU supervisor with compact verified VPS mirrors.

Only sessions recorded in this campaign are started/stopped. Scientific trainer
and sampler remain frozen; this module handles transport, accounting and recovery.
"""
import argparse,json,math,os,shlex,shutil,subprocess,sys,tarfile,tempfile,time,traceback,fcntl
from pathlib import Path
from rl_research.bc_production_training.data import save,sha
from rl_research.bc_production_training import ssh_transport as ssh
from rl_research.bc_production_training.tracking import restore_recovery

PY=sys.executable

def append(path,record):
    with Path(path).open('a') as f:f.write(json.dumps({'epoch':time.time(),**record},sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
def read(path):return json.loads(Path(path).read_text())
def command(c,code,timeout=60):
    result=subprocess.run(ssh.client(c)+['python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=timeout)
    if result.returncode:raise RuntimeError('SSH query failed: '+result.stderr[-1000:])
    return json.loads(result.stdout)
def scan(c):
    return command(c,"import pathlib,json;p=pathlib.Path('/content/bc-campaign');print(json.dumps(dict(status=json.loads((p/'job-status.json').read_text()) if (p/'job-status.json').exists() else {'state':'starting'},recovery={str(f.parent.relative_to(p)):json.loads(f.read_text()) for f in p.glob('**/durable-latest.json')},identities={str(f.parent.relative_to(p)):json.loads(f.read_text()) for f in p.glob('**/wandb-run.json') if 'recovery' not in f.parts},fits={str(f.parent.relative_to(p)):json.loads(f.read_text()) for f in list(p.glob('fits/*/progress.json'))+list(p.glob('refits/*/*/progress.json'))},probe=json.loads((p/'durability-probe/receipt.json').read_text()) if (p/'durability-probe/receipt.json').exists() else None,free=__import__('shutil').disk_usage('/content').free)))")
def pull(c,remote_dir,destination,members=None):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryFile() as f:
        members=members or ['.']
        result=subprocess.run(ssh.client(c)+["tar --exclude='.wandb' --exclude='*.tmp' -czf - -C "+shlex.quote(remote_dir)+' '+shlex.join(members)],stdout=f,stderr=subprocess.PIPE,timeout=120)
        if result.returncode:raise RuntimeError('Compact pull failed: '+result.stderr.decode()[-1000:])
        f.seek(0)
        with tarfile.open(fileobj=f,mode='r:gz') as tar:tar.extractall(destination,filter='data')
def mirror(c,campaign,snapshot):
    bulk=Path(campaign['bulk']);report=Path(campaign['report'])
    for relative,identity in snapshot.get('identities',{}).items():save(bulk/relative/'wandb-run.json',identity)
    for relative,event in snapshot['recovery'].items():
        target=bulk/relative;receipt=target/'recovery-verified.json'
        if receipt.exists() and read(receipt)['update']>=event['update'] and read(receipt)['run_id']==snapshot.get('identities',{}).get(relative,{}).get('id',read(receipt)['run_id']):continue
        incoming=bulk/'incoming'/relative
        if incoming.exists():shutil.rmtree(incoming)
        pull(c,event['path'],incoming);verified=restore_recovery(incoming,target)
        if (target/'metrics.json').exists():shutil.copy2(target/'metrics.json',target/f"metrics-{verified['update']:06d}.json")
        save(target/f"selection-{verified['update']:06d}.json",read(target/'best.json'))
        save(target/'durable-latest.json',event)
        append(report/'stages.jsonl',dict(stage='checkpoint',event='vps_mirror_verified',fit=relative,update=verified['update'],artifact=event['artifact'],bytes=sum(x['bytes'] for x in verified['files'].values())))
        # The latest set and selected optimizer are now independently verified.
        keep={verified.get('latest_checkpoint_filename',f"checkpoint-{verified['update']:06d}.pt"),verified.get('selected_checkpoint_filename',f"checkpoint-{verified['selected_update']:06d}.pt")}
        for path in target.glob('checkpoint-*.pt'):
            if path.name not in keep:path.unlink()
        shutil.rmtree(incoming)
    if snapshot.get('probe'):
        save(report/'cuda-durability-probe.json',snapshot['probe'])
        if not (bulk/'durability-probe/export-probe.npz').exists():
            pull(c,'/content/bc-campaign/durability-probe',bulk/'durability-probe-raw',members=['receipt.json','export-probe.npz','fresh-restore/best-export.pt'])
            # Probe is tiny; preserve only its CPU export, vectors and receipts.
            dest=bulk/'durability-probe';dest.mkdir(exist_ok=True)
            for name in ['receipt.json','export-probe.npz']:
                shutil.copy2(bulk/'durability-probe-raw'/name,dest/name)
            shutil.copy2(bulk/'durability-probe-raw/fresh-restore/best-export.pt',dest/'best-export.pt')
            shutil.rmtree(bulk/'durability-probe-raw')
            import numpy as np,torch
            from rl_research.bc_dagger_stage1.fit import load_model
            x=np.load(dest/'export-probe.npz');model=load_model(dest/'best-export.pt','cpu')
            with torch.no_grad():
                q,v=model(torch.from_numpy(x['x']));p=q.masked_fill(~torch.from_numpy(x['mask']),-1e9).softmax(-1).numpy();value=v.sigmoid().numpy()
            pd=float(np.max(np.abs(p-x['prob'])));vd=float(np.max(np.abs(value-x['value'])));actions=bool(np.array_equal(p.argmax(-1),x['actions']))
            if pd>2e-5 or vd>2e-5 or not actions:raise RuntimeError('Retrieved VPS CPU export verification failed')
            save(report/'vps-export-check.json',dict(passed=True,probability_max_abs=pd,value_max_abs=vd,actions_equal=actions,tolerance=2e-5))

def credential_payload(campaign,args):
    import wandb
    if not wandb.login(prompt=False,verify=True,timeout=20):raise RuntimeError('Existing W&B authentication failed')
    api=wandb.Api(timeout=30)
    return dict(args=args,env=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONPATH='/content/bc-prep/pinned-engine:/content/bc-prep',WANDB_API_KEY=api.api_key,WANDB_BASE_URL=api.settings['base_url'],WANDB_ENTITY=campaign['entity']))
def start_job(c,campaign,stage):
    args=['python3','-m','rl_research.bc_campaign.gpu_job','--group',campaign['group'],'--stage',stage]
    wrapper="import json,os,subprocess,sys,pathlib;p=json.load(sys.stdin);d=pathlib.Path('/content/bc-campaign');d.mkdir(exist_ok=True);f=(d/'job.log').open('ab');q=subprocess.Popen(p['args'],cwd='/content/bc-prep',env=dict(os.environ,**p['env']),stdout=f,stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps({'pid':q.pid}))"
    result=subprocess.run(ssh.client(c)+['python3 -c '+shlex.quote(wrapper)],input=json.dumps(credential_payload(campaign,args)).encode(),capture_output=True,timeout=60)
    if result.returncode:raise RuntimeError('Detached remote launch failed')
    return json.loads(result.stdout)
def push_recovery(c,campaign):
    fits=Path(campaign['bulk'])/'fits'
    if not any(fits.glob('*/wandb-run.json')):return
    with tempfile.TemporaryFile() as f:
        with tarfile.open(fileobj=f,mode='w:gz') as t:
            for folder in sorted(fits.iterdir()):
                if folder.is_dir():
                    for p in folder.iterdir():
                        if p.is_file() and (p.suffix in {'.json','.jsonl','.pt'}):t.add(p,arcname='fits/'+folder.name+'/'+p.name)
        f.seek(0);ssh.remote(c,'mkdir -p /content/bc-campaign; tar -xzf - -C /content/bc-campaign',f,180)

def stage_round(c,campaign,round_index):
    """Transport only immutable deltas, indexes and compact continuation states."""
    report=Path(campaign['report']);bulk=Path(campaign['bulk']);prepared=read(report/f'round-{round_index}-prepared.json')
    if round_index not in (1,2) or prepared['round']!=round_index or set(prepared['recipes'])!={'A','B'}:raise ValueError('Invalid controlled round/branches')
    for name,expected in prepared['files'].items():
        if sha(name)!=expected:raise ValueError('Prepared GPU input changed: '+name)
    root=f'/content/bc-prep/round-inputs/round-{round_index}';entries={};recipes={}
    def add(local,remote):
        local=Path(local)
        if local.is_symlink() or not local.is_file():raise ValueError('GPU input must be a regular file: '+str(local))
        entries[remote]=local;return '/content/bc-prep/'+remote
    for branch,recipe in prepared['recipes'].items():
        prefix=f'round-inputs/round-{round_index}'
        config=Path(recipe['config']);remote_config=add(config,prefix+'/configs/'+config.name)
        cfg=read(config)
        if Path(cfg['subset']).name!=cfg['subset']:raise ValueError('Subset must be a config-local filename')
        add(config.parent/cfg['subset'],prefix+'/configs/'+cfg['subset'])
        composite=add(Path(recipe['composite'])/'manifest.json',prefix+'/composite-'+branch+'/manifest.json')
        overrides=[]
        for i,component in enumerate(recipe['component_roots']):
            if i==0:overrides.append('/content/bc-prep/packed');continue
            remote_component='delta/round-'+str(i);overrides.append('/content/bc-prep/'+remote_component)
            for p in Path(component).iterdir():
                if p.is_file():add(p,remote_component+'/'+p.name)
        relocated=dict(config_path=remote_config,composite=str(Path(composite).parent),component_roots=overrides,device='cuda',out=f'/content/bc-campaign/refits/round-{round_index}/{branch}')
        for key in ('parent_checkpoint','eligible_checkpoint','eligible_export','eligible_selection'):
            p=Path(recipe[key]);relocated[key]=add(p,prefix+'/parents/'+sha(p)+p.suffix)
        recipes[branch]=relocated
        # Resume only this exact round, never use selected as latest.
        old=bulk/'refits'/f'round-{round_index}'/branch
        if old.exists():
            for p in old.iterdir():
                if p.is_file() and p.suffix in {'.json','.jsonl','.pt'} and ((old/'latest.pt').exists() or p.name=='wandb-run.json'):add(p,'../bc-campaign/refits/round-'+str(round_index)+'/'+branch+'/'+p.name)
    recipe_path=bulk/f'gpu-recipes-round-{round_index}.json';save(recipe_path,dict(round=round_index,recipes=recipes,files={str(Path('/content/bc-prep')/remote):sha(local) for remote,local in entries.items()}));add(recipe_path,f'round-inputs/round-{round_index}/recipes.json')
    with tempfile.TemporaryFile() as f:
        with tarfile.open(fileobj=f,mode='w:gz') as tar:
            for remote,local in entries.items():
                # Resume states belong under /content/bc-campaign, with a safe
                # archive name relative to /content (never a ../ tar member).
                arc=str(Path('bc-prep')/remote)
                if remote.startswith('../bc-campaign/'):arc=remote[3:]
                tar.add(local,arcname=arc,recursive=False)
        f.seek(0);ssh.remote(c,'tar -xzf - -C /content',f,600)
    verification='import pathlib,hashlib,json\nr=json.loads(pathlib.Path('+repr(root+'/recipes.json')+').read_text())\nfor name,expected in r["files"].items():\n with pathlib.Path(name).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==expected,name\nprint(json.dumps({"verified":True,"files":len(r["files"])}))'
    receipt=command(c,verification,120);save(report/f'round-{round_index}-gpu-transfer.json',receipt)

def _run(report,stage='bc'):
    report=Path(report).resolve();campaign=read(report/'campaign.json');bulk=Path(campaign['bulk']);ledger=report/'allocations.jsonl'
    events=[json.loads(x) for x in ledger.read_text().splitlines()] if ledger.exists() else []
    consumed=sum(e.get('allocated_seconds',0) for e in events if e['event']=='stopped')
    consumed_units=sum(e.get('unit_upper_estimate',0) for e in events if e['event']=='stopped')
    if any(e['event']=='allocated' and not any(z['event']=='stopped' and z['session']==e['session'] for z in events) for e in events):raise RuntimeError('Prior owned allocation unresolved; inspect connection and recover it before allocating another')
    remaining=campaign['max_gpu_seconds']-consumed
    if remaining<300 or consumed_units>=campaign['max_compute_units']:raise RuntimeError('Campaign T4 time/unit budget exhausted')
    before=subprocess.check_output(['colab','usage'],text=True);(report/'usage-before.txt').write_text(before)
    session='tinysettler-'+campaign['id']+'-'+stage+'-'+time.strftime('%H%M%S',time.gmtime());connection=bulk/(stage+'-connection.json');started=time.time();owned=None
    append(ledger,dict(event='allocated',session=session,stage=stage,allocation_epoch=started,remaining_seconds=remaining))
    save(report/'campaign-status.json',dict(state='running',stage=stage,task_session=session,supervisor_pid=os.getpid(),started_epoch=started))
    try:
        bundle=report/('transport-'+stage)/'bundle.json'
        if not bundle.exists():bundle=report/'transport/bundle.json'
        owned=ssh.setup(bundle,session,connection,max_minutes=min(360,int(remaining//60)))
        after=subprocess.check_output(['colab','usage'],text=True);(report/'usage-after-allocation.txt').write_text(after)
        import re
        rate=lambda s:float(re.search(r'Usage rate:\s*([0-9.]+)',s).group(1))
        marginal=rate(after)-rate(before)
        if marginal<=0:raise RuntimeError('Unable to establish positive marginal task compute rate')
        unit_seconds=(campaign['max_compute_units']-consumed_units)*3600/marginal
        remaining=min(remaining,unit_seconds)
        if remaining<180:raise RuntimeError('Measured rate leaves insufficient campaign allocation budget')
        save(Path(owned['work'])/'deadline.json',dict(deadline=started+remaining-60))
        append(ledger,dict(event='rate',session=session,marginal_units_per_hour=marginal,aggregate_before=rate(before),aggregate_after=rate(after)))
        if stage=='bc':push_recovery(owned,campaign)
        elif stage in ('refit-1','refit-2'):stage_round(owned,campaign,int(stage[-1]))
        else:raise ValueError('Unknown GPU stage')
        job=start_job(owned,campaign,stage);append(report/'stages.jsonl',dict(stage=stage,event='remote_started',**job))
        failures=0
        while True:
            try:
                snap=scan(owned)
                try:mirror(owned,campaign,snap)
                except RuntimeError as exc:
                    # A just-committed newer generation may rotate the scanned
                    # staging directory before a pull starts. Re-scan once.
                    if 'Compact pull failed:' not in str(exc):raise
                    snap=scan(owned);mirror(owned,campaign,snap)
                failures=0
                elapsed=time.time()-started;save(report/'campaign-status.json',dict(state='running',stage=stage,task_session=session,supervisor_pid=os.getpid(),allocated_seconds_total=consumed+elapsed,remaining_gpu_seconds=remaining-elapsed,estimated_task_compute_units=consumed_units+elapsed*marginal/3600,remote=snap))
                append(report/'resources.jsonl',dict(stage=stage,disk_free_bytes=shutil.disk_usage('/').free,gpu_disk_free_bytes=snap['free'],allocated_seconds=consumed+elapsed))
                if shutil.disk_usage('/').free<2*1024**3:raise RuntimeError('VPS disk reserve below2GiB; safe stop, verified backups retained')
                if snap['status']['state'] in {'completed','interrupted'}:
                    # Small complete history only; never download all checkpoints.
                    command(owned,"import pathlib,tarfile,json;p=pathlib.Path('/content/bc-campaign');t=tarfile.open('/content/bc-history.tar.gz','w:gz');[t.add(f,arcname=str(f.relative_to(p))) for f in p.rglob('*') if f.is_file() and '.wandb' not in f.parts and 'recovery' not in f.parts and f.suffix in {'.json','.jsonl','.log'}];t.close();print(json.dumps({'ok':True}))")
                    archive=bulk/'bc-history.tar.gz'
                    with archive.open('wb') as f:subprocess.run(ssh.client(owned)+['cat /content/bc-history.tar.gz'],stdout=f,check=True,timeout=120)
                    with tarfile.open(archive) as t:t.extractall(bulk,filter='data')
                    archive.unlink()
                    save(report/'gpu-stage-result.json',snap)
                    if snap['status']['state']!='completed':raise RuntimeError('Remote stage interrupted: '+str(snap['status']))
                    append(report/'stages.jsonl',dict(stage=stage,event='completed'));break
            except (subprocess.TimeoutExpired,ConnectionError) as exc:
                failures+=1;append(report/'stages.jsonl',dict(stage=stage,event='transport_retry',error=repr(exc)))
                if failures>=3:raise
            time.sleep(15)
    except BaseException as exc:
        save(report/'campaign-status.json',dict(state='interrupted',stage=stage,error=repr(exc),traceback=traceback.format_exc(),resume=f'{PY} -m rl_research.bc_campaign.control --report {report} --stage {stage}'));raise
    finally:
        stopped_ok=False
        try:
            if owned:ssh.stop(connection)
            else:subprocess.run(['colab','stop','--session',session],timeout=60,check=True)
            stopped_ok=True
        finally:
            duration=time.time()-started;append(ledger,dict(event='stopped' if stopped_ok else 'stop_failed',session=session,stage=stage,allocated_seconds=duration,unit_upper_estimate=duration*locals().get('marginal',2.3)/3600))
    save(report/'campaign-status.json',dict(state=stage+'_complete',stage=stage,allocated_seconds_total=consumed+duration,estimated_compute_units_total=consumed_units+duration*marginal/3600,next='CPU evaluation/collection'))

def run(report,stage='bc'):
    report=Path(report).resolve()
    with (report/'gpu-supervisor.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError('Another task GPU supervisor owns this campaign') from exc
        return _run(report,stage)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',required=True);p.add_argument('--stage',default='bc');run(**vars(p.parse_args()))
