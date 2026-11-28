"""W&B telemetry in a spawned process, isolated from trainer RNG and CUDA.

No raw observations/dataset shards or credentials are included in artifacts.
"""
from dataclasses import dataclass,asdict
import importlib.util,json,multiprocessing,os,queue,secrets,time,shutil
from pathlib import Path
from .data import save,sha

@dataclass
class Options:
    mode:str='online'
    project:str='tinysettler-bc'
    entity:str|None=None
    group:str|None=None
    log_every:int=10

def add_arguments(parser):
    parser.add_argument('--wandb-mode',choices=('online','offline','disabled'),default=os.environ.get('WANDB_MODE','online'))
    parser.add_argument('--wandb-project',default=os.environ.get('WANDB_PROJECT','tinysettler-bc'))
    parser.add_argument('--wandb-entity',default=os.environ.get('WANDB_ENTITY'))
    parser.add_argument('--wandb-group',default=os.environ.get('WANDB_RUN_GROUP'))
    parser.add_argument('--wandb-log-every',type=int,default=10)
def options_from_kwargs(kwargs):
    return Options(**{key:kwargs.pop('wandb_'+key) for key in ('mode','project','entity','group','log_every')})
def scalars(value,prefix=''):
    result={}
    for key,item in value.items():
        name=prefix+'/'+str(key) if prefix else str(key)
        if isinstance(item,dict):result.update(scalars(item,name))
        elif isinstance(item,(int,float)) and not isinstance(item,bool):result[name]=item
    return result

def _worker(inbox,status,options,identity,out,config):
    run=None
    try:
        for name,folder in [('WANDB_CACHE_DIR','cache'),('WANDB_DATA_DIR','data')]:
            path=Path(out)/'.wandb'/folder;path.mkdir(parents=True,exist_ok=True);os.environ[name]=str(path)
        import wandb
        if options['mode']=='online' and not wandb.login(prompt=False,verify=True,timeout=20):raise RuntimeError('Run python -m wandb login --verify before online tracking')
        run=wandb.init(project=identity['project'],entity=identity.get('entity'),id=identity['id'],name=config.get('name','bc-fit'),group=identity['group'],job_type='bc-fit',mode=options['mode'],resume='allow' if options['mode']=='online' else None,dir=out,config=config,settings=wandb.Settings(save_code=False,disable_git=True))
        run.define_metric('trainer/update');run.define_metric('*',step_metric='trainer/update')
        status.put(dict(event='ready',url=run.url if options['mode']=='online' else None,entity=run.entity))
        while True:
            message=inbox.get()
            if message['event']=='finish':
                run.summary['completed_updates']=message['update'];run.summary['fit_status']=message['state'];run.finish(exit_code=0 if message['state']=='completed' else 1);run=None;status.put(dict(event='finished'));return
            if message['event']=='metrics':run.log(message['data'])
            elif message['event']=='checkpoint':
                artifact=wandb.Artifact(identity['artifact_name'],type='model',metadata=message['metadata'])
                for name,path in message['files'].items():artifact.add_file(path,name=name)
                aliases=['latest',f"update-{message['update']:06d}"]
                if message['best']:aliases.append('best')
                logged=run.log_artifact(artifact,aliases=aliases)
                if options['mode']=='online':
                    logged.wait(timeout=180)
                    if str(logged.state).upper()!='COMMITTED':raise RuntimeError('Artifact is not committed: '+str(logged.state))
                status.put(dict(event='durable',update=message['update'],artifact=f"{run.entity}/{identity['project']}/{logged.name}" if options['mode']=='online' else None,files=message['metadata']['files'],mode=options['mode']))
    except BaseException as exc:
        status.put(dict(event='error',message=f'{type(exc).__name__}: {exc}'))
        if run is not None:
            try:run.finish(exit_code=1)
            except BaseException:pass

class Tracker:
    def __init__(self,out,options,config,teacher_hash,code_hash):
        self.out=Path(out);self.options=options;self.enabled=options.mode!='disabled';self.pending=[];self.last_update=0;self.process=None
        if not self.enabled:return
        if options.log_every<1:raise ValueError('W&B log interval must be positive')
        if importlib.util.find_spec('wandb') is None:raise RuntimeError('Install requirements-tracking.txt, or pass --wandb-mode disabled')
        self.out.mkdir(parents=True,exist_ok=True);path=self.out/'wandb-run.json';signature=dict(project=options.project,entity=options.entity,group=options.group or self.out.parent.name,packed_manifest_sha256=config['packed_manifest_sha256'],fit_name=config.get('name','bc-fit'),seed=config['seed'])
        if path.exists():
            self.identity=json.loads(path.read_text())
            if any(self.identity[k]!=v for k,v in signature.items() if not ((k=='entity' and v is None) or (k=='group' and options.group is None))):raise ValueError('W&B resume identity/project/group mismatch')
        else:
            rid=secrets.token_hex(8);self.identity=dict(signature,id=rid,artifact_name=f"{config.get('name','bc-fit')}-{rid}-checkpoints");save(path,self.identity)
        context=multiprocessing.get_context('spawn');self.inbox=context.Queue(maxsize=256);self.status=context.Queue()
        metadata=dict(config,teacher_hash=teacher_hash,training_code_sha256=code_hash,tracking_mode=options.mode)
        self.process=context.Process(target=_worker,args=(self.inbox,self.status,asdict(options),self.identity,str(self.out),metadata),daemon=True);self.process.start()
        try:
            msg=self.status.get(timeout=90)
            if msg['event']!='ready':raise RuntimeError(msg.get('message','W&B initialization failed'))
            if self.identity.get('entity') is None and msg['entity']:
                self.identity['entity']=msg['entity'];save(path,self.identity)
            save(self.out/'wandb-status.json',dict(authenticated=options.mode=='online',mode=options.mode,run_id=self.identity['id'],url=msg['url'],entity=msg['entity']))
        except BaseException:
            self.process.terminate();self.process.join(5);raise
    def _send(self,message):
        if not self.enabled:return
        while True:
            try:msg=self.status.get_nowait()
            except queue.Empty:break
            if msg['event']=='error':raise RuntimeError('W&B worker: '+msg['message'])
        if not self.process.is_alive():raise RuntimeError('W&B tracking worker exited')
        self.inbox.put(message,timeout=10)
    def step(self,metrics):
        self.last_update=metrics['update']
        if not self.enabled:return
        self.pending.append(metrics)
        if len(self.pending)>=self.options.log_every:self.flush()
    def flush(self):
        if not self.enabled or not self.pending:return
        data={f'train/{k}':sum(float(m[k]) for m in self.pending)/len(self.pending) for k in self.pending[0] if k!='update'}
        data['trainer/update']=self.last_update;data['progress/completed_updates']=self.last_update;data['progress/fraction']=self.last_update/self.total_updates
        data['timing/updates_per_second']=1/data['train/step_seconds'];data['timing/loader_fraction']=data['train/loader_seconds']/data['train/step_seconds']
        self._send(dict(event='metrics',data=data));self.pending=[]
    def validation(self,update,development,training,counts,phases,families):
        self.last_update=update;self.flush();data={'trainer/update':update,**scalars(development,'development'),**scalars(training,'training_panel')}
        for key,value in counts.items():
            if key.startswith('episode:'):continue
            if key.startswith('phase:'):key='phase/'+phases[int(key.split(':')[1])]
            if key.startswith('family:'):key='action_family/'+families[int(key.split(':')[1])]
            data['sampling/'+key]=value
        self._send(dict(event='metrics',data=data))
    def checkpoint(self,update,checkpoint,metrics,best,score):
        if not self.enabled:return
        selection=json.loads((self.out/'best.json').read_text())
        # Immutable staging isolates upload from subsequent latest/best writes.
        staging=self.out/'recovery'/f'update-{update:06d}';staging.mkdir(parents=True,exist_ok=True)
        selected_path=self.out/selection.get('checkpoint',f"checkpoint-{selection['update']:06d}.pt")
        if selected_path.parent.resolve()!=self.out.resolve():raise ValueError('Selected checkpoint must belong to this fit')
        originals={'checkpoint.pt':Path(checkpoint),'best-checkpoint.pt':selected_path,'best-export.pt':self.out/'best-export.pt','best.json':self.out/'best.json','metrics.json':Path(metrics),'wandb-run.json':self.out/'wandb-run.json'}
        for name in ('config.json','subset.json','progress.json'):
            if (self.out/name).exists():originals[name]=self.out/name
        for name,path in originals.items():shutil.copy2(path,staging/name)
        hashes={name:dict(sha256=sha(staging/name),bytes=(staging/name).stat().st_size) for name in originals}
        receipt=dict(update=update,selected_update=selection['update'],latest_checkpoint_filename=Path(checkpoint).name,selected_checkpoint_filename=selected_path.name,files=hashes,packed_manifest_sha256=self.identity['packed_manifest_sha256'],run_id=self.identity['id'])
        save(staging/'recovery.json',receipt)
        files={name:str((staging/name).resolve()) for name in [*originals,'recovery.json']}
        self._send(dict(event='checkpoint',update=update,best=best,files=files,metadata=dict(update=update,best=best,development_excess_ce=score,checkpoint_sha256=sha(checkpoint),packed_manifest_sha256=self.identity['packed_manifest_sha256'],run_id=self.identity['id'],files=hashes)))
        # A queued upload is not durable. Stop at this boundary on any outage.
        message=self.status.get(timeout=240)
        if message['event']!='durable' or message['update']!=update:raise RuntimeError('Checkpoint persistence failed: '+str(message))
        message['verified_epoch']=time.time();save(staging/'durable.json',message);save(self.out/'durable-latest.json',dict(message,path=str(staging.resolve())))
        with (self.out/'wandb-artifacts.jsonl').open('a') as f:f.write(json.dumps(message)+'\n')
        # Only superseded task-owned payloads; keep metric/selection provenance.
        for path in (self.out/'recovery').glob('update-*'):
            if path!=staging:shutil.rmtree(path)
        for path in self.out.glob('checkpoint-*.pt'):
            if path.name not in {Path(checkpoint).name,selected_path.name}:path.unlink()
    def close(self,update,state='completed'):
        if not self.enabled:return
        self.last_update=update;self.flush();self._send(dict(event='finish',update=update,state=state));self.process.join(90)
        if self.process.is_alive():self.process.terminate();self.process.join(5);raise RuntimeError('W&B finish timed out; local checkpoints remain intact')
        errors=[]
        while True:
            try:msg=self.status.get_nowait()
            except queue.Empty:break
            if msg['event']=='error':errors.append(msg['message'])
        if errors:raise RuntimeError('W&B finish: '+'; '.join(errors))
        if self.process.exitcode!=0:raise RuntimeError('W&B worker failed during shutdown')
        save(self.out/'wandb-finished.json',dict(mode=self.options.mode,run_id=self.identity['id'],update=update,status=state))

def restore_artifact(artifact,out):
    import wandb,shutil
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'latest.pt').exists() or (out/'wandb-run.json').exists():raise ValueError('Restore requires a fresh output directory')
    downloaded=Path(wandb.Api(timeout=30).artifact(artifact,type='model').download(root=str(out)))
    restore_recovery(downloaded,out)
    return out/'latest.pt'

def restore_recovery(source,out):
    """Verify a complete compact set and reconstruct the trainer's exact layout."""
    source=Path(source);out=Path(out);receipt=json.loads((source/'recovery.json').read_text())
    if any(Path(name).name!=name for name in receipt['files']):raise ValueError('Invalid recovery member filename')
    for name,item in receipt['files'].items():
        if sha(source/name)!=item['sha256'] or (source/name).stat().st_size!=item['bytes']:raise ValueError('Recovery hash: '+name)
    out.mkdir(parents=True,exist_ok=True)
    for name in receipt['files']:
        if (source/name).resolve()!=(out/name).resolve():
            tmp=out/(name+'.restore-tmp');shutil.copy2(source/name,tmp);os.replace(tmp,out/name)
    tmp=out/'latest.pt.restore-tmp';shutil.copy2(source/'checkpoint.pt',tmp);os.replace(tmp,out/'latest.pt')
    latest_name=receipt.get('latest_checkpoint_filename',f"checkpoint-{receipt['update']:06d}.pt")
    selected_name=receipt.get('selected_checkpoint_filename',f"checkpoint-{receipt['selected_update']:06d}.pt")
    for name in (latest_name,selected_name):
        if Path(name).name!=name:raise ValueError('Invalid recovery checkpoint filename')
    shutil.copy2(source/'checkpoint.pt',out/latest_name)
    if selected_name!=latest_name:shutil.copy2(source/'best-checkpoint.pt',out/selected_name)
    save(out/'recovery-verified.json',receipt)
    save(out/'recovery.json',receipt)
    return receipt

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--artifact',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(restore_artifact(a.artifact,a.out))
