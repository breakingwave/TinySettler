"""Full first-seed campaign orchestration; no work runs on import."""
import argparse,fcntl,json,os,shlex,shutil,subprocess,sys,time,traceback
from pathlib import Path
from rl_research.bc_production_training.data import save,sha
from rl_research.bc_production_training.transport import build
from .control import append,read,run as gpu_stage
from . import cpu_stages,recovery


def status(report,stage,state='running',**fields):
    record=dict(stage=stage,state=state,supervisor_pid=os.getpid(),epoch=time.time(),**fields)
    save(Path(report)/'full-campaign-status.json',record);append(Path(report)/'stages.jsonl',dict(event=state,**record))


def wait_no_gpu(report):
    while True:
        try:cpu_stages.no_owned_gpu(report);return
        except RuntimeError:time.sleep(10)


def current_data_stop(report,round_index):
    """An explicit stop request forbids resuming the old collection scope."""
    if round_index!=2:return None
    report=Path(report)
    request=report/'round-2-user-stop-collection.json'
    marker=report/'round-2-current-data-stop.json'
    if not request.exists() and not marker.exists():return None
    if not request.exists():raise RuntimeError('Current-data marker lacks the explicit user stop request')
    if not marker.exists():raise RuntimeError('Collection was stopped by the user; freeze and verify current data before resuming. No collection is permitted.')
    return marker

def prepare_followups(report,c,bulk):
    from .evaluation import prepare_followups as freeze_followups
    from .replication import prepare
    parent=read(report/'parent.json');summary=read(report/'round-2-evaluation.json')['references']['depth-2']
    choices={'parent':parent['export'],'A':str(bulk/'refits/round-2/A/best-export.pt'),'B':str(bulk/'refits/round-2/B/best-export.pt')}
    candidate=sorted(choices,key=lambda name:(-summary[name]['wins'],name))[0]
    follow=report/'followups'
    freeze_followups(c['dataset'],follow,parent['arm'],Path(c.get('reused_bc_fits',bulk/'fits')),choices[candidate],report/'configs/play-panel.json',report/'panels/dagger-development.json',exclude_jobs=[bulk/'rounds/round-1/jobs.jsonl',bulk/'rounds/round-2/jobs.jsonl'])
    # Only the primary comparison prepares a second-seed execution directory.
    if not c.get('replication_of'):
        destination=follow/'second-seed';replica_bulk=bulk.parent/(c['id']+'-second-seed')
        if not destination.exists():launch=prepare(report,destination,replica_bulk)
        else:launch=read(destination/'launch.json')
        save(follow/'second-seed-launch.json',launch)
    save(follow/'selection.json',dict(candidate=candidate,checkpoint=choices[candidate],rule='round-two D2 development wins, then fixed name; independent confirmation remains unstarted',executed=False))


def run(report,dagger_only=False):
    report=Path(report).resolve();c=read(report/'campaign.json');bulk=Path(c['bulk'])
    with (report/'full-campaign.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError('Another full campaign supervisor is active') from exc
        from .resources import start as start_resources
        resource_stop=start_resources(report)
        try:
            if dagger_only:
                if not (report/'parent.json').exists() or read(report/'bc-screen.json')['state']!='complete':raise ValueError('DAgger-only execution requires a frozen prepared parent')
            else:
                def recover_bc():
                    try:cpu_stages.no_owned_gpu(report)
                    except RuntimeError:return
                    if all(cpu_stages.fit_artifacts(bulk/'fits'/arm,20000) for arm in cpu_stages.ARMS):return
                    # A failed supervisor has already stopped its owned runtime.
                    # Reuse durable states and stable run IDs, within one ledger.
                    status(report,'bc-recovery')
                    build(c['prep'],c['packed'],report/'transport-bc',config_dir=report/'configs')
                    gpu_stage(report,stage='bc');status(report,'bc-screen')
                status(report,'bc-screen')
                if (report/'bc-screen.json').exists() and read(report/'bc-screen.json').get('state')=='complete':
                    screen=recovery.verify_completed_bc_screen(report)
                else:screen=cpu_stages.screen_ready(report,on_wait=recover_bc)
                if screen.get('state')!='complete':raise RuntimeError('BC screen stopped before completing the fixed panel')
            wait_no_gpu(report)
            for round_index in (1,2):
                if shutil.disk_usage('/').free<2*1024**3:raise RuntimeError('Insufficient two-GiB disk reserve; source data and verified recovery sets preserved')
                stopped=current_data_stop(report,round_index)
                status(report,f'dagger-current-data-{round_index}' if stopped else f'dagger-collection-{round_index}')
                if stopped:cpu_stages.prepare_dagger_round(report,round_index,current_data_stop=stopped)
                else:cpu_stages.prepare_dagger_round(report,round_index)
                finished=report/f'gpu-refit-{round_index}-complete.json'
                durable_complete=all(cpu_stages.fit_artifacts(bulk/'refits'/f'round-{round_index}'/branch,5000) for branch in ('A','B'))
                if finished.exists() and not durable_complete:raise RuntimeError('Refit completion marker has no verified complete recovery sets; recover artifacts before resume')
                if not durable_complete:
                    status(report,f'refit-{round_index}')
                    descriptor=build(c['prep'],c['packed'],report/f'transport-refit-{round_index}',config_dir=report/'configs')
                    save(report/f'refit-{round_index}-source-freeze.json',dict(code_config_sha256=descriptor['code_config']['sha256'],bundle_content_sha256=descriptor['content_sha256'],parent_source_root=str(Path.cwd())))
                    gpu_stage(report,stage=f'refit-{round_index}')
                    save(finished,dict(completed_epoch=time.time(),result=read(report/'gpu-stage-result.json')))
                status(report,f'dagger-evaluation-{round_index}')
                if (report/f'round-{round_index}-evaluation.json').exists():recovery.verify_completed_dagger_round(report,round_index)
                else:cpu_stages.evaluate_dagger_round(report,round_index)
            status(report,'analysis')
            prepare_followups(report,c,bulk)
            from .report import generate
            readiness=generate(report)
            if not readiness['campaign_complete']:raise RuntimeError('Results fail campaign completeness checks; retained as incomplete')
            status(report,'complete','completed')
            final=read(report/'full-campaign-status.json');final['findings']=str(report/'findings.md');save(report/'campaign-status.json',final)
        except BaseException as exc:
            status(report,'interrupted','interrupted',error=repr(exc),traceback=traceback.format_exc(),resume=f'{sys.executable} -m rl_research.bc_campaign.campaign run --report {shlex.quote(str(report))}')
            raise
        finally:resource_stop.set()


def start(report):
    report=Path(report).resolve();f=(report/'full-supervisor.log').open('ab')
    p=subprocess.Popen([sys.executable,'-u','-m','rl_research.bc_campaign.campaign','run','--report',str(report)],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    save(report/'full-supervisor.json',dict(pid=p.pid,source_root=str(Path.cwd()),started_epoch=time.time()));return p.pid


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['run','start','status','report']);p.add_argument('--report',required=True);p.add_argument('--dagger-only',action='store_true');a=p.parse_args()
    if a.command=='run':run(a.report,a.dagger_only)
    elif a.command=='start':print(start(a.report))
    elif a.command=='status':print(json.dumps(read(Path(a.report)/'full-campaign-status.json'),indent=2))
    else:
        from .report import generate
        print(json.dumps(generate(a.report)))
if __name__=='__main__':main()
