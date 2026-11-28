"""One optional T4, absolute wall/unit guard, retrieval, task-owned shutdown."""
import argparse,json,os,re,signal,subprocess,sys,tarfile,time
from pathlib import Path
import numpy as np
import torch
from .data import save
from rl_research.bc_dagger_stage1.fit import load_model

def verify_retrieved(archive,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as tar:tar.extractall(out,filter='data')
    root=out/'cuda-smoke'
    if (root/'status.json').exists():
        status=json.loads((root/'status.json').read_text())
        if not status.get('smoke_passed') or not status.get('benchmark_passed'):
            save(out/'vps-export-verification.json',dict(passed=False,remote_status=status,child_log=str(root/'command.log')))
            raise RuntimeError('CUDA child failed; retrieved command.log and status.json retain the diagnosis')
    probe=np.load(root/'export-probe.npz');model=load_model(root/'export.pt');torch.set_num_threads(1)
    with torch.no_grad():q,v=model(torch.from_numpy(probe['x']));p=q.masked_fill(~torch.from_numpy(probe['mask']),-1e9).softmax(-1).numpy();val=v.sigmoid().numpy()
    pd=float(np.abs(p-probe['prob']).max());vd=float(np.abs(val-probe['value']).max());actions=np.array_equal(p.argmax(-1),probe['actions']);passed=pd<=2e-5 and vd<=2e-5 and actions
    receipt=dict(passed=passed,probability_max_abs=pd,value_max_abs=vd,tolerance=2e-5,greedy_actions_equal=actions,cpu_export_path=str((root/'export.pt').resolve()))
    save(out/'vps-export-verification.json',receipt)
    if not passed:raise ValueError('retrieved CUDA export differs on VPS CPU')
    return receipt

def run(bundle,report,session,prior_seconds=0.,prior_units=0.,keep_on_failure=False):
    report=Path(report).resolve();report.mkdir(parents=True,exist_ok=True);bundle=Path(bundle).resolve();b=json.loads(bundle.read_text());transport=bundle.parent;start=time.monotonic();deadline=start+max(0,2700-prior_seconds-90);owned=False;allocated=False;rate=None;events=[];guard=None;result=dict(cuda_ready=False,session=session,limits=dict(cumulative_allocated_seconds=2700,cumulative_compute_units=2,prior_seconds=prior_seconds,prior_units=prior_units),full_ablation_started=False)
    def command(args,timeout=300):
        remaining=deadline-time.monotonic()
        if remaining<30:raise TimeoutError('allocation/retrieval guard')
        before=time.monotonic();proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
        try:output,_=proc.communicate(timeout=min(timeout,max(1,remaining-20)))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:output,_=proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);output,_=proc.communicate()
            events.append(dict(command=args,seconds=time.monotonic()-before,output=output[-12000:],timeout=True));raise
        events.append(dict(command=args,seconds=time.monotonic()-before,returncode=proc.returncode,output=output[-16000:]));save(report/'cuda-command-ledger.json',events);print(json.dumps(dict(command=args[:3],seconds=time.monotonic()-before,returncode=proc.returncode)),flush=True)
        if proc.returncode:raise RuntimeError('command failed: '+repr(args[:3])+': '+output[-1500:])
        return output
    try:
        existing=command(['colab','sessions'],60)
        if session in existing:raise ValueError('session name already owned elsewhere; choose a fresh name')
        before_usage=command(['colab','usage'],60);result['usage_before']=before_usage
        # Mark ownership before requesting: also clean up a timed-out successful allocation.
        owned=True
        deadline_file=report/'allocation-deadline.json';save(deadline_file,dict(deadline_epoch=time.time()+max(1,deadline-time.monotonic())))
        guard_code='import json,time,subprocess\nfrom pathlib import Path\np=Path('+repr(str(deadline_file))+')\nwhile True:\n remaining=json.loads(p.read_text())["deadline_epoch"]-time.time()\n if remaining<=0:break\n time.sleep(min(5,remaining))\nsubprocess.run(["colab","stop","--session",'+repr(session)+'],timeout=60)\n'
        guard=subprocess.Popen([sys.executable,'-c',guard_code],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True);result['watchdog_pid']=guard.pid
        command(['colab','new','--session',session,'--gpu','T4'],300);allocated=True;result['allocated']=True
        usage=command(['colab','usage'],60);result['usage_allocated']=usage
        match=re.search(r'Usage rate:\s*([0-9.]+)\s*/hr',usage)
        if not match or float(match.group(1))<=0:raise RuntimeError('cannot establish current unit rate; stop rather than risk budget')
        rate=float(match.group(1));deadline=start+min(2700-prior_seconds,(2-prior_units)/rate*3600)-90;result['rate_units_per_hour']=rate;save(deadline_file,dict(deadline_epoch=time.time()+max(1,deadline-time.monotonic())))
        command(['colab','upload','--session',session,b['code_config']['local'],'content/bc-prep-code.tar.gz'],120)
        bootstrap_output=command(['colab','exec','--session',session,'--file',str(transport/'bootstrap.py'),'--timeout','300'],360)
        if 'BC_BOOTSTRAP_READY' not in bootstrap_output:raise RuntimeError('Remote bootstrap failed despite CLI exit zero: '+bootstrap_output[-4000:])
        command([sys.executable,'-m','rl_research.bc_production_training.transport','upload','--bundle',str(bundle),'--session',session],max(1,deadline-time.monotonic()-300))
        smoke_output=command(['colab','exec','--session',session,'--file',str(transport/'gpu-smoke.py'),'--timeout','600'],660)
        if 'BC_CUDA_ARTIFACT_READY' not in smoke_output:raise RuntimeError('Remote CUDA script ended before packaging; attempt child-log rescue')
        destination=report/'cuda-artifacts.tar.gz';command(['colab','download','--session',session,'content/bc-prep-cuda-artifacts.tar.gz',str(destination)],180)
        result['export_verification']=verify_retrieved(destination,report/'cuda-retrieved');result['cuda_ready']=True
    except BaseException as exc:result['error']=repr(exc)
    finally:
        if allocated and not result.get('cuda_ready') and time.monotonic()+70<deadline:
            try:
                rescue=subprocess.run(['colab','download','--session',session,'content/bc-prep/cuda-smoke/command.log',str(report/'rescued-child-command.log')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60);result['child_log_rescue_returncode']=rescue.returncode;result['child_log_rescue_output']=rescue.stdout
            except BaseException as exc:result['child_log_rescue_error']=repr(exc)
        keep_runtime=bool(owned and allocated and keep_on_failure and not result.get('cuda_ready') and time.monotonic()+120<deadline)
        result['runtime_kept_for_debugging']=keep_runtime
        if owned and not keep_runtime:
            # Cleanup runs even when the work deadline has expired.
            try:
                stop=subprocess.run(['colab','stop','--session',session],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60);result['stop_returncode']=stop.returncode;result['stop_output']=stop.stdout
                if stop.returncode==0 and guard is not None:guard.terminate();guard.wait(timeout=5)
            except BaseException as exc:result['stop_error']=repr(exc)
        result['allocation_request_made']=owned;result['allocated']=allocated;result['wall_seconds_including_setup_retrieval_shutdown']=time.monotonic()-start;result['units_upper_estimate']=result['wall_seconds_including_setup_retrieval_shutdown']*rate/3600 if rate else None
        try:
            after=subprocess.run(['colab','usage'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60);result['usage_after']=after.stdout
            sessions=subprocess.run(['colab','sessions'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60);result['sessions_after']=sessions.stdout
            if session not in sessions.stdout and guard is not None and guard.poll() is None:guard.terminate();guard.wait(timeout=5)
            result['task_session_stopped']=session not in sessions.stdout
            if not result['task_session_stopped']:result['cuda_ready']=False
            before_match=re.search(r'Current balance:\s*([0-9.]+)',result.get('usage_before',''));after_match=re.search(r'Current balance:\s*([0-9.]+)',after.stdout)
            if before_match and after_match:result['account_balance_delta_units']=float(before_match.group(1))-float(after_match.group(1))
        except BaseException as exc:result['account_audit_error']=repr(exc)
        save(report/'cuda-readiness.json',result);save(report/'cuda-command-ledger.json',events)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--report',required=True);p.add_argument('--session',required=True);p.add_argument('--prior-seconds',type=float,default=0);p.add_argument('--prior-units',type=float,default=0);p.add_argument('--keep-on-failure',action='store_true');a=p.parse_args();result=run(**vars(a));print(json.dumps(result));sys.exit(0 if result['cuda_ready'] else 1)
