"""Reserve budget before each non-detached invocation, including failed attempts."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

HERE = Path(__file__).resolve().parent
LEDGER = HERE/'evidence/modal.jsonl'
APP = 'tinysettler-ab2-t4-dev'
RATES = dict(gpu=.59/3600,cpu_core=.0473/3600,memory_gib=.008/3600,
             volume_gib_month=.09,egress_gib=.04)
EXPECTED_SECONDS = dict(smoke=30,subset=180,audit=900,benchmark=1200,trainer=1200,hybrid=150)


def append(file, row):
    row['utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    file.write(json.dumps(row)+'\n')
    file.flush()
    os.fsync(file.fileno())


def shutdown_receipt(ids):
    """Only stop IDs emitted by this invocation and bearing this app name."""
    evidence = []
    for attempt in range(6):
        try:
            proc = subprocess.run(['modal','app','list','--json'],text=True,capture_output=True,timeout=20)
            rows = [r for r in json.loads(proc.stdout) if r['app_id'] in ids and r['description']==APP]
        except (ValueError,subprocess.TimeoutExpired):
            return dict(verified=False,observations=evidence)
        evidence.append(rows)
        if len(rows)==len(ids) and all(r['state'].lower()=='stopped' and int(r['tasks'])==0 for r in rows):
            return dict(verified=True,observations=evidence)
        if attempt==2:
            for row in rows:
                if row['state'].lower()!='stopped':
                    subprocess.run(['modal','app','stop','--yes',row['app_id']],timeout=30,check=True)
        time.sleep(3)
    return dict(verified=False,observations=evidence)


def run(stage):
    smoke = stage=='smoke'
    duration = 300 if smoke else 3600
    cores, gib = (1,1) if smoke else (2,8)
    per_second = RATES['gpu']+cores*RATES['cpu_core']+gib*RATES['memory_gib']
    # Includes image build/startup and shutdown headroom. Keep reservations
    # outstanding until usage is reconciled, including any interrupted runs.
    build_allowance = .28 if smoke else 1.50
    reserve = round((duration+60)*per_second+build_allowance+.005,3)
    wall_limit = 900 if smoke else 6000
    run_id = uuid.uuid4().hex
    folder = HERE/'evidence'/run_id
    with LEDGER.open('a+') as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        file.seek(0)
        balances = {r['run']:r['budget_charge_usd'] for r in map(json.loads,file)}
        spent = sum(balances.values())
        if spent+reserve>20:
            raise SystemExit(f'Projected total ${spent+reserve:.2f} exceeds $20. Additional authorization required.')
        if spent>=15:
            print('Budget above $15. Prioritize full parity and the end-to-end benchmark.',flush=True)
        folder.mkdir()
        append(file,dict(run=run_id,app=APP,stage=stage,status='reserved',rates=RATES,
                         rate_source='https://modal.com/pricing',expected_usd=EXPECTED_SECONDS[stage]*per_second+.02,
                         build_allowance_usd=build_allowance,budget_charge_usd=reserve,
                         function_timeout_s=duration,client_timeout_s=wall_limit,
                         storage_volume_gib=0,requested_cpu=cores,requested_memory_gib=gib))
        cmd = ['modal','run',str(HERE/('modal_smoke.py' if smoke else 'modal_task.py'))]
        if not smoke:
            cmd.extend(['--stage',stage,'--out',str(folder/'results')])
        begin = time.monotonic()
        with (folder/'client.log').open('w') as log:
            proc = subprocess.run(['timeout','-k','10',str(wall_limit),*cmd],stdout=log,
                                  stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONUNBUFFERED='1'))
        content = (folder/'client.log').read_text()
        print(content,flush=True)
        ids = sorted(set(re.findall(r'\bap-[A-Za-z0-9]+\b',content)))
        elapsed = time.monotonic()-begin
        append(file,dict(run=run_id,app=APP,stage=stage,status='client_exit',app_ids=ids,
                         returncode=proc.returncode,elapsed_s=elapsed,budget_charge_usd=reserve,
                         estimated_compute_usd=per_second*elapsed if ids else None,actual_usd=None))
        if ids:
            shutdown = shutdown_receipt(ids)
            (folder/'shutdown.json').write_text(json.dumps(shutdown,indent=2))
            if not shutdown['verified']:
                raise SystemExit(f'Remote shutdown unverified for {ids}')
        if not ids and proc.returncode==0:
            raise SystemExit('Modal client succeeded without a verifiable app ID')
        return proc.returncode


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',nargs='?',choices=EXPECTED_SECONDS,default='smoke')
    raise SystemExit(run(parser.parse_args().stage))
