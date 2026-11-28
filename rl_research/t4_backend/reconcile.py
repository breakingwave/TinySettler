"""Collect provider-reported per-app charges, keeping unmatched builds reserved."""
import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import fcntl
import json
import subprocess

from .modal_run import LEDGER, append


def reconcile(run_id, extra_ids, settle):
    with LEDGER.open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        rows = [json.loads(line) for line in f]
        start = min(r['utc'] for r in rows)[:10]
        end = (datetime.now(timezone.utc).date()+timedelta(days=1)).isoformat()
        proc = subprocess.run(['modal','billing','report','--start',start,'--end',end,'--resolution','h',
                               '--show-resources','--json'],capture_output=True,text=True,timeout=45,check=True)
        report = json.loads(proc.stdout)
        last = {r['run']:r for r in rows}
        for r in rows:
            if run_id and r['run'] != run_id:
                continue
            ids = set(r.get('app_ids',[]))
            if not ids:
                continue
            ids.update(extra_ids)
            matches = [x for x in report if x['object_id'] in ids]
            if settle and ids != {x['object_id'] for x in matches}:
                raise ValueError('Billing report has not covered all specified object IDs')
            if matches:
                charges = {}
                for x in matches:
                    resource = x['resource']
                    charges[resource] = charges.get(resource,Decimal(0))+Decimal(x['cost'])
                subtotal = float(sum(charges.values()))
                # Billing can lag, and image build rows can carry another ID.
                # Retain the original reservation until every charge is attributed.
                append(f,dict(run=r['run'],app=r['app'],stage=r['stage'],status='settled' if settle else 'billing_partial',
                              app_reported_usd=subtotal,by_resource_usd={k:str(v) for k,v in charges.items()},
                              actual_usd=subtotal if settle else None,object_ids=sorted(ids),
                              budget_charge_usd=subtotal if settle else max(subtotal,last[r['run']]['budget_charge_usd'])))
                print(r['run'],dict(charges))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',help='VPS ledger run UUID')
    parser.add_argument('--additional-object-id',action='append',default=[],help='Verified build or storage billing object')
    parser.add_argument('--settle',action='store_true',help='All charges for this run are present in the report')
    args=parser.parse_args()
    if (args.settle or args.additional_object_id) and not args.run:
        parser.error('Select one run for settlement or additional billing objects')
    reconcile(args.run,args.additional_object_id,args.settle)
