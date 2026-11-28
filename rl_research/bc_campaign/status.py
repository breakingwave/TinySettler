"""Read-only live campaign status; no imports from trainers or external APIs."""
import argparse,json,time,shutil
from pathlib import Path

def read(p,default=None):return json.loads(Path(p).read_text()) if Path(p).exists() else default

def status(report):
 r=Path(report).resolve();c=read(r/'campaign.json');b=Path(c['bulk']);gpu=read(r/'campaign-status.json',{});fits={};evaluations={};collections={}
 for p in list((b/'fits').glob('*/progress.json'))+list((b/'refits').glob('*/*/progress.json')):
  latest=read(p);selection=read(p.parent/'best.json',{});fits[str(p.parent.relative_to(b))]=dict(updates=latest.get('updates'),total_updates=latest.get('total_updates'),selected_update=selection.get('update'),selected_excess_ce=selection.get('excess_ce'),durable_update=read(p.parent/'recovery-verified.json',{}).get('update'))
 for p in (b/'evaluations').glob('**/summary.json'):
  s=read(p);n=s.get('attempted_games',0);mean=s.get('worker_game_seconds',0)/n if n else None
  evaluations[str(p.parent.relative_to(b))]={**{k:s.get(k) for k in ('attempted_games','scheduled_games','wins','losses','errors','truncations','complete')},'remaining_seconds_at_observed_rate':s.get('pending_games',0)*mean if mean else None}
 for folder in (b/'rounds').glob('*/collection'):
  s=read(folder/'summary.json',{});progress=read(folder/'progress.json',{})
  collections[str(folder.relative_to(b))]={**{k:v for k,v in s.items() if isinstance(v,(int,float,bool,str))},'live_progress':progress}
 return dict(epoch=time.time(),full=read(r/'full-campaign-status.json'),gpu={k:v for k,v in gpu.items() if k in ('state','stage','allocated_seconds_total','remaining_gpu_seconds','estimated_task_compute_units','estimated_compute_units_total','error')},fits=fits,evaluations=evaluations,collections=collections,disk_free_gib=shutil.disk_usage('/').free/1024**3)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--report',required=True);print(json.dumps(status(p.parse_args().report),indent=2))
