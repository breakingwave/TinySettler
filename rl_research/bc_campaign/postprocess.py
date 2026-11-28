"""Detached final analysis observer; never starts games or paid compute."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path

def run(report):
 r=Path(report).resolve()
 while True:
  p=r/'full-campaign-status.json';s=json.loads(p.read_text()) if p.exists() else {}
  if s.get('state') in {'completed','completed_current_data','completed_user_revised_scope'}:
   command=[sys.executable,'-m','rl_research.bc_campaign.analysis_extra','--report',str(r),'--append-findings']
   result=subprocess.run(command,check=False)
   from rl_research.bc_production_training.data import save
   from .analysis_extra import current_data_scope
   scope=current_data_scope(r)
   analysis_path=r/'analysis-extra/analysis.json'
   analysis=json.loads(analysis_path.read_text()) if analysis_path.exists() else {}
   state='completed' if result.returncode==0 and analysis.get('complete') else 'incomplete_analysis_evidence' if result.returncode==0 else 'interrupted'
   save(r/'postprocess-status.json',dict(state=state,returncode=result.returncode,epoch=time.time(),command=command,analysis_complete=analysis.get('complete',False),completion_scope=scope.get('scope_kind','original_campaign'),round2_collection_scope=scope))
   if result.returncode:raise RuntimeError('Analysis supplement failed; source results remain intact')
   return
  time.sleep(60)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--report',required=True);run(p.parse_args().report)
