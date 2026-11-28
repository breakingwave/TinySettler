"""Generate explicit selectable commands; the file never launches every stage."""
from pathlib import Path

def write_commands(report,packed,dataset):
    report=Path(report);packed=Path(packed)
    for resume in (False,True):
        code="""import os,sys,subprocess,pathlib
root=pathlib.Path('/content/bc-prep');os.chdir(root)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(root/'pinned-engine')+':'+str(root))
log=open('/content/bc-prep-full-ablation.log','a',buffering=1)
args=[sys.executable,'-m','rl_research.bc_production_training.ablation','--configs','configs','--out','/content/bc-prep-fits','--packed','packed','--device','cuda']
"""+("args.append('--resume')\n" if resume else '')+"p=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\nprint('Started full ablation PID',p.pid)\n"
        (report/('colab-resume-ablation.py' if resume else 'colab-launch-ablation.py')).write_text(code)
    (report/'colab-package-fits.py').write_text("import tarfile,hashlib,pathlib\nwith tarfile.open('/content/bc-prep-fits.tar.gz','w:gz') as t:t.add('/content/bc-prep-fits',arcname='bc-prep-fits',filter=lambda info:None if info.name.endswith('.tmp') else info)\nwith open('/content/bc-prep-fits.tar.gz','rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()\npathlib.Path('/content/bc-prep-fits.tar.gz.sha256').write_text(h+'  full-fits-NEW.tar.gz\\n')\n")
    (report/'colab-restore-fits.py').write_text("import hashlib,pathlib,tarfile\np=pathlib.Path('/content/bc-prep/fits-restore.tar.gz')\nwith p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==pathlib.Path('/content/bc-prep/fits-restore.sha256').read_text().split()[0]\nwith tarfile.open(p) as t:t.extractall('/content',filter='data')\n")
    text=f'''#!/usr/bin/env bash
set -euo pipefail
cd /workspace/TinySettler
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/tmp/tinysettler-rl-venv/bin/python
R={report}
PACK={packed}
OUT={packed.parent/'fits'}
DATA={dataset}
'''+'''SESSION="${SESSION:-tinysettler-bc-training-NEW}"
case "${1:-help}" in
launch-cpu)
  $PY -m rl_research.bc_production_training.ablation --configs "$R/configs" --out "$OUT" --packed "$PACK" --device cpu
  ;;
resume-cpu)
  $PY -m rl_research.bc_production_training.ablation --configs "$R/configs" --out "$OUT" --packed "$PACK" --device cpu --resume
  ;;
screen)
  $PY -m rl_research.bc_production_training.screen --configs "$R/configs" --fits "$OUT" --dataset "$DATA" --out "$OUT/screen"
  ;;
gpu-smoke)
  $PY -m rl_research.bc_production_training.ssh_transport setup --bundle "$R/transport/bundle.json" --session tinysettler-bc-smoke-NEW --connection "$R/smoke-connection.json" --max-minutes 45 --max-units 2
  trap '$PY -m rl_research.bc_production_training.ssh_transport stop --connection "$R/smoke-connection.json" || true' EXIT
  $PY -m rl_research.bc_production_training.ssh_transport smoke --connection "$R/smoke-connection.json" --out "$R/optional-cuda-NEW"
  $PY -m rl_research.bc_production_training.ssh_transport stop --connection "$R/smoke-connection.json"
  trap - EXIT
  ;;
gpu-setup)
  colab sessions
  colab usage
  $PY -m rl_research.bc_production_training.ssh_transport setup --bundle "$R/transport/bundle.json" --session "$SESSION" --connection "$R/gpu-connection.json" --max-minutes 360
  ;;
launch-gpu)
  $PY -m rl_research.bc_production_training.ssh_transport run --connection "$R/gpu-connection.json"
  ;;
resume-gpu)
  $PY -m rl_research.bc_production_training.ssh_transport run --connection "$R/gpu-connection.json" --resume
  ;;
gpu-download)
  $PY -m rl_research.bc_production_training.ssh_transport download --connection "$R/gpu-connection.json" --out "$R/full-fits-NEW.tar.gz"
  ;;
gpu-restore)
  $PY -m rl_research.bc_production_training.ssh_transport restore --connection "$R/gpu-connection.json" --archive "$R/full-fits-NEW.tar.gz"
  ;;
gpu-stop)
  $PY -m rl_research.bc_production_training.ssh_transport stop --connection "$R/gpu-connection.json"
  ;;
*)
  echo 'Select: launch-cpu | resume-cpu | screen | gpu-smoke | gpu-setup | launch-gpu | resume-gpu | gpu-download | gpu-restore | gpu-stop'
  echo 'Full launch actions were prepared but never executed during preparation.'
  ;;
esac
'''
    (report/'commands.sh').write_text(text)
