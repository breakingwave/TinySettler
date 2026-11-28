"""Ephemeral T4 qualification. Outputs are returned to the VPS on each invocation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import modal

app = modal.App('tinysettler-ab2-t4-dev')
image = (modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu22.04',add_python='3.12')
         .run_commands('timeout 1800 python -m pip install --disable-pip-version-check '
                       'torch==2.9.1 numpy==2.3.5 networkx==3.7 gymnasium==1.2.2 '
                       'cupy-cuda12x==13.6.0 rich click')
         .add_local_file(os.environ.get('TINYSETTLER_T4_BUNDLE','/tmp/tinysettler-t4.tar.gz'),
                         '/tmp/source.tar.gz'))


def run_trainer(root, output, env, backend, device):
    """Time the campaign entry point in one disposable run, including its final archive."""
    run = Path(root) / f'campaign-{backend}-{device}'
    output.mkdir()
    with tempfile.TemporaryFile(mode='w+') as samples:
        monitor = subprocess.Popen(['nvidia-smi','-i','0','--query-gpu=memory.used',
                                    '--format=csv,noheader,nounits','--loop-ms=50'], stdout=samples) if device=='cuda' else None
        try:
            proc = subprocess.run([sys.executable,'-u','-m','rl_research.bc_alpha_ppo.train',
                                   '--backend',backend,'--device',device,'--parent','bc-9k-seed17-20k.pt.gz',
                                   '--out',str(run),'--max-iterations','10'],cwd=root,env=env)
        finally:
            if monitor is not None:
                monitor.terminate()
                monitor.wait()
        samples.seek(0)
        used = [int(line) for line in samples if line.strip().isdigit()]
    for path in (run/'events').glob('*.json'):
        (output/('event-'+path.name)).write_bytes(path.read_bytes())
    if proc.returncode:
        return proc
    if device=='cuda' and not used:
        raise RuntimeError('No device memory samples')
    metrics = json.loads(subprocess.check_output([sys.executable,'-m','rl_research.t4_backend.trainer_metrics',
                                                  str(run)],cwd=root,env=env,text=True))
    metrics.update(backend=backend,device=device)
    if used:
        metrics.update(peak_sampled_gpu_used_mib=max(used),memory_samples=len(used),memory_sample_period_ms=50)
    (output/'matched-trainer.json').write_text(json.dumps(metrics,indent=2))
    (output/'stopped.json').write_bytes((run/'stopped.json').read_bytes())
    return proc


@app.function(image=image,gpu='T4',cpu=(2,2),memory=(8192,8192),max_containers=1,
              timeout=3600,retries=0,scaledown_window=2)
def qualify(stage):
    with tempfile.TemporaryDirectory() as root:
        with tarfile.open('/tmp/source.tar.gz') as tar:
            tar.extractall(root,filter='data')
        output = Path(root)/'output'
        gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True)
        if len(gpu.splitlines())!=1 or 'T4' not in gpu:
            raise RuntimeError(gpu)
        info = subprocess.check_output([sys.executable,'-c',
            'import torch, cupy, platform; print(platform.python_version(),torch.__version__,torch.version.cuda,cupy.__version__)'],text=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   CUBLAS_WORKSPACE_CONFIG=':4096:8')
        commands = {
            'subset':[('parity',['--limit','100']),('rare',[])],
            'audit':[('parity',[])],
            'benchmark':[('benchmark',['--until','1']),('benchmark',['--until','2','--resume']),
                         ('benchmark',['--until','10','--resume'])],
        }
        if stage=='benchmark':
            output.mkdir()
            with (output/'cold.json').open('w') as stream:
                subprocess.run([sys.executable,'-m','rl_research.t4_backend.cold','--device','cuda'],
                               cwd=root,env=env,stdout=stream,check=True)
        if stage in ('trainer','hybrid'):
            backend = 'cuda' if stage=='trainer' else 'native'
            proc = run_trainer(root,output,env,backend,'cuda')
            if proc.returncode==0:
                native = Path(root)/'native-output'
                proc = run_trainer(root,native,env,'native','cpu')
                for path in native.glob('*.json'):
                    (output/('native-'+path.name)).write_bytes(path.read_bytes())
        for module,flags in commands.get(stage,[]):
            proc = subprocess.run([sys.executable,'-m','rl_research.t4_backend.'+module,
                                   '--device','cuda','--out',str(output),*flags],cwd=root,env=env)
            if proc.returncode:
                break
            if stage=='benchmark' and '2' in flags:
                control = Path(root)/'uninterrupted'
                proc = subprocess.run([sys.executable,'-m','rl_research.t4_backend.benchmark','--device','cuda',
                                       '--until','2','--out',str(control)],cwd=root,env=env)
                if proc.returncode:
                    break
                with (output/'recovery.json').open('w') as stream:
                    proc = subprocess.run([sys.executable,'-m','rl_research.t4_backend.recovery',
                                           str(output/'bench-latest.pt'),str(control/'bench-latest.pt')],
                                          cwd=root,env=env,stdout=stream)
                if proc.returncode:
                    break
        files = {p.name:p.read_text() for p in output.glob('*.json*')}
        return dict(gpu=gpu.strip(),software=info.strip(),exit=proc.returncode,files=files)


@app.local_entrypoint()
def main(stage: str, out: str):
    result = qualify.remote(stage)
    path = Path(out)
    path.mkdir(parents=True,exist_ok=False)
    for name,content in result.pop('files').items():
        (path/name).write_text(content)
    result['app_id'] = app.app_id
    (path/'receipt.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
    if result['exit']:
        raise SystemExit(result['exit'])
