"""Read-only environment and source provenance capture."""
import hashlib, importlib.metadata, json, os, platform, subprocess, sys, time
from pathlib import Path

def capture(out):
    import catanatron, torch
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    def read(p):
        try:return Path(p).read_text().strip()
        except OSError:return None
    def cmd(args):
        p=subprocess.run(args,text=True,capture_output=True);return dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('rl_research').rglob('*.py') if 'results' not in p.parts and '__pycache__' not in p.parts}
    d=dict(time=time.time(),python=sys.version,executable=sys.executable,platform=platform.platform(),affinity=sorted(os.sched_getaffinity(0)),cpu_quota=read('/sys/fs/cgroup/cpu.max'),memory_limit=read('/sys/fs/cgroup/memory.max'),memory_current=read('/sys/fs/cgroup/memory.current'),memory_events=read('/sys/fs/cgroup/memory.events'),torch=torch.__version__,cuda_available=torch.cuda.is_available(),catanatron_version=importlib.metadata.version('catanatron'),catanatron_path=catanatron.__file__,catanatron_provenance=json.loads(importlib.metadata.distribution('catanatron').read_text('direct_url.json')),git_status=cmd(['git','status','--short']),active_jobs=cmd(['ps','-eo','pid,etimes,pcpu,pmem,comm','--sort=-pcpu']),source_baseline=files,repository_instructions='No AGENTS.md found under /workspace; .git/.agents/.codex are empty read-only mounts. Git status unavailable; preserve all existing files.',packages=cmd([sys.executable,'-m','pip','freeze']))
    (out/'inspection.json').write_text(json.dumps(d,indent=2));return d
