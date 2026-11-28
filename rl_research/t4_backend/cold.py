"""Measure an import, an empty compiler cache, and initialization of the fixed BC policy."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def measure(device):
    start=time.perf_counter()
    import numpy as np
    import torch
    from rl_research.bc_alpha_ppo import rollout
    from .backend import Backend
    from .layout import STATE, BOARD
    imports=time.perf_counter()-start
    tick=time.perf_counter()
    Backend(device)
    compile_time=time.perf_counter()-tick
    tick=time.perf_counter()
    rollout.load_boards(rollout.DEFAULT_BOARDS)
    rollout.load_parent('bc-9k-seed17-20k.pt.gz').to(device)
    if device=='cuda':
        torch.cuda.synchronize()
    return dict(device=device,python=sys.version.split()[0],numpy=np.__version__,torch=str(torch.__version__),
                cuda_build=torch.version.cuda,state_bytes=STATE.itemsize,board_bytes=BOARD.itemsize,
                imports_s=imports,backend_init_s=compile_time,boards_and_bc_s=time.perf_counter()-tick)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],required=True)
    parser.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    a=parser.parse_args()
    if a.child:
        print(json.dumps(measure(a.device)))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            env=dict(os.environ,TMPDIR=tmp,CUPY_CACHE_DIR=tmp+'/cupy',CUDA_CACHE_PATH=tmp+'/cuda')
            tick=time.perf_counter()
            result=json.loads(subprocess.check_output([sys.executable,'-m','rl_research.t4_backend.cold',
                                '--device',a.device,'--child'],env=env,text=True))
            result['fresh_process_total_s']=time.perf_counter()-tick
            print(json.dumps(result,indent=2))
