"""Bounded, ephemeral hardware check. Invoke through modal_run.py."""
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

APP_NAME = "tinysettler-ab2-t4-dev"
app = modal.App(APP_NAME)
image = modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")


@app.function(image=image, gpu="T4", cpu=(1, 1), memory=(1024, 1024),
              max_containers=1, retries=0, timeout=300, scaledown_window=2)
def smoke():
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    if len(gpu.splitlines()) != 1 or "T4" not in gpu:
        raise RuntimeError(gpu)
    source = r"""
#include <cuda_runtime.h>
#include <cstdio>
__global__ void dot(double *out, const double *values) {
    double s=0;
    for(int i=0;i<32;i++) s += values[i]*values[i];
    *out=s;
}
int main() {
    double *d, h=0, values[32];
    for(int i=0;i<32;i++) values[i] = i+1;
    if(cudaMalloc(&d,33*sizeof(h)) != cudaSuccess) return 1;
    if(cudaMemcpy(d+1,values,sizeof(values),cudaMemcpyHostToDevice) != cudaSuccess) return 4;
    dot<<<1,1>>>(d,d+1);
    if(cudaDeviceSynchronize() != cudaSuccess) return 2;
    if(cudaMemcpy(&h,d,sizeof(h),cudaMemcpyDeviceToHost) != cudaSuccess) return 3;
    printf("%.17g\n",h);
    return cudaFree(d) != cudaSuccess || h != 11440.;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dot.cu"
        path.write_text(source)
        exe = path.with_suffix("")
        subprocess.run(["nvcc", "-arch=sm_75", str(path), "-o", str(exe)], check=True)
        result = float(subprocess.check_output([str(exe)], text=True))
    return dict(gpu_driver=gpu, python=sys.version, modal=modal.__version__, result=result,
                compiler=subprocess.check_output(["nvcc", "--version"], text=True))


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(dict(app_id=app.app_id, **smoke.remote())))
