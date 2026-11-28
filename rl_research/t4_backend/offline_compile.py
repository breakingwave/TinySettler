"""Compile the single-source kernels for Turing without a GPU or CUDA driver."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from .backend import source


def main():
    from nvidia.cuda_nvrtc import __path__ as nvrtc_root
    import triton
    lib = ct.CDLL(str(Path(nvrtc_root[0])/'lib/libnvrtc.so.12'))
    program = ct.c_void_p()
    src = source().encode()
    if lib.nvrtcCreateProgram(ct.byref(program),src,b'rules.cu',0,None,None):
        raise RuntimeError('nvrtcCreateProgram')
    options = [b'--std=c++17',b'--gpu-architecture=compute_75',b'--fmad=false']
    args = (ct.c_char_p*len(options))(*options)
    try:
        error = lib.nvrtcCompileProgram(program,len(options),args)
        size = ct.c_size_t()
        lib.nvrtcGetProgramLogSize(program,ct.byref(size))
        log = ct.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(program,log)
        if error:
            raise RuntimeError(log.value.decode())
        if lib.nvrtcGetPTXSize(program,ct.byref(size)):
            raise RuntimeError('nvrtcGetPTXSize')
        ptx = ct.create_string_buffer(size.value)
        if lib.nvrtcGetPTX(program,ptx):
            raise RuntimeError('nvrtcGetPTX')
        assembler = Path(triton.__file__).parent/'backends/nvidia/bin/ptxas'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'rules.ptx'
            path.write_bytes(ptx.value)
            proc = subprocess.run([str(assembler),'-arch=sm_75','-v',str(path),'-o',str(path.with_suffix('.cubin'))],
                                  capture_output=True,text=True)
            if proc.returncode:
                raise RuntimeError(proc.stderr)
            print(json.dumps(dict(arch='sm_75',source_sha256=hashlib.sha256(src).hexdigest(),
                                  ptx_bytes=len(ptx.value),cubin_bytes=path.with_suffix('.cubin').stat().st_size,
                                  assembler=proc.stderr),indent=2))
    finally:
        lib.nvrtcDestroyProgram(ct.byref(program))


if __name__=='__main__':
    main()
