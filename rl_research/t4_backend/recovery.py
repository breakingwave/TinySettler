"""Compare committed learner and Adam state recursively, including step counters."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def verify(first, second):
    a,b = [torch.load(p,map_location='cpu',weights_only=True) for p in (first,second)]
    hashes = {}
    def match(x,y,path):
        if type(x)!=type(y) and not (isinstance(x,dict) and isinstance(y,dict)):
            raise AssertionError(path)
        if isinstance(x,torch.Tensor):
            if x.dtype!=y.dtype or x.shape!=y.shape or not torch.equal(x,y):
                raise AssertionError(path)
            hashes[path]=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
        elif isinstance(x,dict):
            if x.keys()!=y.keys():
                raise AssertionError(path)
            for k in x:
                match(x[k],y[k],f'{path}/{k}')
        elif isinstance(x,(list,tuple)):
            for i,(u,v) in enumerate(zip(x,y,strict=True)):
                match(u,v,f'{path}/{i}')
        elif x!=y:
            raise AssertionError(path)
    for key in ('version','model','optimizer'):
        match(a[key],b[key],key)
    return dict(iteration=a['version'],tensors=len(hashes),
                tensors_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                all_model_optimizer_fields_equal=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('first',type=Path)
    parser.add_argument('second',type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.first,args.second),indent=2))
