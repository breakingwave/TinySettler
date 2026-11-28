"""Lossless FP32 row-compressed arrays with indexed random access.

Each observation is an independent zlib frame: random batches decompress only
requested rows. No resident dataset, dense masks, or dense targets are stored.
"""
from pathlib import Path
import hashlib, json, os, zlib
from collections import OrderedDict
import numpy as np

VERSION='bc-fp32-row-zlib-v1'
PHASES=('setup','early','middle','late')
VALUE=np.dtype([('episode','<u2'),('event','<u4'),('phase','u1'),('color','u1'),('actor','u1'),('z','u1'),('vp_delta','<f4')])
POLICY=np.dtype([('observation','<u4'),('episode','<u2'),('event','<u4'),('mask','u1',(42,)),('best_start','<u8'),('best_count','<u2'),('phase','u1'),('family','u1'),('executed','<u2')])
def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def lines(path):
    with open(path) as f:
        for line in f: yield json.loads(line)
class Packed:
    def __init__(self,root,cache_mb=32,verify=False):
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest['format']!=VERSION: raise ValueError('packed version')
        if verify:
            for name,info in self.manifest['files'].items():
                if sha(self.root/name)!=info['sha256']: raise ValueError('packed hash: '+name)
        self.identity=sha(self.root/'manifest.json')
        self.episodes=self.manifest['episodes'];self.offsets=np.memmap(self.root/'offsets.u64',mode='r',dtype='<u8')
        self.v=np.memmap(self.root/'value.bin',mode='r',dtype=VALUE)
        self.p=np.memmap(self.root/'policy.bin',mode='r',dtype=POLICY)
        self.best=np.memmap(self.root/'best.u16',mode='r',dtype='<u2')
        if len(self.v)!=self.manifest['value_views'] or len(self.p)!=self.manifest['policy_labels'] or len(self.offsets)!=len(self.v)+1 or int(self.offsets[0])!=0 or int(self.offsets[-1])!=(self.root/'obs.zlib').stat().st_size:raise ValueError('packed array counts/offsets')
        self.fd=os.open(self.root/'obs.zlib',os.O_RDONLY);self.cache=OrderedDict();self.cache_limit=max(0,int(cache_mb*1024**2//3536))
        self.read_rows=0;self.cache_hits=0
    def close(self):
        if self.fd is not None: os.close(self.fd);self.fd=None
    def observations(self,ids):
        result=np.empty((len(ids),884),np.float32)
        for j,i in enumerate(ids):
            i=int(i)
            if i in self.cache:
                row=self.cache.pop(i);self.cache[i]=row;self.cache_hits+=1
            else:
                start,end=map(int,self.offsets[i:i+2]);raw=zlib.decompress(os.pread(self.fd,end-start,start));row=np.frombuffer(raw,dtype='<f4')
                if row.shape!=(884,): raise ValueError('packed observation shape')
                self.read_rows+=1
                if self.cache_limit:
                    self.cache[i]=row
                    if len(self.cache)>self.cache_limit:self.cache.popitem(last=False)
            result[j]=row
        return result
    def policy(self,ids):
        rows=self.p[ids];x=self.observations(rows['observation']);mask=np.unpackbits(rows['mask'],axis=1,bitorder='little')[:,:332].astype(bool)
        target=np.zeros((len(ids),332),np.float32)
        for j,r in enumerate(rows):
            a=int(r['best_start']);n=int(r['best_count']);target[j,self.best[a:a+n]]=1/n
        return x,mask,target
    def values(self,ids):return self.observations(ids),self.v[ids]['z'].astype(np.float32)
