"""Batch ABI shared by the native and single-GPU backends."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

import numpy as np
from .layout import BOARD, STATE, D, declarations, observation_code

HERE = Path(__file__).resolve().parent


def source():
    return declarations() + '\n' + (HERE/'rules.cpp').read_text().replace('// GENERATED_OBSERVATION', observation_code())


def native_library(src):
    directory = Path(tempfile.gettempdir()) / f'tinysettler-ab2-{os.getuid()}'
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / (hashlib.sha256(src.encode()).hexdigest()+'.so')
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            name = Path(tmp)/'rules.so'
            subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',
                            '-x','c++','-', '-o', str(name)],input=src,text=True,check=True)
            os.replace(name,path)
    lib = ct.CDLL(str(path))
    for name, argc in [('scores',4), ('transitions',4), ('masks',3), ('observations',5)]:
        fn = getattr(lib, name)
        fn.argtypes = [ct.c_int] + [ct.c_void_p]*argc
        fn.restype = None
    return lib


class Backend:
    def __init__(self, device):
        self.device = device
        self.transfer_seconds = 0.
        src = source()
        if device == 'cuda':
            import cupy as cp
            self.cp = cp
            self.lib = cp.RawModule(code=src, options=('--std=c++17', '--fmad=false'))
            self.lib.compile()
        elif device == 'cpu':
            self.lib = native_library(src)
        else:
            raise ValueError(device)

    def upload(self, a):
        a = np.ascontiguousarray(a)
        if self.device == 'cpu':
            return a
        start = time.perf_counter()
        result = self.cp.asarray(a.view(np.uint8) if a.dtype.names else a)
        self.cp.cuda.get_current_stream().synchronize()
        self.transfer_seconds += time.perf_counter()-start
        return result

    def download(self, a):
        if self.device == 'cpu':
            return a
        start = time.perf_counter()
        result = a.get()
        self.transfer_seconds += time.perf_counter()-start
        return result

    def empty(self, shape, dtype):
        return (np if self.device=='cpu' else self.cp).empty(shape,dtype)

    def call(self, name, n, *arrays):
        if not n:
            return
        if self.device == 'cpu':
            getattr(self.lib,name)(n, *(a.ctypes.data for a in arrays))
        else:
            self.lib.get_function(name)(((n+63)//64,), (64,), (np.int32(n), *arrays))
            self.cp.cuda.get_current_stream().synchronize()


class Batch:
    def __init__(self, backend, boards, states):
        self.backend = backend
        self.n = len(states)
        self.boards = backend.upload(np.asarray(boards, BOARD))
        self.states = backend.upload(np.asarray(states, STATE).copy())

    def snapshot(self):
        return self.backend.download(self.states).view(STATE)

    def masks(self):
        b = self.backend
        mask = b.empty((self.n,332),np.uint8)
        b.call('masks',self.n,self.boards,self.states,mask)
        return b.download(mask).view(bool)

    def obs(self, indices, seats):
        b = self.backend
        output = b.empty((len(indices),884),np.float32)
        b.call('observations',len(indices),self.boards,self.states,
               b.upload(np.asarray(indices,np.int32)),b.upload(np.asarray(seats,np.int32)),output)
        return output

    def step(self, actions, outcomes):
        b = self.backend
        ids, results = (np.asarray(x,np.int32) for x in (actions,outcomes))
        if ids.shape!=(self.n,) or results.shape!=ids.shape:
            raise ValueError("Batch dimensions disagree")
        b.call('transitions',self.n,self.boards,self.states,b.upload(ids),b.upload(results))

    def score(self, indices, legal, seeds, audit=False):
        b = self.backend
        states = self.snapshot()
        worlds, jobs, identities = [], [], []
        for row, (i, ids, seed) in enumerate(zip(indices,legal,seeds,strict=True)):
            pair, hashes = sample(states[i],int(seed),audit)
            worlds.extend(pair)
            identities.append(hashes)
            jobs.extend((i,row,id) for id in ids)
        out = b.empty(len(jobs),np.float64)
        b.call('scores',len(jobs),self.boards,b.upload(np.array(worlds,STATE)),
               b.upload(np.array(jobs,np.int32)),out)
        values = np.split(b.download(out),np.cumsum([len(ids) for ids in legal])[:-1])
        return values, identities


def sample(s, seed, audit):
    p = int(s['actor'])
    q = 1-p
    # Only observations enter the belief: own hand, public plays, purchase
    # counts by turn, public score and the historical nonterminal VP cap.
    counts = np.array([14,2,2,2,5])-s['dev'][p]-s['played'].sum(axis=0)
    pool = [d for d in (0,1,3,2,4) for _ in range(int(counts[d]))]
    number = int(s['buys'][q]-s['played'][q].sum())
    new = int(s['newcards'][q])
    if not 0 <= new <= number <= len(pool) or min(counts)<0:
        raise ValueError("Inconsistent public development inventory")
    worlds, identities = [], []
    for i in range(2):
        rng = random.Random(f'{seed}:world:{i}')
        for _ in range(10000):
            cards = pool.copy()
            rng.shuffle(cards)
            held = cards[:number]
            if held.count(4) <= s['cap'][q] and s['vp'][q]+held.count(4)<10:
                break
        else:
            raise ValueError("No compatible nonterminal world")
        world = s.copy()
        world['dev'][q] = [held.count(d) for d in range(5)]
        world['old'][q,:4] = [d in held[:number-new] for d in range(4)]
        deck = cards[number:]
        world['deck_n'] = len(deck)
        world['deck'].fill(0)
        world['deck'][:len(deck)] = deck
        if audit:
            signature = [i,seed,[D[d] for d in deck],world['dev'].ravel().astype(int).tolist()]
            identities.append(hashlib.sha256(json.dumps(signature).encode()).hexdigest())
        worlds.append(world)
    return worlds, identities
