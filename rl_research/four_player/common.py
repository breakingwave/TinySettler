from . import game as f
import json
import sqlite3
import os
import time
import random
import multiprocessing as mp
from pathlib import Path
import numpy as np
from rl_research.procedural.protocol import atomic, checkpoint, read, sha

OUT = Path(__file__).resolve().parents[1] / "results" / "four-player-mac-20261123"
OUT.mkdir(exist_ok=True)
WORKERS = 8


def register(rows):
    with sqlite3.connect(OUT / "boards.sqlite") as db:
        db.execute(
            "create table if not exists boards(split text, idx integer, fp text unique, primary key(split,idx))"
        )
        for r in rows:
            identity = (r["split"], r["index"], r["fingerprint"])
            old = db.execute(
                "select fp from boards where split=? and idx=?", identity[:2]
            ).fetchone()
            if old:
                assert old[0] == identity[2]
            else:
                db.execute("insert into boards values(?,?,?)", identity)


BINARY_FEATURES = 19 * 18 + 54 * 14 + 72 * 4


def pack_views(row):
    for view in row["views"]:
        x, mask, *rest = view["rows"]
        view["rows"] = (
            np.packbits(x[:, :BINARY_FEATURES].astype(bool), axis=1),
            x[:, BINARY_FEATURES:].copy(),
            np.packbits(mask, axis=1),
            *rest,
        )


def unpack_views(row):
    for view in row["views"]:
        packed, tail, mask, *rest = view["rows"]
        x = np.empty((len(tail), f.DIM), np.float32)
        x[:, :BINARY_FEATURES] = np.unpackbits(packed, axis=1, count=BINARY_FEATURES)
        x[:, BINARY_FEATURES:] = tail
        view["rows"] = (
            x,
            np.unpackbits(mask, axis=1, count=f.ACTIONS).view(bool),
            *rest,
        )


def run_job(job):
    r = f.game(job)
    pack_views(r)
    return os.getpid(), time.process_time(), r


def warm(i):
    time.sleep(0.04)
    return os.getpid(), time.process_time()


class Fleet:
    def __init__(self, workers=WORKERS):
        self.pool = mp.get_context("spawn").Pool(workers, initializer=f.initialize)
        self.clocks = {}
        while len(self.clocks) < workers:
            self.clocks.update(self.pool.map(warm, range(32), chunksize=1))
        self.t = time.monotonic()
        self.c = self.cpu()

    def cpu(self):
        return time.process_time() + sum(self.clocks.values())

    def run(self, jobs, pace=True):
        t = time.monotonic()
        c = self.cpu()
        rows = []
        for pid, cpu, row in self.pool.imap(run_job, jobs, chunksize=1):
            self.clocks[pid] = cpu
            unpack_views(row)
            rows.append(row)
        register(rows)
        used = self.cpu() - c
        idle = max(0.0, used / (os.cpu_count() * 0.70) - (time.monotonic() - t))
        if pace and idle:
            time.sleep(idle)
        return rows

    def stats(self):
        return (
            100 * (self.cpu() - self.c) / (os.cpu_count() * (time.monotonic() - self.t))
        )


def pack(rows, path):
    views = [v for r in rows for v in r["views"]]
    x, m, a = (np.concatenate(c) for c in zip(*(v["rows"] for v in views)))
    y = np.concatenate([np.full(len(v["rows"][0]), v["win"], np.uint8) for v in views])
    tmp = path.with_suffix(".pending.npz")
    np.savez_compressed(
        tmp,
        x=x.astype(np.float16),
        mask=np.packbits(m, axis=1),
        a=a.astype(np.uint16),
        y=y,
    )
    tmp.replace(path)
    return len(y)


def save_model(model, name):
    p = OUT / name
    checkpoint(p, model.state_dict())
    return str(p)


def log(stage, **kwargs):
    row = dict(stage=stage, utc=time.time(), **kwargs)
    atomic(OUT / "progress.json", row)
    with (OUT / "events.jsonl").open("a") as fp:
        fp.write(json.dumps(row) + "\n")
    print(row, flush=True)
