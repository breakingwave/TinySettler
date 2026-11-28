"""Adapter for the campaign trainer's actor snapshots and evaluation panels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time

import torch
from rl_research.bc_alpha_ppo import rollout as reference
from rl_research.bc_dagger_stage1 import core
from .backend import Backend
from .rollout import collect


class BatchedGames(list):
    """Per-game records with the single collector's aggregate timings."""
    def __init__(self):
        super().__init__()
        self.stage_seconds = {}


class Collector:
    def __init__(self, device, boards):
        self.backend = Backend(device)
        self.boards = reference.load_boards(boards)
        self.model = core.Model().eval().to(device)
        self.path = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def collect(self, entries, path, greedy, record):
        start = time.perf_counter()
        if path != self.path:
            self.model.load_state_dict(torch.load(path,map_location=self.backend.device,weights_only=True))
            self.path = path
        games = BatchedGames()
        stages = {}
        for offset in range(0,len(entries),64):
            rows, times = collect(self.backend,self.boards,entries[offset:offset+64],self.model,
                                  greedy=greedy,record=record)
            games.extend(rows)
            for k,v in times.items():
                stages[k] = stages.get(k,0)+v
        elapsed = time.perf_counter()-start
        games.stage_seconds = {k:v for k,v in stages.items() if k not in ('wall','roots','transfer_seconds')}
        games.transfer_seconds = stages['transfer_seconds']
        return games,elapsed


def _init_collector(boards):
    global _collector
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _collector = Collector("cpu", boards)


def _collect_partition(task):
    return _collector.collect(*task)


class ParallelCollectors:
    def __init__(self, workers, boards):
        self.workers = workers
        self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                        initializer=_init_collector, initargs=(boards,))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def collect(self, entries, path, greedy, record):
        start = time.perf_counter()
        # Contiguous partitions and ordered map preserve the original episode ordering.
        size = min(self.workers, len(entries))
        tasks = [(entries[i*len(entries)//size:(i+1)*len(entries)//size], path, greedy, record)
                 for i in range(size)]
        games = BatchedGames()
        stages = Counter()
        games.worker_seconds = games.transfer_seconds = 0.
        for group, seconds in self.pool.map(_collect_partition, tasks):
            games.extend(group)
            stages.update(group.stage_seconds)
            games.worker_seconds += seconds
            games.transfer_seconds += group.transfer_seconds
        games.stage_seconds = dict(stages)
        return games, time.perf_counter()-start
