"""Transfer native rollout columns using a shared buffer, with a lossless fallback for long games."""

import ctypes
import time
import numpy as np
from games import initialize
from selfplay_games import roll


class Trajectories:
    def __init__(self, ctx, games, max_seat_decisions=160):
        self.games = games
        self.limit = max_seat_decisions
        self.shapes = [(games, 2, self.limit, width) for width in (884, 332)]
        self.storage = [
            ctx.RawArray(ctype, int(np.prod(shape)))
            for ctype, shape in zip(
                (ctypes.c_float, ctypes.c_uint8), self.shapes, strict=True
            )
        ]

    def open(self):
        self.observations, self.masks = [
            np.frombuffer(raw, dtype=t).reshape(shape)
            for raw, t, shape in zip(
                self.storage, (np.float32, np.bool_), self.shapes, strict=True
            )
        ]
        return self

    def columns(self, index, seat, length):
        slot = index % self.games
        return self.observations[slot, seat, :length], self.masks[slot, seat, :length]

    def unpack(self, rows):
        for idx, _, views in rows:
            for seat, view in enumerate(views):
                if "shared" in view:
                    n = view.pop("shared")
                    view["rows"] = (*self.columns(idx, seat, n), *view["rows"])
        return rows


def open_worker(buffer):
    initialize()
    global trajectories
    trajectories = buffer.open()


def collect_shared(job):
    pid, _, rows = roll(job)
    for idx, _, views in rows:
        for seat, view in enumerate(views):
            obs, mask, *remaining = view["rows"]
            n = len(obs)
            if n <= trajectories.limit:
                dst_obs, dst_mask = trajectories.columns(idx, seat, n)
                dst_obs[:] = obs
                dst_mask[:] = mask
                view["rows"] = tuple(remaining)
                view["shared"] = n
    return pid, time.process_time(), rows
