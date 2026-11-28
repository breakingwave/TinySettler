"""Four-seat native rollouts with independent board, deck, dice, theft and planning streams."""

import os

for name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"
import ctypes as ct
import hashlib
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import layout as l
from rl_research.t4_backend.backend import native_library
from rl_research.bc_alpha_ppo.optimization import distribution

HERE = Path(__file__).resolve().parent
DIM = 19 * 18 + 54 * 14 + 72 * 4 + 4 * 18 + 15 + 5 + 4
ACTIONS = len(l.TABLE)
assert ACTIONS == 370
SOURCE = l.declarations() + (HERE / "rules.cpp").read_text()


def seed(*args):
    return int.from_bytes(hashlib.sha256(repr(args).encode()).digest()[:8], "little")


def initialize():
    global lib, models
    torch.set_num_threads(1)
    lib = native_library(SOURCE)
    for name, types, ret in [
        ("features", "ppp", None),
        ("decide4", "ppqip", ct.c_int),
        ("luck4", "ppip", None),
    ]:
        fn = getattr(lib, name)
        fn.argtypes = [
            {"p": ct.c_void_p, "i": ct.c_int, "q": ct.c_ulonglong}[k] for k in types
        ]
        fn.restype = ret
    models = {}


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh()
        )
        self.policy = nn.Linear(256, ACTIONS)
        self.value = nn.Linear(256, 1)

    def forward(self, x):
        h = self.body(x)
        return self.policy(h), self.value(h).squeeze(-1)


def cached(path):
    key = (path, os.stat(path).st_mtime_ns)
    if key not in models:
        m = Model()
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.clear()
        models[key] = m.eval()
    return models[key]


def fresh(split, index, seat, repetition=None):
    board_seed = seed("4p", split, index, "layout")
    initial = l.core.Game([l.core.Player(c) for c in l.COLORS], seed=board_seed)
    ep = (
        seed("4p", split, index, seat)
        if repetition is None
        else seed("4p", split, index, seat, repetition)
    )
    g = l.core.Game(
        [l.core.Player(c) for c in l.COLORS], seed=ep, catan_map=initial.state.board.map
    )
    g.state.development_listdeck.sort()
    random.Random(seed(ep, "deck")).shuffle(g.state.development_listdeck)
    return g, ep


def action_id(g, a):
    v = a.value
    if a.action_type == l.core.ActionType.MOVE_ROBBER and v[1] is not None:
        v = (
            v[0],
            l.COLORS[(g.state.colors.index(v[1]) - g.state.current_player_index) % 4],
        )
    return l.INDEX[a.action_type, v]


def arrays(g):
    return np.array(l.board_array(g)), np.array(l.state_array(g))


def mask_at(b, s):
    mask = np.zeros(ACTIONS, np.bool_)
    lib.masks(1, b.ctypes.data, s.ctypes.data, mask.ctypes.data)
    return mask


def obs(b, s):
    x = np.empty(DIM, np.float32)
    lib.features(b.ctypes.data, s.ctypes.data, x.ctypes.data)
    return x


def teacher(b, s, key, d):
    scores = np.full(ACTIONS, np.nan)
    a = lib.decide4(b.ctypes.data, s.ctypes.data, key, d, scores.ctypes.data)
    if a < 0:
        raise ValueError("invalid belief or legal set")
    return a, scores


def outcome(b, s, a, dice, theft):
    if a == l.ROLL:
        return dice.randint(1, 6) + dice.randint(1, 6)
    if a == l.BUY:
        return int(s["deck"][int(s["deck_n"]) - 1])
    if l.ROBBER <= a < l.KNIGHT and (rel := int(b["args"][a, 1])) > 0:
        h = s["hand"][(int(s["actor"]) + rel) % 4]
        return int(
            np.searchsorted(h.cumsum(), theft.randrange(int(h.sum())), side="right")
        )
    return -1


def step(b, s, a, result):
    lib.transitions(
        1,
        b.ctypes.data,
        s.ctypes.data,
        ct.byref(ct.c_int(a)),
        ct.byref(ct.c_int(result)),
    )


@torch.inference_mode()
def game(job):
    split, index, seat, depth, mode, path, *repeat = job
    g, ep = fresh(split, index, seat, *repeat)
    b, s = arrays(g)
    board_hash = l.core.fingerprint(g.state.board.map)
    dice = random.Random(seed(ep, "dice"))
    theft = random.Random(seed(ep, "theft"))
    planning = random.Random(seed(ep, "search"))
    policy = np.random.default_rng(seed(ep, "policy"))
    net = cached(path) if path else None
    records = [[] for _ in range(4)]
    balance = np.zeros(4)
    queries = 0
    for ply in range(20000):
        winners = np.flatnonzero(s["vp"] + s["dev"][:, 4] >= 10)
        if len(winners) or int(s["turns"]) >= 1000:
            break
        p = int(s["actor"])
        mask = mask_at(b, s)
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            a = int(legal[0])
        elif (
            mode == "bc"
            or (mode == "benchmark" and p == seat)
            or (mode not in ("self", "benchmark") and p != seat)
        ):
            a, _ = teacher(b, s, planning.getrandbits(64), depth)
            queries += 1
            if mode == "bc":
                records[p].append((obs(b, s), mask, a))
        elif mode == "benchmark":
            weights = np.where(
                legal < 54,
                10000,
                np.where(
                    (legal >= 126) & (legal < 180), 1000, np.where(legal == 180, 100, 1)
                ),
            )
            a = int(policy.choice(legal, p=weights / weights.sum()))
        else:
            x = obs(b, s)
            logits, v = net(torch.from_numpy(x)[None, :])
            lp = distribution(logits, torch.from_numpy(mask)[None, :])[0].numpy()
            if mode in ("ppo", "self"):
                weights = np.exp(lp[legal].astype(float))
                a = int(policy.choice(legal, p=weights / weights.sum()))
                records[p].append(
                    (x, mask, a, lp[a], np.float32(2 * v.sigmoid().item() - 1))
                )
            else:
                a = int(np.argmax(lp))
        assert mask[a]
        o = outcome(b, s, a, dice, theft)
        if a == l.ROLL:
            lib.luck4(b.ctypes.data, s.ctypes.data, o, balance.ctypes.data)
        step(b, s, a, o)
    winners = np.flatnonzero(s["vp"] + s["dev"][:, 4] >= 10)
    winner = int(winners[-1]) if len(winners) else -1
    views = [
        dict(seat=p, win=int(winner == p), rows=tuple(np.stack(c) for c in zip(*rows)))
        for p, rows in enumerate(records)
        if rows and winner >= 0
    ]
    return dict(
        split=split,
        index=index,
        seat=seat,
        depth=depth,
        fingerprint=board_hash,
        episode_seed=ep,
        winner=winner,
        luck=float(balance[seat] - (balance.sum() - balance[seat]) / 3),
        turns=int(s["turns"]),
        queries=queries,
        views=views,
    )
