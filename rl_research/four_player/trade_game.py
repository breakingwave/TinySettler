"""Native four-player games with a separate trade decision stream."""

import copy
import hashlib
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import game as native
from .game import l, np, seed, torch
from .llm_game import sample_world
from .trading import (
    Beliefs,
    TradeHead,
    Window,
    ROLES,
    action_id,
    candidate_features,
    heuristic,
)

PARENT = Path(__file__).resolve().parents[1] / "results/four-player-mac-20261123"
BOARD_CHECKPOINT = PARENT / "monitor/self-060.pt"
BOARD_HASH = "849267ab656d1a07b1939282bd4ebfe3be66ddff9bf4590d2d46d8a6d06dcc42"


def initialize():
    global BOARD_NET, HEADS
    native.initialize()
    torch.set_num_threads(1)
    if hashlib.sha256(BOARD_CHECKPOINT.read_bytes()).hexdigest() != BOARD_HASH:
        raise ValueError("Board policy checkpoint changed")
    BOARD_NET = native.cached(BOARD_CHECKPOINT).eval().requires_grad_(False)
    HEADS = {}


def load_head(path):
    key = (path, Path(path).stat().st_mtime_ns)
    if key not in HEADS:
        model = TradeHead()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if len(HEADS) >= 6:
            HEADS.clear()
        HEADS[key] = model.eval().requires_grad_(False)
    return HEADS[key]


class Table:
    open_resources = False
    trade_head = None

    def __init__(self, split, index, seat, rep, *, starting_game=None):
        initial, self.episode = starting_game or native.fresh(split, index, seat, rep)
        self.board, self.state = native.arrays(initial)
        self.fp = l.core.fingerprint(initial.state.board.map)
        self.plan_seed = seed("trade-planning", split, index, seat, rep)
        self.dice = random.Random(seed(self.episode, "dice"))
        self.theft = random.Random(seed(self.episode, "theft"))
        self.beliefs = Beliefs(empty=True)
        self.window = None
        self.last_window = -1
        self.ply = self.decisions = 0
        self.history = np.zeros((4, 4), dtype=int)
        self.counts = Counter()
        self.trace = None

    def winner(self):
        s = self.state
        p = int(s["turn"])
        return p if s["vp"][p] + s["dev"][p, 4] >= 10 else -1

    def context(self, seat):
        view = self.state.copy()
        view["actor"] = seat
        if self.open_resources:
            return BOARD_NET.body(torch.from_numpy(native.obs(self.board, view))[None])
        rng = np.random.default_rng(
            seed(self.plan_seed, "view", self.ply, self.decisions, seat)
        )
        hands = self.beliefs.samples(self.state, seat, rng, 2)
        rows = []
        for hand in hands:
            view["hand"] = hand
            rows.append(native.obs(self.board, view))
        return BOARD_NET.body(torch.from_numpy(np.stack(rows)))

    @torch.inference_mode()
    def trade_choice(self, actions, gains, style="heuristic"):
        w = self.window
        if self.trade_head is None:
            return heuristic(w, actions, gains, self.state, style)
        if len(actions) == 1:
            return 0
        embedding = self.context(w.seat).mean(0)
        options = candidate_features(w, actions, gains, self.state, self.history)
        logits = self.trade_head(
            embedding,
            torch.from_numpy(options),
            torch.ones(len(actions), dtype=torch.bool),
        )
        return int(logits.argmax())

    def board_step(self, menu):
        p = int(self.state["actor"])
        if len(menu) == 1:
            a = int(menu[0])
        else:
            logits = BOARD_NET.policy(self.context(p))[:, menu]
            a = int(menu[logits.softmax(-1).mean(0).argmax().item()])
        self.apply_board(a)

    def apply_board(self, a):
        s, b = self.state, self.board
        p = int(s["actor"])
        before = s["hand"].astype(np.int16)
        cap = s["cap"].copy()
        outcome = native.outcome(b, s, a, self.dice, self.theft)
        native.step(b, s, a, outcome)
        if a == l.BUY:
            cap[p] = min(5, cap[p] + 1)
        # Public private-VP upper bounds use the own-turn victory convention.
        owner = int(s["turn"])
        if self.winner() < 0:
            cap[owner] = min(cap[owner], max(0, 9 - int(s["vp"][owner])))
        s["cap"] = cap
        if l.DISCARD <= a < l.END:
            self.beliefs.hidden_loss(p, None, int(b["args"][a, 0]))
        elif l.ROBBER <= a < l.KNIGHT and outcome >= 0:
            victim = (p + int(b["args"][a, 1])) % 4
            self.beliefs.hidden_loss(victim, p, outcome)
        else:
            self.beliefs.changed(s["hand"] - before)
        self.ply += 1
        return outcome

    def open_window(self):
        s = self.state
        owner, turn = int(s["turn"]), int(s["turns"])
        if (
            self.window is None
            and self.last_window != turn
            and s["prompt"] == 2
            and s["actor"] == owner
            and s["rolled"][owner]
            and not s["free"]
        ):
            self.window = Window(owner)
            self.last_window = turn

    def advance(self, cutoff=None, ply_limit=20000):
        """Return a trade decision, a focal board leaf, a terminal, or a cap."""
        s = self.state
        while self.ply < ply_limit and s["turns"] < 1000:
            if self.winner() >= 0:
                return "terminal", None
            turn = int(s["turns"])
            self.open_window()
            if self.window is not None:
                tic = time.perf_counter()
                menu = self.window.menu(self.board, s)
                self.menu_seconds = time.perf_counter() - tic
                return "trade", menu
            menu = np.flatnonzero(native.mask_at(self.board, s))
            if not len(menu):
                raise ValueError("Empty board menu")
            if (
                cutoff
                and s["actor"] == cutoff[0]
                and turn >= cutoff[1]
                and len(menu) > 1
            ):
                return "leaf", None
            self.board_step(menu)
        return ("terminal" if self.winner() >= 0 else "cap"), None

    def choose(self, action):
        w = self.window
        seat = w.seat
        if self.trace is not None:
            self.trace.append(
                [
                    int(self.state["turns"]),
                    seat,
                    action.kind,
                    action.delta,
                    action.partner,
                ]
            )
        self.counts[action.kind] += 1
        if action.kind in ("offer", "accept", "counter", "confirm"):
            self.history[
                seat, ("offer", "accept", "counter", "confirm").index(action.kind)
            ] += 1
        if w.apply(action, self.state, self.beliefs):
            self.window = None
        self.decisions += 1

    def fork(self, seat, key):
        child = copy.copy(self)
        child.beliefs = self.beliefs.fork(seat)
        sample = sample_world(self.state, seat, random.Random(seed(key, "dev")))
        if not self.open_resources:
            sample["hand"] = self.beliefs.samples(
                self.state, seat, np.random.default_rng(seed(key, "resources")), 1
            )[0]
        child.state = sample
        child.window = copy.copy(self.window)
        if child.window:
            child.window.economies = {}
        child.history = self.history.copy()
        child.counts = Counter()
        child.trace = None
        child.plan_seed = seed(key, "planning")
        child.dice = random.Random(seed(key, "dice"))
        child.theft = random.Random(seed(key, "theft"))
        return child


def continue_game(table, styles, cutoff=None, ply_limit=20000):
    while True:
        status, menu = table.advance(cutoff, ply_limit)
        if status != "trade":
            return status
        actions, gains = menu
        idx = table.trade_choice(actions, gains, styles[table.window.seat])
        table.choose(actions[idx])


def search_scores(table, actions, lineups):
    """Score every action in four common worlds, one round to the root-seat value."""
    root = table.window.seat
    cutoff = (root, int(table.state["turns"]) + 4)
    totals = np.zeros(len(actions))
    leaves, candidates = [], []
    for w, styles in enumerate(lineups):
        key = seed(table.plan_seed, "trade-search", table.ply, table.decisions, w)
        for idx, action in enumerate(actions):
            child = table.fork(root, key)
            child.choose(action)
            status = continue_game(child, styles, cutoff, table.ply + 256)
            if status == "terminal":
                totals[idx] += int(child.winner() == root)
            elif status == "leaf":
                leaves.append(child.context(root))
                candidates.append(idx)
            else:
                return None
    if leaves:
        values = (
            BOARD_NET.value(torch.cat(leaves))
            .sigmoid()
            .flatten()
            .split([len(x) for x in leaves])
        )
        for idx, val in zip(candidates, values, strict=True):
            totals[idx] += val.mean().item()
    return totals / len(lineups)


def search(table, actions, gains, styles):
    scores = search_scores(table, actions, [styles] * 4)
    if scores is None:
        return heuristic(table.window, actions, gains, table.state), True
    return int(scores.argmax()), False


@dataclass(frozen=True)
class Job:
    split: str
    index: int
    seat: int
    rep: int
    mode: str
    arm: str
    head: str = ""
    snapshot: str = ""
    search_labels: bool = False
    record: bool = False


def policies(job):
    styles = ["heuristic"] * 4
    competitors = ["heuristic"] * 4
    if job.mode == "ppo":
        group = job.index % 4
        if group < 2:
            competitors = ["learner"] * 4
        elif group == 2:
            competitors = ["snapshot"] * 4
        else:
            competitors = [
                "cautious" if (p - job.seat) % 2 else "heuristic" for p in range(4)
            ]
        competitors[job.seat] = "learner"
    elif job.mode == "bc":
        competitors = [
            "cautious" if (p + job.index) % 3 == 0 else "heuristic" for p in range(4)
        ]
    else:
        other = (
            "heuristic"
            if not job.rep
            else ("cautious" if job.mode == "dev" else "immediate")
        )
        competitors = [other] * 4
        competitors[job.seat] = job.arm
    for p, name in enumerate(competitors):
        if name in ("cautious", "immediate", "pass"):
            styles[p] = name
    return competitors, styles


@torch.inference_mode()
def play(job, *, search_roles=None):
    table = Table(job.split, job.index, job.seat, job.rep)
    if job.record:
        table.trace = []
    competitors, styles = policies(job)
    rows, latencies = [], []
    rng = np.random.default_rng(seed(table.plan_seed, "acting"))
    audit = None
    while True:
        status, menu = table.advance()
        if status != "trade":
            break
        actions, gains = menu
        w = table.window
        p, method = w.seat, competitors[w.seat]
        if (
            method == "search"
            and search_roles is not None
            and w.role not in search_roles
        ):
            method = "heuristic"
        collect = job.mode == "bc" or method == "learner"
        idx = 0
        if len(actions) > 1:
            tic = time.perf_counter()
            role = ROLES.index(w.role)
            if (
                job.mode == "audit"
                and role == job.index % 3
                and audit is None
                and int(table.state["turns"]) >= 12 + 12 * (job.index // 3 % 4)
            ):
                audit = audit_root(table, actions, gains, styles)
            make_label = (
                job.mode == "bc"
                and job.search_labels
                and table.decisions % 141 == job.index % 141
            )
            if method == "search" or make_label:
                idx, fallback = search(table, actions, gains, styles)
                table.counts["search_calls"] += 1
                table.counts["search_fallbacks"] += int(fallback)
            elif method not in ("learner", "head", "snapshot"):
                idx = heuristic(w, actions, gains, table.state, method)
            logp = 0.0
            if collect or method in ("head", "snapshot"):
                emb = table.context(p).mean(0).numpy()
                x = candidate_features(w, actions, gains, table.state, table.history)
                if job.mode != "bc":
                    model = load_head(
                        job.snapshot if method == "snapshot" else job.head
                    )
                    logits = model(
                        torch.from_numpy(emb),
                        torch.from_numpy(x),
                        torch.ones(len(x), dtype=torch.bool),
                    )
                    lp = logits.log_softmax(-1).numpy()
                    if method == "learner":
                        prob = np.exp(lp.astype(float))
                        idx = int(rng.choice(len(lp), p=prob / prob.sum()))
                    else:
                        idx = int(lp.argmax())
                    logp = float(lp[idx])
                if collect:
                    phase = int(table.state["vp"].max() >= 7)
                    rows.append(
                        (
                            emb,
                            x,
                            idx,
                            logp,
                            p,
                            role,
                            phase,
                            tuple(map(action_id, actions)),
                        )
                    )
            if p == job.seat:
                latencies.append(time.perf_counter() - tic + table.menu_seconds)
        table.choose(actions[idx])
    return dict(
        split=job.split,
        index=job.index,
        seat=job.seat,
        rep=job.rep,
        fingerprint=table.fp,
        episode=table.episode,
        winner=table.winner(),
        turns=int(table.state["turns"]),
        rows=rows if table.winner() >= 0 else [],
        decisions=table.decisions,
        counts=dict(table.counts),
        latency=latencies,
        trace=table.trace,
        audit=audit,
    )


def audit_root(table, actions, gains, styles):
    root = table.window.seat
    h = heuristic(table.window, actions, gains, table.state)
    s, capped = search(table, actions, gains, styles)
    wins = {}
    for idx in sorted({0, h, s}):
        outcomes = []
        for j in range(16):
            key = seed(table.plan_seed, "independent-terminal", table.decisions, j)
            child = table.fork(root, key)
            child.choose(actions[idx])
            status = continue_game(child, styles)
            outcomes.append(child.winner() if status == "terminal" else -1)
        wins[idx] = outcomes
    return dict(
        root=root,
        role=table.window.role,
        ply=table.ply,
        decision=table.decisions,
        actions=actions,
        heuristic=h,
        search=s,
        fallback=capped,
        winners=wins,
    )
