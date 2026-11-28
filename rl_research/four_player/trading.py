"""Bounded, public negotiations and private resource beliefs for four-seat Catan."""

from dataclasses import dataclass, field
from itertools import combinations_with_replacement
from typing import NamedTuple

from .game import l, np, nn, torch

ZERO = (0,) * 5
ROLES = ("offer", "reply", "confirm")
KINDS = ("pass", "offer", "decline", "accept", "counter", "cancel", "confirm")


class Action(NamedTuple):
    kind: str
    delta: tuple = ZERO  # Net resource change for the active player.
    partner: int = -1


def bundles():
    options = []
    for n, m in ((1, 1), (2, 1), (1, 2)):
        for give in combinations_with_replacement(range(5), n):
            for get in combinations_with_replacement(range(5), m):
                if set(give).isdisjoint(get):
                    options.append(
                        tuple(get.count(i) - give.count(i) for i in range(5))
                    )
    return np.array(options, dtype=np.int16)


BUNDLES = bundles()
BUNDLE_TOTAL = BUNDLES.sum(axis=1)
BUNDLE_PRIOR = 0.65 ** np.maximum(BUNDLE_TOTAL, 0)
BUNDLE_SET = frozenset(tuple(row) for row in BUNDLES)
BUNDLE_IDS = {tuple(row): i + 1 for i, row in enumerate(BUNDLES)}


def action_id(action):
    bundle = 0 if action.delta == ZERO else BUNDLE_IDS[action.delta]
    return (
        (KINDS.index(action.kind) * (len(BUNDLES) + 1) + bundle) * 5
        + action.partner
        + 1
    )


COST = np.array([[1, 1, 0, 0, 0], [1, 1, 1, 1, 0], [0, 0, 0, 2, 3], [0, 0, 1, 1, 1]])
BUILD_WEIGHT = np.array([1.1, 2.4, 2.8, 1.6])
EDGE_NODES = np.array([(1 << a) | (1 << b) for a, b in l.EDGES], dtype=np.uint64)


def fill_bounded(cards, sizes, capacity, rng):
    """Place unknown cards within observed bounds, rerouting a card when a seat is full."""
    allocation = np.zeros((4, 5), dtype=np.int16)
    remaining = sizes.copy()
    for start in cards:
        queue = [int(start)]
        parent = {int(start): -1}
        free = None
        for node in queue:
            if node < 5:
                neighbours = 5 + np.flatnonzero(allocation[:, node] < capacity[:, node])
            else:
                neighbours = np.flatnonzero(allocation[node - 5])
            for dest in rng.permutation(neighbours):
                if dest in parent:
                    continue
                parent[dest] = node
                if dest >= 5 and remaining[dest - 5] > 0:
                    free = dest
                    break
                queue.append(dest)
            if free is not None:
                break
        if free is None:
            raise ValueError("No feasible hand assignment for observed events")
        remaining[free - 5] -= 1
        node = free
        while parent[node] != -1:
            prev = parent[node]
            if node >= 5:
                allocation[node - 5, prev] += 1
            else:
                allocation[prev - 5, node] -= 1
            node = prev
    return allocation


class Beliefs:
    """Conservative per-resource bounds for the public and each private observer.

    Shared type totals and seat hand sizes fix the margins of every sampled hand
    matrix. Unknown thefts/discards discard some correlations between old events.
    """

    def __init__(self, empty=False):
        self.known = np.zeros((5, 4, 5), dtype=np.int16)  # slot 4 is public
        self.upper = np.full_like(self.known, 0 if empty else 19)

    def changed(self, delta):
        np.maximum(self.known + delta, 0, out=self.known)
        np.clip(self.upper + delta, 0, 19, out=self.upper)

    def hidden_loss(self, loser, receiver, card):
        for viewer, lower in enumerate(self.known):
            upper = self.upper[viewer]
            if viewer == loser or viewer == receiver:
                lower[loser, card] = max(0, lower[loser, card] - 1)
                upper[loser, card] -= 1
                if receiver is not None:
                    lower[receiver, card] += 1
                    upper[receiver, card] = min(19, upper[receiver, card] + 1)
            else:
                np.maximum(lower[loser] - 1, 0, out=lower[loser])
                if receiver is not None:
                    upper[receiver] = np.minimum(
                        19, upper[receiver] + (upper[loser] > 0)
                    )

    def commit(self, seat, payment):
        np.maximum(self.known[:, seat], payment, out=self.known[:, seat])

    def fork(self, viewer):
        result = Beliefs()
        result.known[:] = self.known[4]
        result.known[viewer] = self.known[viewer]
        result.upper[:] = self.upper[4]
        result.upper[viewer] = self.upper[viewer]
        return result

    def samples(self, state, seat, rng, count):
        base = self.known[seat].copy()
        base[seat] = state["hand"][seat]
        sizes = state["hand"].sum(axis=1) - base.sum(axis=1)
        stock = 19 - state["bank"].astype(int) - base.sum(axis=0)
        if np.any(stock < 0) or np.any(sizes < 0) or stock.sum() != sizes.sum():
            raise ValueError("Inconsistent public resource counts")
        if not sizes.any():
            return [base]
        cards = np.repeat(np.arange(5), stock)
        hands = []
        for _ in range(count):
            shuffled = rng.permutation(cards)
            hand = base.copy()
            start = 0
            for p in np.flatnonzero(sizes):
                stop = start + sizes[p]
                hand[p] += np.bincount(shuffled[start:stop], minlength=5).astype(
                    np.int16
                )
                start = stop
            if np.any(hand > self.upper[seat]):
                hand = base + fill_bounded(
                    shuffled, sizes, self.upper[seat] - base, rng
                )
            hands.append(hand)
        return hands


class Economy:
    """Approximate waiting time for feasible builds using production and bank exchange."""

    def __init__(self, board, state, p):
        pieces = []
        for name, count in (("houses", "nh"), ("cities", "nc")):
            pieces.append(state[name][p, : state[count][p]])
        nodes = np.concatenate(pieces)
        ports = set(board["port"][nodes])
        self.rate = np.array(
            [2 if r in ports else (3 if 5 in ports else 4) for r in range(5)]
        )
        prod = np.zeros(5)
        for weight, sites in enumerate(pieces, 1):
            tiles = board["tile"][sites].ravel()
            tiles = tiles[(tiles >= 0) & (tiles != state["robber"])]
            resources = board["res"][tiles]
            ok = resources >= 0
            np.add.at(prod, resources[ok], weight * board["prob"][tiles[ok]])
        self.wait = 1 / (0.10 + prod)
        available = [
            state["nr"][p] < 15
            and np.any(
                (state["road"] == 0) & ((EDGE_NODES & state["connected"][p]) != 0)
            ),
            state["nh"][p] < 5
            and bool(int(state["vacant"]) & int(state["connected"][p])),
            bool(state["nh"][p]) and state["nc"][p] < 4,
            state["deck_n"] > 0,
        ]
        self.cost = COST[available]
        self.weight = BUILD_WEIGHT[available]
        self.bank = state["bank"] > 0

    def value(self, hands):
        hands = np.atleast_2d(hands)
        if not len(self.cost):
            return np.zeros((len(hands), 2))
        extra = hands[:, None, :] - self.cost
        deficit = np.maximum(-extra, 0)
        credits = (np.maximum(extra, 0) // self.rate).sum(axis=2)
        # Spend available maritime credits on the slowest missing resources first.
        remaining = deficit.copy()
        for r in self.wait.argsort()[::-1]:
            if self.bank[r]:
                use = np.minimum(credits, remaining[:, :, r])
                remaining[:, :, r] -= use
                credits -= use
        delay = (remaining * self.wait).sum(axis=2)
        utility = (self.weight / (1 + 0.22 * delay)).max(axis=1)
        immediate = (self.weight * (deficit.sum(axis=2) == 0)).max(axis=1)
        return np.column_stack((utility, immediate))


@dataclass
class Window:
    owner: int
    opening: Action | None = None
    replies: tuple = ()
    economies: dict = field(default_factory=dict)
    closed: bool = False

    @property
    def role(self):
        if self.opening is None:
            return "offer"
        return "reply" if len(self.replies) < 3 else "confirm"

    @property
    def seat(self):
        return (
            (self.owner + 1 + len(self.replies)) % 4
            if self.role == "reply"
            else self.owner
        )

    def menu(self, board, state, *, payable_only=False):
        role, seat = self.role, self.seat
        hand = state["hand"][seat].astype(int)
        if role == "confirm":
            actions = [Action("cancel")] + [
                Action("confirm", reply.delta, (self.owner + i + 1) % 4)
                for i, reply in enumerate(self.replies)
                if reply.kind in ("counter", "accept")
                and np.all(hand + reply.delta >= 0)
            ]
            bundle_ids = np.empty(0, dtype=int)
        else:
            sign = 1 if role == "offer" else -1
            actions = [Action("pass" if role == "offer" else "decline")]
            eligible = (hand + BUNDLES >= 0).all(axis=1)
            if role == "reply":
                incoming = -np.asarray(self.opening.delta)
                if np.all(hand + incoming >= 0):
                    actions.append(Action("accept", self.opening.delta))
                eligible &= (BUNDLES != incoming).any(axis=1)
            bundle_ids = np.flatnonzero(eligible)
            if payable_only:
                partners = (
                    [self.owner]
                    if role == "reply"
                    else [p for p in range(4) if p != seat]
                )
                resources = state["hand"][partners, None, :] - BUNDLES[bundle_ids]
                bundle_ids = bundle_ids[(resources >= 0).all(axis=2).any(axis=0)]

        if len(actions) == 1 and not len(bundle_ids):
            return actions, np.zeros((1, 2))
        econ = self.economies.get(seat)
        if econ is None:
            econ = self.economies[seat] = Economy(board, state, seat)
        # The control is always row zero. Score each bundle once along with the
        # controls, and reuse both features of the winning rows for the trade head.
        controls = np.asarray([a.delta for a in actions]) * (
            -1 if role == "reply" else 1
        )
        deltas = np.concatenate((controls, BUNDLES[bundle_ids]))
        values = econ.value(hand + deltas)
        gains = values - values[0]
        if not len(bundle_ids):
            return actions, gains
        first = len(actions)
        scores = (
            gains[first:, 0] * BUNDLE_PRIOR[bundle_ids]
            - 0.03 * BUNDLE_TOTAL[bundle_ids]
        )
        best = np.argsort(-scores, kind="stable")[:3]
        kind = "offer" if role == "offer" else "counter"
        actions.extend(
            Action(kind, tuple(map(int, sign * BUNDLES[i]))) for i in bundle_ids[best]
        )
        return actions, np.concatenate((gains[:first], gains[first + best]))

    def apply(self, action, state, beliefs):
        """Consume a menu choice. Only a confirmation can transfer resources."""
        if self.closed:
            raise ValueError("Negotiation has closed")
        if action.kind in ("pass", "decline", "cancel"):
            if action.delta != ZERO:
                raise ValueError("Unexpected terms")
        elif action.delta not in BUNDLE_SET and not (
            len(action.delta) == 5
            and all(
                isinstance(v, (int, np.integer)) and abs(v) <= 19 for v in action.delta
            )
            and min(action.delta) < 0 < max(action.delta)
        ):
            raise ValueError("Invalid terms")
        role, seat = self.role, self.seat
        delta = np.array(action.delta)
        if role == "offer":
            if action.kind == "pass":
                self.closed = True
                return True
            if action.kind != "offer" or np.any(state["hand"][seat] + delta < 0):
                raise ValueError("Invalid offer")
            beliefs.commit(seat, np.maximum(-delta, 0))
            self.opening = action
        elif role == "reply":
            if action.kind not in ("decline", "accept", "counter"):
                raise ValueError("Invalid reply")
            if action.kind == "accept" and action.delta != self.opening.delta:
                raise ValueError("Acceptance changed terms")
            if np.any(state["hand"][seat] - delta < 0):
                raise ValueError("Unaffordable reply")
            beliefs.commit(seat, np.maximum(delta, 0))
            self.replies += (action,)
        elif action.kind == "cancel":
            self.closed = True
            return True
        else:
            if (
                action.kind != "confirm"
                or action.partner not in range(4)
                or action.partner == seat
            ):
                raise ValueError("Invalid partner")
            reply = self.replies[(action.partner - seat - 1) % 4]
            if reply.kind not in ("accept", "counter") or reply.delta != action.delta:
                raise ValueError("Unconfirmed terms")
            change = np.zeros((4, 5), dtype=int)
            change[seat], change[action.partner] = delta, -delta
            result = state["hand"] + change
            if np.any(result < 0):
                raise ValueError("Unaffordable exchange")
            state["hand"] = result
            beliefs.changed(change)
            self.closed = True
            return True
        return False


def heuristic(window, actions, gains, state, style="heuristic"):
    if len(actions) == 1 or style == "pass":
        return 0
    scores = gains[:, 0].copy()
    for i, a in enumerate(actions[1:], 1):
        change = sum(a.delta) * (-1 if window.role == "reply" else 1)
        scores[i] += 0.015 * change
        if a.kind in ("offer", "counter"):
            scores[i] = scores[i] * (0.65 ** max(0, change)) - 0.035
        if a.kind == "counter":
            scores[i] -= 0.025
        partner = window.owner if window.role == "reply" else a.partner
        if style == "cautious" and partner >= 0 and state["vp"][partner] >= 7:
            scores[i] -= 0.25
        if style == "immediate" and gains[i, 1] <= 0:
            scores[i] = -1
    return int(scores.argmax())


# role, action kind, terms, original terms, relative partner and owner, gains,
# scores of seats, current public replies, and this seat's own public trade counts.
FEATURES = 3 + 7 + 5 + 5 + 4 + 4 + 2 + 4 + 3 + 4
MAX_MENU = 5


def candidate_features(window, actions, gains, state, history):
    seat = window.seat
    relative = [(seat + j) % 4 for j in range(4)]
    shared = np.zeros(FEATURES, np.float32)
    shared[ROLES.index(window.role)] = 1
    sign = -1 if window.role == "reply" else 1
    if window.opening:
        shared[15:20] = np.array(window.opening.delta) * sign / 2
    shared[24 + (window.owner - seat) % 4] = 1
    shared[30:34] = state["vp"][relative] / 10
    shared[34:37] = [
        sum(a.kind == k for a in window.replies) / 3
        for k in ("accept", "counter", "decline")
    ]
    shared[37:41] = np.tanh(history[seat] / 5)
    x = np.tile(shared, (len(actions), 1))
    for i, a in enumerate(actions):
        x[i, 3 + KINDS.index(a.kind)] = 1
        x[i, 10:15] = np.array(a.delta) * sign / 2
        partner = window.owner if window.role == "reply" else a.partner
        if partner >= 0:
            x[i, 20 + (partner - seat) % 4] = 1
    x[:, 28:30] = gains
    return x


class TradeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(256 + FEATURES, 64), nn.Tanh(), nn.Linear(64, 1)
        )

    def forward(self, embedding, options, mask):
        context = embedding.unsqueeze(-2).expand(*options.shape[:-1], 256)
        return (
            self.score(torch.cat((context, options), -1))
            .squeeze(-1)
            .masked_fill(~mask, -torch.inf)
        )
