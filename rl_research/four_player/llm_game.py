"""Four-seat positions and the two tool interfaces used by the duel-trained LLMs."""

import random
import re
from functools import cached_property

from backend.catan_server import CatanBridge
from catanatron.models.enums import Action
from rl_research.astra_duel.kimi_scenarios import TOOLS as DUEL_TOOLS, STRATEGY

from . import game as native
from .game import l, np, torch

WORLDS = 16
HORIZON = 12
ROLLOUT_CAP = 256
TURN_LIMIT = 1000
ACTION_LIMIT = 20000
PHASES = ("initial settlement", "initial road", "play turn", "discard", "move robber")
DECK = (14, 2, 2, 2, 5)
TOOLS = [
    dict(
        DUEL_TOOLS[0],
        description="Score one current legal menu action from your seat at your next decision, with greedy PPO for any intervening opponents.",
    ),
    dict(
        DUEL_TOOLS[1],
        description=(
            "Estimate your chance to win at your first decision at or beyond 12 total turns, "
            "with three greedy four-player PPO opponents. first_action is a current menu ID, or -1. "
            "Try up to five ordered goals: road, settlement, city, dev, road:12-13, settlement:12, or city:12. "
            "PPO handles mandatory choices and plays after goals. While waiting for a goal, save resources and end turn."
        ),
    ),
]
QWEN_TOOLS = [
    {
        "type": "function",
        "function": {
            k: v for k, v in tool.items() if k in ("name", "description", "parameters")
        },
    }
    for tool in TOOLS
]
GUIDE = """Play four-player base Catan against three PPO opponents. First to 10 VP wins.
All resource hands are visible. Opponents' development card types and private victory points are hidden.
Setup goes seats 1–4 then 4–1, with a settlement and adjacent road each time. The second settlement grants starting resources.
Road costs wood+brick. Settlement costs wood+brick+sheep+wheat. City costs 2 wheat+3 ore and upgrades a settlement.
Development card costs sheep+wheat+ore. Settlements are worth 1 VP, cities 2, longest road and largest army 2 each.
Robber blocks production. A seven makes players with more than seven resources discard half, rounded down.
Knight moves the robber; Monopoly takes all cards of one chosen resource from all rivals; Year of Plenty takes bank resources;
Road Building grants two free roads; Victory Point adds one private point.
Use the bank (4:1), general ports (3:1), or matching ports (2:1). Player-to-player trades are unavailable.

Compare the two opening sites, cover scarce resources, and keep expansion routes open through crowded intersections.
Check which rival is closest to ten and who benefits if you block a tile or contest an award.
Use evaluate_position with empty goals to compare your tentative action with an alternative, or evaluate_action for a tactical check.
The tools score your seat's own learned win estimate. Close scores are uncertain. Menu IDs apply to this decision only.
After any tool calls, choose one listed move. Return only {"actionId":NUMBER} for the final move.
"""
# Keep the shared build-economy advice in the strategy guide used for SFT.
GUIDE += "\n" + STRATEGY.split("\n\n")[2].replace(
    "which opposing production matters most",
    "which of the three rivals' production matters most",
)


def winner(state):
    won = np.flatnonzero(state["vp"] + state["dev"][:, 4] >= 10)
    return int(won[-1]) if len(won) else None


def greedy(net, board, state, menu):
    with torch.inference_mode():
        logits, _ = net(torch.from_numpy(native.obs(board, state))[None])
    return int(menu[logits[0, menu].argmax()])


def goal_actions(goal):
    match = re.fullmatch(
        r"(road|settlement|city|dev)(?::(\d+)(?:-(\d+))?)?", goal.strip().lower()
    )
    if match:
        kind, a, b = match.groups()
        ranges = {
            "road": (l.ROAD, l.HOUSE),
            "settlement": (l.HOUSE, l.BUY),
            "city": (l.START, l.ROAD),
            "dev": (l.BUY, l.BUY + 1),
        }
        ids = range(*ranges[kind])
        if a is None:
            return frozenset(ids)
        if kind == "road" and b is not None:
            edge = tuple(sorted((int(a), int(b))))
            if edge in l.EINDEX:
                return frozenset({l.ROAD + l.EINDEX[edge]})
        if kind in ("settlement", "city") and b is None and int(a) < 54:
            action_type, _ = l.TABLE[ids.start]
            return frozenset({l.INDEX[action_type, int(a)]})
    raise ValueError(f"Unknown build goal: {goal!r}")


def sample_world(state, root, rng):
    """Replace all private opponent cards and the deck from observable counts."""
    stock = np.array(DECK) - state["played"].sum(axis=0) - state["dev"][root]
    hidden = [d for d, n in enumerate(stock) for _ in range(n)]
    if np.any(stock < 0):
        raise ValueError("Development card counts are inconsistent")
    opponents = [p for p in range(4) if p != root]
    counts = {p: int(state["buys"][p] - state["played"][p].sum()) for p in opponents}
    if sum(counts.values()) + int(state["deck_n"]) != len(hidden) or any(
        counts[p] < state["newcards"][p] for p in opponents
    ):
        raise ValueError("Hidden hand and deck counts are inconsistent")
    world = state.copy()
    for _ in range(10000):
        rng.shuffle(hidden)
        offset = 0
        for p in opponents:
            count = counts[p]
            cards = hidden[offset : offset + count]
            offset += count
            if cards.count(4) > state["cap"][p]:
                break
            world["dev"][p] = np.bincount(cards, minlength=5)
            older = cards[: count - int(state["newcards"][p])]
            world["old"][p] = [int(d in older) for d in range(4)] + [0]
        else:
            world["deck"].fill(0)
            world["deck"][: len(hidden) - offset] = hidden[offset:]
            return world
    raise ValueError(
        "Could not sample a development-card assignment consistent with public play"
    )


class Match:
    guide = GUIDE
    private_hands = False

    def __init__(self, split, index, seat, net):
        self.initial, self.episode = native.fresh(split, index, seat)
        self.board, self.state = native.arrays(self.initial)
        self.fingerprint = l.core.fingerprint(self.initial.state.board.map)
        self.seat = seat
        self.net = net
        self.dice = random.Random(native.seed(self.episode, "dice"))
        self.theft = random.Random(native.seed(self.episode, "theft"))
        self.history = []
        self.events = []
        self.bridge = CatanBridge.__new__(CatanBridge)
        self.bridge.game = self.initial

    @cached_property
    def board_text(self):
        terrain = self.bridge.board_data()
        neighbors = [[] for _ in range(54)]
        for a, b in l.EDGES:
            neighbors[a].append(b)
            neighbors[b].append(a)
        lines = [
            "Board junctions list adjacent producing tiles and neighboring junctions."
        ]
        for n in range(54):
            lines.append(
                f"N{n} {self.bridge.node_yield(n)} next={','.join(map(str, sorted(neighbors[n])))}"
            )
        lines.append(
            "Ports: "
            + "; ".join(
                f"{p['resource']}@{','.join(map(str, p['nodes']))}"
                for p in terrain["ports"]
            )
        )
        return "\n".join(lines)

    def menu(self):
        return np.flatnonzero(native.mask_at(self.board, self.state))

    def label(self, action, seat):
        kind, value = l.TABLE[action]
        if l.ROBBER <= action < l.KNIGHT and value[1] is not None:
            value = (value[0], l.COLORS[(seat + l.COLORS.index(value[1])) % 4])
        return self.bridge.action_label(Action(l.COLORS[seat], kind, value))

    def prompt(self, menu):
        s, me = self.state, self.seat
        tile = self.initial.state.board.map.tiles_by_id[int(s["robber"])]
        color = l.COLORS[me].value
        lines = [
            self.guide,
            self.board_text,
            f"You are {color}, seat {me + 1}.",
            f"Turn {s['turns']}; phase {PHASES[int(s['prompt'])]}; turn owner {l.COLORS[int(s['turn'])].value}.",
            f"Robber blocks T{tile.id} {tile.resource or 'desert'} {tile.number or ''} at nodes {list(tile.nodes.values())}.",
        ]
        for offset in range(4):
            p = (me + offset) % 4
            name = l.COLORS[p].value
            points = int(s["vp"][p]) + (int(s["dev"][p, 4]) if p == me else 0)
            resources = ", ".join(
                f"{r.lower()}={v}" for r, v in zip(l.R, s["hand"][p], strict=True)
            )
            if self.private_hands and p != me:
                resources = f"{int(s['hand'][p].sum())} cards"
            roads = ", ".join(
                f"{a}-{b}" for i, (a, b) in enumerate(l.EDGES) if s["road"][i] == p + 1
            )
            awards = ["longest road"] if s["award"] == p else []
            if s["army"] == p:
                awards.append("largest army")
            lines.extend(
                [
                    f"{name}: {points} VP, resources [{resources}], "
                    f"{int(s['buys'][p]) - int(s['played'][p].sum())} unplayed development cards, "
                    f"{s['played'][p, 0]} knights played, road length {s['length'][p]}, awards {', '.join(awards) or 'none'}.",
                    f"{name} settlements {s['houses'][p, : s['nh'][p]].tolist()}, "
                    f"cities {s['cities'][p, : s['nc'][p]].tolist()}, roads {roads or 'none'}.",
                ]
            )
        lines += [
            "Your development cards: "
            + ", ".join(
                f"{d.lower()}={v}" for d, v in zip(l.D, s["dev"][me], strict=True)
            ),
            "Bank: "
            + ", ".join(
                f"{r.lower()}={v}" for r, v in zip(l.R, s["bank"], strict=True)
            ),
            f"Development cards left in deck: {s['deck_n']}.",
            "Recent actions: " + "; ".join(self.events[-12:]),
            "LEGAL MOVES (local action IDs):",
        ]
        lines.extend(f"{i}: {self.label(a, me)}" for i, a in enumerate(menu))
        lines.append(
            'Choose one listed move. Return only {"actionId":NUMBER} after any tool calls.'
        )
        return "\n".join(lines)

    def board_transition(self, action):
        chance = native.outcome(self.board, self.state, action, self.dice, self.theft)
        native.step(self.board, self.state, action, chance)
        return chance

    def play(self, action, source, menu, decision=None):
        s = self.state
        if action not in menu:
            raise ValueError("Illegal native action")
        p, turn = int(s["actor"]), int(s["turns"])
        label = self.label(action, p)
        chance = self.board_transition(action)
        self.events.append(
            f"{l.COLORS[p].value}: {label}"
            + (f" = {chance}" if action == l.ROLL else "")
        )
        row = dict(action=int(action), source=source, chance=chance, seat=p, turn=turn)
        if decision is not None:
            row.update(menu=menu.tolist(), decision=decision)
        self.history.append(row)

    def finished(self):
        return (
            winner(self.state) is not None
            or self.state["turns"] >= TURN_LIMIT
            or len(self.history) >= ACTION_LIMIT
        )


class Evaluator:
    def __init__(self, match, menu):
        self.match = match
        self.menu = menu
        self.root = match.seat
        self.cache = {}
        self.seeds = [
            native.seed(match.episode, len(match.history), "evaluator", i)
            for i in range(WORLDS)
        ]

    @cached_property
    def worlds(self):
        return [
            sample_world(self.match.state, self.root, random.Random(seed))
            for seed in self.seeds
        ]

    def call(self, name, args):
        try:
            tentative = args.get("tentative")
            if type(tentative) is not int or tentative not in range(len(self.menu)):
                raise ValueError("tentative must be a current menu ID")
            if name == "evaluate_action" and set(args) == {"tentative", "action_id"}:
                first, goals, horizon = args["action_id"], [], 0
                minimum = 0
            elif name == "evaluate_position" and set(args) == {
                "tentative",
                "first_action",
                "goals",
            }:
                first, goals, horizon = args["first_action"], args["goals"], HORIZON
                minimum = -1
            else:
                raise ValueError("Unknown tool or incorrect arguments")
            if type(first) is not int or first not in range(minimum, len(self.menu)):
                raise ValueError("First action must be a valid current menu ID")
            if (
                not isinstance(goals, list)
                or len(goals) > 5
                or not all(isinstance(g, str) for g in goals)
            ):
                raise ValueError("Supply a list of up to five build goals")
            targets = tuple(goal_actions(g) for g in goals)
        except ValueError as err:
            return {"error": str(err)}
        key = (first, targets, horizon)
        if key not in self.cache:
            self.cache[key] = self.evaluate(first, targets, horizon)
        return self.cache[key]

    @torch.inference_mode()
    def evaluate(self, first, targets, horizon):
        board, net, root = self.match.board, self.match.net, self.root
        cutoff = int(self.match.state["turns"]) + horizon
        values, pending = [], []
        reached = [0] * len(targets)
        capped = 0
        for world, seed in zip(self.worlds, self.seeds, strict=True):
            s = world.copy()
            dice = random.Random(native.seed(seed, "dice"))
            theft = random.Random(native.seed(seed, "theft"))
            done = 0
            for ply in range(ROLLOUT_CAP + 1):
                win = winner(s)
                if win is not None:
                    values.append(float(win == root))
                    break
                mine = s["actor"] == root
                if mine and ply > 0 and s["turns"] >= cutoff:
                    pending.append(native.obs(board, s))
                    break
                if ply == ROLLOUT_CAP:
                    capped += 1
                    break
                menu = np.flatnonzero(native.mask_at(board, s))
                if ply == 0 and first >= 0:
                    action = int(self.menu[first])
                    done += int(bool(targets and action in targets[0]))
                else:
                    if mine and done < len(targets):
                        eligible = np.array(
                            [a for a in menu if a in targets[done]], dtype=int
                        )
                        if len(eligible):
                            menu = eligible
                            done += 1
                        elif l.END in menu:
                            menu = np.array([l.END])
                    action = (
                        int(menu[0]) if len(menu) == 1 else greedy(net, board, s, menu)
                    )
                native.step(
                    board, s, action, native.outcome(board, s, action, dice, theft)
                )
            for i in range(done):
                reached[i] += 1
        if pending:
            _, logits = net(torch.from_numpy(np.stack(pending)))
            values.extend(logits.sigmoid().tolist())
        return dict(
            estimated_value=round(float(np.mean(values)), 4) if values else None,
            worlds=WORLDS,
            scored_worlds=len(values),
            reached_each_goal=reached,
            ply_cap_hits=capped,
        )
