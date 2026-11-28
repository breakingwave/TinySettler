"""Exact domestic offers in the four-seat Kimi and Qwen match harness.

Enable with `python -m rl_research.four_player.llm_panel kimi --trading` or
the corresponding `qwen` arm with its request decoder running. During an
opening trade window, evaluate_trade({"give": ["ore"], "receive": ["wheat"]})
returns an actionId for that offer. Selecting that ID broadcasts the offer. The per-seat
simulation results and negotiation outcomes are stored in the decision trace.
"""

from functools import cached_property
from . import evaluate_trade as et
from . import trade_game as g
from .llm_game import Match, Evaluator, GUIDE, ACTION_LIMIT, TURN_LIMIT
from .trading import COST

TRADE_GUIDE = GUIDE.replace(
    "All resource hands are visible.",
    "Only your resource hand and public hand sizes are visible.",
).replace(
    "Player-to-player trades are unavailable.",
    "After rolling, the current player may open one domestic trade negotiation. "
    "Opponents reply, then the proposer may confirm one deal. Board planning tools simulate board moves only.",
)

OPEN_TRADE_GUIDE = TRADE_GUIDE.replace(
    "Only your resource hand and public hand sizes are visible.",
    "All four resource hands are visible.",
)

TRADE_INSTRUCTIONS = {
    "offer": "Choose a listed offer or pass. To check your own terms, call evaluate_trade, "
    'for example {"give":["ore"],"receive":["wheat"]}. Choose the returned actionId to send that offer.',
    "reply": "Choose decline, accept the original terms, or select a listed counteroffer. "
    "The proposer chooses whether to confirm.",
    "confirm": "Choose one partner and deal to exchange the cards now, or cancel.",
}


def choice_label(action, hand, proposer):
    if not any(action.delta):
        return action.kind
    change = g.np.asarray(action.delta) * (1 if proposer else -1)

    def cards(counts):
        return " + ".join(
            f"{n} {r}" for r, n in zip(et.RESOURCES, counts, strict=True) if n > 0
        )

    partner = f" with seat {action.partner + 1}" if action.partner >= 0 else ""
    label = f"{action.kind}{partner}: you give {cards(-change)}, get {cards(change)}"
    before = (hand >= COST).all(axis=1)
    after = (hand + change >= COST).all(axis=1)
    builds = ("road", "settlement", "city", "development card")
    for mask, meaning in (
        (after & ~before, "would gain the cards for"),
        (before & ~after, "would lose the cards for"),
    ):
        names = [name for name, changed in zip(builds, mask, strict=True) if changed]
        if names:
            label += f"; {meaning} " + ", ".join(names)
    return label


def win_effect(result, seat):
    changes = []
    for row in result["seats"]:
        if row["direction"] != "unresolved":
            who = "you" if row["seat"] == seat + 1 else f"seat {row['seat']}"
            changes.append(f"{who} {100 * row['change']:+.0f} percentage points")
    if not changes:
        return "Unclear for all four seats."
    return ", ".join(changes) + ("; other seats unclear." if len(changes) < 4 else ".")


class PrivateBoardEvaluator(Evaluator):
    @cached_property
    def worlds(self):
        return [self.match.table.fork(self.root, k).state for k in self.seeds]


class OfferEvaluator:
    def __init__(self, match, menu):
        self.match, self.menu = match, menu
        self.cache = {}
        self.diagnostics = {}
        self.pass_cache = {}

    def call(self, name, args):
        if name != "evaluate_trade":
            return {"error": "Only evaluate_trade is available during an offer."}
        try:
            action = et.proposal(self.match.table, args)
        except ValueError as err:
            return {"error": str(err)}
        if action not in self.cache:
            result = et.evaluate(self.match.table, action, self.pass_cache)
            idx = self.match.register(self.menu, action)
            self.diagnostics[idx] = result
            self.cache[action] = dict(
                actionId=idx,
                terms=self.match.label(idx, self.match.seat),
                estimated_win_effect_vs_pass=win_effect(result, self.match.seat),
            )
        return self.cache[action]


class TradeMatch(Match):
    guide = TRADE_GUIDE
    private_hands = True

    def __init__(
        self, split, index, seat, net, *, open_resources=True, trade_head=None
    ):
        super().__init__(split, index, seat, net)
        self.table = g.Table(
            split, index, seat, None, starting_game=(self.initial, self.episode)
        )
        self.private_hands = not open_resources
        self.table.open_resources = open_resources
        self.table.trade_head = trade_head
        self.guide = OPEN_TRADE_GUIDE if open_resources else TRADE_GUIDE
        self.board, self.state = self.table.board, self.table.state
        self.options = []
        self.gains = None

    def menu(self):
        self.table.open_window()
        if self.table.window is None:
            return super().menu()
        self.options, self.gains = self.table.window.menu(self.board, self.state)
        return list(range(len(self.options)))

    def label(self, action, seat):
        if self.table.window:
            return choice_label(
                self.options[action],
                self.state["hand"][seat],
                self.table.window.owner == seat,
            )
        if self.private_hands and seat != self.seat and g.l.DISCARD <= action < g.l.END:
            return "discarded one card"
        return super().label(action, seat)

    def prompt(self, menu):
        text = super().prompt(menu)
        w = self.table.window
        if w is None:
            return text
        text = text.replace(
            self.guide,
            "First to 10 victory points wins. "
            + ("All resource hands are visible. " if self.table.open_resources else "")
            + TRADE_INSTRUCTIONS[w.role],
            1,
        )
        stage = f"Trade decision: {w.role}. Proposer: seat {w.owner + 1}."
        if w.opening:
            stage += " Original " + et.describe(w.opening) + "."
        for i, reply in enumerate(w.replies):
            stage += f" Seat {(w.owner + i + 1) % 4 + 1}: {et.describe(reply)}."
        return text.replace("LEGAL MOVES", stage + "\nLEGAL MOVES")

    def register(self, menu, action):
        if action not in self.options:
            menu.append(len(self.options))
            self.options.append(action)
        return self.options.index(action)

    def restore_proposals(self, menu, decision):
        for item in decision["tools"]:
            if item["name"] == "evaluate_trade" and "actionId" in item["result"]:
                action = et.proposal(self.table, item["arguments"])
                if self.register(menu, action) != item["result"]["actionId"]:
                    raise ValueError("Saved exact offer ID differs on replay")

    def automatic(self, menu):
        w = self.table.window
        if w:
            return self.table.trade_choice(self.options, self.gains)
        p = int(self.state["actor"])
        with g.torch.inference_mode():
            scores = self.net.policy(self.table.context(p))[:, menu].softmax(-1).mean(0)
        return int(menu[scores.argmax().item()])

    def board_transition(self, action):
        return self.table.apply_board(action)

    def play(self, action, source, menu, decision=None):
        w = self.table.window
        if w is None:
            return super().play(action, source, menu, decision)
        if action not in menu:
            raise ValueError("Invalid trade menu ID")
        choice, p = self.options[action], w.seat
        self.table.choose(choice)
        self.events.append(f"Seat {p + 1}: {et.describe(choice)}")
        row = dict(
            action="trade",
            kind=choice.kind,
            terms=list(choice.delta),
            partner=choice.partner,
            seat=p,
            turn=int(self.state["turns"]),
            source=source,
        )
        if decision is not None:
            row.update(menu=list(menu), decision=decision)
        self.history.append(row)

    def finished(self):
        return (
            self.table.winner() >= 0
            or self.state["turns"] >= TURN_LIMIT
            or len(self.history) >= ACTION_LIMIT
        )
