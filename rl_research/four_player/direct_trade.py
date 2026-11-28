"""Four-seat direct trade actions and partner-specific completed-deal previews."""

import json

from . import evaluate_trade as et
from . import trade_game as g
from .llm_trade import TradeMatch
from .trading import Action, COST, Economy

PROTOCOL = "direct-trades-v2"
WORLDS = 32
TOOL = et.tool(
    "evaluate_trade",
    "Preview completing this exchange immediately with one named seat, compared with "
    "closing this negotiation without exchanging cards. Terms are from your perspective. "
    "Returns changes in affordable builds and four seats' wins in matched simulations. "
    "This optional preview does not send an offer or estimate acceptance.",
    {
        "partner": {"type": "integer", "enum": [1, 2, 3, 4]},
        "give": et.CARDS,
        "receive": et.CARDS,
    },
)
INSTRUCTIONS = {
    "offer": 'To broadcast your own terms, return JSON with action "offer" and two lists, give and receive, '
    "one lowercase resource name per card. A single other seat must hold the cards you request.",
    "reply": 'To counter the proposer directly, return JSON with action "counter" and two lists, '
    "give and receive, one lowercase resource name per card. "
    "Give is what YOU pay. Receive is what the proposer pays you.",
    "confirm": "Choose one listed partner and deal to exchange the cards now, or cancel.",
}
PREVIEW_GUIDE = (
    "All four resource hands are visible. You may optionally preview an exact exchange with "
    "evaluate_trade(partner, give, receive). Seat numbers are 1–4."
)


def funded_partners(table, delta):
    w = table.window
    hands = table.state["hand"].astype(int)
    if (hands[w.seat] + delta < 0).any():
        raise ValueError("You do not hold the cards you would give.")
    others = [w.owner] if w.role == "reply" else [p for p in range(4) if p != w.seat]
    return [p for p in others if (hands[p] - delta >= 0).all()]


def parse_answer(text):
    text = (
        text.rsplit("</think>", 1)[-1]
        .strip()
        .removeprefix("```json")
        .removesuffix("```")
        .strip()
    )
    try:
        answer = json.loads(text)
    except ValueError:
        return "invalid_trade_format", None
    if not isinstance(answer, dict) or not isinstance(answer.get("action"), str):
        return "invalid_trade_format", None
    return "trade", answer


class DirectTradeMatch(TradeMatch):
    @property
    def direct_role(self):
        w = self.table.window
        if w and w.seat == self.seat and w.role in ("offer", "reply"):
            return w.role
        return None

    def menu(self):
        self.table.open_window()
        if not self.direct_role:
            return super().menu()
        self.options, self.gains = self.table.window.menu(
            self.board, self.state, payable_only=True
        )
        return list(range(len(self.options)))

    def final_schema(self, recovery=False):
        controls = [a.kind for a in self.options if a.kind not in ("offer", "counter")]
        props = {"action": {"type": "string", "enum": controls.copy()}}
        if not recovery:
            props["action"]["enum"].append(
                "offer" if self.direct_role == "offer" else "counter"
            )
            props.update(give=et.CARDS, receive=et.CARDS)
        return dict(
            type="object",
            properties=props,
            required=list(props),
            additionalProperties=False,
        )

    def resolve_direct(self, menu, answer):
        role = self.direct_role
        kind = answer["action"]
        if kind in ("pass", "decline", "accept"):
            if set(answer) not in ({"action"}, {"action", "give", "receive"}) or (
                "give" in answer and (answer["give"] != [] or answer["receive"] != [])
            ):
                raise ValueError("Use no cards for pass, decline, or accept.")
            for idx in menu:
                if self.options[idx].kind == kind:
                    return idx
            raise ValueError("That control is unavailable here.")
        if not role or kind != ("offer" if role == "offer" else "counter"):
            raise ValueError("Choose an action allowed in this negotiation phase.")
        if set(answer) != {"action", "give", "receive"}:
            raise ValueError("Specify action, give, and receive.")
        delta = et.card_delta(answer["give"], answer["receive"])
        if not funded_partners(self.table, delta):
            raise ValueError("No eligible trading partner holds the requested cards.")
        stored = delta if role == "offer" else tuple(-v for v in delta)
        if role == "reply" and stored == self.table.window.opening.delta:
            raise ValueError("Use accept for the original terms.")
        return self.register(menu, Action(kind, stored))

    def restore_proposals(self, menu, decision):
        if self.direct_role:
            if (
                self.resolve_direct(menu, decision["trade_action"])
                != decision["action_id"]
            ):
                raise ValueError("Saved exact terms differ on replay.")

    def prompt(self, menu):
        text = super().prompt(menu)
        w = self.table.window
        if not w:
            return text
        text = (
            "First to 10 victory points wins. "
            + PREVIEW_GUIDE
            + " "
            + INSTRUCTIONS[w.role]
            + "\n"
            + text.partition("\n")[2]
        )
        if not self.direct_role:
            return text
        base = text.rsplit("\nLEGAL MOVES (local action IDs):", 1)[0]
        hints = [
            self.label(a, self.seat)
            for a in menu
            if self.options[a].kind in ("offer", "counter")
        ]
        controls = [
            json.dumps({"action": self.options[a].kind}, separators=(",", ":"))
            for a in menu
            if self.options[a].kind not in ("offer", "counter")
        ]
        return (
            base
            + "\nOptional suggestions (you can write different terms):\n"
            + "\n".join(hints)
            + "\nOther available actions: "
            + " or ".join(controls)
            + "\nReturn your trade or control as JSON. Previewing is optional."
        )


def affordable_builds(board, state, seat, delta):
    economy = Economy(board, state, seat)
    hand = state["hand"][seat].astype(int)
    before, after = set(), set()
    for name, recipe in zip(
        ("road", "settlement", "city", "development card"), COST, strict=True
    ):
        if (economy.cost == recipe).all(axis=1).any():
            if (hand >= recipe).all():
                before.add(name)
            if (hand + delta >= recipe).all():
                after.add(name)
    return dict(gain=sorted(after - before), lose=sorted(before - after))


def closed_game(table, actor, partner, delta, key):
    child = table.fork(actor, key)
    # Both arms close this window with identical public negotiation history.
    child.window = None
    if delta is not None:
        change = g.np.zeros((4, 5), dtype=int)
        change[actor], change[partner] = delta, -g.np.asarray(delta)
        child.state["hand"] = child.state["hand"] + change
        child.beliefs.changed(change)
    status = g.continue_game(child, ("heuristic",) * 4)
    return child.winner() if status == "terminal" else -1


class CompletedDealEvaluator:
    def __init__(self, match):
        self.table = match.table
        self.cache = {}
        self.baseline = {}
        self.last_pairs = None

    @g.torch.inference_mode()
    def call(self, name, args):
        self.last_pairs = None
        if name != "evaluate_trade" or set(args) != {"partner", "give", "receive"}:
            return {"error": "Use evaluate_trade with partner, give, and receive."}
        t, w = self.table, self.table.window
        try:
            delta = et.card_delta(args["give"], args["receive"])
            if type(args["partner"]) is not int or args["partner"] not in range(1, 5):
                raise ValueError("Partner must be a seat number from 1 to 4.")
            partner = args["partner"] - 1
            if partner not in funded_partners(t, delta):
                raise ValueError("Choose an eligible partner who can pay these terms.")
            if w.role == "confirm" and not any(
                a.partner == partner and a.delta == delta
                for a in w.menu(t.board, t.state)[0]
                if a.kind == "confirm"
            ):
                raise ValueError("Choose one of the available confirmations.")
        except ValueError as e:
            return {"error": str(e)}
        actor = w.seat
        if (partner, delta) not in self.cache:
            pairs = []
            for i in range(WORLDS):
                key = g.seed(t.plan_seed, PROTOCOL, t.ply, t.decisions, i)
                if key not in self.baseline:
                    self.baseline[key] = closed_game(t, actor, partner, None, key)
                pairs.append(
                    [self.baseline[key], closed_game(t, actor, partner, delta, key)]
                )
            finished = [(a, b) for a, b in pairs if min(a, b) >= 0]
            wins = []
            for p in range(4):
                before = sum(a == p for a, _ in finished)
                after = sum(b == p for _, b in finished)
                wins.append(
                    dict(
                        seat=p + 1,
                        without=before,
                        with_deal=after,
                        change_pp=round(100 * (after - before) / len(finished), 1)
                        if finished
                        else None,
                        gained=sum(a != p and b == p for a, b in finished),
                        lost=sum(a == p and b != p for a, b in finished),
                    )
                )
            result = dict(
                partner=partner + 1,
                paired_games=len(finished),
                builds_if_completed={
                    str(actor + 1): affordable_builds(t.board, t.state, actor, delta),
                    str(partner + 1): affordable_builds(
                        t.board, t.state, partner, -g.np.asarray(delta)
                    ),
                },
                simulated_wins=wins,
            )
            self.cache[partner, delta] = result, pairs
        result, self.last_pairs = self.cache[partner, delta]
        return result
