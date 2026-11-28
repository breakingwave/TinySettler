"""Compare one exact public offer with passing, using paired terminal simulations."""

from collections import Counter
from math import comb
import random

from rl_research.astra_duel.kimi_scenarios import tool
from . import trade_game as g
from .game import np, seed, torch
from .trading import Action

WORLDS = 32
STYLES = ("heuristic", "cautious", "immediate")
RESOURCES = tuple(r.lower() for r in g.l.R)
CARDS = {"type": "array", "items": {"type": "string", "enum": list(RESOURCES)}}
TOOL = tool(
    "evaluate_trade",
    "Compare broadcasting exact terms with passing this turn. Give and receive are "
    "lists of resource names, one per card. Returns the terms from your seat, their "
    "estimated win effect, and the actionId to choose if you want to send the offer.",
    {"give": CARDS, "receive": CARDS},
)


def card_delta(give, receive):
    for cards in (give, receive):
        if (
            not isinstance(cards, list)
            or not 1 <= len(cards) <= 95
            or any(not isinstance(card, str) or card not in RESOURCES for card in cards)
        ):
            raise ValueError("Each side must list valid resource names, one per card.")
    if set(give) & set(receive):
        raise ValueError("Give and receive must use different resources.")
    delta = tuple(receive.count(r) - give.count(r) for r in RESOURCES)
    if max(delta) > 19 or min(delta) < -19:
        raise ValueError("Terms exceed the resource supply.")
    return delta


def proposal(table, args):
    window = table.window
    if window is None or window.role != "offer":
        raise ValueError("Propose terms only when opening your trade window.")
    if set(args) != {"give", "receive"}:
        raise ValueError("Supply give and receive.")
    delta = card_delta(args["give"], args["receive"])
    if np.any(table.state["hand"][window.owner] + delta < 0):
        raise ValueError("Offer exceeds your hand or the resource supply.")
    return Action("offer", delta)


def describe(action):
    if not any(action.delta):
        return action.kind
    give = [r for r, n in zip(RESOURCES, action.delta) for _ in range(-n)]
    get = [r for r, n in zip(RESOURCES, action.delta) for _ in range(n)]
    partner = f" with seat {action.partner + 1}" if action.partner >= 0 else ""
    return (
        f"{action.kind}{partner}: proposer gives {', '.join(give)} for {', '.join(get)}"
    )


def branch(child, action, styles):
    child.choose(action)
    outcome = "no_deal"
    accepted = False
    # Track only this negotiation. Later offers belong to later turns.
    while child.window is not None:
        w = child.window
        options, gains = w.menu(child.board, child.state)
        reply = options[child.trade_choice(options, gains, styles[w.seat])]
        accepted |= reply.kind == "accept"
        if reply.kind == "confirm":
            outcome = "original" if reply.delta == action.delta else "counter"
        child.choose(reply)
    status = g.continue_game(child, styles)
    return child.winner() if status == "terminal" else -1, outcome, accepted


@torch.inference_mode()
def sample_pairs(table, offer, worlds, pass_cache=None):
    root = table.window.owner
    results = []
    for i in range(worlds):
        key = seed(table.plan_seed, "estimate", table.ply, table.decisions, i)
        rng = random.Random(seed(key, "styles"))
        styles = [rng.choice(STYLES) for _ in range(4)]
        if pass_cache is not None and key in pass_cache:
            passing = pass_cache[key]
        else:
            passing = branch(table.fork(root, key), Action("pass"), styles)
            if pass_cache is not None:
                pass_cache[key] = passing
        offering = branch(table.fork(root, key), offer, styles)
        results.append([passing, offering])
    return results


def summarize(pairs):
    completed = [p for p in pairs if all(v[0] >= 0 for v in p)]
    closures = Counter(p[1][1] for p in pairs)
    n = len(pairs)
    seats = []
    for seat in range(4):
        arm = np.array([[a[0] == seat for a in p] for p in completed], dtype=float)
        if len(arm):
            diff = arm[:, 1] - arm[:, 0]
            up, down = int((diff > 0).sum()), int((diff < 0).sum())
            changed = up + down
            # Exact two-sided matched-pair sign test, including no discordant pairs.
            tail = sum(comb(changed, j) for j in range(min(up, down) + 1)) / 2**changed
            direction = (
                ("increase" if up > down else "decrease")
                if 2 * tail < 0.05
                else "unresolved"
            )
            seats.append(
                dict(
                    seat=seat + 1,
                    direction=direction,
                    pass_win=float(arm[:, 0].mean()),
                    offer_win=float(arm[:, 1].mean()),
                    change=float(diff.mean()),
                    paired_standard_error=float(diff.std(ddof=1) / np.sqrt(len(diff)))
                    if len(diff) > 1
                    else None,
                )
            )
        else:
            seats.append(
                dict(
                    seat=seat + 1,
                    direction="unresolved",
                    pass_win=None,
                    offer_win=None,
                    change=None,
                    paired_standard_error=None,
                )
            )
    return dict(
        worlds=n,
        completed_pairs=len(completed),
        seats=seats,
        original_accepted=sum(p[1][2] for p in pairs) / n,
        original_closed=closures["original"] / n,
        counter_closed=closures["counter"] / n,
        no_deal=closures["no_deal"] / n,
    )


def evaluate(table, offer, pass_cache=None):
    return summarize(sample_pairs(table, offer, WORLDS, pass_cache))
