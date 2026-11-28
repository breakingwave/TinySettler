"""Held-out predictions and independent terminal reference outcomes for exact offers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import partial
import json
from pathlib import Path
import sqlite3
import time

from rl_research.procedural.protocol import atomic
from . import evaluate_trade as et
from . import trade_game as g
from .game import np, seed, torch
from .trading import Action, BUNDLES, Economy, heuristic

SPLIT = "llm-exact-trade-validation-v2"
DEFAULT_OUT = g.PARENT.parent / SPLIT
TRADE_RUN = g.PARENT.parent / "four-player-trade-head-20261124T2325Z"


def reference_world(table, key):
    child = table.fork(table.window.owner, key)
    child.state = table.state.copy()
    n = int(child.state["deck_n"])
    np.random.default_rng(seed(key, "deck")).shuffle(child.state["deck"][:n])
    child.beliefs.known[:] = table.beliefs.known
    child.beliefs.upper[:] = table.beliefs.upper
    return child


def reference_pairs(table, action, styles, worlds=64):
    # Only validation uses the actual dealt hands and actual response policies.
    # Refresh future deck order, dice and theft independently of the tool.
    results = []
    for i in range(worlds):
        key = seed(
            table.plan_seed,
            "independent-terminal-reference",
            table.ply,
            table.decisions,
            i,
        )
        pair = []
        for choice in (Action("pass"), action):
            child = reference_world(table, key)
            pair.append(et.branch(child, choice, styles))
        results.append(pair)
    return results


def mutual_offer(table, seat):
    # Select a proposal using only information available to its proposer. Rank
    # immediate build-economy gains on a separate belief sample, without rollouts.
    belief_rng = np.random.default_rng(
        seed(table.plan_seed, "term-selection", table.decisions)
    )
    hands = table.beliefs.samples(table.state, seat, belief_rng, 1)[0]
    options = BUNDLES[(hands[seat] + BUNDLES >= 0).all(axis=1)]
    own = Economy(table.board, table.state, seat)
    gain = own.value(hands[seat] + options)[:, 0] - own.value(hands[seat])[0, 0]
    partner_gain = np.zeros(len(options))
    for p in range(4):
        if p == seat:
            continue
        feasible = (hands[p] - options >= 0).all(axis=1)
        if feasible.any():
            econ = Economy(table.board, table.state, p)
            delta = (
                econ.value(hands[p] - options[feasible])[:, 0]
                - econ.value(hands[p])[0, 0]
            )
            partner_gain[feasible] = np.maximum(partner_gain[feasible], delta)
    joint = np.minimum(gain, partner_gain)
    idx = int(joint.argmax())
    return Action("offer", tuple(map(int, options[idx]))) if joint[idx] > 0.04 else None


@torch.inference_mode()
def validation_root(index, panel):
    split = SPLIT if panel == "mixed" else SPLIT + "-mutual"
    seat = index % 4
    # Balance seat and vary game age, term selection, and the live lineup.
    repetition = 0
    t = g.Table(split, index, seat, repetition)
    for directory in (g.PARENT, TRADE_RUN):
        with closing(
            sqlite3.connect(
                (directory / "boards.sqlite").as_uri() + "?mode=ro", uri=True
            )
        ) as db:
            if db.execute("select 1 from boards where fp=?", (t.fp,)).fetchone():
                raise ValueError("Held-out layout overlaps a previous run")
    styles = [et.STYLES[(index // 4 + p) % 3] for p in range(4)]
    turn = (12, 36, 60)[index // 4 % 3]
    while True:
        status, menu = t.advance()
        if status != "trade":
            # Same layout and target seat; resample only the episode if it ended early.
            repetition += 1
            if repetition > 32:
                raise ValueError(
                    f"No eligible root at board {index}, turn target {turn}"
                )
            t = g.Table(split, index, seat, repetition)
            continue
        options, gains = menu
        w = t.window
        if (
            w.role == "offer"
            and w.owner == seat
            and t.state["turns"] >= turn
            and len(options) > 1
        ):
            if panel == "mutual":
                action = mutual_offer(t, seat)
                if action is None:
                    t.choose(
                        options[heuristic(w, options, gains, t.state, styles[seat])]
                    )
                    continue
            elif (index // 4 + seat) % 2 == 0:
                action = options[1]
            else:
                hand = t.state["hand"][seat]
                # An affordable exact proposal outside the generator's shortlist.
                legal = [
                    Action("offer", tuple(map(int, d)))
                    for d in BUNDLES
                    if np.all(hand + d >= 0)
                    and Action("offer", tuple(d)) not in options
                ]
                if not legal:
                    t.choose(options[0])
                    continue
                action = legal[seed(SPLIT, index, "terms") % len(legal)]
            break
        t.choose(options[heuristic(w, options, gains, t.state, styles[w.seat])])
    return t, options, action, styles, repetition


@torch.inference_mode()
def validate(index, panel="mixed"):
    t, options, action, styles, repetition = validation_root(index, panel)
    seat = t.window.owner
    start = time.monotonic()
    pred = et.evaluate(t, action)
    latency = time.monotonic() - start
    reference = reference_pairs(t, action, styles)
    actual = et.summarize(reference)
    return dict(
        board=index,
        fingerprint=t.fp,
        episode=t.episode,
        repetition=repetition,
        seat=seat + 1,
        turn=int(t.state["turns"]),
        decision=t.decisions,
        styles=styles,
        delta=action.delta,
        outside_shortlist=action not in options,
        evaluation_seconds=latency,
        prediction=pred,
        reference=actual,
        terminal_reference_pairs=reference,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boards", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--panel", choices=("mixed", "mutual"), default="mixed")
    args = ap.parse_args()
    split = SPLIT if args.panel == "mixed" else SPLIT + "-mutual"
    args.out = args.out or g.PARENT.parent / split
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers, initializer=g.initialize) as pool:
        rows = []
        for r in pool.map(partial(validate, panel=args.panel), range(args.boards)):
            atomic(args.out / f"board-{r['board']:04d}.json", r)
            rows.append(r)
    if len(set(r["fingerprint"] for r in rows)) != len(rows):
        raise ValueError("Duplicate validation board")

    def values(key, field):
        return np.array([[s[field] for s in r[key]["seats"]] for r in rows])

    def mae(field):
        return float(
            np.abs(values("prediction", field) - values("reference", field)).mean()
        )

    predicted = np.array([r["prediction"]["original_closed"] for r in rows])
    observed = np.array([r["reference"]["original_closed"] for r in rows])
    effect = values("reference", "change")
    predicted_effect = values("prediction", "change")
    results = dict(
        split=split,
        offer_selection=args.panel,
        board_checkpoint_sha256=g.BOARD_HASH,
        boards=len(rows),
        layout_overlap=0,
        outside_shortlist=sum(r["outside_shortlist"] for r in rows),
        estimate_pairs=sum(r["prediction"]["completed_pairs"] for r in rows),
        reference_pairs=sum(r["reference"]["completed_pairs"] for r in rows),
        worlds_per_prediction=et.WORLDS,
        worlds_per_reference=64,
        estimate_seconds_median_p95=np.quantile(
            [r["evaluation_seconds"] for r in rows], [0.5, 0.95]
        ).tolist(),
        pass_win_mae=mae("pass_win"),
        offer_win_mae=mae("offer_win"),
        win_change_mae=mae("change"),
        always_zero_change_mae=float(np.abs(effect).mean()),
        original_closed_predicted=float(predicted.mean()),
        original_closed_observed=float(observed.mean()),
        original_closed_mae=float(np.abs(predicted - observed).mean()),
        counter_closed_predicted=np.mean(
            [r["prediction"]["counter_closed"] for r in rows]
        ).item(),
        counter_closed_observed=np.mean(
            [r["reference"]["counter_closed"] for r in rows]
        ).item(),
        by_seat_change_bias=(predicted_effect - effect).mean(axis=0).tolist(),
    )
    atomic(args.out / "summary.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
