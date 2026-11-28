"""Audit takeover-position selectors on training boards with independent paired PPO endings."""

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from rl_research.four_player.trading import candidate_features
from .four_turn import EXPERIMENT
from .positions import ARCHIVE, RUN, atomic, game, panel, read, restore, rows

OUT = RUN.parent / EXPERIMENT / "position-selection"
DISCOVERY_WORLDS = 16
VERIFICATION_WORLDS = 64


def candidates(data, per_stratum):
    chosen, boards = [], set()
    pool = rows(data, "train")
    for slot in range(per_stratum):
        for phase in range(3):
            for is_board in (True, False):
                seat = (slot + phase + int(is_board)) % 4
                options = [
                    (b, r)
                    for b, r in pool
                    if r["phase"] == phase
                    and (r["role"] == "board") == is_board
                    and b["seat"] == seat
                    and b["layout"] not in boards
                ]
                if not options:
                    raise ValueError(
                        "Too few distinct training boards in the requested stratum"
                    )
                chosen.append(options[0])
                boards.add(options[0][0]["layout"])
    return chosen


def critic(m):
    return float(game.BOARD_NET.value(m.table.context(m.seat)).sigmoid().mean())


def top_two(m, menu):
    table = m.table
    embedding = table.context(m.seat)
    if table.window:
        features = candidate_features(
            table.window, m.options, m.gains, m.state, table.history
        )
        logits = table.trade_head(
            embedding.mean(0),
            torch.from_numpy(features),
            torch.ones(len(menu), dtype=torch.bool),
        )
    else:
        logits = game.BOARD_NET.policy(embedding)[0, menu]
    return np.argsort(-logits.flatten().numpy(), kind="stable")[:2].tolist()


@torch.inference_mode()
def evaluate(
    row, domains=(("discover", DISCOVERY_WORLDS), ("verify", VERIFICATION_WORLDS))
):
    b, r = row
    previous = None

    def observe(m, menu):
        nonlocal previous
        if panel.source_for(m, "qwen", menu) == "qwen":
            previous = critic(m)

    m, menu = restore(row, observe=observe)
    if panel.source_for(m, "qwen", menu) != "qwen":
        raise ValueError("Expected a real learner choice")
    value = critic(m)
    ids = top_two(m, menu)
    if len(ids) != 2:
        raise ValueError("Expected two plausible legal moves")
    tests = {}
    for domain, count in domains:
        results = []
        for idx in ids:
            action = menu[idx]
            winners = []
            for j in range(count):
                seed = game.seed(EXPERIMENT, "critical", domain, r["prompt_hash"], j)
                table = m.table.fork(m.seat, seed)
                if table.window is None:
                    table.apply_board(action)
                else:
                    table.choose(m.options[action])
                if game.continue_game(table, ("heuristic",) * 4) != "terminal":
                    raise ValueError("Capped comparison")
                winners.append(table.winner())
            results.append(winners)
        tests[domain] = results
    return dict(
        r,
        board=b["board"],
        layout=b["layout"],
        seat=b["seat"],
        value=value,
        previous=previous,
        spike=abs(value - previous) if previous is not None else 0,
        menu_ids=ids,
        labels=[m.label(menu[i], m.seat) for i in ids],
        **tests,
    )


def evaluate_selectors(records):
    strata = defaultdict(list)
    for row in records:

        def difference(domain):
            a, b = row[domain]
            return (a.count(row["seat"]) - b.count(row["seat"])) / len(a)

        row["discovery_gap"] = difference("discover")
        row["verification_gap"] = difference("verify")
        # With a screening tie, keep PPO's first candidate. Do not use validation to choose its sign.
        row["replicated_gain"] = row["verification_gap"] * (
            1 if row["discovery_gap"] >= 0 else -1
        )
        strata[row["phase"], row["role"] == "board"].append(row)
    def ordering(row):
        return game.seed(EXPERIMENT, "tie", row["prompt_hash"])

    chosen = defaultdict(list)
    for group in strata.values():
        n = len(group) // 4
        chosen["uniform"].extend(sorted(group, key=ordering)[:n])
        chosen["value_spike"].extend(
            sorted(group, key=lambda r: (-r["spike"], ordering(r)))[:n]
        )
        chosen["paired_search"].extend(
            sorted(group, key=lambda r: (-abs(r["discovery_gap"]), ordering(r)))[:n]
        )
    result = {}
    for name, group in chosen.items():
        values = np.array([r["replicated_gain"] for r in group])
        rng = np.random.default_rng(1141)
        means = rng.choice(values, (10000, len(values))).mean(axis=1)
        result[name] = dict(
            roots=len(group),
            verified_gap=values.mean(),
            verified_flip_rate=np.mean(
                [
                    np.mean(
                        [
                            (x == r["seat"]) != (y == r["seat"])
                            for x, y in zip(*r["verify"], strict=True)
                        ]
                    )
                    for r in group
                ]
            ),
            board_interval=np.quantile(means, [0.025, 0.975]).tolist(),
            direct_positive=int((values > 0).sum()),
            zero=int((values == 0).sum()),
            negative=int((values < 0).sum()),
            roots_sha=[r["prompt_hash"] for r in group],
        )
    # Paired across overlapping selections. Resample boards inside each fixed stratum.
    rng = np.random.default_rng(8221)
    search_ids = set(result["paired_search"]["roots_sha"])
    for comparison in ("uniform", "value_spike"):
        other_ids = set(result[comparison]["roots_sha"])
        differences = np.zeros(10000)
        for group in strata.values():
            vals = np.array([r["replicated_gain"] for r in group])
            a = np.array([r["prompt_hash"] in search_ids for r in group])
            b = np.array([r["prompt_hash"] in other_ids for r in group])
            # Stratify also by membership so subgroup sample sizes and overlap stay fixed.
            for sign, subset in [(1, vals[a & ~b]), (-1, vals[b & ~a])]:
                if len(subset):
                    differences += (
                        sign
                        * rng.choice(subset, (10000, len(subset))).sum(axis=1)
                        / len(search_ids)
                    )
        result["search_minus_" + comparison] = dict(
            gap=result["paired_search"]["verified_gap"]
            - result[comparison]["verified_gap"],
            interval=np.quantile(differences, [0.025, 0.975]).tolist(),
        )
    return result


def main(workers, per_stratum):
    data = read(RUN / "prepared-balanced.json")
    frozen = candidates(data, per_stratum)
    excluded = {b["layout"] for split in ("dev", "pilot") for b in data[split]}
    excluded.update(b["sha256"] for b in read(ARCHIVE)["boards"])
    if any(b["layout"] in excluded for b, _ in frozen):
        raise ValueError("Evaluation board in training search")
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    pending = [
        r
        for r in frozen
        if not (OUT / "roots" / (r[1]["prompt_hash"] + ".json")).exists()
    ]
    with ProcessPoolExecutor(workers, initializer=game.initialize) as pool:
        for i, record in enumerate(pool.map(evaluate, pending)):
            atomic(OUT / "roots" / (record["prompt_hash"] + ".json"), record)
            if i % 12 == 0:
                print(i + 1, len(pending), flush=True)
    records = [read(OUT / "roots" / (r["prompt_hash"] + ".json")) for _, r in frozen]
    result = evaluate_selectors(records)
    result.update(
        training_boards=len(records),
        discovery_worlds=DISCOVERY_WORLDS,
        verification_worlds=VERIFICATION_WORLDS,
        overlap=0,
        elapsed_this_invocation=time.monotonic() - start,
    )
    atomic(OUT / "summary.json", result)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if not isinstance(v, dict) or k.startswith("search_minus")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--per-stratum", type=int, default=24)
    a = p.parse_args()
    main(a.workers, a.per_stratum)
