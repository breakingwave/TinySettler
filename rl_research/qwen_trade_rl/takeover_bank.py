"""Prepare search-confirmed takeover positions plus a representative training mixture."""

import argparse
import math
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from .critical_positions import DISCOVERY_WORLDS, VERIFICATION_WORLDS, OUT, evaluate
from rl_research.procedural.protocol import digest as data_digest
from .positions import ARCHIVE, RUN, atomic, game, read, rows


def gain(record, domain):
    a, b = record[domain]
    seat = record["seat"]
    return (a.count(seat) - b.count(seat)) / len(a)


def bank_rows(data):
    pool = defaultdict(list)
    for b, r in rows(data, "train"):
        pool[b["layout"], r["role"] == "board"].append((b, r))
    # Two board and two negotiation choices per layout. Prefer distinct phases.
    selected = []
    for choices in pool.values():
        first = choices[0]
        other = next(
            (row for row in choices[1:] if row[1]["phase"] != first[1]["phase"]),
            choices[1],
        )
        selected.extend((first, other))
    return selected


def measure(pool, selected, domain, worlds, cache):
    todo = [
        row for row in selected if domain not in cache.get(row[1]["prompt_hash"], {})
    ]
    fn = partial(evaluate, domains=((domain, worlds),))
    for i, row in enumerate(pool.map(fn, todo)):
        h = row["prompt_hash"]
        cache[h] = dict(cache.get(h, {}), **row)
        atomic(OUT / "bank-cache" / (h + ".json"), cache[h])
        if (i + 1) % 100 == 0:
            print(domain, i + 1, len(todo), flush=True)


def independent_recheck(pool, selected, cache, confirmed):
    by_hash = {r["prompt_hash"]: (b, r) for b, r in selected}
    ranked = sorted(confirmed, key=lambda row: -row["confirmed_gap"])
    chosen, boards = [], set()
    for row in ranked:
        if row["layout"] in boards:
            continue
        chosen.append(row)
        boards.add(row["layout"])
        if len(chosen) == 12:
            break
    measure(pool, [by_hash[row["root"]] for row in chosen], "recheck", 128, cache)
    results = []
    for row in chosen:
        rec = cache[row["root"]]
        wins = [winners.count(row["seat"]) for winners in rec["recheck"]]
        i = row["chosen"]
        results.append(
            dict(
                root=row["root"],
                board=row["board"],
                seat=row["seat"],
                actions=row["actions"],
                chosen=i,
                wins=wins,
                worlds=128,
                gap=(wins[i] - wins[1 - i]) / 128,
            )
        )
    return results


def prepare(extension=False):
    data = read(RUN / "prepared-balanced.json")
    exclude = {b["layout"] for part in ("pilot", "dev") for b in data[part]}
    exclude.update(b["sha256"] for b in read(ARCHIVE)["boards"])
    selected = bank_rows(data)
    if extension:
        prior = {r["prompt_hash"] for _, r in selected}
        selected = [
            (b, r) for b, r in rows(data, "train") if r["prompt_hash"] not in prior
        ]
    if any(b["layout"] in exclude for b, r in selected):
        raise ValueError("Training split overlaps evaluation")
    cache = {}
    for folder in ("roots", "bank-cache"):
        for path in (OUT / folder).glob("*.json"):
            rec = read(path)
            h = rec["prompt_hash"]
            cache[h] = dict(cache.get(h, {}), **rec)
    with ProcessPoolExecutor(5, initializer=game.initialize) as pool:
        measure(pool, selected, "discover", DISCOVERY_WORLDS, cache)
        strata = defaultdict(list)
        for b, r in selected:
            strata[r["phase"], r["role"] == "board"].append((b, r))
        finalists = []
        for group in strata.values():
            ranked = sorted(
                group,
                key=lambda row: -abs(gain(cache[row[1]["prompt_hash"]], "discover")),
            )
            finalists.extend(ranked[: math.ceil(len(group) / 4)])
        measure(pool, finalists, "verify", VERIFICATION_WORLDS, cache)
    critical = []
    sensitive = {}
    for b, r in finalists:
        rec = cache[r["prompt_hash"]]
        sgn = 1 if gain(rec, "discover") >= 0 else -1
        pairs = [
            sgn * (int(x == b["seat"]) - int(y == b["seat"]))
            for x, y in zip(*rec["verify"], strict=True)
        ]
        won, lost = pairs.count(1), pairs.count(-1)
        n = won + lost
        if n / len(pairs) >= 0.25:
            sensitive[r["prompt_hash"]] = n / len(pairs)
        p = sum(math.comb(n, k) for k in range(won, n + 1)) / 2**n
        if (won - lost) / len(pairs) >= 0.05 and p <= 0.10:
            critical.append(
                dict(
                    root=r["prompt_hash"],
                    board=b["board"],
                    layout=b["layout"],
                    seat=b["seat"],
                    role=r["role"],
                    phase=r["phase"],
                    actions=rec["labels"],
                    chosen=0 if sgn > 0 else 1,
                    discovery_gap=abs(gain(rec, "discover")),
                    confirmed_gap=(won - lost) / len(pairs),
                    discordant=[won, lost],
                    one_sided_p=p,
                )
            )
    # Keep each update seat-balanced and fill four places from the targeted pool.
    # Independently confirmed effect comes first, then confirmed outcome sensitivity.
    rng = random.Random(713044)
    priority = {r["root"] for r in critical}
    strata = defaultdict(list)
    for b, r in selected:
        h = r["prompt_hash"]
        tier = (
            "direction"
            if h in priority
            else "sensitivity"
            if h in sensitive
            else "ordinary"
        )
        strata[b["seat"], tier].append((b["layout"], h))
    for group in strata.values():
        rng.shuffle(group)
    batches = []
    while True:
        batch = []
        seen = set()
        seats = [0] * 4

        def take(seat, order):
            for tier in order:
                group = strata[seat, tier]
                for i, (board, h) in enumerate(group):
                    if board not in seen:
                        group.pop(i)
                        batch.append(h)
                        seen.add(board)
                        seats[seat] += 1
                        return True
            return False

        def remaining_weight(seat):
            n = len(strata[seat, "direction"]) + len(strata[seat, "sensitivity"])
            return n / (1 + seats[seat])

        for _ in range(4):
            for seat in sorted(range(4), key=remaining_weight, reverse=True):
                if seats[seat] < 2 and take(seat, ("direction", "sensitivity")):
                    break
            else:
                break
        for seat in range(4):
            for _ in range(2 - seats[seat]):
                take(seat, ("ordinary", "direction", "sensitivity"))
        if len(batch) != 8:
            break
        batches.append(batch)
    with ProcessPoolExecutor(5, initializer=game.initialize) as pool:
        recheck = independent_recheck(pool, selected, cache, critical)
    path = OUT / ("training-extension.json" if extension else "training-plan.json")
    atomic(
        path,
        dict(
            batches=batches,
            root_bank=len(selected),
            layouts=len({b["layout"] for b, r in selected}),
            confirmed=sorted(critical, key=lambda r: -r["confirmed_gap"]),
            verified_sensitive=sensitive,
            independent_recheck=recheck,
            selection_rule="Four targeted and four ordinary positions while available, with two per seat and eight distinct layouts. Allocate targeted slots in proportion to remaining stock, giving preference within each seat to confirmed direction. Sample without replacement.",
            finalists=len(finalists),
            prepared_digest=data_digest(data),
            overlap=0,
        ),
    )
    print(
        "screened",
        len(selected),
        "finalists",
        len(finalists),
        "confirmed",
        len(critical),
        "updates",
        len(batches),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension", action="store_true")
    prepare(parser.parse_args().extension)
