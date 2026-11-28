"""Compare complete trade pilots on the same layouts, seats, streams and frozen opponents."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from rl_research.procedural.protocol import atomic, read, sha
from . import layout
from .collect_kimi_trades import default_out, PREFIX, panel


def check(ok, message):
    if not ok:
        raise ValueError(message)


def visible_hands(prompt):
    fields = re.findall(r"resources \[([^\]]+)\]", prompt)
    names = [k.lower() for k in layout.R]
    hands = []
    for field in fields:
        cards = dict(re.findall(r"(\w+)=(\d+)", field))
        check(set(cards) == set(names), "A resource hand is incomplete")
        hands.append([int(cards[k]) for k in names])
    check(len(hands) == 4, "Expected four visible resource hands")
    return hands


def inspect_run(out):
    release = out / "qwen3-export"
    result = read(release / "summary.json")
    fixtures = {g["fixture"]: g for g in read(release / "games.json")}
    games = {name: read(out / "kimi" / (name + ".json")) for name in fixtures}
    decisions = {}
    counts = Counter()
    with gzip.open(release / "conversations/pilot.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            name = f"board-{row['board']}-seat-{row['seat']}"
            key = (name, row["event"])
            check(key not in decisions, "Repeated decision")
            decisions[key] = row
    for name, game in games.items():
        check(
            game["status"] == "complete"
            and game["result"]["winner"] == fixtures[name]["outcomes"]["kimi"],
            "Missing terminal result",
        )
        focal = game["result"]["seat"] - 1
        original_outside = False
        outside_counters = {}
        for i, move in enumerate(game["moves"]):
            row = decisions.get((name, i))
            check(
                bool(row) == (move["source"] == "kimi"),
                "Teacher decision coverage differs",
            )
            if row:
                hands = visible_hands(row["messages"][0]["content"])
                counts["verified_decisions"] += 1
                counts["invalid_direct_attempts"] += sum(
                    r["kind"] in ("invalid_trade", "invalid_trade_format")
                    for r in move["decision"]["rounds"]
                )
            if move["action"] != "trade":
                continue
            kind = move["kind"]
            outside = bool(
                row and row["selected_action_id"] >= len(row["legal_before"])
            )
            if kind == "offer":
                owner = move["seat"]
                original = move["terms"]
                original_outside = outside
                outside_counters = {}
            if kind == "counter":
                outside_counters[move["seat"]] = outside
            if kind == "confirm" and focal in (owner, move["partner"]):
                counts["completed_deals"] += 1
                counts[
                    "completed_as_" + ("proposer" if focal == owner else "recipient")
                ] += 1
                if (
                    move["terms"] == original
                    and focal == owner
                    and original_outside
                    or move["terms"] != original
                    and focal == move["partner"]
                    and outside_counters.get(focal)
                ):
                    counts["completed_on_kimis_off_menu_terms"] += 1
            if not row:
                continue
            counts["action_" + kind] += 1
            if kind not in ("offer", "counter"):
                continue
            delta = move["terms"] if kind == "offer" else [-x for x in move["terms"]]
            check(
                all(a + d >= 0 for a, d in zip(hands[0], delta, strict=True)),
                "Actor could not pay sent terms",
            )
            eligible = hands[1:] if kind == "offer" else [hands[(owner - focal) % 4]]
            funded = any(
                all(a - d >= 0 for a, d in zip(hand, delta, strict=True))
                for hand in eligible
            )
            counts[("payable_" if funded else "unpayable_") + kind] += 1
            counts["off_menu_" + kind] += int(outside)
            if row.get("trade_action"):
                cmd = row["trade_action"]
                from_cards = [
                    cmd["receive"].count(r.lower()) - cmd["give"].count(r.lower())
                    for r in layout.R
                ]
                check(
                    cmd["action"] == kind and from_cards == delta and funded,
                    "Exact action failed independent resource check",
                )
                counts["verified_direct_" + kind] += 1
    check(
        counts["verified_decisions"] == result["teacher_decisions"],
        "Wrong decision count",
    )
    return games, dict(
        wins=result["wins"]["kimi_wins"],
        games=len(games),
        counts=dict(counts),
        tool_calls=result["counts"].get("trade_tool_calls", 0),
        valid_previews=result["counts"].get("valid_trade_calls", 0),
        tool_errors=result["counts"].get("trade_tool_errors", 0),
        qwen_targets=result["counts"]["assistant_targets"],
        teacher_usd=result["pilot_or_corpus_usd"],
        projected_480_usd=result["projected_480_usd"],
    )


def compare(before, after):
    old, new = (read(p / "manifest.json") for p in (before, after))
    check(
        new["matched_manifest_sha256"] == sha(before / "manifest.json"),
        "Original manifest mismatch",
    )
    for key in (
        "boards",
        "checkpoint_sha256",
        "trade_head_sha256",
        "engine_sha256",
        "open_resources",
        "llms",
        "split",
    ):
        check(old[key] == new[key], "Unmatched " + key)
    a, first = inspect_run(before)
    b, second = inspect_run(after)
    check(a.keys() == b.keys(), "Unpaired games")
    paired = Counter()
    fixtures = []
    for name in sorted(a):
        check(
            sha(before / "ppo" / (name + ".json"))
            == sha(after / "ppo" / (name + ".json")),
            "PPO control changed",
        )
        x, y = a[name], b[name]
        for action in (layout.ROLL, layout.BUY):
            left = [m["chance"] for m in x["moves"] if m["action"] == action]
            right = [m["chance"] for m in y["moves"] if m["action"] == action]
            n = min(len(left), len(right))
            check(left[:n] == right[:n], "Unmatched live dice/deck")
        old_result, new_result = x["result"], y["result"]
        seat = old_result["seat"]
        old_win = old_result["winner"] == seat
        new_win = new_result["winner"] == seat
        paired[
            "both_won"
            if old_win and new_win
            else "old_only"
            if old_win
            else "new_only"
            if new_win
            else "neither_won"
        ] += 1
        fixtures.append(
            dict(
                fixture=name,
                seat=seat,
                before_winner=old_result["winner"],
                after_winner=new_result["winner"],
                before_points=old_result["points"][seat - 1],
                after_points=new_result["points"][seat - 1],
            )
        )
    return dict(
        before=first,
        after=second,
        paired_wins=dict(paired),
        fixtures=fixtures,
        definitions=dict(
            off_menu="Final exact terms absent from that decision's displayed suggestions.",
            payable="The actor holds the offered cards and at least one eligible partner holds the entire requested bundle.",
            completed_on_kimis_off_menu_terms="A confirmed transfer used the exact off-menu terms Kimi issued as proposer or counterparty.",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--before", type=Path, default=panel.RESULTS / (PREFIX + "pilot")
    )
    parser.add_argument("--after", type=Path, default=default_out("pilot"))
    args = parser.parse_args()
    result = compare(args.before, args.after)
    atomic(args.after / "comparison.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
