"""Compare the three paired Kimi Low panels using saved games and Sail receipts."""
import csv
from itertools import combinations
import json
from statistics import mean

from rl_research.t4_backend.layout import BUY, ROLL
from . import run as duel
from .kimi_guide_panel import BASELINE, REUSED, OUT

LABELS = {"original": "Original", "guide-only": "Guide only", "assisted": "Guide + PPO setup and tools"}


def summarize():
    new = duel.read(OUT / "verified.json")
    original = duel.read(BASELINE / "verified.json")["games"]
    rates = duel.read(BASELINE / "usage.json")["rates_per_million"]
    keys = [(board, seat) for board in range(1, 6) for seat in (0, 1)]
    games = {}
    all_ids = set()
    for arm, records in {"original": original, "guide-only": new["guide-only"], "assisted": new["assisted"]}.items():
        lookup = {(r["board"], r["kimi_seat"]): r for r in records}
        assert set(lookup) == set(keys) and len(records) == len(keys)
        for board, seat in keys:
            row = lookup[board, seat]
            name = f"board-{board}-actor-kimi-seat-{seat}"
            reused = (arm, board, seat) == ("assisted", 2, 0)
            directory = BASELINE if arm == "original" else REUSED if reused else OUT / arm / name
            game = duel.read(directory / (name + ".json"))
            choices = [m for m in game["moves"] if m["source"] == "kimi"]
            assert len(choices) == row["kimi_choices"]
            ids = [rid for m in choices for rid in m.get("response_ids",[m["response_id"]])]
            assert len(set(ids)) == len(ids) and not all_ids.intersection(ids)
            all_ids.update(ids)
            if arm == "original":
                usage = [m["usage"] for m in choices]
            else:
                receipts = [duel.read(path) for path in (directory / "responses").glob("*.json")]
                assert set(ids) == {r["id"] for r in receipts} and len(ids) == len(receipts)
                usage = [r["usage"] for r in receipts if r["usage"] is not None]
            inp = sum(u["input_tokens"] for u in usage)
            cached = sum((u.get("input_tokens_details") or {}).get("cached_tokens",0) for u in usage)
            out = sum(u["output_tokens"] for u in usage)
            cost = ((inp-cached)*rates["uncached_input"] + cached*rates["cached_input"] + out*rates["output"])/1e6
            games[arm,board,seat] = dict(arm=arm, board=board, seat=seat+1, kimi=row["kimi_points"], ppo=row["ppo_points"],
                winner="Kimi" if row["winner"] == "kimi" else "PPO" if row["winner"] == "actor" else row["winner"],
                margin=row["kimi_points"]-row["ppo_points"], settlements=row["settlements_built"],
                cities=row["scoring"]["kimi"]["cities"], decisions=len(choices), consultations=sum(bool(m.get("planning")) for m in choices),
                requests=len(ids), input_tokens=inp, cached_tokens=cached, output_tokens=out, cost_usd=cost, reused=reused,
                dice=[m["chance"] for m in game["moves"] if m["move"] == ROLL],
                deck=[m["chance"] for m in game["moves"] if m["move"] == BUY])
    for board in range(1, 6):
        for name in ("dice", "deck"):
            streams = [g[name] for g in games.values() if g["board"] == board]
            longest = max(streams, key=len)
            assert all(seq == longest[:len(seq)] for seq in streams)
    for g in games.values():
        g.pop("dice")
        g.pop("deck")
    def aggregate(rows):
        return dict(wins=sum(g["winner"] == "Kimi" for g in rows), losses=sum(g["winner"] == "PPO" for g in rows),
                    mean_margin=mean(g["margin"] for g in rows), mean_points=mean(g["kimi"] for g in rows),
                    settlements=sum(g["settlements"] for g in rows), cities=sum(g["cities"] for g in rows),
                    decisions=sum(g["decisions"] for g in rows), consultations=sum(g["consultations"] for g in rows),
                    cost_usd=sum(g["cost_usd"] for g in rows), requests=sum(g["requests"] for g in rows))
    totals = {a:aggregate([games[a,b,s] for b,s in keys]) for a in LABELS}
    assert abs(totals["original"]["cost_usd"] - duel.read(BASELINE / "usage.json")["cost_usd"]) < 0.00001
    paired = {}
    for a,b in combinations(LABELS,2):
        diffs = [games[b,k,s]["margin"]-games[a,k,s]["margin"] for k,s in keys]
        paired[f"{b} vs {a}"] = dict(better=sum(v>0 for v in diffs), equal=diffs.count(0), worse=sum(v<0 for v in diffs),
                                      mean_margin_change=mean(diffs))
    fresh = sum(g["cost_usd"] for g in games.values() if g["arm"] != "original" and not g["reused"])
    with (OUT/"paired-games.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=next(iter(games.values())).keys())
        writer.writeheader()
        writer.writerows(games.values())
    report = dict(totals=totals, matched_margin_changes=paired, new_inference_usd=fresh,
                  pooled=aggregate(list(games.values())), games=list(games.values()))
    (OUT/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="games"},indent=2))
    for b,s in keys:
        print(b,s+1,*[f"{games[a,b,s]['kimi']}-{games[a,b,s]['ppo']}" for a in LABELS])


if __name__ == "__main__":
    summarize()
