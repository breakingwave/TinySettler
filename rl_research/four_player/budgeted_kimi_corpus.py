"""Collect the frozen corpus with a persistent cross-worker Sail spending limit."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from decimal import Decimal, ROUND_CEILING
import hashlib
import json
import sqlite3
import time
from urllib.error import HTTPError

from . import collect_kimi_trades as collector
from . import llm_panel as panel
from . import trade_game as game
from rl_research.procedural.protocol import atomic, read, writer

OUT = collector.default_out("corpus")
DB = OUT / "spend.sqlite"
original = panel.sail.request
original_round = panel.kimi_round


def input_hash(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def queued_round(messages, count, final, identity, out, *args, **kwargs):
    # Reuse the exact earlier reply even if its queue differs from the new default.
    tier = preferred_queue
    for key in saved_inputs.get(input_hash(messages), ()):
        stored = read(out / "kimi-requests" / (key + ".json"))
        if panel.digest(json.dumps([identity, stored], sort_keys=True)) == key:
            tier = stored["service_tier"]
            break
    panel.sail.CONFIG["service_tier"] = tier
    return original_round(messages, count, final, identity, out, *args, **kwargs)


class FundsStop(RuntimeError):
    pass


def microdollars(tokens, price):
    return int((Decimal(tokens) * Decimal(str(price))).to_integral_value(rounding=ROUND_CEILING))


def guarded_request(path, body, key):
    # Charge uncached input at its full rate and reserve the entire output allowance.
    # UTF-8 bytes plus template overhead conservatively bound tokens for these text requests.
    input_bound = len(json.dumps(body, ensure_ascii=True).encode()) + 8192
    estimate = microdollars(input_bound, rates["input"]) + microdollars(body["max_output_tokens"], rates["output"])
    with closing(sqlite3.connect(DB, timeout=60)) as db:
        db.execute("begin immediate")
        prior = db.execute("select cost from charges where id=?", (key,)).fetchone()
        spent, cap, stopped = db.execute("select used,cap,stopped from budget").fetchone()
        if stopped:
            raise FundsStop("Account or collection budget reached")
        if prior is None:
            if spent + estimate > cap:
                db.execute("update budget set stopped=1")
                db.commit()
                raise FundsStop("Stopped before the next full request reservation")
            db.execute("insert into charges values (?, ?, 0)", (key, estimate))
            db.execute("update budget set used=used+?", (estimate,))
        db.commit()
    delay = 30
    while True:
        try:
            receipt = original(path, body, key)
            break
        except HTTPError as exc:
            details = exc.read(8192).decode(errors="replace").lower()
            print(f"Sail HTTP {exc.code} for {key[:12]}: {details[:400]}", flush=True)
            if exc.code == 402 or any(word in details for word in ("insufficient credit","insufficient_quota","credit balance","insufficient balance","out of credits")):
                with closing(sqlite3.connect(DB, timeout=60)) as db, db:
                    db.execute("update budget set stopped=1")
                raise FundsStop("Sail reports insufficient credits") from exc
            if exc.code != 503 or "model_capacity_unavailable" not in details:
                raise
        time.sleep(delay)
        delay = min(delay * 2, 600)
        with closing(sqlite3.connect(DB, timeout=60)) as db:
            if db.execute("select stopped from budget").fetchone()[0]:
                raise FundsStop("Collection was stopped during provider backoff")
    u = receipt["usage"]
    total = u["input_tokens"]
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
    assert 0 <= cached <= total <= input_bound and 0 <= u["output_tokens"] <= body["max_output_tokens"]
    actual = sum(microdollars(n, rates[k]) for n,k in ((total-cached,"input"),(cached,"cached_input"),(u["output_tokens"],"output")))
    with closing(sqlite3.connect(DB, timeout=60)) as db, db:
        db.execute("begin immediate")
        reserved = db.execute("select cost from charges where id=?", (key,)).fetchone()[0]
        db.execute("update budget set used=used+?", (actual-reserved,))
        db.execute("update charges set cost=?,settled=1 where id=?", (actual,key))
    return receipt


def initialize(prices, directory, queue, previous):
    global rates, OUT, DB, preferred_queue, saved_inputs
    OUT = directory
    DB = OUT / "spend.sqlite"
    rates = prices
    game.initialize()
    panel.sail.request = guarded_request
    preferred_queue, saved_inputs = queue, previous
    if queue != "asap":
        panel.kimi_round = queued_round


def play(job):
    board, seat, manifest = job
    with closing(sqlite3.connect(DB)) as db:
        if db.execute("select stopped from budget").fetchone()[0]:
            return None
    try:
        return collector.run_game(board, seat, "kimi", manifest, OUT)
    except FundsStop:
        return None
    except HTTPError as exc:
        raise RuntimeError(f"Sail HTTP {exc.code} on board {board['index']}, seat {seat + 1}") from None


def main():
    global OUT, DB
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-usd", type=Decimal, required=True)
    ap.add_argument("--panel", choices=("corpus", "ppo-opening", "trade-aware-100"), default="corpus")
    ap.add_argument("--queue", choices=("asap","balanced"), default="asap")
    ap.add_argument("--drain-only", action="store_true", help="Only advance named, already-started games before the saved stop time")
    ap.add_argument("--workers", type=int, choices=range(1,9), default=8)
    args = ap.parse_args()
    old_db = collector.default_out("corpus") / "spend.sqlite"
    OUT = collector.default_out(args.panel)
    DB = OUT / "spend.sqlite"
    cap = int(args.cap_usd * 1000000)
    assert 0 < cap <= 274000000
    if args.panel in ("ppo-opening","trade-aware-100"):
        with closing(sqlite3.connect(old_db.as_uri()+"?mode=ro", uri=True)) as old:
            spent, stopped = old.execute("select used,stopped from budget").fetchone()
            assert stopped and spent + cap <= 274000000
        if args.panel == "trade-aware-100":
            previous_db = collector.default_out("ppo-opening") / "spend.sqlite"
            with closing(sqlite3.connect(previous_db.as_uri()+"?mode=ro",uri=True)) as old:
                previous, stopped = old.execute("select used,stopped from budget").fetchone()
                assert stopped and spent + previous + cap <= 274000000
    with writer(OUT / ".kimi.lock"):
        _, manifest = collector.fixtures(args.panel)
        selection = OUT / "selected-boards.json"
        if selection.is_file():
            selected = set(read(selection))
            manifest["boards"] = [b for b in manifest["boards"] if b["index"] in selected]
            assert len(manifest["boards"]) == len(selected)
        assert manifest == read(OUT / "manifest.json")
        pilot = read(collector.default_out("pilot") / "manifest.json")
        for key in ("checkpoint_sha256","trade_head_sha256","llms","trade_protocol","open_resources"):
            assert pilot[key] == manifest[key]
        price = next(m for m in original("/models")["data"] if m["id"] == panel.KIMI)
        tier = panel.sail.CONFIG["service_tier"]
        catalog = price["pricing_usd_per_million_tokens"]
        prices = catalog[args.queue]
        assert 0 <= prices["cached_input"] <= prices["input"] and prices["output"] > 0
        tariff = dict(model=panel.KIMI,tier=tier,source=panel.sail.BASE+"/models",usd_per_million=catalog[tier])
        if (OUT/"pricing.json").exists():
            assert read(OUT/"pricing.json") == tariff
        else:
            atomic(OUT/"pricing.json",tariff)
        previous = {}
        if args.queue != tier:
            if (OUT/"pricing-by-tier.json").is_file():
                assert read(OUT/"pricing-by-tier.json") == catalog
            atomic(OUT/"pricing-by-tier.json", catalog)
            for f in sorted((OUT/"kimi-receipts").glob("*.json")):
                body = read(OUT/"kimi-requests"/f.name)
                previous.setdefault(input_hash(body["input"]), []).append(f.stem)
        with closing(sqlite3.connect(DB, timeout=60)) as db, db:
            db.execute("create table if not exists budget(used integer,cap integer,stopped integer)")
            db.execute("create table if not exists charges(id text primary key,cost integer,settled integer)")
            if db.execute("select count(*) from budget").fetchone()[0]==0:
                assert not any((OUT/"kimi-receipts").glob("*.json"))
                db.execute("insert into budget values (0,?,0)",(cap,))
            assert db.execute("select cap from budget").fetchone()[0] == cap
        # Precommit ordering independent of wins, mixing splits if funds run short.
        boards = sorted(manifest["boards"],key=lambda b: hashlib.sha256(("corpus-order-"+b["sha256"]).encode()).digest())
        drain = read(OUT/"drain-window.json") if args.drain_only else None
        with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(prices,OUT,args.queue,previous)) as pool:
            pending = []
            for board in boards:
                for seat in board["seats"]:
                    save = OUT/"kimi"/f"board-{board['index']}-seat-{seat+1}.json"
                    if drain and (time.time() >= drain["deadline"] or save.stem not in drain["fixtures"] or not save.is_file()):
                        continue
                    if not save.exists() or read(save)["status"]=="running":
                        pending.append(pool.submit(play,(board,seat,manifest)))
            for job in as_completed(pending):
                try:
                    result = job.result()
                except Exception as exc:
                    print("Fixture error",type(exc).__name__,str(exc),flush=True)
                    continue
                if result:
                    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
