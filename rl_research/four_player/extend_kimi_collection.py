"""Extend the verified 65-game Kimi corpus by exactly 100 teacher games."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import ssl
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import quote

from . import budgeted_kimi_corpus as budget
from . import collect_kimi_trades as collector
from rl_research.procedural.protocol import atomic, read, sha, writer

BASE = collector.default_out("trade-aware-100")
OUT = collector.default_out("trade-aware-165")
LEDGER = BASE / "spend.sqlite"


def priority(board):
    return hashlib.sha256(("corpus-order-" + board["sha256"]).encode()).digest()


def prepare():
    _, manifest = collector.fixtures("trade-aware-100")
    assert manifest == read(BASE / "manifest.json")
    _, pool = collector.fixtures("ppo-opening")
    used = {b["sha256"] for b in manifest["boards"]}
    extra = []
    for split, count in (("train", 23), ("validation", 3), ("test", 7)):
        candidates = sorted((b for b in pool["boards"] if b["partition"] == split and b["sha256"] not in used), key=priority)
        assert len(candidates) >= count
        extra.extend(candidates[:count])
    # Keep 46 training, 6 validation and 13 test fixtures on additional boards.
    extra[-1] = dict(extra[-1], seats=extra[-1]["seats"][:1])
    manifest["boards"] += extra
    assert len({b["sha256"] for b in manifest["boards"]}) == 83
    assert sum(len(b["seats"]) for b in manifest["boards"]) == 165
    OUT.mkdir(exist_ok=True)
    with writer(OUT / ".manifest.lock"):
        if (OUT / "manifest.json").exists():
            assert read(OUT / "manifest.json") == manifest
        else:
            atomic(OUT / "manifest.json", manifest)
        completed = sorted(f.name for f in (BASE / "kimi").glob("board*.json") if read(f)["status"] in ("complete","truncated"))
        assert len(completed) == 65 and completed == sorted(f.name for f in (BASE/"verified-first-65"/"kimi").glob("board*.json"))
        atomic(OUT/"baseline-games.json", completed)
        for name in ("kimi", "ppo", "kimi-requests", "kimi-receipts"):
            (OUT / name).mkdir(exist_ok=True)
            for f in (BASE / name).glob("*.json"):
                target = OUT / name / f.name
                if not target.exists():
                    os.link(f, target)
        for name in ("pricing.json", "pricing-by-tier.json"):
            assert not (OUT/name).exists() or read(OUT/name) == read(BASE/name)
            atomic(OUT/name, read(BASE/name))
    print("Prepared 165 fixtures with 65 saved games", flush=True)


def background_transport(path, body, wire_key):
    journal = OUT / "sail-jobs" / (wire_key + ".json")
    if journal.exists():
        job = read(journal)
    else:
        response = budget.panel.sail.open_request(path, body, wire_key, timeout=60)
        with response:
            job = json.load(response)
        if not job.get("id"):
            raise RuntimeError("Sail returned no job ID")
        atomic(journal, job)
    delay = 2
    while job.get("status") in ("queued","in_progress","pending","running"):
        time.sleep(delay)
        delay = min(30, delay * 2)
        try:
            job = budget.panel.sail.request_unwrapped("/responses/" + quote(job["id"], safe=""))
        except HTTPError as exc:
            if exc.code in (408,429,500,502,503,504):
                continue
            raise
        except (TimeoutError, URLError):
            continue
        atomic(journal, job)
    if job.get("status") not in ("completed","incomplete"):
        raise RuntimeError("Sail job ended with " + str(job.get("status")) + ": " + str(job.get("error"))[:250])
    return job


def check_balance():
    # A shared five-minute cache keeps the balance check light across workers.
    cache = OUT/"account-balance.json"
    if cache.exists() and time.time()-cache.stat().st_mtime < 300:
        return
    req = Request("https://api.sailresearch.com/v2/usage/summary?range=24h",
                  headers={"Authorization": "Bearer " + budget.panel.sail.api_key()})
    with urlopen(req, timeout=25, context=ssl.create_default_context(cafile="/etc/ssl/cert.pem")) as response:
        usage = json.load(response)
    if not usage.get("available") or usage.get("balance_unavailable") or usage.get("balance") is None:
        raise RuntimeError("Sail balance unavailable")
    available = usage["balance"] / 100
    with closing(sqlite3.connect(LEDGER, timeout=60)) as db, db:
        pending = db.execute("select coalesce(sum(cost),0)/1e6 from charges where settled=0").fetchone()[0]
        if available <= pending + 1:
            db.execute("update budget set stopped=1")
            db.commit()
            raise budget.FundsStop("Sail balance approaches open request reservations")
    atomic(cache, {"checked_at":time.time(), "balance_usd":available, "reserved_usd":pending})


def background_request(path, body, key):
    # Retain the canonical teacher request for exact replay. The transport-only
    # flag and its separate reservation distinguish it from old foreground calls.
    check_balance()
    tier = body["service_tier"]
    budget.rates = queue_tariffs[tier]
    attempt = 1
    while True:
        wire_key = hashlib.sha256(f"{tier}-background-{attempt}/{key}".encode()).hexdigest()
        saved = OUT/"sail-jobs"/(wire_key+".json")
        if not saved.is_file():
            break
        job = read(saved)
        if job.get("status") != "failed" or (job.get("usage") or {}).get("total_tokens") != 0:
            break
        settle_failed(wire_key)
        attempt += 1
    wire_body = dict(body, background=True)
    try:
        result = budget.guarded_request(path, wire_body, wire_key)
    except RuntimeError:
        if saved.is_file():
            job = read(saved)
            if job.get("status") == "failed" and (job.get("usage") or {}).get("total_tokens") == 0:
                settle_failed(wire_key)
        raise
    (OUT/"last-success").touch()
    return result


def settle_failed(wire_key):
    # Only called on a persisted provider-declared terminal failure with zero tokens.
    with closing(sqlite3.connect(LEDGER, timeout=60)) as db, db:
        db.execute("begin immediate")
        row = db.execute("select cost from charges where id=? and settled=0", (wire_key,)).fetchone()
        if row:
            db.execute("update budget set used=used-?", row)
            db.execute("update charges set settled=1,cost=0 where id=?", (wire_key,))


def locked_teacher_game(board, seat, arm, manifest, out):
    import fcntl
    fixture = f"board-{board['index']}-seat-{seat+1}"
    lockfile = OUT/".fixture-locks"/fixture
    lockfile.parent.mkdir(exist_ok=True)
    with lockfile.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        extra = OUT/"other-queue-receipts"/(fixture+".json")
        if extra.exists():
            for key in read(extra):
                if (OUT/"kimi-receipts"/(key+".json")).exists():
                    body = read(OUT/"kimi-requests"/(key+".json"))
                    keys = budget.saved_inputs.setdefault(budget.input_hash(body["input"]),[])
                    if key not in keys:
                        keys.append(key)
        return budget.panel.play(board,seat,arm,manifest,collector.g.BOARD_NET,out)


def initialize(prices, previous):
    global queue_tariffs
    queue_tariffs = read(OUT/"pricing-by-tier.json")
    tier = "balanced"
    probe = OUT/"flex-decision.json"
    if probe.exists() and not (OUT/"last-success").exists():
        key = read(probe)["request"]
        if (OUT/"kimi-receipts"/(key+".json")).exists():
            atomic(OUT/"verified-working-queue.json",{"queue":"flex","receipt":key})
    if (OUT/"verified-working-queue.json").exists():
        tier = read(OUT/"verified-working-queue.json")["queue"]
    budget.initialize(queue_tariffs[tier], OUT, tier, previous)
    budget.DB = LEDGER
    collector.run_game = locked_teacher_game
    budget.panel.sail.request_unwrapped = budget.original
    budget.original = background_transport
    budget.panel.sail.request = background_request


def jobs(manifest, arm):
    selected = []
    first_boards = {b["index"] for b in read(BASE/"manifest.json")["boards"]}
    for b in sorted(manifest["boards"], key=lambda b: (b["index"] not in first_boards, priority(b))):
        for s in b["seats"]:
            f = OUT / arm / f"board-{b['index']}-seat-{s+1}.json"
            if not f.exists() or read(f)["status"] == "running":
                selected.append((b,s,manifest))
    return selected


@contextmanager
def wait_for_collector():
    import fcntl
    with (BASE/".kimi.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def collect_when_available(manifest, workers, prices, previous, db):
    marker = OUT/"last-success"
    while not db.execute("select stopped from budget").fetchone()[0]:
        remaining = jobs(manifest, "kimi")
        if not remaining:
            return
        started = time.time()
        queue = iter(remaining)
        with ProcessPoolExecutor(workers, initializer=initialize, initargs=(prices,previous)) as pool:
            futures = {pool.submit(budget.play,next(queue))}
            failed = False
            while futures:
                ready, futures = wait(futures,timeout=10,return_when=FIRST_COMPLETED)
                for result in ready:
                    try:
                        item = result.result()
                    except Exception as exc:
                        failed = True
                        print(time.ctime(), "Fixture paused:", type(exc).__name__, str(exc), flush=True)
                    else:
                        if item:
                            print(json.dumps(item),flush=True)
                if db.execute("select stopped from budget").fetchone()[0]:
                    continue
                if not failed and marker.exists() and marker.stat().st_mtime >= started:
                    while len(futures) < workers:
                        job = next(queue,None)
                        if job is None:
                            break
                        futures.add(pool.submit(budget.play,job))
        if jobs(manifest,"kimi") and not db.execute("select stopped from budget").fetchone()[0]:
            print(time.ctime(),"Waiting 30 minutes before retrying one real decision",flush=True)
            deadline = time.monotonic()+1800
            while time.monotonic()<deadline and not db.execute("select stopped from budget").fetchone()[0]:
                time.sleep(min(30,deadline-time.monotonic()))


def run(controls, workers):
    if (OUT/"STOPPED-BY-USER.txt").exists():
        raise SystemExit("Collection stopped by user")
    manifest = read(OUT/"manifest.json")
    todo = jobs(manifest, "ppo" if controls else "kimi")
    if controls:
        with writer(OUT/".ppo.lock"), ProcessPoolExecutor(workers, initializer=collector.g.initialize) as pool:
            futures = [pool.submit(collector.run_game,b,s,"ppo",manifest,OUT) for b,s,_ in todo]
            for future in as_completed(futures):
                future.result()
        print("All matched PPO games complete", flush=True)
        return
    with wait_for_collector(), writer(OUT/".kimi.lock"), closing(sqlite3.connect(LEDGER)) as db:
        if (OUT/"STOPPED-BY-USER.txt").exists():
            raise SystemExit("Collection stopped by user")
        todo = jobs(manifest, "kimi")
        older = 0
        for name in ("corpus","ppo-opening"):
            with closing(sqlite3.connect((collector.default_out(name)/"spend.sqlite").as_uri()+"?mode=ro", uri=True)) as old:
                spent, stopped = old.execute("select used,stopped from budget").fetchone()
                assert stopped
                older += spent
        used, cap = db.execute("select used,cap from budget").fetchone()
        assert used < cap and cap + older <= 274000000
        catalog = next(x for x in budget.original("/models")["data"] if x["id"] == budget.panel.KIMI)["pricing_usd_per_million_tokens"]
        assert catalog == read(OUT/"pricing-by-tier.json")
        previous = {}
        for f in (OUT/"kimi-receipts").glob("*.json"):
            body = read(OUT/"kimi-requests"/f.name)
            previous.setdefault(budget.input_hash(body["input"]), []).append(f.stem)
        # This is the user's explicit resume after a timed stop. Preserve all earlier reservations.
        with db:
            db.execute("update budget set stopped=0")
        try:
            print("Starting", len(todo), "missing games on Balanced; guarded headroom USD", (cap-used)/1e6, flush=True)
            collect_when_available(manifest,workers,catalog["balanced"],previous,db)
        finally:
            with db:
                db.execute("update budget set stopped=1")
        remaining = jobs(manifest, "kimi")
        if remaining:
            raise SystemExit(f"{len(remaining)} games still pending")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare","controls","kimi"))
    parser.add_argument("--workers", type=int, choices=range(1,9), default=8)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        run(args.command == "controls", args.workers)
