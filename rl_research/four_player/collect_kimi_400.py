"""Collect up to 400 new Kimi games using the frozen four-player trade setup."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from decimal import Decimal
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote

from rl_research.procedural.protocol import atomic, digest, read, sha, writer

from . import budgeted_kimi_corpus as budget
from . import collect_kimi_trades as collector
from . import export_kimi_trades as exporter
from . import llm_panel as panel
from . import trade_game as game


REFERENCE = panel.RESULTS / "kimi-4p-open-trade-v2-extra50-20261125/manifest.json"
OUT = collector.default_out("trade-aware-400-20261126")
SPLIT = "kimi-4p-open-trade-v2-trade-aware-400-20261126"
BOARD_COUNT = 200
GRPO = panel.RESULTS / "qwen4p-grpo-four-turn-v1/production/evening-review/grpo"
MATCHED = OUT / "matched-grpo"
SAIL_GET = panel.sail.request


def fixtures():
    _, manifest = panel.panel(True, split=SPLIT, board_count=BOARD_COUNT)
    original = read(REFERENCE)
    for key in (
        "checkpoint_sha256",
        "trade_head_sha256",
        "engine_sha256",
        "trade_protocol",
        "open_resources",
        "trade",
        "information",
        "rounds_per_decision",
        "turn_limit",
        "action_limit",
    ):
        if manifest[key] != original[key]:
            raise ValueError(f"Current collector differs from the reference for {key}")
    if original["board_preview"] != panel.trade_board_planner.VERSION:
        raise ValueError("Current board preview differs from the reference")
    if original["guide_sha256"] != panel.digest(panel.trade_board_planner.GUIDE):
        raise ValueError("Current board guide differs from the reference")
    if original["evaluator"]["tools"] != panel.trade_board_planner.BOARD_TOOLS:
        raise ValueError("Current board tool definitions differ from the reference")
    if manifest["llms"]["kimi"] != original["llms"]["kimi"]:
        raise ValueError("Current Kimi settings differ from the reference")
    prior = set()
    for path in panel.RESULTS.glob("*/manifest.json"):
        if path.parent == OUT:
            continue
        contents = read(path)
        if isinstance(contents, dict) and isinstance(contents.get("boards"), list):
            prior.update(
                b.get("sha256") for b in contents["boards"] if isinstance(b, dict)
            )
    for path in panel.RESULTS.glob("llm-exact-trade-validation-*/board-*.json"):
        prior.add(read(path)["fingerprint"])
    dense_panel = panel.RESULTS / "four-player-dense-20261126/boards.json"
    if dense_panel.is_file():
        prior.update(read(dense_panel))
    registry = panel.HEAD_RUN / "boards.sqlite"
    with closing(sqlite3.connect(registry.as_uri() + "?mode=ro", uri=True)) as db:
        for i, board in enumerate(manifest["boards"]):
            fp = board["sha256"]
            if (
                fp in prior
                or db.execute("select 1 from boards where fp=?", (fp,)).fetchone()
            ):
                raise ValueError(f"Layout overlap at new board {board['index']}")
            prior.add(fp)
            board["seats"] = list(collector.PAIRS[i % len(collector.PAIRS)])
            board["partition"] = (
                "train" if i < 140 else "validation" if i < 160 else "test"
            )
    manifest["boards"].sort(key=lambda b: panel.digest("corpus-order-" + b["sha256"]))
    for key in (
        "opening_controller",
        "setup",
        "board_preview",
        "guide_sha256",
        "evaluator",
        "protocol",
        "llms",
    ):
        manifest[key] = original[key]
    manifest["collection_panel"] = "trade-aware-400-20261126"
    manifest["reference_manifest_sha256"] = sha(REFERENCE)
    manifest["harness_sha256"].update(
        {
            name: sha(Path(__file__).with_name(name))
            for name in original["harness_sha256"]
        }
    )
    return manifest


class SailDeadline(RuntimeError):
    pass


class SailPending(RuntimeError):
    pass


def foreground(path, body, key):
    for attempt in range(3):
        try:
            with panel.sail.open_request(path, body, key, timeout=120) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code == 504:
                try:
                    problem = json.loads(error.peek(4096)).get("error", {})
                except (ValueError, AttributeError):
                    problem = {}
                if problem.get("code") == "deadline_exceeded":
                    error.close()
                    raise SailDeadline(
                        f"Sail HTTP 504 deadline_exceeded for {key[:12]}"
                    ) from None
            if error.code not in (400, 503):
                raise
            detail = error.read(2048).decode(errors="replace")
            if (
                attempt == 2
                or error.code != 503
                or "model_capacity_unavailable" not in detail
            ):
                raise RuntimeError(
                    f"Sail HTTP {error.code}: {detail.strip()}"
                ) from None
            time.sleep(15 * 2**attempt)


def release_zero_token_failure(key):
    with closing(sqlite3.connect(budget.DB, timeout=60)) as db, db:
        db.execute("begin immediate")
        held = db.execute(
            "select cost from charges where id=? and settled=0", (key,)
        ).fetchone()
        if held:
            db.execute("update budget set used=used-?", held)
            db.execute("update charges set cost=0,settled=1 where id=?", (key,))


def balanced_background(path, body, key):
    journal = OUT / "sail-jobs" / f"{key}.json"
    if journal.exists():
        job = read(journal)
    else:
        job = foreground(path, dict(body, background=True), key)
        if not job.get("id"):
            raise RuntimeError("Sail Balanced submission returned no response ID")
        atomic(journal, job)
    deadline = time.monotonic() + 900
    delay = 2
    while job.get("status") in ("queued", "in_progress", "pending", "running"):
        with closing(sqlite3.connect(budget.DB, timeout=60)) as db:
            if db.execute("select stopped from budget").fetchone()[0]:
                raise budget.FundsStop("Collection paused with a saved Sail job ID")
        if time.monotonic() >= deadline:
            raise SailPending(
                f"Sail Balanced response {job['id']} is still {job['status']}"
            )
        time.sleep(delay)
        delay = min(25, delay * 2)
        try:
            job = SAIL_GET("/responses/" + quote(job["id"], safe=""))
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504):
                raise
            error.close()
            continue
        except (URLError, TimeoutError):
            continue
        atomic(journal, job)
    if job.get("status") in ("completed", "incomplete"):
        return job
    error = job.get("error") or {}
    if (job.get("usage") or {}).get("total_tokens") == 0:
        release_zero_token_failure(key)
    if error.get("code") == "deadline_exceeded":
        raise SailDeadline(
            f"Sail Balanced deadline_exceeded for {key[:12]} ({job['id']})"
        )
    raise RuntimeError(
        f"Sail Balanced response {job['id']} ended {job.get('status')}: {error}"
    )


def request_with_deadline_retry(path, body, key):
    journal = OUT / "sail-deadlines"
    attempt = 0
    new_deadlines = 0
    while True:
        wire_key = key if not attempt else digest(["sail-deadline-retry", key, attempt])
        record = journal / f"{wire_key}.json"
        attempt += 1
        if record.exists():
            continue
        try:
            return budget.guarded_request(path, body, wire_key)
        except SailDeadline as error:
            atomic(record, dict(code="deadline_exceeded", canonical_key=key))
            new_deadlines += 1
            if new_deadlines == 2:
                raise
            print(
                f"{error}. Retrying its unanswered request with a fresh key.",
                flush=True,
            )
            time.sleep(10)


def uncommitted_receipts(directory):
    committed = {
        r["request"]
        for path in (directory / "kimi").glob("board-*-seat-*.json")
        for move in read(path)["moves"]
        for r in move.get("decision", {}).get("rounds", [])
    }
    saved_inputs = {}
    for path in (directory / "kimi-receipts").glob("*.json"):
        if path.stem not in committed:
            body = read(directory / "kimi-requests" / path.name)
            saved_inputs.setdefault(budget.input_hash(body["input"]), []).append(
                path.stem
            )
    return saved_inputs


def init_worker(prices, queue, cached):
    global pending_receipts
    pending_receipts = cached
    budget.original = foreground if queue == "asap" else balanced_background
    budget.initialize(prices, OUT, queue, {})
    panel.sail.request = request_with_deadline_retry


def play(job):
    board, seat, manifest, directory = job
    budget.saved_inputs = pending_receipts.get(directory, {})
    if directory == OUT:
        return budget.play((board, seat, manifest))
    try:
        return collector.run_game(board, seat, "kimi", manifest, directory)
    except budget.FundsStop:
        return None
    except HTTPError as exc:
        raise RuntimeError(
            f"Sail HTTP {exc.code} on matched board {board['index']}, seat {seat + 1}"
        ) from None


def collect(schedule, target, cap_usd, workers, queue):
    if (OUT / "STOPPED-BY-USER.txt").exists():
        raise SystemExit("Collection stopped by user")
    caps = int(cap_usd * 1_000_000)
    if caps <= 0:
        raise ValueError("Set a positive total spend cap")
    jobs = []
    for board, seat, manifest, directory in schedule[:target]:
        path = game_path(board, seat, directory)
        if not path.exists() or read(path)["status"] == "running":
            jobs.append((board, seat, manifest, directory))
    if not jobs:
        print(f"All {target} requested fixtures are already finalized", flush=True)
        return
    model = next(
        m for m in panel.sail.request("/models")["data"] if m["id"] == panel.KIMI
    )
    price = model["pricing_usd_per_million_tokens"]
    tariff = dict(
        model=panel.KIMI,
        tier="asap",
        source=panel.sail.BASE + "/models",
        usd_per_million=price["asap"],
    )
    for name, data in (("pricing.json", tariff), ("pricing-by-tier.json", price)):
        path = OUT / name
        if path.exists() and read(path) != data:
            raise ValueError(f"Sail tariff changed: {path}")
        atomic(path, data)
    cached = (
        {
            directory: uncommitted_receipts(directory)
            for directory in {job[3] for job in jobs}
        }
        if queue != "asap"
        else {}
    )
    with closing(sqlite3.connect(OUT / "spend.sqlite")) as db:
        with db:
            db.execute(
                "create table if not exists budget(used integer,cap integer,stopped integer)"
            )
            db.execute(
                "create table if not exists charges(id text primary key,cost integer,settled integer)"
            )
            row = db.execute("select used from budget").fetchone()
            if row is None:
                db.execute("insert into budget values(0,?,0)", (caps,))
            elif row[0] < caps:
                db.execute("update budget set cap=?,stopped=0", (caps,))
            else:
                raise ValueError(
                    "The cap must exceed the already settled and reserved spend"
                )
        try:
            with ProcessPoolExecutor(
                workers, initializer=init_worker, initargs=(price[queue], queue, cached)
            ) as pool:
                futures = [pool.submit(play, job) for job in jobs]
                try:
                    for future in as_completed(futures):
                        result = future.result()
                        if result is None:
                            raise RuntimeError(
                                "Collection paused at the spending cap or a balance error"
                            )
                        print(json.dumps(result), flush=True)
                except BaseException:
                    with db:
                        db.execute("update budget set stopped=1")
                    for future in futures:
                        future.cancel()
                    raise
        finally:
            with db:
                db.execute("update budget set stopped=1")


def scheduled(manifest, directory=OUT):
    return [
        (board, seat, manifest, directory)
        for board in manifest["boards"]
        for seat in board["seats"]
    ]


def game_path(board, seat, directory=OUT):
    return directory / "kimi" / f"board-{board['index']}-seat-{seat + 1}.json"


def paired_manifest(base):
    reference = read(GRPO / "manifest.json")
    metadata = {"boards", "split", "collection_panel", "harness_sha256", "llms"}
    if any(reference[key] != base[key] for key in reference.keys() - metadata):
        raise ValueError("GRPO settings differ from Kimi's frozen game protocol")
    paired = dict(
        base,
        split=reference["split"],
        boards=reference["boards"],
        collection_panel="matched-grpo-50",
    )
    paired["llms"] = dict(base["llms"], qwen=reference["llms"]["qwen"])
    if (
        len(scheduled(paired, MATCHED)) != 50
        or len({b["sha256"] for b in paired["boards"]}) != 50
    ):
        raise ValueError("Expected exactly 50 distinct GRPO board-seat fixtures")
    if {b["sha256"] for b in base["boards"]} & {b["sha256"] for b in paired["boards"]}:
        raise ValueError("GRPO layout overlaps the existing Kimi corpus")
    return paired


def choose_replacements(base, paired):
    paired_seats = Counter(seat for _, seat, _, _ in scheduled(paired, MATCHED))
    excess = tuple(seat for seat in base["seats"] if paired_seats[seat] == 13)
    if (
        sorted(paired_seats.values()) != [12, 12, 13, 13]
        or excess not in collector.PAIRS
    ):
        raise ValueError("Unexpected GRPO seat balance")
    removed = []
    for pair in collector.PAIRS:
        candidates = [
            b
            for b in reversed(base["boards"])
            if b["partition"] == "test"
            and tuple(b["seats"]) == pair
            and not any(game_path(b, s).exists() for s in b["seats"])
        ]
        needed = 4 + (pair == excess)
        if len(candidates) < needed:
            raise ValueError(f"Too few unstarted test games for seats {pair}")
        removed.extend(b["index"] for b in candidates[:needed])
    remaining = [b for b in base["boards"] if b["index"] not in removed]
    insert_after = max(
        (
            i + 1
            for i, (b, s, _, _) in enumerate(scheduled(dict(base, boards=remaining)))
            if game_path(b, s).exists()
        ),
        default=0,
    )
    return dict(
        removed_board_indices=sorted(removed),
        insert_after=insert_after,
        source_manifest_sha256=sha(GRPO / "manifest.json"),
        paired_manifest_sha256=digest(paired),
    )


def revised_manifest(base, paired, replacement):
    removed = set(replacement["removed_board_indices"])
    removed_boards = [board for board in base["boards"] if board["index"] in removed]
    removed_seats = Counter(s for b in removed_boards for s in b["seats"])
    if len(removed_boards) != 25 or removed_seats != Counter(
        s for _, s, _, _ in scheduled(paired, MATCHED)
    ):
        raise ValueError(
            "Replacement must remove 50 fixtures and preserve seat balance"
        )
    if any(
        b["partition"] != "test" or any(game_path(b, s).exists() for s in b["seats"])
        for b in removed_boards
    ):
        raise ValueError("Only unstarted test boards may be removed")
    if replacement["source_manifest_sha256"] != sha(
        GRPO / "manifest.json"
    ) or replacement["paired_manifest_sha256"] != digest(paired):
        raise ValueError("The frozen GRPO comparison manifest changed")
    return dict(
        base,
        boards=[b for b in base["boards"] if b["index"] not in removed],
        matched_grpo=replacement,
    )


def install_paired(paired):
    MATCHED.mkdir(exist_ok=True)
    path = MATCHED / "manifest.json"
    if path.exists() and read(path) != paired:
        raise ValueError("Saved matched GRPO manifest differs")
    if not path.exists():
        atomic(path, paired)
    traces = MATCHED / "qwen"
    source = GRPO / "qwen"
    if not traces.is_symlink() and not traces.exists():
        traces.symlink_to(os.path.relpath(source, MATCHED), target_is_directory=True)
    if traces.resolve() != source.resolve():
        raise ValueError(
            "Matched Qwen traces do not point to the frozen GRPO evaluation"
        )


def summarize_paired(paired):
    report = panel.summarize(MATCHED, paired)
    # The original bank-trade report does not recognize valid domestic trades.
    for arm in ("kimi", "qwen"):
        valid_trades = 0
        for path in (MATCHED / arm).glob("board-*-seat-*.json"):
            saved = read(path)
            if saved["status"] != "running":
                valid_trades += sum(
                    round_["kind"] == "trade"
                    for move in saved["moves"]
                    for round_ in move.get("decision", {}).get("rounds", [])
                )
        report["arms"][arm]["invalid_rounds"] -= valid_trades
    atomic(MATCHED / "summary.json", report)
    return report


def verify(schedule, target, workers):
    expected = schedule[:target]
    with tempfile.TemporaryDirectory(prefix="kimi-400-verify-") as tmp:
        shards = {OUT: Path(tmp) / "main", MATCHED: Path(tmp) / "matched-grpo"}
        for path in shards.values():
            path.mkdir()
        jobs = [
            (
                directory,
                manifest,
                board,
                seat,
                shards[directory],
                ("kimi", "qwen") if directory == MATCHED else ("kimi",),
            )
            for board, seat, manifest, directory in expected
            if game_path(board, seat, directory).is_file()
            and read(game_path(board, seat, directory))["status"]
            in ("complete", "truncated")
        ]
        if len(jobs) != target:
            raise ValueError(
                f"Only {len(jobs)} of the requested {target} fixtures are finalized"
            )
        with ProcessPoolExecutor(workers, initializer=game.initialize) as pool:
            rows = list(pool.map(exporter.audit_game, jobs))
    atomic(OUT / "verified.json", rows)
    print(
        f"Replay and request audit passed for {len(rows)} of {len(schedule)} fixtures"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "match-grpo", "collect", "verify", "compare")
    )
    parser.add_argument(
        "--target",
        type=int,
        default=1,
        help="Cumulative number of fixtures to collect or verify",
    )
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--queue", choices=("asap", "balanced"), default="asap")
    parser.add_argument(
        "--cap-usd", type=Decimal, help="Total allowed spend across all resumes"
    )
    args = parser.parse_args()
    if not 1 <= args.target <= 400:
        parser.error("--target must be from 1 to 400")
    if args.command == "collect" and args.cap_usd is None:
        parser.error("collect requires --cap-usd")
    OUT.mkdir(parents=True, exist_ok=True)
    with writer(OUT / ".kimi.lock"):
        path = OUT / "manifest.json"
        base = fixtures()
        saved = read(path) if path.exists() else base
        replacement = saved.get("matched_grpo")
        if args.command == "match-grpo" and replacement is None:
            if not path.is_file() or saved != base:
                raise ValueError("Expected the original Kimi fixture manifest")
            paired = paired_manifest(base)
            replacement = choose_replacements(base, paired)
            saved = revised_manifest(base, paired, replacement)
            install_paired(paired)
            backup = OUT / "manifest-before-grpo.json"
            if backup.exists() and read(backup) != base:
                raise ValueError("Original manifest backup differs")
            if not backup.exists():
                atomic(backup, base)
            atomic(path, saved)
        schedule = scheduled(base)
        if replacement:
            paired = paired_manifest(base)
            manifest = revised_manifest(base, paired, replacement)
            install_paired(paired)
            schedule = scheduled(manifest)
            position = replacement["insert_after"]
            schedule[position:position] = scheduled(paired, MATCHED)
        else:
            manifest = base
        if (
            saved != manifest
            or len(schedule) != 400
            or set(Counter(s for _, s, _, _ in schedule).values()) != {100}
        ):
            raise ValueError("Saved fixture manifest differs from the current setup")
        if not path.exists():
            atomic(path, manifest)
        if args.command == "prepare":
            print(f"Prepared {len(schedule)} fixtures at {path}")
        elif args.command == "match-grpo":
            print(
                f"Replaced 50 unstarted test fixtures with frozen GRPO fixtures after schedule slot {replacement['insert_after']}"
            )
        elif args.command == "compare":
            if replacement is None:
                raise ValueError("No GRPO fixtures have been installed")
            print(json.dumps(summarize_paired(paired), indent=2))
        elif args.command == "verify":
            verify(schedule, args.target, args.workers)
            if replacement:
                summarize_paired(paired)
        else:
            collect(schedule, args.target, args.cap_usd, args.workers, args.queue)


if __name__ == "__main__":
    main()
