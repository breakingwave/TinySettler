"""Matched validation and test panel for the one-epoch 300-board students."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "rl_research/results"
RELEASE = RESULTS / "qwen-catan-sft-300-boards"
OUT = RESULTS / "qwen-sft-300-heldout-20261124"
TRAINED = RESULTS / "qwen-sft-300-one-epoch-20261123"
STUDENTS = {
    "qwen3": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "3504218af11fefd1"),
    "qwen35": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc", "626afe084cb7a2b6"),
}


def fixtures():
    split = json.loads((RELEASE / "splits.json").read_text())
    heldout = {k for k, v in split.items() if v in ("validation", "test")}
    assert len(heldout) == 60 and len(split) == 300
    source = RESULTS / "kimi-low-v7-fresh-2026112301/pooled-games.csv"
    by_board = {}
    with source.open() as f:
        for r in csv.DictReader(f):
            sha = r["board_sha256"]
            if sha in heldout:
                seats = by_board.setdefault(sha, {})
                assert r["seat"] not in seats
                seats[r["seat"]] = r
    assert set(by_board) == heldout
    rows = []
    for sha, seats in by_board.items():
        for seat in ("1", "2"):
            reference = seats.get(seat, next(iter(seats.values())))
            seed, board = reference["panel_seed"], reference["board"]
            name = f"board-{board}-actor-kimi-seat-{int(seat)-1}"
            path = ROOT/reference["game"] if seat in seats else OUT/"kimi"/seed/name/(name+".json")
            rows.append(dict(panel_seed=seed,board=board,seat=seat,board_sha256=sha,split=split[sha],
                             reference_game=reference["game"],kimi_game=str(path.relative_to(ROOT)),
                             kimi_archived=seat in seats))
    assert sum(r["kimi_archived"] for r in rows) == 100
    return rows


def run_kimi(row):
    from rl_research.astra_duel import kimi_fresh_panel
    seed = int(row["panel_seed"])
    from urllib.error import HTTPError
    request = kimi_fresh_panel.sail.request
    output = OUT/"kimi"/str(seed)
    journal = (ROOT/row["kimi_game"]).parent/"transport-recovery"
    journal.mkdir(parents=True,exist_ok=True)
    def recover(path, body, key):
        receipt = journal/(key+".json")
        failures = json.loads(receipt.read_text()) if receipt.exists() else []
        for attempt in range(len(failures),3):
            retry_key = key if not attempt else kimi_fresh_panel.duel.digest(f"{key}/transport-timeout-retry/{attempt}")
            try:
                return request(path,body,retry_key)
            except HTTPError as exc:
                if exc.code!=504:
                    raise
                detail = exc.read(2000).decode(errors="replace")
                if "deadline_exceeded" not in detail:
                    raise RuntimeError(f"Sail returned HTTP 504: {detail}") from None
                failures.append(dict(key=retry_key,error=detail,request_id=exc.headers.get("x-request-id")))
                kimi_fresh_panel.duel.save(receipt,failures)
        raise RuntimeError("Three Sail attempts timed out for "+key)
    kimi_fresh_panel.sail.request = recover
    try:
        return kimi_fresh_panel.run_game(seed, int(row["board"]), int(row["seat"])-1, out=output)
    finally:
        kimi_fresh_panel.sail.request = request


def kimi_panel():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import fcntl
    import os
    assert os.environ["PYTHONHASHSEED"] == "0"
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"kimi.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = fixtures()
        (OUT/"fixtures.json").write_text(json.dumps(rows,indent=2))
        pending = []
        for r in rows:
            path = ROOT/r["kimi_game"]
            verified = path.with_name("verified.json")
            if r["kimi_archived"] or verified.exists():
                result = json.loads(verified.read_text())
                game = json.loads(path.read_text())
                assert game["identity"]["board_sha256"] == r["board_sha256"]
                assert game["identity"]["kimi_seat"] == int(r["seat"])-1
                assert game["winner"] == result["winner"] in ("actor","kimi")
            else:
                pending.append(r)
        print(f"Verified {len(rows)-len(pending)} saved results. Playing {len(pending)}.",flush=True)
        with ProcessPoolExecutor(max_workers=10) as pool:
            jobs = [pool.submit(run_kimi, row) for row in pending]
            for job in as_completed(jobs):
                result = job.result()
                print("VERIFIED",result["board"],result["kimi_seat"],result["winner"],flush=True)


if __name__ == "__main__":
    kimi_panel()
