"""Run or resume the matched current Kimi/PPO setup on seeded procedural boards."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from http.client import RemoteDisconnected
import os
import threading
import time
from urllib.error import HTTPError, URLError

from . import kimi_scenarios as scenarios, run as duel, sail

REFERENCE = duel.RESULTS / "kimi-low-all-scores-panel/manifest.json"


def directory(seed):
    return duel.RESULTS / f"kimi-low-v7-fresh-{seed}"


def fixtures(manifest):
    if "fixtures" in manifest:
        return [(f["board"], f["seat"]) for f in manifest["fixtures"]]
    return [(b["id"], s) for b in manifest["boards"] for s in manifest["seats"]]


def run_game(seed, board_id, seat, *, out=None):
    duel.torch.set_num_threads(1)
    manifest = duel.read(directory(seed) / "manifest.json")
    out = directory(seed) if out is None else out
    models, boards, entries = duel.actor_and_boards(seed, len(manifest["boards"]))
    assert entries == manifest["boards"]
    engine = duel.Backend("cpu")
    def new():
        return duel.Match(boards[board_id - 1], engine, seat, "actor", player="kimi",
                          player_settings=manifest["settings"])
    match = new()
    folder = out / match.name
    receipts = folder / "responses"
    receipts.mkdir(parents=True, exist_ok=True)
    choose = scenarios.chooser(match, models[0], receipts)
    def resilient_choose(*args):
        for attempt in range(5):
            try:
                return choose(*args)
            except (HTTPError, URLError, RemoteDisconnected, TimeoutError, ConnectionResetError) as err:
                if isinstance(err, HTTPError) and err.code not in (408, 409, 429, 500, 502, 503, 504):
                    raise
                if attempt == 4:
                    raise
                time.sleep(2 ** (attempt + 1))
    rules = duel.rules_text()
    duel.play(match, models, rules, folder, threading.Event(), choose_action=resilient_choose)
    row, _ = duel.verified_game(new(), match.record(), models, rules)
    duel.save(folder / "verified.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--boards", type=int, default=5)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--alternate-seats", action="store_true", help="Play first on odd boards and second on even boards.")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if min(args.boards, args.workers) < 1:
        parser.error("Board and worker counts must be positive.")
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0 for stable menu ordering.")
    prior = duel.read(REFERENCE)
    settings = prior["settings"]
    assert settings["planning"] == scenarios.FULL_SCORES_VERSION and settings["initial_settlements"] == "ppo"
    assert settings["checkpoint_sha256"] == duel.ACTOR_SHA
    assert settings["model"] == sail.MODELS["kimi"] and settings["reasoning_effort"] == "low"
    assert settings["max_output_tokens"] == sail.output_limit(settings["model"], "low")
    assert prior["guide_sha"] == scenarios.digest(scenarios.STRATEGY)
    assert prior["panel"]["game_rules_sha256"] == duel.digest(duel.rules_text())
    duel.torch.set_num_threads(1)
    _, _, boards = duel.actor_and_boards(args.seed, args.boards)
    assert {x["sha256"] for x in boards}.isdisjoint(x["sha256"] for x in prior["panel"]["boards"])
    out = directory(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = dict(panel_seed=args.seed, boards=boards, seats=[0, 1], settings=settings,
                        checkpoint=prior["panel"]["checkpoint"], game_rules_sha256=prior["panel"]["game_rules_sha256"],
                        guide_sha=prior["guide_sha"])
        if args.alternate_seats:
            manifest["fixtures"] = [dict(board=b["id"], seat=(b["id"] - 1) % 2) for b in boards]
        path = out / "manifest.json"
        if path.exists():
            assert duel.read(path) == manifest
        duel.save(path, manifest)
        print(f"Verified {len(boards)} fresh layouts, settings and checkpoint. Panel seed {args.seed}.", flush=True)
        if args.prepare:
            return
        jobs = fixtures(manifest)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            futures = [pool.submit(run_game, args.seed, b, s) for b, s in jobs]
            rows = [f.result() for f in as_completed(futures)]
        duel.save(out / "verified.json", sorted(rows, key=lambda r: (r["board"], r["kimi_seat"])))


if __name__ == "__main__":
    main()
