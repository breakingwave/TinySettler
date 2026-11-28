"""Matched Kimi Low guide-only and PPO-assisted games, including the archived rematch."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from http.client import RemoteDisconnected
import json
import os
import threading
import time
from urllib.error import HTTPError, URLError

from . import kimi_scenarios as scenarios, run as duel, sail

BASELINE = duel.RESULTS / "sail-procedural-ppo/kimi/low"
REUSED = duel.RESULTS / "kimi-low-ppo-scenarios-v4-ppo-setup"
OUT = duel.RESULTS / "kimi-low-guide-panel"
ARMS = ("assisted", "guide-only")


def guide_text(prompt):
    text = sail.cache_prompt(prompt)
    marker = "Do not call tools."
    assert text.count(marker) == 1
    return text.replace(marker, marker + "\n\n" + scenarios.STRATEGY, 1)


def guide_chooser(match, folder):
    def choose(prompt, count, effort, model):
        body = sail.decision_body(prompt, count, effort, model, match.board.sha)
        body["input"] = guide_text(prompt)
        key = duel.digest(json.dumps([match.name, len(match.history), body], sort_keys=True))
        ids = []
        for attempt in range(3):
            request_key = key if not attempt else duel.digest(f"{key}/server-retry/{attempt}")
            path = folder / (request_key + ".json")
            if not path.exists():
                duel.save(path, sail.request("/responses", body, request_key))
            reply = duel.read(path)
            ids.append(reply["id"])
            if reply["status"] == "completed" and reply["model"] == model:
                break
            if (reply.get("error") or {}).get("type") != "server_error" or attempt == 2:
                raise ValueError(f"Unsuccessful guide-only response {reply['id']}: {reply['status']}")
        output, = [p["text"] for item in reply["output"] if item["type"] == "message"
                   for p in item["content"] if p["type"] == "output_text"]
        answer = json.loads(output)
        assert set(answer) == {"actionId"} and type(answer["actionId"]) is int and answer["actionId"] in range(count)
        return dict(**answer, output=output, response_ids=ids, response_id=ids[-1], usage=reply["usage"],
                    prompt_sha256=duel.digest(prompt), sail_prompt_sha256=duel.digest(body["input"]))
    return choose


def run_game(job):
    arm, board_id, seat = job
    duel.torch.set_num_threads(1)
    models, boards, entries = duel.actor_and_boards()
    rules = duel.rules_text()
    archived = duel.read(REUSED / "manifest.json")
    baseline = duel.read(BASELINE / "manifest.json")
    assert archived["panel"] == baseline and entries == baseline["boards"]
    assert baseline["game_rules_sha256"] == duel.digest(rules)
    settings = archived["settings"] if arm == "assisted" else dict(
        baseline["player_settings"], planning="guide-only-v4", initial_settlements="kimi")
    engine = duel.Backend("cpu")
    def new():
        return duel.Match(boards[board_id - 1], engine, seat, "actor", player="kimi", player_settings=settings)
    match = new()
    reused = job == ("assisted", 2, 0)
    directory = REUSED if reused else OUT / arm / match.name
    if not reused:
        folder = directory / "responses"
        folder.mkdir(parents=True, exist_ok=True)
        choose = scenarios.chooser(match, models[0], folder) if arm == "assisted" else guide_chooser(match, folder)
        def retry(*args):
            for attempt in range(8):
                try:
                    return choose(*args)
                except (HTTPError, URLError, RemoteDisconnected, TimeoutError, ConnectionResetError) as error:
                    if isinstance(error, HTTPError) and error.code not in (408, 409, 429, 500, 502, 503, 504):
                        raise
                    if attempt == 7:
                        raise
                    time.sleep(min(45, 2 ** (attempt + 1)))
        duel.play(match, models, rules, directory, threading.Event(), choose_action=retry)
    game = duel.read(directory / (match.name + ".json"))
    # All transmitted first prompts, including the reused game's, must contain the same guide.
    transform = scenarios.planning_text if arm == "assisted" else guide_text
    def verified_wire(prompt):
        text = transform(prompt)
        assert scenarios.STRATEGY in text
        return text
    evidence = dict(game, moves=[dict(row) for row in game["moves"]])
    if arm == "assisted":
        for row in evidence["moves"]:
            if row["source"] == "kimi":
                row["sail_prompt_sha256"] = row["planning_prompt_sha256"]
    row, _ = duel.verified_game(new(), evidence, models, rules, wire_prompt=verified_wire)
    setup = sum(m["source"] == "ppo_setup" for m in game["moves"])
    assert setup == (2 if arm == "assisted" else 0)
    if reused:
        assert row == duel.read(REUSED / "verified.json") and (row["kimi_points"], row["ppo_points"]) == (10, 4)
    else:
        duel.save(directory / "verified.json", row)
    print(f"{job} verified {row['kimi_points']}-{row['ppo_points']}", flush=True)
    return row


def run(workers):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Use PYTHONHASHSEED=0 for stable menu order.")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reuse = ("assisted", 2, 0)
        rows = {reuse: run_game(reuse)}
        jobs = [(arm, board, seat) for seat in (0, 1) for board in range(1, 6) for arm in ARMS
                if (arm, board, seat) != reuse]
        manifest = dict(panel=duel.read(BASELINE / "manifest.json"), reused=str(REUSED.relative_to(duel.ROOT)),
                        strategy_sha256=duel.digest(scenarios.STRATEGY), planning_sha256=duel.digest(scenarios.GUIDE),
                        tools_sha256=duel.digest(json.dumps(scenarios.TOOLS, sort_keys=True)), new_games=jobs)
        path = OUT / "manifest.json"
        if path.exists():
            assert duel.read(path) == json.loads(json.dumps(manifest))
        duel.save(path, manifest)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_game, job): job for job in jobs}
            failures = []
            for future in as_completed(futures):
                job = futures[future]
                try:
                    rows[job] = future.result()
                except Exception as error:
                    print(f"{job} failed {error!r}", flush=True)
                    failures.append(job)
            if failures:
                raise RuntimeError(f"Unfinished games: {failures}")
        duel.save(OUT / "verified.json", {arm:[rows[arm, board, seat] for board in range(1, 6) for seat in (0, 1)]
                                          for arm in ARMS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", choices=range(1, 11), type=int, default=8)
    run(parser.parse_args().workers)
