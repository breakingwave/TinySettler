"""Sail access check and paired Catan panel. Both require an explicit subcommand."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
from http.client import RemoteDisconnected
from itertools import groupby
import json
import os
from pathlib import Path
from queue import Queue, Empty
import shlex
import ssl
import sys
import threading
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from .headless import digest

BASE = "https://api.sailresearch.com/v1"
CONFIG = json.loads(Path(__file__).with_name("sail-panel.json").read_text())
MODELS = CONFIG["models"]
EFFORTS = CONFIG["reasoning_efforts"]
RESULTS = Path(__file__).resolve().parents[1] / "results"
PANEL = RESULTS / CONFIG["archived_panel"]
OUTPUT_TOKENS = CONFIG["max_output_tokens"]
CACHE_FORMAT = CONFIG["cache_format"]


def output_limit(model, effort):
    player = next(name for name, model_id in MODELS.items() if model_id == model)
    return CONFIG.get("model_output_limits", {}).get(player, {}).get(effort, OUTPUT_TOKENS[effort])


def cache_prompt(prompt):
    """Keep the same position and menu indices, grouping the common action verbs."""
    board, state = prompt.split("\nTurn ", 1)
    state, menu = state.split("\nLEGAL MOVES (local action IDs):\n")
    turn, robber, effects, red, red_buildings, blue, blue_buildings, dev, recent = state.splitlines()
    actions = menu.splitlines()
    instruction = actions.pop()
    if not effects.startswith("Development effects:") or not red_buildings.startswith("RED settlements"):
        raise ValueError("Unexpected observation format")
    lines = [board, effects, instruction, red_buildings, blue_buildings, dev,
             robber, "Turn " + turn, red, blue, recent, "LEGAL MOVES (local action IDs):"]
    labels = [line.split(": ", 1) for line in actions]
    for verb, grouping in groupby(labels, key=lambda row: row[1].partition(" ")[0]):
        group = list(grouping)
        if len(group) < 3 or any(" " not in label for _, label in group):
            lines.extend(f"{index}: {label}" for index, label in group)
        else:
            lines.append(verb + ":")
            lines.extend(f"{index}: {label.partition(' ')[2]}" for index, label in group)
    return "\n".join(lines)


def decision_body(prompt, count, effort, model, board_sha):
    schema = {"type": "object", "additionalProperties": False, "required": ["actionId"],
              "properties": {"actionId": {"type": "integer", "enum": list(range(count))}}}
    return {"model": model, "input": cache_prompt(prompt), "service_tier": CONFIG["service_tier"],
            "prompt_cache_key": f"catan-{CACHE_FORMAT}-{board_sha[:20]}",
            "reasoning": {"effort": effort}, "max_output_tokens": output_limit(model, effort),
            "text": {"format": {"type": "json_schema", "name": "move", "strict": True, "schema": schema}}}


def api_key():
    key = os.environ.get("SAIL_API_KEY")
    if key:
        return key
    env_file = RESULTS.parent.parent / ".env"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "SAIL_API_KEY":
                parts = shlex.split(value, comments=True)
                if len(parts) == 1 and parts[0]:
                    return parts[0]
    raise SystemExit("Set SAIL_API_KEY in the launch environment or the repository .env file.")


def open_request(path, body=None, decision_key=None, timeout=60):
    headers = {"Authorization": f"Bearer {api_key()}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers.update({"Content-Type": "application/json", "Idempotency-Key": decision_key})
    context = ssl.create_default_context()
    if sys.platform == "darwin" and not context.get_ca_certs() and Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations("/etc/ssl/cert.pem")
    return urlopen(Request(BASE + path, data=data, headers=headers), context=context, timeout=timeout)


def request(path, body=None, decision_key=None):
    with open_request(path, body, decision_key, timeout=1800 if body else 30) as reply:
        return json.load(reply)


def collect_response(body, key, journal):
    """Save the response ID early and collect a terminal receipt even after a broken stream."""
    from .run import save

    events = Queue()
    terminal = {"completed", "incomplete", "failed", "cancelled"}
    def stream():
        try:
            with open_request("/responses", body, key, timeout=120) as response:
                for line in response:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    item = json.loads(data)
                    result = item.get("response")
                    if result and (item.get("type") == "response.created" or result.get("status") in terminal):
                        events.put(result)
                        if result.get("status") in terminal:
                            return
            events.put(ConnectionError("Sail stream closed before the terminal event"))
        except Exception as exc:
            events.put(exc)

    prior = json.loads(journal.read_text()) if journal.exists() else {}
    if prior.get("status") in terminal:
        return prior
    response_id = prior.get("id")
    if not response_id:
        threading.Thread(target=stream, daemon=True).start()
    while True:
        try:
            item = events.get(timeout=20)
        except Empty:
            if not response_id:
                continue
            try:
                item = request("/responses/" + response_id)
            except HTTPError as exc:
                if exc.code != 404:
                    raise
                error = json.loads(exc.read()).get("error", {})
                if error.get("code") == "result_expired":
                    raise ValueError(f"Sail result expired: {response_id}") from exc
                continue
        if isinstance(item, Exception):
            if not response_id:
                raise item
            continue
        if response_id and response_id != item["id"]:
            raise ValueError("Sail response ID changed during collection")
        if not response_id:
            response_id = item["id"]
            save(journal, {"id": response_id, "status": "in_progress"})
        if item.get("status") in terminal:
            receipt = {k: item.get(k) for k in ("id", "model", "status", "usage", "incomplete_details")}
            receipt["output"] = [x for x in item.get("output", []) if x.get("type") == "message"]
            save(journal, receipt)
            return receipt


def check_access(models):
    listed = {row["id"] for row in request("/models")["data"]}
    missing = set(models) - listed
    if missing:
        raise SystemExit("Unavailable on this Sail key: " + ", ".join(sorted(missing)))


def chooser(match, directory):
    def choose(prompt, count, effort, model):
        body = decision_body(prompt, count, effort, model, match.board.sha)
        body["stream"] = True
        start = time.monotonic()
        key = digest(json.dumps([match.name, len(match.history), body], sort_keys=True))
        journals = directory / "sail-receipts"
        journals.mkdir(exist_ok=True)
        failure_path = directory / f"failed-{key}.json"
        if failure_path.exists():
            raise ValueError(f"Saved unsuccessful Sail response in {failure_path.name}")
        # Reconnect an interrupted submission using Sail's original idempotency key.
        for connection in range(12):
            try:
                reply = collect_response(body, key, journals / (key + ".json"))
                break
            except (HTTPError, URLError, RemoteDisconnected, TimeoutError) as exc:
                if isinstance(exc, HTTPError) and exc.code not in (408, 409, 429, 500, 502, 503, 504):
                    raise
                if connection == 11:
                    raise
                time.sleep(min(60, 2 ** (connection + 1)))
        if reply["status"] != "completed" or reply["model"] != model:
            from .run import save

            receipt = {k: reply.get(k) for k in ("id", "model", "status", "incomplete_details", "usage")}
            receipt.update(board=match.board.id, seat=match.qseat, effort=effort, move=len(match.history),
                           max_output_tokens=body["max_output_tokens"], prompt_sha256=digest(body["input"]))
            save(failure_path, receipt)
            raise ValueError(f"Unexpected Sail result: {reply['id']} {reply['status']} {reply['model']}")
        texts = [part["text"] for item in reply["output"] if item["type"] == "message"
                 for part in item["content"] if part["type"] == "output_text"]
        if len(texts) != 1:
            raise ValueError(f"Expected one move from Sail response {reply['id']}")
        action = json.loads(texts[0])
        if (not isinstance(action, dict) or set(action) != {"actionId"}
                or type(action["actionId"]) is not int or not 0 <= action["actionId"] < count):
            raise ValueError(f"Invalid legal-menu choice in {reply['id']}")
        return dict(**action, output=texts[0], response_id=reply["id"], response_model=reply["model"], usage=reply["usage"],
                    prompt_sha256=digest(prompt), sail_prompt_sha256=digest(body["input"]),
                    max_output_tokens=body["max_output_tokens"], elapsed_seconds=round(time.monotonic() - start, 3))
    return choose


def run(player, effort, workers=1):
    from . import run as duel

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("Set PYTHONHASHSEED=0 for the archived menu order.")
    model = MODELS[player]
    check_access([model])
    duel.torch.set_num_threads(1)
    panel = duel.read(PANEL)
    models, boards, entries = duel.actor_and_boards()
    rules = duel.rules_text()
    if (entries != panel["boards"] or panel["seats"] != [0, 1] or panel["panel_seed"] != duel.PANEL_SEED
            or panel["update"] != 1900 or panel["player_settings"]["checkpoint_sha256"] != duel.ACTOR_SHA
            or digest(rules) != panel["game_rules_sha256"]):
        raise ValueError("The board panel, opponent, or prompt differs from the archived matchup.")
    settings = dict(**duel.player_settings(effort, model), provider="sail", service_tier=CONFIG["service_tier"],
                    max_output_tokens=output_limit(model, effort), cache_format=CACHE_FORMAT)
    directory = RESULTS / "sail-procedural-ppo" / player / effort
    directory.mkdir(parents=True, exist_ok=True)
    engine = duel.Backend("cpu")
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {k: panel[k] for k in ("boards", "seats", "panel_seed", "update", "checkpoint", "game_rules_sha256")}
        manifest.update(player_settings=settings, source_panel=str(PANEL.relative_to(duel.ROOT)))
        path = directory / "manifest.json"
        changes = []
        if path.exists():
            previous = duel.read(path)
            changes = previous.pop("output_limit_changes", [])
            old_limit = previous["player_settings"]["max_output_tokens"]
            previous["player_settings"]["max_output_tokens"] = settings["max_output_tokens"]
            if previous != manifest or old_limit > settings["max_output_tokens"]:
                raise ValueError("Saved run settings differ.")
            if old_limit < settings["max_output_tokens"]:
                saved = {p.name: len(duel.read(p)["moves"]) for p in directory.glob("board-*.json")}
                changes.append(dict(previous_limit=old_limit, new_limit=settings["max_output_tokens"],
                                    saved_action_counts=saved))
        if changes:
            manifest["output_limit_changes"] = changes
        duel.save(path, manifest)
        stop = threading.Event()

        def new_match(board, seat):
            filename = f"board-{board.id}-actor-{player}-seat-{seat}.json"
            initial_limit = next((change["previous_limit"] for change in changes
                                  if filename in change["saved_action_counts"]), settings["max_output_tokens"])
            identity = dict(settings, max_output_tokens=initial_limit)
            return duel.Match(board, engine, seat, "actor", player=player, player_settings=identity)

        def play_game(game):
            board, seat = game
            try:
                if stop.is_set():
                    return
                match = new_match(board, seat)
                duel.play(match, models, rules, directory, stop, choose_action=chooser(match, directory))
            except BaseException:
                stop.set()
                raise

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(play_game, [(board, seat) for seat in panel["seats"] for board in boards]))
        rows = []
        seen = set()
        for board in boards:
            for seat in panel["seats"]:
                replay = new_match(board, seat)
                row, ids = duel.verified_game(replay, duel.read(directory / (replay.name + ".json")), models, rules,
                                              wire_prompt=cache_prompt)
                if len(set(ids)) != len(ids) or seen.intersection(ids):
                    raise ValueError("Duplicate Sail response IDs in saved games.")
                seen.update(ids)
                rows.append(row)
        duel.save(directory / "verified.json", dict(winners=dict(Counter(r["winner"] for r in rows)), games=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("access", help="List models available to this key without generating text.")
    commands.add_parser("panel", help="Run all model and effort combinations in sail-panel.json.")
    play = commands.add_parser("run", help="Play ten games through Sail.")
    play.add_argument("model", choices=MODELS)
    play.add_argument("--effort", choices=EFFORTS, required=True)
    play.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    if args.command == "access":
        check_access(MODELS.values())
        print("Kimi and GLM are available to this Sail key.")
    elif args.command == "panel":
        for player in MODELS:
            for effort in EFFORTS:
                run(player, effort)
    else:
        run(args.model, args.effort, args.workers)
