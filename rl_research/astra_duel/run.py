"""Five paired procedural Catan boards, two seats each, a headless model versus greedy self-play PPO."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import threading

import torch
from catanatron.models.decks import SETTLEMENT_COST_FREQDECK

from rl_research.qwen_duel.run import Backend, Board, Match, ROOT, core, save
from .headless import EFFORT, EFFORTS, MODEL, PLAYERS, choose, cli_flags, digest, game_prompt

RESULTS = ROOT / "rl_research/results"
TRAINING = RESULTS / "selfplay-mac-60pct-20261119T1435Z"
REGISTRIES = (TRAINING / "layouts.sqlite", RESULTS / "procedural-20261119T0448Z/layouts.sqlite")
OUT = RESULTS / "astra-procedural-ppo-20261119"
LOW_OUT = RESULTS / "astra-low-procedural-ppo-20261119"
PANEL_SEED = 2026111901
ACTOR_SHA = "56196b260605baf7df5ea401c74caffbdf257d210b6b1406d87522171b43e6e2"


def player_settings(effort, model=MODEL):
    return dict(model=model, reasoning_effort=effort, checkpoint_sha256=ACTOR_SHA)


def result_directory(model, effort):
    if model == MODEL:
        return OUT if effort == "max" else RESULTS / f"astra-{effort}-procedural-ppo-20261119"
    return RESULTS / f"{PLAYERS[model]}-procedural-ppo-20261119" / effort


def read(path):
    return json.loads(path.read_text())


def actor_and_boards(panel_seed=PANEL_SEED, board_count=5):
    receipt = read(TRAINING / "training-complete.json")
    path = TRAINING / "selfplay-final.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ACTOR_SHA == receipt["sha256"]
    assert read(TRAINING / "verification.json")["endpoint_sha256"] == ACTOR_SHA
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["kind"] == "selfplay" and state["version"] == receipt["iteration"] == 1900
    core.validate_contract(state["contract"])
    model = core.Model().eval().requires_grad_(False)
    model.load_state_dict(state["model"])
    boards, entries = [], []
    for i in range(1, board_count + 1):
        seed = core.stable_seed(panel_seed, "astra-layout-v1", i)
        terrain = core.Game([core.Player(c) for c in core.COLORS], seed=seed).state.board.map
        layout = dict(id=i, generation_seed=seed, sha256=core.fingerprint(terrain), layout=core.description(terrain))
        board = Board(layout, panel_seed)
        boards.append(board)
        entries.append(dict(id=i, layout_seed=seed, sha256=board.sha, episode_seed=board.seed,
                            dice_seed=core.stable_seed(board.seed, "duel-dice-v1"),
                            theft_seed=core.stable_seed(board.seed, "duel-theft-v1")))
    assert len({b.sha for b in boards}) == len(boards)
    for registry in REGISTRIES:
        with closing(sqlite3.connect(registry.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for b in boards:
                assert not db.execute("select 1 from layouts where fingerprint=? limit 1", (b.sha,)).fetchone()
    return (model, None, 0), boards, entries


def rules_text():
    js = "import {CATAN_SYSTEM} from './src/catan-agent.js'; process.stdout.write(CATAN_SYSTEM);"
    return subprocess.check_output(["node", "--input-type=module", "-e", js], cwd=ROOT, text=True)


def check_transport(directory, effort=EFFORT, model=MODEL):
    path = directory / "transport.json"
    if path.exists():
        data = read(path)
    else:
        schema = {"type": "object", "properties": {"actionId": {"type": "integer", "enum": [0, 1]}},
                  "required": ["actionId"], "additionalProperties": False}
        with tempfile.TemporaryDirectory(prefix=f"catan-{PLAYERS[model]}-check-") as tmp:
            (Path(tmp) / "choice.json").write_text(json.dumps(schema))
            proc = subprocess.run(["codex", *cli_flags(effort, model), "--output-schema", "choice.json", "-"],
                                  input="You have 9 Catan points. Action 0 ends your turn. Action 1 builds the winning settlement. Choose one action as JSON. Use no tools.",
                                  cwd=tmp, text=True, capture_output=True, timeout=180)
            if proc.returncode:
                raise RuntimeError(f"Headless configuration check failed: {proc.stderr[-1200:]}")
        text = proc.stderr + "\n" + proc.stdout
        keys = ("model", "provider", "reasoning effort", "sandbox")
        data = {k: re.search(r"^" + k + r": (.+)$", text, re.M)[1].strip() for k in keys}
        data.update(reply=json.loads(proc.stdout.strip()), cli_version=subprocess.check_output(["codex", "--version"], text=True).strip())
    assert data["model"] == model and data["reasoning effort"] == effort
    assert data["provider"] == "openai" and data["reply"] == {"actionId": 1}
    if not path.exists():
        save(path, data)
    return data


def new_match(board, engine, seat, effort=EFFORT, model=MODEL):
    return Match(board, engine, seat, "actor", player=PLAYERS[model], player_settings=player_settings(effort, model))


def decision_source(match, legal):
    if len(legal) == 1:
        return "forced"
    if int(match.state["actor"]) != match.qseat:
        return "actor"
    if (match.identity.get("initial_settlements") == "ppo"
            and match.python.state.current_prompt == core.ActionPrompt.BUILD_INITIAL_SETTLEMENT):
        return "ppo_setup"
    return match.player


def play(match, models, rules, directory, stop, choose_action=choose):
    path = directory / (match.name + ".json")
    match.restore(path)
    decision = sum(row["source"] == match.player for row in match.history)
    while match.outcome() is None:
        legal = match.legal()
        source = decision_source(match, legal)
        if source == "forced":
            match.play(next(iter(legal)), source, legal, {})
        elif source in ("actor", "ppo_setup"):
            move, details = match.opponent(models, legal)
            match.play(move, source, legal, details)
        else:
            save(path, match.record())
            if stop.is_set():
                return
            response = choose_action(game_prompt(rules, match, legal), len(legal),
                                     match.identity["reasoning_effort"], match.identity["model"])
            move = list(legal)[response["actionId"]]
            match.play(move, match.player, legal, response)
            save(path, match.record())
            decision += 1
            if decision == 1 or decision % 10 == 0:
                print(f"{match.name} | decision {decision} | turn {match.state['turns']} | scores {match.scores()}", flush=True)
    save(path, match.record())
    print(f"{match.name} | final | winner {match.outcome()} | scores {match.scores()}", flush=True)


def run(directory, models, boards, entries, rules, workers, effort=EFFORT, model=MODEL):
    directory.mkdir(parents=True, exist_ok=True)
    engine = Backend("cpu")
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        transport = check_transport(directory, effort, model)
        manifest = dict(panel_seed=PANEL_SEED, boards=entries, seats=[0, 1], player_settings=player_settings(effort, model),
                        checkpoint=str((TRAINING / "selfplay-final.pt").relative_to(ROOT)), update=1900,
                        training_boards=read(TRAINING / "training-complete.json")["unique_train_layouts"],
                        previously_seen_fingerprints_checked=[str(p.relative_to(ROOT)) for p in REGISTRIES],
                        codex_version=transport["cli_version"], cli_flags=cli_flags(effort, model), game_rules_sha256=digest(rules),
                        protocol=f"One isolated headless Codex exec per non-forced {PLAYERS[model].title()} decision; same per-board deck, dice and theft streams in both seats.")
        plan = directory / "manifest.json"
        if plan.exists() and read(plan) != manifest:
            raise ValueError("Output directory belongs to a different configuration")
        save(plan, manifest)
        stop = threading.Event()
        matches = [new_match(b, engine, seat, effort, model) for b in boards for seat in (0, 1)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(play, m, models, rules, directory, stop): m.name for m in matches}
            for future in as_completed(futures):
                try:
                    future.result()
                except BaseException as exc:
                    stop.set()
                    for pending in futures:
                        pending.cancel()
                    print(f"{futures[future]} | stopped | {exc}", flush=True)
                    raise


def verified_game(match, stored, models, rules, *, wire_prompt=None):
    seat = match.qseat
    settlement_turns, offers, chosen, building_turns = set(), 0, 0, set()
    resource_turns, site_turns, built_turns = set(), set(), set()
    usage = Counter()
    request_ids = []
    for row in stored["moves"]:
        assert match.outcome() is None
        legal = match.legal()
        p = int(match.state["actor"])
        source = decision_source(match, legal)
        assert source == row["source"]
        if source == match.player:
            idx = row["actionId"]
            assert type(idx) is int and 0 <= idx < len(legal)
            assert json.loads(row["output"]) == {"actionId": idx}
            assert row["menu"] == list(legal) and row["menu"][idx] == row["move"]
            prompt = game_prompt(rules, match, legal)
            assert row["prompt_sha256"] == digest(prompt)
            if wire_prompt is not None:
                assert row["sail_prompt_sha256"] == digest(wire_prompt(prompt))
            request_ids.append(row["response_id"] if "response_id" in row else row["thread_id"])
            usage.update({k: v for k, v in row["usage"].items() if type(v) is int})
        elif source in ("actor", "ppo_setup"):
            action, details = match.opponent(models, legal)
            assert action == row["move"] == details["actor_move"] == row["actor_move"]
        else:
            assert next(iter(legal)) == row["move"]
        if p == seat and 186 in legal:
            state = match.state
            turn = int(state["turns"])
            building_turns.add(turn)
            has_cards = (state["hand"][seat] >= SETTLEMENT_COST_FREQDECK).all()
            has_site = bool(match.python.state.board.buildable_node_ids(match.python.state.colors[seat]))
            if has_cards:
                resource_turns.add(turn)
            if has_site:
                site_turns.add(turn)
            can_build = any(126 <= a < 180 for a in legal)
            assert can_build == (has_cards and has_site and state["nh"][seat] < 5)
            if can_build:
                settlement_turns.add(turn)
                offers += 1
            if 126 <= row["move"] < 180:
                built_turns.add(turn)
                chosen += 1
        extras = {k: v for k, v in row.items() if k not in {"turn", "seat", "source", "move", "chance", "menu"}}
        assert match.play(row["move"], source, legal, extras) == row
    assert stored == match.record() and match.outcome() is not None
    scores = {}
    state = match.state
    for name, player in ((match.player, seat), ("ppo", 1 - seat)):
        cities = int(state["nc"][player])
        extra = int(state["nh"][player]) + cities - 2
        cards = int(state["dev"][player, 4])
        road, army = int(state["award"]) == player, int(state["army"]) == player
        assert 2 + extra + cities + cards + 2 * (int(road) + int(army)) == match.scores()[player]
        scores[name] = dict(settlements_after_setup=extra, cities=cities, victory_point_cards=cards,
                            longest_road=road, largest_army=army)
    assert scores[match.player]["settlements_after_setup"] == chosen
    player_results = {f"{match.player}_seat": seat, f"{match.player}_points": stored[f"{match.player}_points"],
                      f"{match.player}_choices": len(request_ids)}
    return dict(board=match.board.id, **player_results, winner=match.outcome(),
                ppo_points=stored["opponent_points"], turns=stored["turns"], actions=len(match.history),
                settlement_offers=offers, settlement_turns=len(settlement_turns),
                building_turns=len(building_turns), settlement_resource_turns=len(resource_turns),
                settlement_site_turns=len(site_turns), settlement_built_turns=len(built_turns),
                settlements_built=chosen, scoring=scores, usage=dict(usage)), request_ids


def verify(directory, models, boards, entries, rules, effort=EFFORT, model=MODEL):
    manifest = read(directory / "manifest.json")
    assert manifest["boards"] == entries and manifest["player_settings"] == player_settings(effort, model)
    assert manifest["cli_flags"] == cli_flags(effort, model)
    engine, rows, ids = Backend("cpu"), [], []
    for board in boards:
        dice = []
        for seat in (0, 1):
            m = new_match(board, engine, seat, effort, model)
            row, requests = verified_game(m, read(directory / (m.name + ".json")), models, rules)
            rows.append(row)
            ids.extend(requests)
            dice.append([x["chance"] for x in m.history if x["move"] == 331])
        a, b = sorted(dice, key=len)
        assert a == b[:len(a)]
    assert len(set(ids)) == len(ids)
    summary = dict(winners=dict(Counter(r["winner"] for r in rows)), games=rows,
                   checked_actions=sum(r["actions"] for r in rows), **{f"checked_{PLAYERS[model]}_choices": len(ids)})
    save(directory / "verified.json", summary)
    print(json.dumps({k:v for k, v in summary.items() if k != "games"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--effort", choices=EFFORTS, default=EFFORT)
    parser.add_argument("--model", choices=PLAYERS, default=MODEL)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 11))
    args = parser.parse_args()
    directory = args.out or result_directory(args.model, args.effort)
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Use PYTHONHASHSEED=0 to reproduce the archived legal menu ordering.")
    torch.set_num_threads(1)
    models, boards, entries = actor_and_boards()
    rules = rules_text()
    if args.command == "run":
        run(directory, models, boards, entries, rules, args.workers, args.effort, args.model)
    verify(directory, models, boards, entries, rules, args.effort, args.model)
