"""One paired Kimi Low game with optional one-ply PPO value lookahead."""
import json
import os
import random
import threading

import numpy as np
import torch

from . import run as duel, sail
from .headless import digest
from rl_research.t4_backend.backend import Batch, sample
from rl_research.t4_backend.rollout import live_outcome


NAME = "evaluate_moves"
INSTRUCTION = ("You may optionally call evaluate_moves once to compare legal moves before choosing. "
               "You may also choose directly.")
TOOL = dict(type="function", name=NAME, strict=True,
            description="Estimate PPO self-play value after candidate moves. Higher favors you. "
                        "Give your tentative choice before seeing scores. Empty candidates means all legal moves.",
            parameters=dict(type="object", properties={
                "tentative": {"type": "integer"}, "candidates": {"type": "array", "items": {"type": "integer"}}},
                required=["tentative", "candidates"], additionalProperties=False))


@torch.inference_mode()
def evaluate(match, model, menu, candidates):
    """Average successor values over 32 compatible worlds sharing chance across candidates."""
    state = match.state
    board = match.board.native
    states, actions, outcomes = [], [], []
    for rep in range(16):
        seed = duel.core.stable_seed("kimi-planning-v1", match.board.sha, len(match.history), rep)
        worlds, _ = sample(state, seed, False)
        for wi, world in enumerate(worlds):
            for index in candidates:
                action = menu[index]
                states.append(world)
                actions.append(action)
                outcomes.append(live_outcome(world, board, action, random.Random(f"{seed}/{wi}")))
    batch = Batch(match.batch.backend, [board] * len(states), states)
    batch.step(actions, outcomes)
    successors = batch.snapshot()
    actors = successors["actor"].astype(int)
    obs = batch.obs(range(len(states)), actors)
    _, logits = model(torch.from_numpy(obs))
    prob = logits.sigmoid().numpy()
    me = match.qseat
    values = np.where(actors == me, prob, 1 - prob)
    scores = successors["vp"] + successors["dev"][:, :, 4]
    values = np.where(scores[:, me] >= 10, 1., np.where(scores[:, 1-me] >= 10, 0., values))
    return {str(i): round(float(v), 5) for i, v in zip(candidates, values.reshape(-1, len(candidates)).mean(axis=0))}


def planning_chooser(match, network, folder):
    def submit(body):
        key = digest(json.dumps([match.name, len(match.history), body], sort_keys=True))
        path = folder / (key + ".json")
        if not path.exists():
            reply = sail.request("/responses", body, key)
            duel.save(path, reply)
        result = duel.read(path)
        if result['status'] != 'completed' or result['model'] != body['model']:
            raise ValueError(f"Unsuccessful response {result['id']}: {result['status']}")
        return result

    def choose(prompt, count, effort, model):
        body = sail.decision_body(prompt, count, effort, model, match.board.sha)
        text = body["input"].replace("Do not call tools.", INSTRUCTION, 1)
        assert INSTRUCTION in text
        body.update(input=text, tools=[TOOL], tool_choice="auto")
        reply = submit(body)
        first = reply
        calls = [x for x in reply["output"] if x["type"] == "function_call"]
        evidence = None
        if calls:
            if len(calls) != 1 or calls[0]["name"] != NAME:
                raise ValueError("Unexpected tool call")
            call = calls[0]
            args = json.loads(call["arguments"])
            tentative = args["tentative"]
            candidates = args["candidates"] or list(range(count))
            if any(type(i) is not int or i not in range(count) for i in [tentative, *candidates]):
                raise ValueError("Tool requested an invalid menu ID")
            candidates = list(dict.fromkeys([*candidates, tentative]))
            values = evaluate(match, network, list(match.legal()), candidates)
            evidence = dict(tentative=tentative, values=values, first_response=first["id"])
            body.update(input=[dict(role="user", content=text), call,
                               dict(type="function_call_output", call_id=call["call_id"], output=json.dumps(values))],
                        tool_choice="none")
            reply = submit(body)
        output, = [p["text"] for x in reply["output"] if x["type"] == "message"
                   for p in x["content"] if p["type"] == "output_text"]
        action = json.loads(output)
        assert set(action)=={"actionId"} and type(action["actionId"]) is int and action["actionId"] in range(count)
        return dict(**action, output=output, usage=reply["usage"], response_id=reply["id"], planning=evidence,
                    prompt_sha256=digest(prompt), planning_prompt_sha256=digest(text))
    return choose


def run(chooser=planning_chooser, experiment="kimi-low-ppo-planning", version="optional-value-v1", *, initial_settlements=None, fixture=None):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0 to reproduce archived menus")
    torch.set_num_threads(1)
    models, boards, entries = duel.actor_and_boards()
    parent = duel.RESULTS / "sail-procedural-ppo/kimi/low"
    manifest = duel.read(parent / "manifest.json")
    assert entries == manifest["boards"] and manifest["player_settings"]["checkpoint_sha256"] == duel.ACTOR_SHA
    games = duel.read(parent / "verified.json")["games"]
    if fixture is None:
        baseline = min(games, key=lambda g: (g["kimi_points"]-g["ppo_points"], g["board"], g["kimi_seat"]))
    else:
        baseline, = (g for g in games if (g["board"], g["kimi_seat"]) == fixture)
    board, seat = boards[baseline["board"]-1], baseline["kimi_seat"]
    directory = duel.RESULTS / experiment
    receipts = directory / "responses"
    receipts.mkdir(exist_ok=True, parents=True)
    settings = dict(manifest["player_settings"], planning=version)
    if initial_settlements is not None:
        if initial_settlements not in ("kimi", "ppo"):
            raise ValueError("Expected kimi or ppo for initial settlements")
        settings["initial_settlements"] = initial_settlements
    engine = duel.Backend("cpu")
    def new():
        return duel.Match(board, engine, seat, "actor", player="kimi", player_settings=settings)
    duel.save(directory/"manifest.json", dict(panel=manifest, baseline=baseline, settings=settings))
    match = new()
    rules = duel.rules_text()
    duel.play(match, models, rules, directory, threading.Event(), choose_action=chooser(match, models[0], receipts))
    row, _ = duel.verified_game(new(), match.record(), models, rules)
    duel.save(directory/"verified.json", row)


if __name__ == "__main__":
    run()
