"""Kimi Low with optional single-action and PPO-opponent scenario tools."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
import random
import re

import numpy as np
import torch

from . import kimi_planning as base
from . import run as duel, sail
from .headless import digest
from rl_research.t4_backend.backend import Batch, sample
from rl_research.t4_backend.rollout import live_outcome

GUIDE = """You are the strategist. Pick your tentative move and a credible alternative. Use the PPO tools as your regular board evaluator, including during setup. Even when you have a strong preference, the normal next step is to call evaluate_position on the two candidate first_action IDs before committing. You can request both evaluations together. Use only current menu IDs for first_action and tentative.

For a broad board comparison, use empty goals for both candidates. That compares the resulting positions over the same horizon against an active PPO opponent. When you already have a specific plan, supply the same next goal for both candidates and inspect how often it is reached. For instance, compare saving your last wood and brick with building a road toward the same legal settlement site. Use evaluate_action for an immediate tactical check such as a possible win or award transfer. Tools remain optional.

You own the long-term plan and resource budget. Count the exact cards left after a purchase or trade, check site spacing, production and the opponent's threats, and identify your next source of points. Carry out a low-scoring plan only if you can explain the board reason to yourself. Close estimates leave room for judgment. An unreached goal earns no credit as an accomplished build. Send only the final move as JSON with actionId."""
STRATEGY = Path(__file__).with_name("catan-strategy.md").read_text().strip()
INT = {"type": "integer"}


def tool(name, desc, props):
    return dict(
        type="function",
        name=name,
        description=desc,
        strict=True,
        parameters=dict(
            type="object",
            properties=props,
            required=list(props),
            additionalProperties=False,
        ),
    )


TOOLS = [
    tool(
        "evaluate_action",
        "Score one current legal menu action after its immediate effects, from your seat.",
        {
            "action_id": INT,
            "tentative": dict(
                INT, description="Your preferred current move before this evaluation."
            ),
        },
    ),
    tool(
        "evaluate_position",
        "Estimate your board value after 12 total turns against greedy PPO. "
        "first_action is a current menu ID, or -1 for no prescribed first move. Then try up to 5 ordered goals. "
        "Use road, settlement, city, dev, or specify road:12-13, settlement:12, city:12. "
        "While waiting, save resources and end turn; PPO handles mandatory choices and plays after goals. "
        "Empty goals and -1 evaluate the board with PPO on both sides.",
        {
            "first_action": INT,
            "goals": {"type": "array", "items": {"type": "string"}},
            "tentative": INT,
        },
    ),
]


def goal_mask(goal):
    g = goal.strip().lower()
    match = re.fullmatch(r"(road|settlement|city|dev)(?::(\d+)(?:-(\d+))?)?", g)
    if not match:
        raise ValueError(
            f"Unknown goal {goal!r}; use road, settlement, city, dev, or a documented node/edge."
        )
    kind, a, b = match.groups()
    ids = []
    for i, (action, target) in enumerate(duel.core.TABLE):
        if (
            action.value
            != {
                "road": "BUILD_ROAD",
                "settlement": "BUILD_SETTLEMENT",
                "city": "BUILD_CITY",
                "dev": "BUY_DEVELOPMENT_CARD",
            }[kind]
        ):
            continue
        if (
            a is None
            or (kind == "road" and b is not None and set(target) == {int(a), int(b)})
            or (kind in ("settlement", "city") and b is None and target == int(a))
        ):
            ids.append(i)
    if not ids:
        raise ValueError(f"No such board target: {goal}")
    return ids


def settlement_feedback(match, move, goals, result):
    """Attach permanent spacing conflicts and observed rollout failures to the tool reply."""
    occupied = set(map(int, np.flatnonzero(match.state["building"])))
    adjacency = match.board.native["adj"]
    warnings = []

    def check_site(node, source):
        neighbors = [n for n in sorted(occupied) if int(adjacency[node]) & (1 << n)]
        if node in occupied:
            reason = f"N{node} is already occupied"
        elif neighbors:
            nearby = ", ".join(f"N{n}" for n in neighbors)
            reason = f"N{node} borders a building at {nearby} and violates the distance rule"
        else:
            return
        for warning in warnings:
            if warning["kind"] == "blocked_settlement" and warning["node"] == node:
                warning["sources"].append(source)
                return
        warnings.append(dict(kind="blocked_settlement", node=node, sources=[source],
                             message=f"{reason}. A new settlement cannot be built there."))

    if move is not None:
        kind, target = duel.core.TABLE[move]
        if kind.value == "BUILD_ROAD":
            for node in target:
                if node not in occupied:
                    check_site(node, "road endpoint")
        elif kind.value == "BUILD_SETTLEMENT":
            occupied.add(target)  # Goals are attempted after the prescribed first action.
    prior_sites = []
    for index, (goal, count) in enumerate(zip(goals, result.get("reached_each_goal", []), strict=True)):
        named = re.fullmatch(r"settlement:(\d+)", goal.strip().lower())
        if named:
            node = int(named[1])
            check_site(node, f"goal {index + 1}")
            for earlier, site in prior_sites:
                if site == node or int(adjacency[node]) & (1 << site):
                    warnings.append(dict(kind="conflicting_settlement_goals", node=node, goal_index=index + 1,
                                         message=f"Completing goal {earlier} at N{site} would block "
                                                 f"goal {index + 1} at N{node} under the distance rule."))
            prior_sites.append((index + 1, node))
        if count == 0:
            worlds = result["worlds"]
            warnings.append(dict(kind="goal_unreached", goal=goal, goal_index=index + 1,
                                 message=f"0 of {worlds} rollouts reached goal {index + 1} ({goal}). "
                                         "The board value gives no evidence that this plan succeeded."))
    if warnings:
        result["warnings"] = warnings
    return result


@torch.inference_mode()
def scenario(match, net, first, goals, *, feedback=True):
    menu = list(match.legal())
    if first not in range(-1, len(menu)) or len(goals) > 5:
        raise ValueError("Use a valid first_action and up to five goals.")
    targets = [goal_mask(g) for g in goals]
    board = match.board.native
    me = match.qseat
    values = []
    reached = []
    cutoffs = 0
    start = int(match.state["turns"])
    for rep in range(8):
        seed = duel.core.stable_seed(
            "kimi-scenario", match.board.sha, len(match.history), rep
        )
        worlds, _ = sample(match.state, seed, False)
        for w, world in enumerate(worlds):
            batch = Batch(match.batch.backend, [board], [world])
            rng = random.Random(f"{seed}/{w}")
            done = 0
            for ply in range(129):
                state = batch.snapshot()[0]
                scores = state["vp"] + state["dev"][:, 4]
                player = int(state["actor"])
                if scores.max() >= 10:
                    values.append(float(scores[me] >= 10))
                    break
                logits, v = net(torch.from_numpy(batch.obs([0], [player])))
                if int(state["turns"]) - start >= 12 or ply == 128:
                    prob = v.sigmoid().item()
                    values.append(prob if player == me else 1 - prob)
                    cutoffs += int(ply == 128)
                    break
                legal = np.flatnonzero(batch.masks()[0])
                if ply == 0 and first >= 0:
                    move = menu[first]
                else:
                    if player == me and done < len(goals):
                        options = np.intersect1d(legal, targets[done])
                        if len(options):
                            legal = options
                            done += 1
                        elif 186 in legal:
                            legal = np.array([186])
                    move = int(legal[np.argmax(logits[0, legal].numpy())])
                batch.step([move], [live_outcome(state, board, move, rng)])
            reached.append(done)
    result = dict(
        estimated_value=round(float(np.mean(values)), 4),
        worlds=len(values),
        reached_each_goal=[sum(n > i for n in reached) for i in range(len(goals))],
        ply_cap_hits=cutoffs,
    )
    return settlement_feedback(match, menu[first] if first >= 0 else None, goals, result) if feedback else result


FULL_SCORES_VERSION = "strategy-guide-v7-all-action-scores"
TRADE_FEEDBACK_VERSION = "strategy-guide-v6-immediate-build-trades"


def trade_or_build_menu(menu):
    kinds = {"MARITIME_TRADE", "BUILD_ROAD", "BUILD_SETTLEMENT", "BUILD_CITY", "BUY_DEVELOPMENT_CARD"}
    return any(duel.core.TABLE[move][0].value in kinds for move in menu)


def all_action_scores(match, net):
    """Compare every legal first action over the same worlds with unconstrained PPO follow-up."""
    menu = list(match.legal())
    if not trade_or_build_menu(menu):
        return None
    scores = {}
    for i in range(len(menu)):
        rollout = scenario(match, net, i, [], feedback=False)
        scores[i] = rollout["estimated_value"]
    return dict(worlds=rollout["worlds"], horizon_turns=12, goals=[],
                scores_by_menu_id=dict(sorted(scores.items(), key=lambda item: -item[1])))


def immediate_build_trades(match):
    """Check every legal maritime trade against the emulator's next legal-build menu."""
    menu = list(match.legal())
    trades = [(i, move) for i, move in enumerate(menu) if duel.core.TABLE[move][0].value == "MARITIME_TRADE"]
    if not trades:
        return []
    batch = Batch(match.batch.backend, [match.board.native] * len(trades), [match.state] * len(trades))
    batch.step([move for _, move in trades], [-1] * len(trades))
    labels = match.board.labels[duel.core.COLORS[0]]
    opportunities = []
    for (action_id, move), mask in zip(trades, batch.masks(), strict=True):
        builds = {}
        already_available = set()
        for option in np.flatnonzero(mask):
            kind, node = duel.core.TABLE[option]
            if kind.value in ("BUILD_SETTLEMENT", "BUILD_CITY"):
                piece = kind.value.removeprefix("BUILD_").lower()
                builds.setdefault(piece, []).append(node)
                if option in menu:
                    already_available.add(piece)
        if builds:
            opportunities.append(dict(action_id=action_id, trade=labels[move], build_sites=builds,
                                      available_before_trade=sorted(already_available)))
    return opportunities


def planning_text(prompt, trade_options=()):
    text = sail.cache_prompt(prompt).replace("Do not call tools.", GUIDE + "\n\n" + STRATEGY, 1)
    if trade_options:
        lines = ["Immediate builds after one legal trade (current menu IDs):"]
        for option in trade_options:
            targets = []
            for piece, sites in option["build_sites"].items():
                status = "also available now" if piece in option["available_before_trade"] else "unlocked"
                targets.append(f"{piece} at " + ", ".join(f"N{n}" for n in sites) + f" ({status})")
            lines.append(f"{option['action_id']}: {option['trade']} -> " + "; ".join(targets))
        text += "\n\n" + "\n".join(lines)
    return text.replace(
        "Reply only with", "For the final move reply only with"
    ).replace(
        "Choose one listed move. Return only",
        "After any tool calls choose one listed move. Finally return only",
    )


def chooser(match, net, folder):
    feedback = match.identity.get("planning") != "strategy-guide-v4"

    full_scores = match.identity.get("planning") == FULL_SCORES_VERSION
    tools = TOOLS
    if full_scores:
        notice = (" On trade or build menus this also returns every legal action's 12-turn PPO "
                  "rollout score by menu ID, highest first, with no prescribed goals. "
                  "Consider the full list before choosing.")
        tools = [dict(t, description=t["description"] + notice) for t in TOOLS]

    def choose(prompt, count, effort, model):
        body = sail.decision_body(prompt, count, effort, model, match.board.sha)
        show_trades = full_scores or match.identity.get("planning") == TRADE_FEEDBACK_VERSION
        trade_options = immediate_build_trades(match) if show_trades else []
        text = planning_text(prompt, trade_options)
        messages = [dict(role="user", content=text)]
        fmt = body.pop("text")
        score_table = None
        evidence = []
        receipts = []
        for round_id in range(4):
            body.update(
                input=messages,
                tools=tools,
                tool_choice="auto" if round_id < 3 else "none",
            )
            if round_id == 3:
                body["text"] = fmt
            identity = [match.name, len(match.history), body]
            if feedback:
                identity.insert(0, match.identity["planning"])
            key = digest(json.dumps(identity, sort_keys=True))
            for attempt in range(3):
                request_key = (
                    key if attempt == 0 else digest(f"{key}/server-retry/{attempt}")
                )
                path = folder / (request_key + ".json")
                if not path.exists():
                    try:
                        reply = sail.request("/responses", body, request_key)
                    except HTTPError as exc:
                        exc.add_note(exc.read(1500).decode(errors="replace"))
                        raise
                    duel.save(path, reply)
                reply = duel.read(path)
                receipts.append(reply["id"])
                if reply["status"] == "completed" and reply["model"] == model:
                    break
                error = reply.get("error") or {}
                if (
                    reply["status"] != "failed"
                    or error.get("type") != "server_error"
                    or attempt == 2
                ):
                    raise ValueError(f"Bad response {reply['id']}: {reply['status']}")
            calls = [
                item for item in reply["output"] if item["type"] == "function_call"
            ]
            if not calls:
                raw = "".join(
                    p["text"]
                    for i in reply["output"]
                    if i["type"] == "message"
                    for p in i["content"]
                    if p["type"] == "output_text"
                )
                try:
                    answer = json.loads(
                        raw.strip().removeprefix("```json").removesuffix("```").strip()
                    )
                    idx = answer["actionId"]
                    assert (
                        type(idx) is int
                        and idx in range(count)
                        and set(answer) == {"actionId"}
                    )
                except (ValueError, KeyError, TypeError, AssertionError):
                    if round_id == 3:
                        raise
                    messages.append(
                        dict(
                            role="user",
                            content="Submit the final move as JSON, or call a planning tool.",
                        )
                    )
                    continue
                return dict(
                    actionId=idx,
                    output=json.dumps(answer),
                    response_id=reply["id"],
                    usage=reply["usage"],
                    prompt_sha256=digest(prompt),
                    planning_prompt_sha256=digest(text),
                    planning=evidence,
                    response_ids=receipts,
                    **({"immediate_build_trades": trade_options} if show_trades else {}),
                )
            if full_scores and score_table is None:
                score_table = all_action_scores(match, net)
            messages.extend(calls)
            for c in calls:
                args = json.loads(c["arguments"])
                try:
                    if args["tentative"] not in range(count):
                        raise ValueError("tentative must be a current menu ID")
                    if c["name"] == "evaluate_position":
                        result = scenario(
                            match, net, args["first_action"], args["goals"], feedback=feedback
                        )
                    elif c["name"] == "evaluate_action" and args["action_id"] in range(
                        count
                    ):
                        result = base.evaluate(
                            match, net, list(match.legal()), [args["action_id"]]
                        )
                        if feedback:
                            settlement_feedback(match, list(match.legal())[args["action_id"]], [], result)
                    else:
                        raise ValueError("Unknown tool or invalid action ID")
                except ValueError as e:
                    result = dict(error=str(e))
                if score_table is not None:
                    result["all_legal_action_rollouts"] = score_table
                if trade_options:
                    result["immediate_build_trades"] = trade_options
                evidence.append(
                    dict(
                        tool=c["name"],
                        arguments=args,
                        result=result,
                        response_id=reply["id"],
                    )
                )
                messages.append(
                    dict(
                        type="function_call_output",
                        call_id=c["call_id"],
                        output=json.dumps(result),
                    )
                )
        raise ValueError("Model did not return a final move")

    return choose


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-settlements", choices=("kimi", "ppo"), default="kimi",
                        help="Choose who places the two starting settlements on Kimi's seat.")
    parser.add_argument("--board", type=int, choices=range(1, 6))
    parser.add_argument("--seat", type=int, choices=(1, 2), help="First or second seat (1 or 2).")
    args = parser.parse_args()
    if (args.board is None) != (args.seat is None):
        parser.error("--board and --seat must be specified together")
    fixture = (args.board, args.seat - 1) if args.board is not None else None
    suffix = f"-board-{args.board}-seat-{args.seat}" if fixture else ""
    base.run(chooser, f"kimi-low-ppo-scenarios-v7-{args.initial_settlements}-setup{suffix}",
             FULL_SCORES_VERSION, initial_settlements=args.initial_settlements, fixture=fixture)
