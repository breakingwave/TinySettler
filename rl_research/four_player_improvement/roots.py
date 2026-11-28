"""Replayable decision roots, deployable candidate actions and paired terminal rewards."""

import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from rl_research.four_player import (
    evaluate_trade,
    game as native,
    llm_panel,
    trade_game,
)
from rl_research.four_player.trading import Action, candidate_features

MANIFEST = llm_panel.RESULTS / "qwen3-trade257-e1-20261127/games/manifest.json"
DENSE_CHECKPOINT = (
    llm_panel.RESULTS
    / "four-player-grpo-opponent-arm1-20261127"
    / "plus-180min/turn-points-win/final.pt"
)


@lru_cache(maxsize=1)
def _manifest():
    data = json.loads(MANIFEST.read_text())
    if not (
        data["open_resources"]
        and data["opening_controller"] == "ppo"
        and data["trade_protocol"] == "direct-trades-v2"
        and data["checkpoint_sha256"] == trade_game.BOARD_HASH
    ):
        raise ValueError("Incompatible four-player game configuration")
    return data


def make_match(split, board, seat, *, native_ppo=False):
    """Fresh deterministic board. Board numbers are opaque and seats are zero-based."""
    if seat not in range(4):
        raise ValueError("Invalid focal seat")
    if not hasattr(trade_game, "BOARD_NET"):
        trade_game.initialize()
    return llm_panel.new_match(
        dict(_manifest(), split=split),
        board,
        seat,
        trade_game.BOARD_NET,
        "ppo" if native_ppo else "qwen",
    )


def action_key(action):
    return json.dumps(action, sort_keys=True, separators=(",", ":"))


def action_for(match, menu, index):
    """Convert a LOCAL menu slot to a replayable move. Deltas use native proposer sign."""
    if not 0 <= index < len(menu):
        raise ValueError("Local action slot is outside the menu")
    value = int(menu[index])
    if match.table.window is None:
        return {"kind": "board", "id": value}
    action = match.options[value]
    return {
        "kind": "trade",
        "action": action.kind,
        "delta": list(map(int, action.delta)),
        "partner": int(action.partner),
    }


def resolve_action(match, menu, action):
    """Return a LOCAL slot, validating and registering custom offers where applicable."""
    if match.table.window is None:
        if action["kind"] != "board" or action["id"] not in menu:
            raise ValueError("Illegal board move")
        return list(menu).index(action["id"])
    if action["kind"] != "trade":
        raise ValueError("Expected a trade action")
    option = Action(action["action"], tuple(action["delta"]), action["partner"])
    for slot, idx in enumerate(menu):
        if match.options[idx] == option:
            return slot
    direct = getattr(match, "direct_role", None)
    if (direct, option.kind) not in (
        ("offer", "offer"),
        ("reply", "counter"),
    ) or option.partner != -1:
        raise ValueError("Unavailable trade action")
    if len(option.delta) != 5 or any(
        type(v) is not int or abs(v) > 19 for v in option.delta
    ):
        raise ValueError("Invalid trade delta")
    sign = 1 if direct == "offer" else -1
    give, receive = [], []
    for name, change in zip(evaluate_trade.RESOURCES, option.delta, strict=True):
        delta = sign * change
        give.extend([name] * max(0, -delta))
        receive.extend([name] * max(0, delta))
    idx = match.resolve_direct(
        menu, {"action": option.kind, "give": give, "receive": receive}
    )
    return list(menu).index(idx)


def wire_action(match, menu, action):
    """Serialize a canonical candidate in the deployed model's decision schema."""
    slot = resolve_action(match, menu, action)
    role = getattr(match, "direct_role", None)
    if not role:
        return {"actionId": int(slot)}
    kind = action["action"]
    give, receive = [], []
    if kind in ("offer", "counter"):
        sign = 1 if role == "offer" else -1
        for resource, change in zip(
            evaluate_trade.RESOURCES, action["delta"], strict=True
        ):
            delta = sign * change
            give.extend([resource] * max(0, -delta))
            receive.extend([resource] * max(0, delta))
    return {"action": kind, "give": give, "receive": receive}


def play_action(match, menu, action, *, source="policy"):
    index = resolve_action(match, menu, action)
    match.play(int(menu[index]), source, menu)


def ppo_action(match, menu):
    """Greedy baseline on this match's standard menu, even after a custom proposal."""
    if match.table.window and len(match.options) != len(match.gains):
        options, gains = match.options, match.gains
        try:
            fresh = match.menu()
            return ppo_action(match, fresh)
        finally:
            match.options, match.gains = options, gains
    native_id = menu[0] if len(menu) == 1 else llm_panel.automatic(match, menu)
    return action_for(match, menu, list(menu).index(native_id))


@torch.inference_mode()
def candidates(match, menu, *, dense=None, extra=(), limit=4):
    """Anchor, alternate proposals, trade control and remaining PPO-ranked options."""
    if limit <= 0:
        raise ValueError("Candidate limit must be positive")
    options, gains = match.options, match.gains
    try:
        # Registered free-form offers have no corresponding trade-head feature row.
        # Compute frozen proposals on the original suggestions, as in live gameplay.
        fresh = match.menu()
        anchor = ppo_action(match, fresh)
        proposed = [anchor, *extra]
        if match.table.window is None:
            observation = torch.from_numpy(native.obs(match.board, match.state))[None]
            if dense is not None:
                model = (
                    native.cached(Path(dense))
                    if isinstance(dense, (str, Path))
                    else dense
                )
                logits, _ = model(observation)
                proposed.append(
                    action_for(match, fresh, int(logits[0, fresh].argmax()))
                )
            logits, _ = trade_game.BOARD_NET(observation)
            scores = logits[0, fresh]
        else:
            proposed.append(action_for(match, fresh, 0))
            features = candidate_features(
                match.table.window,
                match.options,
                match.gains,
                match.state,
                match.table.history,
            )
            scores = match.table.trade_head(
                match.table.context(match.table.window.seat).mean(0),
                torch.from_numpy(features),
                torch.ones(len(fresh), dtype=torch.bool),
            )
        order = np.argsort(-scores.flatten().numpy(), kind="stable")
        proposed.extend(action_for(match, fresh, int(i)) for i in order)
        unique = {}
        for action in proposed:
            key = action_key(action)
            if key not in unique:
                slot = resolve_action(match, fresh, action)
                unique[key] = action_for(match, fresh, slot)
            if len(unique) == limit:
                break
        return list(unique.values())
    finally:
        match.options, match.gains = options, gains


def _require_focal_choice(match, menu):
    if match.finished() or llm_panel.source_for(match, "qwen", menu) != "qwen":
        raise ValueError("Expected a genuine post-opening focal choice")


def root_record(match, menu, *, split, board, prefix):
    """Capture the state before consulting any tool or registering custom proposals."""
    _require_focal_choice(match, menu)
    if len(prefix) != len(match.history):
        raise ValueError("Action prefix length differs from live history")
    prompt_hash = llm_panel.digest(match.prompt(menu))
    role = match.table.window.role if match.table.window else "board"
    root = dict(
        split=split,
        board=int(board),
        seat=int(match.seat),
        layout=match.fingerprint,
        episode=int(match.episode),
        event=len(prefix),
        role=role,
        phase=min(2, max(0, (int(max(match.state["vp"])) - 2) // 3)),
        prompt_hash=prompt_hash,
        prefix=list(prefix),
    )
    root["root_id"] = llm_panel.digest(
        action_key(
            [
                root["layout"],
                root["episode"],
                root["event"],
                root["seat"],
                prefix,
                prompt_hash,
            ]
        )
    )
    return root


def restore_root(root):
    match = make_match(root["split"], root["board"], root["seat"])
    if match.fingerprint != root["layout"] or match.episode != root["episode"]:
        raise ValueError("Board or episode replay mismatch")
    for action in root["prefix"]:
        menu = match.menu()
        play_action(match, menu, action)
    menu = match.menu()
    actual = root_record(
        match, menu, split=root["split"], board=root["board"], prefix=root["prefix"]
    )
    if (
        actual["root_id"] != root["root_id"]
        or actual["prompt_hash"] != root["prompt_hash"]
    ):
        raise ValueError("Decision root replay mismatch")
    return match, menu


def collect_roots(
    split, board, seat, *, learner=None, max_roots=8, learner_probability=1.0
):
    """Roll in the supplied learner at sampled focal choices; uniformly reservoir-sample roots."""
    if max_roots < 1 or not 0 <= learner_probability <= 1:
        raise ValueError("Invalid sampling limits")
    match = make_match(split, board, seat)
    chooser = random.Random(native.seed(split, board, seat, "root-selection"))
    rollin = random.Random(native.seed(split, board, seat, "learner-rollin"))
    prefix, selected, seen = [], [], 0
    while not match.finished():
        menu = match.menu()
        active = llm_panel.source_for(match, "qwen", menu) == "qwen"
        if active:
            slot = seen if seen < max_roots else chooser.randrange(seen + 1)
            seen += 1
            if slot < max_roots:
                row = root_record(match, menu, split=split, board=board, prefix=prefix)
                if len(selected) == max_roots:
                    selected[slot] = row
                else:
                    selected.append(row)
        if active and learner is not None and rollin.random() < learner_probability:
            action = learner(match, menu)
        else:
            action = ppo_action(match, menu)
        play_action(match, menu, action)
        prefix.append(action)
    for row in selected:
        row["root_inclusion_probability"] = min(1, max_roots / seen)
        row["eligible_roots_in_game"] = seen
    return sorted(selected, key=lambda r: r["event"])


@torch.inference_mode()
def score_actions(match, menu, actions, *, worlds, namespace):
    """Common private-card/dice/theft worlds, actual trade responses, all-PPO continuation.

    Return winner seat IDs (0–3) by canonical action key. Distinct namespaces give
    independent screening, confirmation and gameplay-search samples.
    """
    _require_focal_choice(match, menu)
    if worlds <= 0 or not namespace:
        raise ValueError(
            "Supply a positive world count and an independent seed namespace"
        )
    keys = [
        native.seed(
            "4p-improvement",
            namespace,
            match.fingerprint,
            match.episode,
            match.seat,
            len(match.history),
            i,
        )
        for i in range(worlds)
    ]
    result = {}
    options, gains = match.options, match.gains
    try:
        for action in actions:
            key = action_key(action)
            if key in result:
                continue
            fresh = match.menu()
            idx = resolve_action(match, fresh, action)
            value = int(fresh[idx])
            trade = match.options[value] if match.table.window else None
            winners = []
            for seed in keys:
                table = match.table.fork(match.seat, seed)
                if trade is None:
                    table.apply_board(value)
                else:
                    table.choose(trade)
                if trade_game.continue_game(table, ("heuristic",) * 4) != "terminal":
                    raise RuntimeError("PPO continuation hit its cap")
                winners.append(int(table.winner()))
            result[key] = winners
    finally:
        match.options, match.gains = options, gains
    return result
