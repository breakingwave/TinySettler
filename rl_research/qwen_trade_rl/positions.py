"""Build common Catan decision roots and score moves with independent terminal worlds."""

import hashlib
import random
import sqlite3
from concurrent.futures import ProcessPoolExecutor

import torch

from rl_research.four_player import llm_panel as panel, trade_game as game
from rl_research.procedural.protocol import atomic, read

RESULTS = panel.RESULTS
RUN = RESULTS / "qwen4p-trl-8h-v1"
ARCHIVE = RESULTS / "qwen3-trade50-sft-20261125/games/adapted/manifest.json"
START_SHA = "b490dfc37c793bf46f0bb19ee469ef276e353a1f864fe295beb24da9f8a534fa"


def match_for(split, board, seat):
    manifest = read(ARCHIVE)
    assert manifest["llms"]["qwen"]["adapter_sha256"] == START_SHA
    return panel.new_match(
        dict(manifest, split=split), board, seat, game.BOARD_NET, "qwen"
    )


@torch.inference_mode()
def collect(job, lead_in=None):
    split, board, n = job
    seat = (board - 1) % 4
    match = match_for(split, board, seat)
    history, candidates = [], []
    while not match.finished():
        menu = match.menu()
        if panel.source_for(match, "qwen", menu) == "qwen":
            role = match.table.window.role if match.table.window else "board"
            vp = int(max(match.state["vp"]))
            candidates.append(
                dict(
                    event=len(history),
                    role=role,
                    phase=min(2, max(0, (vp - 2) // 3)),
                    prompt_hash=panel.digest(match.prompt(menu)),
                )
            )
        override = lead_in.get(len(history)) if lead_in else None
        if override is not None:
            if match.direct_role:
                idx = match.resolve_direct(menu, override["trade_action"])
            else:
                idx = override["action_id"]
            action = menu[idx]
            history.append(override)
        else:
            action = menu[0] if len(menu) == 1 else panel.automatic(match, menu)
            history.append(int(action))
        match.play(action, "ppo", menu)
    rng = random.Random(game.seed(split, board, "sample"))
    selected = []
    for trade in (False, True):
        lower = max(lead_in, default=-1) if lead_in else -1
        pool = [
            r
            for r in candidates
            if r["event"] > lower and (r["role"] != "board") == trade
        ]
        rng.shuffle(pool)
        while pool and sum((r["role"] != "board") == trade for r in selected) < n // 2:

            def coverage(row):
                return sum(
                    s["role"] == row["role"] and s["phase"] == row["phase"]
                    for s in selected
                )

            chosen = min(pool, key=coverage)
            selected.append(chosen)
            pool.remove(chosen)
    return dict(
        split=split,
        board=board,
        seat=seat,
        layout=match.fingerprint,
        episode=match.episode,
        moves=history,
        roots=selected,
    )


def restore(row, *, observe=None):
    board, root = row
    match = match_for(board["split"], board["board"], board["seat"])
    assert match.fingerprint == board["layout"] and match.episode == board["episode"]
    for a in board["moves"][: root["event"]]:
        menu = match.menu()
        if observe is not None:
            observe(match, menu)
        if isinstance(a, dict):
            idx = (
                match.resolve_direct(menu, a["trade_action"])
                if match.direct_role
                else a["action_id"]
            )
            a = menu[idx]
        match.play(a, "ppo", menu)
    menu = match.menu()
    assert panel.digest(match.prompt(menu)) == root["prompt_hash"]
    return match, menu


@torch.inference_mode()
def terminal_scores(row, choices, worlds, domain, with_transitions=False):
    match, menu = restore(row)
    assert match.table.open_resources and match.table.trade_head is not None
    successors = {}
    root_state = match.state.tobytes()
    scores = {}
    for key, decision in choices.items():
        if decision is None:
            scores[key] = []
            continue
        local_menu = list(match.menu())
        if match.direct_role:
            i = match.resolve_direct(local_menu, decision["trade_action"])
        else:
            i = decision["action_id"]
        action = local_menu[i]
        option = match.options[action] if match.table.window else None
        winners = []
        successors[key] = []
        for j in range(worlds):
            seed = game.seed(
                "qwen4p-rl8h", domain, row[0]["layout"], match.seat, row[1]["event"], j
            )
            child = match.table.fork(match.seat, seed)
            if option is None:
                child.apply_board(action)
            else:
                child.choose(option)
            if with_transitions:
                window = child.window
                window_state = (
                    (window.owner, window.opening, window.replies) if window else None
                )
                signature = hashlib.sha256(
                    b"".join(
                        child.state[name].tobytes() for name in child.state.dtype.names
                    )
                    + child.history.tobytes()
                    + repr(window_state).encode()
                ).hexdigest()
                successors[key].append(signature)
            status = game.continue_game(child, ("heuristic",) * 4)
            winners.append(child.winner() if status == "terminal" else -1)
        if (
            match.state.tobytes() != root_state
            or panel.digest(match.prompt(match.menu())) != row[1]["prompt_hash"]
        ):
            raise ValueError("Terminal simulation changed the root")
        scores[key] = winners
    return (scores, successors) if with_transitions else scores


def rows(data, part):
    pairs = [(board, r) for board in data[part] for r in board["roots"]]
    random.Random(game.seed("qwen4p-rl8h", part, "order")).shuffle(pairs)
    return pairs


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    exclude = set()
    for path in RESULTS.glob("*/manifest.json"):
        data = read(path)
        if isinstance(data, dict):
            exclude.update(
                b["sha256"]
                for b in data.get("boards", [])
                if isinstance(b, dict) and "sha256" in b
            )
    for count in (70, 100, 300):
        path = RESULTS / f"qwen-catan-sft-{count}-boards/splits.json"
        if path.exists():
            exclude.update(read(path))
    split = read(
        RESULTS
        / "kimi-4p-open-trade-v2-trade-aware-100/verified-first-65/qwen3-sft-50-games/split.json"
    )
    for partition in split.values():
        exclude.update(partition["board_sha256"])
    db = sqlite3.connect(
        (RESULTS / "four-player-mac-20261123/boards.sqlite").as_uri() + "?mode=ro",
        uri=True,
    )
    data = {}
    with ProcessPoolExecutor(6, initializer=game.initialize) as pool:
        for part, count, n in (("pilot", 16, 4), ("dev", 32, 4), ("train", 256, 8)):
            data[part] = []
            for board in pool.map(
                collect, [(f"qwen4p-rl8h-v1-{part}", i, n) for i in range(1, count + 1)]
            ):
                fp = board["layout"]
                if (
                    fp in exclude
                    or db.execute("select 1 from boards where fp=?", (fp,)).fetchone()
                ):
                    raise ValueError("Layout overlap")
                exclude.add(fp)
                data[part].append(board)
            atomic(RUN / "positions.json", data)
            print(part, len(data[part]), len(rows(data, part)), flush=True)
    db.close()


if __name__ == "__main__":
    prepare()


@torch.inference_mode()
def next_leadin(board, decisions):
    """Replay earlier SFT commitments, then expose the next actual focal choice."""
    m = match_for(board["split"], board["board"], board["seat"])
    moves = []
    while not m.finished():
        menu = m.menu()
        if panel.source_for(m, "qwen", menu) == "qwen":
            if len(moves) not in decisions:
                root = dict(event=len(moves), prompt_hash=panel.digest(m.prompt(menu)))
                return dict(board, moves=moves), root
            d = decisions[len(moves)]
            idx = (
                m.resolve_direct(menu, d["trade_action"])
                if m.direct_role
                else d["action_id"]
            )
            a = menu[idx]
            moves.append(d)
        else:
            a = menu[0] if len(menu) == 1 else panel.automatic(m, menu)
            moves.append(int(a))
        m.play(a, "ppo", menu)
    raise ValueError("Game finished before its SFT lead-in")
