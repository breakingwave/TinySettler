"""Score recorded Kimi board moves and their matched PPO alternatives at the same root."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import llm_panel as panel
from . import trade_game as game
from rl_research.procedural.protocol import atomic, read


def compare(match, actions, domain, board, seat, event, pairs):
    joint = np.zeros((2, 2), dtype=int)
    for i in range(pairs):
        seed = game.seed("board-choice-audit", domain, board, seat, event, i)
        wins = []
        for action in actions:
            child = match.table.fork(seat, seed)
            assert child.open_resources and child.trade_head is not None
            assert game.native.mask_at(child.board, child.state)[action]
            child.apply_board(action)
            assert game.continue_game(child, ("heuristic",) * 4) == "terminal"
            wins.append(int(child.winner() == seat))
        joint[tuple(wins)] += 1
    return joint.tolist()


@torch.inference_mode()
def audit(job):
    source, dest, name, pairs, domain, selected = job
    saved = read(source / "kimi" / name)
    control = read(source / "ppo" / name)
    result = saved["result"]
    seat = result["seat"] - 1
    board = result["board"]
    manifest = read(source / "manifest.json")
    match = panel.new_match(manifest, board, seat, game.BOARD_NET, "kimi")
    assert saved["status"] == control["status"] == "complete"
    assert saved["moves"][:16] == control["moves"][:16]
    assert all(m["source"] in ("ppo", "forced") for m in saved["moves"][:16])
    rows = []

    def record(m, menu, move):
        event = len(m.history)
        if m.table.window or (selected is not None and event not in selected):
            return
        a, b = move["action"], panel.automatic(m, menu)
        assert a in menu and b in menu and a == menu[move["decision"]["action_id"]]
        assert event >= 16 and m.state["actor"] == seat
        kinds = [game.l.TABLE[x][0].value for x in (a, b)]
        row = dict(
            event=event,
            turn=int(m.state["turns"]),
            choices=[a, b],
            kinds=kinds,
            labels=[m.label(x, seat) for x in (a, b)],
            hand=m.state["hand"][seat].tolist(),
            vp=m.state["vp"].tolist(),
            own_vp=int(m.state["vp"][seat] + m.state["dev"][seat, 4]),
            free_roads=int(m.state["free"]),
            phase=int(m.state["prompt"]),
            legal=list(map(int, menu)),
        )
        if a != b:
            before = m.state.tobytes()
            row["joint"] = compare(m, (a, b), domain, board, seat, event, pairs)
            assert m.state.tobytes() == before
        rows.append(row)

    panel.replay(match, "kimi", saved["moves"], on_decision=record)
    assert match.finished() and match.table.winner() + 1 == result["winner"]
    assert len(rows) == (
        len(selected)
        if selected is not None
        else sum(
            m.get("source") == "kimi" and m["action"] != "trade" for m in saved["moves"]
        )
    )
    atomic(
        dest / name,
        dict(
            board=board,
            seat=seat + 1,
            result=result,
            domain=domain,
            pairs=pairs,
            rows=rows,
        ),
    )
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--domain", required=True)
    p.add_argument("--selection", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    subset = read(args.selection) if args.selection else None
    jobs = []
    for f in sorted((args.source / "kimi").glob("board-*.json")):
        if subset is not None and f.name not in subset:
            continue
        if (args.out / f.name).exists():
            done = read(args.out / f.name)
            assert done["pairs"] == args.pairs and done["domain"] == args.domain
            continue
        jobs.append(
            (
                args.source,
                args.out,
                f.name,
                args.pairs,
                args.domain,
                None if subset is None else set(subset[f.name]),
            )
        )
    with ProcessPoolExecutor(args.workers, initializer=game.initialize) as pool:
        for name in pool.map(audit, jobs):
            print(name, flush=True)


if __name__ == "__main__":
    main()
