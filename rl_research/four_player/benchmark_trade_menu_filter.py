"""Matched PPO trading experiment on saved Kimi fixtures, changing only focal menu filtering."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from . import llm_panel, trade_game as g
from rl_research.procedural.protocol import read, atomic


def play(table, seat, filtered):
    deals = 0
    while True:
        status, menu = table.advance()
        if status == "terminal":
            return [int(table.winner() == seat), deals, table.winner()]
        assert status == "trade"
        w = table.window
        if filtered and w.seat == seat and w.role in ("offer", "reply"):
            menu = w.menu(table.board, table.state, payable_only=True)
        actions, gains = menu
        a = actions[table.trade_choice(actions, gains)]
        deals += int(a.kind == "confirm" and seat in (w.owner, a.partner))
        table.choose(a)


@torch.inference_mode()
def run(job):
    source, dest, name, reps = job
    manifest = read(source / "manifest.json")
    saved = read(source / "ppo" / name)
    r = saved["result"]
    seat = r["seat"] - 1

    def initial():
        m = llm_panel.new_match(manifest, r["board"], seat, g.BOARD_NET, "ppo")
        llm_panel.replay(m, "ppo", saved["moves"][:16])
        assert int(m.state["prompt"]) == 2
        return m.table

    control = play(initial(), seat, False)
    assert control[2] == r["winner"] - 1
    assert control[1] == sum(
        m.get("kind") == "confirm" and seat in (m["seat"], m["partner"])
        for m in saved["moves"]
    )
    matched = [control, play(initial(), seat, True)]
    root = initial()
    fresh = []
    for i in range(reps):
        key = g.seed("menu-only-trading-20261125", r["episode_seed"], i)
        fresh.append([play(root.fork(seat, key), seat, flag) for flag in (False, True)])
    atomic(
        dest / name, dict(board=r["board"], seat=seat + 1, matched=matched, fresh=fresh)
    )
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = [
        (args.run, args.out, f.name, args.reps)
        for f in sorted((args.run / "kimi").glob("board*.json"))
        if not (args.out / f.name).exists()
    ]
    with ProcessPoolExecutor(args.workers, initializer=g.initialize) as pool:
        for name in pool.map(run, jobs):
            print(name, flush=True)
