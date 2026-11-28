"""Force or cancel every recorded Kimi deal using the normal trade-confirmation rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from . import llm_panel as panel, trade_game as g
from .audit_trade_volume import compare
from .trading import Action
from rl_research.procedural.protocol import atomic, read


@torch.inference_mode()
def score(job):
    source, dest, name, pairs = job
    saved = read(source / "kimi" / name)
    r = saved["result"]
    seat = r["seat"] - 1
    m = panel.new_match(
        read(source / "manifest.json"), r["board"], seat, g.BOARD_NET, "kimi"
    )
    rows = []
    for event, move in enumerate(saved["moves"]):
        if move.get("kind") == "confirm" and seat in (move["seat"], move["partner"]):
            m.menu()
            actual = Action("confirm", tuple(move["terms"]), move["partner"])
            winners = compare(
                m.table,
                seat,
                (actual, Action("cancel")),
                ("all-closed", r["board"], seat, event),
                pairs,
            )
            table = [[0] * 4 for _ in range(4)]
            for deal, cancel in winners:
                table[deal][cancel] += 1
            rows.append(dict(event=event, winners_deal_by_cancel=table))
        panel.replay(m, "kimi", [move])
    assert m.finished() and m.table.winner() + 1 == r["winner"]
    atomic(dest / name, dict(board=r["board"], seat=seat + 1, deals=rows))
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=32)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = [
        (args.run, args.out, f.name, args.pairs)
        for f in sorted((args.run / "kimi").glob("board*.json"))
        if not (args.out / f.name).exists()
    ]
    with ProcessPoolExecutor(args.workers, initializer=g.initialize) as pool:
        for name in pool.map(score, jobs):
            print(name, flush=True)
