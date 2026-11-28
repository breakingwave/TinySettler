"""Measure how difficult the completed training positions were for frozen PPO."""

import statistics
from concurrent.futures import ProcessPoolExecutor

import torch

from rl_research.procedural.protocol import atomic, read
from .four_turn import (
    ENDINGS,
    EXPERIMENT,
    clone_match,
    fourth_turn_cutoff,
    init_endings,
    score_leaf,
)
from .four_turn_campaign import OUT
from .positions import RUN, game, panel, restore, rows


@torch.inference_mode()
def replay(job):
    index, board, spec = job
    root, _ = restore((board, spec))
    h = spec["prompt_hash"]
    domain = f"production-{index}"
    match = clone_match(root, game.seed(EXPERIMENT, domain, h, "prefix"))
    cutoff = fourth_turn_cutoff(match)
    decisions = 0
    while not match.finished() and int(match.state["turns"]) < cutoff:
        # This is PPO's native trade menu, including when it controls the focal seat.
        menu = panel.TradeMatch.menu(match)
        source = panel.source_for(match, "ppo", menu)
        action = menu[0] if source == "forced" else panel.automatic(match, menu)
        match.play(action, source, menu)
        decisions += source != "forced"
    if match.table.winner() < 0 and int(match.state["turns"]) != cutoff:
        raise ValueError("PPO prefix ended early")
    seeds = [game.seed(EXPERIMENT, domain, h, "ending", j) for j in range(ENDINGS)]
    winners, count = score_leaf(match.table, board["seat"], seeds)
    return h, dict(
        update=index + 1,
        layout=board["layout"],
        seat=board["seat"],
        winners=winners,
        simulations=count,
        wins=winners.count(board["seat"]),
        prefix_decisions=decisions,
    )


def main():
    state = read(OUT / "training-live.json")
    if state["domain"] != "production":
        raise ValueError("Expected the production training receipt")
    training = {
        r["prompt_hash"]: (b, r)
        for b, r in rows(read(RUN / "prepared-balanced.json"), "train")
    }
    path = OUT / "ppo-training-control.json"
    saved = read(path)["roots"] if path.exists() else {}
    todo = []
    for index, step in enumerate(state["updates"]):
        for spec in step["roots"]:
            h = spec["prompt_hash"]
            if h in saved and saved[h]["update"] != index + 1:
                raise ValueError("Mismatched training seeds")
            if h not in saved:
                todo.append((index, *training[h]))
    if todo:
        with ProcessPoolExecutor(3, initializer=init_endings) as pool:
            for h, result in pool.map(replay, todo):
                saved[h] = result
    summary = []
    for i, step in enumerate(state["updates"], 1):
        roots = step["roots"]
        controls = [saved[r["prompt_hash"]] for r in roots]
        if any(
            (c["layout"], c["seat"]) != (r["layout"], r["seat"])
            for c, r in zip(controls, roots, strict=True)
        ):
            raise ValueError("Different PPO control position")
        qwen = statistics.mean(v for r in roots for v in r["rewards"])
        ppo = statistics.mean(c["wins"] / ENDINGS for c in controls)
        summary.append(dict(update=i, qwen=qwen, ppo=ppo, difference=qwen - ppo))
    atomic(
        path,
        dict(parent=state["parent"], endings=ENDINGS, updates=summary, roots=saved),
    )
    print(
        len(summary),
        "updates,",
        len(saved),
        "matched four-turn PPO controls",
        flush=True,
    )


if __name__ == "__main__":
    main()
