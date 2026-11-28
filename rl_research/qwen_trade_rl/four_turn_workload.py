"""Estimate how the training starts change decision counts using only frozen PPO."""

from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import torch

from .critical_positions import OUT
from .four_turn import clone_match, fourth_turn_cutoff, select_pilot, training_batches
from .positions import RUN, atomic, game, panel, read, restore


@torch.inference_mode()
def count(row):
    root, _ = restore(row)
    board_count = trade_count = 0
    for world in range(4):
        match = clone_match(
            root, game.seed("ppo-workload", row[1]["prompt_hash"], world)
        )
        cutoff = fourth_turn_cutoff(match)
        while not match.finished() and int(match.state["turns"]) < cutoff:
            menu = match.menu()
            source = panel.source_for(match, "qwen", menu)
            if source == "qwen":
                if match.table.window:
                    trade_count += 1
                else:
                    board_count += 1
            action = menu[0] if source == "forced" else panel.automatic(match, menu)
            match.play(action, "ppo", menu)
    return dict(board=board_count / 4, trade=trade_count / 4)


def main():
    plan = read(OUT / "training-plan.json")
    pilot = select_pilot(read(RUN / "positions.json"))
    train = training_batches(read(RUN / "prepared-balanced.json"), plan)
    with ProcessPoolExecutor(5, initializer=game.initialize) as pool:
        pilot_counts = list(pool.map(count, pilot))
        train_counts = list(pool.map(count, (r for batch in train[:48] for r in batch)))

    def average(counts):
        return {key: mean(x[key] for x in counts) for key in ("board", "trade")}

    result = dict(
        pilot=average(pilot_counts),
        train_first_16=average(train_counts[:128]),
        train_first_32=average(train_counts[:256]),
        train_first_48=average(train_counts),
        worlds_per_root=4,
        pilot_roots=len(pilot_counts),
        production_roots=len(train_counts),
    )
    atomic(OUT / "workload.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
