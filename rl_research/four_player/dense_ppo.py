"""Matched, time-budgeted dense-reward PPO experiments on the four-seat board actor."""

import argparse
import math
import multiprocessing as mp
import os
import random
import sqlite3
import time
from pathlib import Path

from . import game as f
from .dense_workers import Workers
from . import trade_game
from .trade_game import BOARD_CHECKPOINT, BOARD_HASH
from rl_research.bc_alpha_ppo.optimization import distribution, reset_value
from rl_research.procedural.protocol import atomic, checkpoint, read, sha, writer

np, torch = f.np, f.torch
STARTER_DIR = BOARD_CHECKPOINT.parents[1]
SPLIT = "dense-board-actor-20261126-final"
TRAIN, TEST = SPLIT + "-train", SPLIT + "-test"
ARMS = {"turn-points-win": 0.5, "turn-win": 0.0}
BATCH = 192
# Value regression uses units of twenty reward points in both arms.
VALUE_UNIT = 20.0


def init_worker(trade_path=None):
    global frozen, frozen_trade
    if trade_path is None:
        f.initialize()
        frozen = f.cached(BOARD_CHECKPOINT)
        frozen_trade = None
    else:
        trade_game.initialize()
        frozen = trade_game.BOARD_NET
        frozen_trade = trade_game.load_head(trade_path)


def fixture(index):
    game, _ = f.fresh(TEST, index, 0)
    return f.l.core.fingerprint(game.state.board.map)


@torch.inference_mode()
def episode(job, acting_model, *, train_split=TRAIN):
    split, index, seat, path, point_bonus = job
    training = split == train_split
    net = acting_model
    game, ep = f.fresh(split, index, seat)
    fp = f.l.core.fingerprint(game.state.board.map)
    table = None
    if frozen_trade is None:
        b, s = f.arrays(game)
    else:
        table = trade_game.Table(split, index, seat, None, starting_game=(game, ep))
        table.open_resources = True
        table.trade_head = frozen_trade
        b, s = table.board, table.state
    dice = random.Random(f.seed(ep, "dice"))
    theft = random.Random(f.seed(ep, "theft"))
    rng = np.random.default_rng(f.seed(ep, "policy"))
    turns = [0] * 4
    last_turn = None
    records = [[] for _ in range(4)]
    winner = -1
    for _ in range(20000):
        totals = s["vp"] + s["dev"][:, 4]
        if table is None:
            winners = np.flatnonzero(totals >= 10)
            winner = int(winners[-1]) if len(winners) else -1
        else:
            winner = table.winner()
        if winner >= 0 or int(s["turns"]) >= 1000:
            break
        if table is not None:
            table.open_window()
            if table.window is not None:
                options, gains = table.window.menu(b, s)
                table.choose(options[table.trade_choice(options, gains)])
                continue
        p = int(s["actor"])
        mask = f.mask_at(b, s)
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            a = int(legal[0])
        else:
            x = f.obs(b, s)
            acting = net if training or p == seat else frozen
            logits, v = acting(torch.from_numpy(x)[None])
            if training:
                lp = distribution(logits, torch.from_numpy(mask)[None])[0].numpy()
                weights = np.exp(lp[legal].astype(float))
                a = int(rng.choice(legal, p=weights / weights.sum()))
                cumulative = -turns[p] + point_bonus * int(totals[p])
                records[p].append((x, mask, a, lp[a], v.item(), cumulative))
            else:
                a = int(legal[logits[0].numpy()[legal].argmax()])
        if int(s["prompt"]) >= 2 and int(s["turns"]) != last_turn:
            turns[int(s["turn"])] += 1
            last_turn = int(s["turns"])
        if table is None:
            outcome = f.outcome(b, s, a, dice, theft)
            f.step(b, s, a, outcome)
        else:
            table.apply_board(a)
    totals = (s["vp"] + s["dev"][:, 4]).astype(int)
    views = []
    for p, rows in enumerate(records):
        if rows:
            x, masks, a, lp, v, cumulative = map(np.stack, zip(*rows))
            final = -turns[p] + point_bonus * totals[p] + 5 * (p == winner)
            rewards = np.diff(cumulative, append=final)
            assert cumulative[0] == 0 and rewards.sum() == final
            # Undiscounted rewards between the player's genuine choices, including
            # forced actions and off-turn changes. Terminal bootstrap is zero.
            values = v.astype(np.float32)
            delta = rewards / VALUE_UNIT + np.append(values[1:], 0) - values
            adv = np.empty_like(values)
            tail = 0.0
            for i in reversed(range(len(adv))):
                tail = delta[i] + 0.95 * tail
                adv[i] = tail
            views.append(dict(rows=(x, masks, a, lp, values, values + adv, adv)))
    row = dict(
        index=index,
        seat=seat,
        fingerprint=fp,
        episode_seed=ep,
        winner=winner,
        turns=turns,
        points=totals.tolist(),
        views=views,
    )
    if table is not None:
        row["trade_decisions"] = table.decisions
        row["confirmed_trades"] = table.counts["confirm"]
    return os.getpid(), time.process_time(), row


def run(
    out,
    arm,
    duration,
    boards,
    workers,
    cpu_target,
    *,
    eval_split=TEST,
    extra_heldout=(),
    optimizer_threads=1,
    train_split=TRAIN,
    trade_path=None,
):
    dest = out / arm
    dest.mkdir(exist_ok=True)
    _lock = writer(dest / "run.lock")
    assert sha(BOARD_CHECKPOINT) == BOARD_HASH
    points = ARMS[arm]
    ncpu = os.cpu_count()
    budget = cpu_target * ncpu
    torch.manual_seed(9271)
    torch.set_num_threads(optimizer_threads)
    model = f.Model()
    model.load_state_dict(torch.load(BOARD_CHECKPOINT, weights_only=True))
    reset_value(model)
    opt = torch.optim.Adam(model.parameters(), lr=3e-5)
    resume = dest / "resume.pt"
    st = dict(
        seconds=0.0,
        cpu_seconds=0.0,
        games=0,
        iterations=0,
        choices=0,
        steps=0,
        truncations=0,
    )
    if resume.exists():
        ck = torch.load(resume, weights_only=True)
        assert ck["arm"] == arm and ck["starter"] == BOARD_HASH
        st = ck["state"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
    panel = read(out / "boards.json")
    assert len(panel) == boards
    heldout = set(panel).union(extra_heldout)
    fleet = Workers(model, workers, train_split=train_split, trade_path=trade_path)
    try:
        start, c0 = time.monotonic(), fleet.cpu()
        offset, consumed = st["seconds"], st["cpu_seconds"]

        def session_stats(wall, c):
            return dict(
                session_cpu_pct=100 * c / ncpu / wall,
                session_seconds=wall,
                session_start_seconds=offset,
                session_target_pct=100 * cpu_target,
            )

        def pace():
            c = fleet.cpu() - c0
            time.sleep(max(0.0, c / budget - (time.monotonic() - start)))
            return time.monotonic() - start, c

        while st["seconds"] < duration:
            steps, choices, truncated = fleet.update(
                opt, st["games"], BATCH, points, st["iterations"], heldout
            )
            st["games"] += BATCH
            st["steps"] += steps
            st["iterations"] += 1
            st["choices"] += choices
            st["truncations"] += truncated
            wall, c = pace()
            st.update(seconds=offset + wall, cpu_seconds=consumed + c)
            checkpoint(
                resume,
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    state=st,
                    arm=arm,
                    starter=BOARD_HASH,
                ),
            )
            atomic(
                dest / "progress.json",
                dict(
                    stage="training",
                    **session_stats(wall, c),
                    cpu_pct=(
                        100 * st["cpu_seconds"] / ncpu / st["seconds"]
                        if st["seconds"]
                        else 0.0
                    ),
                    **st,
                ),
            )
        final = dest / "final.pt"
        if not final.exists():
            checkpoint(final, model.state_dict())
        assert duration == 0 or st["steps"] > 0
        atomic(
            dest / "training.json",
            dict(
                starter=BOARD_HASH,
                sha256=sha(final),
                **(session_stats(wall, c) if st["seconds"] > offset else {}),
                cpu_pct=(
                    100 * st["cpu_seconds"] / ncpu / st["seconds"]
                    if st["seconds"]
                    else 0.0
                ),
                **st,
            ),
        )
        c0, start = fleet.cpu(), time.monotonic()
        for i in range(0, boards, 16):
            shard = dest / f"eval-{i:04}.json"
            if shard.exists():
                continue
            jobs = [
                (eval_split, j, p, str(final), points)
                for j in range(i, min(i + 16, boards))
                for p in range(4)
            ]
            rows = fleet.evaluate(jobs)
            for row in rows:
                assert row["fingerprint"] == panel[row["index"]]
                del row["views"]
            pace()
            atomic(shard, rows)
            atomic(
                dest / "progress.json",
                dict(
                    stage="evaluation", games=4 * min(i + 16, boards), total=4 * boards
                ),
            )
    finally:
        fleet.close()


def summary(out, boards):
    panel = read(out / "boards.json")
    stats, arrays, keys = {}, [], []
    for arm in ARMS:
        rows = [
            r for file in sorted((out / arm).glob("eval-*.json")) for r in read(file)
        ]
        assert [(r["index"], r["seat"], r["fingerprint"]) for r in rows] == [
            (i, p, panel[i]) for i in range(boards) for p in range(4)
        ]
        keys.append([r["episode_seed"] for r in rows])
        wins = np.array([r["winner"] == r["seat"] for r in rows]).reshape(boards, 4)
        arrays.append(wins.mean(1))
        stats[arm] = dict(
            wins=int(wins.sum()),
            games=len(rows),
            win_rate=wins.mean(),
            seat_wins=wins.sum(0).tolist(),
            truncations=sum(r["winner"] < 0 for r in rows),
            mean_player_turns=np.mean([sum(r["turns"]) for r in rows]),
            training=read(out / arm / "training.json"),
        )
    assert keys[0] == keys[1]
    delta = arrays[0] - arrays[1]
    rng = np.random.default_rng(9271)

    def interval(values):
        return np.quantile(
            [values[rng.integers(boards, size=boards)].mean() for _ in range(10000)],
            [0.025, 0.975],
        ).tolist()

    for arm, values in zip(ARMS, arrays):
        stats[arm]["ci95"] = interval(values)
    stats["paired_point_bonus_effect"] = dict(
        difference=delta.mean(), ci95=interval(delta)
    )
    atomic(out / "results.json", stats)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--boards", type=int, default=1000)
    parser.add_argument("--cpu-percent", type=float, default=40.0)
    args = parser.parse_args()
    if not 0 < args.cpu_percent <= 100:
        parser.error("--cpu-percent must be between 0 and 100")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    _lock = writer(out / "campaign.lock")
    workers = min(os.cpu_count(), math.ceil(os.cpu_count() * 0.8))
    config = dict(
        seconds=args.seconds,
        boards=args.boards,
        cpu_target=args.cpu_percent / 100,
        workers_per_arm=workers,
        starter=str(BOARD_CHECKPOINT),
        starter_sha256=BOARD_HASH,
        rollout_batch=BATCH,
        train_split=TRAIN,
        eval_split=TEST,
        training="four-seat sampled self-play",
        eval="greedy learner vs three greedy starters",
        turn_cost=-1,
        win_bonus=5,
        point_bonuses=ARMS,
        unit=VALUE_UNIT,
    )
    if (out / "config.json").exists():
        previous = read(out / "config.json")
        comparable = dict(previous, cpu_target=config["cpu_target"])
        assert comparable == config
        if previous["cpu_target"] != config["cpu_target"]:
            atomic(
                out / f"cpu-change-{time.time_ns()}.json",
                dict(
                    previous=previous["cpu_target"],
                    current=config["cpu_target"],
                    checkpoints={
                        arm: read(out / arm / "progress.json") for arm in ARMS
                    },
                ),
            )
    atomic(out / "config.json", config)
    with sqlite3.connect(f"file:{STARTER_DIR}/boards.sqlite?mode=ro", uri=True) as db:
        panel = [fixture(i) for i in range(args.boards)]
        assert len(set(panel)) == args.boards
        assert not any(
            db.execute("select 1 from boards where fp=?", (fp,)).fetchone()
            for fp in panel
        )
    atomic(out / "boards.json", panel)
    ctx = mp.get_context("spawn")
    children = [
        ctx.Process(
            target=run,
            args=(out, arm, args.seconds, args.boards, workers, config["cpu_target"]),
        )
        for arm in ARMS
    ]
    for child in children:
        child.start()
    for child in children:
        child.join()
    if any(c.exitcode for c in children):
        raise RuntimeError(f"Arm exit codes {[c.exitcode for c in children]}")
    summary(out, args.boards)


if __name__ == "__main__":
    main()
