"""Compare frozen value heads on paired continuation outcomes. Run from the repo root."""

import argparse
import gzip
import json
import multiprocessing as mp
import random
from pathlib import Path

from rl_research.four_player import game as four, trade_game
from rl_research.bc_alpha_ppo.optimization import distribution
from rl_research.bc_dagger_stage1 import core
from rl_research.t4_backend import backend, layout, rollout
from rl_research.critic_benchmark.benchmark import winner_rows

np, torch = four.np, four.torch
RESULTS = Path(__file__).resolve().parent / "results"
PROCEDURAL = RESULTS / "procedural-20261119T0448Z"
SELF = RESULTS / "selfplay-mac-60pct-20261119T1435Z"
FOUR = trade_game.PARENT
DENSE = RESULTS / "four-player-grpo-opponent-arm1-20261127"
TRADE = RESULTS / "four-player-trade-head-20261124T2325Z/ppo.pt"
OUT = RESULTS / "value-mc-20261127"
DUEL_ACTOR = SELF / "selfplay-final.pt"
N_SELECT, N_TEST, REPEATS = 240, 480, 16
PHASES = ("setup", "middle", "late")


def candidates():
    duel = [
        *sorted(
            (RESULTS / "ppo-ab2-mac-hour-20261118T000634Z/two-hour/archives").glob(
                "*.pt.gz"
            )
        ),
        PROCEDURAL / "selected-bc.pt",
        *sorted(PROCEDURAL.glob("ppo-[0-9]*.pt")),
        *sorted(SELF.glob("selfplay-*.pt")),
    ]
    win4 = [
        FOUR / "bc.pt",
        FOUR / "ppo-hour-1.pt",
        FOUR / "ppo-last.pt",
        *sorted((FOUR / "monitor").glob("*.pt")),
    ]
    dense = sorted(DENSE.glob("plus-*/turn-points-win/final.pt"))
    dense = [p for p in dense if "000min" not in str(p)]
    dense += [
        RESULTS / f"{run}/turn-points-win/final.pt"
        for run in (
            "four-player-dense-20261126",
            "four-player-dense-20261126-arm1-90min",
        )
    ]
    dense.append(
        RESULTS
        / "four-player-dense-20261126-arm1-90min/midpoint/turn-points-win/final.pt"
    )
    return {"duel": duel, "four": win4, "dense": dense}


def load(path, duel):
    model = core.Model() if duel else four.Model()
    if path.suffix == ".gz":
        with gzip.open(path) as file:
            state = torch.load(file, weights_only=True, map_location="cpu")
    else:
        state = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(state["model"] if duel else state)
    return model.eval().requires_grad_(False)


def initialize(mode):
    global net, simulator, trade_head
    torch.set_num_threads(1)
    if mode == "duel":
        simulator = backend.Backend("cpu")
        net = load(DUEL_ACTOR, True)
    else:
        trade_game.initialize()
        trade_head = trade_game.load_head(TRADE)
        net = (
            load(DENSE / "plus-180min/turn-points-win/final.pt", False)
            if mode == "dense"
            else trade_game.BOARD_NET
        )


def eligible(state, phase, threshold):
    if phase == 0:
        return state["prompt"] < 2
    return state["prompt"] >= 2 and max(state["vp"]) >= threshold


def duel_game(board, states, keys, focal, stop=None):
    batch = backend.Batch(simulator, [board] * len(states), states)
    dice = [random.Random(four.seed(k, "dice")) for k in keys]
    theft = [random.Random(four.seed(k, "theft")) for k in keys]
    for _ in range(20000):
        current = batch.snapshot()
        winners = winner_rows(current)
        active = np.flatnonzero((winners < 0) & (current["turns"] < 1000))
        if not len(active):
            break
        masks = batch.masks()
        ids = np.full(len(states), -1, np.int32)
        ids[active] = masks[active].argmax(axis=1)
        choice = active[masks[active].sum(axis=1) > 1]
        if len(choice):
            obs = batch.obs(choice, current["actor"][choice])
            if stop and current[0]["actor"] == focal and eligible(current[0], *stop):
                return current[0].copy(), obs[0].copy()
            logits = net(torch.from_numpy(obs))[0].numpy()
            ids[choice] = np.where(masks[choice], logits, -np.inf).argmax(axis=1)
        outcomes = np.full(len(states), -1, np.int32)
        for k in active:
            outcomes[k] = rollout.live_outcome(
                current[k], board, ids[k], dice[k] if ids[k] == 331 else theft[k]
            )
        batch.step(ids, outcomes)
    return None if stop else winner_rows(batch.snapshot())


def four_game(table, focal, last_turn=None, stop=None, policy_rng=None):
    # Exactly the turn-charge boundary used in dense_ppo.episode.
    charges = 0
    state = table.state
    for _ in range(20000):
        w = table.winner()
        if w >= 0 or state["turns"] >= 1000:
            break
        table.open_window()
        if table.window is not None:
            options, gains = table.window.menu(table.board, state)
            table.choose(options[table.trade_choice(options, gains)])
            continue
        legal = np.flatnonzero(four.mask_at(table.board, state))
        if (
            len(legal) > 1
            and stop
            and state["actor"] == focal
            and eligible(state, *stop)
        ):
            return four.obs(table.board, state), last_turn
        if state["prompt"] >= 2 and state["turns"] != last_turn:
            charges += int(state["turn"] == focal)
            last_turn = int(state["turns"])
        if policy_rng is None or len(legal) == 1:
            table.board_step(legal)
        else:
            x = torch.from_numpy(four.obs(table.board, state))[None, :]
            logits = net(x)[0]
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask[0, legal] = True
            weights = distribution(logits, mask)[0, legal].double().exp().numpy()
            table.apply_board(int(policy_rng.choice(legal, p=weights / weights.sum())))
    return None if stop else (table.winner(), charges)


@torch.inference_mode()
def evaluate_board(job, *, roots_only=False):
    mode, split, i = job
    namespace = f"value-mc-20261127-{mode}-{split}"
    phase = i % 3
    focal = (i // 3) % (2 if mode == "duel" else 4)
    key = four.seed(namespace, i)
    threshold = (0, 3 + key % 3, 6 + key % 3)[phase]
    stop = phase, threshold
    if mode == "duel":
        game = core.Game([core.Player(c) for c in core.COLORS], seed=key)
        board, state = layout.board_array(game), layout.state_array(game)
        fp = core.fingerprint(game.state.board.map)
        root = duel_game(board, [state], [key], focal, stop)
    else:
        table = trade_game.Table(namespace, i, focal, None)
        table.open_resources, table.trade_head = True, trade_head
        fp = table.fp
        policy_rng = (
            np.random.default_rng(four.seed(key, "policy")) if mode == "dense" else None
        )
        root = four_game(table, focal, stop=stop, policy_rng=policy_rng)
    row = dict(
        mode=mode,
        split=split,
        index=i,
        board=fp,
        phase=PHASES[phase],
        seat=focal,
        threshold=threshold,
    )
    if root is None:
        return row, None
    if roots_only:
        return row, root[1] if mode == "duel" else root[0]
    keys = [four.seed(namespace, i, "mc", j) for j in range(REPEATS)]
    if mode == "duel":
        state, obs = root
        worlds = [
            w
            for j in range(0, REPEATS, 2)
            for w in backend.sample(state, keys[j], False)[0]
        ]
        winners = duel_game(board, worlds, keys, focal)
    else:
        obs, last_turn = root
        wins, rewards = [], []
        points = int(table.state["vp"][focal] + table.state["dev"][focal, 4])
        for k in keys:
            child = table.fork(focal, k)
            policy_rng = (
                np.random.default_rng(four.seed(k, "policy"))
                if mode == "dense"
                else None
            )
            w, turns = four_game(child, focal, last_turn, policy_rng=policy_rng)
            final_points = int(child.state["vp"][focal] + child.state["dev"][focal, 4])
            wins.append(w)
            rewards.append(-turns + 0.5 * (final_points - points) + 5 * (focal == w))
        row["returns"] = rewards
        winners = np.array(wins)
    row["winners"] = winners.tolist()
    return row, obs


def run(mode, workers):
    jobs = [
        (mode, split, i)
        for split, n in (("selection", N_SELECT), ("test", N_TEST))
        for i in range(n)
    ]
    rows, observations = [], []
    with mp.get_context("spawn").Pool(
        workers, initializer=initialize, initargs=(mode,)
    ) as pool:
        for row, obs in pool.imap(evaluate_board, jobs, chunksize=2):
            if obs is not None:
                row["obs_index"] = len(observations)
                observations.append(obs)
            rows.append(row)
            if len(rows) % 120 == 0:
                print(mode, len(rows), "/", len(jobs), flush=True)
    assert len({r["board"] for r in rows}) == len(rows)
    x = torch.from_numpy(np.stack(observations))
    torch.set_num_threads(2)
    for group, paths in candidates().items():
        if (group == "duel") != (mode == "duel") or (
            mode == "dense" and group != "dense"
        ):
            continue
        for path in paths:
            model = load(path, mode == "duel")
            with torch.inference_mode():
                raw = model(x)[1]
                pred = (20 * raw if group == "dense" else raw.sigmoid()).tolist()
            for row in rows:
                if "obs_index" in row:
                    row.setdefault(group, {})[str(path.relative_to(RESULTS))] = pred[
                        row["obs_index"]
                    ]
    OUT.mkdir(exist_ok=True)
    with gzip.open(OUT / f"{mode}-roots.jsonl.gz", "wt") as file:
        for row in rows:
            print(json.dumps(row), file=file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("duel", "four", "dense"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.workers)
