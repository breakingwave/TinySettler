"""Offline attribution of accepted trades in matched Kimi and all-PPO trajectories."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from . import direct_trade, llm_panel as panel, trade_game as g
from .trading import Action
from rl_research.procedural.protocol import atomic, read

IDLE = {"pass", "decline", "cancel"}


def payable(t, act):
    w = t.window
    if act.kind not in ("offer", "counter"):
        return True
    others = [w.owner] if w.role == "reply" else [i for i in range(4) if i != w.owner]
    sign = 1 if w.role == "offer" else -1
    return any(
        (t.state["hand"][i] - sign * g.np.asarray(act.delta) >= 0).all() for i in others
    )


def compare(table, focal, candidates, root_id, pairs):
    winners = []
    for i in range(pairs):
        key = g.seed("trade-volume-nov25", *root_id, i)
        result = []
        for choice in candidates:
            child = table.fork(focal, key)
            child.choose(choice)
            assert child.trade_head is not None and child.open_resources
            assert g.continue_game(child, ("heuristic",) * 4) == "terminal"
            result.append(child.winner())
        winners.append(result)
    return winners


@torch.inference_mode()
def run(job):
    source, dest, name, pairs = job
    manifest = read(source / "manifest.json")
    output = {}
    for arm in ("kimi", "ppo"):
        raw = read(source / arm / name)
        r = raw["result"]
        seat = r["seat"] - 1
        b = r["board"]
        m = panel.new_match(manifest, b, seat, g.BOARD_NET, arm)
        rows = []
        closed = []
        samples = defaultdict(list)
        pending = {}
        for ix, move in enumerate(raw["moves"]):
            m.menu()
            kind = move.get("kind")
            t = m.table
            w = t.window
            if w and kind:
                actual = Action(kind, tuple(move["terms"]), move["partner"])
                if w.role == "offer":
                    pending = {}
                if w.seat == seat:
                    actions, gains = w.menu(t.board, t.state)
                    pref = actions[t.trade_choice(actions, gains)]
                    filtered, gain2 = w.menu(t.board, t.state, payable_only=True)
                    same_menu_pref = filtered[t.trade_choice(filtered, gain2)]
                    row = dict(
                        event=ix,
                        role=w.role,
                        actual=actual,
                        ppo=pref,
                        funded_ppo=same_menu_pref,
                        actual_payable=payable(t, actual),
                        ppo_payable=payable(t, pref),
                        offered_in_ppo_menu=actual in actions,
                        offered_in_funded_menu=actual in filtered,
                    )
                    rows.append(row)
                    if arm == "ppo":
                        assert pref == actual
                    pending[w.role] = row
                    if arm == "kimi" and actual != pref and kind not in IDLE:
                        group = None
                        if pref.kind in IDLE:
                            group = w.role + "_vs_idle"
                        elif (
                            kind == "counter"
                            and pref.kind == "counter"
                            and not payable(t, pref)
                        ):
                            group = "payable_vs_unpayable_counter"
                        if group:
                            samples[group].append((ix, actual, pref, -1))
                if kind == "confirm" and seat in (w.owner, actual.partner):
                    owner = w.owner
                    other = actual.partner if owner == seat else owner
                    delta = g.np.asarray(actual.delta) * (1 if owner == seat else -1)
                    chosen = pending["offer" if owner == seat else "reply"]
                    vp = t.state["vp"].astype(int)
                    closed.append(
                        dict(
                            event=ix,
                            role="proposer" if owner == seat else "recipient",
                            origin=chosen["actual"][0],
                            counter=actual.delta != w.opening.delta,
                            focal_net=int(delta.sum()),
                            partner=other,
                            partner_leader=bool(
                                vp[other] >= max(vp[j] for j in range(4) if j != other)
                            ),
                            own_build=direct_trade.affordable_builds(
                                t.board, t.state, seat, delta
                            ),
                            other_build=direct_trade.affordable_builds(
                                t.board, t.state, other, -delta
                            ),
                            earlier_event=chosen["event"],
                            would_idle=chosen["ppo"][0] in IDLE,
                        )
                    )
                    if arm == "kimi":
                        samples["closed_" + closed[-1]["role"]].append(
                            (ix, actual, Action("cancel"), other)
                        )
            panel.replay(m, arm, [move])
        assert m.finished() and m.table.winner() + 1 == r["winner"]
        # One uniform root in each nonempty category per game, independent of the rollouts.
        selected = defaultdict(list)
        for category, items in samples.items():
            event, a, z, partner = min(
                items,
                key=lambda x: g.seed("trade-volume-root", b, seat, category, x[0]),
            )
            selected[event].append((category, a, z, partner, len(items)))
        tests = []
        if selected:
            m = panel.new_match(manifest, b, seat, g.BOARD_NET, arm)
            for ix, move in enumerate(raw["moves"]):
                if ix in selected:
                    m.menu()
                    cache = {}
                    for category, a, z, partner, num in selected[ix]:
                        if (a, z) not in cache:
                            cache[a, z] = compare(
                                m.table, seat, (a, z), (b, seat, ix), pairs
                            )
                        tests.append(
                            dict(
                                category=category,
                                event=ix,
                                opportunities=num,
                                partner=partner,
                                choices=[a, z],
                                winners=cache[a, z],
                            )
                        )
                if ix >= max(selected):
                    break
                panel.replay(m, arm, [move])
        output[arm] = dict(result=r, choices=rows, completed=closed, tests=tests)
    atomic(dest / name, output)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=32)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    todo = [
        (args.run, args.out, f.name, args.pairs)
        for f in sorted((args.run / "kimi").glob("board*.json"))
        if not (args.out / f.name).exists()
    ]
    with ProcessPoolExecutor(args.workers, initializer=g.initialize) as pool:
        for f in pool.map(run, todo):
            print(f, flush=True)


if __name__ == "__main__":
    main()
