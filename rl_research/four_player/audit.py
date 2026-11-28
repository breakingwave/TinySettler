"""Compare the four-seat port with independent engine states and legal actions."""

import ctypes as ct
import json
import random
import numpy as np
from catanatron.models.enums import ActionRecord
from catanatron.players.weighted_random import WeightedRandomPlayer
from . import game as f


def reference(game, board, root, depth):
    if depth == 0 or game.winning_color() is not None:
        state = np.array(f.l.state_array(game))
        return f.lib.leaf4(board.ctypes.data, state.ctypes.data, root)
    vals = [ref_action(game, board, root, a, depth) for a in game.playable_actions]
    return (max if game.state.current_player_index == root else min)(vals)


def ref_action(game, board, root, action, depth):
    from rl_research.bc_dagger_stage1.teacher import outcomes

    return sum(
        p * reference(child, board, root, depth - 1)
        for child, p in outcomes(game, action)
    )


def rotate(s, shift):
    v = s.copy()
    for field in (
        "connected",
        "houses",
        "cities",
        "nh",
        "nc",
        "nr",
        "vp",
        "rolled",
        "used",
        "discard",
        "length",
        "board_length",
        "buys",
        "newcards",
        "cap",
        "hand",
        "dev",
        "played",
        "old",
    ):
        v[field] = np.roll(s[field], shift, axis=0)
    for field in ("actor", "turn", "army", "award"):
        if s[field] >= 0:
            v[field] = (int(s[field]) + shift) % 4
    for field in ("building", "road"):
        a = s[field]
        i = a > 0
        v[field][i] = (a[i] - 1 + shift) % 4 + 1 + 4 * ((a[i] - 1) // 4)
    return v


def run(n=12):
    f.initialize()
    f.lib.leaf4.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    f.lib.leaf4.restype = ct.c_double
    checked = 0
    term = 0
    trees = set()
    kinds = set()
    for i in range(n):
        g, ep = f.fresh("parity", i, i % 4)
        b, s = f.arrays(g)
        rng = random.Random(ep)
        bots = {c: WeightedRandomPlayer(c) for c in g.state.colors}
        for ply in range(20000):
            proj = f.l.state_array(g)
            for k in s.dtype.names:
                if k in ("buys", "newcards", "cap"):
                    continue
                assert np.array_equal(s[k], proj[k]), (i, ply, k, s[k], proj[k])
            win = g.winning_color()
            ws = np.flatnonzero(s["vp"] + s["dev"][:, 4] >= 10)
            assert (g.state.colors[ws[-1]] if len(ws) else None) == win
            if win is not None:
                term += 1
                break
            acts = {f.action_id(g, a): a for a in g.playable_actions}
            ids = sorted(acts)
            assert ids == np.flatnonzero(f.mask_at(b, s)).tolist(), (
                i,
                ply,
                ids,
                np.flatnonzero(f.mask_at(b, s)),
            )
            if ply % 41 == 0:
                for shift in (1, 2, 3):
                    rotated = rotate(s, shift)
                    assert np.array_equal(
                        f.obs(b, s), f.obs(b, rotated)
                    ) and np.array_equal(f.mask_at(b, s), f.mask_at(b, rotated))
                hidden = s.copy()
                for q in range(4):
                    if q != s["actor"]:
                        hidden["dev"][q] = [0, 0, 0, 0, 4]
                        hidden["old"][q] = 0
                hidden["deck"] = hidden["deck"][::-1].copy()
                assert np.array_equal(f.obs(b, s), f.obs(b, hidden))
                if len(ids) > 1:
                    a, vs = f.teacher(b, s, 1133, 2)
                    a2, vs2 = f.teacher(b, hidden, 1133, 2)
                    assert a == a2 and np.array_equal(vs, vs2, equal_nan=True)
            if ply == 13 and i == 0:
                for depth in (2, 3):
                    _, native = f.teacher(b, s, 42, depth)
                    expected = [
                        ref_action(g, b, int(s["actor"]), acts[a], depth) for a in ids
                    ]
                    np.testing.assert_allclose(
                        native[ids], expected, rtol=2e-15, atol=0.01
                    )
                    trees.add(depth)
            a = bots[g.state.current_color()].decide(g, list(acts.values()))
            ident = f.action_id(g, a)
            o = f.outcome(b, s, ident, rng, rng)
            result = (
                (o // 2, (o + 1) // 2)
                if ident == f.l.ROLL
                else f.l.D[o]
                if ident == f.l.BUY
                else f.l.R[o]
                if o >= 0
                else None
            )
            g.execute(a, action_record=ActionRecord(a, result) if o >= 0 else None)
            kinds.add(a.action_type.value)
            f.step(b, s, ident, o)
            checked += 1
    assert term == n and trees == {2, 3}
    return dict(
        engine_actions_checked=checked,
        games=term,
        reference_depths=sorted(trees),
        action_types=sorted(kinds),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
