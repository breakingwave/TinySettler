"""Trade-rule, information-boundary and head-training regression checks."""

import json
import tempfile
import unittest
from pathlib import Path

from . import trade_game as g
from .game import np, torch
from .trade_training import update
from .trading import (
    Action,
    Beliefs,
    TradeHead,
    Window,
    candidate_features,
    fill_bounded,
)


class Trades(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g.initialize()
        torch.set_num_threads(1)

    @staticmethod
    def state():
        s = np.zeros((), dtype=g.l.STATE)
        s["hand"][:] = [[2, 2, 1, 1, 1]] * 4
        s["bank"][:] = 19 - s["hand"].sum(axis=0)
        return s

    def test_every_seat_multiple_acceptances_atomic_confirmation(self):
        terms = (-1, 1, 0, 0, 0)
        counter = (-2, 1, 0, 0, 0)
        for owner in range(4):
            w, b, s = Window(owner), Beliefs(), self.state()
            s["turn"] = s["actor"] = owner
            original = s.copy()
            w.apply(Action("offer", terms), s, b)
            seen = []
            for a in [
                Action("accept", terms),
                Action("counter", counter),
                Action("decline"),
            ]:
                seen.append(w.seat)
                w.apply(a, s, b)
                np.testing.assert_equal(s["hand"], original["hand"])
            self.assertEqual(seen, [(owner + i) % 4 for i in (1, 2, 3)])
            self.assertEqual(w.seat, owner)
            partner = seen[1]
            with self.assertRaises(ValueError):
                w.apply(Action("confirm", terms, partner), s, b)
            self.assertTrue(w.apply(Action("confirm", counter, partner), s, b))
            np.testing.assert_equal(s["hand"][owner], original["hand"][owner] + counter)
            np.testing.assert_equal(
                s["hand"][partner], original["hand"][partner] - counter
            )
            np.testing.assert_equal(s["hand"].sum(axis=0), original["hand"].sum(axis=0))
            np.testing.assert_equal(s["bank"], original["bank"])
            self.assertEqual((s["turn"], s["actor"]), (owner, owner))
            with self.assertRaises(ValueError):
                w.apply(Action("confirm", counter, partner), s, b)

    def test_unaffordable_accept_cancel_and_own_turn_win(self):
        w, b, s = Window(2), Beliefs(), self.state()
        terms = (-1, 0, 0, 2, 0)
        before = s.copy()
        w.apply(Action("offer", terms), s, b)
        with self.assertRaises(ValueError):
            w.apply(Action("accept", terms), s, b)
        self.assertEqual(w.seat, 3)
        for _ in range(3):
            w.apply(Action("decline"), s, b)
        self.assertTrue(w.apply(Action("cancel"), s, b))
        np.testing.assert_equal(s["hand"], before["hand"])
        t = g.Table("trade-tests", 1, 2, 0)
        t.state["turn"] = 1
        t.state["vp"] = [0, 0, 10, 9]
        self.assertEqual(t.winner(), -1)
        t.state["turn"] = 2
        self.assertEqual(t.winner(), 2)

    def test_unknown_theft_does_not_identify_type_for_bystander(self):
        s = self.state()
        b = Beliefs()
        b.known[:] = s["hand"]
        for card in (0, 1):
            observed = b.fork(2)
            observed.hidden_loss(0, 1, card)
            if card == 0:
                first = observed.known.copy()
            else:
                np.testing.assert_equal(first[2], observed.known[2])
                self.assertFalse(np.array_equal(first[0], observed.known[0]))

    def test_bounded_sampling_preserves_public_constraints(self):
        rng = np.random.default_rng(31)
        for _ in range(80):
            truth = rng.integers(0, 3, (4, 5))
            cap = truth + rng.integers(0, 2, (4, 5))
            cards = rng.permutation(np.repeat(np.arange(5), truth.sum(axis=0)))
            hands = fill_bounded(cards, truth.sum(axis=1), cap, rng)
            np.testing.assert_equal(hands.sum(axis=1), truth.sum(axis=1))
            np.testing.assert_equal(hands.sum(axis=0), truth.sum(axis=0))
            self.assertTrue(np.all((hands >= 0) & (hands <= cap)))

    @torch.inference_mode()
    def test_private_views_menus_search_and_root_immutability(self):
        t = g.Table("trade-tests", 2, 0, 0)
        status, _ = t.advance()
        self.assertEqual(status, "trade")
        p = t.window.seat
        q, r = (p + 1) % 4, (p + 2) % 4
        t.state["hand"][:] = self.state()["hand"]
        t.state["bank"][:] = 19 - t.state["hand"].sum(axis=0)
        t.beliefs = Beliefs()

        def measure():
            original = t.state.tobytes()
            beliefs = t.beliefs.known.copy()
            menu, gains = t.window.menu(t.board, t.state)
            features = candidate_features(t.window, menu, gains, t.state, t.history)
            emb = t.context(p).numpy()
            idx, fallback = g.search(t, menu, gains, ["heuristic"] * 4)
            child = t.fork(p, 709)
            self.assertFalse(fallback)
            self.assertEqual(original, t.state.tobytes())
            np.testing.assert_equal(beliefs, t.beliefs.known)
            return menu, features, emb, idx, child.state.tobytes()

        before = measure()
        t.state["hand"][q, 0] -= 1
        t.state["hand"][r, 0] += 1
        t.state["hand"][q, 1] += 1
        t.state["hand"][r, 1] -= 1
        after = measure()
        self.assertEqual(before[0], after[0])
        np.testing.assert_equal(before[1], after[1])
        np.testing.assert_equal(before[2], after[2])
        self.assertEqual(before[3:], after[3:])

    def test_game_replay_and_on_policy_update(self):
        torch.manual_seed(22)
        model = TradeHead()
        frozen = {k: v.clone() for k, v in g.BOARD_NET.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.pt"
            torch.save(model.state_dict(), path)
            j = g.Job(
                "trade-tests", 0, 0, 0, "ppo", "", str(path), str(path), record=True
            )
            a = g.play(j)
            b = g.play(j)
            self.assertEqual(a["winner"], b["winner"])
            self.assertEqual(json.dumps(a["trace"]), json.dumps(b["trace"]))
            self.assertEqual({x[5] for x in a["rows"]}, {0, 1, 2})
            self.assertTrue(
                all(0 <= x[2] < len(x[7]) == len(set(x[7])) for x in a["rows"])
            )
            initial = model.score[0].weight.detach().clone()
            opt = torch.optim.Adam(model.parameters(), lr=1e-4)
            metrics = update(model, opt, [a], "ppo", [0.25] * 6, 22)
            self.assertGreater(metrics["optimizer_steps"], 0)
            self.assertLess(metrics["max_behavior_logp_error"], 2e-4)
            self.assertFalse(torch.equal(initial, model.score[0].weight))
            for k, v in g.BOARD_NET.state_dict().items():
                self.assertTrue(torch.equal(frozen[k], v))


if __name__ == "__main__":
    unittest.main()
