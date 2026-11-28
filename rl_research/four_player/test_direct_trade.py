import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import direct_trade as d, llm_panel as p, trade_game as g
from .trading import Action, Window


class DirectTradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g.initialize()

    def match(self, reply=False):
        m = d.DirectTradeMatch(
            "direct-contract-test",
            1,
            1 if reply else 0,
            g.BOARD_NET,
            trade_head=g.load_head(p.HEAD_RUN / "ppo.pt"),
        )
        # Advance board setup with PPO so real terminal continuations can run.
        while m.table.window is None:
            menu = m.menu()
            if m.table.window is None:
                m.play(m.automatic(menu), "ppo", menu)
        m.table.window = Window(0)
        m.state["hand"][:] = [
            [4, 0, 0, 0, 0],
            [0, 3, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ]
        m.state["bank"][:] = 19 - m.state["hand"].sum(axis=0)
        if reply:
            m.table.choose(Action("offer", (-1, 1, 0, 0, 0)))
        return m

    def test_exact_offers_and_reversed_counters_with_validation(self):
        for reply in (False, True):
            m = self.match(reply)
            menu = m.menu()
            suggested = len(menu)
            self.assertNotIn("Choose one listed move", m.prompt(menu))
            for a in m.options:
                if a.kind in ("offer", "counter"):
                    delta = tuple(-v for v in a.delta) if reply else a.delta
                    self.assertTrue(d.funded_partners(m.table, delta))
            kind = "counter" if reply else "offer"
            args = dict(
                action=kind,
                give=["brick"] * 3 if reply else ["wood"] * 3,
                receive=["wood"] * 2 if reply else ["brick"] * 2,
            )
            with self.assertRaises(ValueError):
                m.resolve_direct(menu, dict(args, receive=["ore"]))
            before = m.state["hand"].copy()
            with tempfile.TemporaryDirectory() as tmp:

                def respond(url, body, key):
                    self.assertEqual(
                        [t["name"] for t in body["tools"]], ["evaluate_trade"]
                    )
                    return dict(
                        model=p.KIMI,
                        status="completed",
                        id=key,
                        output=[
                            dict(
                                type="message",
                                content=[
                                    dict(type="output_text", text=json.dumps(args))
                                ],
                            )
                        ],
                        usage={},
                    )

                with patch.object(p.sail, "request", side_effect=respond):
                    decision = p.decide("kimi", m, menu, Path(tmp), {})
            self.assertEqual(decision["trade_action"], args)
            self.assertEqual(len(decision["rounds"]), 1)
            idx = decision["action_id"]
            self.assertEqual(idx, suggested)
            self.assertEqual(
                m.options[idx].delta, (-2, 3, 0, 0, 0) if reply else (-3, 2, 0, 0, 0)
            )
            restored = self.match(reply)
            rm = restored.menu()
            restored.restore_proposals(rm, decision)
            self.assertEqual(m.options[idx], restored.options[idx])
            m.play(idx, "kimi", menu, decision)
            g.np.testing.assert_array_equal(before, m.state["hand"])

    def test_completed_deal_forces_named_partner_and_preserves_root(self):
        m = self.match(reply=True)
        m.menu()
        e = d.CompletedDealEvaluator(m)
        args = dict(partner=1, give=["brick"], receive=["wood", "wood"])
        root = (
            m.state.tobytes(),
            m.table.dice.getstate(),
            m.table.theft.getstate(),
            m.table.history.tobytes(),
        )
        before = m.state["hand"].copy()
        self.assertIn("error", e.call("evaluate_trade", dict(args, partner=2)))
        self.assertIn("error", e.call("evaluate_trade", dict(args, partner=3)))
        samples = []

        def capture(child, styles):
            self.assertIsNone(child.window)
            samples.append(
                (
                    child.state["hand"].copy(),
                    child.dice.getstate(),
                    child.state["deck"].tobytes(),
                )
            )
            return "cap"

        with (
            patch.object(d, "WORLDS", 2),
            patch.object(g, "continue_game", side_effect=capture),
        ):
            e.call("evaluate_trade", args)
        for a, b in zip(samples[::2], samples[1::2]):
            self.assertEqual(a[1:], b[1:])
            g.np.testing.assert_array_equal(a[0], before)
            expected = before.copy()
            expected[0] += g.np.array([-2, 1, 0, 0, 0], dtype=expected.dtype)
            expected[1] += g.np.array([2, -1, 0, 0, 0], dtype=expected.dtype)
            g.np.testing.assert_array_equal(b[0], expected)
        with patch.object(d, "WORLDS", 4):
            result = d.CompletedDealEvaluator(m).call("evaluate_trade", args)
        self.assertEqual(result["paired_games"], 4)
        self.assertEqual(sum(r["with_deal"] for r in result["simulated_wins"]), 4)
        self.assertEqual(sum(r["without"] for r in result["simulated_wins"]), 4)
        self.assertEqual(
            root,
            (
                m.state.tobytes(),
                m.table.dice.getstate(),
                m.table.theft.getstate(),
                m.table.history.tobytes(),
            ),
        )

    def test_qwen_retries_invalid_terms_then_sends_a_direct_counter(self):
        m = self.match(reply=True)
        menu = m.menu()
        valid = dict(
            action="counter", give=["brick", "brick"], receive=["wood", "wood", "wood"]
        )
        original_write = p.atomic

        def decoder(path, request):
            original_write(path, request)
            if len(request["messages"]) == 1:
                reply = dict(valid, receive=["ore"])
            else:
                self.assertIn("partner", request["messages"][-1]["content"])
                reply = valid
            original_write(
                path.with_suffix(".reply"),
                dict(
                    text=json.dumps(reply),
                    input_tokens=2,
                    output_tokens=1,
                    inference_seconds=0.1,
                ),
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(p, "atomic", side_effect=decoder),
        ):
            result = p.decide(
                "qwen",
                m,
                menu,
                Path(tmp),
                dict(reasoning_budget=32, adapter_sha256="mock"),
            )
        self.assertEqual(result["trade_action"], valid)
        self.assertEqual(
            [r["kind"] for r in result["rounds"]], ["invalid_trade", "trade"]
        )
        self.assertEqual(m.options[result["action_id"]].delta, (-3, 2, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
