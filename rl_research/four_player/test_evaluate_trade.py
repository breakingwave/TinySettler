import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import evaluate_trade as et
from . import llm_panel as panel
from . import trade_game as g
from .llm_trade import OfferEvaluator, TradeMatch, choice_label
from .trading import Action, Beliefs


class TradeToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g.initialize()
        cls.net = g.BOARD_NET

    def root(self, arm, *, open_resources=True):
        match = TradeMatch(
            "exact-trade-tests", 2, 0, self.net, open_resources=open_resources
        )
        while not match.finished():
            menu = match.menu()
            w = match.table.window
            source = panel.source_for(match, arm, menu)
            if w and w.role == "offer" and w.owner == 0 and len(menu) > 1:
                return match, menu
            if source in ("kimi", "qwen"):
                # Deterministic stand-in for earlier LLM board decisions on replay.
                decision = dict(
                    prompt_sha256=panel.digest(match.prompt(menu)),
                    action_id=0,
                    tools=[],
                )
                match.play(int(menu[0]), source, menu, decision)
            else:
                a = int(menu[0]) if source == "forced" else panel.automatic(match, menu)
                match.play(a, source, menu)
        self.fail("Missing live offer opportunity")

    def terms(self, m):
        hand = m.state["hand"][0]
        i = int(hand.argmax())
        j = (i + 1) % len(hand)
        # Three requested cards puts this outside the heuristic offer generator.
        return dict(give=[et.RESOURCES[i]], receive=[et.RESOURCES[j]] * 3)

    def test_offer_contract_and_privacy(self):
        m, menu = self.root("kimi", open_resources=False)
        args = self.terms(m)
        before = m.state.tobytes(), m.table.dice.getstate(), m.table.theft.getstate()
        ev = OfferEvaluator(m, menu)
        for invalid in (
            {},
            {"give": [], "receive": ["ore"]},
            {"give": ["ore"], "receive": ["ore"]},
            {"give": ["ore"] * 20, "receive": ["wood"]},
        ):
            self.assertIn("error", ev.call("evaluate_trade", invalid))
        with patch.object(et, "WORLDS", 3):
            result = ev.call("evaluate_trade", args)
            self.assertEqual(result, ev.call("evaluate_trade", args))
        self.assertEqual(
            before,
            (m.state.tobytes(), m.table.dice.getstate(), m.table.theft.getstate()),
        )
        self.assertEqual(
            set(result), {"actionId", "terms", "estimated_win_effect_vs_pass"}
        )
        result = ev.diagnostics[result["actionId"]]
        self.assertEqual(result["completed_pairs"], 3)
        self.assertAlmostEqual(sum(s["offer_win"] for s in result["seats"]), 1)
        self.assertAlmostEqual(sum(s["change"] for s in result["seats"]), 0)
        self.assertAlmostEqual(
            sum(result[k] for k in ("original_closed", "counter_closed", "no_deal")), 1
        )

        # Indistinguishable private hands, remaining deck orders and future dice.
        m.table.beliefs = Beliefs()
        m.state["hand"][1:] = [[1, 2, 0, 0, 0], [2, 1, 0, 0, 0], [0, 1, 2, 0, 0]]
        m.state["bank"] = 19 - m.state["hand"].sum(axis=0)
        prompt = m.prompt(menu)
        action = et.proposal(m.table, args)
        pairs = et.sample_pairs(m.table, action, 3)
        m.state["hand"][[1, 2]] = m.state["hand"][[2, 1]]
        m.state["deck"][:] = m.state["deck"][::-1]
        m.table.dice.seed(103)
        self.assertEqual(prompt, m.prompt(menu))
        self.assertEqual(pairs, et.sample_pairs(m.table, action, 3))

    def test_open_hands_flow_to_prompt_board_value_and_trade_head(self):
        m, menu = self.root("kimi")
        m.table.trade_head = g.load_head(panel.HEAD_RUN / "ppo.pt")
        owner = m.table.window.owner
        rival = (owner + 1) % 4
        with patch.object(
            Beliefs, "samples", side_effect=AssertionError("resampled visible hands")
        ):
            child = m.table.fork(owner, 87)
            g.np.testing.assert_array_equal(child.state["hand"], m.state["hand"])
            original = m.prompt(menu)
            self.assertIn("All resource hands are visible", original)
            view = m.state.copy()
            view["actor"] = owner
            raw = g.torch.from_numpy(g.native.obs(m.board, view))[None]
            g.torch.testing.assert_close(m.table.context(owner), m.net.body(raw))
            first = m.table.context(owner)
            m.state["hand"][rival, 1] += 1
            self.assertNotEqual(original, m.prompt(menu))
            self.assertFalse(g.torch.equal(first, m.table.context(owner)))
            self.assertIn(m.automatic(menu), menu)
            self.assertIs(child.trade_head, m.table.trade_head)

    def test_kimi_qwen_select_exact_terms_and_replay(self):
        for arm in ("kimi", "qwen"):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp:
                m, menu = self.root(arm)
                args = self.terms(m)
                call = dict(name="evaluate_trade", arguments=args)
                expected_id = len(menu)

                def kimi(messages, count, final, identity, out, tools):
                    self.assertEqual([t["name"] for t in tools], ["evaluate_trade"])
                    if len(messages) == 1:
                        return (
                            "calls",
                            [(dict(type="function_call", call_id="1"), call)],
                            {},
                        )
                    result = json.loads(messages[-1]["output"])
                    self.assertEqual(result["actionId"], expected_id)
                    self.assertEqual(count, expected_id + 1)
                    return "action", expected_id, {}

                def qwen(messages, count, final, identity, out, settings, tools):
                    self.assertEqual(tools[0]["function"]["name"], "evaluate_trade")
                    if len(messages) == 1:
                        return "calls", [(None, call)], {}
                    self.assertEqual(
                        json.loads(messages[-1]["content"])["actionId"], expected_id
                    )
                    self.assertEqual(count, expected_id + 1)
                    return "action", expected_id, {}

                with (
                    patch.object(panel, "kimi_round", side_effect=kimi),
                    patch.object(panel, "qwen_round", side_effect=qwen),
                    patch.object(et, "WORLDS", 2),
                ):
                    d = panel.decide(arm, m, menu, Path(tmp), {})
                self.assertNotIn("original_accepted", d["tools"][0]["result"])
                self.assertIn("original_accepted", d["tools"][0]["simulation"])
                m.play(menu[d["action_id"]], arm, menu, d)
                self.assertEqual(
                    m.table.window.opening,
                    Action("offer", tuple(m.history[-1]["terms"])),
                )
                restored = TradeMatch("exact-trade-tests", 2, 0, self.net)
                panel.replay(restored, arm, m.history)
                self.assertEqual(m.state.tobytes(), restored.state.tobytes())
                self.assertEqual(m.table.window.opening, restored.table.window.opening)

    def test_trade_terms_from_responding_seat(self):
        hand = g.np.array([0, 0, 1, 1, 3])
        offer = Action("accept", (0, 0, 1, -1, 0))
        reply = choice_label(offer, hand, False)
        self.assertIn("you give 1 sheep, get 1 wheat", reply)
        self.assertIn("would gain the cards for city", reply)
        self.assertIn("would lose the cards for development card", reply)
        self.assertIn("you give 1 wheat, get 1 sheep", choice_label(offer, hand, True))

    def test_exact_acceptance_counter_and_cancel(self):
        # Same offer receives three accepts, then is cancelled or confirmed.
        m, _ = self.root("kimi")
        args = self.terms(m)
        action = et.proposal(m.table, args)
        for counter, confirm, expected in [
            (False, True, "original"),
            (True, True, "counter"),
            (False, False, "no_deal"),
        ]:
            child = m.table.fork(0, 48)
            child.state["hand"][:] = 4
            child.state["bank"][:] = 3
            child.beliefs = Beliefs()

            def choose(w, options, gains, state, style):
                kind = (
                    ("counter" if counter else "accept")
                    if w.role == "reply"
                    else ("confirm" if confirm else "cancel")
                )
                return next(i for i, a in enumerate(options) if a.kind == kind)

            with (
                patch.object(g, "heuristic", side_effect=choose),
                patch.object(g, "continue_game", return_value="cap"),
            ):
                _, outcome, accepted = et.branch(child, action, ["heuristic"] * 4)
            self.assertEqual((outcome, accepted), (expected, not counter))


if __name__ == "__main__":
    unittest.main()
