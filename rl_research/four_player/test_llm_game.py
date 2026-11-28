"""Regression checks for four-seat tool and provider contracts."""

import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from . import llm_game as g, llm_panel as p


class FourSeatTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g.native.initialize()
        cls.checkpoint, cls.manifest = p.panel()
        cls.net = g.native.cached(cls.checkpoint)

    def match(self):
        return g.Match(self.manifest["split"], 1, 0, self.net)

    def test_goals_follow_native_action_table(self):
        for goal, kind, target in (
            ("settlement:12", "BUILD_SETTLEMENT", 12),
            ("city:2", "BUILD_CITY", 2),
            ("road:1-0", "BUILD_ROAD", (0, 1)),
        ):
            (action,) = g.goal_actions(goal)
            action_type, value = g.l.TABLE[action]
            self.assertEqual((action_type.value, value), (kind, target))

    def test_hidden_development_cards_do_not_change_prompt_or_evaluator(self):
        match = self.match()
        s = match.state
        s["buys"][1] = 1
        s["cap"][1] = 1
        s["dev"][1, 4] = 1
        s["deck_n"] = 24
        first_world = g.sample_world(s, 0, random.Random(7))
        prompt = match.prompt(match.menu())
        s["dev"][1, 4] = 0
        s["dev"][1, 0] = s["old"][1, 0] = 1
        s["deck"] = s["deck"][::-1]
        second_world = g.sample_world(s, 0, random.Random(7))
        self.assertEqual(match.prompt(match.menu()), prompt)
        self.assertEqual(first_world.tobytes(), second_world.tobytes())
        self.assertEqual(first_world["dev"][1].sum(), 1)

    def test_cross_seat_value_is_root_value(self):
        match = self.match()
        menu = match.menu()
        evaluation = g.Evaluator(match, menu)
        calls = []

        class RecordingNet:
            def __call__(self, x):
                calls.append(len(x))
                return g.torch.zeros((len(x), g.native.ACTIONS)), g.torch.full(
                    (len(x),), -1.0986123
                )

        match.net = RecordingNet()
        out = evaluation.call(
            "evaluate_position", {"first_action": 0, "goals": [], "tentative": 0}
        )
        self.assertEqual(out["scored_worlds"], g.WORLDS)
        self.assertEqual(out["estimated_value"], 0.25)
        self.assertEqual(calls[-1], g.WORLDS)
        self.assertIn(
            "error",
            evaluation.call("evaluate_action", {"action_id": -1, "tentative": 0}),
        )

    def test_provider_tool_rounds_and_replay(self):
        match = self.match()
        menu = match.menu()
        call = {
            "name": "evaluate_position",
            "arguments": {"first_action": 0, "goals": ["settlement:0"], "tentative": 0},
        }
        function = {
            "type": "function_call",
            "name": call["name"],
            "call_id": "a",
            "arguments": json.dumps(call["arguments"]),
        }

        def kimi(_, body, key):
            used_tool = len(body["input"]) > 1
            if used_tool:
                self.assertEqual(body["input"][-1]["call_id"], "a")
                item = {
                    "type": "message",
                    "content": [{"type": "output_text", "text": '{"actionId":0}'}],
                }
            else:
                item = function
            return dict(model=p.KIMI, status="completed", id=key, output=[item])

        write = p.atomic

        def qwen(path, request):
            write(path, request)
            text = '{"actionId":0}'
            if len(request["messages"]) == 1:
                text = "<tool_call>" + json.dumps(call) + "</tool_call>"
            else:
                self.assertEqual(request["messages"][-1]["tool_call_id"], "0-0")
            write(
                path.with_suffix(".reply"),
                dict(
                    text=text,
                    input_tokens=1,
                    output_tokens=1,
                    inference_seconds=0.1,
                ),
            )

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(p.sail, "request", side_effect=kimi):
                a = p.decide("kimi", match, menu, out, self.manifest["llms"]["kimi"])
            with patch.object(p, "atomic", side_effect=qwen):
                b = p.decide("qwen", match, menu, out, self.manifest["llms"]["qwen"])
            self.assertEqual(a["action_id"], b["action_id"])
            self.assertEqual(a["tools"], b["tools"])
            match.play(int(menu[a["action_id"]]), "kimi", menu, a)
            restored = self.match()
            p.replay(restored, "kimi", match.history)
            self.assertEqual(restored.state.tobytes(), match.state.tobytes())


if __name__ == "__main__":
    unittest.main()
