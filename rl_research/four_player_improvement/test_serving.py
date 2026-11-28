import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rl_research.four_player import llm_panel
from rl_research.procedural.protocol import read
from . import roots
from .serving import ModelClient, PARENT_SHA, public_input


class ServingTest(unittest.TestCase):
    def test_archived_requests_and_replies_round_trip(self):
        # A real SFT257 episode exercises tool calls, custom offers and board IDs.
        # Replay the historical replies, checking that the new wrapper sent the same
        # messages, tools, legal schemas and decision budgets. Seeds use a new namespace.
        source = roots.MANIFEST.parent
        archived = read(source / "qwen/board-1-seat-4.json")
        manifest = read(roots.MANIFEST)
        match = roots.make_match(manifest["split"], 1, 3)
        checked = set()
        tool_count = 0

        with tempfile.TemporaryDirectory() as tmp:
            client = ModelClient(tmp, PARENT_SHA)

            def inspect(current, menu, move):
                nonlocal tool_count
                role = current.table.window.role if current.table.window else "board"
                if role in checked:
                    return
                expected = iter(move["decision"]["rounds"])

                def replay(body):
                    key = next(expected)["request"]
                    request = read(source / "requests" / f"{key}.request")
                    request.pop("seed")
                    actual = dict(body, arm="tuned", adapter_digest=PARENT_SHA)
                    actual.pop("seed")
                    self.assertEqual(actual, request)
                    return key, read(source / "requests" / f"{key}.reply")

                with patch.object(client, "request", side_effect=replay):
                    action, decision, history = client.decision(current, menu, 1)
                self.assertIsNone(next(expected, None))
                self.assertEqual(history[0]["content"], current.prompt(current.menu()))
                self.assertEqual(decision["tools"], move["decision"]["tools"])
                tool_count += len(decision["tools"])
                resolved = roots.resolve_action(current, menu, action)
                self.assertEqual(resolved, move["decision"]["action_id"])
                checked.add(role)

            llm_panel.replay(match, "qwen", archived["moves"], on_decision=inspect)
            self.assertEqual(checked, {"board", "offer", "reply", "confirm"})
            self.assertGreater(tool_count, 0)

    def test_gate_uses_the_same_action_encoding_as_training(self):
        match = roots.make_match("qwen4p-gate-wire-v1", 1, 0)
        with tempfile.TemporaryDirectory() as tmp:
            client = ModelClient(Path(tmp), PARENT_SHA)
            for _ in range(1500):
                menu = match.menu()
                if llm_panel.source_for(match, "qwen", menu) == "qwen" and match.direct_role:
                    a, b = [roots.action_for(match, menu, slot) for slot in (0, 1)]
                    messages, tools = public_input(match, menu)
                    with patch.object(client, "request", return_value=("digest", {"take_probability": .7})) as request:
                        self.assertEqual(client.gate(match, menu, a, b), .7)
                    body = request.call_args.args[0]
                    self.assertEqual(body["default"], roots.wire_action(match, menu, a))
                    self.assertEqual(body["proposal"], roots.wire_action(match, menu, b))
                    self.assertEqual((body["messages"], body["tools"]), (messages, tools))
                    return
                roots.play_action(match, menu, roots.ppo_action(match, menu))
        self.fail("No trade gate decision")


if __name__ == "__main__":
    unittest.main()
