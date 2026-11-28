import gzip
import json
from pathlib import Path
import tempfile
import unittest

from . import fit


class CalibrationTests(unittest.TestCase):
    def test_negative_scores_keep_ppo_even_when_all_probabilities_equal(self):
        rows = [
            dict(probability=0.99, gain=0.1, layout="a", split="dev"),
            dict(probability=0.99, gain=-0.2, layout="b", split="dev"),
        ]
        self.assertEqual(fit.calibrate(rows)["threshold"], 1)
        rows[0]["split"] = "final"
        with self.assertRaisesRegex(ValueError, "development"):
            fit.calibrate(rows)

    def test_threshold_matches_strict_gameplay_comparison(self):
        rows = [
            dict(probability=p, gain=g, layout=str(i), split="dev")
            for i, (p, g) in enumerate([(0.3, -0.2), (0.75, 0.1), (0.85, 0.1)])
        ]
        result = fit.calibrate(rows)
        self.assertEqual(sum(r["probability"] > result["threshold"] for r in rows), 2)
        self.assertAlmostEqual(result["calibration_gain"], 0.2 / 3)


class TargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import transformers  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest("Needs the local Qwen tokenizer runtime") from exc
        tokenizer = (
            fit.RESULTS / "kimi-4p-open-trade-v2-trade-aware-100/tokenizers/Qwen3-1.7B"
        )
        cls.tokenizer = fit.load_tokenizer(tokenizer)

    def row(self):
        return dict(
            id="r1",
            layout="board1",
            split="train",
            messages=[
                {"role": "user", "content": "Choose one of the legal moves."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "evaluate_action",
                                "arguments": {"action_id": 1},
                            },
                        }
                    ],
                },
                {"role": "tool", "content": "Evaluation result."},
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "evaluate_action",
                        "parameters": {
                            "type": "object",
                            "properties": {"action_id": {"type": "integer"}},
                        },
                    },
                }
            ],
            default={"actionId": 0},
            proposal={"actionId": 1},
            target={"actionId": 1},
            take=True,
        )

    def test_real_tokenizer_masks_tool_and_state_and_matches_serving(self):
        row, tok = self.row(), self.tokenizer
        for arm in fit.ARMS:
            with self.subTest(arm=arm):
                encoded = fit.encode_row(tok, row, arm)
                start = encoded["labels"].count(-100)
                if arm == "hybrid":
                    prefix = fit.gate_prompt(
                        tok,
                        row["messages"],
                        row["default"],
                        row["proposal"],
                        row["tools"],
                    )
                    target = [fit.gate_token_ids(tok)[1]]
                else:
                    prefix = fit.action_prompt(tok, row["messages"], row["tools"])
                    target = tok.encode('{"actionId":1}', add_special_tokens=False) + [
                        tok.eos_token_id
                    ]
                self.assertIn("Evaluation result.", prefix)
                self.assertEqual(
                    encoded["input_ids"][:start],
                    tok.encode(prefix, add_special_tokens=False),
                )
                self.assertEqual(encoded["labels"], [-100] * start + target)
                self.assertEqual(encoded["input_ids"][start:], target)

    def test_new_export_rejects_layout_leak_and_preserves_previous_export(self):
        row = self.row()
        with tempfile.TemporaryDirectory() as temp:
            source, dest = Path(temp) / "data.jsonl", Path(temp) / "rows.gz"
            source.write_text(json.dumps(row) + "\n")
            fit.export_targets(source, dest, "hybrid", self.tokenizer)
            with gzip.open(dest, "rt") as f:
                before = f.read()
            with source.open("a") as f:
                f.write(json.dumps(dict(row, id="second", split="dev")) + "\n")
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                fit.export_targets(source, dest, "hybrid", self.tokenizer)
            with gzip.open(dest, "rt") as f:
                self.assertEqual(f.read(), before)


if __name__ == "__main__":
    unittest.main()
