import tempfile
import unittest
from pathlib import Path

from rl_research.procedural.protocol import atomic, digest, read
from . import play, report, roots


class ReportTests(unittest.TestCase):
    def test_matched_blocks_incomplete_caps_and_openings(self):
        split = "four-player-improvement-report-test"
        layouts = {str(i): roots.make_match(split, i, 0).fingerprint for i in (1, 2)}
        registry = {"splits": {"final": split}, "layouts": {"final": layouts}}
        with tempfile.TemporaryDirectory() as tmp:

            def summary():
                return report.summarize(
                    tmp, registry, "final", ["ppo", "keep"], draws=32
                )

            for board in (1, 2):
                for seat in range(4):
                    for arm in ("ppo", "keep"):
                        play.play_fixture(split, board, seat, arm, out=tmp)
            # keep uses the same payable interface and default.
            full = summary()
            self.assertEqual(full["paired"]["keep"]["full_panel_ci95"], [0.0, 0.0])
            self.assertEqual(full["arms"]["keep"]["terminal"], 8)

            path = Path(tmp) / "keep" / digest(split)[:12] / "board-1-seat-1.json"
            saved = read(path)
            saved["status"] = "truncated"
            saved["result"].update(truncated=True, winner=None, won=False)
            atomic(path, saved)
            capped = summary()
            self.assertEqual(capped["arms"]["keep"]["truncated"], 1)
            self.assertEqual(capped["paired"]["keep"]["paired_seats_in_blocks"], 8)
            lo, hi = capped["paired"]["keep"]["truncated_outcome_bounds"]
            self.assertAlmostEqual(hi - lo, 1 / 8)
            saved["result"]["opening_sha256"] = "wrong"
            atomic(path, saved)
            with self.assertRaisesRegex(ValueError, "Unmatched opening"):
                summary()
            path.unlink()
            partial = summary()
            self.assertEqual(partial["arms"]["keep"]["missing"], 1)
            self.assertEqual(partial["paired"]["keep"]["paired_seats_in_blocks"], 4)
            self.assertIsNone(partial["paired"]["keep"]["full_panel_ci95"])


if __name__ == "__main__":
    unittest.main()
