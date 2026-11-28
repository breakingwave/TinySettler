import unittest
from types import SimpleNamespace

import numpy as np

from rl_research.t4_backend.layout import BOARD, EINDEX, ROAD, STATE
from .kimi_scenarios import settlement_feedback


class SettlementFeedbackTest(unittest.TestCase):
    def setUp(self):
        state = np.zeros(1, dtype=STATE)[0]
        board = np.zeros(1, dtype=BOARD)[0]
        for a, b in EINDEX:
            board["adj"][a] = int(board["adj"][a]) | (1 << b)
            board["adj"][b] = int(board["adj"][b]) | (1 << a)
        self.match = SimpleNamespace(state=state, board=SimpleNamespace(native=board))
        self.match.state["building"][22] = 1

    def test_road_toward_blocked_site_without_explicit_goal(self):
        move = ROAD + EINDEX[22, 49]
        result = settlement_feedback(self.match, move, [], {"estimated_value": 0.77})
        warning, = result["warnings"]
        self.assertEqual((warning["kind"], warning["node"]), ("blocked_settlement", 49))
        self.assertIn("N22", warning["message"])
        self.assertEqual(result["estimated_value"], 0.77)

    def test_reports_each_missed_goal_without_calling_a_legal_site_blocked(self):
        self.match.state["building"][22] = 4  # Opposing city blocks the site too.
        result = settlement_feedback(self.match, None, ["settlement:23", "settlement:14"],
                                     {"worlds": 16, "reached_each_goal": [0, 0]})
        blocks = [w["node"] for w in result["warnings"] if w["kind"] == "blocked_settlement"]
        misses = [w["goal_index"] for w in result["warnings"] if w["kind"] == "goal_unreached"]
        self.assertEqual(blocks, [23])
        self.assertEqual(misses, [1, 2])

    def test_partial_success_and_generic_goal(self):
        result = settlement_feedback(self.match, None, ["settlement"], {"worlds": 16, "reached_each_goal": [1]})
        self.assertNotIn("warnings", result)


if __name__ == "__main__":
    unittest.main()
