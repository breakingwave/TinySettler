import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rl_research.t4_backend.layout import END, ROAD, ROLL, TRADE
from . import kimi_scenarios as evaluator


class AllActionScoresTest(unittest.TestCase):
    def test_full_menu_including_end_turn_uses_shared_baseline(self):
        match = SimpleNamespace(legal=lambda: [ROAD, END, TRADE])
        values = [0.4101, 0.5522, 0.6684]

        def simulate(position, network, index, goals, *, feedback):
            self.assertIs(position, match)
            self.assertEqual(goals, [])
            self.assertFalse(feedback)
            return {"estimated_value": values[index], "worlds": 16}

        with patch.object(evaluator, "scenario", side_effect=simulate) as run:
            table = evaluator.all_action_scores(match, None)
        self.assertEqual(run.call_count, 3)
        self.assertEqual(list(table["scores_by_menu_id"].items()), [(2, values[2]), (1, values[1]), (0, values[0])])
        self.assertEqual((table["worlds"], table["horizon_turns"]), (16, 12))

    def test_other_menus_do_not_request_rollouts(self):
        with patch.object(evaluator, "scenario") as run:
            self.assertIsNone(evaluator.all_action_scores(SimpleNamespace(legal=lambda: [ROLL]), None))
        run.assert_not_called()
