import unittest
from types import SimpleNamespace

import numpy as np

from . import run as duel
from .kimi_scenarios import immediate_build_trades
from rl_research.t4_backend.backend import Batch
from rl_research.t4_backend.layout import board_array, state_array


class ImmediateBuildTradesTest(unittest.TestCase):
    def setUp(self):
        core = duel.core
        game = core.Game([core.Player(c) for c in core.COLORS], seed=1)
        board, state = board_array(game), state_array(game)
        # Post-roll fixture with a settlement on a wood port and a connected open site.
        state["prompt"] = 2
        state["rolled"][0] = 1
        state["nh"][0] = 1
        state["houses"][0, 0] = 8
        state["building"][8] = 1
        board["port"][8] = 0
        state["vacant"] = state["connected"][0] = 1 << 22
        state["hand"][0] = [3, 1, 0, 2, 2]
        self.batch = Batch(duel.Backend("cpu"), [board], [state])
        labels = [str(i) for i in range(len(core.TABLE))]
        self.match = SimpleNamespace(batch=self.batch, state=self.batch.snapshot()[0],
                                     board=SimpleNamespace(native=board, labels={core.COLORS[0]: labels}),
                                     legal=lambda: list(map(int, np.flatnonzero(self.batch.masks()[0]))))

    def test_all_port_trades_and_specific_sites(self):
        before = self.match.state.copy()
        options = immediate_build_trades(self.match)
        self.assertCountEqual([o["build_sites"] for o in options], [{"settlement": [22]}, {"city": [8]}])
        for opt in options:
            _, resources = duel.core.TABLE[self.match.legal()[opt["action_id"]]]
            self.assertEqual(resources[:2], ("WOOD", "WOOD"))
            self.assertEqual(opt["available_before_trade"], [])
        np.testing.assert_array_equal(self.match.state, before)

    def test_missing_piece_or_site_suppresses_alert(self):
        self.match.state["nh"][0] = 0
        self.match.state["connected"][0] = 0
        self.assertEqual(immediate_build_trades(self.match), [])


if __name__ == "__main__":
    unittest.main()
