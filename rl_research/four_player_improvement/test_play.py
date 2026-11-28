"""Protect menu parity, paired search seeds and restart behavior in four-player evaluation."""

import tempfile
import unittest
from pathlib import Path

from rl_research.four_player import llm_panel
from rl_research.procedural.protocol import digest, read
from . import play, roots


class GameplayTests(unittest.TestCase):
    def test_keep_matches_independent_frozen_controller(self):
        split, board, seat = "qwen4p-eval-tests-v1", 1, 2
        smoke = play.smoke(split, board, seat)
        match = roots.make_match(split, board, seat)
        while not match.finished():
            menu = match.menu()
            source = llm_panel.source_for(match, "ppo", menu)
            action = menu[0] if source == "forced" else llm_panel.automatic(match, menu)
            match.play(action, source, menu)
        self.assertEqual(smoke["trajectory_sha256"],
                         digest([play._pure_move(r) for r in match.history]))
        self.assertEqual(smoke["winner"], match.table.winner())

    def test_resume_replays_decisions_and_checks_identity(self):
        split, board, seat = "qwen4p-eval-tests-v1", 0, 1
        kwargs = dict(split=split, board=board, seat=seat, arm="standalone")
        fresh = play.play_fixture(**kwargs, standalone=roots.ppo_action)
        called = 0

        def interrupted(match, menu):
            nonlocal called
            called += 1
            if called == 4:
                raise RuntimeError("interrupted")
            return roots.ppo_action(match, menu)

        with tempfile.TemporaryDirectory() as tmp:
            kwargs.update(out=tmp, identity="test-native-as-actor-v1")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                play.play_fixture(**kwargs, standalone=interrupted)
            receipt, = Path(tmp).glob("standalone/*/*.json")
            self.assertEqual(len(read(receipt)["decisions"]), 3)
            called = 0

            def counted(match, menu):
                nonlocal called
                called += 1
                return roots.ppo_action(match, menu), {"actor": "test"}

            resumed = play.play_fixture(**kwargs, standalone=counted)
            self.assertEqual(called, fresh["decisions"] - 3)
            self.assertEqual(resumed["trajectory_sha256"], fresh["trajectory_sha256"])
            self.assertEqual(resumed, play.play_fixture(**kwargs, standalone=interrupted))
            kwargs["identity"] = "different"
            with self.assertRaisesRegex(ValueError, "different configuration"):
                play.play_fixture(**kwargs, standalone=counted)

    def test_search_scores_equal_candidates_and_rejects_ties(self):
        split, board, seat = "qwen4p-eval-tests-v1", 2, 3
        match = roots.make_match(split, board, seat)
        while True:
            menu = match.menu()
            if llm_panel.source_for(match, "qwen", menu) == "qwen":
                break
            roots.play_action(match, menu, roots.ppo_action(match, menu))
        anchor = roots.ppo_action(match, menu)
        proposal = next(roots.action_for(match, menu, i) for i in range(len(menu))
                        if roots.action_for(match, menu, i) != anchor)
        options = dict(proposer=lambda *_: proposal, standalone=None, dense=None, worlds=2,
                       limit=2, namespace="unit-independent-game-search", gate_threshold=.5)
        search = play._choose(match, match.menu(), "candidate_search", gate=None, **options)
        hybrid = play._choose(match, match.menu(), "verified_hybrid", gate=lambda *_: 1., **options)
        self.assertEqual(search["search"], hybrid["search"])
        self.assertEqual(search["search"]["candidates"], [anchor, proposal])
        self.assertEqual(search["choice"], hybrid["choice"])
        wins = search["search"]["wins"]
        self.assertEqual(search["choice"], proposal if wins[1] > wins[0] else anchor)


if __name__ == "__main__":
    unittest.main()
