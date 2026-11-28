import unittest

from rl_research.four_player import llm_panel
from rl_research.four_player.trading import BUNDLES

from . import roots


class RootTests(unittest.TestCase):
    def test_paired_scores_and_online_prefix_replay(self):
        split = "4p-improvement-roots-smoke"
        interventions = []

        def take_second_board_move(match, menu):
            anchor = roots.ppo_action(match, menu)
            if not match.table.window:
                action = roots.action_for(match, menu, 1)
                if action != anchor:
                    interventions.append(len(match.history))
                return action
            return anchor

        rows = roots.collect_roots(
            split, 1, 0, learner=take_second_board_move, max_roots=8
        )
        self.assertTrue(interventions)
        self.assertTrue(any(r["event"] > interventions[0] for r in rows))
        row = rows[-1]
        match, menu = roots.restore_root(row)
        choices = roots.candidates(match, menu, dense=roots.DENSE_CHECKPOINT)
        self.assertEqual(choices[0], roots.ppo_action(match, menu))
        self.assertEqual(len(set(map(roots.action_key, choices))), len(choices))
        snapshot = match.state.tobytes()
        first = roots.score_actions(match, menu, choices, worlds=4, namespace="test")
        second = roots.score_actions(
            match, menu, reversed(choices), worlds=4, namespace="test"
        )
        self.assertEqual(first, second)
        self.assertTrue(
            all(w in range(4) for outcomes in first.values() for w in outcomes)
        )
        self.assertEqual(match.state.tobytes(), snapshot)
        self.assertEqual(len(match.history), row["event"])

    def test_append_and_replay_exact_fundable_terms(self):
        split = "4p-improvement-roots-smoke"
        match = roots.make_match(split, 1, 0)
        prefix = []
        injected = False
        while not match.finished():
            menu = match.menu()
            active = llm_panel.source_for(match, "qwen", menu) == "qwen"
            if active and injected:
                root = roots.root_record(
                    match, menu, split=split, board=1, prefix=prefix
                )
                replay, restored_menu = roots.restore_root(root)
                self.assertEqual(match.state.tobytes(), replay.state.tobytes())
                self.assertEqual(match.prompt(menu), replay.prompt(restored_menu))
                return
            move = roots.ppo_action(match, menu)
            if active and match.direct_role in ("offer", "reply"):
                sign = 1 if match.direct_role == "offer" else -1
                proposal = "offer" if sign == 1 else "counter"
                listed = [roots.action_for(match, menu, i) for i in range(len(menu))]
                for terms in BUNDLES.tolist():
                    custom = dict(
                        kind="trade",
                        action=proposal,
                        delta=[sign * v for v in terms],
                        partner=-1,
                    )
                    if custom in listed:
                        continue
                    try:
                        idx = roots.resolve_action(match, menu, custom)
                    except ValueError:
                        continue
                    self.assertEqual(custom, roots.action_for(match, menu, idx))
                    self.assertEqual(move, roots.ppo_action(match, menu))
                    roots.score_actions(
                        match, menu, [move, custom], worlds=2, namespace="test"
                    )
                    self.assertEqual(custom, roots.action_for(match, menu, idx))
                    move, injected = custom, True
                    break
            roots.play_action(match, menu, move)
            prefix.append(move)
        self.fail("Expected to replay an off-menu trade on this board")


if __name__ == "__main__":
    unittest.main()
