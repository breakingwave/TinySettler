import unittest
from .sampling import Decision, credit


class CreditTest(unittest.TestCase):
    def test_branch_segments_share_prefix_once(self):
        def leaf(fork):
            return Decision(
                rounds=[{"segments": [{"ids": [10, 11, 12, 13]}]}], split=fork
            )

        group = [leaf(None), leaf(None), leaf((0, 0, 2)), leaf((0, 0, 1))]
        pieces = list(credit(group, [1.0, 0.0, 0.0, 0.0], True))
        self.assertEqual(sum(b - a for _, a, b, _ in pieces), 13)
        self.assertEqual(
            [(a, b, x) for _, a, b, x in pieces],
            [
                (0, 2, 0.25),
                (2, 4, 0.625),
                (0, 1, -0.25),
                (1, 4, -0.125),
                (2, 4, -0.375),
                (1, 4, -0.125),
            ],
        )

    def test_flat_centers_rewards_and_uses_all_samples(self):
        group = [Decision(rounds=[{"segments": [{"ids": [1, 2]}]}]) for _ in range(4)]
        self.assertEqual(
            [r for _, _, _, r in credit(group, [1.0, 0.0, 0.0, 0.0], False)],
            [0.75, -0.25, -0.25, -0.25],
        )
