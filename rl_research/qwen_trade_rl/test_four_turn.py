import copy
import hashlib
import unittest
from types import SimpleNamespace

from rl_research.procedural.protocol import digest
from .positions import RUN, rows
from .four_turn import (
    ENDINGS,
    batch_pieces,
    panel,
    read,
    restore,
    score_leaf,
    segment,
    select_pilot,
    init_endings,
    game,
    training_batches,
)


def automatic_decision(match, menu, seed):
    h = panel.digest(match.prompt(menu))
    if match.direct_role:
        terms = {"action": "pass" if match.direct_role == "offer" else "decline"}
        d = dict(action_id=match.resolve_direct(menu, terms), trade_action=terms)
    else:
        d = dict(action_id=list(menu).index(panel.automatic(match, menu)))
    return SimpleNamespace(move=dict(d, prompt_sha256=h, tools=[], rounds=[]))


class FourTurnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_endings()
        cls.data = read(RUN / "positions.json")
        cls.batch = select_pilot(cls.data)

    def test_stratification_and_heldout(self):
        self.assertEqual(len({b["layout"] for b, r in self.batch}), 8)
        self.assertEqual(
            sorted(b["seat"] for b, r in self.batch), [0, 0, 1, 1, 2, 2, 3, 3]
        )
        self.assertEqual(sum(r["role"] == "board" for _, r in self.batch), 4)
        hold = {b["layout"] for split in ("train", "dev") for b in self.data[split]}
        self.assertFalse(hold & {b["layout"] for b, r in self.batch})

    def test_own_turns_replay_and_paired_endings(self):
        for row in (self.batch[0], self.batch[4], self.batch[5]):
            m, menu = restore(row)
            h = row[1]["prompt_hash"]
            start = int(m.state["turns"])
            owner = int(m.state["turn"])
            count = len(m.history)

            def play():
                return segment(m, h, "cpu-smoke", 0, automatic_decision)

            samples, moves, table, cutoff = play()
            self.assertTrue(samples)
            owners = [(owner + t - start) % 4 for t in range(start, cutoff)]
            self.assertEqual(owners.count(m.seat), 4)
            self.assertEqual(owners[-1], m.seat)
            self.assertEqual(len(m.history), count)
            self.assertEqual(panel.digest(m.prompt(menu)), h)
            self.assertTrue(
                all((x["seat"] == m.seat) for x in moves if x["source"] == "qwen")
            )
            self.assertEqual(moves, play()[1])
            seeds = list(range(ENDINGS))
            endings, n = score_leaf(table, m.seat, seeds)
            self.assertEqual(len(endings), ENDINGS)
            self.assertTrue(all(x in range(4) for x in endings))
            self.assertEqual(n, 0 if table.winner() >= 0 else ENDINGS)
            self.assertEqual(endings, score_leaf(table, m.seat, seeds)[0])

    def test_terminal_and_equal_branch_credit(self):
        table = SimpleNamespace(winner=lambda: 3)
        self.assertEqual(score_leaf(table, 1, range(32)), ([3] * 32, 0))
        group = []
        for i, reward in enumerate([0.25, 0.75, 0.25, 0.75]):
            d = SimpleNamespace(rounds=[dict(segments=[{"ids": [1] * (i + 1)}])])
            group.append(dict(reward=reward, samples=[d]))
        mass = [(hi - lo) * adv for _, lo, hi, adv in batch_pieces([group])]
        self.assertEqual(mass, [-0.625, 0.625, -0.625, 0.625])

    def test_training_plan_refuses_repeats_changes_and_heldout(self):
        by_layout = {b["layout"]: r["prompt_hash"] for b, r in rows(self.data, "train")}
        keys = list(by_layout.values())[:8]
        plan = dict(prepared_digest=digest(self.data), batches=[keys])
        self.assertEqual(len(training_batches(self.data, plan)[0]), 8)
        with self.assertRaisesRegex(ValueError, "repeats"):
            training_batches(self.data, dict(plan, batches=[keys, keys]))
        with self.assertRaisesRegex(ValueError, "changed"):
            training_batches(self.data, dict(plan, prepared_digest="other"))
        overlap = copy.deepcopy(self.data)
        overlap["dev"][0]["layout"] = next(iter(by_layout))
        with self.assertRaisesRegex(ValueError, "split"):
            training_batches(overlap, dict(plan, prepared_digest=digest(overlap)))

    def test_fast_trades_replay_reference_endings(self):
        trajectories = []
        for row in self.batch:
            match, _ = restore(row)
            for index in range(6):
                leaf = match.table.fork(match.seat, game.seed("fourturn-bench", index))
                leaf.trace = []
                with game.torch.inference_mode():
                    self.assertEqual(
                        game.continue_game(leaf, ("heuristic",) * 4), "terminal"
                    )
                trajectories.append(
                    (leaf.winner(), leaf.trace, leaf.state["vp"].tolist(), leaf.ply)
                )
        self.assertEqual(
            hashlib.sha256(repr(trajectories).encode()).hexdigest(),
            "3069641682ed78161a86c600c79a661d33f75b45d0d8908148e601c83b374899",
        )
