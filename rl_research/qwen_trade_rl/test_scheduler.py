import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch
from .positions import game
from .sampling import Decision
from .scheduler import batch_rollout


class SchedulerTest(unittest.TestCase):
    def test_forks_cross_roots_and_score_before_children_finish(self):
        batch = [({}, {"prompt_hash": str(i)}) for i in range(2)]
        child_started = [threading.Event(), threading.Event()]
        scored = [threading.Event(), threading.Event()]
        expected = [{} for _ in batch]

        def sample(row, seed, ancestor, fork):
            r = int(row[1]["prompt_hash"])
            i = next(i for i in range(4) if seed == game.seed("domain", 5, str(r), i))
            if i >= 2:
                self.assertIs(ancestor, expected[r][i - 2])
                child_started[r].set()
                self.assertTrue(child_started[1 - r].wait(5))
                self.assertTrue(scored[r].wait(5))
            d = Decision(move={"action_id": i % 2}, split=fork)
            expected[r][i] = d
            return d

        calls = []

        def score(row, choices, worlds, domain, with_transitions):
            r = int(row[1]["prompt_hash"])
            scored[r].set()
            calls.append((r, tuple(choices)))
            return (
                {k: [r] * worlds for k in choices},
                {k: ["hash"] * worlds for k in choices},
            )

        with (
            ThreadPoolExecutor(8) as executor,
            ThreadPoolExecutor(2) as cpu,
            patch("rl_research.qwen_trade_rl.scheduler.terminal_scores", score),
        ):
            engine = SimpleNamespace(workflow_limit=8, workers=executor, sample=sample)
            result = batch_rollout(engine, cpu, batch, True, 5, 16, "domain")
        self.assertEqual(len(calls), 4)
        for r, (row, group, scores, successors) in enumerate(result):
            self.assertEqual(group, [expected[r][i] for i in range(4)])
            self.assertEqual(set(scores), {"0", "1"})
            self.assertEqual(scores["1"], [r] * 16)
            self.assertEqual(len(successors["0"]), 16)

    def test_native_paired_worlds_and_independent_groups(self):
        from .positions import RUN, rows, read, terminal_scores

        game.initialize()
        root = next(
            b
            for b in rows(read(RUN / "positions.json"), "pilot")
            if b[1]["role"] == "board"
        )

        def sample(row, seed, ancestor, fork):
            i = next(
                i
                for i in range(4)
                if seed == game.seed("test", 1, row[1]["prompt_hash"], i)
            )
            return Decision(move={"action_id": i % 2})

        expected = terminal_scores(
            root, {str(i): {"action_id": i} for i in range(2)}, 2, "test", True
        )
        with ThreadPoolExecutor(4) as gen, ThreadPoolExecutor(2) as cpu:
            engine = SimpleNamespace(workflow_limit=4, workers=gen, sample=sample)
            output = batch_rollout(engine, cpu, [root], False, 1, 2, "test")[0]
            self.assertEqual(tuple(output[2:]), expected)
            dev = batch_rollout(engine, cpu, [root], False, 1, 2, "test", True)[0]
            self.assertEqual(len(dev[1]), 1)
            self.assertEqual(dev[2]["0"], expected[0]["0"])
