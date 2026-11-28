import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rl_research.procedural.protocol import atomic
from . import four_turn_campaign as campaign, four_turn_finish as finish
from .four_turn_game_results import summarize
from .four_turn_review import should_overlap


class CampaignTests(unittest.TestCase):
    def test_partial_review_preserves_board_pairing_and_uses_only_50_fixtures(self):
        boards = [
            dict(index=i, seats=[i % 4], sha256=str(i), episodes=[10, 11, 12, 13])
            for i in range(50)
        ]

        def entry(win):
            return dict(
                win=win, opening=[], score=8, deals=1, decisions=10, truncated=0
            )

        left = {(b["index"], b["seats"][0]): entry(0) for b in boards}
        right = {k: entry(int(k[0] % 5 == 0)) for k in left}
        with tempfile.TemporaryDirectory() as temp:
            result = summarize(
                boards, left, right, save=True, review_directory=Path(temp)
            )
            self.assertEqual((result["boards"], result["paired_fixtures"]), (50, 50))
            self.assertAlmostEqual(result["paired_gain"], 0.2)
        schedule = dict(
            start=0,
            second_arm_latest=4200,
            decision_by=9000,
            games_per_policy=50,
            seconds_per_game=80,
        )
        self.assertFalse(should_overlap(600, schedule, 7, 3))
        self.assertFalse(should_overlap(800, schedule, 10, 3))
        self.assertTrue(should_overlap(1800, schedule, 10, 3))
        self.assertTrue(should_overlap(4200, schedule, 0, 3))

    def test_evening_deadline_and_overlapping_gpu_charges(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            evaluation = out / "evaluation"
            now = int(time.time())
            atomic(
                out / "allocation.json",
                dict(started=now - 17 * 3600, deadline=now, prior_usd=5.73),
            )
            atomic(out / "training.json", {})
            atomic(
                out / "evening-schedule.json",
                dict(
                    evaluation_deadline=now + 3 * 3600,
                    finish_by=now + 3 * 3600 + 300,
                    max_hours_per_eval_arm=5,
                ),
            )
            atomic(
                evaluation / "sft-early-timing.json",
                dict(started=now - 3 * 3600, ended=now - 3600, deadline=now + 7200),
            )
            with (
                patch.object(finish, "OUT", out),
                patch.object(finish, "EVAL", evaluation),
                patch.object(campaign, "OUT", out),
            ):
                b = finish.allocation()
                self.assertIsNone(campaign.funded_extension())
                self.assertEqual(b["deadline"], now + 3 * 3600)
                self.assertAlmostEqual(
                    finish.current_cost(b),
                    b["prior_usd"] + b["training_upper_usd"] + 2 * campaign.EVAL_RATE,
                    places=2,
                )
                self.assertLess(
                    b["prior_usd"]
                    + b["training_upper_usd"]
                    + 8 * campaign.EVAL_RATE
                    + b["lifecycle_reserve"],
                    campaign.LIMIT,
                )

    def test_evaluation_wall_limit_includes_earlier_compute(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            start = time.time() - 23 * 3600
            atomic(
                out / "allocation.json",
                dict(started=start, deadline=start + 24 * 3600, prior_usd=5.73),
            )
            atomic(out / "training.json", {})
            with (
                patch.object(finish, "OUT", out),
                patch.object(finish, "EVAL", out / "evaluation"),
            ):
                b = finish.allocation()
                max_spend = (
                    b["prior_usd"]
                    + b["training_upper_usd"]
                    + (b["deadline"] - b["started"]) * campaign.EVAL_RATE / 3600
                )
                self.assertLessEqual(max_spend + b["lifecycle_reserve"], 100)
                self.assertGreater(b["evaluation_available_usd"], 16)
                self.assertEqual(finish.allocation(), b)

    def test_run_allows_only_funded_conditional_update(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            out = base / "production"
            start = 500000
            atomic(
                out / "allocation.json",
                dict(
                    prior_usd=5.73,
                    started=start,
                    batches=[list(range(8))],
                    targeted=list(range(4)),
                    pilot_seconds=2700,
                ),
            )
            atomic(out / "training.json", dict(updates=[dict(update_seconds=2700)]))
            atomic(
                base / "position-selection/training-extension.json",
                dict(
                    batches=[list(range(8, 16))],
                    confirmed=[],
                    verified_sensitive=list(range(8, 12)),
                ),
            )
            with (
                patch.object(campaign, "OUT", out),
                patch.object(campaign, "ROOT", base),
            ):
                extended = campaign.funded_extension(now=start + 20 * 3600)
                self.assertEqual(len(extended["batches"]), 2)
                self.assertEqual(
                    len(set(extended["targeted"]) & set(extended["batches"][-1])), 4
                )
                self.assertIsNone(campaign.funded_extension(now=start + 24 * 3600))

    def test_reward_and_actual_endings_use_distinct_denominators(self):
        tracker = campaign.Monitor.__new__(campaign.Monitor)
        tracker.lock = threading.Lock()
        tracker.wb = Mock()
        tracker.wb.summary = {}
        now = time.time()
        tracker.plan = dict(
            started=now,
            deadline=now + 4000,
            prior_usd=5.73,
            pilot_seconds=2700,
            eval_hours=4.4,
            batches=[0],
        )
        tracker.targeted = set(range(4))
        roots = [
            dict(
                prompt_hash=i,
                rewards=[1, 0, 0, 0] if i == 0 else [0] * 4,
                simulations=96 if i == 0 else 128,
            )
            for i in range(8)
        ]
        step = dict(
            update_seconds=10,
            roots=roots,
            reference_kl=0.01,
            median_reasoning=210,
            p95_reasoning=510,
            grad_norm=0.02,
            updated_tokens=120,
            decisions=32,
            continuation_wins=0,
            sha256="abc",
        )
        tracker.committed_update({"updates": [step]})
        logged = tracker.wb.log.call_args.args[0]
        self.assertEqual(logged["GRPO monitor/mean_reward"], 1 / 32)
        self.assertEqual(logged["GRPO monitor/continuation_win_rate"], 0)
        self.assertEqual(logged["GRPO monitor/informative_roots"], 1)

    def test_gameplay_keeps_both_seats_together(self):
        board = dict(index=7, seats=[1, 3], sha256="layout", episodes=[10, 11, 12, 13])
        row = dict(win=0, opening=[])
        sft = {(7, 1): row, (7, 3): dict(row, win=1)}
        grpo = {(7, 1): dict(row, win=1)}
        self.assertEqual(summarize([board], sft, grpo)["paired_fixtures"], 0)
        grpo[7, 3] = dict(row, win=1)
        self.assertEqual(summarize([board], sft, grpo)["paired_gain"], 0.5)
