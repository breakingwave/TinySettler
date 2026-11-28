"""Replay the 300-board Qwen3 duel parent and measure the proposed full-game reward."""

import gzip
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from rl_research.astra_duel import kimi_scenarios, run as duel
from rl_research.procedural.protocol import digest, sha
from rl_research.t4_backend.backend import source
from rl_research.t4_backend.layout import END
from . import heldout_300 as panel
from .heldout_300_report import board_for


PARENT = panel.TRAINED / "qwen3"
PARENT_SHA = "57c91bfd197a96c0b603e5dd4a0c3127ab2d9a23a86c1feb18aceedeb24ee2d1"
TOKENIZER = duel.RESULTS / "kimi-4p-open-trade-v2-trade-aware-100/tokenizers/Qwen3-1.7B"
PILOT_PANELS = {
    "calibration": (2026112711, 8),
    "training": (2026112712, 256),
    "development": (2026112713, 8),
    "evaluation": (2026112714, 60),
}


class RewardReplay(duel.Match):
    """Observe the actual transitions, including forced actions and off-turn awards."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.finished_turns = 0
        self.gained_points = 0
        self.lost_points = 0
        self.before_first_choice = 0.0
        self.decision_rewards = []

    def play(self, move, source, legal, detail):
        if source == self.player:
            self.decision_rewards.append(0.0)
        actor = int(self.state["actor"])
        before = self.scores()[self.qseat]
        event = super().play(move, source, legal, detail)
        after = self.scores()[self.qseat]
        finished = int(actor == self.qseat and move == END)
        gain = max(0, after - before)
        reward = -finished + 0.5 * gain + 5 * (before < 10 <= after)
        self.finished_turns += finished
        self.gained_points += gain
        self.lost_points += max(0, before - after)
        if self.decision_rewards:
            self.decision_rewards[-1] += reward
        else:
            self.before_first_choice += reward
        return event


def check_assets():
    model, revision, run_id = panel.STUDENTS["qwen3"]
    result = duel.read(PARENT / "result.json")
    assert (result["model"], result["revision"], result["run_id"]) == (
        model,
        revision,
        run_id,
    )
    assert result["steps"] == 5358
    assert sha(PARENT / "adapter/adapter_model.safetensors") == PARENT_SHA
    assert (
        sha(PARENT / "adapter/adapter_config.json")
        == "7bfdeba08379b7b24e0250e9f8ba66db36536a738841bf33c5c5be6c7c961830"
    )
    assert (TOKENIZER / "revision.txt").read_text().strip() == revision
    assert (
        sha(TOKENIZER / "tokenizer.json")
        == "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    )
    assert (
        sha(TOKENIZER / "tokenizer_config.json")
        == "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"
    )
    for split, expected_hash in result["dataset_sha256"].items():
        assert sha(panel.RELEASE / "Qwen3-1.7B" / f"{split}.jsonl.gz") == expected_hash
    assert (
        sha(panel.RELEASE / "splits.json")
        == "d9b787eb228f1e5d70961124755419fb040b2b01e89a266dbb780e433fce3949"
    )
    return dict(
        model=model,
        revision=revision,
        run_id=run_id,
        adapter_sha256=PARENT_SHA,
        opponent_sha256=duel.ACTOR_SHA,
        steps=result["steps"],
    )


def verify_new_boards():
    seen = set(duel.read(panel.RELEASE / "splits.json"))
    panels = {}
    for split, (seed, count) in PILOT_PANELS.items():
        # The original factory also checks each layout against both PPO registries.
        _, _, entries = duel.actor_and_boards(seed, count)
        layouts = {entry["sha256"] for entry in entries}
        assert len(layouts) == count and layouts.isdisjoint(seen)
        seen.update(layouts)
        panels[split] = dict(
            panel_seed=seed, boards=count, entries_sha256=digest(entries)
        )
    return panels


def replay_with_tools(fixtures):
    from . import qwen3_eval_games as runner

    fixture = next(
        r
        for r in fixtures
        if (r["panel_seed"], r["board"], r["seat"]) == ("2026112204", "10", "1")
    )
    archive = panel.OUT / "qwen3"
    replies = 0

    def cached_reply(request):
        nonlocal replies
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        path = archive / "requests" / (key + ".request")
        assert duel.read(path) == request
        replies += 1
        return key, duel.read(path.with_suffix(".reply"))

    # Only the decoder transport is replayed. Real rules, prompts, tools and
    # the opponent run in the historical game entry point, writing to scratch.
    model, revision, _ = panel.STUDENTS["qwen3"]
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.multiple(
            runner,
            OUT=Path(tmp),
            DATA=panel.RELEASE,
            PANEL="fast512",
            STUDENT="qwen3",
            MODEL=model,
            REVISION=revision,
            generate=cached_reply,
        ),
        redirect_stdout(sys.stderr),
    ):
        runner.run_fixture(fixture, "tuned", PARENT_SHA)
        path = next(Path(tmp).glob("tuned/*/*/verified.json"))
        game_path = path.with_name(path.parent.name + ".json")
        game = duel.read(game_path)
        assert game == duel.read(archive / game_path.relative_to(tmp))
        calls = Counter(
            call["tool"]
            for event in game["moves"]
            for call in event.get("planning", [])
        )
        assert set(calls) == {"evaluate_action", "evaluate_position"}
        return dict(
            panel_seed=fixture["panel_seed"],
            board=fixture["board"],
            seat=fixture["seat"],
            moves=len(game["moves"]),
            cached_replies=replies,
            live_tool_calls=dict(calls),
        )


def replay_fixture(fixture, models, engine, rules):
    seat = int(fixture["seat"]) - 1
    board = board_for(int(fixture["panel_seed"]), int(fixture["board"]))
    name = f"board-{board.id}-actor-qwen-seat-{seat}"
    folder = panel.OUT / "qwen3/tuned" / fixture["panel_seed"] / name
    game = duel.read(folder / (name + ".json"))
    identity = game["identity"]
    assert identity["board_sha256"] == board.sha == fixture["board_sha256"]
    assert identity["episode_seed"] == board.seed and identity["qwen_seat"] == seat
    assert (
        identity["adapter_sha256"] == PARENT_SHA
        and identity["checkpoint_sha256"] == duel.ACTOR_SHA
    )
    assert (
        identity["model"] == panel.STUDENTS["qwen3"][0]
        and identity["revision"] == panel.STUDENTS["qwen3"][1]
    )
    assert (
        identity["initial_settlements"] == "ppo"
        and identity["planning"] == kimi_scenarios.FULL_SCORES_VERSION
    )
    assert identity["serving"] == "fast512" and identity["reasoning_budget"] == 512
    fixture_keys = {"board_id", "episode_seed", "board_sha256", "opponent", "qwen_seat"}
    settings = {k: v for k, v in identity.items() if k not in fixture_keys}
    match = RewardReplay(
        board, engine, seat, "actor", player="qwen", player_settings=settings
    )
    verified, _ = duel.verified_game(match, game, models, rules)
    assert verified == duel.read(folder / "verified.json")
    win = int(match.outcome() == "qwen")
    points = match.scores()[seat]
    assert points == match.gained_points - match.lost_points
    total = match.before_first_choice + sum(match.decision_rewards)
    assert total == -match.finished_turns + 0.5 * match.gained_points + 5 * win
    choices = [e for e in game["moves"] if e["source"] == "qwen"]
    rounds = [r for e in choices for r in e["rounds"]]
    return dict(
        win=win,
        truncated=int(match.outcome() == "truncated"),
        points=points,
        finished_own_turns=match.finished_turns,
        positive_points=match.gained_points,
        lost_points=match.lost_points,
        prefix_reward=match.before_first_choice,
        reward=total,
        decisions=len(choices),
        tool_calls=sum(len(e["planning"]) for e in choices),
        model_replies=len(rounds),
        output_tokens=sum(r["output_tokens"] for r in rounds),
        invalid_replies=sum(r["kind"].startswith("invalid") for r in rounds),
    )


def main():
    if os.environ.get("PYTHONHASHSEED") != "0" or not __debug__:
        raise SystemExit("Use PYTHONHASHSEED=0 and keep Python assertions enabled.")
    with gzip.open(panel.RELEASE / "conversations/train.jsonl.gz", "rt") as f:
        schemas = json.loads(next(f))["tools"]
    assert (
        digest(schemas)
        == "96550088d2b02b2040345f9fcb4bcd2924b3d2ff66f1b23755753f39dd5dd0e3"
    )
    assets = check_assets()
    duel.torch.set_num_threads(1)
    fixtures = panel.fixtures()
    models, _, _ = duel.actor_and_boards(int(fixtures[0]["panel_seed"]), 1)
    engine, rules = duel.Backend("cpu"), duel.rules_text()
    manifest = duel.read(duel.RESULTS / "kimi-low-all-scores-panel/manifest.json")
    assert duel.digest(rules) == manifest["panel"]["game_rules_sha256"]
    assert duel.digest(kimi_scenarios.STRATEGY) == manifest["guide_sha"]
    boards = {row["board_sha256"] for row in fixtures}
    assert len(boards) == 60 and len(fixtures) == 120
    assert {(r["board_sha256"], r["seat"]) for r in fixtures} == {
        (board, seat) for board in boards for seat in ("1", "2")
    }
    games = [replay_fixture(f, models, engine, rules) for f in fixtures]
    won = [g for g in games if g["win"]]
    lost = [g for g in games if not g["win"] and not g["truncated"]]
    prior = duel.read(panel.OUT / "summary.json")["metrics"]["qwen3"]
    assert (len(games), len(won), sum(g["truncated"] for g in games)) == (
        prior["games"],
        prior["wins"],
        prior["truncated"],
    )

    def averages(rows):
        return {k: round(mean(row[k] for row in rows), 4) for k in rows[0]}

    print(
        json.dumps(
            dict(
                assets=assets,
                schema_sha256=digest(schemas),
                engine_contract=duel.core.CONTRACT,
                native_source_sha256=duel.digest(source()),
                rules_sha256=duel.digest(rules),
                strategy_sha256=duel.digest(kimi_scenarios.STRATEGY),
                tool_replay=replay_with_tools(fixtures),
                fixtures=len(games),
                wins=len(won),
                all_games=averages(games),
                wins_only=averages(won),
                losses_only=averages(lost),
                games_with_vp_loss=sum(g["lost_points"] > 0 for g in games),
                loss_outranks_win_pairs=sum(
                    a["reward"] > b["reward"] for a in lost for b in won
                ),
                all_loss_win_pairs=len(lost) * len(won),
                proposed_panels=verify_new_boards(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
