"""Replay the head-to-head traces, recheck every PPO choice and summarize outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch

from .run import ARMS, OUT, ROOT, Backend, Board, Match, core, policies, rollout, save, scheduled_ids


def replay(match, stored, models):
    assert stored["identity"] == match.identity
    for row in stored["moves"]:
        assert match.outcome() is None
        legal = match.legal()
        seat = int(match.state["actor"])
        source = "forced" if len(legal) == 1 else "qwen" if seat == match.qseat else match.arm
        assert row["source"] == source
        for p, color in enumerate(match.python.state.colors):
            np.testing.assert_array_equal(match.batch.obs([0], [p])[0], core.encode(match.python, color))
        if source == "qwen":
            choice = json.loads(row["output"])
            idx = choice["actionId"]
            assert choice == {"actionId": row["actionId"]} and type(idx) is int
            assert list(legal) == row["menu"] and 0 <= idx < len(legal)
            assert row["move"] == row["menu"][idx]
            assert 0 <= row["reasoning_tokens"] <= match.identity["reasoning_budget"]
        elif source == "forced":
            assert row["move"] == next(iter(legal))
        else:
            move, details = match.opponent(models, legal)
            assert move == row["move"] and details["actor_move"] == row["actor_move"]
        details = {k: v for k, v in row.items() if k not in {"turn", "seat", "source", "move", "chance", "menu"}}
        assert match.play(row["move"], source, legal, details) == row
    assert match.record() == stored


def audit(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    layouts = rollout.load_boards(ROOT / manifest["training_manifest"])
    ids = [int(k) for k in manifest["boards"]]
    assert ids == random.Random(manifest["sample_seed"]).sample(sorted(layouts), len(ids))
    assert manifest["training_manifest_sha256"] == rollout.BOARD_SHA and len(layouts) == 1000
    torch.set_num_threads(1)
    models, native = policies(), Backend("cpu")
    rows = []
    for i in scheduled_ids(manifest, directory):
        board = Board(layouts[i], manifest["sample_seed"])
        assert manifest["boards"][str(i)] == board.sha
        roll_lists = []
        for arm in ARMS:
            for seat in (0, 1):
                m = Match(board, native, seat, arm, manifest["reasoning_budget"])
                record = json.loads((directory / (m.name + ".json")).read_text())
                replay(m, record, models)
                assert m.outcome() is not None
                counts = Counter(x["source"] for x in m.history)
                roll_lists.append([x["chance"] for x in m.history if x["move"] == 331])
                rows.append(dict(board=i, arm=arm, seat=seat, winner=m.outcome(), qwen=record["qwen_points"],
                                 opponent=record["opponent_points"], turns=record["turns"], actions=len(m.history),
                                 qwen_choices=counts["qwen"], opponent_choices=counts[arm], forced=counts["forced"]))
        longest = max(roll_lists, key=len)
        assert all(seq == longest[:len(seq)] for seq in roll_lists)
    summary = []
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        wins = Counter(r["winner"] for r in group)
        summary.append(dict(opponent=arm, games=len(group), opponent_wins=wins[arm], qwen_wins=wins["qwen"],
                            truncations=wins["truncated"], qwen_mean_vp=sum(r["qwen"] for r in group)/len(group),
                            opponent_mean_vp=sum(r["opponent"] for r in group)/len(group),
                            opponent_wins_by_qwen_seat=[sum(r["seat"] == p and r["winner"] == arm for r in group)
                                                       for p in (0, 1)]))
    return dict(summary=summary, games=rows, checked_actions=sum(r["actions"] for r in rows),
                checked_qwen_decisions=sum(r["qwen_choices"] for r in rows),
                checked_ppo_decisions=sum(r["opponent_choices"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    directory = parser.parse_args().out
    result = audit(directory)
    save(directory / "verified.json", result)
    print(json.dumps(result["summary"], indent=2))
