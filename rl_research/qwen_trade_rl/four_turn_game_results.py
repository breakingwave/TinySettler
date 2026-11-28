"""Compute board-paired evaluation results independently of completion order."""

import csv
import random
from statistics import mean

from rl_research.procedural.protocol import atomic, read
from .four_turn_campaign import OUT


def read_finished(directory, fixtures, cache):
    for b in fixtures:
        for s in b["seats"]:
            key = (b["index"], s)
            if key in cache:
                continue
            file = directory / "qwen" / f"board-{b['index']}-seat-{s + 1}.json"
            if not file.exists():
                continue
            game = read(file)
            if game["status"] not in ("complete", "truncated"):
                continue
            r = game["result"]
            if (r["board_sha256"], r["seat"], r["episode_seed"]) != (
                b["sha256"],
                s + 1,
                b["episodes"][s],
            ):
                raise ValueError("Fixture identity changed")
            count = sum(m["source"] == "qwen" for m in game["moves"])
            deals = sum(
                m["action"] == "trade"
                and m["kind"] == "confirm"
                and s in (m["seat"], m["partner"])
                for m in game["moves"]
            )
            cache[key] = dict(
                win=int(r["winner"] == s + 1),
                score=r["points"][s],
                truncated=int(game["status"] == "truncated"),
                deals=deals,
                decisions=count,
                opening=game["moves"][:16],
            )


def summarize(boards, sft, grpo, save=False, review_directory=None):
    rows = []
    deltas = []
    for b in boards:
        keys = [(b["index"], s) for s in b["seats"]]
        if not all(key in sft and key in grpo for key in keys):
            continue
        board_delta = []
        for key in keys:
            a, c = sft[key], grpo[key]
            if a["opening"] != c["opening"]:
                raise ValueError("PPO openings differ")
            delta = c["win"] - a["win"]
            rows.append(
                dict(
                    board=key[0],
                    seat=key[1] + 1,
                    layout=b["sha256"],
                    episode_seed=b["episodes"][key[1]],
                    sft_win=a["win"],
                    grpo_win=c["win"],
                    difference=delta,
                )
            )
            board_delta.append(delta)
        deltas.append(mean(board_delta))
    result = dict(
        boards=len(deltas),
        paired_fixtures=len(rows),
        sft_completed=len(sft),
        grpo_completed=len(grpo),
    )
    if not rows:
        return result
    result.update(
        sft_wins=sum(r["sft_win"] for r in rows),
        grpo_wins=sum(r["grpo_win"] for r in rows),
        sft_win_rate=mean(r["sft_win"] for r in rows),
        grpo_win_rate=mean(r["grpo_win"] for r in rows),
        paired_gain=mean(deltas),
        grpo_only=sum(r["difference"] == 1 for r in rows),
        sft_only=sum(r["difference"] == -1 for r in rows),
    )
    if len(deltas) >= 5:
        rng = random.Random(82493)
        samples = sorted(
            sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(10000)
        )
        result.update(ci_low=samples[249], ci_high=samples[9749])
    if save:
        target = 50 if review_directory is not None else 100
        if (len(rows), len(boards), len(deltas), len(sft), len(grpo)) != (
            target,
            50,
            50,
            target,
            target,
        ):
            raise ValueError("Incomplete final panel")
        for label, data in (("sft", sft), ("grpo", grpo)):
            result[label] = dict(
                mean_points=mean(r["score"] for r in data.values()),
                completed_deals=sum(r["deals"] for r in data.values()),
                qwen_decisions=sum(r["decisions"] for r in data.values()),
                truncations=sum(r["truncated"] for r in data.values()),
            )
        output = (
            review_directory if review_directory is not None else OUT / "evaluation"
        )
        with (output / "paired-fixtures.csv").open("w") as f:
            csv_writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        atomic(output / "results.json", result)
    return result
