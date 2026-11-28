"""Freeze and replay-check the paired 200-game production evaluation."""

import argparse
import itertools
import random
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

from rl_research.procedural.protocol import atomic, digest, read, sha, writer
from .four_turn_campaign import OUT, ROOT
from .positions import ARCHIVE, RUN, START_SHA, game, panel


def prepare():
    split = "qwen4p-four-turn-grpo-final-v1"
    _, generated = panel.panel(trading=True, split=split, board_count=50)
    source = read(ARCHIVE)
    data = read(RUN / "prepared-balanced.json")
    excluded = {b["layout"] for part in ("train", "dev", "pilot") for b in data[part]}
    for p in panel.RESULTS.glob("*/manifest.json"):
        m = read(p)
        if isinstance(m, dict):
            excluded.update(
                b["sha256"]
                for b in m.get("boards", [])
                if isinstance(b, dict) and "sha256" in b
            )
    sft = read(
        panel.RESULTS
        / "kimi-4p-open-trade-v2-trade-aware-100/verified-first-65/qwen3-sft-50-games/split.json"
    )
    excluded.update(h for part in sft.values() for h in part["board_sha256"])
    pairs = list(itertools.combinations(range(4), 2)) * 8 + [(0, 2), (1, 3)]
    random.Random(41623).shuffle(pairs)
    boards = [
        dict(b, seats=list(ss), partition="held_out")
        for b, ss in zip(generated["boards"], pairs, strict=True)
    ]
    ids = {b["sha256"] for b in boards}
    counts = Counter(s for b in boards for s in b["seats"])
    if len(ids) != 50 or ids & excluded or list(sorted(counts.values())) != [25] * 4:
        raise ValueError("Final boards or seat balance changed")
    for k in ("checkpoint_sha256", "trade_head_sha256", "engine_sha256"):
        if generated[k] != source[k]:
            raise ValueError(f"Changed frozen {k}")
    m = dict(
        source, split=split, boards=boards, collection_panel="fresh final evaluation"
    )
    m["harness_sha256"].update(generated["harness_sha256"])
    assert (
        m["open_resources"]
        and m["opening_controller"] == "ppo"
        and m["llms"]["qwen"]["adapter_sha256"] == START_SHA
    )
    dest = OUT / "evaluation/fixtures.json"
    if dest.exists() and read(dest) != m:
        raise ValueError("Final fixtures already frozen differently")
    atomic(dest, m)
    atomic(
        OUT / "evaluation/split-audit.json",
        dict(
            layouts=len(ids),
            fixtures=100,
            policies=2,
            seats=dict(counts),
            overlap=0,
            manifest_sha256=digest(m),
            prior_layouts_checked=len(excluded),
        ),
    )


def prepare_review():
    full = OUT / "evaluation"
    directory = OUT / "evening-review"
    manifest = read(full / "fixtures.json")
    audit = read(full / "split-audit.json")
    if (
        digest(manifest) != audit["manifest_sha256"]
        or audit["overlap"]
        or len(manifest["boards"]) != 50
    ):
        raise ValueError("Review must use the original frozen panel")
    rng = random.Random(761203)
    for _ in range(10000):
        chosen = [rng.choice(b["seats"]) for b in manifest["boards"]]
        if sorted(Counter(chosen).values()) == [12, 12, 13, 13]:
            break
    else:
        raise ValueError("Could not balance seats on the frozen boards")
    boards = [
        dict(b, seats=[seat])
        for b, seat in zip(manifest["boards"], chosen, strict=True)
    ]
    subset = dict(manifest, boards=boards)
    output = directory / "fixtures.json"
    if output.exists() and read(output) != subset:
        raise ValueError("Review fixtures have changed")
    atomic(output, subset)
    atomic(
        directory / "split-audit.json",
        dict(
            audit,
            fixtures=50,
            seats=dict(Counter(chosen)),
            manifest_sha256=digest(subset),
            parent_manifest_sha256=audit["manifest_sha256"],
            selection_seed=761203,
        ),
    )
    # Only after the panel is locked, recover already played moves and their replies.
    done = partial = 0
    for board in boards:
        seat = board["seats"][0]
        name = f"board-{board['index']}-seat-{seat + 1}.json"
        source = full / "sft/qwen" / name
        if not source.exists():
            continue
        data = read(source)
        dest = directory / "sft/qwen" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(source, dest)
        for move in data["moves"]:
            for item in move.get("decision", {}).get("rounds", []):
                for ext in ("request", "reply"):
                    name = item["request"] + "." + ext
                    target = directory / "sft/requests" / name
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(full / "sft/requests" / name, target)
        if data["status"] == "running":
            partial += 1
        else:
            done += 1
    atomic(directory / "reused-sft.json", dict(completed=done, partial=partial))
    print("50 fixtures frozen, saved SFT games", done, "in progress", partial)


def evaluate(arm, review=False):
    from rl_research.four_player.qwen_trade_holdout import play_verified, verify_game

    location = OUT / ("evening-review" if review else "evaluation")
    directory = location / arm
    directory.mkdir(parents=True, exist_ok=True)
    m = read(location / "fixtures.json")
    digest_wanted = read(location / "split-audit.json")["manifest_sha256"]
    if digest(m) != digest_wanted:
        raise ValueError("Evaluation fixtures changed")
    if arm == "grpo":
        step = (
            read(location / "frozen-checkpoint.json")
            if review
            else read(OUT / "training.json")["updates"][-1]
        )
        m["llms"]["qwen"].update(
            adapter=f"{ROOT.name}/training/A100-80GB/{step['checkpoint']}",
            adapter_sha256=step["sha256"],
        )
    for k in ("checkpoint", "trade_head"):
        if sha(panel.RESULTS / m[k]) != m[k + "_sha256"]:
            raise ValueError("PPO checkpoint changed")
    with writer(directory / "games.lock"):
        dest = directory / "manifest.json"
        if dest.exists() and read(dest) != m:
            raise ValueError("Evaluation adapter or fixtures changed")
        atomic(dest, m)
        with ProcessPoolExecutor(max_workers=5, initializer=game.initialize) as pool:
            pending = []
            for b in m["boards"]:
                for s in b["seats"]:
                    path = directory / "qwen" / f"board-{b['index']}-seat-{s + 1}.json"
                    complete = path.exists() and read(path).get("status") in (
                        "complete",
                        "truncated",
                    )
                    pending.append(
                        pool.submit(
                            verify_game if complete else play_verified,
                            b,
                            s,
                            m,
                            directory,
                        )
                    )
            for i, job in enumerate(as_completed(pending), 1):
                r = job.result()
                print(
                    arm,
                    i,
                    "of",
                    len(pending),
                    r["board"],
                    r["seat"],
                    r["winner"],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "prepare-review", "sft", "grpo"])
    p.add_argument("--review", action="store_true")
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "prepare-review":
        prepare_review()
    else:
        evaluate(args.action, args.review)
