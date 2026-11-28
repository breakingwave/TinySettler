"""Train the four-player GRPO board opponent with the deployed trade head frozen."""

import os
import shutil
import sqlite3

from . import dense_ppo as d

RESULTS = d.STARTER_DIR.parent
OUT = RESULTS / "four-player-grpo-opponent-arm1-20261127"
MANIFEST = (
    RESULTS / "qwen4p-grpo-four-turn-v1/production/evening-review/grpo/manifest.json"
)
PREVIOUS_PANEL = RESULTS / "four-player-dense-20261126/boards.json"
TRAIN = "four-player-grpo-opponent-arm1-train-20261127"
ARM = "turn-points-win"
VALID = "four-player-grpo-opponent-arm1-validation-20261127"
CONFIRM = "four-player-grpo-opponent-arm1-confirmation-20261127"
NBOARDS = 1000
WORKERS = 16
CPU = 0.70
INTERVAL = 30
LIMIT = 240
MIN_GAIN_WINS = 40
PATIENCE = 2


def prepare_panels():
    old = set(d.read(PREVIOUS_PANEL))
    target = OUT / "panels.json"
    if target.exists():
        return d.read(target)
    panels = {
        split: [
            d.f.l.core.fingerprint(d.f.fresh(split, i, 0)[0].state.board.map)
            for i in range(NBOARDS)
        ]
        for split in (VALID, CONFIRM)
    }
    fps = [fp for panel in panels.values() for fp in panel]
    assert len(set(fps)) == len(fps) and not old.intersection(fps)
    with sqlite3.connect(f"file:{d.STARTER_DIR}/boards.sqlite?mode=ro", uri=True) as db:
        assert not any(
            db.execute("select 1 from boards where fp=?", (fp,)).fetchone()
            for fp in fps
        )
    seeds = {
        d.f.seed("4p", split, i, "layout") for split in panels for i in range(NBOARDS)
    }
    assert len(seeds) == len(fps)
    d.atomic(target, panels)
    return panels


def evaluate_segment(folder, previous, split, target_seconds, panels, excluded):
    dest = folder / ARM
    dest.mkdir(parents=True, exist_ok=True)
    d.atomic(folder / "boards.json", panels[split])
    resume = dest / "resume.pt"
    if not resume.exists():
        tmp = dest / "parent.tmp"
        shutil.copyfile(previous / ARM / "resume.pt", tmp)
        os.replace(tmp, resume)
    if not (folder / "score.json").exists():
        d.run(
            folder,
            ARM,
            target_seconds,
            NBOARDS,
            WORKERS,
            CPU,
            eval_split=split,
            extra_heldout=excluded,
            optimizer_threads=6,
            train_split=TRAIN,
            trade_path=str(RESULTS / d.read(MANIFEST)["trade_head"]),
        )
        rows = [r for p in sorted(dest.glob("eval-*.json")) for r in d.read(p)]
        assert [
            (r["index"], r["seat"], r["fingerprint"], r["episode_seed"]) for r in rows
        ] == [
            (i, seat, fp, d.f.seed("4p", split, i, seat))
            for i, fp in enumerate(panels[split])
            for seat in range(4)
        ]
        wins = d.np.array([r["winner"] == r["seat"] for r in rows]).reshape(NBOARDS, 4)
        receipt = d.read(dest / "training.json")
        assert d.sha(dest / "final.pt") == receipt["sha256"]
        score = dict(
            wins=int(wins.sum()),
            games=len(rows),
            win_rate=float(wins.mean()),
            board_wins=wins.sum(1).tolist(),
            seat_wins=wins.sum(0).tolist(),
            truncations=sum(r["winner"] < 0 for r in rows),
            training=receipt,
            confirmed_trades=sum(r["confirmed_trades"] for r in rows),
        )
        assert score["confirmed_trades"] > 0
        d.atomic(folder / "score.json", score)
    return d.read(folder / "score.json")


def brief(score):
    return {
        k: score[k] for k in ("wins", "games", "win_rate", "truncations", "seat_wins")
    }


def main():
    OUT.mkdir(exist_ok=True)
    _lock = d.writer(OUT / "campaign.lock")
    manifest = d.read(MANIFEST)
    parent = RESULTS / manifest["checkpoint"]
    assert manifest["domestic_trading"] and manifest["open_resources"]
    assert (
        parent == d.BOARD_CHECKPOINT
        and d.sha(parent) == manifest["checkpoint_sha256"] == d.BOARD_HASH
    )
    assert d.sha(RESULTS / manifest["trade_head"]) == manifest["trade_head_sha256"]
    initial = dict(
        seconds=0.0,
        cpu_seconds=0.0,
        games=0,
        iterations=0,
        choices=0,
        steps=0,
        truncations=0,
    )
    starting = OUT / "initial"
    (starting / ARM).mkdir(parents=True, exist_ok=True)
    seed_checkpoint = starting / ARM / "resume.pt"
    if not seed_checkpoint.exists():
        model = d.f.Model()
        model.load_state_dict(d.torch.load(parent, weights_only=True))
        opt = d.torch.optim.Adam(model.parameters(), lr=3e-5)
        d.checkpoint(
            seed_checkpoint,
            dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                state=initial,
                arm=ARM,
                starter=d.BOARD_HASH,
            ),
        )
    config = dict(
        parent=str(parent),
        parent_sha256=manifest["checkpoint_sha256"],
        manifest=str(MANIFEST),
        frozen_trade_head=manifest["trade_head"],
        trade_head_sha256=manifest["trade_head_sha256"],
        train_split=TRAIN,
        starting_optimizer="fresh Adam",
        starting_critic="original self-060 weights",
        cpu_target=CPU,
        workers=WORKERS,
        arm=ARM,
        interval_minutes=INTERVAL,
        max_additional_minutes=LIMIT,
        patience=PATIENCE,
        minimum_gain_wins=MIN_GAIN_WINS,
        games_per_checkpoint=NBOARDS * 4,
        validation=VALID,
        confirmation=CONFIRM,
        turn_cost=-1,
        point_bonus=0.5,
        win_bonus=5,
        opponents="three frozen greedy self-060 actors",
    )
    if (OUT / "config.json").exists():
        assert d.read(OUT / "config.json") == config
    d.atomic(OUT / "config.json", config)
    panels = prepare_panels()
    excluded = set(d.read(PREVIOUS_PANEL)).union(*panels.values())

    def folder(m):
        return OUT / f"plus-{m:03d}min"

    history = []
    previous = starting
    failures = 0
    best = qualifying_best = 0
    for minute in range(0, LIMIT + 1, INTERVAL):
        root = folder(minute)
        score = evaluate_segment(
            root, previous, VALID, initial["seconds"] + 60 * minute, panels, excluded
        )
        if minute:
            if score["wins"] > history[best // INTERVAL]["wins"]:
                best = minute
            if (
                score["wins"]
                >= history[qualifying_best // INTERVAL]["wins"] + MIN_GAIN_WINS
            ):
                failures = 0
                qualifying_best = minute
            else:
                failures += 1
        history.append(
            dict(additional_minutes=minute, **brief(score), missed_checks=failures)
        )
        d.atomic(OUT / "history.json", history)
        print(history[-1], flush=True)
        previous = root
        if failures >= PATIENCE:
            break
    reason = (
        "two consecutive checks below improvement threshold"
        if failures >= PATIENCE
        else "four-hour limit"
    )
    scores = {}
    for m in dict.fromkeys((0, best)):
        scores[m] = evaluate_segment(
            OUT / f"confirm-{m:03d}min", folder(m), CONFIRM, 0, panels, excluded
        )
    delta = (d.np.asarray(scores[best]["board_wins"]) - scores[0]["board_wins"]) / 4
    rng = d.np.random.default_rng(9271)
    ci = d.np.quantile(
        [delta[rng.integers(NBOARDS, size=NBOARDS)].mean() for _ in range(10000)],
        [0.025, 0.975],
    )
    end = score["training"]
    elapsed = end["seconds"] - initial["seconds"]
    stats = dict(
        added_games=end["games"] - initial["games"],
        added_decisions=end["choices"] - initial["choices"],
        seconds=elapsed,
        cpu_pct=100
        * (end["cpu_seconds"] - initial["cpu_seconds"])
        / os.cpu_count()
        / elapsed,
    )
    d.atomic(
        OUT / "results.json",
        dict(
            reason=reason,
            validation=history,
            best_added_minutes=best,
            selected=str(folder(best) / ARM / "final.pt"),
            latest=str(previous / ARM / "final.pt"),
            training=stats,
            confirmation={str(m): brief(s) for m, s in scores.items()},
            paired_gain=float(delta.mean()),
            paired_ci95=ci.tolist(),
        ),
    )


if __name__ == "__main__":
    main()
