"""Report matched four-seat gameplay from run.py's games directory and board registry."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from rl_research.procedural.protocol import atomic, digest, read


def _arm(games, split, layouts, arm):
    records, pending, settings = {}, [], None
    counts = Counter()
    role_stats = defaultdict(Counter)
    folder = games / arm / digest(split)[:12]
    for board, layout in sorted(layouts.items()):
        for seat in range(4):
            path = folder / f"board-{board}-seat-{seat + 1}.json"
            if not path.exists():
                pending.append([board, seat, "missing"])
                continue
            data = read(path)
            fixture = data["fixture"]
            location = dict(split=split, board=board, seat=seat, layout=layout, arm=arm)
            if (
                any(fixture[k] != v for k, v in location.items())
                or digest(fixture) != data["identity_sha256"]
            ):
                raise ValueError(f"Fixture identity mismatch in {path}")
            config = {
                k: v
                for k, v in fixture.items()
                if k not in {"board", "seat", "layout", "episode_seed"}
            }
            if settings is not None and settings != config:
                raise ValueError(f"Mixed policy configurations for {arm}: {path}")
            settings = config
            status = data["status"]
            if status == "playing":
                pending.append([board, seat, status])
                continue
            r = data["result"]
            if any(r.get(k) != v for k, v in fixture.items()):
                raise ValueError(f"Result and fixture differ in {path}")
            winner = r["winner"]
            truncated = bool(r["truncated"])
            if (
                status != ("truncated" if truncated else "complete")
                or (winner is None) != truncated
                or (
                    winner is not None
                    and (type(winner) is not int or winner not in range(4))
                )
                or r["won"] != (winner == seat)
                or not r["opening_sha256"]
            ):
                raise ValueError(f"Invalid terminal or opening receipt in {path}")
            decisions = data["decisions"]
            if len(decisions) != r["decisions"]:
                raise ValueError(f"Decision count mismatch in {path}")
            overrides, changes = 0, 0
            for d in decisions:
                changed = d.get("proposal", d["default"]) != d["default"]
                override = d["choice"] != d["default"]
                overrides += int(override)
                changes += int(changed)
                stats = role_stats[d["role"]]
                stats.update(
                    decisions=1, proposed_changes=int(changed), overrides=int(override)
                )
                if "p_take" in d:
                    stats.update(
                        gated=1, gate_take=int(d["p_take"] > fixture["gate_threshold"])
                    )
            if overrides != r["overrides"] or changes != r["proposed_changes"]:
                raise ValueError(f"Override/proposal count mismatch in {path}")
            counts.update(
                wins=int(r["won"]),
                terminal=int(not truncated),
                truncated=int(truncated),
                decisions=len(decisions),
                proposed_changes=changes,
                overrides=overrides,
                search_endings=r["search_endings"],
                focal_points=r["points"][seat],
            )
            records[board, seat] = r
    gate_total = sum(s["gated"] for s in role_stats.values())
    take_total = sum(s["gate_take"] for s in role_stats.values())
    scheduled = 4 * len(layouts)
    observed = len(records)
    info = dict(
        scheduled=scheduled,
        observed=observed,
        missing=sum(x[2] == "missing" for x in pending),
        in_progress=sum(x[2] == "playing" for x in pending),
        terminal=counts["terminal"],
        truncated=counts["truncated"],
        wins=counts["wins"],
        terminal_win_rate=counts["wins"] / counts["terminal"]
        if counts["terminal"]
        else None,
        wins_per_scheduled=counts["wins"] / scheduled,
        decisions=counts["decisions"],
        proposed_changes=counts["proposed_changes"],
        overrides=counts["overrides"],
        override_fraction=counts["overrides"] / counts["decisions"]
        if counts["decisions"]
        else None,
        gate_decisions=gate_total,
        gate_take=take_total,
        gate_take_fraction=take_total / gate_total if gate_total else None,
        search_endings=counts["search_endings"],
        mean_points=counts["focal_points"] / observed if observed else None,
        by_role={k: dict(v) for k, v in sorted(role_stats.items())},
        pending=pending,
        config=settings,
    )
    return records, info


def _interval(board_deltas, draws, seed):
    if len(board_deltas) < 2:
        return None
    rng = np.random.default_rng(seed)
    sample = np.asarray(board_deltas)
    means = []
    for start in range(0, draws, 128):
        block = rng.choice(sample, (min(128, draws - start), len(sample)), replace=True)
        means.append(block.mean(axis=1))
    return np.quantile(np.concatenate(means), [0.025, 0.975]).tolist()


def _paired(reference, challenger, layouts, draws, seed):
    total = len(layouts) * 4
    deltas, gains, losses, unknown_c, unknown_r = [], 0, 0, 0, 0
    for fixture in reference.keys() & challenger.keys():
        a, b = reference[fixture], challenger[fixture]
        for field in ("layout", "seat", "episode_seed", "opening_sha256"):
            if a[field] != b[field]:
                raise ValueError(f"Unmatched {field} for fixture {fixture}")
    for board in sorted(layouts):
        seats = [(board, seat) for seat in range(4)]
        if not all(k in reference and k in challenger for k in seats):
            continue
        vs = [int(challenger[k]["won"]) - int(reference[k]["won"]) for k in seats]
        gains += vs.count(1)
        losses += vs.count(-1)
        unknown_c += sum(challenger[k]["truncated"] for k in seats)
        unknown_r += sum(reference[k]["truncated"] for k in seats)
        deltas.append(sum(vs) / 4)
    n = len(deltas) * 4
    gap = (gains - losses) / n if n else None
    return dict(
        scheduled=total,
        paired_completed_board_blocks=len(deltas),
        paired_seats_in_blocks=n,
        full_panel=(n == total),
        gained=gains,
        lost=losses,
        recorded_win_rate_difference=gap,
        full_panel_ci95=_interval(deltas, draws, seed) if n == total else None,
        truncated_outcome_bounds=(
            [max(-1.0, gap - unknown_r / n), min(1.0, gap + unknown_c / n)]
            if n
            else None
        ),
    )


def summarize(games, registry, split, arms, reference="ppo", *, draws=10000, seed=245):
    """One independently sampled layout per bootstrap cluster, with all four seats together."""
    if draws < 1 or not arms or len(arms) != len(set(arms)) or reference not in arms:
        raise ValueError(
            "Specify unique arms including the reference and positive bootstrap draws"
        )
    registry = read(registry) if isinstance(registry, (str, Path)) else registry
    split_name = registry["splits"][split]
    layouts = {int(k): v for k, v in registry["layouts"][split].items()}
    other = {
        fp
        for key, boards in registry["layouts"].items()
        if key != split
        for fp in boards.values()
    }
    if (
        not layouts
        or len(set(layouts.values())) != len(layouts)
        or set(layouts.values()) & other
    ):
        raise ValueError("Registry has empty or overlapping evaluation layouts")
    games = Path(games)
    if (games / "games").is_dir():
        games = games / "games"
    rows, stats = {}, {}
    for arm in arms:
        rows[arm], stats[arm] = _arm(games, split_name, layouts, arm)
    paired = {
        arm: _paired(rows[reference], rows[arm], layouts, draws, seed)
        for arm in arms
        if arm != reference
    }
    return dict(
        split=split_name,
        registry_section=split,
        layouts=len(layouts),
        seat_indexing="zero-based",
        reference=reference,
        arms=stats,
        paired=paired,
        bootstrap=dict(draws=draws, seed=seed, cluster="layout"),
        estimand="Challenger minus reference recorded focal wins. A truncation records zero wins. "
        "Bounds allow each truncated outcome to be a win or loss. "
        "Paired point estimates cover complete four-seat board blocks. "
        "The interval requires all scheduled games to finish and at least two layouts.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=Path, required=True)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--split", default="final")
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--reference", default="ppo")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = summarize(
        args.games,
        args.registry,
        args.split,
        args.arms,
        args.reference,
        draws=args.draws,
    )
    if args.out:
        atomic(args.out, report)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
