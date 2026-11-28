"""Native integration smoke for simulator labels, full-game controllers and archived Qwen replay."""

import argparse
from pathlib import Path

from rl_research.four_player import llm_panel
from rl_research.procedural.protocol import atomic, digest, read, sha
from . import roots

OUT = llm_panel.RESULTS / "four-player-improvement-smoke-20261127/native"
NAMESPACE = "four-player-improvement-native-smoke-v1"


def alternate(match, menu, seed=0):
    """A reproducible legal counterproposal for wiring tests; no LLM inference."""
    default = roots.ppo_action(match, menu)
    options = [roots.action_for(match, menu, i) for i in range(len(menu))]
    alternatives = [action for action in options if action != default]
    return alternatives[seed % len(alternatives)] if alternatives else default


def archived():
    """Replay an actual SFT257 game; force and score three recorded disagreements."""
    manifest = read(roots.MANIFEST)
    path = roots.MANIFEST.parent / "qwen/board-1-seat-4.json"
    game = read(path)
    result = game["result"]
    match = roots.make_match(manifest["split"], result["board"], result["seat"] - 1)
    if (match.fingerprint, match.episode) != (result["board_sha256"], result["episode_seed"]):
        raise AssertionError("Archived fixture differs")
    checks = {}

    def check(current, menu, move):
        role = current.table.window.role if current.table.window else "board"
        if role in checks or role not in {"reply", "board", "confirm"}:
            return
        if move["action"] == "trade":
            proposal = dict(kind="trade", action=move["kind"], delta=move["terms"], partner=move["partner"])
        else:
            proposal = dict(kind="board", id=int(move["action"]))
        default = roots.ppo_action(current, menu)
        if proposal == default:
            return
        before = current.prompt(menu)
        phases = {}
        for name, worlds in [("screen", 16), ("confirm", 64)]:
            winners = roots.score_actions(current, menu, [default, proposal], worlds=worlds,
                                          namespace=f"{NAMESPACE}-archive-{name}")
            if any(len(values) != worlds or set(values) - {0, 1, 2, 3} for values in winners.values()):
                raise AssertionError("Unresolved native rollout")
            phases[name] = dict(worlds_per_action=worlds, winners_sha256=digest(winners),
                                ppo_wins=winners[roots.action_key(default)].count(current.seat),
                                qwen_wins=winners[roots.action_key(proposal)].count(current.seat))
        if before != current.prompt(current.menu()):
            raise AssertionError("Scoring modified the live position")
        checks[role] = dict(event=len(current.history), default=default, proposal=proposal, phases=phases)

    llm_panel.replay(match, "qwen", game["moves"], on_decision=check)
    if not match.finished() or match.table.winner() + 1 != result["winner"]:
        raise AssertionError("Full archived terminal replay mismatch")
    if set(checks) != {"board", "reply", "confirm"}:
        raise AssertionError(f"Incomplete archived decision coverage: {sorted(checks)}")
    return dict(source=str(path.relative_to(llm_panel.RESULTS)), fixture_sha256=sha(path),
                adapter_sha256=manifest["llms"]["qwen"]["adapter_sha256"], events=len(match.history),
                winner_seat_one_based=result["winner"], layout=match.fingerprint, decisions=checks,
                use="Score-only diagnostic on historical holdout. Excluded from training and validation.")


def gameplay():
    from . import play

    common = dict(split=f"{NAMESPACE}-game", board=1, seat=0)
    rows = {arm: play.play_fixture(**common, arm=arm, **kwargs) for arm, kwargs in [
        ("ppo", {}),
        ("keep", {"proposer": alternate}),
        ("hybrid", {"proposer": alternate, "gate": lambda *_: 1.0}),
        ("standalone", {"standalone": alternate}),
    ]}
    if any(r["truncated"] for r in rows.values()) or len({r["opening_sha256"] for r in rows.values()}) != 1:
        raise AssertionError("Different openings or incomplete policy fixture")
    if (rows["keep"]["trajectory_sha256"] != rows["ppo"]["trajectory_sha256"]
            or rows["standalone"]["trajectory_sha256"] != rows["hybrid"]["trajectory_sha256"]
            or rows["hybrid"]["overrides"] < 1 or rows["keep"]["overrides"] != 0):
        raise AssertionError("Controller trajectories failed KEEP or TAKE replay parity")
    return dict(proposer="fixed legal alternate", gate="always TAKE for hybrid", games=rows)


def training_data(out):
    from . import collect

    reg = collect.make_registry(NAMESPACE, 3, 3, 1)
    atomic(out / "registry.json", reg)
    blocked = reg["layouts"]["train"]["1"]
    try:
        collect.collect_board("train", 1, 0, namespace=NAMESPACE,
                              propose=alternate, excluded={blocked})
    except ValueError as error:
        if "overlapping board layout" not in str(error):
            raise
    else:
        raise AssertionError("Collector accepted an explicitly excluded layout")
    # Discovery uses 16 common worlds per action. Verification fixes the selected
    # comparison before another 64 worlds. Standard production acceptance thresholds
    # apply to the small collection too.
    counts = {}
    for split in ("train", "dev"):
        counts[split] = {"hybrid": 0, "standalone": 0, "gate_take": 0, "gate_reliable_keep": 0, "boards": 0,
                         "screen_endings": 0, "confirmation_endings": 0, "roots": 0,
                         "fixtures": 0}
        seen_layouts = set()
        # Stop once this wiring fixture exercises verified TAKE, KEEP and preference rows.
        fixtures = ((board, (board - 1 + rotation) % 4)
                    for rotation in range(4) for board in range(1, 4))
        for board, seat in fixtures:
            kwargs = dict(registry=reg, proposer_id="native-menu-alternate-v1", propose=alternate,
                          max_roots=8, proposals=2, screen_worlds=16, confirm_worlds=64,
                          learner_probability=0.15, alpha=0.1, min_gain=0.02, audit=True)
            shard = collect.collect_shard(out, split, board, seat, **kwargs)
            def never(*args):
                raise AssertionError("Collector regenerated a finished shard")
            if collect.collect_shard(out, split, board, seat, **dict(kwargs, propose=never)) != shard:
                raise AssertionError("Resumed shard differs")
            for arm in ("hybrid", "standalone"):
                counts[split][arm] += len(shard[arm])
            counts[split]["gate_take"] += sum(row["take"] for row in shard["hybrid"])
            counts[split]["gate_reliable_keep"] += sum(
                row["reliable"] and not row["take"] for row in shard["hybrid"])
            counts[split]["screen_endings"] += sum(len(v) for r in shard["audit"] for v in r["screen"].values())
            counts[split]["confirmation_endings"] += sum(len(v) for r in shard["audit"] for v in r["confirm"].values())
            counts[split]["roots"] += shard["counters"]["roots"]
            seen_layouts.add(shard["layout"])
            counts[split]["boards"] = len(seen_layouts)
            counts[split]["fixtures"] += 1
            if all(counts[split][key] for key in ("standalone", "gate_take", "gate_reliable_keep")):
                break
    merged = collect.merge_shards(out)
    if any(not all(data[key] for key in ("standalone", "gate_take", "gate_reliable_keep"))
           for data in counts.values()):
        raise RuntimeError(f"Incomplete verified rows: {counts}")
    return dict(proposer="seeded legal alternative, no model inference", screen_worlds=16,
                confirm_worlds=64, alpha=0.1, min_gain=0.02, counts=counts, merged=merged,
                excluded_layout_rejected=True, finished_shards_reused=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--stage", choices=("all", "archive", "games", "data"), default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stages = {"archive": archived, "games": gameplay, "data": lambda: training_data(args.out / "rows")}
    for stage, run in stages.items():
        if args.stage not in ("all", stage):
            continue
        print(f"Starting {stage}", flush=True)
        report = run()
        atomic(args.out / f"{stage}.json", report)
        print(f"Passed {stage}", flush=True)


if __name__ == "__main__":
    main()
