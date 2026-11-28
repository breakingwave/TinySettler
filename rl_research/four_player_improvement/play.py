"""Resumable matched full-game evaluation of focal four-player controllers."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

from rl_research.four_player import llm_panel as panel
from rl_research.procedural.protocol import atomic, digest, read, writer
from . import roots

ARMS = ("native_ppo", "ppo", "keep", "parent", "standalone", "hybrid",
        "search", "candidate_search", "verified_hybrid")
SEARCH_ARMS = {"search", "candidate_search", "verified_hybrid"}
GATED_ARMS = {"hybrid", "verified_hybrid"}


def _output(callback, *args):
    """A controller may attach a JSON receipt, e.g. model digest, tokens and tool calls."""
    value = callback(*args)
    if isinstance(value, tuple):
        value, receipt = value
    else:
        receipt = {}
    return value, receipt


def _choose(match, menu, arm, *, proposer, gate, standalone, dense, worlds,
            limit, namespace, gate_threshold):
    default = roots.ppo_action(match, menu)
    record = {"default": default, "choice": default}
    if arm in {"native_ppo", "ppo"}:
        return record
    if arm in {"parent", "standalone"}:
        record["choice"], record["model"] = _output(standalone, match, menu)
        return record

    proposal = None
    if proposer is not None and arm != "search":
        proposal, record["proposer"] = _output(proposer, match, menu)
        menu = match.menu()
        # resolve_action checks and registers exact offer/counter terms at this root.
        roots.resolve_action(match, menu, proposal)
        record["proposal"] = proposal

    if arm in GATED_ARMS and proposal != default:
        probability, record["gate"] = _output(gate, match, match.menu(), default, proposal)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Gate TAKE probability must be finite and within [0, 1]")
        record["p_take"] = float(probability)
        if probability > gate_threshold:
            record["choice"] = proposal

    if arm in SEARCH_ARMS:
        menu = match.menu()
        options = roots.candidates(match, menu, dense=dense,
                                   extra=(proposal,) if proposal is not None else (),
                                   limit=limit)
        if not options or options[0] != default:
            raise ValueError("Search must include the PPO default first for tie breaking")
        if proposal is not None and proposal not in options:
            raise ValueError("Search dropped the supplied proposal")
        winners = roots.score_actions(match, menu, options, worlds=worlds, namespace=namespace)
        counts = [winners[roots.action_key(a)].count(match.seat) for a in options]
        record["search"] = {"candidates": options, "wins": counts, "worlds": worlds}
        best = options[max(range(len(options)), key=counts.__getitem__)]
        if arm == "verified_hybrid":
            if counts[options.index(record["choice"])] <= counts[0]:
                record["choice"] = default
        else:
            record["choice"] = best
    return record


def _pure_move(row):
    return {k: v for k, v in row.items() if k != "source"}


def play_fixture(split, board, seat, arm, *, proposer=None, gate=None, standalone=None,
                 dense=None, worlds=16, limit=4, namespace="eval-search",
                 gate_threshold=0.5, out=None, identity=None, layout=None):
    """Run one fixture. seat and winner are zero-based. out is the panel directory.

    Model callbacks return a canonical action or a TAKE probability, optionally paired
    with a JSON receipt. Supply a stable model/config identity when writing their output.
    KEEP can optionally execute a proposer for an actual all-rejected parity check.
    """
    if arm not in ARMS or not 0 <= seat < 4:
        raise ValueError("Unknown arm or invalid zero-based seat")
    if (worlds < 1 or limit < 2 or not 0 <= gate_threshold <= 1 or not namespace):
        raise ValueError("Invalid search budget, seed namespace, or gate threshold")
    if arm in GATED_ARMS and (proposer is None or gate is None):
        raise ValueError("The hybrid requires an explicit proposer and gate")
    if arm == "candidate_search" and proposer is None:
        raise ValueError("Candidate-matched search requires the same proposer as the hybrid")
    if arm in {"parent", "standalone"} and standalone is None:
        raise ValueError("The language model actor needs an action decoder")
    if out is not None and identity is None and any(
        c is not None for c in (proposer, gate, standalone, dense)
    ):
        raise ValueError("Persisted learned policies and dense shortlists require a model identity")

    match = roots.make_match(split, board, seat, native_ppo=arm == "native_ppo")
    if layout is not None and match.fingerprint != layout:
        raise ValueError("The board differs from the fixture manifest")
    fixture = dict(protocol="four-player-improvement-eval-v1", split=split, board=board,
                   seat=seat, arm=arm, layout=match.fingerprint, episode_seed=match.episode,
                   worlds=worlds, limit=limit, namespace=namespace, gate_threshold=gate_threshold,
                   identity=identity)
    key = digest(fixture)
    with ExitStack() as stack:
        path = None
        decisions = []
        if out is not None:
            folder = Path(out) / arm / digest(split)[:12]
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"board-{board}-seat-{seat + 1}.json"
            stack.enter_context(writer(path.with_suffix(".lock")))
            if path.exists():
                saved = read(path)
                if saved["identity_sha256"] != key or saved["fixture"] != fixture:
                    raise ValueError(f"Existing fixture has a different configuration: {path}")
                if saved["status"] in {"complete", "truncated"}:
                    return saved["result"]
                decisions = saved["decisions"]

        replayed = 0
        while not match.finished():
            menu = match.menu()
            source = panel.source_for(match, "qwen", menu)
            if source != "qwen":
                action = int(menu[0]) if source == "forced" else panel.automatic(match, menu)
                match.play(action, source, menu)
                continue

            location = {"event": len(match.history), "turn": int(match.state["turns"]),
                        "role": match.table.window.role if match.table.window else "board",
                        "prompt_sha256": panel.digest(match.prompt(menu))}
            if replayed < len(decisions):
                rec = decisions[replayed]
                if any(rec[k] != v for k, v in location.items()):
                    raise ValueError("Saved focal decision disagrees with the replayed public state")
            else:
                choice = _choose(match, menu, arm, proposer=proposer, gate=gate,
                                 standalone=standalone, dense=dense, worlds=worlds, limit=limit,
                                 namespace=namespace, gate_threshold=gate_threshold)
                rec = dict(location, **choice)
                decisions.append(rec)
            menu = match.menu()
            selected = roots.resolve_action(match, menu, rec["choice"])
            match.play(menu[selected], arm, menu)
            if path is not None and "move" not in rec:
                rec["move"] = _pure_move(match.history[-1])
                atomic(path, dict(identity_sha256=key, fixture=fixture, status="playing",
                                  decisions=decisions))
            elif "move" in rec and _pure_move(match.history[-1]) != rec["move"]:
                raise ValueError("Saved focal move differs after replay")
            replayed += 1
        if replayed != len(decisions):
            raise ValueError("Saved focal decisions past the terminal state")

        winner = match.table.winner()
        moves = [_pure_move(row) for row in match.history]
        result = dict(fixture, won=winner == seat, winner=winner if winner >= 0 else None,
                      truncated=winner < 0, turns=int(match.state["turns"]),
                      points=(match.state["vp"] + match.state["dev"][:, 4]).tolist(),
                      decisions=len(decisions), overrides=sum(r["choice"] != r["default"]
                                                             for r in decisions),
                      proposed_changes=sum(r.get("proposal", r["default"]) != r["default"]
                                           for r in decisions),
                      search_endings=sum(r["search"]["worlds"] * len(r["search"]["candidates"])
                                         for r in decisions if "search" in r),
                      opening_sha256=digest(moves[:16]), trajectory_sha256=digest(moves))
        if path is not None:
            atomic(path, dict(identity_sha256=key, fixture=fixture,
                              status="truncated" if result["truncated"] else "complete",
                              decisions=decisions, result=result))
        return result


def run_shard(fixtures, arm, *, shard_index=0, shard_count=1, **kwargs):
    """Stable interleaving across workers; completed fixtures are reused after a restart."""
    if not 0 <= shard_index < shard_count:
        raise ValueError("Shard index must be zero-based and smaller than shard count")
    seen = set()
    results = []
    for i, f in enumerate(fixtures):
        key = f["split"], f["board"], f["seat"]
        if key in seen:
            raise ValueError(f"Duplicate fixture {key}")
        seen.add(key)
        if i % shard_count == shard_index:
            results.append(play_fixture(*key, arm, layout=f.get("layout"), **kwargs))
    return results


def smoke(split="four-player-improvement-smoke-control-v1", board=0, seat=0, out=None):
    """Compare matched PPO against a gate that actually sees and rejects alternatives."""
    def alternate(match, menu):
        default = roots.ppo_action(match, menu)
        for slot in range(len(menu)):
            action = roots.action_for(match, menu, slot)
            if action != default:
                return action
        return default

    kwargs = dict(split=split, board=board, seat=seat, out=out)
    default = play_fixture(**kwargs, arm="ppo")
    rejected = play_fixture(**kwargs, arm="hybrid", proposer=alternate, gate=lambda *_: 0.0,
                            identity="smoke-first-alternate-always-keep-v1")
    if not (default["trajectory_sha256"] == rejected["trajectory_sha256"]
            and not default["truncated"] and rejected["proposed_changes"] > 0
            and rejected["overrides"] == 0):
        raise AssertionError("Always KEEP diverged from its matched PPO control")
    return {"layout": default["layout"], "episode_seed": default["episode_seed"],
            "winner": default["winner"], "turns": default["turns"], "decisions": default["decisions"],
            "rejected_changes": rejected["proposed_changes"],
            "trajectory_sha256": default["trajectory_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("smoke", "native_ppo", "ppo", "keep", "search"))
    parser.add_argument("--split", default="four-player-improvement-smoke-control-v1")
    parser.add_argument("--board", type=int, default=0)
    parser.add_argument("--seat", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--fixtures", type=Path, help="JSON list of {split, board, seat, layout?}")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if args.arm == "smoke":
        value = smoke(args.split, args.board, args.seat, args.out)
    else:
        fixtures = read(args.fixtures) if args.fixtures else [
            dict(split=args.split, board=args.board, seat=args.seat)]
        value = run_shard(fixtures, args.arm, shard_count=args.shard_count,
                          shard_index=args.shard_index, out=args.out, worlds=args.worlds)
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
