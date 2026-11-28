"""Collect paired terminal-outcome training labels for four-player Qwen."""
import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
from collections import Counter
from pathlib import Path

from rl_research.procedural.protocol import atomic, read, writer

SPLITS = ("train", "dev", "final")
RESULTS = Path(__file__).resolve().parents[1] / "results"
FORMAT = "four-player-paired-labels-v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _split(name):
    name = {"validation": "dev", "val": "dev"}.get(name, name)
    if name not in SPLITS:
        raise ValueError(f"Unknown split {name!r}")
    return name


def make_registry(namespace, train_boards, dev_boards, final_boards, *, results=None):
    """Audit all planned board IDs upfront. Workers only need the resulting small registry."""
    from rl_research.four_player import game

    results = Path(results or RESULTS)
    counts = dict(zip(SPLITS, (train_boards, dev_boards, final_boards), strict=True))
    if not namespace or any(n < 0 for n in counts.values()):
        raise ValueError("Supply a namespace and nonnegative board counts")
    pooled_csv = results / "qwen4p-kimi-pooling-audit-20261127/train-test-50-boards.csv"
    with pooled_csv.open() as f:
        pooled = list(csv.DictReader(f))
    partitions = {k: {r["layout_sha256"] for r in pooled if r["subset"] == k} for k in ("train", "test")}
    if (len(partitions["train"]), len(partitions["test"])) != (129, 50) or partitions["train"] & partitions["test"]:
        raise ValueError("Unexpected 257-game SFT split")
    historical = set.union(*partitions.values())
    old = read(results / "qwen4p-trl-8h-v1/prepared-balanced.json")
    historical.update(b["layout"] for group in old.values() if isinstance(group, list) for b in group if "layout" in b)
    for path in sorted(results.glob("*/manifest.json")):
        manifest = read(path)
        if isinstance(manifest, dict):
            boards = manifest.get("boards", [])
            if isinstance(boards, list):
                historical.update(b["sha256"] for b in boards if isinstance(b, dict) and "sha256" in b)
    for file in ("four-player-grpo-opponent-arm1-20261127/panels.json", "four-player-dense-20261126/boards.json"):
        boards = read(results / file)
        historical.update(boards if isinstance(boards, list) else (fp for group in boards.values() for fp in group))
    layouts = {s: {} for s in counts}
    splits = {s: f"{namespace}-{s}" for s in counts}
    seen = set()
    dbpath = results / "four-player-mac-20261123/boards.sqlite"
    db = sqlite3.connect(dbpath.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for s, count in counts.items():
            for board in range(1, count + 1):
                initial, _ = game.fresh(splits[s], board, 0)
                fp = game.l.core.fingerprint(initial.state.board.map)
                if fp in seen or fp in historical or db.execute("select 1 from boards where fp=? limit 1", (fp,)).fetchone():
                    raise ValueError(f"Layout overlap at {s}/{board}: {fp}")
                layouts[s][str(board)] = fp
                seen.add(fp)
    finally:
        db.close()
    payload = dict(format=FORMAT, namespace=namespace, splits=splits, layouts=layouts,
                   historic_layouts=len(historical), pooled_sft_train=129, pooled_sft_test=50,
                   ppo_registry_checked=True)
    return dict(payload, sha256=_digest(payload))


def read_registry(registry):
    reg = read(registry) if not isinstance(registry, dict) else registry
    if reg.get("format") != FORMAT or reg.get("sha256") != _digest({k: v for k, v in reg.items() if k != "sha256"}):
        raise ValueError("Invalid or changed layout registry")
    return reg


def paired_stats(a, b, seat):
    """Exact one-sided paired sign test on discordant win/loss outcomes."""
    if len(a) != len(b) or not a or any(w not in range(4) for w in (*a, *b)):
        raise ValueError("Paired scores require equal, nonempty sets of terminal four-seat winners")
    gains = sum(x == seat and y != seat for x, y in zip(a, b, strict=True))
    losses = sum(x != seat and y == seat for x, y in zip(a, b, strict=True))
    n = gains + losses
    p = sum(math.comb(n, k) for k in range(gains, n + 1)) / (1 << n)
    return dict(gain=(gains - losses) / len(a), wins_gained=gains, wins_lost=losses, worlds=len(a), p=p)


def _verified(screen, confirm, a, b, seat, alpha, min_gain):
    s = paired_stats(screen[a], screen[b], seat)
    c = paired_stats(confirm[a], confirm[b], seat)
    return s["gain"] > 0 and c["gain"] > 0 and c["gain"] >= min_gain and c["p"] <= alpha


def labels(root, messages, tools, actions, learner_keys, screen, confirm, *, alpha, min_gain, histories=None):
    """One gate row per distinct learner alternative, at most one preference per decision."""
    from .roots import action_key

    moves = {action_key(a): a for a in actions}
    keys = list(moves)
    default = keys[0]
    seat = root["seat"]
    ranking = sorted(keys, key=lambda k: -screen[k].count(seat))
    base = dict(split=root["partition"], layout=root["layout"], root_id=root["root_id"],
                seat=seat, phase=root["phase"], role=root["role"], messages=messages, tools=tools,
                default=moves[default])
    hybrid, standalone = [], []
    for k in learner_keys:
        if k == default:
            continue
        take = _verified(screen, confirm, k, default, seat, alpha, min_gain)
        stats = paired_stats(confirm[k], confirm[default], seat)
        row = dict(base, id=root["root_id"] + "-gate-" + _digest(k)[:16], proposal=moves[k],
                   target=moves[k if take else default], take=take, gain=stats["gain"],
                   paired=stats, reliable=take or _verified(screen, confirm, default, k, seat, alpha, min_gain))
        hybrid.append(row)
    if len(ranking) >= 2:
        first, second = ranking[:2]
        if all(_verified(screen, confirm, first, other, seat, alpha, min_gain)
               for other in {second, default} - {first}):
            stats = paired_stats(confirm[first], confirm[second], seat)
            standalone.append(dict(base, id=root["root_id"] + "-action", messages=(histories or {}).get(first, messages),
                                   target=moves[first], rejected=moves[second], gain=stats["gain"],
                                   take=first != default, reliable=True, paired=stats))
    return hybrid, standalone


def mock_propose(match, menu, seed):
    """Deterministic non-LLM proposal used only for explicitly marked integration checks."""
    from . import roots

    default = roots.action_key(roots.ppo_action(match, menu))
    alternatives = [a for i in range(len(menu)) if roots.action_key(a := roots.action_for(match, menu, i)) != default]
    return alternatives[seed % len(alternatives)] if alternatives else roots.ppo_action(match, menu)


def _proposal(result):
    if isinstance(result, dict) and "move" in result:
        return result["move"], result.get("messages")
    return result, None


def collect_board(split, board, seat, *, namespace, propose, max_roots=8, proposals=2,
                  screen_worlds=16, confirm_worlds=64, learner_probability=.5, dense=None,
                  excluded=(), audit=False, alpha=.1, min_gain=.02, expected_layout=None):
    from rl_research.four_player import trade_game as game
    from . import roots
    from .serving import public_input

    split = _split(split)
    if (not callable(propose) or min(max_roots, proposals, screen_worlds, confirm_worlds) < 1
            or seat not in range(4) or not 0 <= learner_probability <= 1
            or not 0 < alpha < 1 or not 0 <= min_gain <= 1):
        raise ValueError("Invalid collection settings")
    native_split = f"{namespace}-{split}"
    initial = roots.make_match(native_split, board, seat)
    layout = initial.fingerprint
    if layout in excluded or (expected_layout is not None and layout != expected_layout):
        raise ValueError("Unexpected or overlapping board layout")

    def rollin(m, menu):
        raw, _ = _proposal(propose(m, menu, game.seed(namespace, "roll-in", layout, seat, len(m.history))))
        return raw

    saved = roots.collect_roots(native_split, board, seat, learner=rollin,
                                max_roots=max_roots, learner_probability=learner_probability)
    hybrid, standalone, details = [], [], []
    counters = Counter(roots=len(saved), proposals=0, equal_default=0)
    for root in saved:
        root = dict(root, partition=split)
        if root["layout"] != layout:
            raise ValueError("Replayed root changed layout")
        match, menu = roots.restore_root(root)
        messages, tools = public_input(match, menu)
        base_candidates = roots.candidates(match, menu, dense=dense)
        default = roots.action_key(base_candidates[0])
        unique = {roots.action_key(a): a for a in base_candidates}
        learner_keys, histories = [], {}
        for j in range(proposals):
            # Tool-driven direct offers can extend a menu while decoding. Isolate each draw.
            sampled_match, sampled_menu = roots.restore_root(root)
            seed = game.seed(namespace, root["root_id"], "proposal", j)
            action, history = _proposal(propose(sampled_match, sampled_menu, seed))
            idx = roots.resolve_action(sampled_match, sampled_menu, action)
            action = roots.action_for(sampled_match, sampled_menu, idx)
            k = roots.action_key(action)
            counters.update(proposals=1, equal_default=int(k == default))
            unique[k] = action
            if k not in learner_keys:
                learner_keys.append(k)
            if history:
                if (not isinstance(history, list) or history[0] != messages[0]
                        or history[-1].get("role") == "assistant"):
                    raise ValueError("Expected public root and optional tool context before final decision")
                histories[k] = history
        actions = list(unique.values())
        if len(actions) < 2:
            counters["no_choice"] += 1
            continue
        domain = f"{namespace}/{split}/{root['root_id']}"
        screen = roots.score_actions(match, menu, actions, worlds=screen_worlds, namespace=domain + "/screen")
        ranking = sorted(unique, key=lambda k: -screen[k].count(seat))
        verify_keys = list(dict.fromkeys([default, *ranking[:2], *learner_keys]))
        confirm = roots.score_actions(match, menu, [unique[k] for k in verify_keys],
                                      worlds=confirm_worlds, namespace=domain + "/confirm")
        h, s = labels(root, messages, tools, actions, learner_keys, screen, confirm,
                      alpha=alpha, min_gain=min_gain, histories=histories)
        # Native IDs in the audit are stable across replay. The LLM sees local IDs
        # and explicit payable trade terms, exactly as in the gameplay decoder.
        for row in (*h, *s):
            for field in ("default", "proposal", "target", "rejected"):
                if field in row:
                    row[field] = roots.wire_action(match, menu, row[field])
            row["root_inclusion_probability"] = root["root_inclusion_probability"]
            row["eligible_roots_in_game"] = root["eligible_roots_in_game"]
        hybrid.extend(h)
        standalone.extend(s)
        counters.update(distinct_qwen=len(set(learner_keys) - {default}), screened=len(actions),
                        verified=len(verify_keys), overrides=sum(x["take"] for x in h))
        if audit:
            details.append(dict(root=root, candidates=actions, qwen=learner_keys, screen=screen, confirm=confirm))
    return dict(format=FORMAT, split=split, board=board, seat=seat, layout=layout,
                hybrid=hybrid, standalone=standalone, audit=details, counters=dict(counters))


def collect_shard(out, split, board, seat, *, registry, proposer_id, propose, namespace=None,
                  max_roots=8, proposals=2, screen_worlds=16, confirm_worlds=64,
                  learner_probability=.5, dense=None, audit=False, alpha=.1, min_gain=.02):
    """Lock and atomically commit one board-seat fixture. Resume finished fixtures."""
    reg = read_registry(registry)
    split = _split(split)
    if namespace is not None and namespace != reg["namespace"]:
        raise ValueError("Namespace differs from registered layouts")
    if not proposer_id:
        raise ValueError("Supply the model and decoder identity")
    fp = reg["layouts"][split].get(str(board))
    if fp is None:
        raise ValueError("Unregistered board")
    options = dict(max_roots=max_roots, proposals=proposals, screen_worlds=screen_worlds,
                   confirm_worlds=confirm_worlds, learner_probability=learner_probability,
                   alpha=alpha, min_gain=min_gain, audit=audit)
    if dense is not None and not isinstance(dense, (str, Path)):
        raise ValueError("Supply the dense checkpoint path for resumable collection")
    settings = dict(options, proposer_id=proposer_id, registry_sha256=reg["sha256"],
                    dense_sha256=hashlib.sha256(Path(dense).read_bytes()).hexdigest() if dense else None)
    dest = Path(out) / "shards" / split / f"board-{board:06d}-seat-{seat}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with writer(dest.with_suffix(".lock")):
        if dest.exists():
            data = read(dest)
            if (data["settings"] != settings or data["layout"] != fp or data["seat"] != seat
                    or data.get("sha256") != _digest({k: v for k,v in data.items() if k != "sha256"})):
                raise ValueError(f"Incompatible or damaged completed shard {dest}")
            return data
        data = collect_board(split, board, seat, namespace=reg["namespace"], propose=propose,
                             dense=dense, expected_layout=fp, **options)
        data["settings"] = settings
        data["sha256"] = _digest(data)
        atomic(dest, data)
        return data


def merge_shards(out):
    """Write per-arm/split JSONL and a completion receipt from locked, immutable fixture shards."""
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory

    out = Path(out)
    paths = sorted((out / "shards").glob("*/*.json"))
    if not paths:
        raise ValueError("No committed shards to merge")
    counts = {arm: {s: 0 for s in SPLITS} for arm in ("standalone", "hybrid")}
    partitions, configs, ids, fixtures = {}, {}, set(), set()
    written = {}
    with writer(out / "merge.lock"), TemporaryDirectory(dir=out) as tmp:
        with ExitStack() as streams:
            files = {}
            for arm, group in counts.items():
                (out / arm).mkdir(exist_ok=True)
                for split in group:
                    destination = Path(arm) / f"{split}.jsonl"
                    written[destination] = Path(tmp) / f"{arm}-{split}.jsonl"
                    files[arm,split] = streams.enter_context(written[destination].open("w"))
            registry_hash = None
            for path in paths:
                shard = read(path)
                if shard.get("sha256") != _digest({k: v for k,v in shard.items() if k != "sha256"}):
                    raise ValueError(f"Damaged shard {path}")
                split, layout = shard["split"], shard["layout"]
                cfg = dict(shard["settings"])
                reg = cfg.pop("registry_sha256")
                if registry_hash is not None and reg != registry_hash:
                    raise ValueError("Mixed layout registries")
                registry_hash = reg
                cfg.pop("audit")
                if cfg != configs.setdefault(split, cfg):
                    raise ValueError(f"Mixed collection contracts in {split}")
                if split != partitions.setdefault(layout, split):
                    raise ValueError("Layout shared across splits")
                fixture = (layout, shard["seat"])
                if fixture in fixtures:
                    raise ValueError("Duplicate fixture")
                fixtures.add(fixture)
                for arm, group in counts.items():
                    for row in shard[arm]:
                        ident = (arm, row["id"])
                        if row["split"] != split or row["layout"] != layout or ident in ids:
                            raise ValueError(f"Invalid or duplicate {arm} row")
                        ids.add(ident)
                        files[arm,split].write(json.dumps(row,separators=(",",":")) + "\n")
                        group[split] += 1
        digests = {str(k): hashlib.sha256(v.read_bytes()).hexdigest() for k,v in written.items()}
        for k,v in written.items():
            os.replace(v, out / k)
        summary = dict(format=FORMAT, shards=len(paths), layouts=len(partitions), counts=counts,
                       registry_sha256=registry_hash, files=digests)
        atomic(out / "merged.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    registry = sub.add_parser("registry")
    registry.add_argument("--out", type=Path, required=True)
    registry.add_argument("--namespace", required=True)
    for s in SPLITS:
        registry.add_argument(f"--{s}-boards", type=int, required=True)
    merge = sub.add_parser("merge")
    merge.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "registry":
        data = make_registry(args.namespace, args.train_boards, args.dev_boards, args.final_boards)
        if args.out.exists() and read(args.out) != data:
            raise ValueError("Different registry already exists")
        atomic(args.out, data)
        print(json.dumps({"sha256": data["sha256"], "boards": {s: len(v) for s,v in data["layouts"].items()}}))
    else:
        print(json.dumps(merge_shards(args.out), sort_keys=True))


if __name__ == "__main__":
    main()
