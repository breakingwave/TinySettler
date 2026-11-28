"""Local simulator workers for one collection or evaluation stage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from rl_research.procedural.protocol import read, sha

from . import collect, play, roots
from .serving import ModelClient, PARENT_SHA


def jobs(config, registry):
    part = config["split"]
    split = registry["splits"][part]
    layouts = registry["layouts"][part]
    selected = sorted(map(int, layouts))
    requested_seats = config.get("seats")
    if requested_seats is not None and (
        not requested_seats or len(set(requested_seats)) != len(requested_seats)
        or any(type(seat) is not int or seat not in range(4) for seat in requested_seats)
    ):
        raise ValueError("seats must be distinct, zero-based player indices")
    for board in selected:
        seats = requested_seats
        if seats is None:
            seats = range(4) if config["stage"] == "evaluate" else [(board - 1) % 4]
        for seat in seats:
            yield dict(split=split, board=board, seat=seat, layout=layouts[str(board)])


def perform(job):
    config, registry, fixture, spool = job
    root = Path(config["out"])
    source = ModelClient(spool, config.get("learner_sha", PARENT_SHA))
    dense = roots.DENSE_CHECKPOINT if config.get("dense", True) else None
    if config["stage"] == "collect":
        if config["split"] not in {"train", "dev"}:
            raise ValueError("Use train/dev layouts for collection and final layouts for gameplay")
        options = {k: config[k] for k in (
            "max_roots", "proposals", "screen_worlds", "confirm_worlds", "learner_probability",
            "audit", "min_gain", "alpha"
        ) if k in config}
        collect.collect_shard(root, config["split"], fixture["board"], fixture["seat"],
                              namespace=registry["namespace"], registry=registry,
                              propose=source.proposal, proposer_id=source.digest, dense=dense, **options)
        return {"board": fixture["board"], "seat": fixture["seat"], "collected": True}

    arm = config["arm"]
    proposer = source.for_game if arm in {"hybrid", "candidate_search", "verified_hybrid"} else None
    trained = ModelClient(spool, config["trained_sha"]) if arm in {"standalone", *play.GATED_ARMS} else None
    actor = source.for_game if arm == "parent" else trained.for_game if arm == "standalone" else None
    options = {k: config[k] for k in ("worlds", "limit", "gate_threshold", "namespace") if k in config}
    identity = {"proposer": source.digest if proposer or arm == "parent" else None, "trained": trained.digest if trained else None,
                "dense_sha256": sha(dense) if dense and arm in play.SEARCH_ARMS else None}
    result = play.play_fixture(**fixture, arm=arm, proposer=proposer,
                               gate=trained.gate if arm in play.GATED_ARMS else None,
                               standalone=actor,
                               dense=dense if arm in play.SEARCH_ARMS else None, out=root / "games",
                               identity=identity, **options)
    return {k: result[k] for k in ("layout", "seat", "winner", "truncated", "overrides")}


def validate(config):
    stage = config["stage"]
    common = {"stage", "registry", "out", "split", "seats", "dense"}
    if stage == "collect":
        allowed = common | {"max_roots", "proposals", "screen_worlds", "confirm_worlds", "learner_probability",
                            "learner_run", "learner_sha", "audit", "min_gain", "alpha"}
        if bool(config.get("learner_run")) != bool(config.get("learner_sha")):
            raise ValueError("An updated collection policy requires learner_run and learner_sha together")
    elif stage == "evaluate":
        allowed = common | {"arm", "worlds", "limit", "gate_threshold", "namespace", "trained_sha", "trained_run"}
        if config["arm"] not in play.ARMS:
            raise ValueError("Unknown gameplay policy")
        if config["arm"] in {"standalone", *play.GATED_ARMS}:
            if not config.get("trained_sha") or not config.get("trained_run"):
                raise ValueError("Learned policies require trained_run and trained_sha")
    else:
        raise ValueError("stage must be collect or evaluate")
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    if not all(config.get(k) for k in ("registry", "out", "split")):
        raise ValueError("registry, out and split are required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("spool", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    config = read(args.config)
    validate(config)
    if args.workers < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Invalid worker count or shard partition")
    registry = collect.read_registry(config["registry"])
    tasks = [(config, registry, fixture, args.spool) for index, fixture in enumerate(jobs(config, registry))
             if index % args.shard_count == args.shard_index]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(perform, tasks):
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
