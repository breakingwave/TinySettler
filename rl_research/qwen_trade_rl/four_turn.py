"""Synchronous flat GRPO on four learner turns followed by paired PPO endings."""

import copy
import gzip
import hashlib
import json
import multiprocessing
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from rl_research.procedural.protocol import digest as data_digest
from .positions import ARCHIVE, START_SHA, atomic, game, panel, read, restore, rows

EXPERIMENT = "qwen4p-grpo-four-turn-v1"
ROOTS_PER_UPDATE = 8
BRANCHES = 4
ENDINGS = 32


def select_pilot(data):
    """Lock distinct pilot boards, two roots per seat, before observing any rewards."""
    pool = rows(data, "pilot")
    result = []
    boards = set()
    for role in ("board", "trade"):
        for seat in range(4):
            choices = [
                (b, r)
                for b, r in pool
                if b["layout"] not in boards
                and b["seat"] == seat
                and (r["role"] == "board") == (role == "board")
            ]
            phase = (seat + int(role == "trade")) % 3
            selected = min(choices, key=lambda pair: abs(pair[1]["phase"] - phase))
            result.append(selected)
            boards.add(selected[0]["layout"])
    return result


def training_batches(data, plan):
    """Resolve a frozen plan exclusively against training roots, with unique boards per update."""
    if data_digest(data) != plan["prepared_digest"]:
        raise ValueError("Training positions changed after selection")
    training = {r["prompt_hash"]: (b, r) for b, r in rows(data, "train")}
    batches = [[training[h] for h in keys] for keys in plan["batches"]]
    hashes = [r["prompt_hash"] for batch in batches for _, r in batch]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Training plan repeats a root")
    excluded = {b["layout"] for part in ("dev", "pilot") for b in data[part]}
    excluded.update(b["sha256"] for b in read(ARCHIVE)["boards"])
    for batch in batches:
        boards = {b["layout"] for b, _ in batch}
        if (
            len(batch) != ROOTS_PER_UPDATE
            or len(boards) != len(batch)
            or boards & excluded
        ):
            raise ValueError("Invalid board split or duplicate board in update")
    return batches


def clone_match(root, world_seed):
    """One hidden world and chance stream per group, privately copied for every branch."""
    m = copy.copy(root)
    m.table = root.table.fork(root.seat, world_seed)
    m.board, m.state = m.table.board, m.table.state
    m.events, m.history = list(root.events), list(root.history)
    m.options, m.gains = [], None
    return m


def fourth_turn_cutoff(match):
    start = int(match.state["turns"])
    # Count the current own turn if taking over mid-turn, and include intervening replies.
    first_own = start + (match.seat - int(match.state["turn"])) % 4
    return first_own + 4 * 3 + 1


@torch.inference_mode()
def segment(root, root_hash, domain, index, decide):
    m = clone_match(root, game.seed(EXPERIMENT, domain, root_hash, "prefix"))
    cutoff = fourth_turn_cutoff(m)
    samples = []
    begin = len(m.history)
    while not m.finished() and int(m.state["turns"]) < cutoff:
        menu = m.menu()
        source = panel.source_for(m, "qwen", menu)
        decision = None
        if source == "qwen":
            seed = game.seed(
                EXPERIMENT, domain, root_hash, "language", index, len(samples)
            )
            sampled = decide(m, menu, seed)
            decision = sampled.move
            if decision is None:
                raise ValueError("No legal move after the model's recovery round")
            if not samples and decision["prompt_sha256"] != root_hash:
                raise ValueError("Takeover changed the learner's observation")
            action = menu[decision["action_id"]]
            samples.append(sampled)
        else:
            action = menu[0] if source == "forced" else panel.automatic(m, menu)
        m.play(action, source, menu, decision)
    winner = m.table.winner()
    if not samples or (winner < 0 and int(m.state["turns"]) != cutoff):
        raise ValueError("Segment stopped before the fourth turn without a winner")
    # Workers load the frozen trade head once, rather than serializing it per leaf.
    m.table.trade_head = None
    return samples, m.history[begin:], m.table, cutoff


def init_endings():
    game.initialize()
    global frozen_head
    frozen_head = game.load_head(panel.RESULTS / read(ARCHIVE)["trade_head"])


@torch.inference_mode()
def score_leaf(table, seat, seeds):
    winner = table.winner()
    if winner >= 0:
        return [winner] * len(seeds), 0
    table.trade_head = frozen_head
    winners = []
    for seed in seeds:
        child = table.fork(seat, seed)
        if game.continue_game(child, ("heuristic",) * 4) != "terminal":
            raise ValueError("Capped PPO ending")
        winners.append(child.winner())
    return winners, len(seeds)


def batch_pieces(grouped):
    """Center by root, weight trajectories equally, and train only sampled assistant tokens."""
    pieces = []
    branches = []
    for group in grouped:
        mean = statistics.mean(branch["reward"] for branch in group)
        for branch in group:
            segments = [
                seg
                for d in branch["samples"]
                for r in d.rounds
                for seg in r["segments"]
            ]
            count = sum(len(seg["ids"]) for seg in segments)
            if count == 0:
                raise ValueError("Branch generated no training tokens")
            branches.append((segments, count, branch["reward"] - mean))
    average_tokens = statistics.mean(count for _, count, _ in branches)
    for segments, count, advantage in branches:
        weight = advantage * average_tokens / count
        pieces.extend(
            (seg, 0, len(seg["ids"]), weight) for seg in segments if seg["ids"]
        )
    return pieces


def collect(engine, pool, batch, domain, monitor=None):
    pending = {}
    pending_scores = {}
    grouped = [[None] * BRANCHES for _ in batch]
    for i, row in enumerate(batch):
        m, _ = restore(row)
        h = row[1]["prompt_hash"]
        for b in range(BRANCHES):
            f = engine.workers.submit(segment, m, h, domain, b, engine.sample_at)
            pending[f] = i, b
    for f in as_completed(pending):
        i, b = pending[f]
        board, spec = batch[i]
        samples, trace, leaf, cutoff = f.result()
        seeds = [
            game.seed(EXPERIMENT, domain, spec["prompt_hash"], "ending", k)
            for k in range(ENDINGS)
        ]
        sf = pool.submit(score_leaf, leaf, board["seat"], seeds)
        pending_scores[sf] = i, b
        grouped[i][b] = dict(
            samples=samples,
            moves=trace,
            cutoff=cutoff,
            end_turn=int(leaf.state["turns"]),
        )
        print(
            f"collected root {i + 1} branch {b + 1}, {len(samples)} learner decisions",
            flush=True,
        )
        if monitor is not None:
            monitor.branch()
    for sf in as_completed(pending_scores):
        i, b = pending_scores[sf]
        winners, simulations = sf.result()
        grouped[i][b].update(
            winners=winners,
            simulations=simulations,
            reward=winners.count(batch[i][0]["seat"]) / ENDINGS,
        )
    return grouped


def signature(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_updates(output, batches, volume, domain, monitor=None):
    """Resume at a committed update. Each batch is a predetermined list of eight roots."""
    from transformers import set_seed
    from .train import PARENT, make_trainer, update

    tic = time.monotonic()
    set_seed(71801)
    game.initialize()
    if signature(PARENT / "adapter_model.safetensors") != START_SHA:
        raise ValueError("Unexpected SFT parent")
    for batch in batches:
        if len(batch) != ROOTS_PER_UPDATE or len(
            {r["prompt_hash"] for _, r in batch}
        ) != len(batch):
            raise ValueError("Expected eight distinct roots")
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "state.json"
    root_ids = [[r["prompt_hash"] for _, r in batch] for batch in batches]
    state = (
        read(receipt)
        if receipt.exists()
        else dict(updates=[], parent=START_SHA, domain=domain)
    )
    if (
        state["domain"] != domain
        or state["parent"] != START_SHA
        or [[r["prompt_hash"] for r in step["roots"]] for step in state["updates"]]
        != root_ids[: len(state["updates"])]
        or len(state["updates"]) > len(batches)
    ):
        raise ValueError("Resume plan differs from committed updates")
    if len(state["updates"]) == len(batches):
        return state
    path = output / state["updates"][-1]["checkpoint"] if state["updates"] else PARENT
    engine, trainer = make_trainer(path, output, batches[0])
    if state["updates"]:
        if (
            signature(path / "adapter_model.safetensors")
            != state["updates"][-1]["sha256"]
        ):
            raise ValueError("Resume adapter digest differs")
        trainer.optimizer.load_state_dict(
            torch.load(
                path / "optimizer.pt",
                map_location=trainer.model.device,
                weights_only=True,
            )
        )
    with ProcessPoolExecutor(
        4, mp_context=multiprocessing.get_context("spawn"), initializer=init_endings
    ) as pool:
        list(pool.map(abs, [-1] * 4))
        state["startup_seconds"] = time.monotonic() - tic
        state["gpu"] = torch.cuda.get_device_name()
        print("ready", state["gpu"], state["startup_seconds"], flush=True)
        for index in range(len(state["updates"]), len(batches)):
            if monitor is not None and not monitor.begin(
                index, [s["update_seconds"] for s in state["updates"]]
            ):
                print(
                    "Preserving the evaluation budget at the last committed checkpoint",
                    flush=True,
                )
                break
            batch = batches[index]
            start = time.monotonic()
            engine.use(path, index + 1)
            engine.reset_batch_timing()
            groups = collect(engine, pool, batch, f"{domain}-{index}", monitor)
            queue = engine.batch_timing()
            collected = time.monotonic()
            if monitor is not None:
                monitor.fitting()
            pieces = batch_pieces(groups)
            metrics = update(trainer, pieces)
            torch.cuda.synchronize()
            fitted = time.monotonic()
            reasons = [s.reason_tokens for g in groups for b in g for s in b["samples"]]
            checkpoint = f"checkpoint-{index + 1:05}"
            dest = output / checkpoint
            trainer.model.save_pretrained(
                dest, selected_adapters=["default"], save_embedding_layers=False
            )
            torch.save(trainer.optimizer.state_dict(), dest / "optimizer.pt")
            with gzip.open(dest / "rollouts.json.gz", "wt", compresslevel=1) as f:
                for i, group in enumerate(groups):
                    for j, branch in enumerate(group):
                        record = dict(
                            branch,
                            samples=[vars(s) for s in branch["samples"]],
                            root=root_ids[index][i],
                            branch=j,
                            seat=batch[i][0]["seat"],
                        )
                        f.write(json.dumps(record, separators=(",", ":")) + "\n")
            spec = []
            for (board, root), group in zip(batch, groups, strict=True):
                spec.append(
                    dict(
                        root,
                        board=board["board"],
                        layout=board["layout"],
                        seat=board["seat"],
                        rewards=[b["reward"] for b in group],
                        simulations=sum(b["simulations"] for b in group),
                    )
                )
            volume.commit()
            result = dict(
                metrics,
                **queue,
                roots=spec,
                checkpoint=checkpoint,
                sha256=signature(dest / "adapter_model.safetensors"),
                decisions=len(reasons),
                median_reasoning=statistics.median(reasons),
                p95_reasoning=statistics.quantiles(reasons, n=100, method="inclusive")[
                    94
                ],
                continuation_wins=sum(
                    b["winners"].count(board["seat"])
                    for (board, _), g in zip(batch, groups, strict=True)
                    for b in g
                    if b["simulations"]
                ),
                branches=ROOTS_PER_UPDATE * BRANCHES,
                logical_endings=ROOTS_PER_UPDATE * BRANCHES * ENDINGS,
                rollout_seconds=collected - start,
                fit_seconds=fitted - collected,
                update_seconds=time.monotonic() - start,
            )
            state["updates"].append(result)
            state["process_seconds"] = time.monotonic() - tic
            atomic(receipt, state)
            volume.commit()
            path = dest
            if monitor is not None:
                monitor.committed_update(state)
            del groups, pieces
            print(
                "committed",
                checkpoint,
                result["updated_tokens"],
                result["update_seconds"],
                flush=True,
            )
    return state
