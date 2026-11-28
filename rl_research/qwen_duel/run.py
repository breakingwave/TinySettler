"""Run paired Qwen3 games against the frozen PPO actor and its action-value reranker."""
import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from catanatron.models.enums import ActionRecord

from backend.catan_server import CatanBridge
from rl_research.bc_alpha_ppo import rollout
from rl_research.bc_dagger_stage1 import core
from rl_research.t4_backend.backend import Backend, Batch
from rl_research.t4_backend.layout import board_array, state_array, R, D, EDGES
from rl_research.t4_backend.rollout import live_outcome
from rl_research.critic8.model import ActionCritic, policy_choices
from .weights import MODEL, REVISION, ROOT

DEPLOY = ROOT / "rl_research/results/critic8-20261118T045030Z"
OUT = ROOT / "rl_research/results/qwen-ppo-duel-20261118"
ARMS = ("actor", "q")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def scheduled_ids(manifest, directory):
    ids = [int(key) for key in manifest["boards"]]
    stop = directory / "stop-after-board.json"
    if stop.exists():
        final_board = json.loads(stop.read_text())["board_id"]
        return ids[:ids.index(final_board) + 1]
    return ids


def policies():
    deploy = json.loads((DEPLOY / "deployment.json").read_text())
    actor_path = ROOT / deploy["actor"]
    critic_path = DEPLOY / "checkpoints/selected-primary.pt"
    for path, key in ((actor_path, "actor_sha256"), (critic_path, "primary_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != deploy[key]:
            raise ValueError(f"Incorrect checkpoint {path.name}")
    raw = torch.load(io.BytesIO(gzip.decompress(actor_path.read_bytes())), map_location="cpu", weights_only=True)
    assert raw["version"] == 9962
    actor = core.Model().eval().requires_grad_(False)
    actor.load_state_dict(raw["model"])
    raw = torch.load(critic_path, map_location="cpu", weights_only=True)
    critic = ActionCritic(actor, raw.get("depths", (2, 3))).eval().requires_grad_(False)
    critic.load_state_dict(raw["model"])
    return actor, critic, deploy["primary_margin"]


class Board:
    def __init__(self, layout, panel_seed):
        self.id = layout["id"]
        self.seed = core.stable_seed(panel_seed, "duel-episode-v1", self.id)
        self.game = core.make_game(layout, self.seed)
        self.sha = layout["sha256"]
        self.native = board_array(self.game)
        self.initial = state_array(self.game)
        bridge = CatanBridge.__new__(CatanBridge)
        bridge.game = self.game
        data = bridge.board_data()
        self.tiles = {t["id"]: t for t in data["tiles"]}
        self.labels = {}
        for color in core.COLORS:
            self.labels[color] = [bridge.action_label(core.decode(i, color)) for i in range(len(core.TABLE))]
        lines = ["You are RED in two-player Catan against BLUE. First to 10 points wins. Both players see both resource hands. Opponent development cards are hidden. Longest road and largest army are worth two points each.",
                 "Ports trade 3 identical cards for 1 at ANY, or 2 of the named resource for 1. Bank trade is 4 to 1.",
                 "Board junctions list adjacent producing tiles and neighboring junctions."]
        for n in range(54):
            neighbors = sorted(b if a == n else a for a, b in EDGES if a == n or b == n)
            lines.append(f"N{n} {bridge.node_yield(n)} next={','.join(map(str, neighbors))}")
        lines.append("Ports: " + "; ".join(f"{p['resource']}@{','.join(map(str, p['nodes']))}" for p in data["ports"]))
        self.prompt = "\n".join(lines)


class Match:
    def __init__(self, board, native, qseat, arm, budget=None, *, player="qwen", player_settings=None):
        self.board, self.qseat, self.arm, self.player = board, qseat, arm, player
        self.python = board.game.copy()
        self.batch = Batch(native, [board.native], [board.initial])
        self.dice = random.Random(core.stable_seed(board.seed, "duel-dice-v1"))
        self.theft = random.Random(core.stable_seed(board.seed, "duel-theft-v1"))
        self.history, self.events = [], []
        settings = dict(reasoning_budget=budget, qwen_revision=REVISION) if player_settings is None else player_settings
        self.identity = dict(board_id=board.id, episode_seed=board.seed, board_sha256=board.sha,
                             opponent=arm, **{f"{player}_seat": qseat}, **settings)
        self.name = f"board-{board.id}-{arm}-{player}-seat-{qseat}"

    @property
    def state(self):
        return self.batch.snapshot()[0]

    def scores(self):
        s = self.state
        return (s["vp"] + s["dev"][:, 4]).astype(int).tolist()

    def outcome(self):
        scores = self.scores()
        winners = [p for p in (0, 1) if scores[p] >= 10]
        ref = self.python.winning_color()
        assert len(winners) <= 1 and (self.python.state.colors[winners[0]] if winners else None) == ref
        if winners:
            return self.player if winners[0] == self.qseat else self.arm
        if self.state["turns"] >= 1000 or len(self.history) >= 20000:
            return "truncated"
        return None

    def legal(self):
        # Keep the existing Python agent's menu order. Both engines verify the legal set.
        legal = core.legal_actions(self.python)
        assert list(np.flatnonzero(self.batch.masks()[0])) == sorted(legal)
        assert self.python.state.current_player_index == self.state["actor"]
        return legal

    def observation(self, legal):
        s = self.state
        p, q = self.qseat, 1 - self.qseat
        assert s["actor"] == p
        tile = self.board.tiles[int(s["robber"])]
        lines = [f"Turn {s['turns']}; phase {self.python.state.current_prompt.value}.",
                 f"Robber blocks T{tile['id']} {tile['resource']} {tile['number']} at nodes {tile['nodes']}.",
                 "Development effects: Knight moves the robber; Monopoly takes all of one resource; Year of Plenty takes two bank resources; Road Building grants two roads; Victory Point adds one private point."]
        for seat, color in ((p, "RED"), (q, "BLUE")):
            score = s["vp"][seat] + (s["dev"][seat, 4] if seat == p else 0)
            resources = ", ".join(f"{r.lower()}={v}" for r, v in zip(R, s["hand"][seat], strict=True))
            houses = s["houses"][seat, :s["nh"][seat]].tolist()
            cities = s["cities"][seat, :s["nc"][seat]].tolist()
            roads = [f"{a}-{b}" for i, (a, b) in enumerate(EDGES) if s["road"][i] == seat + 1]
            lines += [f"{color}: {score} VP, resources [{resources}], {s['dev'][seat].sum()} development cards, {s['played'][seat, 0]} knights played, road length {s['length'][seat]}.",
                      f"{color} settlements {houses}, cities {cities}, roads {', '.join(roads) or 'none'}."]
        lines += ["Your development cards: " + ", ".join(f"{d.lower()}={v}" for d, v in zip(D, s["dev"][p], strict=True)),
                  "Recent actions: " + "; ".join(self.events[-4:]),
                  "LEGAL MOVES (local action IDs):"]
        lines += [f"{i}: {self.board.labels[core.COLORS[0]][a]}" for i, a in enumerate(legal)]
        lines.append('Choose one listed move. Return only {"actionId":NUMBER}.')
        return "\n".join(lines)

    @torch.inference_mode()
    def opponent(self, models, legal):
        actor, critic, margin = models
        seat = int(self.state["actor"])
        x = self.batch.obs([0], [seat])
        np.testing.assert_array_equal(x[0], core.encode(self.python, self.python.state.colors[seat]))
        x = torch.from_numpy(x)
        logits = actor(x)[0][0].numpy()
        values = critic(x, 2).sigmoid()[0].numpy() if self.arm == "q" else None
        ranked, selected = policy_choices(logits, np.array(sorted(legal)), values, margin)
        return selected, dict(actor_move=int(ranked[0]))

    def play(self, move, source, legal, detail):
        s = self.state
        seat, turn = int(s["actor"]), int(s["turns"])
        action = legal[move]
        chance, ref = -1, None
        if move == 331:
            ref = (self.dice.randint(1, 6), self.dice.randint(1, 6))
            chance = sum(ref)
        else:
            chance = live_outcome(s, self.board.native, move, self.theft)
            if chance >= 0:
                ref = D[chance] if move == 180 else R[chance]
        self.python.execute(action, action_record=ActionRecord(action, ref))
        self.batch.step([move], [chance])
        scores = [self.python.state.player_state[f"P{i}_ACTUAL_VICTORY_POINTS"] for i in (0, 1)]
        assert self.scores() == scores
        color = core.COLORS[int(seat != self.qseat)]
        label = self.board.labels[color][move]
        self.events.append(f"{color.value}: {label}" + (f" = {chance}" if move == 331 else ""))
        row = dict(turn=turn, seat=seat, source=source, move=move, chance=chance, **detail)
        if source == self.player:
            row["menu"] = list(legal)
        self.history.append(row)
        return row

    def restore(self, path):
        if not path.exists():
            return
        data = json.loads(path.read_text())
        if data["identity"] != self.identity:
            raise ValueError(f"Run settings changed for {path}")
        for old in data["moves"]:
            detail = {k: v for k, v in old.items() if k not in {"turn", "seat", "source", "move", "chance", "menu"}}
            if self.play(old["move"], old["source"], self.legal(), detail) != old:
                raise ValueError(f"Replay divergence in {self.name}")
        assert self.outcome() == data["winner"]

    def record(self):
        scores = self.scores()
        return dict(identity=self.identity, winner=self.outcome(), turns=int(self.state["turns"]),
                    **{f"{self.player}_points": scores[self.qseat]}, opponent_points=scores[1-self.qseat], moves=self.history)


def play_board(board, native, models, qwen, args):
    matches = [Match(board, native, seat, arm, args.thinking) for arm in ARMS for seat in (0, 1)]
    for m in matches:
        m.restore(args.out / (m.name + ".json"))
    if not all(m.outcome() for m in matches):
        qwen.set_board(board.prompt)
    started = time.monotonic()
    for round_id in range(20001):
        waiting = []
        for m in matches:
            while m.outcome() is None:
                legal = m.legal()
                if len(legal) == 1:
                    m.play(next(iter(legal)), "forced", legal, {})
                elif m.state["actor"] == m.qseat:
                    waiting.append((m, legal, m.observation(legal)))
                    break
                else:
                    action, details = m.opponent(models, legal)
                    m.play(action, m.arm, legal, details)
        if waiting:
            # Reuse only exact duplicate model requests on this board.
            unique = list(dict.fromkeys((obs, len(legal)) for _, legal, obs in waiting))
            replies = dict(zip(unique, qwen.choose(unique), strict=True))
            for m, legal, obs in waiting:
                reply = replies[(obs, len(legal))]
                m.play(list(legal)[reply["actionId"]], "qwen", legal, reply)
        for m in matches:
            save(args.out / (m.name + ".json"), m.record())
        if round_id % 10 == 0 or not waiting:
            print(f"Board {board.id}, Qwen decision batch {round_id}, "
                  f"{int(time.monotonic()-started)}s: " + ", ".join(
                      f"{m.arm}/seat{m.qseat} {m.scores()} {m.outcome() or 'playing'}" for m in matches), flush=True)
        if not waiting:
            return [m.record() for m in matches]
    raise RuntimeError("Game loop exceeded its action limit")


def run(args):
    torch.set_num_threads(1)
    models, native = policies(), Backend("cpu")
    training = rollout.load_boards(ROOT / rollout.DEFAULT_BOARDS)
    sample = random.Random(args.seed).sample(sorted(training), args.boards)
    boards = [Board(training[i], args.seed) for i in sample]
    assert len({b.sha for b in boards}) == len(boards)
    manifest = dict(boards={str(b.id): b.sha for b in boards}, sample_seed=args.seed,
                    training_manifest=rollout.DEFAULT_BOARDS, training_manifest_sha256=rollout.BOARD_SHA,
                    opponents=list(ARMS), qwen_model=MODEL,
                    qwen_revision=REVISION, reasoning_budget=args.thinking, actor_iteration=9962, q_head=2,
                    q_margin=models[2], q_candidates=4, board_pool="uniform sample without replacement from the 1,000 PPO training boards",
                    seats=[0, 1], seed_protocol="same initial board/deck, separate common dice and theft streams",
                    engine="native CPU, independently checked with Python Catanatron")
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("The output directory contains a different match configuration. Use --out for the new run.")
    save(manifest_path, manifest)
    from .inference import Qwen
    qwen = Qwen(args.thinking)
    results = []
    for board in boards:
        if board.id not in scheduled_ids(manifest, args.out):
            break
        for r in play_board(board, native, models, qwen, args):
            counts = Counter(x["source"] for x in r["moves"])
            changes = sum(x["source"] == "q" and x["move"] != x["actor_move"] for x in r["moves"])
            results.append({**r["identity"], **{k: r[k] for k in ("winner", "turns", "qwen_points", "opponent_points")},
                            "actions": len(r["moves"]), "qwen_choices": counts["qwen"], "q_overrides": changes})
        save(args.out / "summary.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=461170)
    parser.add_argument("--boards", type=int, default=6)
    parser.add_argument("--thinking", type=int, default=256, choices=range(0, 513), metavar="TOKENS")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not 1 <= args.boards <= 1000:
        parser.error("--boards must be between 1 and 1000")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
