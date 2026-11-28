"""The duel reward and its frozen, seat-relative planning tools."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from rl_research.astra_duel import kimi_scenarios as old, run as duel
from rl_research.catan_sft.heldout_300 import STUDENTS, TRAINED
from rl_research.t4_backend.backend import Batch, sample
from rl_research.t4_backend.layout import END, ROLL
from rl_research.t4_backend.rollout import live_outcome

ASSETS = duel.RESULTS / "qwen3-duel-dense-ppo-v1"
MODEL, REVISION, RUN_ID = STUDENTS["qwen3"]
PARENT = TRAINED / "qwen3/adapter"
PARENT_SHA = "57c91bfd197a96c0b603e5dd4a0c3127ab2d9a23a86c1feb18aceedeb24ee2d1"
REWARD_ID = "own-end-turn--1_positive-actual-vp-0.5_new-win-5_v1"
GUIDE = """Aim to win efficiently. You earn −1 per finished turn of your own, +0.5 per victory point gained and +5 for winning. For a close choice, compare two legal menu IDs with evaluate_position using the same goals, or [] for ordinary play. Use evaluate_action for an immediate score or turn cost. Higher expected_dense_return is better, even when both scores are negative. These are estimates under greedy follow-up. You can choose directly or use board strategy to break a close call. Finish with {"actionId":N} from the current menu."""
DESCRIPTIONS = (
    "Apply one current legal move in 32 compatible worlds. Return its immediate reward and estimated total remaining reward from your seat.",
    "Compare a current first_action (or -1 for greedy play) and up to 5 ordered build goals over 12 total player turns in 16 compatible worlds. Goals include road, settlement, city, dev, road:12-13 or settlement:12. Return simulated reward plus estimated remaining reward from your seat.",
)
TOOLS = [
    {"type": "function", "function": {"name": t["name"], "parameters": t["parameters"],
     "description": desc + " On trade/build menus the response also ranks all legal moves by 12-turn dense return."}}
    for t, desc in zip(old.TOOLS, DESCRIPTIONS, strict=True)
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def board_for(panel_seed, entry):
    index = entry["id"]
    seed = duel.core.stable_seed(panel_seed, "astra-layout-v1", index)
    terrain = duel.core.Game([duel.core.Player(c) for c in duel.core.COLORS], seed=seed).state.board.map
    layout = dict(id=index, generation_seed=seed, sha256=duel.core.fingerprint(terrain), layout=duel.core.description(terrain))
    board = duel.Board(layout, panel_seed)
    if (board.sha, board.seed) != (entry["sha256"], entry["episode_seed"]):
        raise ValueError("Board differs from the locked manifest")
    return board


def opponent():
    path = duel.TRAINING / "selfplay-final.pt"
    if sha(path) != duel.ACTOR_SHA:
        raise ValueError("Unexpected 1v1 opponent")
    state = torch.load(path, map_location="cpu", weights_only=True)
    duel.core.validate_contract(state["contract"])
    model = duel.core.Model().eval().requires_grad_(False)
    model.load_state_dict(state["model"])
    return model


def load_head():
    receipt = json.loads((ASSETS / "dense-head.json").read_text())
    path = ASSETS / "dense-head.pt"
    if (receipt["reward"], receipt["opponent"], receipt["weights"]) != (REWARD_ID, duel.ACTOR_SHA, sha(path)):
        raise ValueError("Incompatible 1v1 dense head")
    head = torch.nn.Linear(512, 1)
    head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return head.eval().requires_grad_(False)


def scores(states):
    return states["vp"].astype(int) + states["dev"][..., 4]


def components(before, after, actor, moves, seat):
    """Broadcast over native transitions. VP includes private VP development cards."""
    turns = (actor == seat) & (moves == END)
    points = np.maximum(0, after - before)
    wins = (before < 10) & (after >= 10)
    return turns, points, wins


def reward(turns, points, wins):
    return -1.0 * turns + 0.5 * points + 5.0 * wins


def greedy(batch, model, active, states, masks):
    moves = np.full(batch.n, -1, np.int32)
    moves[active] = masks[active].argmax(axis=1)
    choice = active[masks[active].sum(axis=1) > 1]
    if len(choice):
        x = torch.from_numpy(batch.obs(choice, states["actor"][choice]))
        logits = model.policy(model.body(x)).numpy()
        moves[choice] = np.where(masks[choice], logits, -np.inf).argmax(axis=1)
    return moves


def advance(batch, active, moves, boards, dice, theft):
    states = batch.snapshot()
    outcomes = np.full(batch.n, -1, np.int32)
    for k in active:
        outcomes[k] = live_outcome(states[k], boards[k], moves[k], dice[k] if moves[k] == ROLL else theft[k])
    batch.step(moves, outcomes)


def prompt(rules, match, legal):
    # Preserve the student's board layout, legal IDs, trade hints and Catan strategy.
    text = old.planning_text(duel.game_prompt(rules, match, legal), old.immediate_build_trades(match))
    if old.GUIDE not in text:
        raise ValueError("Duel instruction template changed")
    return text.replace(old.GUIDE, GUIDE, 1).replace(" Select the move you think gives you the best chance of winning.", "", 1)


class Planner:
    """One decision. Candidate moves share hidden-world and chance streams."""
    def __init__(self, match, model, head):
        self.match, self.model, self.head = match, model, head
        self.menu = list(match.legal())
        self.cache = {}
        self.table = None

    @torch.inference_mode()
    def simulate(self, firsts, goals, horizon):
        worlds_count = 32 if horizon == 1 else 16
        match, me = self.match, self.match.qseat
        worlds, seeds = [], []
        for rep in range(worlds_count // 2):
            seed = duel.core.stable_seed("duel-dense-worlds-v1", match.board.sha, len(match.history), rep)
            pair, _ = sample(match.state, seed, False)
            worlds.extend(pair)
            seeds.extend([f"{seed}/{i}" for i in range(len(pair))])
        targets = [old.goal_mask(g) for g in goals]
        n = len(firsts) * worlds_count
        boards = [match.board.native] * n
        batch = Batch(match.batch.backend, boards, worlds * len(firsts))
        dice = [random.Random(s + "/dice") for s in seeds * len(firsts)]
        theft = [random.Random(s + "/theft") for s in seeds * len(firsts)]
        prescribed = np.repeat([self.menu[i] if i >= 0 else -1 for i in firsts], worlds_count)
        realized = np.zeros(n)
        tail = np.zeros(n)
        reached = np.zeros(n, int)
        live = np.ones(n, bool)
        capped = np.zeros(n, bool)
        start = int(match.state["turns"])
        for ply in range(129):
            state = batch.snapshot()
            before = scores(state)
            live &= before.max(axis=1) < 10
            stop = (state["turns"] - start >= 12) | (ply >= (1 if horizon == 1 else 128))
            leaves = np.flatnonzero(live & stop)
            if len(leaves):
                x = torch.from_numpy(batch.obs(leaves, [me] * len(leaves)))
                tail[leaves] = self.head(self.model.body(x)).flatten().numpy()
                capped[leaves] = (ply == 128) & (state["turns"][leaves] - start < 12)
                live[leaves] = False
            active = np.flatnonzero(live)
            if not len(active):
                break
            masks = batch.masks()
            actor = state["actor"].copy()
            for k in active[(actor[active] == me) & (reached[active] < len(goals))]:
                if ply == 0 and prescribed[k] >= 0:
                    continue
                options = [a for a in targets[reached[k]] if masks[k, a]]
                if options:
                    reached[k] += 1
                elif masks[k, END]:
                    options = [END]
                if options:
                    masks[k] = False
                    masks[k, options] = True
            moves = greedy(batch, self.model, active, state, masks)
            if ply == 0:
                moves = np.where(prescribed >= 0, prescribed, moves)
            advance(batch, active, moves, boards, dice, theft)
            after = scores(batch.snapshot())
            realized += reward(*components(before[:, me], after[:, me], actor, moves, me))
        for i, first in enumerate(firsts):
            ix = slice(i * worlds_count, (i + 1) * worlds_count)
            result = dict(expected_dense_return=round(float((realized[ix] + tail[ix]).mean()), 4),
                          simulated_reward=round(float(realized[ix].mean()), 4),
                          estimated_remainder=round(float(tail[ix].mean()), 4), worlds=worlds_count,
                          reached_each_goal=[int((reached[ix] > j).sum()) for j in range(len(goals))],
                          ply_cap_hits=int(capped[ix].sum()))
            self.cache[first, tuple(goals), horizon] = old.settlement_feedback(
                match, self.menu[first] if first >= 0 else None, goals, result)

    def call(self, call):
        name, args = call["name"], call["arguments"]
        try:
            if type(args.get("tentative")) is not int or args["tentative"] not in range(len(self.menu)):
                raise ValueError("tentative must be a current menu ID")
            if name == "evaluate_action" and set(args) == {"tentative", "action_id"}:
                first, goals, horizon = args["action_id"], [], 1
            elif name == "evaluate_position" and set(args) == {"tentative", "first_action", "goals"}:
                first, goals, horizon = args["first_action"], args["goals"], 12
            else:
                raise ValueError("Unknown tool or arguments")
            if type(first) is not int or first not in range(-int(horizon == 12), len(self.menu)):
                raise ValueError("Invalid first move for this menu")
            if not isinstance(goals, list) or len(goals) > 5 or not all(isinstance(g, str) for g in goals):
                raise ValueError("Use up to five build goals")
            for goal in goals:
                old.goal_mask(goal)
            if self.table is None and old.trade_or_build_menu(self.menu):
                self.simulate(list(range(len(self.menu))), [], 12)
                ranking = {i: self.cache[i, (), 12]["expected_dense_return"] for i in range(len(self.menu))}
                self.table = dict(sorted(ranking.items(), key=lambda item: -item[1]))
            key = first, tuple(goals), horizon
            if key not in self.cache:
                self.simulate([first], goals, horizon)
            result = dict(self.cache[key])
            if self.table is not None:
                result["all_legal_12_turn_dense_returns"] = self.table
            return result
        except ValueError as exc:
            return {"error": str(exc)}
