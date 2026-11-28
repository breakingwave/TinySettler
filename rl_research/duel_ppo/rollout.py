"""Interleave independent CPU games with a single continuously batched decoder."""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from catanatron.apply_action import yield_resources

from rl_research.catan_sft.qwen3_eval_games import parse_answer, RETRY
from . import dense as d


class Decoder:
    def __init__(self, engine, tokenizer):
        self.engine, self.tokenizer = engine, tokenizer

    async def reply(self, messages, count, final, seed):
        tok = self.tokenizer
        text = tok.apply_chat_template(messages, tools=d.TOOLS, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
        if final:
            text += "\n</think>\n\n" if text.endswith("<think>\n") else "<think>\n\n</think>\n\n"
        prefix = tok.encode(text, add_special_tokens=False)
        segments = []

        async def sample(budget, kind, allowed=None):
            room = min(budget, 40960 - len(prefix))
            if room <= 0:
                raise ValueError("Decision exceeds the duel context window")
            raw = await self.engine.generate(prefix.copy(), room, seed, None, allowed=allowed)
            if not raw["ids"]:
                raise ValueError("Empty decoder segment")
            segments.append(dict(prompt=raw["prompt"], ids=raw["ids"], old=raw["logprobs"],
                                 mask=[len(s) > 1 for s in raw["support"]], allowed=allowed, kind=kind))
            prefix.extend(raw["ids"])
            return raw

        if final:
            # Finite token trie for canonical menu JSON. Only genuine choices need GPU calls.
            strings = [json.dumps({"actionId": i}, separators=(",", ":")) for i in range(count)]
            choices = [(tok.encode(s, add_special_tokens=False), s) for s in strings]
            depth = 0
            while choices and depth < len(choices[0][0]):
                allowed = sorted({ids[depth] for ids, _ in choices})
                if len(allowed) == 1:
                    selected = allowed[0]
                    prefix.append(selected)
                else:
                    selected = (await sample(1, "legal_choice", allowed))["ids"][0]
                choices = [(ids, s) for ids, s in choices if ids[depth] == selected]
                depth += 1
            if len(choices) != 1 or depth != len(choices[0][0]):
                raise ValueError("Invalid final move tokenization")
            return choices[0][1], segments, depth
        first = await sample(512, "reply")
        text = first["text"]
        if first["finish"] == "length":
            marker = "\n</think>\n\n"
            if "</think>" not in text and not text.lstrip().startswith(("<tool_call>", "{")):
                text += marker
                prefix.extend(tok.encode(marker, add_special_tokens=False))
            tail = await sample(16384 - len(first["ids"]), "continuation")
            text += tail["text"]
        return text, segments, sum(len(s["ids"]) for s in segments)


class Game:
    def __init__(self, board, seat, rules, models, head, evaluation=False):
        self.match = d.duel.Match(board, d.duel.Backend("cpu"), seat, "actor", player="qwen",
                                  player_settings={"initial_settlements": "ppo"})
        self.model, self.head, self.rules = models, head, rules
        self.decisions, self.planner = [], None
        self.turns = self.gains = self.wins = self.calls = self.invalid = self.tokens = 0
        self.preturn = 0.0
        self.six_by_25 = False
        self.passed_build = 0
        self.trade_menus = 0
        self.luck = 0.0
        self.evaluation = evaluation

    def play(self, move, source, legal):
        m = self.match
        actor, before = int(m.state["actor"]), m.scores()[m.qseat]
        if self.evaluation and move == d.ROLL:
            state = m.python.state
            net = {7: 0}
            for roll in (2, 3, 4, 5, 6, 8, 9, 10, 11, 12):
                payouts, _ = yield_resources(state.board, state.resource_freqdeck, roll)
                net[roll] = sum(payouts.get(state.colors[m.qseat], ())) - sum(payouts.get(state.colors[1-m.qseat], ()))
        event = m.play(move, source, legal, {})
        if self.evaluation and move == d.ROLL:
            self.luck += net[event["chance"]] - sum((6-abs(7-k))*v for k, v in net.items())/36
        after = m.scores()[m.qseat]
        turns, points, wins = d.components(before, after, actor, move, m.qseat)
        self.turns += int(turns)
        self.gains += int(points)
        self.wins += int(wins)
        self.six_by_25 |= before >= 6 and self.turns <= 25 or after >= 6 and self.turns < 25
        value = float(d.reward(turns, points, wins))
        if self.decisions:
            self.decisions[-1]["reward"] += value
        else:
            self.preturn += value

    @torch.inference_mode()
    def advance(self, index=None):
        m = self.match
        if index is not None:
            legal = m.legal()
            move = list(legal)[index]
            scoring_build = any(d.duel.core.TABLE[a][0].value in ("BUILD_SETTLEMENT", "BUILD_CITY") for a in legal)
            self.trade_menus += int(scoring_build)
            self.passed_build += int(move == d.END and scoring_build)
            self.play(move, "qwen", legal)
        while m.outcome() is None:
            legal = m.legal()
            source = d.duel.decision_source(m, legal)
            if source == "qwen":
                feat = self.model.body(torch.from_numpy(m.batch.obs([0], [m.qseat])))[0].clone()
                self.decisions.append(dict(features=feat, reward=0.0, segments=[]))
                self.planner = d.Planner(m, self.model, self.head)
                return d.prompt(self.rules, m, legal), len(legal)
            move = next(iter(legal)) if source == "forced" else m.opponent((self.model, None, 0), legal)[0]
            self.play(move, source, legal)
        return None

    def result(self):
        m = self.match
        winner = m.outcome()
        total = self.preturn + sum(row["reward"] for row in self.decisions)
        assert total == -self.turns + 0.5 * self.gains + 5 * self.wins
        assert self.wins == int(winner == "qwen")
        return dict(board=m.board.id, sha=m.board.sha, seat=m.qseat, win=self.wins,
                    truncated=winner == "truncated", turns=self.turns, points=m.scores()[m.qseat],
                    gains=self.gains, reward=total, prefix_reward=self.preturn, six_by_25=bool(self.six_by_25),
                    passed_scoring_build=self.passed_build, scoring_build_menus=self.trade_menus,
                    decisions=len(self.decisions), tools=self.calls, invalid=self.invalid, sampled_tokens=self.tokens,
                    luck=self.luck if self.evaluation else None)


async def episode(board, seat, panel_seed, rules, model, head, decoder, pool, training, trace=None):
    loop = asyncio.get_running_loop()
    game = await loop.run_in_executor(pool, Game, board, seat, rules, model, head, not training)
    action = None
    while True:
        request = await loop.run_in_executor(pool, game.advance, action)
        if request is None:
            if trace is not None:
                trace["game"] = game.match.record()
            return game.result(), game.decisions if training else []
        prompt, count = request
        messages = [{"role": "user", "content": prompt}]
        if trace is not None:
            decision = dict(event=len(game.match.history), rounds=[], menu=list(game.planner.menu))
            trace.setdefault("decisions", []).append(decision)
        for round_id in range(4):
            seed = d.duel.core.stable_seed("qwen-heldout-sampling-v1", panel_seed, board.id, seat,
                                           len(game.match.history), round_id) % (2**31)
            text, segments, generated = await decoder.reply(messages, count, round_id == 3, seed)
            game.tokens += generated
            if training:
                game.decisions[-1]["segments"].extend(segments)
            kind, value = parse_answer(text, count)
            if trace is not None:
                turn = dict(kind=kind, tokens=generated, final_constraint=round_id == 3, calls=[])
                decision["rounds"].append(turn)
            if kind == "action":
                action = value
                if trace is not None:
                    decision["chosen"] = action
                break
            if kind != "calls":
                game.invalid += 1
                messages.append({"role": "user", "content": RETRY})
                continue
            calls, results = [], []
            for j, call in enumerate(value):
                result = await loop.run_in_executor(pool, game.planner.call, call)
                if trace is not None:
                    turn["calls"].append(dict(**call, result=result))
                game.calls += 1
                game.invalid += int("error" in result)
                cid = f"{round_id}-{j}"
                calls.append(dict(type="function", id=cid, function=call))
                results.append(dict(role="tool", name=call["name"], tool_call_id=cid, content=json.dumps(result)))
            messages.extend([dict(role="assistant", content="", tool_calls=calls), *results])
        else:
            raise ValueError("Decoder failed to choose a legal move in four rounds")


async def collect(panel, jobs, rules, model, head, decoder, training=True):
    # CPU slots are released at every model call. No worker blocks waiting for a token.
    boards = {i: d.board_for(panel["seed"], panel["boards"][i-1]) for i in dict.fromkeys(i for i, _ in jobs)}
    with ThreadPoolExecutor(max_workers=6) as pool:
        return await asyncio.gather(*(episode(boards[i], seat, panel["seed"], rules, model, head, decoder, pool, training)
                                      for i, seat in jobs))
