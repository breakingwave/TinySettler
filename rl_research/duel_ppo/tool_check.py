"""Six matched validation games testing the frozen SFT student's use of dense-return tools."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import time

import torch

from rl_research.catan_sft import heldout_300 as archive
from rl_research.catan_sft.heldout_300_report import board_for
from rl_research.procedural.protocol import digest, writer
from . import dense as d, fixed_state, rollout

OUT = d.ASSETS / "six-game-tool-check"
LABELED_OUT = d.ASSETS / "six-game-labeled-tool-check-v1"
PRESENTATION = "labeled-dense-v1"


def fixtures():
    available = d.duel.read(archive.OUT / "fixtures.json")
    boards = sorted({(int(r["panel_seed"]), int(r["board"])) for r in available if r["split"] == "validation"})[:3]
    rows = sorted((r for r in available if (int(r["panel_seed"]), int(r["board"])) in boards),
                  key=lambda r: (int(r["panel_seed"]), int(r["board"]), int(r["seat"])))
    assert len(rows) == 6 and len({r["board_sha256"] for r in rows}) == 3
    return rows


def baseline(row):
    panel, board, seat = int(row["panel_seed"]), int(row["board"]), int(row["seat"])-1
    name = f"board-{board}-actor-qwen-seat-{seat}"
    record = d.duel.read(archive.OUT / "qwen3/tuned" / str(panel) / name / (name+".json"))
    identity = record["identity"]
    assert (identity["board_sha256"], identity["adapter_sha256"], identity["checkpoint_sha256"]) == (
        row["board_sha256"], d.PARENT_SHA, d.duel.ACTOR_SHA)
    assert identity["serving"] == "fast512" and identity["initial_settlements"] == "ppo"
    choices = [r for r in record["moves"] if r["source"] == "qwen"]
    return dict(win=int(record["winner"] == "qwen"), points=record["qwen_points"],
                turns=sum(r["seat"] == seat and r["move"] == d.END for r in record["moves"]),
                decisions=len(choices), tool_calls=sum(len(r.get("planning", [])) for r in choices),
                tool_decisions=sum(bool(r.get("planning")) for r in choices))


def lock(rows, folder, backend, labeled=False):
    spec = dict(run_id=d.RUN_ID, model=d.MODEL, revision=d.REVISION, adapter=d.PARENT_SHA,
                opponent=d.duel.ACTOR_SHA, head=d.duel.read(d.ASSETS/"dense-head.json")["weights"],
                reward=d.REWARD_ID, tool_schemas=digest(d.TOOLS), guide=d.duel.digest(d.GUIDE),
                backend=backend, selector="first three validation layouts ordered by panel_seed and board, both seats",
                fixtures=[dict(panel=int(r["panel_seed"]), board=int(r["board"]), seat=int(r["seat"])-1,
                               sha=r["board_sha256"]) for r in rows])
    if labeled:
        raw = d.duel.read(OUT / "manifest.json")
        if spec != raw:
            raise ValueError("Labeled evaluation differs from the raw dense contract")
        spec.update(presentation=PRESENTATION, raw_manifest=digest(raw))
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "manifest.json"
    if path.exists() and d.duel.read(path) != spec:
        raise ValueError("Existing six-game directory has a different model, tool or panel")
    d.duel.save(path, spec)
    return spec


def comparable_scores(calls):
    scores = {}
    for call in calls:
        result, args = call["result"], call["arguments"]
        scores.update({int(k): v for k, v in result.get("all_legal_12_turn_dense_returns", {}).items()})
        if call["name"] == "evaluate_position" and args["first_action"] >= 0 and not args["goals"]:
            scores[args["first_action"]] = result["expected_dense_return"]
    return scores


def label_request(request):
    """Add the comparison to the latest successful tool message in this decision."""
    messages = request["messages"]
    if messages[-1]["role"] != "tool":
        return request

    functions, successful = {}, []
    for message in messages:
        for call in message.get("tool_calls", ()):
            functions[call["id"]] = call["function"]
        if message["role"] == "tool":
            result = json.loads(message["content"])
            if "error" not in result:
                function = functions[message["tool_call_id"]]
                successful.append(dict(function, result=result))
            elif message is messages[-1]:
                return request

    scores = comparable_scores(successful)
    if len(set(scores.values())) < 2:
        return request
    return fixed_state.annotated_request(request, scores)


def verify_label_panel():
    panel = d.duel.read(fixed_state.OUT / "panel.json")
    assert panel["source"] == digest(d.duel.read(OUT / "manifest.json"))
    states = panel["states"]
    assert len(states) == len({(r["board"], r["seat"], r["event"]) for r in states}) == 175
    for state in states:
        keys = state["requests"]
        raw = d.duel.read(OUT / "requests" / (keys["raw"] + ".request"))
        assert digest(raw) == keys["raw"]
        assert digest(label_request(raw)) == keys["labeled"], keys
        first = dict(raw, messages=raw["messages"][:1])
        assert label_request(first) == first
    print(f"Verified {len(states)} label digests and first-round isolation", flush=True)


def evidence(trace):
    """Compare the first tentative ID and final ID only on the same no-goal 12-turn scale."""
    totals, calls_by_name = Counter(), Counter()
    for decision in trace["decisions"]:
        rounds = decision["rounds"]
        calls = [c for turn in rounds for c in turn["calls"]]
        totals["decisions"] += 1
        totals["with_tools"] += bool(calls)
        totals["invalid_replies"] += sum(t["kind"] not in ("calls", "action") for t in rounds)
        totals["constrained_final"] += rounds[-1]["final_constraint"]
        successful = [c for c in calls if "error" not in c["result"]]
        totals["calls"] += len(calls)
        totals["errors"] += len(calls)-len(successful)
        for c in successful:
            calls_by_name[c["name"]] += 1
        scores = comparable_scores(successful)
        if not successful or len(scores) < 2:
            continue
        tentative = successful[0]["arguments"]["tentative"]
        chosen = decision["chosen"]
        if tentative not in scores or max(scores.values()) == min(scores.values()):
            continue
        totals["rankable"] += 1
        if chosen not in scores:
            totals["unscored_choices"] += 1
            continue
        totals["scored_choices"] += 1
        totals["chose_highest_shown"] += scores[chosen] == max(scores.values())
        if chosen != tentative:
            totals["switches"] += 1
            totals["upward_switches"] += scores[chosen] > scores[tentative]
            totals["downward_switches"] += scores[chosen] < scores[tentative]
    return dict(totals), dict(calls_by_name)


def validate(trace, summary, board, model, rules, head):
    seat = summary["seat"]
    game = rollout.Game(board, seat, rules, model, head, evaluation=True)
    rows = iter(trace["decisions"])
    for event in trace["game"]["moves"]:
        match = game.match
        legal = match.legal()
        source = d.duel.decision_source(match, legal)
        assert source == event["source"]
        if source == "qwen":
            decision = next(rows)
            assert decision["event"] == len(match.history) and decision["menu"] == list(legal)
            assert list(legal)[decision["chosen"]] == event["move"] and decision["rounds"][-1]["kind"] == "action"
            game.decisions.append(dict(reward=0))
        elif source == "forced":
            assert event["move"] == next(iter(legal))
        else:
            assert event["move"] == match.opponent((model, None, 0), legal)[0]
        game.play(event["move"], source, legal)
        assert match.history[-1] == event
    assert next(rows, None) is None and game.match.outcome() in ("actor", "qwen")
    check = game.result()
    for k in ("sha","seat","win","points","reward","turns","gains","decisions","truncated","luck"):
        assert check[k] == summary[k], k


async def play_six(decoder, folder, backend, labeled=False):
    torch.set_num_threads(1)
    if d.sha(d.PARENT/"adapter_model.safetensors") != d.PARENT_SHA:
        raise ValueError("Incorrect Qwen SFT adapter")
    rules = d.duel.read(d.ASSETS/"setup.json")["rules"]
    rows = fixtures()
    manifest = lock(rows, folder, backend, labeled)
    model, head = d.opponent(), d.load_head()
    boards = {k: board_for(*k) for k in dict.fromkeys((int(r["panel_seed"]),int(r["board"])) for r in rows)}

    async def play(row, pool):
        panel, index, seat = int(row["panel_seed"]), int(row["board"]), int(row["seat"])-1
        board = boards[panel,index]
        assert board.sha == row["board_sha256"]
        path = folder / f"{panel}-{index}-seat{seat}.json.gz"
        if path.exists():
            with gzip.open(path,"rt") as f:
                saved = json.load(f)
            if saved["manifest"] != digest(manifest):
                raise ValueError("Cached game contract differs")
            await asyncio.get_running_loop().run_in_executor(pool, validate, saved["trace"], saved["summary"], board, model, rules, head)
            return saved
        trace = {}
        summary, _ = await rollout.episode(board, seat, panel, rules, model, head, decoder, pool, False, trace)
        await asyncio.get_running_loop().run_in_executor(pool, validate, trace, summary, board, model, rules, head)
        counts, tools = evidence(trace)
        saved = dict(manifest=digest(manifest), summary=summary, original_tool=baseline(row),
                     evidence=counts, tool_names=tools, trace=trace)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as f:
            json.dump(saved, f, separators=(",",":"), allow_nan=False)
        tmp.replace(path)
        print("Verified full game", index, seat, "win", summary["win"], "decisions", summary["decisions"], flush=True)
        return saved

    with ThreadPoolExecutor(max_workers=6) as pool:
        games = await asyncio.gather(*(play(r, pool) for r in rows))
    result = dict(manifest=digest(manifest), games=len(games), wins=sum(g["summary"]["win"] for g in games),
                  baseline_wins=sum(g["original_tool"]["win"] for g in games),
                  evidence=dict(sum((Counter(g["evidence"]) for g in games), Counter())),
                  tool_names=dict(sum((Counter(g["tool_names"]) for g in games), Counter())),
                  fixtures=[{k:v for k,v in g.items() if k in ("summary","original_tool","evidence")} for g in games])
    d.duel.save(folder/"summary.json", result)
    return result


class Spool:
    def __init__(self, folder, deadline, labeled=False):
        self.folder, self.deadline = folder, deadline
        self.labeled = labeled
        self.folder.mkdir(parents=True, exist_ok=True)

    async def reply(self, messages, count, final, seed):
        req = dict(arm="tuned", messages=messages, tools=d.TOOLS, count=count, last_round=final,
                   reasoning_budget=512, seed=seed, adapter_digest=d.PARENT_SHA)
        if self.labeled:
            req = label_request(req)
        key = digest(req)
        path = self.folder / (key+".request")
        if not path.exists():
            d.duel.save(path, req)
        answer = path.with_suffix(".reply")
        while not answer.is_file():
            if time.time() >= self.deadline:
                raise TimeoutError("Six-game inference deadline")
            await asyncio.sleep(.10)
        reply = d.duel.read(answer)
        return reply["text"], [], reply["output_tokens"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--manifest", action="store_true")
    mode.add_argument("--verify-labels", action="store_true")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--labeled", action="store_true")
    parser.add_argument("--deadline", type=float, default=0)
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0 to reproduce the legal menus")
    backend = "BF16 vLLM 0.11.2, historical fast512"
    folder = args.folder or (LABELED_OUT if args.labeled else OUT)
    if args.labeled and folder.resolve() in {OUT.resolve(), fixed_state.OUT.resolve()}:
        parser.error("Use a separate output folder for labeled games")
    if args.verify_labels:
        verify_label_panel()
    elif args.manifest:
        print(lock(fixtures(), folder, backend, args.labeled))
    else:
        if args.deadline <= time.time():
            parser.error("Use the Modal entry point to start the inference service")
        folder.mkdir(parents=True, exist_ok=True)
        with writer(folder / "controller.lock"):
            decoder = Spool(folder / "requests", args.deadline, args.labeled)
            asyncio.run(play_six(decoder, folder, backend, args.labeled))
