"""Matched four-player LLM transfer panel. Run each inference arm independently."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import fcntl
from http.client import RemoteDisconnected
import json
from pathlib import Path
import sqlite3
import statistics
import time
from urllib.error import HTTPError, URLError

from rl_research.astra_duel import sail
from rl_research.astra_duel.headless import digest
from rl_research.catan_sft.qwen3_eval_games import parse_answer
from rl_research.catan_sft.qwen3_train import MODEL, REVISION
from rl_research.procedural.protocol import atomic, read, sha, writer

from .llm_game import (
    ACTION_LIMIT,
    GUIDE,
    HORIZON,
    QWEN_TOOLS,
    ROLLOUT_CAP,
    TOOLS,
    TURN_LIMIT,
    WORLDS,
    Evaluator,
    Match,
    greedy,
    l,
    native,
    winner,
)

from . import evaluate_trade as et
from . import direct_trade as direct
from . import trade_game
from . import trade_board_planner
from .llm_trade import (
    TradeMatch,
    OfferEvaluator,
    PrivateBoardEvaluator,
    OPEN_TRADE_GUIDE,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
DEFAULT_OUT = RESULTS / "four-player-llm-transfer-20261123"
TRAINING = RESULTS / "four-player-mac-20261123"
ADAPTER = RESULTS / "qwen3-modal-full-20261122/adapter/adapter_model.safetensors"
KIMI = sail.MODELS["kimi"]
SPLIT = "llm-transfer-v1-20261123"
BOARD_COUNT = 5
ROUNDS = 4
QWEN_BUDGET = 512


HEAD_RUN = RESULTS / "four-player-trade-head-20261124T2325Z"


def panel(trading=False, *, split=SPLIT, board_count=BOARD_COUNT):
    training = read(TRAINING / "results.json")["checkpoints"]["self"]
    checkpoint = TRAINING / "monitor" / Path(training["path"]).name
    checkpoint_hash = sha(checkpoint)
    if checkpoint_hash != training["sha256"]:
        raise ValueError(
            "Four-player policy/value checkpoint digest differs from its training receipt"
        )
    excluded = set()
    for size in (70, 100, 300):
        path = RESULTS / f"qwen-catan-sft-{size}-boards/splits.json"
        if path.is_file():
            excluded.update(read(path))
    boards = []
    with closing(
        sqlite3.connect((TRAINING / "boards.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        for index in range(1, board_count + 1):
            game, _ = native.fresh(split, index, 0)
            terrain = game.state.board.map
            fingerprint = l.core.fingerprint(terrain)
            if (
                fingerprint in excluded
                or db.execute(
                    "select 1 from boards where fp=?", (fingerprint,)
                ).fetchone()
            ):
                raise ValueError(f"Generated board {index} overlaps a known layout")
            excluded.add(fingerprint)
            boards.append(
                dict(
                    index=index,
                    sha256=fingerprint,
                    layout=l.core.description(terrain),
                    episodes=[native.seed("4p", split, index, p) for p in range(4)],
                )
            )
    manifest = dict(
        split=split,
        boards=boards,
        seats=[0, 1, 2, 3],
        checkpoint=str(checkpoint.relative_to(RESULTS)),
        checkpoint_sha256=checkpoint_hash,
        opponents="three greedy copies of the frozen four-player self-play PPO actor",
        setup="the LLM owns both starting settlements and roads in its seat",
        information="all four resource hands visible; only own development card types visible",
        trade="bank and ports",
        dice="matched independent live deck, dice and theft seeds for each board-seat",
        guide_sha256=digest(GUIDE),
        engine_sha256=digest(native.SOURCE),
        harness_sha256={
            name: sha(Path(__file__).with_name(name))
            for name in ("llm_game.py", "llm_panel.py")
        },
        evaluator=dict(
            worlds=WORLDS, horizon=HORIZON, ply_cap=ROLLOUT_CAP, tools=TOOLS
        ),
        turn_limit=TURN_LIMIT,
        action_limit=ACTION_LIMIT,
        rounds_per_decision=ROUNDS,
        llms=dict(
            kimi=dict(
                model=KIMI,
                effort="low",
                max_output_tokens=sail.output_limit(KIMI, "low"),
            ),
            qwen=dict(
                model=MODEL,
                revision=REVISION,
                adapter_sha256=sha(ADAPTER),
                reasoning_budget=QWEN_BUDGET,
                serving="Modal vLLM BF16",
            ),
        ),
    )
    if trading:
        head = HEAD_RUN / "ppo.pt"
        selected = read(HEAD_RUN / "ppo.json")["selected"]
        if sha(head) != selected["sha256"] or checkpoint_hash != trade_game.BOARD_HASH:
            raise ValueError("Frozen PPO checkpoint mismatch")
        manifest.update(
            domestic_trading=True,
            trade_protocol=direct.PROTOCOL,
            open_resources=True,
            trade_head=str(head.relative_to(RESULTS)),
            trade_head_sha256=selected["sha256"],
            trade_head_decisions=selected["decisions"],
            opponents="three frozen PPO board and trade policies; greedy legal moves",
            trade="direct JSON offers and counters with fundable focal-seat suggestions; frozen opponents retain their original menus",
            information="all four resource hands visible to every policy and evaluator; opponent development-card types hidden",
            guide_sha256=digest(OPEN_TRADE_GUIDE),
        )
        manifest["evaluator"].update(
            trade_worlds=direct.WORLDS,
            trade_tool=direct.TOOL,
            trade_horizon="terminal",
            trade_continuation="frozen PPO board and trade policies for every simulated seat",
            comparison="complete the specified exchange with the named partner versus closing without a deal; shared hidden worlds, dice, deck and theft; current negotiation history held fixed",
        )
        for name in (
            "direct_trade.py",
            "llm_trade.py",
            "trade_game.py",
            "evaluate_trade.py",
            "trading.py",
        ):
            manifest["harness_sha256"][name] = sha(Path(__file__).with_name(name))
    return checkpoint, manifest


def cached_kimi(body, key, path):
    if path.exists():
        return read(path)
    for attempt in range(5):
        try:
            reply = sail.request("/responses", body, key)
            break
        except (HTTPError, URLError, RemoteDisconnected, TimeoutError) as exc:
            if attempt == 4 or (
                isinstance(exc, HTTPError)
                and exc.code not in (408, 409, 429, 500, 502, 503, 504)
            ):
                raise
            time.sleep(2**attempt)
    if reply.get("model") != KIMI or reply.get("status") not in (
        "completed",
        "incomplete",
    ):
        raise RuntimeError(
            f"Sail returned {reply.get('status')} for {reply.get('id')} using {reply.get('model')}"
        )
    atomic(path, reply)
    return reply


def read_answer(raw, count, direct_move):
    kind, value = parse_answer(raw, count)
    if direct_move and kind != "calls":
        return direct.parse_answer(raw)
    return kind, value


def kimi_round(
    messages,
    count,
    final,
    identity,
    out,
    tools=TOOLS,
    *,
    direct_move=False,
    response_schema=None,
):
    body = dict(
        model=KIMI,
        input=messages,
        service_tier=sail.CONFIG["service_tier"],
        prompt_cache_key=f"catan-4p-{identity[0][:20]}",
        reasoning={"effort": "low"},
        max_output_tokens=sail.output_limit(KIMI, "low"),
    )
    if tools:
        body.update(tools=tools, tool_choice="none" if final else "auto")
    if final:
        body["text"] = {
            "format": {
                "type": "json_schema",
                "name": "move",
                "strict": True,
                "schema": response_schema
                or {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["actionId"],
                    "properties": {
                        "actionId": {"type": "integer", "enum": list(range(count))}
                    },
                },
            }
        }
    key = digest(json.dumps([identity, body], sort_keys=True))
    atomic(out / "kimi-requests" / f"{key}.json", body)
    reply = cached_kimi(body, key, out / "kimi-receipts" / f"{key}.json")
    calls = []
    if reply["status"] == "completed":
        for item in reply["output"]:
            if item["type"] == "function_call":
                try:
                    args = json.loads(item["arguments"])
                except ValueError:
                    args = None
                calls.append((item, dict(name=item["name"], arguments=args)))
        raw = "".join(
            part["text"]
            for item in reply["output"]
            if item["type"] == "message"
            for part in item["content"]
            if part["type"] == "output_text"
        )
    else:
        raw = ""
    kind, value = ("calls", calls) if calls else read_answer(raw, count, direct_move)
    if kind == "calls" and not calls:
        kind, value = "invalid_tool_format", None
    return (
        kind,
        value,
        dict(request=key, response_id=reply["id"], usage=reply.get("usage") or {}),
    )


def qwen_round(
    messages,
    count,
    final,
    identity,
    out,
    settings,
    tools=QWEN_TOOLS,
    *,
    direct_move=False,
    response_schema=None,
):
    request = dict(
        arm="tuned",
        messages=messages,
        tools=tools,
        count=count,
        last_round=final,
        seed=native.seed(*identity) % (2**31),
        reasoning_budget=settings["reasoning_budget"],
        adapter_digest=settings["adapter_sha256"],
    )
    if response_schema:
        request["response_schema"] = response_schema
    key = digest(json.dumps(request, sort_keys=True))
    path = out / "requests" / f"{key}.request"
    if not path.exists():
        atomic(path, request)
    reply_path = path.with_suffix(".reply")
    deadline = time.monotonic() + 1200
    while not reply_path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Modal decoder did not return a reply within 20 minutes")
        time.sleep(0.15)
    reply = read(reply_path)
    kind, value = read_answer(reply["text"], count, direct_move)
    if kind == "calls":
        value = [(None, call) for call in value]
    usage = {field: reply[field] for field in ("input_tokens", "output_tokens")}
    return (
        kind,
        value,
        dict(request=key, inference_seconds=reply["inference_seconds"], usage=usage),
    )


def decision_tools(match, menu):
    if isinstance(match, TradeMatch) and match.table.window:
        if isinstance(match, direct.DirectTradeMatch):
            return direct.CompletedDealEvaluator(match), [direct.TOOL]
        return OfferEvaluator(match, menu), [
            et.TOOL
        ] if match.table.window.role == "offer" else []
    if getattr(match, "trade_board_preview", False):
        return trade_board_planner.TradeBoardEvaluator(match, menu), trade_board_planner.BOARD_TOOLS
    cls = PrivateBoardEvaluator if isinstance(match, TradeMatch) else Evaluator
    return cls(match, menu), TOOLS


def round_identity(match, i):
    identity = (match.fingerprint, match.seat, len(match.history), i)
    if getattr(match, "trade_board_preview", False):
        return (*identity, direct.PROTOCOL, trade_board_planner.VERSION)
    return (
        (*identity, direct.PROTOCOL)
        if isinstance(match, direct.DirectTradeMatch)
        else identity
    )


def decide(arm, match, menu, out, settings, *, qwen_backend=None, tool_slot=None):
    prompt = match.prompt(menu)
    messages = [{"role": "user", "content": prompt}]
    evaluator, tools = decision_tools(match, menu)
    qwen_tools = [
        dict(
            type="function",
            function={k: t[k] for k in ("name", "description", "parameters")},
        )
        for t in tools
    ]
    direct_move = isinstance(match, direct.DirectTradeMatch) and bool(match.direct_role)
    receipts, evidence = [], []
    start = time.monotonic()
    for i in range(ROUNDS + int(direct_move)):
        final = i >= ROUNDS - 1
        identity = round_identity(match, i)
        kwargs = (
            dict(
                direct_move=True,
                response_schema=match.final_schema(recovery=i == ROUNDS)
                if final
                else None,
            )
            if direct_move
            else {}
        )
        if arm == "kimi":
            kind, value, receipt = kimi_round(
                messages, len(menu), final, identity, out, tools, **kwargs
            )
        else:
            kind, value, receipt = (qwen_backend or qwen_round)(
                messages,
                len(menu),
                final,
                identity,
                out,
                settings,
                qwen_tools,
                **kwargs,
            )
        exact = {}
        retry = "Submit the final move as JSON, or call a planning tool."
        if direct_move:
            retry = "Return a legal trade action as JSON using your perspective and both visible hands."
        if kind == "trade":
            try:
                idx = match.resolve_direct(menu, value)
                exact = dict(trade_action=value)
                value = idx
            except ValueError as exc:
                kind = "invalid_trade"
                retry = str(exc) + " " + retry
        receipts.append(dict(receipt, kind=kind))
        if kind in ("action", "trade"):
            return dict(
                action_id=value,
                prompt_sha256=digest(prompt),
                elapsed_seconds=round(time.monotonic() - start, 3),
                rounds=receipts,
                tools=evidence,
                **exact,
            )
        if final and (not direct_move or i == ROUNDS):
            raise ValueError(
                f"{arm} did not return a legal action on its final round ({receipt['request']})"
            )
        if kind != "calls":
            if direct_move:
                receipts[-1]["retry"] = retry
            messages.append(
                {
                    "role": "user",
                    "content": retry,
                }
            )
            continue
        outputs, qwen_calls = [], []
        for j, (item, call) in enumerate(value):
            args = call["arguments"]
            if j >= 8:
                result = {
                    "error": "At most eight tool calls can be evaluated per round"
                }
            elif isinstance(args, dict):
                if tool_slot is None:
                    result = evaluator.call(call["name"], args)
                else:
                    with tool_slot:
                        result = evaluator.call(call["name"], args)
            else:
                result = {"error": "Arguments must be a JSON object"}
            trace = dict(name=call["name"], arguments=args, result=result)
            if isinstance(evaluator, OfferEvaluator) and "actionId" in result:
                trace["simulation"] = evaluator.diagnostics[result["actionId"]]
            if (
                isinstance(evaluator, direct.CompletedDealEvaluator)
                and "simulated_wins" in result
            ):
                trace["paired_winners"] = evaluator.last_pairs
            evidence.append(trace)
            if arm == "kimi":
                messages.append(item)
                outputs.append(
                    dict(
                        type="function_call_output",
                        call_id=item["call_id"],
                        output=json.dumps(result),
                    )
                )
            else:
                cid = f"{i}-{j}"
                qwen_calls.append(dict(type="function", id=cid, function=call))
                outputs.append(
                    dict(
                        role="tool",
                        name=call["name"],
                        tool_call_id=cid,
                        content=json.dumps(result),
                    )
                )
        if arm == "qwen":
            messages.append(dict(role="assistant", content="", tool_calls=qwen_calls))
        messages.extend(outputs)
    raise AssertionError("Unreachable decision loop")


def source_for(match, arm, menu):
    if len(menu) == 1:
        return "forced"
    if getattr(match, "ppo_opening", False) and int(match.state["prompt"]) in (0, 1):
        return "ppo"
    if isinstance(match, TradeMatch) and match.table.window:
        if match.table.window.seat == match.seat and arm != "ppo":
            return arm
        return "trade_ppo" if match.table.trade_head is not None else "heuristic"
    if match.state["actor"] != match.seat or arm == "ppo":
        return "ppo"
    return arm


def automatic(match, menu):
    if isinstance(match, TradeMatch):
        return match.automatic(menu)
    return greedy(match.net, match.board, match.state, menu)


def replay(match, arm, moves, *, on_decision=None):
    for expected in moves:
        if match.finished():
            raise ValueError("Game has an action after its terminal state")
        menu = match.menu()
        source = source_for(match, arm, menu)
        decision = expected.get("decision")
        if source in ("kimi", "qwen"):
            prompt_hash = digest(match.prompt(menu))
            if decision["prompt_sha256"] != prompt_hash:
                raise ValueError("Prompt replay differs from saved move")
            if on_decision is not None:
                on_decision(match, menu, expected)
            if isinstance(match, TradeMatch):
                match.restore_proposals(menu, decision)
            action = int(menu[decision["action_id"]])
        else:
            action = int(menu[0]) if source == "forced" else automatic(match, menu)
        match.play(action, source, menu, decision)
        if match.history[-1] != expected:
            raise ValueError("Saved game differs from deterministic replay")


def new_match(manifest, index, seat, net, arm="kimi"):
    if not manifest.get("domestic_trading"):
        return Match(manifest["split"], index, seat, net)
    head = (
        trade_game.load_head(RESULTS / manifest["trade_head"])
        if "trade_head" in manifest
        else None
    )
    cls = (
        direct.DirectTradeMatch
        if manifest.get("trade_protocol") == direct.PROTOCOL and arm != "ppo"
        else TradeMatch
    )
    match = cls(
        manifest["split"],
        index,
        seat,
        net,
        open_resources=manifest.get("open_resources", False),
        trade_head=head,
    )
    match.ppo_opening = manifest.get("opening_controller") == "ppo"
    match.trade_board_preview = manifest.get("board_preview") == trade_board_planner.VERSION
    if match.trade_board_preview:
        match.guide = trade_board_planner.GUIDE
    return match


def play(board, seat, arm, manifest, net, out):
    path = out / arm / f"board-{board['index']}-seat-{seat + 1}.json"
    match = new_match(manifest, board["index"], seat, net, arm)
    if match.fingerprint != board["sha256"] or match.episode != board["episodes"][seat]:
        raise ValueError("Game seed differs from the panel")
    if path.exists():
        replay(match, arm, read(path)["moves"])
    while not match.finished():
        menu = match.menu()
        source = source_for(match, arm, menu)
        if source == "forced":
            action, decision = int(menu[0]), None
        elif source in ("ppo", "heuristic", "trade_ppo"):
            action, decision = automatic(match, menu), None
        else:
            decision = decide(arm, match, menu, out, manifest["llms"][arm])
            action = int(menu[decision["action_id"]])
        match.play(action, source, menu, decision)
        if decision is not None:
            atomic(path, dict(status="running", moves=match.history))
    s = match.state
    winning_seat = winner(s)
    if isinstance(match, TradeMatch):
        winning_seat = match.table.winner() if match.table.winner() >= 0 else None
    result = dict(
        arm=arm,
        board=board["index"],
        seat=seat + 1,
        winner=winning_seat + 1 if winning_seat is not None else None,
        board_sha256=match.fingerprint,
        episode_seed=match.episode,
        turns=int(s["turns"]),
        points=(s["vp"] + s["dev"][:, 4]).tolist(),
    )
    atomic(
        path,
        dict(
            status="complete" if result["winner"] is not None else "truncated",
            result=result,
            moves=match.history,
        ),
    )
    return result


def summarize(out, manifest):
    expected = {
        (b["index"], p + 1)
        for b in manifest["boards"]
        for p in b.get("seats", manifest["seats"])
    }
    results, arms = {}, {}
    for arm in ("kimi", "qwen", "ppo"):
        rows = {}
        decisions = []
        for path in sorted((out / arm).glob("board-*-seat-*.json")):
            saved = read(path)
            if saved["status"] == "running":
                continue
            row = saved["result"]
            rows[row["board"], row["seat"]] = row
            decisions.extend(
                move["decision"] for move in saved["moves"] if "decision" in move
            )
        results[arm] = rows
        wins = sum(row["winner"] == row["seat"] for row in rows.values())
        completed = sum(row["winner"] is not None for row in rows.values())
        arms[arm] = dict(
            scheduled=len(expected),
            completed=completed,
            truncated=len(rows) - completed,
            pending=len(expected - rows.keys()),
            wins=wins,
            terminal_win_rate=wins / completed if completed else None,
            wins_per_scheduled=wins / len(expected)
            if rows.keys() == expected
            else None,
            mean_points=round(
                statistics.mean(
                    row["points"][row["seat"] - 1] for row in rows.values()
                ),
                2,
            )
            if rows
            else None,
            decisions=len(decisions),
            decisions_with_tool=sum(
                any("error" not in tool["result"] for tool in d["tools"])
                for d in decisions
            ),
            invalid_rounds=sum(
                r["kind"] not in ("action", "calls")
                for d in decisions
                for r in d["rounds"]
            ),
            median_decision_seconds=statistics.median(
                d["elapsed_seconds"] for d in decisions
            )
            if decisions
            else None,
        )
    pairs = []
    chance_prefixes_match = True
    for board, seat in sorted(results["kimi"].keys() & results["qwen"].keys()):
        k, q = results["kimi"][board, seat], results["qwen"][board, seat]
        if (k["board_sha256"], k["episode_seed"]) != (
            q["board_sha256"],
            q["episode_seed"],
        ):
            raise ValueError("Mismatched board or episode seed across inference arms")
        files = [
            read(out / arm / f"board-{board}-seat-{seat}.json")
            for arm in ("kimi", "qwen")
        ]
        for action in (l.ROLL, l.BUY):
            a, b = (
                [m["chance"] for m in f["moves"] if m["action"] == action]
                for f in files
            )
            n = min(len(a), len(b))
            chance_prefixes_match &= a[:n] == b[:n]
        if k["winner"] is not None and q["winner"] is not None:
            pairs.append(
                dict(
                    board=board,
                    seat=seat,
                    kimi_win=k["winner"] == seat,
                    qwen_win=q["winner"] == seat,
                    kimi_points=k["points"][seat - 1],
                    qwen_points=q["points"][seat - 1],
                )
            )
    if not chance_prefixes_match:
        raise ValueError("Paired dice or development-deck streams diverged")
    summary = dict(
        arms=arms,
        matched_terminal_pairs=len(pairs),
        kimi_only_wins=sum(p["kimi_win"] and not p["qwen_win"] for p in pairs),
        qwen_only_wins=sum(p["qwen_win"] and not p["kimi_win"] for p in pairs),
        fixtures=pairs,
    )
    atomic(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("prepare", "kimi", "qwen", "ppo", "report"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--trading",
        action="store_true",
        help="Enable visible resource hands, frozen PPO trading opponents, and exact domestic offers",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 21), default=20)
    args = parser.parse_args()
    out = (
        args.out
        or (RESULTS / "four-player-llm-trading-v2" if args.trading else DEFAULT_OUT)
    ).resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, manifest = panel(args.trading)
    with (out / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = out / "manifest.json"
        if path.exists() and read(path) != manifest:
            raise ValueError(
                "Existing panel manifest differs. Choose a new --out directory."
            )
        atomic(path, manifest)
    if args.arm in ("prepare", "report"):
        with (out / ".summary.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            print(json.dumps(summarize(out, manifest), indent=2))
        return
    if args.arm == "kimi":
        try:
            sail.check_access([KIMI])
        except (URLError, TimeoutError) as exc:
            parser.exit(1, f"Could not access Sail: {exc}\n")
    if args.arm == "qwen":
        out.joinpath("requests").mkdir(exist_ok=True)
    if args.trading:
        trade_game.initialize()
    else:
        native.initialize()
    net = native.cached(checkpoint)
    with (
        writer(out / f".{args.arm}.lock"),
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        jobs = [
            pool.submit(play, board, seat, args.arm, manifest, net, out)
            for board in manifest["boards"]
            for seat in manifest["seats"]
        ]
        for job in as_completed(jobs):
            print(json.dumps(job.result()), flush=True)
    with (out / ".summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summarize(out, manifest)


if __name__ == "__main__":
    main()
