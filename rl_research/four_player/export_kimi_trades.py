"""Replay Kimi and PPO games, verify provider traffic, and export Qwen3 assistant targets."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

from rl_research.procedural.protocol import atomic, read, sha, writer
from . import collect_kimi_trades as collector
from . import llm_panel as panel
from . import trade_game as g
from . import direct_trade as direct
from .llm_game import PHASES

RETRY = "Submit the final move as JSON, or call a planning tool."
MODEL = "Qwen3-1.7B"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def response_text(reply):
    return "".join(
        p["text"]
        for item in reply.get("output", [])
        if item["type"] == "message"
        for p in item["content"]
        if p["type"] == "output_text"
    )


def chat_at_root(match, menu, move, out, seen, stats):
    decision = move["decision"]
    prompt = match.prompt(menu)
    wire = [dict(role="user", content=prompt)]
    messages = wire.copy()
    w = match.table.window
    role = w.role if w else "board"
    legal_before = [(i, match.label(a, match.seat)) for i, a in enumerate(menu)]
    evaluator, tools = panel.decision_tools(match, menu)
    completed_deal = isinstance(evaluator, direct.CompletedDealEvaluator)
    direct_move = completed_deal and bool(match.direct_role)
    if direct_move:
        for a in match.options:
            if a.kind in ("offer", "counter"):
                delta = a.delta if role == "offer" else tuple(-v for v in a.delta)
                require(
                    direct.funded_partners(match.table, delta),
                    "Displayed suggestion is unpayable",
                )
                stats["suggestions_checked"] += 1
    evidence = iter(decision["tools"])
    round_refs = []
    evaluated_offers = set()
    evaluated_deals = set()
    exact_action = None
    for i, receipt in enumerate(decision["rounds"]):
        key = receipt["request"]
        body = read(out / "kimi-requests" / (key + ".json"))
        reply = read(out / "kimi-receipts" / (key + ".json"))
        identity = panel.round_identity(match, i)
        require(
            panel.digest(json.dumps([identity, body], sort_keys=True)) == key,
            "Request hash mismatch",
        )
        require(
            reply["id"] == receipt["response_id"] and reply["id"] not in seen,
            "Invalid or repeated response ID",
        )
        require(
            reply["model"] == body["model"] == panel.KIMI
            and reply["usage"] == receipt["usage"],
            "Provider receipt mismatch",
        )
        require(
            body["input"] == wire and body.get("tools", []) == tools,
            "Replay differs from the teacher's input",
        )
        seen.add(reply["id"])
        round_refs.append(key)
        kind = receipt["kind"]
        if kind not in ("calls", "action", "trade"):
            if direct_move:
                text = response_text(reply) if reply["status"] == "completed" else ""
                invalid, parsed = panel.read_answer(text, len(menu), True)
                reason = "Return a legal trade action as JSON using your perspective and both visible hands."
                if invalid == "trade":
                    try:
                        match.resolve_direct(menu, parsed)
                    except ValueError as exc:
                        invalid = "invalid_trade"
                        reason = str(exc) + " " + reason
                    else:
                        raise ValueError("Legal trade incorrectly recorded as rejected")
                elif invalid == "calls":
                    invalid = "invalid_tool_format"  # Text tool syntax is not a native Sail call.
                require(
                    invalid == kind and reason == receipt["retry"],
                    "Incorrect rejected trade or retry message",
                )
            retry = dict(role="user", content=receipt.get("retry", RETRY))
            wire.append(retry)
            messages.append(retry)
            stats["invalid_rounds"] += 1
            continue
        require(reply["status"] == "completed", "Missing completed response")
        items = reply["output"]
        reasoning = "\n".join(
            p["text"]
            for t in items
            if t["type"] == "reasoning"
            for p in t.get("content", [])
            if p["type"] == "reasoning_text"
        )
        assistant = dict(role="assistant", content="", reasoning_content=reasoning)
        messages.append(assistant)
        if kind in ("action", "trade"):
            raw = response_text(reply)
            actual_kind, answer = panel.read_answer(raw, len(menu), direct_move)
            require(
                actual_kind == kind and i == len(decision["rounds"]) - 1,
                "Invalid final response",
            )
            if kind == "trade":
                require(
                    answer == decision["trade_action"],
                    "Provider and saved direct trade differ",
                )
                idx = match.resolve_direct(menu, answer)
                exact_action = answer
                target = answer
            else:
                idx = answer
                target = {"actionId": idx}
            require(idx == decision["action_id"], "Incorrect final action")
            assistant["content"] = json.dumps(target, separators=(",", ":"))
            continue
        calls = [item for item in items if item["type"] == "function_call"]
        require(calls, "Missing provider function calls")
        assistant["tool_calls"] = []
        outputs = []
        wire.extend(calls)
        for j, call in enumerate(calls):
            recorded = next(evidence)
            try:
                args = json.loads(call["arguments"])
            except ValueError:
                args = None
            name = call["name"]
            require(
                name == recorded["name"] and args == recorded["arguments"],
                "Incorrect tool name or arguments",
            )
            if j >= 8:
                actual = {
                    "error": "At most eight tool calls can be evaluated per round"
                }
            elif isinstance(args, dict):
                actual = evaluator.call(name, args)
            else:
                actual = {"error": "Arguments must be a JSON object"}
            require(
                actual == recorded["result"], "Tool result failed independent replay"
            )
            if name == "evaluate_trade":
                stats["trade_tool_calls"] += 1
            if "error" in actual:
                assistant["trainable"] = False
                stats["tool_errors"] += 1
                if name == "evaluate_trade":
                    stats["trade_tool_errors"] += 1
            elif completed_deal and name == "evaluate_trade":
                pairs = evaluator.last_pairs
                require(
                    pairs == recorded["paired_winners"],
                    "Completed-deal rollout replay mismatch",
                )
                n = actual["paired_games"]
                require(
                    sum(s["without"] for s in actual["simulated_wins"]) == n
                    and sum(s["with_deal"] for s in actual["simulated_wins"]) == n,
                    "Seat win counts do not sum to completed pairs",
                )
                stats["valid_trade_calls"] += 1
                stats["valid_preview_" + role] += 1
                stats["completed_deal_pairs"] += n
                focal = actual["simulated_wins"][match.seat]
                stats["nonzero_focal_estimates"] += int(
                    focal["without"] != focal["with_deal"]
                )
                evaluated_deals.add(
                    (
                        args["partner"] - 1,
                        panel.et.card_delta(args["give"], args["receive"]),
                    )
                )
            elif name == "evaluate_trade":
                idx = actual["actionId"]
                simulation = evaluator.diagnostics[idx]
                require(
                    simulation == recorded["simulation"],
                    "Trade simulation failed replay",
                )
                evaluated_offers.add(idx)
                stats["valid_trade_calls"] += 1
                resolved = {
                    seat["seat"]
                    for seat in simulation["seats"]
                    if seat["direction"] != "unresolved"
                }
                if not resolved:
                    stats["trade_estimates_unresolved_all_seats"] += 1
                elif match.seat + 1 in resolved:
                    stats["trade_estimates_resolved_for_kimi"] += 1
            stats["tool_calls"] += 1
            cid, content = call["call_id"], json.dumps(actual)
            assistant["tool_calls"].append(
                dict(
                    type="function",
                    id=cid,
                    function=dict(
                        name=name,
                        arguments=args if isinstance(args, dict) else call["arguments"],
                    ),
                )
            )
            messages.append(
                dict(role="tool", name=name, tool_call_id=cid, content=content)
            )
            outputs.append(
                dict(type="function_call_output", call_id=cid, output=content)
            )
        wire.extend(outputs)
    require(
        next(evidence, None) is None
        and messages[-1]["role"] == "assistant"
        and messages[-1]["content"],
        "Incomplete decision",
    )
    require(list(map(int, menu)) == move["menu"], "Expanded legal menu differs")
    selected = decision["action_id"]
    if direct_move:
        require(
            exact_action is not None and exact_action["action"] == move["kind"],
            "Missing exact action",
        )
        if move["kind"] in ("offer", "counter"):
            delta = panel.et.card_delta(exact_action["give"], exact_action["receive"])
            stored = delta if role == "offer" else tuple(-v for v in delta)
            require(
                list(stored) == move["terms"], "Exact terms differ from executed trade"
            )
            require(
                direct.funded_partners(match.table, delta),
                "No partner could fund sent terms",
            )
            stats["direct_" + move["kind"] + "s"] += 1
    if evaluated_deals:
        stats["trade_tool_decisions"] += 1
        option = match.options[selected]
        if option.kind in ("offer", "counter", "accept", "confirm"):
            delta = tuple(-v for v in option.delta) if role == "reply" else option.delta
            stats["evaluated_terms_chosen"] += int(
                any(
                    terms == delta and (role != "confirm" or partner == option.partner)
                    for partner, terms in evaluated_deals
                )
            )
    if evaluated_offers:
        stats["trade_tool_decisions"] += 1
        if selected in evaluated_offers:
            stats["evaluated_terms_chosen"] += 1
    if role == "offer":
        stats["custom_terms_registered"] += len(menu) - len(legal_before)
        stats["custom_offers_sent"] += int(selected >= len(legal_before))
    elif direct_move and role == "reply":
        stats["custom_counters_sent"] += int(selected >= len(legal_before))
    normalized_tools = [
        dict(
            type="function",
            function={k: t[k] for k in ("name", "description", "parameters")},
        )
        for t in tools
    ]
    stats[role + "_decisions"] += 1
    if role == "board" and int(match.state["prompt"]) < 2:
        stats["opening_decisions"] += 1
    if w:
        stats["action_" + move["kind"]] += 1
    stats["assistant_targets"] += sum(
        m["role"] == "assistant" and m.get("trainable", True) for m in messages
    )
    return dict(
        role=role,
        phase=PHASES[int(match.state["prompt"])],
        messages=messages,
        tools=normalized_tools,
        legal_before=legal_before,
        legal_after=[(i, match.label(a, match.seat)) for i, a in enumerate(menu)],
        selected_action_id=selected,
        requests=round_refs,
        prompt_sha256=decision["prompt_sha256"],
        **({"trade_action": exact_action} if direct_move else {}),
    )


def audit_game(job):
    out, manifest, board, seat, shards, arms = job
    fname = f"board-{board['index']}-seat-{seat + 1}"
    stats = Counter()
    seen = set()
    decisions = Counter()
    identifiers = []
    outcomes = {}
    results = {}
    chance = {}
    for arm in arms:
        saved = read(out / arm / (fname + ".json"))
        require(
            saved["status"] in ("complete", "truncated"), f"{arm}/{fname} is incomplete"
        )
        m = panel.new_match(manifest, board["index"], seat, g.BOARD_NET, arm)
        require(
            m.table.open_resources and m.table.trade_head is not None,
            "Wrong opponent or visibility",
        )
        require(
            m.fingerprint == board["sha256"] and m.episode == board["episodes"][seat],
            "Fixture mismatch",
        )

        def record(match, menu, move):
            row = chat_at_root(match, menu, move, out, seen, stats)
            event = len(match.history)
            prefix = manifest["split"]
            if "trade_protocol" in manifest:
                prefix += "-" + manifest["trade_protocol"]
            row_id = f"{prefix}-b{board['index']}-s{seat + 1}-e{event}"
            row.update(
                id=row_id,
                split=board["partition"],
                board_sha256=m.fingerprint,
                board=board["index"],
                episode=m.episode,
                seat=seat + 1,
                turn=int(m.state["turns"]),
                event=event,
            )
            shard.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            identifiers.extend(row["requests"])
            decisions[row["role"]] += 1

        if arm == "kimi":
            with gzip.open(shards / (fname + ".jsonl.gz"), "wt") as shard:
                panel.replay(m, arm, saved["moves"], on_decision=record)
        else:
            panel.replay(m, arm, saved["moves"])
        require(m.finished(), "Game ended before its terminal or truncation condition")
        if manifest.get("opening_controller") == "ppo" and arm == "kimi":
            setup = saved["moves"][:16]
            require(len(setup) == 16 and all(move["source"] in ("ppo", "forced") and "decision" not in move for move in setup), "Opening contains a language-model decision")
            require(not decisions["opening"], "Opening decision entered the teacher export")
        winner = m.table.winner()
        result = saved["result"]
        require(
            result["winner"] == (winner + 1 if winner >= 0 else None)
            and result["points"] == (m.state["vp"] + m.state["dev"][:, 4]).tolist()
            and result["turns"] == int(m.state["turns"])
            and result["board_sha256"] == m.fingerprint
            and result["episode_seed"] == m.episode
            and result["seat"] == seat + 1
            and result["board"] == board["index"],
            f"{arm}/{fname}: final result mismatch",
        )
        outcomes[arm] = result["winner"]
        results[arm] = dict(turns=result["turns"], points=result["points"])
        chance[arm] = [
            [v["chance"] for v in m.history if v["action"] == k]
            for k in (g.l.ROLL, g.l.BUY)
        ]
        if arm == "kimi":
            for move in m.history:
                if move["action"] != "trade":
                    continue
                if move["kind"] == "offer":
                    original = move["terms"]
                if move["kind"] == "confirm":
                    if seat in (move["seat"], move["partner"]):
                        stats[
                            "completed_as_proposer"
                            if move["seat"] == seat
                            else "completed_as_recipient"
                        ] += 1
                        stats[
                            "closed_original"
                            if move["terms"] == original
                            else "closed_counter"
                        ] += 1
    if "ppo" in chance:
        for a, b in zip(chance["kimi"], chance["ppo"], strict=True):
            n = min(len(a), len(b))
            require(a[:n] == b[:n], "Unmatched dice/deck streams")
    return dict(
        fixture=fname,
        partition=board["partition"],
        board=board["index"],
        board_sha256=board["sha256"],
        episode_seed=board["episodes"][seat],
        seat=seat + 1,
        outcomes=outcomes,
        results=results,
        counts=dict(stats),
        decisions=sum(decisions.values()),
        requests=identifiers,
        response_ids=sorted(seen),
    )


def usage_of(reply, rates):
    u = reply["usage"]
    total = u["input_tokens"]
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
    generated = u["output_tokens"]
    require(0 <= cached <= total and generated >= 0, "Unusable billing counters")
    return Counter(
        input_tokens=total,
        cached_input_tokens=cached,
        output_tokens=generated,
        requests=1,
        usd=(
            (total - cached) * rates["input"]
            + cached * rates["cached_input"]
            + generated * rates["output"]
        )
        / 1e6,
    )


def export(out, stage, workers, finished_only=False):
    manifest = read(out / "manifest.json")
    price = read(out / "pricing.json")
    rates = price["usd_per_million"]
    queues_file = out / "pricing-by-tier.json"
    queue_rates = read(queues_file) if queues_file.exists() else {price["tier"]: rates}
    require(queue_rates[price["tier"]] == rates, "Default queue tariff changed")
    require(
        price["model"] == panel.KIMI
        and price["tier"] == panel.sail.CONFIG["service_tier"],
        "Wrong tariff",
    )
    current = {
        name: sha(Path(__file__).with_name(name)) for name in manifest["harness_sha256"]
    }
    if current != manifest["harness_sha256"]:
        archive = out / ("source-v2.zip" if "trade_protocol" in manifest else "source-v1.zip")
        require(
            archive.is_file(),
            "Collector source has changed",
        )
        with zipfile.ZipFile(archive) as snapshot:
            for name, digest in manifest["harness_sha256"].items():
                source = snapshot.read("rl_research/four_player/" + name)
                require(
                    hashlib.sha256(source).hexdigest() == digest,
                    "Historical source differs: " + name,
                )
    require(
        sha(panel.RESULTS / manifest["checkpoint"])
        == manifest["checkpoint_sha256"]
        == g.BOARD_HASH
        and sha(panel.RESULTS / manifest["trade_head"])
        == manifest["trade_head_sha256"],
        "Checkpoint changed",
    )
    shards = stage / "shards"
    shards.mkdir()
    arms = ("kimi", "ppo") if any((out / "ppo").glob("board-*.json")) else ("kimi",)
    jobs = [
        (out, manifest, b, s, shards, arms)
        for b in manifest["boards"]
        for s in b["seats"]
    ]
    scheduled = len(jobs)
    if finished_only:
        selected = []
        for job in jobs:
            board, seat = job[2:4]
            saved = out / "kimi" / f"board-{board['index']}-seat-{seat + 1}.json"
            if saved.is_file() and read(saved)["status"] in ("complete", "truncated"):
                selected.append(job)
        jobs = selected
        require(bool(jobs), "No finished games to export")
    require(
        len({b["sha256"] for b in manifest["boards"]}) == len(manifest["boards"]),
        "Board partition overlap",
    )
    with ProcessPoolExecutor(workers, initializer=g.initialize) as pool:
        games = list(pool.map(audit_game, jobs))
    conv = stage / "conversations"
    conv.mkdir()
    partitions = sorted({g["partition"] for g in games})
    counts, coverage_games, usage = Counter(), Counter(), Counter()
    ids, keys = set(), set()
    wins = Counter()
    with ExitStack() as stack:
        streams = {
            s: stack.enter_context(
                gzip.open(conv / (s + ".jsonl.gz"), "wb", compresslevel=2)
            )
            for s in partitions
        }
        for game in games:
            shard = shards / (game["fixture"] + ".jsonl.gz")
            with gzip.open(shard, "rb") as f:
                for line in f:
                    streams[game["partition"]].write(line)
            shard.unlink()
            for arm, w in game["outcomes"].items():
                wins[arm + "_wins"] += int(w == game["seat"])
                wins[arm + "_truncated"] += int(w is None)
            if "ppo" in game["outcomes"]:
                kr, pr = game["outcomes"]["kimi"], game["outcomes"]["ppo"]
                wins["paired_control_games"] += 1
                wins["kimi_only"] += int(kr == game["seat"] and pr != game["seat"])
                wins["ppo_only"] += int(pr == game["seat"] and kr != game["seat"])
            gu = Counter()
            queues = {}
            for key in game.pop("requests"):
                require(key not in keys, "Reused request across observations")
                keys.add(key)
                queue = read(out / "kimi-requests" / (key + ".json"))["service_tier"]
                receipt = read(out / "kimi-receipts" / (key + ".json"))
                require(queue in queue_rates, "Missing queue tariff")
                charge = usage_of(receipt, queue_rates[queue])
                gu.update(charge)
                queues.setdefault(queue, Counter()).update(charge)
            game_ids = game.pop("response_ids")
            require(
                not ids.intersection(game_ids) and len(game_ids) == gu["requests"],
                "Duplicate provider receipt",
            )
            ids.update(game_ids)
            game["usage"] = dict(gu)
            game["usage_by_queue"] = {q: dict(u) for q,u in queues.items()}
            usage.update(gu)
            counts.update(game["counts"])
            coverage_games.update(k for k, n in game["counts"].items() if n > 0)
            if game["counts"].get("completed_as_proposer") or game["counts"].get(
                "completed_as_recipient"
            ):
                coverage_games["completed_trade_involving_kimi"] += 1
    shards.rmdir()
    # Account for any paid but unused saved receipts separately.
    unused = Counter()
    for f in (out / "kimi-receipts").glob("*.json"):
        if f.stem not in keys:
            r = read(f)
            require(r["id"] not in ids, "Repeated provider receipt")
            ids.add(r["id"])
            queue = read(out / "kimi-requests" / f.name)["service_tier"]
            unused.update(usage_of(r, queue_rates[queue]))
    total_usd = usage["usd"] + unused["usd"]
    atomic(stage / "games.json", games)
    summary = dict(
        boards=len({g["board"] for g in games}),
        scheduled_boards=len(manifest["boards"]),
        scheduled_games=scheduled,
        games=len(games),
        wins=dict(wins),
        counts=dict(counts),
        games_with_event=dict(coverage_games),
        teacher_decisions=sum(g["decisions"] for g in games),
        usage=dict(usage),
        unused_receipts=dict(unused),
        pilot_or_corpus_usd=total_usd,
        projected_480_usd=480 * total_usd / len(games),
        rate_card=price,
        prices_by_queue=queue_rates,
        fixture_manifest_sha256=sha(out / "manifest.json"),
        trade_protocol=manifest.get("trade_protocol", "menu-trades-v1"),
        replay_source_sha256=current,
    )
    atomic(stage / "summary.json", summary)
    return summary, partitions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=collector.default_out("pilot"))
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    ap.add_argument("--local-tokenizers", type=Path)
    ap.add_argument("--finished-only", action="store_true", help="Export finished fixtures after a budget stop")
    ap.add_argument(
        "--tokenizer-python",
        type=Path,
        default=panel.RESULTS.parents[1] / ".venv-qwen-duel/bin/python",
    )
    args = ap.parse_args()
    out = args.run.resolve()
    with (
        writer(out / ".export.lock"),
        tempfile.TemporaryDirectory(dir=out, prefix=".export-") as tmp,
    ):
        stage = Path(tmp)
        summary, splits = export(out, stage, args.workers, args.finished_only)
        command = [
            str(args.tokenizer_python),
            "-m",
            "rl_research.catan_sft.tokenize_chats",
            "--out",
            str(stage),
            "--model",
            MODEL,
            "--splits",
            *splits,
        ]
        if args.local_tokenizers:
            command.extend(["--local-tokenizers", str(args.local_tokenizers)])
        subprocess.run(command, check=True)
        token_stats = read(stage / MODEL / "stats.json")
        check = token_stats["splits"]
        require(
            sum(s["rows"] for s in check.values())
            == summary["counts"]["assistant_targets"]
            and sum(s["decisions"] for s in check.values())
            == summary["teacher_decisions"]
            and all(s["max_length"] <= 40960 for s in check.values()),
            "Tokenizer verification failed",
        )
        summary["tokenization"] = token_stats
        summary["exporter_sha256"] = sha(Path(__file__))
        summary["tokenizer_script_sha256"] = sha(
            Path(__file__).resolve().parents[1] / "catan_sft" / "tokenize_chats.py"
        )
        atomic(stage / "summary.json", summary)
        files = sorted(f for f in stage.rglob("*") if f.is_file())
        (stage / "SHA256SUMS").write_text(
            "".join(f"{sha(f)}  {f.relative_to(stage)}\n" for f in files)
        )
        dest = out / "qwen3-export"
        if not dest.exists():
            stage.rename(dest)
        else:
            for f in [*files, stage / "SHA256SUMS"]:
                target = dest / f.relative_to(stage)
                target.parent.mkdir(exist_ok=True, parents=True)
                f.replace(target)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
