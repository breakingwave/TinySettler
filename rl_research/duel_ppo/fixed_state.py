"""Paired one-reply test of how the frozen duel student reads dense-return scores."""
import argparse
import gzip
import json
import time
from collections import Counter
from pathlib import Path

from rl_research.bc_dagger_stage1.core import stable_seed
from rl_research.catan_sft.qwen3_eval_games import parse_answer
from rl_research.procedural.protocol import atomic, digest, read, writer

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "rl_research/results/qwen3-duel-dense-ppo-v1/six-game-tool-check"
OUT = SOURCE.parent / "fixed-state-format-v1"
ARMS = ("raw", "labeled")


def annotated_request(req, scores):
    best = max(scores.values())
    best_ids = sorted(k for k, value in scores.items() if value == best)
    label = {"scope": "shown 12-turn scores with empty goals",
             "best_action_ids": best_ids,
             "gap_below_best_by_action_id": {k: round(best - v, 4) for k, v in sorted(scores.items())}}
    messages = req["messages"].copy()
    last = messages[-1]
    assert last["role"] == "tool"
    result = json.loads(last["content"])
    result["score_comparison"] = label
    messages[-1] = dict(last, content=json.dumps(result))
    return dict(req, messages=messages)


def panel():
    manifest = read(SOURCE / "manifest.json")
    requests = {}
    for path in (SOURCE / "requests").glob("*.request"):
        req = read(path)
        assert req["seed"] not in requests and digest(req) == path.stem
        requests[req["seed"]] = (path, req)
    rows, payloads = [], {}
    for f in manifest["fixtures"]:
        board, seat, panel_seed = f["board"], f["seat"], f["panel"]
        with gzip.open(SOURCE / f"{panel_seed}-{board}-seat{seat}.json.gz", "rt") as file:
            game = json.load(file)
        assert game["manifest"] == digest(manifest)
        for decision in game["trace"]["decisions"]:
            if len(decision["menu"]) < 3:
                continue
            calls = [c for rd in decision["rounds"] for c in rd["calls"]]
            scores = {}
            for c in calls:
                result, args = c["result"], c["arguments"]
                scores.update({int(k): v for k, v in result.get("all_legal_12_turn_dense_returns", {}).items()})
                if c["name"] == "evaluate_position" and args["first_action"] >= 0 and not args["goals"]:
                    scores[args["first_action"]] = result["expected_dense_return"]
            if len(set(scores.values())) < 2 or calls[0]["arguments"]["tentative"] not in scores:
                continue
            event = decision["event"]
            seed = stable_seed("qwen-heldout-sampling-v1", panel_seed, board, seat, event, len(decision["rounds"])-1) % 2**31
            path, raw = requests[seed]
            assert raw["count"] == len(decision["menu"]) and raw["adapter_digest"] == manifest["adapter"]
            assert raw["arm"] == "tuned" and raw["reasoning_budget"] == 512
            assert raw["last_round"] == decision["rounds"][-1]["final_constraint"]
            observed = [json.loads(m["content"]) for m in raw["messages"] if m["role"] == "tool"]
            assert observed == [c["result"] for c in calls]
            old_action = decision["chosen"]
            assert parse_answer(read(path.with_suffix(".reply"))["text"], raw["count"]) == ("action", old_action)
            variants = (raw, annotated_request(raw, scores))
            keys = {arm: digest(req) for arm, req in zip(ARMS, variants)}
            payloads.update(zip(keys.values(), variants))
            rows.append(dict(board=board, seat=seat, event=event, count=raw["count"],
                             scores={str(k): v for k, v in scores.items()},
                             best=[k for k,v in scores.items() if v == max(scores.values())],
                             archived_action=old_action, constrained=raw["last_round"], requests=keys))
    assert len(rows) == 175 and len(payloads) == 350
    assert sum(r["archived_action"] in r["best"] for r in rows) == 83
    return rows, payloads


def summarize(rows, spool):
    totals, per_board, choices = Counter(), {}, []
    for r in rows:
        hits = []
        pair = {}
        for arm, key in r["requests"].items():
            kind, action = parse_answer(read(spool / (key+".reply"))["text"], r["count"])
            hit = kind == "action" and action in r["best"]
            pair[arm] = {"kind": kind, "action": action if kind == "action" else None, "top": hit}
            totals[arm+"_top"] += hit
            totals[arm+"_"+kind] += 1
            hits.append(hit)
        totals["gained"] += hits == [False, True]
        totals["lost"] += hits == [True, False]
        totals["raw_reproduced_archived_action"] += pair["raw"]["action"] == r["archived_action"]
        board = per_board.setdefault(r["board"], Counter())
        board.update(states=1, raw_top=int(hits[0]), labeled_top=int(hits[1]))
        choices.append(dict(board=r["board"], seat=r["seat"], event=r["event"], **pair))
    result = dict(states=len(rows), totals=dict(totals), by_board=per_board, choices=choices)
    atomic(OUT / "summary.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "choices"}), flush=True)


def main(prepare, deadline):
    rows, payloads = panel()
    spec = dict(version=1, source=digest(read(SOURCE/"manifest.json")), states=rows)
    path = OUT / "panel.json"
    if path.exists() and digest(read(path)) != digest(spec):
        raise ValueError("Existing fixed-state panel differs")
    atomic(path, spec)
    print(f"Verified {len(rows)} paired states, {len(payloads)} distinct requests, 83 archived top choices", flush=True)
    if prepare:
        return
    spool = OUT / "requests"
    spool.mkdir(exist_ok=True)
    for start in range(0, len(rows), 12):
        keys = [key for row in rows[start:start+12] for key in row["requests"].values()]
        for key in keys:
            path = spool / (key+".request")
            if path.exists():
                assert read(path) == payloads[key]
            else:
                # Keep schema and conversation key order byte-equivalent to the raw control.
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payloads[key]))
                tmp.replace(path)
        while not all((spool / (key+".reply")).is_file() for key in keys):
            if time.time() >= deadline:
                raise TimeoutError("Fixed-state inference deadline")
            time.sleep(.2)
        print(f"Scored {min(start+12,len(rows))}/{len(rows)} pairs", flush=True)
    summarize(rows, spool)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--deadline", type=int, default=0)
    args = parser.parse_args()
    if not args.prepare and args.deadline <= time.time():
        parser.error("Use the Modal entry point for inference")
    OUT.mkdir(parents=True, exist_ok=True)
    with writer(OUT / "controller.lock"):
        main(args.prepare, args.deadline)
