"""Reconstruct tool-assisted teacher decisions from verified TinySettler games, offline."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

from rl_research.astra_duel import kimi_scenarios as policy, run as duel

PANEL_70 = 2026112203
PANEL_100 = 2026112204
SEEDS = (2026111901, 2026112102, 2026112201, 2026112202, PANEL_70)


def emit(f, data):
    f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


def score_index(out, board_count=70):
    from rl_research.astra_duel.kimi_fresh_panel import fixtures
    rows = []
    seeds = (*SEEDS, PANEL_100) if board_count == 100 else SEEDS
    for seed in seeds:
        folder = duel.RESULTS / f"evaluator-only-{seed}"
        panel = duel.read(folder / "results.json")
        manifest = panel["panel"]
        planned = sorted(fixtures(manifest))
        assert planned == sorted((g["board"], g["seat"]-1) for g in panel["games"])
        for g in panel["games"]:
            b,seat=g["board"],g["seat"]
            name=f"board-{b}-actor-kimi-seat-{seat-1}"
            if seed == duel.PANEL_SEED:
                trace_dir=duel.RESULTS/f"kimi-low-ppo-scenarios-v7-ppo-setup-board-{b}-seat-{seat}"
            else:
                trace_dir=duel.RESULTS/f"kimi-low-v7-fresh-{seed}"/name
            kp=trace_dir/(name+".json")
            ep=folder/f"board-{b}-actor-evaluator-seat-{seat-1}.json"
            for agent,path in (("kimi",kp),("evaluator",ep)):
                record=duel.read(path)
                assert (record[agent+"_points"],record["opponent_points"])==(g[agent],g[agent+"_opponent"])
                assert record["winner"] in (agent,"actor")
                assert record["identity"]["board_sha256"]==manifest["boards"][b-1]["sha256"]
                assert record["identity"]["checkpoint_sha256"]==duel.ACTOR_SHA
            rows.append(dict(panel_seed=seed,board=b,seat=seat,board_sha256=manifest["boards"][b-1]["sha256"],
                             kimi=g["kimi"],ppo_vs_kimi=g["kimi_opponent"],evaluator=g["evaluator"],
                             ppo_vs_evaluator=g["evaluator_opponent"],kimi_game=kp.relative_to(duel.ROOT),
                             evaluator_game=ep.relative_to(duel.ROOT)))
    assert len(rows)==board_count+20 and len({r["board_sha256"] for r in rows})==board_count
    out.mkdir(parents=True,exist_ok=True)
    path=out/"matched-scores.csv"
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return path


def board_splits(include_extension=False):
    split = {}
    allocations = [(PANEL_70, [(0, 4, 3), (1, 3, 4)])]
    if include_extension:
        allocations.append((PANEL_100, [(0, 1, 2), (1, 2, 1)]))
    for seed, counts in allocations:
        m = duel.read(duel.RESULTS / f"fixed-panel-{seed}/boards.json")
        for seat, valid, test in counts:
            shas = [m["boards"][x["board"] - 1]["sha256"] for x in m["fixtures"] if x["seat"] == seat]
            ordered = sorted(shas, key=lambda s: hashlib.sha256(("qwen-sft-split-v1/" + s).encode()).digest())
            split.update(dict.fromkeys(ordered[:valid], "validation"))
            split.update(dict.fromkeys(ordered[valid:valid+test], "test"))
    return split


def saved_rollouts(seed):
    panel=duel.RESULTS/f"evaluator-only-{seed}"
    path=panel/"paired-continuations/positions.csv"
    if not path.is_file():
        return {}
    with (panel/"matched-decisions.csv").open() as f:
        moves={(r["board"],r["seat"],r["event"]):r for r in csv.DictReader(f) if r["same"]=="False"}
    result={}
    with path.open() as f:
        for row in csv.DictReader(f):
            key=tuple(row[k] for k in ("board","seat","event"))
            reference=moves.pop(key)
            assert row["kimi"]==reference["kimi"] and row["evaluator"]==reference["evaluator"]
            counts={k:int(row[k]) for k in ("kimi_only","evaluator_only","both_win","both_lose")}
            assert sum(counts.values())==512
            result[tuple(map(int,key))]=(int(reference["kimi_code"]),int(reference["evaluator_code"]),counts)
    assert not moves
    return result


def conversation(row, prompt, replies, stats):
    messages = [dict(role="user", content=prompt)]
    calls = iter(row["planning"])
    tools = None
    for rid in row["response_ids"]:
        resp = replies[rid]
        if resp["status"] != "completed":
            stats["noncompleted_receipts"] += 1
            continue
        schemas = [dict(type="function", function={k:t[k] for k in ("name","description","parameters")})
                   for t in resp["tools"]]
        if tools is None:
            tools = schemas
        assert schemas == tools
        items = resp["output"]
        reasoning = "\n".join(p["text"] for t in items if t["type"] == "reasoning"
                              for p in t.get("content", []) if p["type"] == "reasoning_text")
        msg = dict(role="assistant", content="", reasoning_content=reasoning)
        raw_calls = [t for t in items if t["type"] == "function_call"]
        if raw_calls:
            msg["tool_calls"] = []
            results = []
            for c in raw_calls:
                record = next(calls)
                args = json.loads(c["arguments"])
                assert (record["response_id"], record["tool"], record["arguments"]) == (rid,c["name"],args)
                msg["tool_calls"].append(dict(id=c["call_id"],type="function",
                                              function=dict(name=c["name"],arguments=args)))
                results.append(dict(role="tool",tool_call_id=c["call_id"],name=c["name"],
                                    content=json.dumps(record["result"])))
            messages.extend([msg, *results])
            stats["tool_calls"] += len(results)
        elif rid == row["response_id"]:
            raw = "".join(p["text"] for t in items if t["type"] == "message"
                          for p in t["content"] if p["type"] == "output_text")
            parsed = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
            assert parsed == {"actionId":row["actionId"]}
            msg["content"] = json.dumps(parsed,separators=(",",":"))
            messages.append(msg)
        else:
            # This is the only user message the agent appends after an invalid final reply.
            messages.append(dict(role="user",content="Submit the final move as JSON, or call a planning tool."))
            stats["invalid_replies_skipped"] += 1
    assert next(calls,None) is None and messages[-1]["role"] == "assistant" and messages[-1]["content"]
    stats["assistant_replies"] += sum(m["role"]=="assistant" for m in messages)
    stats["decisions_with_reasoning"] += any(m.get("reasoning_content") for m in messages)
    return messages,tools


def export(out, scores_path):
    with scores_path.open() as f:
        scores = list(csv.DictReader(f))
    splits = board_splits(any(int(r["panel_seed"]) == PANEL_100 for r in scores))
    engine = duel.Backend("cpu")
    duel.torch.set_num_threads(1)
    rules = duel.rules_text()
    out.mkdir(exist_ok=True,parents=True)
    shared = out/"conversations"
    shared.mkdir(exist_ok=True)
    by_sha = {}; seen = set(); stats = Counter()
    splitstats = {s:Counter() for s in ("train","validation","test")}
    with ExitStack() as stack:
        streams={s:stack.enter_context(gzip.open(shared/(s+".jsonl.gz"),"wt",compresslevel=3)) for s in splitstats}
        annotations=stack.enter_context(gzip.open(out/"rollout-labels.jsonl.gz","wt"))
        for seed, fixtures in groupby(sorted(scores,key=lambda x:int(x["panel_seed"])),lambda x:int(x["panel_seed"])):
            rollouts=saved_rollouts(seed)
            manifest = duel.read(duel.RESULTS/f"evaluator-only-{seed}/results.json")["panel"]
            _,boards,entries=duel.actor_and_boards(seed,len(manifest["boards"]))
            assert entries==manifest["boards"]
            for fixture in fixtures:
                b,s=int(fixture["board"]),int(fixture["seat"])-1
                board=boards[b-1];sha=board.sha;split=splits.get(sha,"train")
                assert sha==fixture["board_sha256"] and (sha,s) not in seen
                seen.add((sha,s)); by_sha[sha]=split
                m=duel.Match(board,engine,s,"actor",player="kimi",player_settings=manifest["settings"])
                path=duel.ROOT/fixture["kimi_game"]; game=duel.read(path)
                replies={r["id"]:r for r in (duel.read(f) for f in (path.parent/"responses").glob("*.json"))}
                for i,row in enumerate(game["moves"]):
                    legal=m.legal()
                    if row["source"]=="kimi":
                        assert list(legal)==row["menu"] and row["menu"][row["actionId"]]==row["move"]
                        raw=duel.game_prompt(rules,m,legal)
                        prompt=policy.planning_text(raw,row["immediate_build_trades"])
                        assert duel.digest(raw)==row["prompt_sha256"] and duel.digest(prompt)==row["planning_prompt_sha256"]
                        messages,tools=conversation(row,prompt,replies,stats)
                        decision_id=f"{seed}-{b}-{s+1}-{i+1}"
                        annotation=rollouts.pop((b,s+1,i+1),None)
                        if annotation is not None:
                            chosen,alt,counts=annotation
                            assert chosen==row["move"] and alt in legal
                            emit(annotations,dict(id=decision_id,split=split,kimi_action_id=row["actionId"],
                                                  evaluator_action_id=row["menu"].index(alt),**counts))
                            stats["paired_rollout_labels"]+=1
                        emit(streams[split],dict(id=decision_id,board_sha256=sha,
                             panel_seed=seed,board=b,seat=s+1,event=i+1,turn=row["turn"],messages=messages,tools=tools))
                        splitstats[split]["decisions"]+=1
                    extra={k:v for k,v in row.items() if k not in {"menu","chance","turn","source","seat","move"}}
                    assert m.play(row["move"],row["source"],legal,extra)==row
                assert m.record()==game
                splitstats[split]["games"]+=1
            assert not rollouts
    for split, count in Counter(by_sha.values()).items():
        splitstats[split]["boards"]=count
    (out/"splits.json").write_text(json.dumps(by_sha,sort_keys=True,indent=2)+"\n")
    (out/"corpus.json").write_text(json.dumps(dict(splits=splitstats,totals=stats),indent=2)+"\n")
    print(splitstats,stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--board-count",type=int,choices=(70,100),default=70)
    parser.add_argument("--scores",type=Path,help="Use a preverified score index instead of rebuilding the fixed release.")
    args=parser.parse_args()
    out = args.out or duel.RESULTS / f"qwen-catan-sft-{args.board_count}-boards"
    export(out,args.scores or score_index(out,args.board_count))
