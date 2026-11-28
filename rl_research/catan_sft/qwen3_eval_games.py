"""Run and replay-verify archived test fixtures; use Modal only for student completions."""
import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from rl_research.astra_duel import evaluator_panel, kimi_scenarios as tools, run as duel
from .qwen3_train import MODEL, REVISION

DATA = duel.RESULTS / "qwen-catan-sft-100-boards"
PANEL = os.environ.get("QWEN_SPEED_PANEL")
OUT = (duel.RESULTS / "qwen3-speed-panel-20261122" / PANEL if PANEL
       else duel.RESULTS / "qwen3-heldout-20261122")
WEIGHTS = duel.RESULTS / "qwen3-modal-full-20261122/adapter/adapter_model.safetensors"
STUDENT = os.environ.get("QWEN_300_STUDENT")
if STUDENT:
    from . import heldout_300
    MODEL, REVISION, _ = heldout_300.STUDENTS[STUDENT]
    OUT = heldout_300.OUT / STUDENT
    WEIGHTS = heldout_300.TRAINED / STUDENT / "adapter/adapter_model.safetensors"
    DATA = heldout_300.RELEASE
    PANEL = "fast512"
LIMIT = 16384
RETRY = "Submit the final move as JSON, or call a planning tool."


def fixtures():
    if STUDENT:
        return heldout_300.fixtures()
    split = duel.read(DATA / "splits.json")
    with (DATA / "matched-scores.csv").open() as stream:
        source = list(csv.DictReader(stream))
    if PANEL:
        assert PANEL in {"baseline", "fast512"}
        boards = {r['board_sha256']: r for r in source if split[r['board_sha256']] in ('validation','test')}
        assert set(boards) == {k for k, v in split.items() if v != 'train'} and len(boards) == 20
        return [dict(r,seat=str(seat),split=split[sha]) for sha,r in boards.items() for seat in (1,2)]
    rows = [r for r in source if split[r['board_sha256']] == 'test']
    assert len(rows) == len({r['board_sha256'] for r in rows}) == 10
    assert sum(r['seat']=='1' for r in rows)==5
    return rows


def schemas():
    with gzip.open(DATA / "conversations/train.jsonl.gz", "rt") as f:
        return json.loads(next(f))["tools"]


def parse_tool(content):
    # Qwen3.5 uses the model-native function/parameter syntax in its SFT targets.
    if STUDENT != "qwen35" or not content.lstrip().startswith("<function="):
        return json.loads(content)
    block = re.fullmatch(r"\s*<function=(\w+)>(.*?)</function>\s*", content, re.S)
    if not block:
        raise ValueError("Malformed function")
    pattern = r"<parameter=(\w+)>(.*?)</parameter>"
    body = block[2]
    if re.sub(pattern, "", body, flags=re.S).strip():
        raise ValueError("Malformed parameter")
    arguments = {}
    for name, value in re.findall(pattern, body, re.S):
        if name in arguments:
            raise ValueError("Duplicate parameter")
        arguments[name] = json.loads(value.strip())
    return {"name": block[1], "arguments": arguments}


def parse_answer(raw, count):
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[1]
    raw = raw.strip()
    if raw.startswith("<tool_call>"):
        chunks = re.findall(r"<tool_call>(.*?)</tool_call>", raw, re.S)
        if chunks and not re.sub(r"<tool_call>.*?</tool_call>", "", raw, flags=re.S).strip():
            try:
                calls = [parse_tool(c) for c in chunks]
                if all(isinstance(c,dict) and isinstance(c.get("name"),str) and isinstance(c.get("arguments"),dict) for c in calls):
                    return "calls", calls
            except ValueError:
                pass
        return "invalid_tool_format", None
    try:
        ans = json.loads(raw.removeprefix("```json").removesuffix("```").strip())
    except ValueError:
        return "invalid_reply", None
    if isinstance(ans,dict) and set(ans)=={"actionId"} and type(ans["actionId"]) is int:
        return ("action",ans["actionId"]) if ans["actionId"] in range(count) else ("invalid_move_id",None)
    return "invalid_reply", None


def evaluate(call, match, net, count):
    args=call['arguments']
    name=call['name']
    try:
        if type(args.get('tentative')) is not int or args['tentative'] not in range(count):
            raise ValueError("tentative must be a current menu ID")
        if name=="evaluate_action":
            idx=args.get('action_id')
            if set(args)!={'action_id','tentative'} or type(idx) is not int or idx not in range(count):
                raise ValueError("Unknown tool or invalid action ID")
            menu=list(match.legal())
            result=tools.base.evaluate(match,net,menu,[idx])
            tools.settlement_feedback(match,menu[idx],[],result)
            return result
        if name=="evaluate_position":
            first,goals=args.get("first_action"),args.get("goals")
            if (set(args)!={'first_action','goals','tentative'} or type(first) is not int or
                not isinstance(goals,list) or not all(isinstance(g,str) for g in goals)):
                raise ValueError("Use a valid first_action and a list of goals")
            return tools.scenario(match,net,first,goals,feedback=True)
        raise ValueError("Unknown tool or invalid action ID")
    except ValueError as exc:
        return {"error":str(exc)}


def generate(req):
    spool=OUT/'requests'
    key=hashlib.sha256(json.dumps(req,sort_keys=True).encode()).hexdigest()
    path=spool/(key+'.request')
    if not path.exists():
        tmp=spool/(key+'.'+str(os.getpid())+'.tmp')
        tmp.write_text(json.dumps(req))
        tmp.replace(path)
    reply=path.with_suffix('.reply')
    while not reply.is_file(): time.sleep(.1)
    return key,duel.read(reply)


def run_fixture(row, arm, adapter_hash):
    duel.torch.set_num_threads(1)
    seed,b,seat=int(row['panel_seed']),int(row['board']),int(row['seat'])-1
    manifest=evaluator_panel.panel_manifest(seed)
    models,boards,entries=duel.actor_and_boards(seed,len(manifest['boards']))
    assert entries==manifest['boards'] and boards[b-1].sha==row['board_sha256']
    rules=duel.rules_text()
    assert tools.digest(rules)==manifest['game_rules_sha256'] and tools.digest(tools.STRATEGY)==manifest['guide_sha']
    ref=duel.read(duel.ROOT/row.get('reference_game',row['kimi_game']))
    setting=manifest['settings']
    assert setting['checkpoint_sha256']==duel.ACTOR_SHA and setting['initial_settlements']=='ppo'
    assert setting['planning']==tools.FULL_SCORES_VERSION and setting['max_output_tokens']==LIMIT
    config=dict(setting,model=MODEL,reasoning_effort="thinking",student=arm,revision=REVISION,
                adapter_sha256=adapter_hash if arm=='tuned' else None,decoding="qwen-heldout-v1")
    if PANEL:
        config.update(serving=PANEL, reasoning_budget=512 if PANEL=="fast512" else None)
    engine=duel.Backend('cpu')
    def new():return duel.Match(boards[b-1],engine,seat,'actor',player='qwen',player_settings=config)
    match=new()
    folder=OUT/arm/str(seed)/match.name
    folder.mkdir(parents=True,exist_ok=True)
    definitions=schemas()
    def choose(prompt,count,*_):
        trade=tools.immediate_build_trades(match)
        text=tools.planning_text(prompt,trade)
        messages=[dict(role="user",content=text)]
        rounds=[]; evidence=[]; table=None
        for i in range(4):
            sample_seed=duel.core.stable_seed("qwen-heldout-sampling-v1",seed,b,seat,len(match.history),i) % (2**31)
            req=dict(arm=arm,messages=messages,tools=definitions,seed=sample_seed,count=count,
                     adapter_digest=adapter_hash,last_round=(i==3))
            if PANEL=="fast512":
                req["reasoning_budget"]=512
            key,reply=generate(req)
            kind,value=parse_answer(reply['text'],count)
            rounds.append(dict(request=key,kind=kind,output_tokens=reply["output_tokens"],finish=reply['finish_reason']))
            if kind=='action':
                return dict(actionId=value,output=json.dumps({"actionId":value}),prompt_sha256=tools.digest(prompt),
                            planning_prompt_sha256=tools.digest(text),planning=evidence,rounds=rounds,
                            response_id=key,usage={"output_tokens":sum(x['output_tokens'] for x in rounds)})
            if i==3:
                raise ValueError(f"Structured final answer failed: {kind}, receipt {key}")
            if kind!='calls':
                messages.append(dict(role="user",content=RETRY))
                continue
            if table is None and tools.trade_or_build_menu(list(match.legal())):
                table=tools.all_action_scores(match,models[0])
            calls=[]; results=[]
            for j,call in enumerate(value):
                cid=f"{i}-{j}"
                result=evaluate(call,match,models[0],count)
                if table is not None:result['all_legal_action_rollouts']=table
                if trade:result['immediate_build_trades']=trade
                calls.append(dict(type="function",id=cid,function=call))
                results.append(dict(role="tool",name=call["name"],tool_call_id=cid,content=json.dumps(result)))
                evidence.append(dict(tool=call['name'],arguments=call['arguments'],result=result,response_id=key))
            messages.extend([dict(role="assistant",content="",tool_calls=calls),*results])
    duel.play(match,models,rules,folder,threading.Event(),choose_action=choose)
    record=match.record()
    assert record['winner'] in ('qwen','actor')
    verified,_=duel.verified_game(new(),record,models,rules)
    assert ref['identity']['episode_seed']==record['identity']['episode_seed']
    for action in (331,180):
        a=[r['chance'] for r in ref['moves'] if r['move']==action]
        c=[r['chance'] for r in record['moves'] if r['move']==action]
        length=min(len(a),len(c))
        assert a[:length]==c[:length]
    duel.save(folder/'verified.json',verified)
    return arm,seed,b,record['winner']


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    arms=parser.add_mutually_exclusive_group()
    arms.add_argument("--tuned-only", dest="arm", action="store_const", const="tuned")
    arms.add_argument("--stock-only", dest="arm", action="store_const", const="stock")
    args=parser.parse_args()
    assert os.environ.get('PYTHONHASHSEED')=='0'
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows=fixtures()
        adapter_hash=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
        duel.save(OUT/'fixtures.json',rows)
        with ProcessPoolExecutor(max_workers=10 if PANEL else 20) as pool:
            jobs=[pool.submit(run_fixture,r,arm,adapter_hash) for r in rows for arm in ((args.arm,) if args.arm else ('stock','tuned'))
                  if not (OUT/arm/r['panel_seed']/f"board-{r['board']}-actor-qwen-seat-{int(r['seat'])-1}"/'verified.json').is_file()]
            for future in as_completed(jobs):print('VERIFIED',future.result(),flush=True)
