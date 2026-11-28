"""Replay production luck, calibrate on training boards only, and compare matched games."""
import argparse
import csv
import functools
import hashlib
import json
from collections import Counter
from itertools import combinations

import numpy as np
from catanatron.apply_action import yield_resources

from rl_research.astra_duel import run as duel
from . import heldout_300 as panel


@functools.lru_cache(maxsize=300)
def board_for(seed, idx):
    layout_seed = duel.core.stable_seed(seed, "astra-layout-v1", idx)
    terrain = duel.core.Game([duel.core.Player(c) for c in duel.core.COLORS], seed=layout_seed).state.board.map
    return duel.Board(dict(id=idx, generation_seed=layout_seed, sha256=duel.core.fingerprint(terrain),
                           layout=duel.core.description(terrain)),seed)


def measure(row, path, agent, engine):
    game = duel.read(path)
    board = board_for(int(row["panel_seed"]), int(row["board"]))
    seat = int(row["seat"])-1
    player = "kimi" if agent=="kimi" else "qwen"
    identity = game["identity"]
    assert identity["checkpoint_sha256"] == duel.ACTOR_SHA and identity["initial_settlements"]=="ppo"
    assert board.sha == identity["board_sha256"] == row["board_sha256"]
    assert board.seed == identity["episode_seed"] and identity[player+"_seat"] == seat
    match = duel.Match(board,engine,seat,"actor",player=player)
    colors = match.python.state.colors
    luck = 0.
    calls = tokens = invalid = decisions = 0
    for event in game["moves"]:
        move = event["move"]
        if move == 331:
            state = match.python.state
            net = {7:0}
            for roll in (2,3,4,5,6,8,9,10,11,12):
                payouts, _ = yield_resources(state.board,state.resource_freqdeck,roll)
                net[roll] = (sum(payouts.get(colors[seat],()))-sum(payouts.get(colors[1-seat],())))
            observed = net[event["chance"]]
            luck += observed - sum((6-abs(7-r))*v for r,v in net.items())/36
            before = match.state["hand"].sum(axis=1)
        replayed = match.play(move,event["source"],match.legal(),{})
        assert replayed["chance"] == event["chance"]
        if move==331:
            change = match.state["hand"].sum(axis=1)-before
            assert observed == int(change[seat])-int(change[1-seat])
        if event["source"] == player:
            decisions += 1
            calls += len(event.get("planning",[]))
            tokens += event["usage"]["output_tokens"]
            invalid += sum(x["kind"].startswith("invalid") for x in event.get("rounds",[]))
    if agent=="kimi" and row.get("split") in ("validation","test"):
        receipts = {receipt["id"]:receipt for p in (path.parent/"responses").glob("*.json")
                    if (receipt:=duel.read(p)).get("id")}
        used = {response_id for e in game["moves"] if e["source"]=="kimi" for response_id in e["response_ids"]}
        tokens = sum(receipts[key]["usage"]["output_tokens"] for key in used)
    assert match.outcome() == game["winner"] in (player,"actor","truncated")
    return dict(board_sha256=board.sha,seat=seat+1,split=row.get("split","train"),agent=agent,
                winner=game["winner"],win=int(game["winner"]==player),luck=luck,decisions=decisions,
                calls=calls,output_tokens=tokens,invalid_replies=invalid)


def calibrate():
    engine = duel.Backend("cpu")
    split = duel.read(panel.RELEASE/"splits.json")
    rows = []
    with (panel.RESULTS/"kimi-low-v7-fresh-2026112301/pooled-games.csv").open() as f:
        for r in csv.DictReader(f):
            if split[r["board_sha256"]]=="train":
                rows.append(measure(r,panel.ROOT/r["game"],"kimi",engine))
    assert len(rows)==420 and len({r["board_sha256"] for r in rows})==240
    coeff = np.linalg.lstsq([[1,r["seat"]-1,r["luck"]] for r in rows],
                            [r["win"] for r in rows],rcond=None)[0]
    duel.save(panel.OUT/"production-calibration.json",
              dict(development_boards=240,development_games=len(rows),intercept=coeff[0],
                   second_seat=coeff[1],beta=coeff[2],method="OLS win ~ intercept + second seat + cumulative net excess resource production"))
    print(coeff,flush=True)


def report():
    engine = duel.Backend("cpu")
    rows = []
    digests = {a:hashlib.sha256((panel.TRAINED/a/"adapter/adapter_model.safetensors").read_bytes()).hexdigest()
               for a in panel.STUDENTS}
    for r in panel.fixtures():
        teacher = duel.read(panel.ROOT/r["kimi_game"])
        for agent in ("kimi",*panel.STUDENTS):
            name = f"board-{r['board']}-actor-qwen-seat-{int(r['seat'])-1}"
            path = (panel.ROOT/r["kimi_game"] if agent=="kimi" else
                    panel.OUT/agent/"tuned"/r["panel_seed"]/name/(name+".json"))
            assert path.with_name("verified.json").is_file()
            if agent in panel.STUDENTS:
                student = duel.read(path)
                name, revision, _ = panel.STUDENTS[agent]
                assert student["identity"]["model"]==name and student["identity"]["revision"]==revision
                assert student["identity"]["adapter_sha256"]==digests[agent]
                for action in (331,180):
                    actual = [x["chance"] for x in student["moves"] if x["move"]==action]
                    reference = [x["chance"] for x in teacher["moves"] if x["move"]==action]
                    n = min(len(actual),len(reference))
                    assert actual[:n]==reference[:n]
            rows.append(measure(r,path,agent,engine))
    beta = duel.read(panel.OUT/"production-calibration.json")["beta"]
    for r in rows:
        r["adjusted"] = r["win"] - beta*r["luck"]
    with (panel.OUT/"game-metrics.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    boards = sorted({r["board_sha256"] for r in rows})
    keys = [(sha,seat) for sha in boards for seat in (1,2)]
    rng = np.random.default_rng(20261124)
    samples = rng.integers(0,len(boards),size=(20000,len(boards)))
    def interval(v):
        return np.percentile(v.reshape(-1,2).mean(axis=1)[samples].mean(axis=1),[2.5,97.5]).tolist()
    metrics = {}
    wins = {}
    for agent in ("kimi",*panel.STUDENTS):
        group = {(r["board_sha256"],r["seat"]):r for r in rows if r["agent"]==agent}
        w = wins[agent] = np.array([group[key]["win"] for key in keys])
        adj = np.array([group[key]["adjusted"] for key in keys])
        metrics[agent] = dict(games=len(w),wins=int(w.sum()),raw=float(w.mean()),raw_ci=interval(w),
                              adjusted=float(adj.mean()),adjusted_ci=interval(adj),
                              wins_by_split=dict(Counter(r["split"] for r in group.values() if r["win"])),
                              wins_by_seat=dict(Counter(r["seat"] for r in group.values() if r["win"])),
                              truncated=sum(r["winner"]=="truncated" for r in group.values()))
    diffs={}
    for a,b in combinations(wins,2):
        v=wins[a]-wins[b]
        diffs[f"{a} minus {b}"]=dict(difference=float(v.mean()),ci=interval(v),
                                      only_a=int((v==1).sum()),only_b=int((v==-1).sum()))
    summary=dict(opponent="greedy PPO checkpoint 1900",ppo_sha256=duel.ACTOR_SHA,
                 qwen_run_ids={s:spec[2] for s,spec in panel.STUDENTS.items()},adapter_sha256=digests,
                 decoding=dict(qwen_reasoning_budget=512,qwen_temperature=0.6,top_p=0.95,top_k=20,
                               kimi_effort="low",max_rounds=4,max_output_tokens=16384),
                 setup="PPO places initial settlements",evaluator="v7 all legal trade/build scores; 16 worlds; 12 turns",
                 metrics=metrics,paired=diffs,boards=len(boards),
                 calibrated_on="training only",bootstrap="20,000 paired board resamples including both seats",
                 archived_kimi=100,new_kimi=20)
    duel.save(panel.OUT/"summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate",action="store_true")
    args = parser.parse_args()
    duel.torch.set_num_threads(1)
    calibrate() if args.calibrate else report()
