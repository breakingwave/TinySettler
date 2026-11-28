"""Terminal PPO rollouts on disagreements from the archived Kimi/evaluator comparison."""
import argparse
import csv
import os
from collections import Counter, defaultdict

from . import paired_continuations as paired, run as duel
from .kimi_fresh_panel import fixtures
from .evaluator_panel import panel_manifest, saved_kimi_game


def category(row):
    if row["rule"] == "rollout":
        return "Trade/build override"
    verbs = {row[k].split()[0] for k in ("kimi", "evaluator")}
    if verbs == {"move_robber"}:
        return "Robber placement"
    if verbs == {"discard"}:
        return "Discard"
    if "play_knight_card" in verbs:
        return "Knight timing"
    return "Other"


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def positions(seed, panel, boards, engine):
    manifest = panel_manifest(seed)
    settings = manifest["settings"]
    scheduled = set(fixtures(manifest))
    rows = list(csv.DictReader((panel / "matched-decisions.csv").open()))
    index = {(int(r["board"]), int(r["seat"])-1, int(r["event"])-1):r for r in rows}
    assert len(index) == len(rows)
    found = []
    for board in boards:
        for seat in (0, 1):
            if (board.id, seat) not in scheduled:
                continue
            m = duel.Match(board, engine, seat, "actor", player="kimi", player_settings=settings)
            record = saved_kimi_game(manifest, m)
            for i, event in enumerate(record["moves"]):
                legal = m.legal()
                if event["source"] == "kimi":
                    r = index.pop((board.id, seat, i))
                    a, b = int(r["kimi_code"]), int(r["evaluator_code"])
                    assert a == event["move"] and b in legal and list(legal) == event["menu"]
                    assert (a == b) == (r["same"] == "True")
                    if a != b:
                        meta = dict(board=board.id, seat=seat, row=i, turn=event["turn"], action=a, actor=b,
                                    category=category(r), kimi_move=r["kimi"], evaluator_move=r["evaluator"],
                                    short_score_tie=r["rule"]=="rollout" and r["top_score"]==r["kimi_score"])
                        found.append((meta, board.native, m.state.copy(), m.dice.getstate(), m.theft.getstate()))
                extra = {k:v for k,v in event.items() if k not in {"turn","seat","source","move","chance","menu"}}
                assert m.play(event["move"],event["source"],legal,extra)==event
            assert m.record()==record
    assert not index
    return found


def main(seed):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Use PYTHONHASHSEED=0 for archived menus.")
    duel.torch.set_num_threads(2)
    panel = duel.RESULTS / f"evaluator-only-{seed}"
    manifest = duel.read(panel / "results.json")["panel"]
    models, boards, entries = duel.actor_and_boards(seed, len(manifest["boards"]))
    assert entries == manifest["boards"] and manifest["settings"]["checkpoint_sha256"] == duel.ACTOR_SHA
    engine = duel.Backend("cpu")
    roots = positions(seed, panel, boards, engine)
    out = panel / "paired-continuations"
    out.mkdir(exist_ok=True)
    namespace = f"kimi-evaluator-paired-v1/{seed}"
    reps = 512
    results = [dict(original=None, fresh=Counter()) for _ in roots]
    for start in [-1, *range(0, reps, 16)]:
        path = out / f"rep-{start}.json"
        seeds = [-1] if start == -1 else range(start,start+16)
        jobs = [(root,rep) for root in roots for rep in seeds]
        if not path.exists():
            data = []
            for i in range(0,len(jobs),256):
                batch = jobs[i:i+256]
                winners = paired.play(batch,engine,models[0],seed_namespace=namespace)
                for ((r,*_),rep),wins in zip(batch,winners,strict=True):
                    data.append([r["board"],r["seat"],r["row"],rep,*wins])
            duel.save(path,data)
        data = duel.read(path)
        for j,(((r,*_),rep),line) in enumerate(zip(jobs,data,strict=True)):
            assert line[:4] == [r["board"],r["seat"],r["row"],rep] and set(line[4:]) <= {0,1}
            k,e = line[4:]
            if rep == -1:
                results[j]["original"] = (k,e)
            else:
                results[j//len(seeds)]["fresh"][k,e] += 1
        if start == -1 or start%128==0:
            print(f"Finished seed block {start} for {len(roots)} positions",flush=True)
    positions_out = []
    groups = defaultdict(Counter)
    for (r,*_),item in zip(roots,results,strict=True):
        c = item["fresh"]
        assert sum(c.values()) == reps
        k,e = item["original"]
        diff = c[1,0]-c[0,1]
        counts = dict(n=1, better=int(diff>0), equal=int(diff==0), worse=int(diff<0),
                      kimi_only=c[1,0], evaluator_only=c[0,1], both_win=c[1,1], both_lose=c[0,0],
                      original_better=int(k>e), original_same=int(k==e), original_worse=int(k<e))
        for label in (r["category"],"All"):
            groups[label].update(counts)
        if r["category"]=="Trade/build override":
            groups["Trade/build score tie" if r["short_score_tie"] else "Strict trade/build override"].update(counts)
        if r["category"]=="Knight timing" and ("roll" in (r["kimi_move"],r["evaluator_move"]) or "end_turn" in (r["kimi_move"],r["evaluator_move"])):
            groups["Knight vs roll/end"].update(counts)
        positions_out.append(dict(board=r["board"],seat=r["seat"]+1,event=r["row"]+1,turn=r["turn"],
                                  category=r["category"],kimi=r["kimi_move"],evaluator=r["evaluator_move"],
                                  kimi_only=c[1,0],evaluator_only=c[0,1],both_win=c[1,1],both_lose=c[0,0],
                                  original_kimi_win=k,original_evaluator_win=e))
    write_csv(out/"positions.csv",positions_out)
    duel.save(out/"summary.json",dict(panel_seed=seed,seeds_per_position=reps,ppo_sha256=duel.ACTOR_SHA,
                                     seed_namespace=namespace,groups=groups))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True)
    main(parser.parse_args().seed)
