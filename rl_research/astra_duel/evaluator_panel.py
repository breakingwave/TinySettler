"""Replay Kimi's positions and run its rollout evaluator alone against the frozen PPO actor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os

from . import kimi_scenarios as evaluator, run as duel
from .kimi_fresh_panel import REFERENCE, directory, fixtures


def panel_manifest(seed):
    if seed == duel.PANEL_SEED and not (directory(seed) / "manifest.json").exists():
        saved = duel.read(REFERENCE)
        assert saved["panel"]["panel_seed"] == seed
        return dict(saved["panel"], settings=saved["settings"], guide_sha=saved["guide_sha"],
                    source=str(REFERENCE.relative_to(duel.ROOT)))
    return duel.read(directory(seed) / "manifest.json")


def saved_kimi_game(manifest, match):
    folder = directory(manifest["panel_seed"]) / match.name
    if manifest.get("source") == str(REFERENCE.relative_to(duel.ROOT)):
        folder = duel.RESULTS / f"kimi-low-ppo-scenarios-v7-ppo-setup-board-{match.board.id}-seat-{match.qseat + 1}"
    return duel.read(folder / (match.name + ".json"))


def scores(match, net, legal, saved=None):
    table = saved if saved is not None else evaluator.all_action_scores(match, net)
    assert table["worlds"] == 16 and table["horizon_turns"] == 12 and table["goals"] == []
    values = {int(k): v for k, v in table["scores_by_menu_id"].items()}
    assert set(values) == set(range(len(legal)))
    return [values[i] for i in range(len(legal))]


def pick(menu, values):
    # The published scores are rounded. Use the first menu entry among joint leaders.
    return menu[values.index(max(values))]


def run_fixture(job):
    seed, board_id, seat = job
    duel.torch.set_num_threads(1)
    out = duel.RESULTS / f"evaluator-only-{seed}"
    manifest = panel_manifest(seed)
    models, boards, entries = duel.actor_and_boards(seed, len(manifest["boards"]))
    assert manifest["boards"] == entries and manifest["settings"]["checkpoint_sha256"] == duel.ACTOR_SHA
    board, engine = boards[board_id-1], duel.Backend("cpu")
    original = duel.Match(board, engine, seat, "actor", player="kimi", player_settings=manifest["settings"])
    settings = dict(checkpoint_sha256=duel.ACTOR_SHA, initial_settlements="ppo", worlds=16, horizon_turns=12,
                    tie_break="first menu entry at the reported precision")
    def new_match():
        return duel.Match(board, engine, seat, "actor", player="evaluator", player_settings=settings)
    stored = saved_kimi_game(manifest, original)
    cache = {}
    comparison = []
    labels = board.labels[duel.core.COLORS[0]]
    for i, row in enumerate(stored["moves"]):
        legal = original.legal()
        assert duel.decision_source(original, legal) == row["source"]
        if row["source"] == "kimi":
            menu = list(legal)
            assert menu == row["menu"] and row["move"] == menu[row["actionId"]]
            actor, _ = original.opponent(models, legal)
            chosen = actor
            values = None
            ranked = evaluator.trade_or_build_menu(menu)
            if ranked:
                saved = next((c["result"]["all_legal_action_rollouts"] for c in row["planning"]
                              if "all_legal_action_rollouts" in c["result"]), None)
                values = scores(original, models[0], legal, saved)
                cache[i] = values
                chosen = pick(menu, values)
            comparison.append(dict(board=board_id, seat=seat+1, turn=row["turn"], event=i+1,
                                   rule="rollout" if ranked else "ppo", kimi=labels[row["move"]],
                                   evaluator=labels[chosen], actor=labels[actor], kimi_code=row["move"],
                                   evaluator_code=chosen, same=(chosen==row["move"]),
                                   kimi_score=values[row["actionId"]] if ranked else None,
                                   top_score=max(values) if ranked else None,
                                   top_tie=values.count(max(values))>1 if ranked else None))
        extras = {k:v for k,v in row.items() if k not in {"menu","chance","seat","turn","source","move"}}
        assert original.play(row["move"],row["source"],legal,extras)==row
    assert original.record()==stored and original.outcome() in ("actor","kimi")
    match = new_match()
    first_diff = None
    while match.outcome() is None:
        i = len(match.history)
        legal = match.legal()
        menu = list(legal)
        source = duel.decision_source(match, legal)
        details = {}
        if source == "forced":
            move = menu[0]
        elif source == "evaluator" and evaluator.trade_or_build_menu(menu):
            if first_diff is None:
                assert stored["moves"][i]["menu"]==menu
                values = cache[i]
            else:
                values = scores(match, models[0], legal)
            move = pick(menu, values)
            details = dict(scores=values)
        else:
            move, details = match.opponent(models, legal)
        event = match.play(move,source,legal,details)
        if first_diff is None:
            ref = stored["moves"][i]
            assert (ref["turn"],ref["seat"]) == (event["turn"],event["seat"])
            if move == ref["move"]:
                assert event["chance"] == ref["chance"]
            else:
                assert source=="evaluator" and ref["source"]=="kimi"
                first_diff=next(x for x in comparison if x["event"]==i+1)
                assert first_diff["evaluator_code"]==move
    assert match.outcome() in ("evaluator","actor")
    record=match.record()
    path=out/(match.name+".json")
    duel.save(path,record)
    replay=new_match()
    replay.restore(path)
    assert replay.record()==record
    for action in (331,180):
        base=[r["chance"] for r in stored["moves"] if r["move"]==action]
        test=[r["chance"] for r in record["moves"] if r["move"]==action]
        length=min(len(base),len(test))
        assert base[:length]==test[:length]
    result=dict(board=board_id,seat=seat+1,kimi=stored["kimi_points"],kimi_opponent=stored["opponent_points"],
                evaluator=record["evaluator_points"],evaluator_opponent=record["opponent_points"],
                turns=record["turns"], first_difference=first_diff)
    print(f"Board {board_id}, seat {seat+1}: evaluator {result['evaluator']}-{result['evaluator_opponent']}",flush=True)
    return result, comparison


def save_results(out, manifest, all_results):
    comparisons=[x for _,rows in all_results for x in rows]
    with (out/"matched-decisions.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=comparisons[0])
        writer.writeheader()
        writer.writerows(comparisons)
    duel.save(out/"results.json",dict(panel=manifest,games=[g for g,_ in all_results]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    if os.environ.get("PYTHONHASHSEED")!="0":
        parser.error("Run with PYTHONHASHSEED=0 for the original menu order")
    out=duel.RESULTS/f"evaluator-only-{args.seed}"
    out.mkdir(exist_ok=True)
    manifest=panel_manifest(args.seed)
    jobs=[(args.seed,b,s) for b,s in fixtures(manifest)]
    with ProcessPoolExecutor(max_workers=min(10,os.cpu_count() or 1)) as pool:
        all_results=list(pool.map(run_fixture,jobs))
    save_results(out, manifest, all_results)


if __name__=="__main__":
    main()
