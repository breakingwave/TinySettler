"""Replay a complete two-seat Kimi panel, export its traces and pool wins by board."""
import argparse
import csv
import gzip
from collections import Counter, defaultdict

import numpy as np

from rl_research.astra_duel import kimi_fresh_panel as panel, kimi_scenarios, run as duel
from .export import conversation, emit


def audit_game(board, seat, engine, settings, rules, folder, seed, stream):
    match = duel.Match(board, engine, seat, "actor", player="kimi", player_settings=settings)
    folder = folder / match.name
    path = folder / (match.name + ".json")
    game = duel.read(path)
    checked = duel.read(folder / "verified.json")
    assert game["identity"] == match.identity
    replies = {}
    counts = Counter()
    for file in (folder / "responses").glob("*.json"):
        reply = duel.read(file)
        assert reply["id"] not in replies
        replies[reply["id"]] = reply
        usage = reply.get("usage") or {}
        counts["input_tokens"] += usage.get("input_tokens", 0)
        counts["cached_tokens"] += (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
        counts["output_tokens"] += usage.get("output_tokens", 0)
    linked = set()
    for event, row in enumerate(game["moves"], 1):
        legal = match.legal()
        if row["source"] == "kimi":
            prompt = duel.game_prompt(rules, match, legal)
            wire = kimi_scenarios.planning_text(prompt, row["immediate_build_trades"])
            assert duel.digest(wire) == row["planning_prompt_sha256"] and duel.digest(prompt) == row["prompt_sha256"]
            assert list(legal) == row["menu"] and row["menu"][row["actionId"]] == row["move"]
            ids = row["response_ids"]
            assert len(ids) == len(set(ids)) and not linked.intersection(ids) and ids[-1] == row["response_id"]
            linked.update(ids)
            messages, tools = conversation(row, wire, replies, counts)
            emit(stream, dict(id=f"{seed}-{board.id}-{seat+1}-{event}", board_sha256=board.sha,
                              panel_seed=seed, board=board.id, seat=seat+1, event=event,
                              turn=row["turn"], messages=messages, tools=tools))
            counts["decisions"] += 1
        extra = {k:v for k,v in row.items() if k not in {"menu","chance","turn","source","seat","move"}}
        assert match.play(row["move"], row["source"], legal, extra) == row
    assert match.record() == game and match.outcome() == checked["winner"] in {"actor", "kimi"}
    assert (game["kimi_points"],game["opponent_points"]) == (checked["kimi_points"],checked["ppo_points"])
    assert counts["decisions"] == checked["kimi_choices"]
    counts["receipts"] = len(replies)
    counts["unlinked_receipts"] = len(replies.keys() - linked)
    dice = [row["chance"] for row in game["moves"] if row["move"] == 331]
    result = dict(panel_seed=seed, board=board.id, board_sha256=board.sha, seat=seat+1,
                  kimi=game["kimi_points"], ppo=game["opponent_points"], game=str(path.relative_to(duel.ROOT)))
    return result, counts, dice, replies.keys()


def summarize(rows):
    # Resample whole layouts within each original panel and seat-assignment design.
    boards = defaultdict(list)
    for r in rows:
        assert r["kimi"] != r["ppo"]
        boards[(r["panel_seed"],r["board_sha256"])].append((r["seat"],int(r["kimi"] > r["ppo"])))
    strata = defaultdict(list)
    for (seed, _), games in boards.items():
        seats = tuple(sorted(s for s,_ in games))
        assert len(seats) == len(set(seats))
        strata[(seed,seats)].append(sum(w for _,w in games))
    rng = np.random.default_rng(2026112301)
    samples = np.zeros(50000)
    for wins in strata.values():
        freqs = np.bincount(wins)
        draws = rng.multinomial(len(wins), freqs/freqs.sum(), len(samples))
        samples += draws @ np.arange(len(freqs))
    def tally(subset):
        return dict(wins=sum(r["kimi"] > r["ppo"] for r in subset), games=len(subset))
    return dict(**tally(rows), boards=len(boards),
                ci95=np.quantile(samples/len(rows),[0.025,0.975]).tolist(),
                seats={s:tally([r for r in rows if r["seat"]==s]) for s in (1,2)},
                board_wins=dict(Counter(sum(w for _,w in games) for games in boards.values() if len(games)==2)))


def audit(seed):
    duel.torch.set_num_threads(1)
    folder = panel.directory(seed)
    manifest = duel.read(folder / "manifest.json")
    _, boards, entries = duel.actor_and_boards(seed, len(manifest["boards"]))
    assert manifest["boards"] == entries and len(panel.fixtures(manifest)) == 2*len(boards)
    prior_path = duel.RESULTS / "qwen-catan-sft-100-boards/matched-scores.csv"
    with prior_path.open() as f:
        prior = [dict(panel_seed=int(r["panel_seed"]), board=int(r["board"]), board_sha256=r["board_sha256"],
                      seat=int(r["seat"]), kimi=int(r["kimi"]), ppo=int(r["ppo_vs_kimi"]), game=r["kimi_game"])
                 for r in csv.DictReader(f)]
    assert {r["board_sha256"] for r in prior}.isdisjoint(b.sha for b in boards)
    engine, rules = duel.Backend("cpu"), duel.rules_text()
    totals, rows, seen = Counter(), [], set()
    output = folder / "conversations.jsonl.gz"
    temp = folder / "conversations.partial.gz"
    with gzip.open(temp, "wt", compresslevel=3) as stream:
        for board in boards:
            paths = []
            for seat in (0,1):
                result, counts, dice, ids = audit_game(board, seat, engine, manifest["settings"], rules,
                                                       folder, seed, stream)
                assert seen.isdisjoint(ids)
                seen.update(ids)
                totals.update(counts)
                paths.append(dice)
                rows.append(result)
            short, long = sorted(paths,key=len)
            assert short == long[:len(short)]
    temp.replace(output)
    with (folder / "pooled-games.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(prior+rows)
    result = dict(new=summarize(rows), historical=summarize(prior), pooled=summarize(prior+rows),
                  trace_audit=totals)
    duel.save(folder / "pooled-results.json", result)
    print(result,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    audit(parser.parse_args().seed)
