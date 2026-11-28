"""Run one Qwen adapter on the requested boards from the verified SFT holdout."""
import argparse
from collections import Counter
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from rl_research.procedural.protocol import atomic, read, sha, writer
from . import llm_panel as panel
from . import trade_game as game

SOURCE = panel.RESULTS / "kimi-4p-open-trade-v2-trade-aware-100/verified-first-65"
RUN = panel.RESULTS / "qwen3-trade50-sft-20261125"


def fixtures():
    split = read(SOURCE / "qwen3-sft-50-games/split.json")
    held = split["validation"]
    assert len(held["games"]) == 15 and len(held["board_sha256"]) == 8
    assert not set(held["board_sha256"]) & set(split["train"]["board_sha256"])
    games = read(SOURCE / "qwen3-export/games.json")
    original = {g["fixture"] for g in games if g["partition"] == "test"}
    selected = [name for name in held["games"] if name in original]
    assert len(selected) == 14
    return selected


def prepare(arm):
    requested = fixtures()
    manifest = read(SOURCE / "manifest.json")
    selected = []
    for board in manifest["boards"]:
        seats = [s for s in board["seats"] if f"board-{board['index']}-seat-{s+1}" in requested]
        if seats:
            assert board["partition"] == "test"
            selected.append(dict(board, seats=seats, partition="held_out"))
    assert len(selected) == 7 and sum(len(b["seats"]) for b in selected) == 14
    manifest["boards"] = selected
    assert manifest["opening_controller"] == "ppo" and manifest["open_resources"]
    assert manifest["board_preview"] == panel.trade_board_planner.VERSION
    for key in ("checkpoint", "trade_head"):
        assert sha(panel.RESULTS / manifest[key]) == manifest[key + "_sha256"]
    assert panel.digest(game.native.SOURCE) == manifest["engine_sha256"]
    if arm == "adapted":
        path = RUN / "adapter/adapter_model.safetensors"
        manifest["llms"]["qwen"].update(adapter=str(path.relative_to(panel.RESULTS)), adapter_sha256=sha(path))
    return manifest


def verify_game(board, seat, manifest, out):
    match = panel.new_match(manifest, board["index"], seat, game.BOARD_NET, "qwen")
    saved = read(out / "qwen" / f"board-{board['index']}-seat-{seat + 1}.json")
    result = saved["result"]
    panel.replay(match, "qwen", saved["moves"])
    assert match.finished()
    victor = match.table.winner()
    assert result["winner"] == (victor + 1 if victor >= 0 else None)
    assert all(move["source"] in {"ppo", "forced"} for move in match.history[:16])
    return result


def play_verified(board, seat, manifest, out):
    panel.play(board, seat, "qwen", manifest, game.BOARD_NET, out)
    return verify_game(board, seat, manifest, out)


def report():
    selected = fixtures()
    counters = {}
    rows = {fixture: {"fixture": fixture} for fixture in selected}
    for arm, directory, player in (("parent", RUN / "games/parent", "qwen"),
                                   ("adapted", RUN / "games/adapted", "qwen"),
                                   ("kimi", SOURCE, "kimi"), ("ppo", SOURCE, "ppo")):
        counts = Counter(games=0, wins=0, points=0, deals=0, truncated=0)
        for fixture in selected:
            game_data = read(directory / player / (fixture + ".json"))
            result = game_data["result"]
            assert game_data["status"] in ("complete", "truncated")
            row = rows[fixture]
            for key in ("board_sha256", "episode_seed", "seat"):
                assert row.setdefault(key, result[key]) == result[key]
            won = result["winner"] == result["seat"]
            focal = result["seat"] - 1
            moves = game_data["moves"]
            deals = sum(m["action"] == "trade" and m["kind"] == "confirm"
                        and focal in (m["seat"], m["partner"]) for m in moves)
            row.update({arm + "_win": int(won), arm + "_points": result["points"][focal], arm + "_deals": deals})
            counts.update(games=1, wins=int(won), points=result["points"][focal], deals=deals,
                          truncated=int(game_data["status"] == "truncated"))
            for move in moves:
                if "decision" in move:
                    decision = move["decision"]
                    counts["decisions"] += 1
                    invalid = sum(r["kind"] not in ("calls", "trade", "action") for r in decision["rounds"])
                    counts["invalid_replies"] += invalid
                    if move["action"] == "trade":
                        counts["trade_decisions"] += 1
                        counts["trade_decisions_with_invalid_reply"] += int(invalid > 0)
                    counts["trade_previews"] += sum(t["name"] == "evaluate_trade" for t in decision["tools"])
        counters[arm] = dict(counts, win_rate=counts["wins"]/len(rows), mean_points=counts["points"]/len(rows))
    paired = Counter((r["parent_win"], r["adapted_win"]) for r in rows.values())
    summary = dict(arms=counters, games=len(rows), boards=len({r["board_sha256"] for r in rows.values()}),
                   parent_only=paired[1, 0], adapted_only=paired[0, 1], both_win=paired[1, 1],
                   neither_win=paired[0, 0])
    with (RUN / "games/paired-games.csv").open("w") as output:
        table = csv.DictWriter(output, fieldnames=list(next(iter(rows.values()))))
        table.writeheader()
        table.writerows(rows.values())
    atomic(RUN / "games/results.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("parent", "adapted", "report"))
    args = parser.parse_args()
    if args.arm == "report":
        print(json.dumps(report(), indent=2))
        return
    manifest = prepare(args.arm)
    out = RUN / "games" / args.arm
    out.mkdir(parents=True, exist_ok=True)
    with writer(out / "games.lock"):
        path = out / "manifest.json"
        if path.exists() and read(path) != manifest:
            raise ValueError("Adapter or fixture identity differs from saved games")
        atomic(path, manifest)
        with ProcessPoolExecutor(max_workers=5, initializer=game.initialize) as workers:
            pending = [workers.submit(play_verified, b, s, manifest, out)
                       for b in manifest["boards"] for s in b["seats"]]
            for item in as_completed(pending):
                print(item.result(), flush=True)


if __name__ == "__main__":
    main()
