"""Compare finished headless-versus-PPO panels on identical boards and seats."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from rl_research.t4_backend.layout import BUY, ROLL
from .headless import PLAYERS, cli_flags
from .run import read


def load_panel(directory):
    plan = read(directory / "manifest.json")
    transport = read(directory / "transport.json")
    verified = read(directory / "verified.json")
    style = read(directory / "style.json")
    settings = plan["player_settings"]
    model, effort = settings["model"], settings["reasoning_effort"]
    player = PLAYERS[model]
    assert transport["model"] == model and transport["reasoning effort"] == effort
    assert transport["provider"] == "openai" and plan["cli_flags"] == cli_flags(effort, model)
    controls = {k: v for k, v in plan.items() if k not in {"cli_flags", "protocol", "player_settings"}}
    controls["checkpoint_sha256"] = settings["checkpoint_sha256"]
    controls["protocol"] = plan["protocol"].replace(player.title(), "Player")

    games, choices, scores, streams, findings = {}, [], [], {}, []
    action_counts = Counter()
    for g, st in zip(verified["games"], style["games"], strict=True):
        board, seat = g["board"], g[f"{player}_seat"]
        key = (board, seat)
        assert key == (st["board"], st[f"{player}_seat"]) and key not in games
        game = read(directory / f"board-{board}-actor-{player}-seat-{seat}.json")
        assert all(game["identity"][k] == v for k, v in settings.items())
        assert game["identity"][f"{player}_seat"] == seat and game["identity"]["board_id"] == board
        points = [game[f"{player}_points"], game["opponent_points"]]
        assert points == [g[f"{player}_points"], g["ppo_points"]] and game["winner"] == g["winner"]
        played = [r for r in game["moves"] if r["source"] == player]
        assert len(played) == g[f"{player}_choices"]
        choices.extend(played)
        action_counts.update(r["source"] for r in game["moves"])
        scores.append(points)
        streams[key] = {"first_prompt": played[0]["prompt_sha256"], "first_menu": played[0]["menu"],
                        "dice": [r["chance"] for r in game["moves"] if r["move"] == ROLL],
                        "deck": [r["chance"] for r in game["moves"] if r["move"] == BUY]}
        games[key] = dict(points=points, winner=game["winner"], turns=game["turns"])
        audit = st["road_rule_check"]
        corrected = audit["final_scores_by_seat"]
        first = audit["first_threshold"]
        winner_seat = seat if game["winner"] == player else 1 - seat
        same_scores = [corrected[seat], corrected[1 - seat]] == points
        same_finish = bool(first and first["action"] == g["actions"] and first["seats"] == [winner_seat])
        if audit["disagreements"] or not same_scores or not same_finish:
            findings.append(dict(board=board, seat=seat, same_scores=same_scores, same_finish=same_finish, **audit))

    assert set(games) == {(b["id"], s) for b in plan["boards"] for s in plan["seats"]}
    ids = {r["thread_id"] for r in choices}
    assert len(ids) == len(choices) == verified[f"checked_{player}_choices"]
    assert action_counts.total() == verified["checked_actions"]
    summary = dict(model=model, effort=effort, wins=verified["winners"].get(player, 0),
                   by_seat=[sum(g["winner"] == player for (b, seat), g in games.items() if seat == s) for s in (0, 1)],
                   mean_points=[mean(v) for v in zip(*scores, strict=True)], mean_margin=mean(a-b for a,b in scores),
                   decisions=len(choices), total_actions=action_counts.total(), ppo_choices=action_counts["actor"],
                   median_seconds=median(r["elapsed_seconds"] for r in choices),
                   mean_reasoning_tokens=mean(r["usage"]["reasoning_output_tokens"] for r in choices),
                   retries=sum(len(r["transport_retries"]) for r in choices), road_findings=findings)
    return f"{player}/{effort}", controls, summary, games, streams, ids


def compare(directories):
    panels, scores, streams, used_ids = {}, {}, {}, set()
    common = None
    for directory in directories:
        tag, controls, summary, games, traces, ids = load_panel(directory)
        assert tag not in panels and ids.isdisjoint(used_ids)
        if common is None:
            common = controls
        assert controls == common
        panels[tag], scores[tag], streams[tag] = summary, games, traces
        used_ids.update(ids)
    rows = []
    for board, seat in sorted(next(iter(scores.values()))):
        key = (board, seat)
        positions = [stream[key] for stream in streams.values()]
        assert all(p["first_prompt"] == positions[0]["first_prompt"] and p["first_menu"] == positions[0]["first_menu"]
                   for p in positions)
        for name in ("dice", "deck"):
            longest = max((p[name] for p in positions), key=len)
            assert all(p[name] == longest[:len(p[name])] for p in positions)
        rows.append(dict(board=board, seat=seat, scores={tag: games[key] for tag, games in scores.items()}))
    return dict(panels=panels, games=rows, checkpoint_sha256=common["checkpoint_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare(args.directories), indent=2))
