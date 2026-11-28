"""Measure playing style from completed headless Catan replays without querying a policy."""
from collections import Counter, defaultdict

from catanatron.models.decks import SETTLEMENT_COST_FREQDECK
from catanatron.models.enums import ActionType as A, CITY

from rl_research.t4_backend.layout import R
from .run import Backend, OUT, PLAYERS, actor_and_boards, new_match, read, save


PURCHASES = {A.BUILD_SETTLEMENT, A.BUILD_CITY, A.BUILD_ROAD, A.BUY_DEVELOPMENT_CARD}
TRACKED_OFFERS = PURCHASES | {A.MARITIME_TRADE}


def longest_route(board, color):
    links = defaultdict(list)
    for index, ((a, b), owner) in enumerate(board.roads.items()):
        if owner == color and a < b:
            links[a].append((b, 1 << index))
            links[b].append((a, 1 << index))
    blocked = {node for node, (owner, _) in board.buildings.items() if owner != color}

    def walk(node, used):
        if used and node in blocked:
            return 0
        return max((1 + walk(neighbor, used | edge) for neighbor, edge in links[node] if not used & edge), default=0)

    return max((walk(node, 0) for node in links), default=0)


def blocked_production(board, tile, own_color):
    """Production in cards per 36 rolls, ignoring the bank, for each side of a robber move."""
    own = other = 0
    pips = 6 - abs(7 - tile.number) if tile.number else 0
    for node in tile.nodes.values():
        building = board.buildings.get(node)
        if building is None:
            continue
        color, kind = building
        amount = pips * (2 if kind == CITY else 1)
        if color == own_color:
            own += amount
        else:
            other += amount
    return own, other


def game_style(match, record):
    counts = [Counter(), Counter()]
    turns = [defaultdict(set), defaultdict(set)]
    first_purchase = [None, None]
    holder = -1
    lengths = [0, 0]
    road_disagreements = []
    prior_disagreement = None
    first_threshold = None
    assert record["identity"] == match.identity and record["winner"] in (match.player, "actor")

    for row in record["moves"]:
        legal = match.legal()
        action = legal[row["move"]]
        kind = action.action_type
        state = match.python.state
        p, turn = row["seat"], row["turn"]
        stats, by_turn = counts[p], turns[p]
        label = kind.value.lower()
        opening = state.is_initial_build_phase
        if opening and kind == A.BUILD_SETTLEMENT:
            node = action.value
            pips = (36 * match.board.native["base_prod"][node]).round().astype(int)
            for resource, value in zip(R, pips, strict=True):
                stats["opening_pips_" + resource.lower()] += int(value)
            stats["opening_port_sites"] += int(match.board.native["port"][node] >= 0)
            stats["opening_sites"] += 1
        if not opening:
            stats[label] += 1
            if kind in PURCHASES and not state.is_road_building and first_purchase[p] is None:
                first_purchase[p] = label
                stats["first_" + label] += 1
        available = {a.action_type for a in legal.values()}
        if A.END_TURN in available:
            by_turn["post_roll_turns"].add(turn)
            position = match.state
            has_cards = (position["hand"][p] >= SETTLEMENT_COST_FREQDECK).all()
            has_site = bool(state.board.buildable_node_ids(action.color))
            assert (A.BUILD_SETTLEMENT in available) == (has_cards and has_site and position["nh"][p] < 5)
            if has_cards:
                by_turn["settlement_cards_turns"].add(turn)
            if has_site:
                by_turn["settlement_site_turns"].add(turn)
            for offer in TRACKED_OFFERS & available:
                by_turn[offer.value.lower() + "_legal_turns"].add(turn)
            if {A.BUILD_ROAD, A.BUY_DEVELOPMENT_CARD} <= available and turn not in by_turn["road_and_card_turns"]:
                by_turn["road_and_card_turns"].add(turn)
                stats["road_and_card_first_choice_" + label] += 1
            if kind in TRACKED_OFFERS:
                by_turn[label + "_chosen_turns"].add(turn)
            if kind in PURCHASES and turn in by_turn["maritime_trade_chosen_turns"]:
                by_turn["purchase_after_trade_turns"].add(turn)
                if kind != A.BUILD_ROAD:
                    by_turn["settlement_city_or_dev_after_trade_turns"].add(turn)
        played_road = not opening and kind == A.BUILD_ROAD
        if played_road:
            stats["free_roads" if state.is_road_building else "paid_roads"] += 1
            prior_length = int(match.state["board_length"][p])
            prior_sites = set(state.board.buildable_node_ids(action.color))
        if kind == A.MARITIME_TRADE:
            given, received = action.value[0], action.value[-1]
            rate = action.value[:-1].count(given)
            assert rate in (2, 3, 4)
            stats[f"trade_rate_{rate}"] += 1
            stats["received_" + received.lower()] += 1
        if kind == A.MOVE_ROBBER:
            board = state.board
            coordinates = {a.value[0] for a in legal.values()}
            yields = {coord: blocked_production(board, board.map.tiles[coord], action.color)
                      for coord in coordinates}
            own, other = yields[action.value[0]]
            stats["robber_opponent_only"] += int(other > 0 and own == 0)
            stats["robber_highest_net_production"] += int(other - own == max(b - a for a, b in yields.values()))
            stats["robber_stole"] += int(row["chance"] >= 0)

        before = match.state["hand"].copy() if kind == A.ROLL and row["chance"] != 7 else None
        extras = {k: v for k, v in row.items() if k not in {"turn", "seat", "source", "move", "chance", "menu"}}
        assert match.play(row["move"], row["source"], legal, extras) == row
        if kind in (A.BUILD_ROAD, A.BUILD_SETTLEMENT):
            lengths = [longest_route(match.python.state.board, c) for c in match.python.state.colors]
            if max(lengths) < 5:
                holder = -1
            elif lengths[0] != lengths[1]:
                holder = lengths.index(max(lengths))
            # On a tie the incumbent keeps the award. An unclaimed award stays unclaimed.
        engine_holder = int(match.state["award"])
        disagreement = (engine_holder, holder) if engine_holder != holder else None
        if disagreement is not None and disagreement != prior_disagreement:
            road_disagreements.append(dict(turn=turn, action=len(match.history), lengths=lengths,
                                           engine_holder=engine_holder, rulebook_holder=holder))
        prior_disagreement = disagreement
        corrected = [score + 2 * (int(holder == seat) - int(engine_holder == seat))
                     for seat, score in enumerate(match.scores())]
        if first_threshold is None and max(corrected) >= 10:
            first_threshold = dict(action=len(match.history), seats=[i for i, score in enumerate(corrected) if score >= 10],
                                   scores_by_seat=corrected)
        if played_road:
            stats["roads_extending_longest"] += int(match.state["board_length"][p] > prior_length)
            new_sites = match.python.state.board.buildable_node_ids(action.color)
            stats["roads_opening_settlement_site"] += int(bool(set(new_sites) - prior_sites))
        if before is not None:
            gained = match.state["hand"] - before
            assert (gained >= 0).all()
            for player, hand in enumerate(gained):
                counts[player]["cards_from_dice"] += int(hand.sum())

    assert match.record() == record
    result = {}
    for p, stats in enumerate(counts):
        stats.update({key: len(ids) for key, ids in turns[p].items()})
        stats["opening_resources"] = sum(stats["opening_pips_" + r.lower()] > 0 for r in R)
        assert stats["opening_sites"] == 2
        assert stats["paid_roads"] + stats["free_roads"] == stats["build_road"]
        assert sum(v for k, v in stats.items() if k.startswith("road_and_card_first_choice_")) == stats["road_and_card_turns"]
        assert sum(stats[f"trade_rate_{n}"] for n in (2, 3, 4)) == stats["maritime_trade"]
        assert first_purchase[p] is not None or not any(stats[k.value.lower()] for k in PURCHASES)
        stats["longest_road"] = int(match.state["award"] == p)
        stats["final_road_length"] = int(match.state["board_length"][p])
        stats["largest_army"] = int(match.state["army"] == p)
        stats["victory_point_cards"] = int(match.state["dev"][p, 4])
        assert 2 + stats["build_settlement"] + stats["build_city"] + stats["victory_point_cards"] + 2 * (
            stats["longest_road"] + stats["largest_army"]) == match.scores()[p]
        result[match.player if p == match.qseat else "ppo"] = stats
    audit = dict(disagreements=road_disagreements, final_scores_by_seat=corrected, first_threshold=first_threshold)
    return result, audit


def analyze(directory=OUT):
    verified = read(directory / "verified.json")
    settings = read(directory / "manifest.json")["player_settings"]
    model, effort = settings["model"], settings["reasoning_effort"]
    player = PLAYERS[model]
    seat_field = f"{player}_seat"
    _, boards, _ = actor_and_boards()
    engine = Backend("cpu")
    games = []
    totals = {player: Counter(), "ppo": Counter()}
    for checked in verified["games"]:
        board, seat = checked["board"], checked[seat_field]
        match = new_match(boards[board - 1], engine, seat, effort, model)
        record = read(directory / (match.name + ".json"))
        result, audit = game_style(match, record)
        for name, stats in result.items():
            scoring = checked["scoring"][name]
            assert stats["build_settlement"] == scoring["settlements_after_setup"]
            assert stats["build_city"] == scoring["cities"]
            assert all(stats[k] == scoring[k] for k in ("longest_road", "largest_army", "victory_point_cards"))
            totals[name].update(stats)
        assert result[player]["build_settlement_legal_turns"] == checked["settlement_turns"]
        assert result[player]["build_settlement_chosen_turns"] == checked["settlement_built_turns"]
        games.append({"board": board, seat_field: seat, "road_rule_check": audit, **result})
    assert len({(game["board"], game[seat_field]) for game in games}) == 10
    save(directory / "style.json", {"totals": totals, "games": games})


if __name__ == "__main__":
    analyze()
