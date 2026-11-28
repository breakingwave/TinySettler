"""Typed array ABI for four-seat BASE. Numeric action IDs come from TABLE."""

import numpy as np
from catanatron.models.enums import CITY, SETTLEMENT
from catanatron.models.map import number_probability
from rl_research.bc_dagger_stage1 import core

from catanatron.gym.envs.action_space import get_action_array

COLORS = (core.Color.RED, core.Color.BLUE, core.Color.WHITE, core.Color.ORANGE)
TABLE = get_action_array(COLORS, "BASE")
INDEX = {item: i for i, item in enumerate(TABLE)}

R = list(core.RESOURCES)
D = list(core.DEVELOPMENT_CARDS)
(
    START,
    ROAD,
    HOUSE,
    BUY,
    DISCARD,
    END,
    TRADE,
    ROBBER,
    KNIGHT,
    MONO,
    FREE,
    PLENTY,
    ROLL,
) = (0, 54, 126, 180, 181, 186, 187, 247, 342, 343, 348, 349, 369)
EDGES = [v for _, v in TABLE[ROAD:HOUSE]]
EINDEX = {edge: i for i, edge in enumerate(EDGES)}


def fields(names, dtype, shape=()):
    return [(n, dtype, shape) for n in names.split()]


STATE = np.dtype(
    fields("connected", "u8", 4)
    + fields("vacant", "u8")
    + fields("turns", "i2")
    + fields("actor turn prompt moving robber free deck_n award army threshold", "i1")
    + fields("bank", "i1", 5)
    + fields("deck", "i1", 25)
    + fields("road", "i1", 72)
    + fields("building", "i1", 54)
    + fields("houses", "i1", (4, 5))
    + fields("cities", "i1", (4, 4))
    + fields(
        "nh nc nr vp rolled used discard length board_length buys newcards cap", "i1", 4
    )
    + fields("hand dev played old", "i1", (4, 5)),
    align=True,
)

BOARD = np.dtype(
    fields("adj", "u8", 54)
    + fields("around", "u8", 19)
    + fields("prob", "f8", 19)
    + fields("base_prod", "f8", (54, 5))
    + fields("tile", "i1", (54, 3))
    + fields("res number", "i1", 19)
    + fields("edge", "i1", (72, 2))
    + fields("incident", "i1", (54, 3))
    + fields("port", "i1", 54)
    + fields("node_id", "i2", (2, 54))
    + fields("args", "i1", (370, 3)),
    align=True,
)


def declarations():
    result = []
    for name, typ in [("State", STATE), ("Board", BOARD)]:
        result.append("struct " + name + " {")
        for field in typ.names:
            dt = typ[field]
            base, dims = dt.subdtype or (dt, ())
            c = {
                "i1": "signed char",
                "i2": "short",
                "u8": "unsigned long long",
                "f8": "double",
                "f4": "float",
            }[base.str[1:]]
            result.append(f"    {c} {field}" + "".join(f"[{d}]" for d in dims) + ";")
        result.extend(
            ["};", f'static_assert(sizeof({name}) == {typ.itemsize}, "ABI mismatch");']
        )
    return "\n".join(result)


def board_array(game):
    b = np.zeros(1, BOARD)[0]
    m = game.state.board.map
    for name in ("tile", "incident", "port", "args"):
        b[name].fill(-1)
    for e, (a, z) in enumerate(EDGES):
        b["edge"][e] = (a, z)
        for n, v in ((a, z), (z, a)):
            b["adj"][n] = int(b["adj"][n]) | 1 << v
            b["incident"][n, list(b["incident"][n]).index(-1)] = e
    for n in range(54):
        for j, t in enumerate(m.adjacent_tiles[n]):
            b["tile"][n, j] = t.id
        b["base_prod"][n] = [m.node_production[n][r] for r in R]
    for res, nodes in m.port_nodes.items():
        b["port"][list(nodes)] = R.index(res) if res else 5
    for i, t in m.tiles_by_id.items():
        b["around"][i] = sum(1 << n for n in t.nodes.values())
        b["res"][i] = R.index(t.resource) if t.resource else -1
        b["number"][i] = t.number or 0
        b["prob"][i] = number_probability(t.number) if t.number else 0
    for i, (kind, v) in enumerate(TABLE):
        a = b["args"][i]
        if i < ROAD or HOUSE <= i < BUY:
            b["node_id"][int(i >= HOUSE), v] = i
            a[0] = v
        elif DISCARD <= i < END or MONO <= i < FREE:
            a[0] = R.index(v)
        elif TRADE <= i < ROBBER:
            a[:] = R.index(v[0]), R.index(v[-1]), v.count(v[0])
        elif ROBBER <= i < KNIGHT:
            a[:2] = m.tiles[v[0]].id, (-1 if v[1] is None else COLORS.index(v[1]))
        elif PLENTY <= i < ROLL:
            a[: len(v)] = [R.index(r) for r in v]
    return b


def state_array(game):
    """Independent projection from the pinned engine, also used by the replay audit."""
    s, b = game.state, game.state.board
    a = np.zeros(1, STATE)[0]
    a["vacant"] = sum(1 << n for n in b.board_buildable_ids)
    a["actor"], a["turn"], a["turns"] = (
        s.current_player_index,
        s.current_turn_index,
        s.num_turns,
    )
    a["prompt"] = list(core.ActionPrompt).index(s.current_prompt)
    a["moving"], a["free"] = s.is_moving_knight, s.free_roads_available
    a["robber"] = b.map.tiles[b.robber_coordinate].id
    a["award"] = -1 if b.road_color is None else s.colors.index(b.road_color)
    a["threshold"], a["army"] = b.road_length, -1
    a["bank"], a["discard"] = s.resource_freqdeck, s.discard_counts
    a["deck_n"] = len(s.development_listdeck)
    a["deck"][: a["deck_n"]] = [D.index(d) for d in s.development_listdeck]
    for e, edge in enumerate(EDGES):
        if edge in b.roads:
            a["road"][e] = s.colors.index(b.roads[edge]) + 1
    for p, c in enumerate(s.colors):
        get = lambda key: s.player_state[f"P{p}_{key}"]
        for name, kind in [("houses", SETTLEMENT), ("cities", CITY)]:
            nodes = s.buildings_by_color[c][kind]
            a[name][p, : len(nodes)] = nodes
            a["building"][nodes] = p + 1 + 4 * (kind == CITY)
        a["connected"][p] = sum(1 << n for n in set().union(*b.connected_components[c]))
        for name, values in [("hand", R), ("dev", D), ("played", D), ("old", D[:-1])]:
            key = {
                "hand": "{}_IN_HAND",
                "dev": "{}_IN_HAND",
                "played": "PLAYED_{}",
                "old": "{}_OWNED_AT_START",
            }[name]
            a[name][p, : len(values)] = [get(key.format(x)) for x in values]
        for name, key in [
            ("vp", "VICTORY_POINTS"),
            ("length", "LONGEST_ROAD_LENGTH"),
            ("rolled", "HAS_ROLLED"),
            ("used", "HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"),
        ]:
            a[name][p] = get(key)
        a["board_length"][p] = b.road_lengths.get(c, 0)
        a["nh"][p], a["nc"][p], a["nr"][p] = (
            5 - get("SETTLEMENTS_AVAILABLE"),
            4 - get("CITIES_AVAILABLE"),
            15 - get("ROADS_AVAILABLE"),
        )
        if get("HAS_ARMY"):
            a["army"] = p
    return a
