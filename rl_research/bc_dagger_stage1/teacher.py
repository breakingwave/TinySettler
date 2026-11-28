"""Auditable exhaustive primitive-action expectiminimax reference.

Belief v3: two uniformly shuffled remaining-card worlds conditional on own cards,
public played types and public purchase counts. Opponent new/old holdings are
sampled conditional on public purchases since their last END_TURN. This is a
finite-world approximation, not an exact posterior over strategic play. Worlds
are rejection-sampled conditional on the publicly observed ongoing game: no
opponent can already have ten actual VP, including at earlier public award
peaks. The root own known hand is preserved. Public geometry/award replay
recovers a hard cap on retained hidden VP without inspecting private draws.

Terminal utility +/-1e18 exceeds a conservative 1e17 heuristic bound: BASE has
at most 5 settlements, 4 cities, 15 roads/player, 95 resources, 25 dev cards,
54 nodes and 19 producing tiles. Public VP <=17 contributes <=5.1e15;
all production/reachability terms are bounded well below 1e12. No infinities.
"""
from collections import Counter
import copy
import hashlib
import importlib.metadata
from pathlib import Path
import catanatron
import json
import math
import random
import time
import weakref
from types import SimpleNamespace

import numpy as np
from catanatron.models.actions import generate_playable_actions
from catanatron.models.board import Board
from catanatron.state import PLAYER_INITIAL_STATE
from catanatron.models.decks import starting_devcard_bank
from catanatron.models.enums import ActionType, ActionRecord, DEVELOPMENT_CARDS, RESOURCES
from catanatron.players.value import base_fn, DEFAULT_WEIGHTS
from catanatron.state_functions import (player_key, maintain_longest_road,
    get_largest_army, maintain_largest_army)
from .core import action_id, SCHEMA_HASH, ACTION_HASH

ENGINE_ROOT = Path(catanatron.__file__).parent
ENGINE_SOURCE_HASH = hashlib.sha256(b''.join(
    str(p.relative_to(ENGINE_ROOT)).encode()+p.read_bytes()
    for p in sorted(ENGINE_ROOT.rglob('*.py')))).hexdigest()
TEACHER_SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
CONFIG = dict(name='open-ab2-exhaustive-v3', worlds=2, depth=2,
              terminal_utility=1e18, heuristic_bound=1e17,
              belief='public-count-old-new-uniform-historical-nonterminal-v3', weights=DEFAULT_WEIGHTS,
              source_hash=TEACHER_SOURCE_HASH, engine_source_hash=ENGINE_SOURCE_HASH,
              engine_version=importlib.metadata.version('catanatron'),
              engine_provenance=importlib.metadata.distribution('catanatron').read_text('direct_url.json'),
              schema_hash=SCHEMA_HASH, action_hash=ACTION_HASH)
TEACHER_HASH = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()
_VALUE = base_fn(dict(DEFAULT_WEIGHTS))


class RootTimeout(Exception):
    pass


def isolated_copy(game):
    """Engine copy aliases both RNGs; explicitly clone those aliases."""
    child = game.copy()
    child.random = random.Random()
    child.random.setstate(game.random.getstate())
    child.state.random = child.random
    # NetworkX lazily caches graph views even for queries; isolate those too.
    child.state.board.buildable_subgraph = copy.deepcopy(game.state.board.buildable_subgraph)
    child.playable_actions = list(game.playable_actions)
    return child


def _public_inventory(game, root):
    pool = Counter(starting_devcard_bank())
    own = player_key(game.state, root)
    for card in DEVELOPMENT_CARDS:
        pool[card] -= game.state.player_state[f'{own}_{card}_IN_HAND']
    # Counters of played types are public. No hidden buy result is inspected.
    for color in game.state.colors:
        key = player_key(game.state, color)
        for card in DEVELOPMENT_CARDS:
            pool[card] -= game.state.player_state[f'{key}_PLAYED_{card}']
    if any(n < 0 for n in pool.values()):
        raise ValueError('inconsistent public development inventory')
    return pool


# Invisible optimization: cache public-only replay state outside the live Game.
# Every call checks the complete public prefix, so truncation/history mutation
# invalidates the cache. Weak keys prevent retaining completed episode objects.
_PUBLIC_REPLAYS = weakref.WeakKeyDictionary()
_PUBLIC_GEOMETRY = {ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY, ActionType.BUILD_ROAD}


def _public_signature(record):
    action = record.action
    value = action.value if action.action_type in _PUBLIC_GEOMETRY else None
    return action.color, action.action_type, value


def advance_vp_caps(caps, public_vps, bought_color=None, target=10):
    """Pure hard-constraint update, exposed for hand-computed award fixtures."""
    updated = dict(caps)
    if bought_color is not None:
        updated[bought_color] += 1
    for color, vp in public_vps.items():
        updated[color] = min(5,updated[color],target-1-vp)
        if updated[color] < 0:
            raise ValueError('teacher root history already has public terminal winner')
    return updated


def public_development_vp_caps(game, check=lambda: None):
    """Maximum retained hidden VPs compatible with ALL observed nonterminal roots.

    Start with zero holdings. A purchase can increase retained VP count by one;
    no public card play can remove a VP. After every historical action constrain
    cap <= target-1-public_vps. Therefore past award loss never relaxes the cap.
    This is equivalent to assigning retained VPs to the latest purchase slots.
    Geometry and awards use the pinned engine's own Board/award implementations.
    """
    signatures = []
    for record in game.state.action_records:
        check()
        signatures.append(_public_signature(record))
    cached = _PUBLIC_REPLAYS.get(game)
    if (cached is None or cached['map'] is not game.state.board.map or
            len(cached['prefix']) > len(signatures) or
            cached['prefix'] != signatures[:len(cached['prefix'])]):
        public = SimpleNamespace(colors=game.state.colors,
            color_to_index=dict(game.state.color_to_index), player_state={})
        for color in public.colors:
            key = player_key(public, color)
            public.player_state.update({f'{key}_{k}':v for k,v in PLAYER_INITIAL_STATE.items()})
        board = Board(game.state.board.map)
        board.buildable_subgraph = copy.deepcopy(board.buildable_subgraph)
        cached = dict(map=game.state.board.map, prefix=[], public=public,
                      board=board, caps={c:0 for c in public.colors},
                      settlements=0, initial_roads=0)
        _PUBLIC_REPLAYS[game] = cached
    public, board, caps = cached['public'], cached['board'], cached['caps']
    for signature in signatures[len(cached['prefix']):]:
        check()
        color, kind, value = signature
        key = player_key(public,color)
        if kind == ActionType.BUILD_SETTLEMENT:
            initial = cached['settlements'] < 2*len(public.colors)
            road_update = board.build_settlement(color,value,initial)
            cached['settlements'] += 1
            public.player_state[key+'_VICTORY_POINTS'] += 1
            if not initial:
                maintain_longest_road(public,*road_update)
        elif kind == ActionType.BUILD_CITY:
            board.build_city(color,value)
            public.player_state[key+'_VICTORY_POINTS'] += 1
        elif kind == ActionType.BUILD_ROAD:
            road_update = board.build_road(color,value)
            initial = cached['initial_roads'] < 2*len(public.colors)
            if initial:
                cached['initial_roads'] += 1
            else:
                maintain_longest_road(public,*road_update)
        elif kind == ActionType.PLAY_KNIGHT_CARD:
            previous_color, previous_size = get_largest_army(public)
            public.player_state[key+'_PLAYED_KNIGHT'] += 1
            maintain_largest_army(public,color,previous_color,previous_size)
        updated_caps = advance_vp_caps(caps,
            {c:public.player_state[player_key(public,c)+'_VICTORY_POINTS'] for c in public.colors},
            color if kind == ActionType.BUY_DEVELOPMENT_CARD else None,game.vps_to_win)
        caps.update(updated_caps)
        # Commit only successful replay steps; a deadline cannot leave its prefix
        # pointing behind already-updated state because checks occur before steps.
        cached['prefix'].append(signature)
    for color in public.colors:
        key = player_key(public,color)
        if public.player_state[key+'_VICTORY_POINTS'] != game.state.player_state[key+'_VICTORY_POINTS']:
            raise ValueError('public geometry/award history does not match live public victory points')
    return dict(caps)


def sample_worlds(game, root, seed, count=2, check=lambda: None):
    pool = _public_inventory(game, root)
    vp_caps = public_development_vp_caps(game,check)
    # Public purchase count minus played count, independent of true allocation.
    buys = Counter()
    new = Counter()
    for record in game.state.action_records:
        action = record.action
        if action.action_type == ActionType.BUY_DEVELOPMENT_CARD:
            buys[action.color] += 1
            new[action.color] += 1
        elif action.action_type == ActionType.END_TURN:
            new[action.color] = 0
    for index in range(count):
        rng = random.Random(f'{seed}:world:{index}')
        for attempt in range(10000):
            check()
            world = isolated_copy(game)
            cards = list(pool.elements())
            rng.shuffle(cards)
            valid = True
            for color in game.state.colors:
                if color == root:
                    continue
                key = player_key(world.state, color)
                played = sum(world.state.player_state[f'{key}_PLAYED_{c}'] for c in DEVELOPMENT_CARDS)
                number = buys[color] - played
                if number < 0 or number > len(cards) or new[color] > number:
                    raise ValueError('inconsistent public purchase history')
                # Separate old/new assignment gives eligibility without reading flags.
                held = cards[:number]
                del cards[:number]
                old = Counter(held[:number-new[color]])
                held = Counter(held)
                for card in DEVELOPMENT_CARDS:
                    world.state.player_state[f'{key}_{card}_IN_HAND'] = held[card]
                    if card != 'VICTORY_POINT':
                        world.state.player_state[f'{key}_{card}_OWNED_AT_START'] = old[card] > 0
                actual_vps = world.state.player_state[f'{key}_VICTORY_POINTS'] + held['VICTORY_POINT']
                world.state.player_state[f'{key}_ACTUAL_VICTORY_POINTS'] = actual_vps
                # A root query is made only while observed gameplay is ongoing.
                # Never consult the real opponent's actual/hidden score here.
                if actual_vps >= game.vps_to_win or held['VICTORY_POINT'] > vp_caps[color]:
                    valid = False
            if valid:
                break
        else:
            raise ValueError('no observation-consistent nonterminal development world after 10000 attempts')
        world.state.development_listdeck = cards
        world.random = random.Random(f'{seed}:planning:{index}')
        world.state.random = world.random
        # History is not consulted in expansion, but remove private buy results
        # so branch copies cannot accidentally expose an actual deck allocation.
        world.state.action_records = [
            ActionRecord(type(r.action)(r.action.color, r.action.action_type, None), None)
            if r.action.action_type == ActionType.BUY_DEVELOPMENT_CARD else r
            for r in game.state.action_records]
        world.playable_actions = generate_playable_actions(world.state)
        identity = hashlib.sha256(json.dumps([index, seed, cards,
            [world.state.player_state[f'{player_key(world.state,c)}_{d}_IN_HAND']
             for c in world.state.colors for d in DEVELOPMENT_CARDS]], default=str).encode()).hexdigest()
        yield world, identity


def resource_totals(game):
    return tuple(game.state.resource_freqdeck[i] + sum(
        game.state.player_state[f'{player_key(game.state,c)}_{r}_IN_HAND']
        for c in game.state.colors) for i, r in enumerate(RESOURCES))


def development_totals(game):
    counts = Counter(game.state.development_listdeck)
    for color in game.state.colors:
        key = player_key(game.state, color)
        for card in DEVELOPMENT_CARDS:
            counts[card] += game.state.player_state[f'{key}_{card}_IN_HAND']
            counts[card] += game.state.player_state[f'{key}_PLAYED_{card}']
    return counts


def outcomes(game, action, check=lambda: None):
    """Explicit replay outcomes; every branch asserts realized result/conservation."""
    check()
    kind = action.action_type
    if kind == ActionType.ROLL:
        specs = [((s//2, (s+1)//2), (6-abs(7-s))/36) for s in range(2,13)]
    elif kind == ActionType.BUY_DEVELOPMENT_CARD:
        deck = Counter(game.state.development_listdeck)
        specs = [(card, deck[card]/sum(deck.values())) for card in DEVELOPMENT_CARDS if deck[card]]
    elif kind == ActionType.MOVE_ROBBER and action.value[1] is not None:
        victim = player_key(game.state, action.value[1])
        hand = {r: game.state.player_state[f'{victim}_{r}_IN_HAND'] for r in RESOURCES}
        size = sum(hand.values())
        # Engine does not permit a victim with an empty hand.
        if size == 0:
            raise ValueError('robber victim has no resources')
        specs = [(r, hand[r]/size) for r in RESOURCES if hand[r]]
    else:
        specs = [(None, 1.0)]
    assert math.isclose(sum(p for _,p in specs), 1.0, abs_tol=1e-14)
    resources = resource_totals(game)
    devs = development_totals(game)
    for result, probability in specs:
        check()
        child = isolated_copy(game)
        stochastic = kind in (ActionType.ROLL, ActionType.BUY_DEVELOPMENT_CARD) or (
            kind == ActionType.MOVE_ROBBER and action.value[1] is not None)
        record = child.execute(action, validate_action=False,
            action_record=ActionRecord(action, result) if stochastic else None)
        if stochastic:
            assert record.result == result, (record, result)
        assert resource_totals(child) == resources
        assert development_totals(child) == devs
        if kind == ActionType.BUY_DEVELOPMENT_CARD:
            assert len(child.state.development_listdeck) == len(game.state.development_listdeck)-1
            key = player_key(game.state, action.color)
            assert child.state.player_state[f'{key}_{result}_IN_HAND'] == game.state.player_state[f'{key}_{result}_IN_HAND']+1
        yield child, float(probability)


def leaf_value(game, root):
    winner = game.winning_color()
    if winner is not None:
        return np.float64(1e18 if winner == root else -1e18)
    value = np.float64(_VALUE(game, root))
    assert np.isfinite(value) and abs(value) < 1e17
    return value


def expectiminimax(game, root, depth, check=lambda: None, counter=None):
    """Depth counts all executed actions, including forced actions."""
    check()
    if counter is not None:
        counter[0] += 1
    if depth == 0 or game.winning_color() is not None:
        return leaf_value(game, root)
    values = []
    for action in game.playable_actions:
        check()
        values.append(sum(np.float64(p)*expectiminimax(child,root,depth-1,check,counter)
                          for child,p in outcomes(game, action, check)))
    return max(values) if game.state.current_color() == root else min(values)


def score(game, planning_seed, deadline_seconds=30.0, depth=2):
    tick = time.monotonic()
    deadline = tick + deadline_seconds
    def check():
        if time.monotonic() >= deadline:
            raise RootTimeout()
    root = game.state.current_color()
    actions = list(game.playable_actions)
    ids = [action_id(a,root) for a in actions]
    values, world_ids, counter = [], [], [0]
    result = dict(ids=ids, scores=[], best=[], selected=None, complete=False,
                  elapsed=0.0, expansions=0, world_ids=world_ids,
                  planning_seed=planning_seed, teacher_hash=TEACHER_HASH,
                  depth=depth, margin=None)
    try:
        check()
        worlds = list(sample_worlds(game, root, planning_seed, check=check))
        world_ids.extend(identity for _,identity in worlds)
        for action in actions:
            check()
            value = np.float64(0)
            for world,_ in worlds:
                for child,p in outcomes(world,action,check):
                    value += np.float64(p/len(worlds))*expectiminimax(child,root,depth-1,check,counter)
            values.append(float(value))
        best_value = max(values)
        best = [aid for aid,v in zip(ids,values) if v == best_value]
        lesser = [v for v in values if v < best_value]
        result.update(scores=values,best=best,selected=min(best),complete=True,
                      margin=best_value-max(lesser) if lesser else None)
    except RootTimeout:
        # All partial root scores are discarded, never exposed as exact labels.
        pass
    result.update(elapsed=time.monotonic()-tick, expansions=counter[0])
    return result


def one_step(game, planning_seed, deadline_seconds=30.0):
    return score(game,planning_seed,deadline_seconds,depth=1)
