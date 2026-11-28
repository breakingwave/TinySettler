"""Versioned open-resource observations, fixed layouts and fresh policy/value model."""
import copy
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from catanatron import Game, Color
from catanatron.models.player import Player
from catanatron.models.enums import ActionPrompt, ActionType, Action, DEVELOPMENT_CARDS, RESOURCES
from catanatron.features import create_sample, get_feature_ordering
from catanatron.state_functions import player_key
from catanatron.gym.envs.action_space import get_action_array

COLORS = (Color.RED, Color.BLUE)
RESOURCE_ORDER = ('BRICK', 'WOOD', 'SHEEP', 'WHEAT', 'ORE')
SCHEMA = 'open-resources-884-v1'
TABLE = get_action_array(COLORS, 'BASE')
INDEX = {a: i for i, a in enumerate(TABLE)}
assert len(TABLE) == len(INDEX) == 332
FEATURES = tuple(f for f in get_feature_ordering(2) if not f.startswith('BANK_'))
TAIL = ['prompt_'+p.value for p in ActionPrompt] + ['acting_self','turn_self','setup','discarding','moving_knight','road_building','free_roads','resolving_trade','turns_already_divided_1000','target_vp','discard_threshold','self_pending_discard','opponent_pending_discard'] + ['own_age_'+d for d in DEVELOPMENT_CARDS if d != 'VICTORY_POINT']
FEATURE_NAMES = list(FEATURES) + [f'exact_tile_{t}_dice_{n}' for t in range(19) for n in range(13)] + TAIL
assert len(FEATURE_NAMES) == 879

def divisor(name):
    if name.startswith(('P0','P1')):
        if 'NUM_RESOURCES' in name: return 95
        if 'NUM_DEVS' in name: return 25
        if any('_'+r+'_IN_HAND' in name for r in RESOURCES): return 19
        if 'VPS' in name: return 10
        if 'CITIES_LEFT' in name: return 4
        if 'SETTLEMENTS_LEFT' in name: return 5
        if 'ROADS_LEFT' in name or 'LONGEST_ROAD' in name: return 15
        for d,total in [('KNIGHT',14),('MONOPOLY',2),('YEAR_OF_PLENTY',2),('ROAD_BUILDING',2),('VICTORY_POINT',5)]:
            if d in name and ('IN_HAND' in name or 'PLAYED' in name): return total
    return {'free_roads':2,'target_vp':10,'discard_threshold':7,'self_pending_discard':95,'opponent_pending_discard':95}.get(name,1)
DIV = np.array([divisor(n) for n in FEATURE_NAMES], np.float32)

def _json_default(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    raise TypeError(f'not JSON serializable: {type(value).__name__}')

def digest(value):
    # Stream canonical JSON; a full aggregate must not allocate a giant string.
    h=hashlib.sha256()
    encode_json=lambda item: json.dumps(item,sort_keys=True,separators=(',',':'),default=_json_default).encode()
    if isinstance(value,(list,tuple)):
        h.update(b'[')
        for i,item in enumerate(value):
            if i: h.update(b',')
            h.update(encode_json(item))
        h.update(b']')
    else:
        h.update(encode_json(value))
    return h.hexdigest()

def compact_row(row):
    """Canonical fitting representation, mutating only in-memory row storage."""
    row['x']=np.asarray(row['x'],dtype=np.float32)
    row['mask']=np.asarray(row['mask'],dtype=bool)
    if row['x'].shape!=(884,) or row['mask'].shape!=(332,) or not np.isfinite(row['x']).all():
        raise ValueError('observation/mask schema mismatch')
    if row.get('target') is not None: row['target']=np.asarray(row['target'],dtype=np.float32)
    for view in row.get('value_views',[]):
        view['x']=np.asarray(view['x'],dtype=np.float32)
        if view['x'].shape!=(884,) or not np.isfinite(view['x']).all(): raise ValueError('value observation schema mismatch')
    return row
ACTION_HASH = digest(repr(TABLE))
SCHEMA_HASH = digest([SCHEMA,FEATURE_NAMES,list(map(float,DIV)),RESOURCE_ORDER,ACTION_HASH])
CONTRACT = dict(schema=SCHEMA,schema_hash=SCHEMA_HASH,action_hash=ACTION_HASH,input_dim=884,actions=332,width=512,parameters=886605,rules='BASE-2p-10vp-discard7-no-domestic-v1')

def stable_seed(master, *parts):
    return int(digest([master,*parts])[:15],16)

def relative_value(kind,value,color):
    if kind == ActionType.MOVE_ROBBER and color == Color.BLUE:
        coordinate,victim=value
        if victim is not None: victim=Color.RED if victim == Color.BLUE else Color.BLUE
        return coordinate,victim
    return value

def action_id(action,color=None):
    color=action.color if color is None else color
    return INDEX[(action.action_type,relative_value(action.action_type,action.value,color))]

def decode(index,color):
    kind,value=TABLE[int(index)]
    return Action(color,kind,relative_value(kind,value,color))

def legal_actions(game):
    color=game.state.current_color()
    result={action_id(a,color):a for a in game.playable_actions}
    assert len(result)==len(game.playable_actions)
    return result

def encode(game,color):
    s=game.state;sample=create_sample(game,color)
    x=[float(sample[f]) for f in FEATURES]
    for _,tile in sorted(s.board.map.tiles_by_id.items()): x.extend(float(tile.number==n) for n in range(13))
    x.extend(float(s.current_prompt==p) for p in ActionPrompt)
    x.extend([s.current_color()==color,s.colors[s.current_turn_index]==color,s.is_initial_build_phase,s.is_discarding,s.is_moving_knight,s.is_road_building,s.free_roads_available,s.is_resolving_trade,s.num_turns/1000,10,7])
    own=s.colors.index(color);x.extend(s.discard_counts[(own+i)%2] for i in range(2));key=player_key(s,color)
    x.extend(float(s.player_state[key+'_'+c+'_OWNED_AT_START']) for c in DEVELOPMENT_CARDS if c!='VICTORY_POINT')
    opponent=s.colors[1-own];key=player_key(s,opponent)
    base=np.asarray(x,dtype=np.float32)/DIV
    out=np.concatenate([base,np.asarray([s.player_state[key+'_'+r+'_IN_HAND']/19 for r in RESOURCE_ORDER],np.float32)])
    assert out.shape==(884,) and np.isfinite(out).all()
    return out

def description(m):
    return [dict(coordinate=list(c),kind=type(t).__name__,resource=getattr(t,'resource',None),number=getattr(t,'number',None),direction=str(getattr(t,'direction',''))) for c,t in sorted(m.tiles.items())]

def fingerprint(m): return digest(description(m))

def generate_boards(count=1000,master_seed=20261116):
    if count != 1000: raise ValueError('contract requires exactly 1000 fixed layouts')
    rows=[];seen=set();i=0
    while len(rows)<count:
        seed=stable_seed(master_seed,'map',i);i+=1
        m=Game([Player(c) for c in COLORS],seed=seed).state.board.map
        h=fingerprint(m)
        if h in seen: continue
        seen.add(h);rows.append(dict(id=len(rows),generation_seed=seed,sha256=h,layout=description(m)))
    return dict(schema=SCHEMA,master_seed=master_seed,boards=rows,seed_derivation='SHA256 JSON [master,stage,board_id,episode_index,seat,stream], first 60 bits')

def make_game(board,seed):
    # Reconstruct against pinned engine, verify all serialized terrain/tokens/ports.
    m=Game([Player(c) for c in COLORS],seed=board['generation_seed']).state.board.map
    if fingerprint(m)!=board['sha256'] or description(m)!=board['layout']: raise ValueError('layout reconstruction mismatch')
    return Game([Player(c) for c in COLORS],seed=int(seed),catan_map=copy.deepcopy(m),discard_limit=7,vps_to_win=10)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(884,512),nn.Tanh(),nn.Linear(512,512),nn.Tanh())
        self.policy=nn.Linear(512,332);self.value=nn.Linear(512,1)
        assert sum(p.numel() for p in self.parameters())==886605
    def forward(self,x):
        h=self.body(x);return self.policy(h),self.value(h).squeeze(-1)

def validate_contract(contract):
    if contract != CONTRACT: raise ValueError('incompatible schema/action/model/rules contract')
