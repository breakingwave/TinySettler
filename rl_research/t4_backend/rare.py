"""Target the rare prompts in short recorded fixtures and an explicit road cut."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from catanatron import state_functions as sf
from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import ActionPrompt
from rl_research.bc_alpha_ppo import rollout
from rl_research.bc_dagger_stage1 import core, teacher
from .backend import Backend, Batch, sample
from .layout import board_array, state_array, STATE, EDGES
from .parity import DATA, difference, result_code


def compare(actual, game):
    ref = state_array(game)
    for k in STATE.names:
        if k not in ('buys','newcards','cap'):
            difference(actual[k], ref[k], k)


def road_cut(b, manifest):
    # A six-edge chain, plowed in the middle by a settlement reached via
    # the third incident edge. Seat one already holds a five-edge road.
    import networkx as nx
    graph = nx.Graph(EDGES)
    def paths(n, length, prefix):
        if length==0:
            yield prefix
        else:
            for v in graph[n]:
                if v not in prefix:
                    yield from paths(v,length-1,prefix+[v])
    for chain in paths(0,6,[0]):
        center = chain[3]
        side = set(graph[center])-set(chain)
        if not side:
            continue
        connector = min(side)
        other = next((t for t in paths(connector,4,[connector]) if not set(t)&set(chain)),None)
        if other is not None and not graph.has_edge(chain[0],other[-1]):
            break
    else:
        raise AssertionError("No road-cut geometry")
    g = core.make_game(manifest,77)
    s = g.state
    for p, route in enumerate([chain,[*reversed(other),center]]):
        c = s.colors[p]
        s.board.build_settlement(c,route[0],True)
        sf.build_settlement(s,c,route[0],True)
        for nodes in zip(route,route[1:]):
            edge = tuple(sorted(nodes))
            award = s.board.build_road(c,edge)
            sf.build_road(s,c,edge,True)
            sf.maintain_longest_road(s,*award)
    s.is_initial_build_phase=False
    s.current_player_index=s.current_turn_index=1
    s.current_prompt=ActionPrompt.PLAY_TURN
    s.player_state['P1_HAS_ROLLED']=True
    for j,r in enumerate(core.RESOURCES[:4]):
        s.player_state['P1_'+r+'_IN_HAND']=1
        s.resource_freqdeck[j]-=1
    g.playable_actions=generate_playable_actions(s)
    board = board_array(g)
    batch = Batch(b,[board],[state_array(g)])
    id = int(board['node_id'][1,center])
    if not batch.masks()[0,id] or s.board.road_color!=s.colors[0]:
        raise AssertionError("Road-cut precondition")
    g.execute(core.legal_actions(g)[id])
    batch.step([id],[-1])
    compare(batch.snapshot()[0],g)
    difference(batch.snapshot()[0]['award'],1,'transferred road')
    return dict(chain=chain,other=other,settlement=center,road_lengths=batch.snapshot()[0]['length'].tolist())


def run(device):
    b = Backend(device)
    layouts = rollout.load_boards(DATA/'boards.json')
    cases = dict(road_cut=road_cut(b,layouts[0]))
    for episode_id in ['013c2ac3ce99140e3d3db59e','082d977381a97ddf6ba056d2','0a617cf0bcc01a872c348c71']:
        with gzip.open(DATA/'bc/episodes'/f'{episode_id}.json.gz','rt') as f:
            episode = json.load(f)
        meta = episode['summary']
        g = core.make_game(layouts[meta['board_id']],meta['episode_seed'])
        batch = Batch(b,[board_array(g)],[state_array(g)])
        for row in episode['rows']:
            id = row['executed']
            before = batch.snapshot()[0].copy()
            p=int(before['actor'])
            if before['newcards'][1-p] or int(before['dev'][1-p].sum())>0:
                if 'hidden_world_eligibility' not in cases:
                    compare_worlds(cases, batch, g, row)
            record = g.execute(core.legal_actions(g)[id])
            chance = result_code(id,record.result)
            batch.step([id],[chance])
            after=batch.snapshot()[0]
            if 181<=id<186 and p!=before['turn']:
                difference(int(after['discard'][p]),int(before['discard'][p])-1,'pending discard')
                cases.setdefault('out_of_turn_discard',row['event_id'])
            if 247<=id<304 and chance>=0:
                difference(after['hand'][p, chance],before['hand'][p, chance]+1,'stolen resource')
                difference(after['hand'][1-p, chance],before['hand'][1-p, chance]-1,'victim hand')
                cases.setdefault('robber_theft',row['event_id'])
            if id==180 and chance==0 and before['dev'][p,0]==0:
                difference(batch.masks()[0,304],False,'new knight eligibility')
                cases.setdefault('new_knight',row['event_id'])
            if id==304:
                difference(before['old'][p,0],1,'mature knight')
                difference(after['used'][p],1,'one development play per turn')
                cases.setdefault('mature_knight',row['event_id'])
            compare(after,g)
    if len(cases)!=6:
        raise AssertionError(cases)
    return cases


def compare_worlds(cases,batch,game,row):
    s=batch.snapshot()[0]
    worlds, hashes=sample(s,123,True)
    refs=list(teacher.sample_worlds(game,game.state.current_color(),123))
    for w,(ref,digest),actual in zip(worlds,refs,hashes):
        difference(actual,digest,'world identity')
        compare(w,ref)
    obscured=s.copy()
    q=1-int(s['actor'])
    obscured['dev'][q]=0
    obscured['old'][q]=0
    obscured['deck'][:]=4
    alternative,ids=sample(obscured,123,True)
    difference(hashes,ids,'hidden information')
    for a,b in zip(alternative,worlds):
        for k in STATE.names:
            difference(a[k],b[k],k)
    cases['hidden_world_eligibility']=row['event_id']


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cuda','cpu'],required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    cases=run(a.device)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'rare.json').write_text(json.dumps(dict(device=a.device,cases=cases),indent=2)+'\n')
