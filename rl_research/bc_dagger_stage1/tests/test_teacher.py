import copy
import pickle
import random
import unittest
from unittest.mock import patch

import numpy as np
from catanatron import Game
from catanatron.models.player import Player
from catanatron.models.enums import Action, ActionType, ActionRecord, RESOURCES, ActionPrompt
from catanatron.state_functions import player_key
from rl_research.bc_dagger_stage1.core import COLORS
from rl_research.bc_dagger_stage1.teacher import (
    score, outcomes, sample_worlds, leaf_value, isolated_copy, expectiminimax,
    resource_totals, development_totals, advance_vp_caps, public_development_vp_caps)


def game():
    return Game([Player(c) for c in COLORS], seed=123)


def physical(g):
    return pickle.dumps((g.state.player_state,g.state.action_records,g.playable_actions,
        g.random.getstate(),g.state.random.getstate(),g.state.development_listdeck,
        g.state.board,g.state.current_player_index))


def resources(g,color,**hand):
    key=player_key(g.state,color)
    for i,r in enumerate(RESOURCES):
        old=g.state.player_state[f'{key}_{r}_IN_HAND']
        value=hand.get(r,0)
        g.state.player_state[f'{key}_{r}_IN_HAND']=value
        g.state.resource_freqdeck[i]+=old-value


class TeacherTests(unittest.TestCase):
    def test_full_vector_float64_timeout_and_live_isolation(self):
        g=game();before=physical(g)
        a=score(g,77,30)
        self.assertTrue(a['complete'])
        self.assertEqual(len(a['scores']),len(g.playable_actions))
        self.assertTrue(np.isfinite(a['scores']).all())
        self.assertEqual(before,physical(g))
        self.assertEqual(a['scores'],score(g,77,30)['scores'])
        b=score(g,77,0)
        self.assertFalse(b['complete']);self.assertEqual(b['scores'],[])
        self.assertEqual(b['best'],[]);self.assertIsNone(b['selected'])

    def test_hidden_world_invariance(self):
        g=game();root=g.state.current_color();enemy=next(c for c in g.state.colors if c!=root)
        key=player_key(g.state,enemy)
        g.state.action_records.append(ActionRecord(Action(enemy,ActionType.BUY_DEVELOPMENT_CARD,'KNIGHT'),'KNIGHT'))
        g.state.player_state[f'{key}_KNIGHT_IN_HAND']=1
        g.state.development_listdeck.remove('KNIGHT')
        h=isolated_copy(g)
        h.state.development_listdeck.append('KNIGHT');h.state.development_listdeck.remove('VICTORY_POINT')
        h.state.player_state[f'{key}_KNIGHT_IN_HAND']=0
        h.state.player_state[f'{key}_VICTORY_POINT_IN_HAND']=1
        h.state.player_state[f'{key}_ACTUAL_VICTORY_POINTS']+=1
        h.state.player_state[f'{key}_KNIGHT_OWNED_AT_START']=True
        h.state.action_records[-1]=ActionRecord(Action(enemy,ActionType.BUY_DEVELOPMENT_CARD,'VICTORY_POINT'),'VICTORY_POINT')
        random.Random(999).shuffle(h.state.development_listdeck)
        a=score(g,17,30);b=score(h,17,30)
        self.assertTrue(a['complete'] and b['complete'])
        self.assertEqual(a['scores'],b['scores']);self.assertEqual(a['world_ids'],b['world_ids'])
        for world,_ in sample_worlds(g,root,17):
            self.assertEqual(development_totals(world),development_totals(g))

    def test_nonterminal_world_constraint_preserves_own_cards(self):
        g=game();root=g.state.current_color();enemy=next(c for c in g.state.colors if c!=root)
        own=player_key(g.state,root);other=player_key(g.state,enemy)
        g.state.development_listdeck.remove('MONOPOLY')
        g.state.player_state[own+'_MONOPOLY_IN_HAND']=1
        g.state.player_state[own+'_MONOPOLY_OWNED_AT_START']=True
        g.state.player_state[other+'_VICTORY_POINTS']=9
        g.state.player_state[other+'_ACTUAL_VICTORY_POINTS']=9
        for _ in range(4):
            g.state.development_listdeck.remove('KNIGHT')
            g.state.player_state[other+'_KNIGHT_IN_HAND']+=1
            g.state.action_records.append(ActionRecord(Action(enemy,ActionType.BUY_DEVELOPMENT_CARD,'KNIGHT'),'KNIGHT'))
        before=physical(g)
        # This sampler fixture supplies a public history cap explicitly; public
        # geometry/award reconstruction is tested independently below.
        for seed in range(20):
            with patch('rl_research.bc_dagger_stage1.teacher.public_development_vp_caps',return_value={root:1,enemy:0}):
                worlds=list(sample_worlds(g,root,seed))
            for world,_ in worlds:
                self.assertLess(world.state.player_state[other+'_ACTUAL_VICTORY_POINTS'],10)
                self.assertEqual(world.state.player_state[other+'_VICTORY_POINT_IN_HAND'],0)
                self.assertEqual(world.state.player_state[own+'_MONOPOLY_IN_HAND'],1)
                self.assertTrue(world.state.player_state[own+'_MONOPOLY_OWNED_AT_START'])
                self.assertEqual(development_totals(world),development_totals(g))
        self.assertEqual(before,physical(g))

    def test_historical_award_peak_and_recent_purchase_cap(self):
        color=COLORS[0]
        # Three old purchases could include VPs before the public peak.
        cap={color:3}
        cap=advance_vp_caps(cap,{color:9})
        self.assertEqual(cap[color],0)
        cap=advance_vp_caps(cap,{color:7})  # lose a two-VP public award
        self.assertEqual(cap[color],0)     # retained VP cannot disappear
        cap=advance_vp_caps(cap,{color:7},bought_color=color)
        self.assertEqual(cap[color],1)     # only a later purchase relaxes cap
        cap=advance_vp_caps(cap,{color:7},bought_color=color)
        self.assertEqual(cap[color],2)
        cap=advance_vp_caps(cap,{color:7},bought_color=color)
        self.assertEqual(cap[color],2)     # current nonterminal bound still applies

    def test_public_geometry_and_real_army_award_replay_cache(self):
        from catanatron.state_functions import get_largest_army, maintain_largest_army
        g=game()
        while g.state.is_initial_build_phase:g.execute(g.playable_actions[0])
        root=g.state.current_color();enemy=next(c for c in g.state.colors if c!=root)
        # Public events are sufficient: never store/read private buy results.
        for color,knights in [(root,3),(enemy,4)]:
            for _ in range(knights):
                g.state.action_records.append(ActionRecord(Action(color,ActionType.BUY_DEVELOPMENT_CARD,'KNIGHT'),'KNIGHT'))
                g.state.action_records.append(ActionRecord(Action(color,ActionType.END_TURN,None),None))
                before_color,before_size=get_largest_army(g.state)
                key=player_key(g.state,color)
                g.state.player_state[key+'_PLAYED_KNIGHT']+=1
                maintain_largest_army(g.state,color,before_color,before_size)
                g.state.action_records.append(ActionRecord(Action(color,ActionType.PLAY_KNIGHT_CARD,None),None))
            before=physical(g)
            cap=public_development_vp_caps(g)
            self.assertEqual(before,physical(g))
            self.assertEqual(cap[color],knights)
            self.assertEqual(cap,public_development_vp_caps(g))
        self.assertEqual(g.state.player_state[player_key(g.state,root)+'_VICTORY_POINTS'],2)
        self.assertEqual(g.state.player_state[player_key(g.state,enemy)+'_VICTORY_POINTS'],4)
        # Prefix mutation invalidates/rebuilds the invisible external cache.
        g.state.action_records.append(ActionRecord(Action(root,ActionType.BUY_DEVELOPMENT_CARD,None),None))
        self.assertEqual(public_development_vp_caps(g)[root],4)

    def test_explicit_dice_draw_theft_and_sibling_isolation(self):
        g=game();color=g.state.current_color();key=player_key(g.state,color)
        rolls=list(outcomes(g,Action(color,ActionType.ROLL,None)))
        self.assertEqual([sum(c.state.action_records[-1].result) for c,p in rolls],list(range(2,13)))
        self.assertAlmostEqual(sum(p for c,p in rolls),1)
        self.assertEqual([p for c,p in rolls],[(6-abs(7-s))/36 for s in range(2,13)])
        resources(g,color,SHEEP=1,WHEAT=1,ORE=1)
        before=physical(g)
        draws=list(outcomes(g,Action(color,ActionType.BUY_DEVELOPMENT_CARD,None)))
        self.assertEqual(len(draws),5);self.assertAlmostEqual(sum(p for c,p in draws),1)
        self.assertEqual(before,physical(g))
        sibling=physical(draws[1][0]);draws[0][0].state.player_state[key+'_WOOD_IN_HAND']+=1
        draws[0][0].random.random()
        self.assertEqual(sibling,physical(draws[1][0]))
        enemy=next(c for c in g.state.colors if c!=color)
        resources(g,enemy,WOOD=3,ORE=1)
        coordinate=next(c for c in g.state.board.map.land_tiles if c!=g.state.board.robber_coordinate)
        thefts=list(outcomes(g,Action(color,ActionType.MOVE_ROBBER,(coordinate,enemy))))
        self.assertEqual([c.state.action_records[-1].result for c,p in thefts],['WOOD','ORE'])
        self.assertEqual([p for c,p in thefts],[.75,.25])

    def test_rare_development_play_fixtures(self):
        from catanatron.models.actions import generate_playable_actions
        for card,kind in [('KNIGHT',ActionType.PLAY_KNIGHT_CARD),('MONOPOLY',ActionType.PLAY_MONOPOLY),('YEAR_OF_PLENTY',ActionType.PLAY_YEAR_OF_PLENTY),('ROAD_BUILDING',ActionType.PLAY_ROAD_BUILDING)]:
            with self.subTest(card=card):
                g=game()
                while g.state.is_initial_build_phase:
                    g.execute(g.playable_actions[0])
                color=g.state.current_color();key=player_key(g.state,color)
                g.state.development_listdeck.remove(card)
                g.state.player_state[f'{key}_{card}_IN_HAND']=1
                g.state.player_state[f'{key}_{card}_OWNED_AT_START']=True
                g.state.player_state[f'{key}_HAS_ROLLED']=True
                g.playable_actions=generate_playable_actions(g.state)
                actions=[a for a in g.playable_actions if a.action_type==kind]
                self.assertTrue(actions)
                child,p=next(outcomes(g,actions[0]))
                self.assertEqual(p,1)
                self.assertEqual(child.state.player_state[f'{key}_PLAYED_{card}'],1)
                self.assertEqual(development_totals(child),development_totals(g))

    def test_terminal_magnitude_and_perspective(self):
        g=game();root=g.state.current_color();enemy=next(c for c in g.state.colors if c!=root)
        base=leaf_value(g,root)
        g.state.player_state[player_key(g.state,root)+'_ACTUAL_VICTORY_POINTS']=10
        self.assertGreater(leaf_value(g,root),base)
        g.state.player_state[player_key(g.state,root)+'_ACTUAL_VICTORY_POINTS']=0
        g.state.player_state[player_key(g.state,enemy)+'_ACTUAL_VICTORY_POINTS']=10
        self.assertEqual(leaf_value(g,root),-1e18)

    def test_same_actor_and_out_of_turn_discard(self):
        g=game();root=g.state.current_color()
        child=next(outcomes(g,g.playable_actions[0]))[0]
        self.assertEqual(child.state.current_color(),root)
        # Actual forced discard transitions: current actor differs from turn owner.
        enemy=next(c for c in g.state.colors if c!=root)
        resources(g,enemy,WOOD=9,ORE=1)
        seven=[c for c,p in outcomes(g,Action(root,ActionType.ROLL,None)) if sum(c.state.action_records[-1].result)==7][0]
        self.assertEqual(seven.state.current_color(),enemy)
        self.assertEqual(seven.state.current_prompt,ActionPrompt.DISCARD)
        result=score(seven,41,30)
        self.assertTrue(result['complete'])
        self.assertEqual(len(result['scores']),len(seven.playable_actions))

    def test_hand_computed_chance_max_min(self):
        class State:
            def __init__(self,actor):self.actor=actor
            def current_color(self):return self.actor
        class Node:
            def __init__(self,actor,children=None,value=0):
                self.state=State(actor);self.children=children or {};self.value=value;self.playable_actions=list(self.children)
            def winning_color(self):return None
        # Root action A expectation .25*min(8,2)+.75*max(3,5)=4.25;
        # B expectation 4. Root's repeated turn must maximize.
        leaf=lambda v:Node('root',value=v)
        minimum=Node('other',{'x':[(leaf(8),1)],'y':[(leaf(2),1)]})
        maximum=Node('root',{'x':[(leaf(3),1)],'y':[(leaf(5),1)]})
        root=Node('root',{'A':[(minimum,.25),(maximum,.75)],'B':[(Node('root',{'x':[(leaf(4),1)]}),1)]})
        with patch('rl_research.bc_dagger_stage1.teacher.outcomes',lambda g,a,check:g.children[a]),patch('rl_research.bc_dagger_stage1.teacher.leaf_value',lambda g,r:np.float64(g.value)):
            self.assertEqual(expectiminimax(root,'root',2),4.25)

if __name__=='__main__':unittest.main()
