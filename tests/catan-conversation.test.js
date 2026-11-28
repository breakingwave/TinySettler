import assert from 'node:assert/strict';
import test from 'node:test';
import {catanGamePrompt, catanStatePrompt} from '../src/catan-conversation.js';
import {thinkingDeadlines} from '../src/catan-thinking.js';

const board = {
  nodes:[{id:0, owner:'RED', building:'SETTLEMENT'}, {id:1, owner:null}],
  tiles:[{id:0, resource:'WOOD', number:8, nodes:[0, 1]}],
  edges:[{a:0, b:1}],
  roads:[],
  ports:[{resource:'ANY', nodes:[0, 1]}],
  robber:0,
};
const state = {
  board, hand:{WOOD:1}, development:{}, players:[], events:[],
  turn:8, maxTurns:60, phase:'PLAY_TURN',
  actions:[{id:0, label:'end_turn'}, {id:1, label:'build_city N0'}],
};

test('board prefix stays identical while each suffix contains a complete current position', () => {
  const changed = structuredClone(state);
  changed.turn++;
  changed.board.nodes[0].building = 'CITY';
  changed.board.roads = [{a:0, b:1, owner:'RED'}];
  changed.hand.WOOD = 0;
  changed.events = ['stale event', 'recent 1', 'recent 2', 'recent 3', 'recent 4'];
  changed.actions = [{id:0, label:'end_turn'}, {id:1, label:'buy_development_card'}];
  const prefix = catanGamePrompt(board);
  const suffix = catanStatePrompt(changed, 128);
  assert.equal(prefix, catanGamePrompt(changed.board));
  assert.match(prefix, /T0 wood8 touches 0,1/);
  assert.doesNotMatch(prefix, /settlement N0|N0=RED|My cards|Turn 8/);
  assert.match(suffix, /All buildings: N0=RED city/);
  assert.match(suffix, /All roads: N0-N1=RED/);
  assert.match(suffix, /My cards: none/);
  assert.match(suffix, /1: buy_development_card/);
  assert.match(suffix, /recent 1; recent 2; recent 3; recent 4/);
  assert.doesNotMatch(suffix, /stale event|build_city|Fixed map|Road neighbors/);
  assert.notEqual(prefix, catanGamePrompt({...board, tiles:[{...board.tiles[0], number:6}]}));
});

test('extended thinking gives two-move comparisons time to finish', () => {
  assert.match(catanStatePrompt(state, 384), /compare exactly two distinct legal moves by their current IDs/);
  assert.match(catanStatePrompt(state, 256), /Compare at most two moves/);
  assert.doesNotMatch(catanStatePrompt({...state, actions:state.actions.slice(0, 1)}, 384), /compare exactly two/);
  const baseline = thinkingDeadlines(256);
  const extended = thinkingDeadlines(384);
  assert.ok(extended.reasoningDecodeMs > baseline.reasoningDecodeMs);
  assert.ok(extended.reasoningWallMs > extended.reasoningDecodeMs);
});
