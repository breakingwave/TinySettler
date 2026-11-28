import {CATAN_SYSTEM} from './catan-agent.js';
import {EXTENDED_REASONING_TOKENS} from './catan-thinking.js';

export const CATAN_CONTEXT_TOKENS = 8192;

export function catanGamePrompt(board) {
  const neighbors = board.nodes.map(() => []);
  for (const {a, b} of board.edges) {
    neighbors[a].push(b);
    neighbors[b].push(a);
  }
  const tiles = board.tiles.map(({id, resource, number, nodes}) =>
    `T${id} ${resource.toLowerCase()}${number ?? ''} touches ${nodes.join(',')}`);
  const roads = neighbors.map((adjacent, id) => `${id}:${adjacent.join(',')}`);
  const ports = board.ports.map(({resource, nodes}) => `${resource.toLowerCase()}@${nodes.join(',')}`);
  return [
    CATAN_SYSTEM.replace('Reply only with', 'Give the final move as'),
    'A knight moves the robber and can steal 1 resource. Year of plenty takes 2 bank resources; monopoly takes 1 resource type from opponents; road building grants up to 2 free roads.',
    'Bank trade is 4:1. An occupied ANY port gives 3:1; a resource port gives 2:1 for its named resource.',
    'Each decision gives a complete snapshot of the current position. Use only the listed legal moves for this position.',
    'Fixed map. Numbers after touches are node IDs.',
    ...tiles,
    'Road neighbors by node: '+roads.join(' '),
    'Ports by node: '+ports.join(' '),
  ].join('\n');
}

export function catanStatePrompt(state, reasoningTokens = 0, compareTwo = reasoningTokens >= EXTENDED_REASONING_TOKENS) {
  const {board, hand, development} = state;
  const robber = board.tiles.find(tile => tile.id === board.robber);
  const cards = counts => Object.entries(counts)
    .filter(([, count]) => count > 0)
    .map(([name, count]) => `${name.toLowerCase()}=${count}`).join(' ') || 'none';
  const players = state.players.map(p =>
    `${p.color} ${p.points}VP ${p.resourceCount}resources ${p.developmentCount}dev ${p.playedKnights}knights road=${p.longestRoad}`);
  const buildings = board.nodes.filter(node => node.owner)
    .map(node => `N${node.id}=${node.owner} ${node.building.toLowerCase()}`);
  const roads = board.roads.map(edge => `N${edge.a}-N${edge.b}=${edge.owner}`);
  const words = Math.floor(reasoningTokens / 4);
  let instruction = 'Return only the action JSON.';
  if (reasoningTokens > 0) {
    instruction = compareTwo && state.actions.length >= 2
      ? `In up to ${words} words, compare exactly two distinct legal moves by their current IDs. Give one concrete consequence of each for production, resources, or victory points. Pick one of those two moves, close </think>, and give its action JSON.`
      : `Compare at most two moves in up to ${words} words. Close </think> and immediately give the action JSON.`;
  }
  return [
    `Turn ${state.turn}/${state.maxTurns}, ${state.phase}.`,
    `Robber: T${robber.id}, ${robber.resource.toLowerCase()}${robber.number ?? ''}, touching N${robber.nodes.join(',N')}.`,
    'My cards: '+cards(hand)+'. Development: '+cards(development)+'. Unlisted cards: 0.',
    'Players: '+players.join('; '),
    'All buildings: '+(buildings.join(', ') || 'none'),
    'All roads: '+(roads.join(', ') || 'none'),
    'Recent actions: '+state.events.slice(-4).join('; '),
    'Current legal moves:',
    ...state.actions.map(({id, label}) => `${id}: ${label}`),
    instruction,
  ].join('\n');
}

export function catanThinkingGrammar(actions) {
  const ids = actions.map(({id}) => JSON.stringify(String(id))).join(' | ');
  return [
    String.raw`root ::= draft "</think>" [ \n\r\t]{0,4} "{\"actionId\":" [ ]? action "}"`,
    'draft ::= [^<]+',
    `action ::= ${ids}`,
  ].join('\n');
}
