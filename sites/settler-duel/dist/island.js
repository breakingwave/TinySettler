// The standard BASE topology is fixed. All tile and harbor assignments are drawn per match.
function randomIndex(limit) {
  const words = new Uint32Array(1);
  const bound = 0x100000000 - (0x100000000 % limit);
  do { crypto.getRandomValues(words); } while (words[0] >= bound);
  return words[0] % limit;
}

function shuffled(values, pick) {
  const items = values.slice();
  for (let i = items.length - 1; i > 0; i--) {
    const j = pick(i + 1);
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

export function freshLayout(meta, pick = randomIndex) {
  return {terrain: shuffled(meta.generator.terrainBag, pick), harbors: shuffled(meta.generator.portBag, pick)};
}

function validBag(items, bag) {
  if (!Array.isArray(items) || items.length !== bag.length || !items.every(Number.isInteger)) return false;
  const counts = new Map();
  for (const item of bag) counts.set(item, (counts.get(item) || 0) + 1);
  for (const item of items) {
    if (!counts.get(item)) return false;
    counts.set(item, counts.get(item) - 1);
  }
  return true;
}

export function initializeIsland(meta, board, state, layout) {
  const gen = meta.generator;
  if (!layout || !validBag(layout.terrain, gen.terrainBag) || !validBag(layout.harbors, gen.portBag))
    throw Error('Invalid island layout');
  const offset = meta.boardFields;
  const floats = (Type, field, length) => new Type(board.buffer, board.byteOffset + offset[field], length);
  const baseline = floats(Float32Array, 'baseline', 884);
  const probability = floats(Float64Array, 'prob', 19);
  const production = floats(Float64Array, 'base_prod', 54 * 5);
  production.fill(0);
  let token = 0;
  for (const tile of gen.spiral) {
    const res = layout.terrain[tile];
    const desert = res === -1;
    const n = desert ? 0 : gen.spiralNumbers[token++];
    board[offset.res + tile] = res;
    board[offset.number + tile] = n;
    probability[tile] = gen.probabilities[n];
    baseline[gen.probabilityFeatures[tile]] = probability[tile];
    baseline[gen.robberFeatures[tile]] = Number(desert);
    for (const [r, index] of gen.terrainFeatures[tile].entries()) baseline[index] = Number(r === (desert ? 5 : res));
    const start = gen.diceFeatures[tile];
    baseline.fill(0, start, start + 13);
    if (desert) state[meta.stateFields.robber] = tile;
    else baseline[start + n] = 1;
  }
  for (const [tile, res] of layout.terrain.entries()) {
    if (res >= 0) for (const node of meta.tiles[tile][2]) production[node * 5 + res] += probability[tile];
  }
  for (const [i, res] of layout.harbors.entries()) {
    for (const node of meta.ports[i]) board[offset.port + node] = res;
    for (const [r, index] of gen.portFeatures[i].entries()) baseline[index] = Number(r === res);
  }
}
