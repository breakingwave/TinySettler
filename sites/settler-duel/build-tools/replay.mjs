// Replay seeded test islands; the live game uses browser entropy for each layout.
import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {Game, prepareAssets} from '../dist/engine.js';
import {freshLayout} from '../dist/island.js';
const asset = name => fs.readFile(new URL('../dist/game/' + name, import.meta.url));
const [metadata, rules, weights, base] = await Promise.all(['model.json', 'rules.wasm', 'selfplay-1900.f32', 'base.bin'].map(asset));
const meta = JSON.parse(metadata), assets = await prepareAssets(meta, rules, weights, base);
const hash = data => createHash('sha256').update(data).digest('hex');
let rng = 20261119;
const pick = max => {
  rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
  return Math.floor(rng / 4294967296 * max);
};
const results = [], islands = new Set();
for (let i = 0; i < 1200; i++) {
  const layout = freshLayout(meta, pick);
  const id = JSON.stringify(layout);
  if (islands.has(id)) throw Error('Repeated test layout');
  islands.add(id);
  if (i % 150 !== 0) continue;
  const seed = 119620 + i;
  const g = new Game(assets, layout, seed, (i / 150) % 2);
  const row = {layout, seed, board:hash(g.b), deck:[...g.state('deck',25)], moves:[]};
  while (g.winner < 0) {
    if (g.history.length > 2500) throw Error('Nonterminal game');
    const legal = g.legal(), choice = g.policy();
    const obs = hash(new Uint8Array(g.s.buffer, g.api.encoded(), 884 * 4));
    const outcome = g.play(choice);
    row.moves.push({legal, obs, choice, outcome});
  }
  results.push({...row, winner:g.winner});
}
process.stdout.write(JSON.stringify({distinctLayouts:islands.size, games:results}));
