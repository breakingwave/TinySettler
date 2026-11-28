import {initializeIsland} from './island.js';

export const resources = ['Wood', 'Brick', 'Sheep', 'Wheat', 'Ore'];
export const devCards = ['Knight', 'Year of Plenty', 'Monopoly', 'Road Building', 'Victory Point'];
export const sum = list => list.reduce((a, b) => a + b, 0);

async function bytes(file) {
  const response = await fetch(new URL('./game/' + file, import.meta.url));
  if (!response.ok) throw Error('Could not load ' + file);
  return response;
}

export async function loadAssets() {
  const [meta, wasm, weights, template] = await Promise.all([
    bytes('model.json').then(r => r.json()),
    bytes('rules.wasm').then(r => r.arrayBuffer()),
    bytes('selfplay-1900.f32').then(r => r.arrayBuffer()),
    bytes('base.bin').then(r => r.arrayBuffer())
  ]);
  return prepareAssets(meta, wasm, weights, template);
}

export async function legacyLayout(id) {
  if (!Number.isSafeInteger(id) || id < 0) throw Error('Invalid saved island');
  const records = new Int8Array(await (await bytes('legacy-layouts.bin')).arrayBuffer());
  const start = id * 28;
  if (start + 28 > records.length) throw Error('Unknown saved island');
  return {terrain: Array.from(records.subarray(start, start + 19)), harbors: Array.from(records.subarray(start + 19, start + 28))};
}

export async function prepareAssets(meta, wasm, weights, template) {
  const {instance} = await WebAssembly.instantiate(wasm, {env: {browser_tanh: Math.tanh}});
  const api = instance.exports;
  const memory = new Uint8Array(api.memory.buffer);
  if (weights.byteLength !== 886092 * 4 || template.byteLength !== meta.boardBytes + meta.stateBytes)
    throw Error('Invalid game data');
  memory.set(new Uint8Array(weights), api.weights_ptr());
  return {meta, api, memory, template: new Uint8Array(template)};
}

function randomStream(seed) {
  let state = seed >>> 0;
  return max => {
    state = (state + 0x6D2B79F5) >>> 0;
    let n = Math.imul(state ^ (state >>> 15), state | 1);
    n ^= n + Math.imul(n ^ (n >>> 7), n | 61);
    return Math.floor(((n ^ (n >>> 14)) >>> 0) / 4294967296 * max);
  };
}

export class Game {
  constructor(assets, layout, seed, human = 0) {
    const {meta, memory, template, api} = assets;
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff || ![0, 1].includes(human)) throw Error('Invalid match');
    Object.assign(this, {meta, api, layout, seed, human, history: [], events: [], dice: null});
    this.random = randomStream(seed);
    memory.set(template.subarray(0, meta.boardBytes), api.board_ptr());
    memory.set(template.subarray(meta.boardBytes), api.state_ptr());
    this.s = new Int8Array(memory.buffer, api.state_ptr(), meta.stateBytes);
    this.b = new Int8Array(memory.buffer, api.board_ptr(), meta.boardBytes);
    initializeIsland(meta, this.b, this.s, layout);
    const deck = this.state('deck', 25);
    for (let i = deck.length - 1; i > 0; i--) {
      const j = this.random(i + 1);
      [deck[i], deck[j]] = [deck[j], deck[i]];
    }
  }
  state(key, count = 1, offset = 0) {
    const start = this.meta.stateFields[key] + offset;
    return this.s.subarray(start, start + count);
  }
  stat(key, offset = 0) { return this.s[this.meta.stateFields[key] + offset]; }
  board(key, index) { return this.b[this.meta.boardFields[key] + index]; }
  args(id) { return this.b.subarray(this.meta.boardFields.args + id * 3, this.meta.boardFields.args + id * 3 + 3); }
  get actor() { return this.stat('actor'); }
  get winner() { return this.api.winning_seat(); }
  get turn() { return new DataView(this.s.buffer, this.s.byteOffset).getInt16(this.meta.stateFields.turns, true); }
  get moveNumber() { return Math.max(1, this.turn - 1); }
  hand(p) { return Array.from(this.state('hand', 5, p * 5)); }
  dev(p) { return Array.from(this.state('dev', 5, p * 5)); }
  points(p) { return this.stat('vp', p) + ((p === this.human || this.winner >= 0) ? this.dev(p)[4] : 0); }
  legal() {
    if (this.winner >= 0) return [];
    const raw = new Uint8Array(this.s.buffer, this.api.legal_mask(), 332);
    return Array.from(raw.keys()).filter(i => raw[i]);
  }
  policy() { return this.api.policy_action(); }
  tileName(tile) { return resources[this.board('res', tile)] || 'Desert'; }
  area(node) {
    return this.meta.tiles.flatMap(([, , nodes], t) => nodes.includes(node) ?
      [this.tileName(t) + (this.board('number', t) ? ' ' + this.board('number', t) : '')] : []).join(' · ');
  }
  describe(id) {
    const [a,b,n] = this.args(id);
    if (id < 54) return 'City at junction ' + (a+1);
    if (id < 126) return 'Road ' + this.meta.edges[id-54].map(v=>v+1).join('–');
    if (id < 180) return 'Settlement at junction ' + (a+1);
    if (id === 180) return 'Buy a development card';
    if (id < 186) return 'Discard ' + resources[a].toLowerCase();
    if (id === 186) return 'End turn';
    if (id < 247) return n+' '+resources[a].toLowerCase()+' → 1 '+resources[b].toLowerCase();
    if (id < 304) return 'Robber to '+this.tileName(a)+' '+(this.board('number',a)||'')+(b===1?' · steal':'');
    if (id === 304) return 'Play Knight';
    if (id < 310) return 'Monopoly · '+resources[a];
    if (id === 310) return 'Play Road Building';
    if (id < 331) return 'Year of Plenty · '+[a,b].filter(r=>r>=0).map(r=>resources[r]).join(' + ');
    return 'Roll dice';
  }
  play(id) {
    if (!this.legal().includes(id)) throw Error('This move is unavailable.');
    const p = this.actor;
    const who = p === this.human ? 'You' : 'TinySettler';
    const [a, b, n] = this.args(id);
    const turn = this.moveNumber;
    let outcome = -1, message;
    if (id === 331) {
      this.dice = [1 + this.random(6), 1 + this.random(6)];
      outcome = sum(this.dice);
      message = who + ' rolled ' + outcome + '.';
    } else if (id === 180) {
      outcome = this.stat('deck', this.stat('deck_n')-1);
      message = who + ' drew ' + (p === this.human ? devCards[outcome] : 'a development card') + '.';
    } else if (id >= 247 && id < 304) {
      if (b === 1) {
        const hand = this.hand(1-p);
        let pick = this.random(sum(hand));
        outcome = hand.findIndex(count => (pick -= count) < 0);
      }
      message = who+' moved the robber to '+this.tileName(a)+(outcome>=0?' and stole '+resources[outcome].toLowerCase():'')+'.';
    } else if (id < 180) {
      message = who+' built a '+(id<54?'city':id<126?'road':'settlement')+'.';
    } else if (id === 186) {
      message = who+' ended the turn.';
    } else if (id < 186) {
      message = who+' discarded '+resources[a].toLowerCase()+'.';
    } else if (id < 247) {
      message = who+' traded '+n+' '+resources[a].toLowerCase()+' for '+resources[b].toLowerCase()+'.';
    } else {
      message = who+' played '+this.describe(id).replace(/^Play /,'')+'.';
    }
    const before = this.hand(this.human);
    this.api.play(id, outcome);
    if (id === 331 && outcome !== 7) {
      const gains = this.hand(this.human).map((count,i) => count-before[i] > 0 ? (count-before[i])+' '+resources[i].toLowerCase() : '').filter(Boolean);
      if (gains.length) message += ' You gained '+gains.join(', ')+'.';
    }
    this.history.push(id);
    this.events.push({p, turn, message});
    return outcome;
  }
}
