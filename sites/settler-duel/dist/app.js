import {freshLayout} from './island.js';
import {Game, loadAssets, legacyLayout, resources, devCards, sum} from './engine.js';
import {drawBoard, kindOf} from './board.js';
import {icon} from './icons.js';

const el = id => document.getElementById(id);
const saveKey = 'tinysettler-duel.match.v2';
const oldSaveKey = 'tinysettler-duel.9962.v1';
const palette = ['#657543','#bd7957','#9aaa65','#c9a748','#87908b','#d6b77c'];
const uid = () => crypto.getRandomValues(new Uint32Array(1))[0];
let game, assets, mode='', timer, locations=false;
let discardSelection = [0, 0, 0, 0, 0];
let pauseForCard = false;
const dialog=el('dialog');
document.querySelectorAll('[data-icon]').forEach(i=>i.innerHTML=icon(i.dataset.icon));
el('legend').innerHTML=[...resources,'Desert'].map((r,i)=>'<span class="legend-item"><i class="swatch" style="background:'+palette[i]+'"></i>'+r+'</span>').join('');

function diceFace(n) {
  const pattern = ['','4','08','048','0268','02468','023568'][n];
  return '<span class="dice-face" aria-hidden="true">'+Array.from({length:9},(_,i)=>'<b class="'+(pattern.includes(i)?'on':'')+'"></b>').join('')+'</span>';
}

function save() {
  try {
    const {seed, layout, human, history} = game;
    localStorage.setItem(saveKey, JSON.stringify({seed, layout, human, history, discardSelection, pauseForCard}));
  } catch { /* The current match also works with browser storage disabled. */ }
}

async function restore() {
  let raw, old;
  try {
    raw = localStorage.getItem(saveKey);
    if (!raw) old = localStorage.getItem(oldSaveKey);
  } catch { return false; }
  if (!raw && !old) return false;
  let state;
  try { state = JSON.parse(raw || old); } catch { return false; }
  if (!state || !Array.isArray(state.history) || state.history.length > 30000) return false;
  // A failed asset request should offer a retry before overwriting a saved match.
  const layout = old ? await legacyLayout(state.boardId) : state.layout;
  try {
    game = new Game(assets, layout, state.seed, state.human);
    for (const action of state.history) game.play(action);
    pauseForCard = state.pauseForCard === true;
    const draft = state.discardSelection;
    if (game.actor === game.human && game.stat('prompt') === 3 &&
        Array.isArray(draft) && draft.length === 5 && draft.every((n,r) =>
          Number.isInteger(n) && n >= 0 && n <= game.hand(game.human)[r]) &&
        sum(draft) <= game.stat('discard',game.human)) discardSelection = draft.slice();
  } catch { return false; }
  save();
  return true;
}

function newGame(seat=0) {
  clearTimeout(timer);
  game = new Game(assets, freshLayout(assets.meta), uid(), seat);
  discardSelection.fill(0);
  mode=''; locations=false; save(); render(); schedule();
}

function actionGroup(id) {
  if (kindOf(id)) return kindOf(id);
  if (id===180 || id===304 || id===310 || id===331 || id===186) return 'one-'+id;
  if (id<186) return 'discard';
  if (id<247) return 'trade';
  if (id<310) return 'monopoly';
  return 'plenty';
}

const groupNames={
  road:['Build road','road'],settlement:['Build settlement','settlement'],city:['Upgrade to city','city'],
  robber:['Move robber','pointer'],trade:['Bank trade','trade'],discard:['Discard','cards'],
  plenty:['Year of Plenty','wheat'],monopoly:['Monopoly','cards']
};

function play(id) {
  if(game.winner>=0 || !game.legal().includes(id)) return;
  game.play(id);
  afterMove();
}

function afterMove() {
  mode = '';
  locations = false;
  discardSelection.fill(0);
  save(); render(); schedule();
}

function automaticMove(legal) {
  if (legal.includes(331) && (!pauseForCard || legal.length === 1)) return 331;
  if (legal.length === 1 && legal[0] === 186) return 186;
  return null;
}

function schedule() {
  clearTimeout(timer);
  if (game.winner >= 0) return;
  const bot = game.actor !== game.human;
  const legal = game.legal();
  const forced = bot ? null : automaticMove(legal);
  if (!bot && forced === null) return;
  const delay = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 45 : bot ? 330 : 230;
  timer = setTimeout(() => {
    try {
      const id = bot ? (legal.length === 1 ? legal[0] : game.policy()) : forced;
      play(id);
    } catch {
      el('move-title').textContent = 'Could not take the next move';
      el('move-note').textContent = 'Reload to retry from your last saved move.';
    }
  }, delay);
}

function discardControls() {
  const required = game.stat('discard', game.human);
  const rows = game.hand(game.human).map((count, r) => count ? `
    <div class="discard-row">
      ${icon(resources[r].toLowerCase(), 22)}
      <span class="discard-name">${resources[r]} <small>×${count}</small></span>
      <button class="soft-btn" data-resource="${r}" data-step="-1" aria-label="Remove one ${resources[r]} from discard">−</button>
      <output data-count="${r}" aria-label="${resources[r]} selected">0</output>
      <button class="soft-btn" data-resource="${r}" data-step="1" aria-label="Add one ${resources[r]} to discard">+</button>
    </div>` : '').join('');
  return `<div class="discard-picker">${rows}
    <div class="discard-footer"><span id="discard-progress" role="status"></span>
    <button class="action-btn" id="discard-confirm">Discard ${required} card${required === 1 ? '' : 's'}</button></div></div>`;
}

function updateDiscardControls() {
  const required = game.stat('discard', game.human), selected = sum(discardSelection);
  const hand = game.hand(game.human);
  for (const button of el('controls').querySelectorAll('[data-step]')) {
    const r = Number(button.dataset.resource);
    button.disabled = Number(button.dataset.step) < 0 ? !discardSelection[r] :
      selected >= required || discardSelection[r] >= hand[r];
  }
  for (const count of el('controls').querySelectorAll('[data-count]'))
    count.textContent = discardSelection[Number(count.dataset.count)];
  el('discard-progress').textContent = selected + ' of ' + required + ' selected';
  el('discard-confirm').disabled = selected !== required;
}

function confirmDiscard() {
  const required = game.stat('discard', game.human);
  const hand = game.hand(game.human);
  if (game.stat('prompt') !== 3 || sum(discardSelection) !== required ||
      discardSelection.some((n, r) => n < 0 || n > hand[r])) return;
  const ids = game.legal();
  for (const [r, count] of discardSelection.entries()) {
    if (!count) continue;
    const id = ids.find(id => game.args(id)[0] === r);
    for (let i = 0; i < count; i++) game.play(id);
  }
  afterMove();
}

function eventList(all=false) {
  const rows=(all?game.events:game.events.slice(-3)).slice().reverse();
  if(!rows.length)return '<ul class="events"><li><i class="event-dot system"></i><span>A new match has started.</span></li></ul>';
  return '<ul class="events'+(all?' log-history':'')+'">'+rows.map(e=>'<li><i class="event-dot '+(e.p===game.human?'':'bot')+'"></i><span>'+e.message+'</span></li>').join('')+'</ul>';
}

function controlGroup(key, ids) {
  if(key.startsWith('one-')){
    const id=ids[0], main=id===186||id===331;
    const symbol=id===331?'dice':id===186?'arrow':'cards';
    return '<button class="'+(main?'action-btn':'soft-btn')+'" data-id="'+id+'">'+icon(symbol,15)+game.describe(id)+'</button>';
  }
  const [name,symbol]=groupNames[key];
  return '<button class="soft-btn '+(mode===key?'active':'')+'" data-group="'+key+'">'+icon(symbol,14)+name+'</button>';
}

function renderMove(legal) {
  const isHuman=game.actor===game.human, finished=game.winner>=0;
  const setup=game.stat('prompt')<2, prompt=game.stat('prompt');
  const groups={};
  for(const id of legal) (groups[actionGroup(id)]??=[]).push(id);
  const names=Object.keys(groups);
  if(!groups[mode]) mode=names.length===1 && !names[0].startsWith('one-')?names[0]:'';
  const phase=setup?'Opening placement':'Turn '+game.moveNumber;
  el('phase').textContent=finished?'Finished':phase;
  el('turn-status').innerHTML=(finished?'Match complete':isHuman?'Your move':'Policy turn')+
    (game.dice?'<span class="roll-readout" aria-label="Last roll '+sum(game.dice)+'">Last roll '+game.dice.map(diceFace).join('')+'</span>':'');
  let title, note, controls='';
  if(finished) {
    title=game.winner===game.human?'You won!':'TinySettler wins';
    note='Final score: '+game.points(game.human)+' to '+game.points(1-game.human)+'.';
    controls='<div class="actions"><button class="action-btn" data-dialog="new">'+icon('reset',15)+'Play again</button></div>';
  }else if(!isHuman){
    title='TinySettler is playing'; note='The policy is choosing its next legal move.';
  }else if (prompt === 3) {
    title = 'Discard resources';
    note = 'Choose the cards to return to the bank, then confirm.';
    controls = discardControls();
  }else if (automaticMove(legal) !== null) {
    const rolling = automaticMove(legal) === 331;
    title = rolling ? 'Rolling the dice…' : 'Passing the turn…';
    note = rolling ? 'Both players collect from matching tiles.' : 'You have no available moves.';
  }else {
    const forcedGroup=names.length===1;
    if(prompt===0){title='Place a settlement';note='Choose a highlighted intersection on the island. Adjacent terrain produces resources for you.';}
    else if(prompt===1 || game.stat('free')){title='Place a road';note=prompt===1?'Choose a highlighted edge next to your new settlement.':'Choose a highlighted edge to build a free road.';}
    else if(prompt===4){title='Move the robber';note='Choose another tile to block its production. Steal a resource if your opponent is adjacent and has cards.';}
    else if(!game.stat('rolled',game.human)){title='Before you roll';note='Play a development card now, or roll the dice.';}
    else {title='Make your move';note='Build, trade or play a card, then end your turn.';}
    const buttons=names.filter(k=>!(forcedGroup && groupNames[k])).sort((a,b)=>Number(a==='one-186')-Number(b==='one-186'));
    if(buttons.length) controls+='<div class="actions">'+buttons.map(k=>controlGroup(k,groups[k])).join('')+'</div>';
    if(mode && groups[mode] && groupNames[mode]){
      const spatial=!!kindOf(groups[mode][0]);
      if(spatial) {
        const instruction=mode==='road'?'Click a highlighted edge':mode==='robber'?'Click a tile': 'Click a highlighted junction';
        controls+='<div class="move-hint">'+icon('pointer',15)+'<span>'+instruction+'</span><button class="list-toggle" id="list-toggle" aria-expanded="'+locations+'" title="Choose from a list">'+icon('list',16)+'</button></div>';
      }
      if(!spatial || locations) controls+='<div class="choice-list"><select id="action-select" aria-label="Legal '+mode+' options">'+groups[mode].map(id=>'<option value="'+id+'">'+game.describe(id)+'</option>').join('')+'</select><button class="soft-btn" id="apply-choice">Play</button></div>';
    }
  }
  el('move-title').textContent=title;el('move-note').textContent=note;el('controls').innerHTML=controls;
  if (isHuman && !finished && prompt === 3) updateDiscardControls();
  return isHuman && !finished ? mode : '';
}

function render(){
  const legal=game.legal(), mapMode=renderMove(legal), p=game.human, q=1-p;
  el('board-id').textContent='Island '+game.seed.toString(16).toUpperCase().padStart(8,'0');
  el('board').innerHTML=drawBoard(game,legal,mapMode);
  el('score').innerHTML=[p,q].map((who,i)=>{
    const bot=i===1, name=bot?'TinySettler':'You';
    const awards=[game.stat('award')===who?'Longest Road':null,game.stat('army')===who?'Largest Army':null].filter(Boolean);
    let info=(bot?'PPO policy':'Human player')+(awards.length?' · '+awards.join(' · '):'');
    return '<div class="player"><span class="avatar '+(bot?'bot':'')+'">'+icon(bot?'chip':'user',18)+'</span><div><div class="player-name">'+name+'</div><div class="player-info">'+info+'</div></div><div class="score-num">'+game.points(who)+'<small>VP</small></div></div>';
  }).join('');
  const hand=game.hand(p);
  el('hand-count').textContent=sum(hand)+' resource card'+(sum(hand)===1?'':'s');
  el('hand').innerHTML=resources.map((r,i)=>'<div class="resource" aria-label="'+r+', '+hand[i]+'">'+icon(r.toLowerCase(),27)+'<strong>'+hand[i]+'</strong><small>'+r+'</small></div>').join('');
  const dev=game.dev(p).map((n,i)=>n?n+' '+devCards[i]:null).filter(Boolean);
  const other=game.hand(q);
  const open=el('dev-hand').querySelector('details')?.open;
  el('dev-hand').innerHTML=(dev.length?'Development cards · '+dev.join(', '):'')+
    '<details class="help-resources"'+(open?' open':'')+'><summary>Opponent’s open hand · '+sum(other)+' resources</summary><p>'+resources.map((r,i)=>other[i]+' '+r.toLowerCase()).join(' · ')+'</p><p>'+sum(game.dev(q))+' development cards</p></details>';
  if (game.dev(p).slice(0,4).some(Boolean)) {
    el('dev-hand').insertAdjacentHTML('beforeend', '<label class="pre-roll"><input type="checkbox" id="pause-for-card"'+(pauseForCard?' checked':'')+'> Ask before rolling when I can play a card</label>');
  }
  el('log').innerHTML=eventList();
  if(dialog.open && dialog.dataset.kind==='log') el('dialog-content').innerHTML='<h2>Game log</h2>'+eventList(true);
}

function openDialog(kind) {
  if(kind!=='guide' && !game)return;
  dialog.dataset.kind=kind;
  let content='';
  if(kind==='guide'){
    content='<h2>Field guide</h2><h3>First to 10 victory points</h3><p>A settlement is worth 1 point. A city is worth 2. Victory Point cards, Longest Road and Largest Army can also bring you to 10.</p><h3>Opening placement</h3><p>Choose a glowing junction for a settlement, then an edge for a road. Both players place twice, in reverse order the second time. Your second settlement collects one resource from each adjacent producing tile.</p><h3>On your turn</h3><p>Dice roll automatically. Turns with no available move pass automatically. To play a development card before rolling, enable the option in your hand. Matching tiles pay adjacent settlements one resource and cities two. A 7 makes each player with more than seven resources discard half, rounded down. Then move the robber to block a tile and steal if possible.</p><h3>Building costs</h3><div class="rule-costs"><div><b>Road</b><span>1 wood, 1 brick</span></div><div><b>Settlement</b><span>1 wood, 1 brick, 1 sheep, 1 wheat</span></div><div><b>City upgrade</b><span>2 wheat, 3 ore</span></div><div><b>Development card</b><span>1 sheep, 1 wheat, 1 ore</span></div></div><h3>Trades &amp; cards</h3><p>Trade with the bank at 4:1. Coastal harbors give 3:1 or a resource-specific 2:1. Both resource hands are open. Development cards stay hidden, and newly bought action cards become playable on your next turn.</p><h3>Your opponent</h3><p>TinySettler plays its final self-play PPO policy, trained on 243,200 distinct islands. It won 6,933 of 10,000 games against depth-two AlphaBeta across 5,000 held-out boards. It plays the highest-scoring legal action, just as it did in evaluation.</p>';
  }else if(kind==='new'){
    content='<h2>New game</h2><p>Generate a new island with shuffled terrain, harbors and a fresh development deck. This replaces the current match.</p><label for="seat">Who places first?</label><select id="seat"><option value="0">You</option><option value="1">TinySettler</option></select><button class="action-btn" id="start-new">'+icon('flag',16)+'Start game</button>';
  }else if(kind==='log') content='<h2>Game log</h2>'+eventList(true);
  el('dialog-content').innerHTML=content;
  if(!dialog.open)dialog.showModal();
}

document.addEventListener('click',e=>{
  const opener=e.target.closest('[data-dialog]');
  if(opener){openDialog(opener.dataset.dialog);return;}
  if(e.target.closest('#close') || e.target===dialog){dialog.close();return;}
  if(e.target.closest('#start-new')){const seat=Number(el('seat').value);dialog.close();newGame(seat);return;}
  if(!game || dialog.open || game.actor!==game.human || game.winner>=0)return;
  const step = e.target.closest('[data-step]');
  if (step && !step.disabled && game.stat('prompt') === 3) {
    discardSelection[Number(step.dataset.resource)] += Number(step.dataset.step);
    updateDiscardControls(); save(); return;
  }
  if (e.target.closest('#discard-confirm')) { confirmDiscard(); return; }
  const target=e.target.closest('[data-action],[data-id]');
  if(target){play(Number(target.dataset.action??target.dataset.id));return;}
  const group=e.target.closest('[data-group]');
  if(group){mode=group.dataset.group;locations=false;render();return;}
  if(e.target.closest('#list-toggle')){locations=!locations;render();if(locations)el('action-select').focus();return;}
  if(e.target.closest('#apply-choice'))play(Number(el('action-select').value));
});
el('dev-hand').addEventListener('change', e => {
  if (e.target.id !== 'pause-for-card') return;
  pauseForCard = e.target.checked;
  save(); renderMove(game.legal()); schedule();
});
el('board').addEventListener('keydown',e=>{
  if(e.target.matches('[data-action]') && ['Enter',' '].includes(e.key)){
    e.preventDefault();if(game.actor===game.human)play(Number(e.target.dataset.action));
  }
});

try{
  assets=await loadAssets();
  if(!await restore())newGame();else {render();schedule();}
  el('online').innerHTML='<span></span>Policy online';el('loading').hidden=true;el('game').hidden=false;
}catch(error){
  el('online').textContent='Policy unavailable';
  el('loading').innerHTML='Could not load the game. <button class="outline" id="retry">Retry</button>';
  el('retry').onclick=()=>location.reload();console.error(error);
}
