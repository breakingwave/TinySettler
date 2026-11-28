import { resources } from './engine.js';

const terrain = [...resources.map(r=>r.toLowerCase()), 'desert'];
const scale=53;
const point=([x,y])=>[x*scale,y*scale];
const pairs=points=>points.map(p=>p.join(',')).join(' ');
export function kindOf(id) { return id<54?'city':id<126?'road':id<180?'settlement':id>=247 && id<304?'robber':''; }
const colors=['#bf5736','#346c70'];

function compass() {
  return '<g class="map-compass" transform="translate(-282,164)" color="#547c78" fill="none" stroke="currentColor" stroke-width=".9"><circle r="15"/><path d="M0-23 4-4 0 0-4-4zM0 23l4-19-4-4-4 4z" fill="currentColor"/><path d="m-22 0 18-3 4 3-4 3zm44 0-18-3-4 3 4 3z"/><text x="0" y="-27" text-anchor="middle" fill="#4d716e" stroke="none" font-size="9" letter-spacing="1">N</text></g>';
}
function piece(x,y,city,color) {
  const roof=city?'M-11 6v-14l6-5 6 5v4h6l4 4v8z':'M-8 7V-3l8-7 8 7V7z';
  return '<g transform="translate('+x+' '+y+')"><path d="'+roof+'" fill="'+color+'" stroke="#fff6dc" stroke-width="2.4" stroke-linejoin="round"/><path d="M-3 7V1h4v6" fill="#392b2244"/></g>';
}
function hit(id, label, contents) {
  return '<g class="target" tabindex="0" role="button" aria-label="'+label+'" data-action="'+id+'"><title>'+label+'</title>'+contents+'</g>';
}
export function drawBoard(game, available, group) {
  const {nodes,tiles,ports,edges}=game.meta;
  const pts=nodes.map(point);
  const parts=['<svg class="map-svg" viewBox="-335 -240 670 480" aria-label="Interactive Catan island" role="group"><defs>'];
  const coast=new Map();
  for(const [x,y,ids] of tiles){
    for(let k=0;k<6;k++) {
      const edge=[ids[k],ids[(k+1)%6]].sort((a,b)=>a-b).join(',');
      coast.set(edge,(coast.get(edge)||0)+1);
    }
  }
  tiles.forEach(([, , ids],i)=>parts.push('<clipPath id="tile-'+i+'"><polygon points="'+pairs(ids.map(n=>pts[n]))+'"/></clipPath>'));
  parts.push('<pattern id="waves" width="51" height="30" patternUnits="userSpaceOnUse"><path d="M4 14q3.5 2.2 7 0t7 0m13 11q3 1.8 6 0t6 0" fill="none" stroke="#6d9c94" opacity=".36" stroke-width=".85"/></pattern></defs>',
  '<rect x="-600" y="-300" width="1200" height="600" fill="url(#waves)"/>',compass());
  const shore=[...coast.entries()].filter(([,n])=>n===1).map(([e])=>{
    const [a,b]=e.split(',').map(Number);return 'M'+pts[a].join(' ')+'L'+pts[b].join(' ');
  }).join('');
  for (const [width, color] of [[17,'var(--shore-outer, #a2c2b5)'],[12,'var(--shore-mid, #e0e9d4)'],[7,'var(--shore-inner, #f6e7bd)']]) parts.push('<path d="'+shore+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" stroke-linecap="round"/>');
  tiles.forEach(([tx,ty,ids],i)=>{
    const [x,y]=point([tx,ty]), r=game.board('res',i), num=game.board('number',i);
    const t=terrain[r<0?5:r], poly=pairs(ids.map(n=>pts[n]));
    parts.push('<g><title>'+game.tileName(i)+(num?' · produces on '+num:'')+'</title><image href="./art/'+t+'.webp" x="'+(x-scale)+'" y="'+(y-scale)+'" width="'+2*scale+'" height="'+2*scale+'" clip-path="url(#tile-'+i+')" preserveAspectRatio="xMidYMid slice"/><polygon points="'+poly+'" fill="none" stroke="#eee2bc" stroke-width="2.6"/></g>');
    if (num) {
      const red=num===6||num===8, c=red?'#a2432a':'#39362a';
      parts.push('<g class="tile-token"><circle cx="'+x+'" cy="'+(y+1.6)+'" r="13.8" fill="#48382077"/><circle cx="'+x+'" cy="'+y+'" r="13.5" fill="#f7edcf" stroke="#867a55" stroke-width=".9"/><text x="'+x+'" y="'+(y+3.2)+'" fill="'+c+'" font-size="16" font-weight="700" text-anchor="middle">'+num+'</text>');
      const pips=6-Math.abs(7-num);
      for(let j=0;j<pips;j++) parts.push('<circle cx="'+(x+(j-(pips-1)/2)*2.8)+'" cy="'+(y+7.5)+'" r="1" fill="'+c+'"/>');
      parts.push('</g>');
    }
    if(i===game.stat('robber')){
      const dx=x+(num?23:0);
      parts.push('<g transform="translate('+dx+' '+y+')" fill="#344342" stroke="#f6eccf" stroke-width="1.3"><title>Robber</title><path d="M-9 9q0-3 4-5l2-8h6l2 8q4 2 4 5z"/><circle cy="-7" r="4.5"/></g>');
    }
  });
  for(const [a,b] of ports) {
    const [x,y]=[(pts[a][0]+pts[b][0])/2,(pts[a][1]+pts[b][1])/2];
    const len=Math.hypot(x,y), px=x+x/len*22,py=y+y/len*22;
    const r=game.board('port',a), rate=r===5?'3:1':'2:1', name=r===5?'Any':resources[r];
    parts.push('<g><title>'+name+' harbor · '+rate+'</title><path d="M'+pts[a].join(' ')+'L'+px+' '+py+'L'+pts[b].join(' ')+'" fill="none" stroke="#67857c" stroke-width="1.2"/><rect x="'+(px-19)+'" y="'+(py-7)+'" width="38" height="14" rx="6" fill="#f2efda" stroke="#8fa392" stroke-width="1"/><text x="'+px+'" y="'+(py+2.8)+'" font-weight="600" fill="#49564d" font-size="7.8" text-anchor="middle">'+name+' '+rate+'</text></g>');
  }
  edges.forEach(([a,b],i)=>{
    const owner=game.stat('road',i); if(!owner)return;
    const path='M'+pts[a].join(' ')+'L'+pts[b].join(' ');
    parts.push('<path d="'+path+'" stroke="#fff4cd" stroke-width="8" stroke-linecap="round"/><path d="'+path+'" stroke="'+colors[owner-1===game.human?0:1]+'" stroke-width="5.6" stroke-linecap="round"/>');
  });
  pts.forEach(([x,y],n)=>{
    const b=game.stat('building',n);
    if(b)parts.push(piece(x,y,b>2,colors[(b-1)%2===game.human?0:1]));
  });
  for(const id of available){
    if(!group||kindOf(id)!==group)continue;
    const [a]=game.args(id), label=game.describe(id);
    if(group==='road'){
      const [from,to]=edges[id-54].map(i=>pts[i]);
      const line='M'+from.join(' ')+'L'+to.join(' ');
      parts.push(hit(id,label,'<path class="glow" d="'+line+'" stroke="#f7e6b5" stroke-width="8" stroke-linecap="round"/><path d="'+line+'" stroke="#b65c3d" stroke-width="3" stroke-dasharray="4 3"/><path d="'+line+'" stroke="transparent" stroke-width="17"/>'));
    }else if(group==='robber'){
      const poly=pairs(tiles[a][2].map(i=>pts[i]));
      parts.push(hit(id,label,'<polygon class="glow robber-target" points="'+poly+'" stroke="#fff1c6" stroke-width="3" fill="transparent"/>'));
    }else{
      const [x,y]=pts[a];
      parts.push(hit(id,label+' · '+game.area(a),'<circle class="glow" cx="'+x+'" cy="'+y+'" r="5.3" fill="#fff6da" stroke="#987c47" stroke-width="1.5"/><circle cx="'+x+'" cy="'+y+'" r="2" fill="#bd6545"/><circle cx="'+x+'" cy="'+y+'" r="12" fill="transparent"/>'));
    }
  }
  parts.push('</svg>');
  return parts.join('');
}
