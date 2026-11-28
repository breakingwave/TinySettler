const drawings = {
  island:'<path d="m2 16 6-11 4 7 3-5 7 12H2z"/><path d="m6 9 2 2 2-2m3 2 2 2 2-2M4 22h16"/>',
  map:'<path d="m3 5 6-2 6 3 6-2v15l-6 2-6-3-6 2zM9 3v15m6-12v15"/>',
  book:'<path d="M12 6c-3-2-6-2-10-1v14c4-1 7-1 10 1 3-2 6-2 10-1V5c-4-1-7-1-10 1zm0 0v14"/>',
  reset:'<path d="M3 9a9 9 0 1 1 .5 7M3 3v6h6"/>',
  plus:'<path d="M12 5v14M5 12h14"/>',
  flag:'<path d="M5 21V3m0 1c4-4 10 3 15-1l-2 6 2 2c-5 4-10-3-15 1"/>',
  house:'<path d="m2.5 11 9.5-8 9.5 8M5 10v11h14V10m-9 11v-6h4v6"/>',
  settlement:'<path d="m3 10 9-8 9 8v11H3z"/><path d="M9 21v-8h6v8"/>',
  city:'<path d="M2 21V9l6-5 6 5v4h7v8zM5 12h2m3 0h1m5 4h2"/>',
  road:'<path d="M2 18 20 5l2 4L4 22z"/>',
  trade:'<path d="M3 7h17l-4-4m5 14H4l4 4M20 7l-4 4M4 17l4-4"/>',
  cards:'<rect x="8" y="3" width="13" height="18" rx="2"/><path d="m5 6-3 1 3 15 8-1m2-14 2 3-2 3-2-3z"/>',
  user:'<circle cx="12" cy="8" r="3.5"/><path d="M4 21v-2c0-7 16-7 16 0v2"/>',
  chip:'<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6" rx=".5"/><path d="M8 2v3m4-3v3m4-3v3M8 19v3m4-3v3m4-3v3M2 8h3m-3 4h3m-3 4h3m14-8h3m-3 4h3m-3 4h3"/>',
  pointer:'<path d="m5 2 15 11-8 1-4 7z"/>',
  hand:'<path d="M5 12v-2a1.5 1.5 0 0 1 3 0V5a1.5 1.5 0 0 1 3 0v6-8a1.5 1.5 0 0 1 3 0v8-6a1.5 1.5 0 0 1 3 0v7l1-3c1-2 4-1 3 2l-2 6c-1 3-3 5-7 5s-6-2-7-5L3 14c-1-3 1-4 3-1l2 2"/>',
  layers:'<path d="m2 8 10-5 10 5-10 5zM3 12l9 5 9-5M3 16l9 5 9-5"/>',
  clock:'<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 2"/>',
  list:'<path d="M8 6h13M8 12h13M8 18h13M3 6h.2M3 12h.2M3 18h.2"/>',
  arrow:'<path d="M4 12h15m-6-6 6 6-6 6"/>',
  down:'<path d="m5 9 7 7 7-7"/>',
  close:'<path d="m5 5 14 14M19 5 5 19"/>',
  crown:'<path d="m2 6 5 5 5-7 5 7 5-5-3 13H5z"/>',
  wood:'<path fill="#78895a" d="m12 2-6 8h3l-5 6h7v5h3v-5h6l-5-6h3z"/>',
  brick:'<path fill="#cd8e6d" d="m2 10 12-6 8 4v7l-12 6-8-4z"/><path d="m2 10 8 4 12-6m-12 6v7m-4-9 12-6"/>',
  sheep:'<path fill="#c8cb97" d="M6 16c-5-1-5-8 0-9 1-4 6-4 8-1 3-2 6 0 6 3l2 1-2 5-4-1c-1 3-6 4-10 2z"/><path d="M6 16v4m7-3v3m5-10h.1"/>',
  wheat:'<path d="M5 22 18 3"/><path fill="#dfb65f" d="M9 17c-6 0-6-5-6-5 4 0 6 2 6 5zm3-5c-5 0-5-6-5-6 4 1 5 3 5 6zm3-5c-3-4 0-7 0-7 3 3 2 5 0 7zm-5 9c2-5 8-4 8-4-1 4-4 6-8 4zm4-7c2-4 8-4 8-4-1 4-4 6-8 4z"/>',
  ore:'<path fill="#a2a9ae" d="m2 16 6-10 6-3 8 12-6 6-12-1z"/><path d="m8 6 4 6 2-9m-2 9 4 9m-4-9 10 3m-10-3L2 16"/>',
  dice:'<rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="8" cy="8" r=".8"/><circle cx="12" cy="12" r=".8"/><circle cx="16" cy="16" r=".8"/>'
};
export function icon(name,size=18) {
  return '<svg aria-hidden="true" class="icon" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">'+drawings[name]+'</svg>';
}
