// Runs the simulation off the main thread, so the picture stays smooth on slow phones; when the
// phone cannot keep up, the simulated time just runs slower.
// Everything the screen needs per frame is prepared here (how deep to draw the water and how visible
// it is), so the main thread only hands small grids to the GPU, which smooths and shades them.
const YEAR = 30;          // one year in simulated seconds (as in core/mulgil.h)

const DT = 0.05;
const RATE = 12;          // simulated seconds per real second at normal speed (0.2 s per 60 Hz frame)
const BATCH_MS = 12;      // longest stretch of work before checking messages again
// Next turn of the loop without the 4 ms minimum (or worse) that browsers put on chained
// setTimeout(0); messages from the page still get handled between turns.
const tick = new MessageChannel();
tick.port1.onmessage = () => loop();
const soon = () => tick.port2.postMessage(null);

let N = 0;
let fast = false;
let simClock = 0, wallStart = 0;
let lastTerrainSent = -1;
const pool = [];          // snapshot buffers handed back by the main thread
let wanted = false;
let running = false;
let lastSnap = 0;
let perf = null;      // ?perf: step and snapshot timings in the console

function buffers() {
  return pool.pop() || {
    dep: new Float32Array(N * N), vis: new Float32Array(N * N), spd: new Float32Array(N * N), trace: new Float32Array(N * N), lake: new Float32Array(N * N),
  };
}

// ---- the engine: the C++ core (core/*.cpp) as WebAssembly ----
// The model and the water picture live only there; the same code will run in the Godot build.
// Two builds of it: with SIMD (four numbers per instruction) for browsers that have it, and
// without for older ones (Safari before 16.4, for example).
let Core = null;          // the WebAssembly module, once loaded
let eng = null;
let stepCount = 0;
// a tiny module that uses a SIMD instruction: it validates only where SIMD is supported
const SIMD_TEST = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);
async function loadCore(noSimd) {
  const simd = !noSimd && WebAssembly.validate(SIMD_TEST);
  const { default: createCore } = await import(simd ? './core/mulgil-core.mjs' : './core/mulgil-core-nosimd.mjs');
  Core = await createCore();
}

function wasmEngine(seed) {
  const M = Core, n = N * N;
  const c = M._mg_new(N, seed);
  // views are made fresh each time: the module's memory can grow and move
  const grid = (k) => new Float32Array(M.HEAPF32.buffer, M._mg_grid(c, k), n);
  const disp = (k) => new Float32Array(M.HEAPF32.buffer, M._mg_disp(c, k), n);
  const TOOLS = { stone: 0, rain: 1, tree: 2, spring: 3 };
  return {
    kind: 'wasm',
    year: () => M._mg_year(c),
    step: (dt) => M._mg_step(c, dt, 1),
    prepare: (b) => {
      M._mg_prepare(c);
      b.dep.set(disp(0)); b.vis.set(disp(1)); b.spd.set(disp(2)); b.trace.set(disp(3)); b.lake.set(disp(4));
      b.lines = new Float32Array(M.HEAPF32.buffer, M._mg_lines(c), M._mg_lines_len(c)).slice();
    },
    state: (sel) => JSON.parse(M.UTF8ToString(M._mg_state(c, sel || 0))),
    terrain: () => ({ H: grid(0).slice(), D: grid(1).slice(), F: grid(2).slice(), T: grid(3).slice(), works: grid(4).slice(), safe: grid(13).slice(), SN: grid(14).slice(), burn: grid(15).slice() }),
    dirty: () => M._mg_terrain_dirty(c, 0) === 1,
    clearDirty: () => { M._mg_terrain_dirty(c, 1); },
    touch: (tool, x, y) => M._mg_touch(c, TOOLS[tool] ?? 3, x, y),
    demo: (k) => M._mg_demo(c, k),
    climate: (s) => M._mg_set_climate(c, s),
    events: () => JSON.parse(M.UTF8ToString(M._mg_events(c))),
    stat: (k) => M._mg_stat(c, k),
    // the whole world as bytes, and back (see core/save.cpp): 0 taken up, else it was not a save
    // of this grid size
    save: () => { const p = M._mg_save(c), len = M._mg_save_len(c); return M.HEAPU8.slice(p, p + len); },
    load: (bytes) => { const q = M._mg_load_buffer(c, bytes.length); M.HEAPU8.set(bytes, q); return M._mg_load(c); },
    free: () => M._mg_free(c),
  };
}

// the world year by year, for the page's charts: [year, people, villages, woods and snow (per cent
// of the land), the slow climate's warmth (-1..1) and wetness (about 1)]
let series = [], lastSampled = 0;
function sample() {
  const y = eng.year();
  if (y === lastSampled) return;
  lastSampled = y;
  series.push([y, eng.stat(5), eng.stat(4), +eng.stat(15).toFixed(1), +eng.stat(16).toFixed(1), +eng.stat(17).toFixed(2), +eng.stat(18).toFixed(2)]);
}
let selected = 0;          // the picked village, whose story goes with every picture
let seenEvents = null;
let paused = false;
function snapshot() {
  const b = buffers();
  eng.prepare(b);
  const msg = { type: 'snap', b, ...eng.state(selected) };
  // events new since the last picture (the core keeps its latest 300), for the page's notices
  const fresh = [], all = eng.events();
  // a new world: what came before (a run ahead) is not news, but goes to the chronicle
  if (!seenEvents) { seenEvents = new Set(all.map(([year, kind, id, x, y]) => `${year}:${kind}:${id}:${x}:${y}`)); msg.past = all.map(([year, kind, id, x, y]) => ({ year, kind, id, x, y })); }
  for (const [year, kind, id, x, y] of all) {
    const key = `${year}:${kind}:${id}:${x}:${y}`;
    if (!seenEvents.has(key)) { seenEvents.add(key); fresh.push({ year, kind, id, x, y }); }
  }
  msg.events = fresh;
  sample();
  if (series.length) { msg.series = series; series = []; }
  if (!selected) msg.story = null;
  const transfer = [b.dep.buffer, b.vis.buffer, b.spd.buffer, b.trace.buffer, b.lake.buffer, b.lines.buffer];
  // The ground changes slowly: send it about twice a second when it has changed.
  if (eng.dirty() && stepCount - lastTerrainSent > 40) {
    msg.terrain = eng.terrain();
    transfer.push(...Object.values(msg.terrain).map((a) => a.buffer));
    eng.clearDirty();
    lastTerrainSent = stepCount;
  }
  postMessage(msg, transfer);
}


function loop() {
  if (!running || paused) return;
  const now = performance.now();
  const rate = RATE * (fast ? 3 : 1);
  const due = ((now - wallStart) / 1000) * rate;
  const t0 = performance.now();
  while (simClock < due && performance.now() - t0 < BATCH_MS) {
    eng.step(DT);
    stepCount++;
    simClock += DT;
    if (perf) perf.steps++;
  }
  if (perf) {
    perf.busy += performance.now() - t0;
    if (now - perf.t > 3000) {
      postMessage({ type: "perf", text: `worker (${eng.kind}) steps/s ${(perf.steps * 1000 / (now - perf.t)).toFixed(0)} (target ${(RATE * (fast ? 3 : 1) / DT).toFixed(0)}), ms/step ${(perf.busy / Math.max(1, perf.steps)).toFixed(2)}, snapshot ms ${(perf.snapMs / Math.max(1, perf.snaps)).toFixed(2)} x${perf.snaps}` });
      perf.t = now; perf.steps = 0; perf.busy = 0; perf.snapMs = 0; perf.snaps = 0;
    }
  }
  // Fell far behind (slow phone): stop trying to catch up and just run as fast as it can.
  if (due - simClock > 1) { wallStart = now - (simClock / rate) * 1000; }
  // a new picture at most 30 times a second: the screen still draws at 60, and preparing a
  // picture costs about as much as a simulation step
  if (wanted && now - lastSnap >= 33) {
    wanted = false; lastSnap = now;
    const s0 = performance.now();
    snapshot();
    if (perf) { perf.snapMs += performance.now() - s0; perf.snaps++; }
  }
  if (simClock < due) soon(); else setTimeout(loop, 4);
}

let climate = 1;   // rain relative to temperate (see World::setClimate)
function startWorld(seed, years) {
  running = false;
  if (eng) eng.free();
  eng = wasmEngine(seed);
  eng.climate(climate);
  seenEvents = null;
  series = []; lastSampled = 0;
  stepCount = 0;
  lastTerrainSent = -1;
  // Running ahead (?years) uses twice the time step: it stays stable, and after 60 years the
  // villages, people and soil land where the normal step puts them (standing water a little
  // higher, which settles within moments once the normal step takes over). Half the waiting.
  const DT_FF = 0.1;
  const steps = Math.round((years * YEAR) / DT_FF);
  const ffStart = performance.now();
  let done = 0;
  postMessage({ type: 'world', seed, engine: eng.kind, terrain: eng.terrain() });
  const ff = () => {
    const t0 = performance.now();
    while (done < steps && performance.now() - t0 < 50) { eng.step(DT_FF); done++; stepCount++; if (done % 300 === 0) sample(); }
    if (done < steps) {
      postMessage({ type: 'progress', year: eng.year() });
      setTimeout(ff, 0);
      return;
    }
    if (steps) {
      if (perf) postMessage({ type: 'perf', text: `ran ${years} years in ${((performance.now() - ffStart) / 1000).toFixed(1)} s` });
      const t = eng.terrain();
      postMessage({ type: 'terrain', terrain: t }, Object.values(t).map((a) => a.buffer));
      eng.clearDirty();
    }
    simClock = 0;
    wallStart = performance.now();
    running = true;
    wanted = true;
    loop();
  };
  ff();
}

// take up a saved world: a world of the saved seed, then the save over it
function loadWorld(seed, bytes) {
  running = false;
  const old = eng;
  eng = wasmEngine(seed);
  const r = eng.load(bytes);
  if (r !== 0) { eng.free(); eng = old; running = true; postMessage({ type: 'loadFailed', code: r }); loop(); return; }
  if (old) old.free();
  eng.climate(climate);
  seenEvents = null; series = []; lastSampled = eng.year();
  stepCount = 0; lastTerrainSent = -1;
  postMessage({ type: 'world', seed, engine: eng.kind, terrain: eng.terrain(), loaded: true });
  simClock = 0; wallStart = performance.now(); running = true; wanted = true;
  loop();
}

onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'init') {
    N = m.N;
    if (m.perf) perf = { t: performance.now(), steps: 0, busy: 0, snapMs: 0, snaps: 0 };
    climate = m.climate || 1;
    try { await loadCore(m.noSimd); } catch (err) { postMessage({ type: 'fail', text: String(err) }); return; }
    startWorld(m.seed, m.years || 0);
    for (const q of queued) onmessage({ data: q });
    queued = null;
    return;
  }
  // messages that arrive while the core is still loading wait their turn
  if (queued) { queued.push(m); return; }
  if (m.type === 'new') startWorld(m.seed, 0);
  else if (m.type === 'want') { if (m.b) pool.push(m.b); wanted = true; }
  else if (m.type === 'fast') {
    // keep the simulated clock continuous when the speed changes
    const now = performance.now();
    fast = m.on;
    wallStart = now - (simClock / (RATE * (fast ? 3 : 1))) * 1000;
  }
  else if (m.type === 'touch') {
    const r = eng.touch(m.tool, m.x, m.y);
    if (r === 1) postMessage({ type: 'nope' });
    else if (r === 0) lastTerrainSent = -1e9; // show a new stone at once
  }
  else if (m.type === 'select') selected = m.id || 0;
  else if (m.type === 'climate') { climate = m.scale; eng.climate(climate); }
  else if (m.type === 'pause') {
    // hold the clock still; on resuming, carry on from where it stood
    paused = m.on;
    if (!paused && running) { wallStart = performance.now() - (simClock / (RATE * (fast ? 3 : 1))) * 1000; loop(); }
  }
  else if (m.type === 'demo') eng.demo(m.count);
  else if (m.type === 'save') {
    const bytes = eng.save();
    postMessage({ type: 'saved', bytes, year: eng.year() }, [bytes.buffer]);
  }
  else if (m.type === 'load') { if (m.climate) climate = m.climate; loadWorld(m.seed, m.bytes); }
};
let queued = [];
