// Runs the simulation off the main thread, so the picture stays smooth on slow phones; when the
// phone cannot keep up, the simulated time just runs slower.
// Everything the screen needs per frame is prepared here (how deep to draw the water and how visible
// it is), so the main thread only hands small grids to the GPU, which smooths and shades them.
import { World, YEAR } from './sim.js';

const DT = 0.05;
const RATE = 12;          // simulated seconds per real second at normal speed (0.2 s per 60 Hz frame)
const BATCH_MS = 12;      // longest stretch of work before checking messages again
// Next turn of the loop without the 4 ms minimum (or worse) that browsers put on chained
// setTimeout(0); messages from the page still get handled between turns.
const tick = new MessageChannel();
tick.port1.onmessage = () => loop();
const soon = () => tick.port2.postMessage(null);

let world = null, N = 0;
let fast = false;
let simClock = 0, wallStart = 0;
let vis = null;           // displayed water, smoothed over time
let lastTerrainSent = -1;
const pool = [];          // snapshot buffers handed back by the main thread
let wanted = false;
let running = false;
let lastSnap = 0;
let perf = null;      // ?perf: step and snapshot timings in the console

function buffers() {
  return pool.pop() || {
    dep: new Float32Array(N * N), vis: new Float32Array(N * N), spd: new Float32Array(N * N), trace: new Float32Array(N * N),
  };
}

// How much water to show in each cell.
// 1. It comes from the water itself, averaged so the picture shows what a person would notice at
//    this speed (a year every few seconds): depth over about two weeks, flow (depth x speed) over
//    about two months. A storm then swells a river for a moment and the seasons rise and fall,
//    instead of every passing cloud flashing water on and off.
// 2. That field is blurred a little (two passes of a 1-2-1 filter) and the sharper of the two is
//    kept. The blur rounds the edges and fills the one-cell gaps a river leaves when it runs
//    diagonally across the grid; the drawn edge then follows a smooth curve, not grid steps.
// 3. A cell that is drawn but holds little water of its own takes the water level of its wettest
//    neighbour. Where the bank is higher than that level, the ground hides the water, so the
//    shoreline follows the shape of the land.
const TAU = 60;           // flow averaged over about two years (1 year = 30 s): rivers hold their course
const TAU_W = 3;          // depth averaged over about five weeks: floods still show, a passing cloud does not
let slowQ = null, slowW = null, lastTime = 0;
// Where rivers have run: 1 under a river now, fading over about 40 years once it has moved on,
// so an old course stays faintly visible after a river shifts.
const TAU_TRACE = 40 * YEAR;
let trace = null;
let m = null, tmp = null, blur = null;

function prepare(b) {
  const { H, W, U, V } = world;
  const n = N * N;
  if (!slowQ || slowQ.length !== n) {
    slowQ = new Float32Array(n); m = new Float32Array(n); tmp = new Float32Array(n); blur = new Float32Array(n);
    slowW = Float32Array.from(W);
    lastTime = world.time;
  }
  // Water depth and flow are judged in reference-grid units (depth / k, flow / k^2), so the
  // picture looks the same on any grid; dep is handed back in this grid's cells.
  const k = world.k, ik = 1 / k, ik2 = ik * ik;
  const el = Math.max(0, world.time - lastTime);
  if (!trace || trace.length !== n) trace = new Float32Array(n);
  const fade = Math.exp(-el / TAU_TRACE);
  const a = 1 - Math.exp(-el / TAU), aw = 1 - Math.exp(-el / TAU_W);
  lastTime = world.time;
  for (let i = 0; i < n; i++) {
    const w = slowW[i] += (W[i] - slowW[i]) * aw;
    const sp = w > 0 ? Math.sqrt((U[i]) ** 2 + (V[i]) ** 2) : 0;
    b.spd[i] = sp * ik;
    const q = slowQ[i] += (w * sp * ik2 - slowQ[i]) * a;
    const tr = q > 0.03 && !world.sea[i] ? 1 : trace[i] * fade;
    trace[i] = tr; b.trace[i] = tr;
    // Thresholds from the measured spread (seed 7): the top ~5% of cells by flow carry a stream,
    // flow 0.02 and up (about the stream density of real hill country at this scale; the top 10%
    // drew every hillside gully as a straight blue streak); standing water counts from 0.03 deep
    // (a metre or more).
    const wn = w * ik;
    // Narrower than the water the model spreads: standing water from about 1.8 m deep, streams
    // from a little more flow, and a stream's own value kept low, so only big rivers are more
    // than a cell or two wide. (Before: from 1 m deep and flow 0.02, which drew every channel
    // over its whole wet band.)
    const deep = wn > 0.05 ? Math.min(0.8, 0.1 + wn * 4) : 0;
    const flow = q > 0.025 ? Math.min(0.6, 0.075 + q * 0.9) : 0;
    m[i] = deep > flow ? deep : flow;
  }
  // separable 1-2-1 blur, twice (about a 5x5 soft kernel)
  for (let pass = 0; pass < 2; pass++) {
    const src = pass === 0 ? m : blur;
    for (let y = 0; y < N; y++) {
      const r = y * N;
      for (let x = 0; x < N; x++) {
        const i = r + x;
        tmp[i] = (src[x > 0 ? i - 1 : i] + 2 * src[i] + src[x < N - 1 ? i + 1 : i]) * 0.25;
      }
    }
    for (let y = 0; y < N; y++) {
      const up = y > 0 ? -N : 0, dn = y < N - 1 ? N : 0;
      for (let x = 0; x < N; x++) {
        const i = y * N + x;
        blur[i] = (tmp[i + up] + 2 * tmp[i] + tmp[i + dn]) * 0.25;
      }
    }
  }
  if (!vis || vis.length !== n) vis = new Float32Array(n);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      const bl = blur[i];
      const bw = bl * 0.6;   // the blur rounds and joins, but spreads a stream less wide
      const target = m[i] > bw ? m[i] : bw;
      const v = vis[i] + (target - vis[i]) * 0.35;
      vis[i] = v;
      b.vis[i] = v;
      // dep: water surface relative to the ground; negative sinks a dry cell's water out of sight
      // just under the ground: on the fine mesh the drawn edge then comes from the smooth visibility
      // value, not from the water plane diving into the bank within a fraction of a cell
      if (v <= 0.05) { b.dep[i] = -0.05 * k; continue; }
      const w = slowW[i];
      // a cell with water of its own sits on its own water
      // the real water level: shallow water stays shallow instead of floating on the ground
      if (m[i] > 0.05) { b.dep[i] = Math.max(w, 0.004 * k); continue; }
      // little water here: use the wettest neighbour's level, never far above this ground
      let lvl = -1e9;
      const wet = 0.01 * k;
      if (x > 0 && slowW[i - 1] > wet) lvl = Math.max(lvl, H[i - 1] + slowW[i - 1]);
      if (x < N - 1 && slowW[i + 1] > wet) lvl = Math.max(lvl, H[i + 1] + slowW[i + 1]);
      if (y > 0 && slowW[i - N] > wet) lvl = Math.max(lvl, H[i - N] + slowW[i - N]);
      if (y < N - 1 && slowW[i + N] > wet) lvl = Math.max(lvl, H[i + N] + slowW[i + N]);
      // the neighbour's level carried over: below this ground the bank hides it, so the water's
      // edge falls where the land rises above the water
      b.dep[i] = lvl > -1e9 ? Math.max(-0.05 * k, Math.min(lvl - H[i], 0.05 * k)) : 0.004 * k;
    }
  }
}

// ---- the engine: the C++ core as WebAssembly when it loads, the JavaScript model otherwise ----
// Both give the worker the same few calls. The WebAssembly core is the same code that will run in
// the Godot build (core/*.cpp) and is about twice as fast; ?core=js keeps the JavaScript model.
let Core = null;          // the WebAssembly module, once loaded
let eng = null;
let stepCount = 0;
async function loadCore() {
  try {
    const { default: createCore } = await import('./core/mulgil-core.mjs');
    Core = await createCore();
  } catch (e) {
    Core = null;
  }
}

function jsEngine(seed) {
  world = new World(N, seed);
  vis = null; slowQ = null; slowW = null; trace = null;
  return {
    kind: 'js',
    year: () => world.year,
    step: (dt) => world.step(dt),
    prepare: (b) => prepare(b),
    state: (sel) => ({
      year: world.year, wet: world.clim.wet, warm: world.clim.warm,
      clouds: world.clouds.map((c) => [c.x, c.y, c.r, c.power]),
      springs: world.springs.map((s) => [s.x, s.y]),
      stones: world.stones.map((s) => [s.x, s.y]),
      touches: world.touches,
      story: storyOf(sel),
      villages: world.villages.list.map((v) => [v.id, v.x, v.y, Math.round(v.pop), v.ruinSince ? 1 : 0]),
      people: world.villages.people,
      alive: world.villages.alive,
    }),
    terrain: () => ({ H: world.H.slice(), D: world.D.slice(), F: world.F.slice(), T: world.T.slice(), works: world.works.slice() }),
    dirty: () => world.terrainDirty,
    clearDirty: () => { world.terrainDirty = false; },
    // 0 done, 1 no touch left, 2 a spring taken away (free)
    touch: (tool, x, y) => {
      const near = world.springs.findIndex((s) => Math.sqrt((s.x - x) ** 2 + (s.y - y) ** 2) < 4 * world.k);
      if (tool === 'spring' && near >= 0) { world.springs.splice(near, 1); return 2; }
      if (tool === 'spring' && world.springs.length >= 12) return 0;
      if (!world.spendTouch()) return 1;
      if (tool === 'stone') world.placeStone(x, y);
      else if (tool === 'rain') world.callRain(x, y);
      else if (tool === 'tree') world.plantTrees(x, y);
      else world.addSpring(x, y);
      return 0;
    },
    demo: (n) => { for (const s of world.pickHighSpots(n)) world.addSpring(s.x, s.y); },
    free: () => {},
  };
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
      b.dep.set(disp(0)); b.vis.set(disp(1)); b.spd.set(disp(2)); b.trace.set(disp(3));
    },
    state: (sel) => JSON.parse(M.UTF8ToString(M._mg_state(c, sel || 0))),
    terrain: () => ({ H: grid(0).slice(), D: grid(1).slice(), F: grid(2).slice(), T: grid(3).slice(), works: grid(4).slice() }),
    dirty: () => M._mg_terrain_dirty(c, 0) === 1,
    clearDirty: () => { M._mg_terrain_dirty(c, 1); },
    touch: (tool, x, y) => M._mg_touch(c, TOOLS[tool] ?? 3, x, y),
    demo: (k) => M._mg_demo(c, k),
    free: () => M._mg_free(c),
  };
}

function snapshot() {
  const b = buffers();
  eng.prepare(b);
  const msg = { type: 'snap', b, ...eng.state(selected) };
  if (!selected) msg.story = null;
  const transfer = [b.dep.buffer, b.vis.buffer, b.spd.buffer, b.trace.buffer];
  // The ground changes slowly: send it about twice a second when it has changed.
  if (eng.dirty() && stepCount - lastTerrainSent > 40) {
    msg.terrain = eng.terrain();
    transfer.push(...Object.values(msg.terrain).map((a) => a.buffer));
    eng.clearDirty();
    lastTerrainSent = stepCount;
  }
  postMessage(msg, transfer);
}

// The picked village's story (JavaScript model), sent with every picture while it is picked.
let selected = 0;
function storyOf(id) {
  if (!id) return null;
  const v = world.villages.list.find((u) => u.id === id);
  if (!v) return { id, gone: true };
  return {
    id, name: v.name, meaning: v.meaning, nameEn: v.nameEn, meaningEn: v.meaningEn, x: v.x, y: v.y, founded: Math.floor(v.founded) + 1, pop: Math.round(v.pop),
    peak: Math.round(v.peak), cap: Math.round(v.cap), wood: v.wood ?? 1, water: v.water || 'river',
    floods: v.floods, ruin: v.ruinSince ? Math.floor(v.ruinSince) + 1 : 0, history: v.history,
  };
}

function loop() {
  if (!running) return;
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

let useWasm = true;
function startWorld(seed, years) {
  running = false;
  if (eng) eng.free();
  eng = useWasm && Core ? wasmEngine(seed) : jsEngine(seed);
  stepCount = 0;
  lastTerrainSent = -1;
  const steps = Math.round((years * YEAR) / DT);
  let done = 0;
  postMessage({ type: 'world', seed, engine: eng.kind, terrain: eng.terrain() });
  const ff = () => {
    const t0 = performance.now();
    while (done < steps && performance.now() - t0 < 50) { eng.step(DT); done++; stepCount++; }
    if (done < steps) {
      postMessage({ type: 'progress', year: eng.year() });
      setTimeout(ff, 0);
      return;
    }
    if (steps) {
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

onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'init') {
    N = m.N;
    if (m.perf) perf = { t: performance.now(), steps: 0, busy: 0, snapMs: 0, snaps: 0 };
    useWasm = m.core !== 'js';
    if (useWasm) await loadCore();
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
  else if (m.type === 'demo') eng.demo(m.count);
};
let queued = [];
