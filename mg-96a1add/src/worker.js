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
    wet: new Float32Array(N * N), line: new Float32Array(N * N),
  };
}

// How much water to show in each cell.
// 1. It comes from the water itself, averaged so the picture shows what a person would notice at
//    this speed (a year every few seconds): depth over about five weeks, flow (depth x speed) and
//    its direction over about a year. A storm then swells a river for a moment instead of every
//    passing cloud flashing water on and off. Depth and flow are judged in reference-grid units
//    (depth / k, flow / k^2), so the picture looks the same on any grid.
// 2. Standing water (lakes, ponds, the sea) and floods over usually dry ground are drawn as far
//    as they reach. That field is blurred a little (two passes of a 1-2-1 filter) and the larger
//    of the two kept, which rounds the shores.
// 3. Running water is drawn as a line along the middle of its channel, as wide as the flow calls
//    for: about 8 m for a brook and up to about 40 m for the biggest river. That keeps rivers in
//    the same proportion to the houses and trees (all drawn two to three times life size); before,
//    every stream was drawn over all the cells it wet, two to five cells (50-150 m) wide.
//    The middle of a channel is the cell with more flow than both its neighbours across the flow;
//    the neighbour ahead with the most flow is marked too, so the line has no holes. These cells
//    go to the screen on their own (b.line), and the shader reads them with a smooth cubic
//    B-spline instead of straight-line interpolation: a river running diagonally across the grid
//    is then a continuous, gently curving line, not a staircase of cells or a row of beads. Each
//    cell's value is set so the drawn edge falls at the wanted half width. b.wet also marks these
//    cells (for keeping houses and roads off the water).
// 4. A cell that is drawn but holds little water of its own takes the water level of its wettest
//    neighbour. Where the bank is higher than that level, the ground hides the water, so the
//    shoreline follows the shape of the land.
const TAU = 30;           // flow averaged over about a year (1 year = 30 s): rivers hold their course
const TAU_W = 3;          // depth averaged over about five weeks: floods still show, a passing cloud does not
const REF_CELL = 1500 / 42; // metres in a cell of the reference grid (the highest peak is ~1,500 m)
// the cubic B-spline weight at distance d (in cells): the drawn profile across a line of cells
const bspline = (d) => (d < 1 ? 2 / 3 - d * d + 0.5 * d * d * d : d < 2 ? (2 - d) ** 3 / 6 : 0);
const EDGE = 0.07;        // the drawn shore: where the smoothly interpolated value crosses this
let slowQ = null, slowW = null, slowFx = null, slowFy = null, line = null, lastTime = 0;
// Where rivers have run: 1 under a river now, fading over about 40 years once it has moved on,
// so an old course stays faintly visible after a river shifts.
const TAU_TRACE = 40 * YEAR;
let trace = null;
let m = null, tmp = null, blur = null;

function prepare(b) {
  const { H, W, U, V, WY, sea } = world;
  const n = N * N;
  if (!slowQ || slowQ.length !== n) {
    slowQ = new Float32Array(n); m = new Float32Array(n); tmp = new Float32Array(n); blur = new Float32Array(n);
    slowFx = new Float32Array(n); slowFy = new Float32Array(n); line = new Float32Array(n);
    slowW = Float32Array.from(W);
    lastTime = world.time;
  }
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
    const wk = w > 0 ? w * ik2 : 0;
    slowFx[i] += (wk * U[i] - slowFx[i]) * a;
    slowFy[i] += (wk * V[i] - slowFy[i]) * a;
    const tr = q > 0.03 && !sea[i] ? 1 : trace[i] * fade;
    trace[i] = tr; b.trace[i] = tr;
    // standing water a metre or more deep (slower than about a cell a second), or a flood of half
    // a metre over ground that is usually dry: drawn to its full extent
    const wn = w * ik;
    const still = wn > 0.03 && sp * ik < 1;
    const flood = wn > 0.015 && WY[i] < 0.005;
    m[i] = still || flood ? Math.min(0.8, 0.1 + wn * 4) : 0;
    line[i] = 0;
  }
  // running water: a line down the middle of each channel
  const r = Math.SQRT1_2;
  for (let y = 1; y < N - 1; y++) {
    for (let x = 1; x < N - 1; x++) {
      const i = y * N + x, q = slowQ[i];
      if (q <= 0.02 || sea[i]) continue;
      const fx = slowFx[i], fy = slowFy[i], fl = Math.sqrt(fx * fx + fy * fy);
      if (fl < 1e-9) continue;
      const dx = fx / fl, dy = fy / fl;
      const px = Math.round(-dy), py = Math.round(dx); // across the flow, as a step to a neighbour
      if (!(q > slowQ[i + py * N + px] && q >= slowQ[i - py * N - px])) continue;
      const width = Math.max(8, 32 * Math.sqrt(q));  // metres
      const hw = Math.min(0.85, 0.5 * width * k / REF_CELL);
      const v = EDGE / bspline(hw);                  // drawn EDGE crossing hw from the middle
      if (v > line[i]) line[i] = v;
      // the neighbour ahead with most flow continues the line where the next middle cell is off
      // to the side
      let best = -1, bq = -1;
      for (const [ex, ey] of [[dx, dy], [(dx - dy) * r, (dx + dy) * r], [(dx + dy) * r, (dy - dx) * r]]) {
        const ox = Math.round(ex), oy = Math.round(ey);
        const j = i + oy * N + ox;
        if ((ox || oy) && slowQ[j] > bq) { bq = slowQ[j]; best = j; }
      }
      if (best >= 0 && !sea[best] && v > line[best]) line[best] = v;
    }
  }
  b.line.set(line);
  // separable 1-2-1 blur of the standing water, twice (about a 5x5 soft kernel)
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
      // standing water: smoothed over time (b.vis); with the running water it marks b.wet
      const bl = blur[i];
      const target = m[i] > bl ? m[i] : bl;
      const va = vis[i] + (target - vis[i]) * 0.35;
      vis[i] = va;
      b.vis[i] = va;
      const v = va > line[i] ? va : line[i];
      b.wet[i] = v;
      const own = m[i] > line[i] ? m[i] : line[i];
      // dep: water surface relative to the ground; negative sinks a dry cell's water out of sight
      // just under the ground: on the fine mesh the drawn edge then comes from the smooth visibility
      // value, not from the water plane diving into the bank within a fraction of a cell
      if (v <= 0.05) { b.dep[i] = -0.05 * k; continue; }
      const w = slowW[i];
      // a cell with water of its own sits on its own water
      // the real water level: shallow water stays shallow instead of floating on the ground
      if (own > 0.05) { b.dep[i] = Math.max(w, 0.004 * k); continue; }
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
  vis = null; slowQ = null; slowW = null; slowFx = null; slowFy = null; line = null; trace = null;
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
      b.dep.set(disp(0)); b.vis.set(disp(1)); b.spd.set(disp(2)); b.trace.set(disp(3)); b.wet.set(disp(4));
      b.line.set(disp(5));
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
  const transfer = [b.dep.buffer, b.vis.buffer, b.spd.buffer, b.trace.buffer, b.wet.buffer, b.line.buffer];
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
