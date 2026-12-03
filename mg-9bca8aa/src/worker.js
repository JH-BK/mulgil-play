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
const TAU = 30;           // flow averaged over about a year (1 year = 30 s): rivers hold their course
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
  const el = Math.max(0, world.time - lastTime);
  if (!trace || trace.length !== n) trace = new Float32Array(n);
  const fade = Math.exp(-el / TAU_TRACE);
  const a = 1 - Math.exp(-el / TAU), aw = 1 - Math.exp(-el / TAU_W);
  lastTime = world.time;
  for (let i = 0; i < n; i++) {
    const w = slowW[i] += (W[i] - slowW[i]) * aw;
    const sp = w > 0 ? Math.sqrt((U[i]) ** 2 + (V[i]) ** 2) : 0;
    b.spd[i] = sp;
    const q = slowQ[i] += (w * sp - slowQ[i]) * a;
    const tr = q > 0.03 && !world.sea[i] ? 1 : trace[i] * fade;
    trace[i] = tr; b.trace[i] = tr;
    // Thresholds from the measured spread (seed 7): the top ~10% of cells by flow carry a stream,
    // flow 0.01 and up; standing water counts from 0.03 deep (a metre or more).
    const deep = w > 0.03 ? Math.min(0.8, 0.1 + w * 4) : 0;
    const flow = q > 0.01 ? Math.min(0.8, 0.08 + q * 1.5) : 0;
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
      const target = m[i] > bl ? m[i] : bl;
      const v = vis[i] + (target - vis[i]) * 0.35;
      vis[i] = v;
      b.vis[i] = v;
      // dep: water surface relative to the ground; negative sinks a dry cell's water out of sight
      // just under the ground: on the fine mesh the drawn edge then comes from the smooth visibility
      // value, not from the water plane diving into the bank within a fraction of a cell
      if (v <= 0.05) { b.dep[i] = -0.05; continue; }
      const w = slowW[i];
      // a cell with water of its own sits on its own water
      // the real water level: shallow water stays shallow instead of floating on the ground
      if (m[i] > 0.05) { b.dep[i] = Math.max(w, 0.004); continue; }
      // little water here: use the wettest neighbour's level, never far above this ground
      let lvl = -1e9;
      if (x > 0 && slowW[i - 1] > 0.01) lvl = Math.max(lvl, H[i - 1] + slowW[i - 1]);
      if (x < N - 1 && slowW[i + 1] > 0.01) lvl = Math.max(lvl, H[i + 1] + slowW[i + 1]);
      if (y > 0 && slowW[i - N] > 0.01) lvl = Math.max(lvl, H[i - N] + slowW[i - N]);
      if (y < N - 1 && slowW[i + N] > 0.01) lvl = Math.max(lvl, H[i + N] + slowW[i + N]);
      // the neighbour's level carried over: below this ground the bank hides it, so the water's
      // edge falls where the land rises above the water
      b.dep[i] = lvl > -1e9 ? Math.max(-0.05, Math.min(lvl - H[i], 0.05)) : 0.004;
    }
  }
}

function snapshot() {
  const b = buffers();
  prepare(b);
  const msg = {
    type: 'snap', b,
    year: world.year, wet: world.clim.wet, warm: world.clim.warm,
    clouds: world.clouds.map((c) => [c.x, c.y, c.r, c.power]),
    springs: world.springs.map((s) => [s.x, s.y]),
    stones: world.stones.map((s) => [s.x, s.y]),
    touches: world.touches,
    story: storyOf(selected),
    villages: world.villages.list.map((v) => [v.id, v.x, v.y, Math.round(v.pop), v.ruinSince ? 1 : 0]),
    people: world.villages.people,
    alive: world.villages.alive,
  };
  const transfer = [b.dep.buffer, b.vis.buffer, b.spd.buffer, b.trace.buffer];
  // The ground changes slowly: send it about twice a second when it has changed.
  if (world.terrainDirty && world.steps - lastTerrainSent > 40) {
    msg.terrain = terrain();
    transfer.push(...Object.values(msg.terrain).map((a) => a.buffer));
    world.terrainDirty = false;
    lastTerrainSent = world.steps;
  }
  postMessage(msg, transfer);
}

// The picked village's story, sent with every picture while it is picked.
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

function terrain() {
  return { H: world.H.slice(), D: world.D.slice(), F: world.F.slice(), T: world.T.slice(), works: world.works.slice() };
}

function loop() {
  if (!running) return;
  const now = performance.now();
  const rate = RATE * (fast ? 3 : 1);
  const due = ((now - wallStart) / 1000) * rate;
  const t0 = performance.now();
  while (simClock < due && performance.now() - t0 < BATCH_MS) {
    world.step(DT);
    simClock += DT;
    if (perf) perf.steps++;
  }
  if (perf) {
    perf.busy += performance.now() - t0;
    if (now - perf.t > 3000) {
      postMessage({ type: "perf", text: `worker steps/s ${(perf.steps * 1000 / (now - perf.t)).toFixed(0)} (target ${(RATE * (fast ? 3 : 1) / DT).toFixed(0)}), ms/step ${(perf.busy / Math.max(1, perf.steps)).toFixed(2)}, snapshot ms ${(perf.snapMs / Math.max(1, perf.snaps)).toFixed(2)} x${perf.snaps}` });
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

function startWorld(seed, years) {
  running = false;
  world = new World(N, seed);
  vis = null;
  slowQ = null;
  slowW = null;
  trace = null;
  const steps = Math.round((years * YEAR) / DT);
  let done = 0;
  postMessage({ type: 'world', seed, terrain: terrain() });
  const ff = () => {
    const t0 = performance.now();
    while (done < steps && performance.now() - t0 < 50) { world.step(DT); done++; }
    if (done < steps) {
      postMessage({ type: 'progress', year: world.year });
      setTimeout(ff, 0);
      return;
    }
    if (steps) {
      const t = terrain();
      postMessage({ type: 'terrain', terrain: t }, Object.values(t).map((a) => a.buffer));
      world.terrainDirty = false;
    }
    simClock = 0;
    wallStart = performance.now();
    running = true;
    wanted = true;
    loop();
  };
  ff();
}

onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') { N = m.N; if (m.perf) perf = { t: performance.now(), steps: 0, busy: 0, snapMs: 0, snaps: 0 }; startWorld(m.seed, m.years || 0); }
  else if (m.type === 'new') startWorld(m.seed, 0);
  else if (m.type === 'want') { if (m.b) pool.push(m.b); wanted = true; }
  else if (m.type === 'fast') {
    // keep the simulated clock continuous when the speed changes
    const now = performance.now();
    fast = m.on;
    wallStart = now - (simClock / (RATE * (fast ? 3 : 1))) * 1000;
  }
  else if (m.type === 'touch') {
    // tapping an existing spring takes it away, free; everything else costs one touch
    const near = world.springs.findIndex((s) => Math.sqrt((s.x - m.x) ** 2 + (s.y - m.y) ** 2) < 4 * world.k);
    if (m.tool === 'spring' && near >= 0) { world.springs.splice(near, 1); return; }
    if (m.tool === 'spring' && world.springs.length >= 12) return;
    if (!world.spendTouch()) { postMessage({ type: 'nope' }); return; }
    if (m.tool === 'stone') world.placeStone(m.x, m.y);
    else if (m.tool === 'rain') world.callRain(m.x, m.y);
    else if (m.tool === 'tree') world.plantTrees(m.x, m.y);
    else world.addSpring(m.x, m.y);
    lastTerrainSent = -1e9; // show a new stone at once
  }
  else if (m.type === 'select') selected = m.id || 0;
  else if (m.type === 'demo') {
    for (const s of world.pickHighSpots(m.count)) world.addSpring(s.x, s.y);
  }
};
