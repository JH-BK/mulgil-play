// Runs the simulation off the main thread, so the picture stays smooth on slow phones; when the
// phone cannot keep up, the simulated time just runs slower.
// Everything the screen needs per frame is prepared here (water surface, how visible the water is,
// normals), so the main thread only copies numbers into the GPU buffers.
import { World, YEAR } from './sim.js';

const DT = 0.05;
const RATE = 12;          // simulated seconds per real second at normal speed (0.2 s per 60 Hz frame)
const BATCH_MS = 6;       // longest stretch of work before checking messages again

let world = null, N = 0;
let fast = false;
let simClock = 0, wallStart = 0;
let vis = null;           // displayed water, smoothed over time
let lastTerrainSent = -1;
const pool = [];          // snapshot buffers handed back by the main thread
let wanted = false;
let running = false;

function buffers() {
  return pool.pop() || {
    surf: new Float32Array(N * N), vis: new Float32Array(N * N), spd: new Float32Array(N * N),
    nor: new Float32Array(N * N * 3),
  };
}

function normals(out, h) {
  for (let y = 0; y < N; y++) {
    const r = y * N, up = y > 0 ? -N : 0, dn = y < N - 1 ? N : 0;
    for (let x = 0; x < N; x++) {
      const i = r + x;
      const gx = h[x < N - 1 ? i + 1 : i] - h[x > 0 ? i - 1 : i];
      const gy = h[i + dn] - h[i + up];
      const l = 1 / Math.sqrt(gx * gx + 4 + gy * gy);
      out[i * 3] = -gx * l; out[i * 3 + 1] = 2 * l; out[i * 3 + 2] = -gy * l;
    }
  }
}

// How much water to show in each cell.
// 1. It comes from the water itself: depth, or flow (depth x speed) averaged over a third of a
//    season so a stream does not blink with each passing cloud or vanish in a dry week.
// 2. That field is blurred a little (two passes of a 1-2-1 filter) and the sharper of the two is
//    kept. The blur rounds the edges and fills the one-cell gaps a river leaves when it runs
//    diagonally across the grid; the drawn edge then follows a smooth curve, not grid steps.
// 3. A cell that is drawn but holds little water of its own takes the water level of its wettest
//    neighbour. Where the bank is higher than that level, the ground hides the water, so the
//    shoreline follows the shape of the land.
const TAU = 10;           // seconds of simulated time the flow is averaged over
let slowQ = null, lastTime = 0;
let m = null, tmp = null, blur = null;

function prepare(b) {
  const { H, W, U, V } = world;
  const n = N * N;
  if (!slowQ || slowQ.length !== n) {
    slowQ = new Float32Array(n); m = new Float32Array(n); tmp = new Float32Array(n); blur = new Float32Array(n);
    lastTime = world.time;
  }
  const a = 1 - Math.exp(-Math.max(0, world.time - lastTime) / TAU);
  lastTime = world.time;
  for (let i = 0; i < n; i++) {
    const w = W[i];
    const sp = w > 0 ? Math.hypot(U[i], V[i]) : 0;
    b.spd[i] = sp;
    const q = slowQ[i] += (w * sp - slowQ[i]) * a;
    // Thresholds: a sheet of monsoon rain on a hillside averages roughly 0.1-0.3 in flow, a river
    // 1-5, so flow counts from 0.25; standing water from 0.1 deep.
    const deep = w > 0.1 ? w : 0;
    const flow = q > 0.25 ? Math.min(0.8, 0.08 + (q - 0.25) * 0.4) : 0;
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
      if (v <= 0.05) { b.surf[i] = H[i] - 0.3; continue; }
      const w = W[i];
      // a cell with water of its own sits on its own water
      if (m[i] > 0.05) { b.surf[i] = H[i] + Math.max(w, 0.1); continue; }
      // little water here: use the wettest neighbour's level, never far above this ground
      let lvl = -1e9;
      if (x > 0 && W[i - 1] > 0.06) lvl = Math.max(lvl, H[i - 1] + W[i - 1]);
      if (x < N - 1 && W[i + 1] > 0.06) lvl = Math.max(lvl, H[i + 1] + W[i + 1]);
      if (y > 0 && W[i - N] > 0.06) lvl = Math.max(lvl, H[i - N] + W[i - N]);
      if (y < N - 1 && W[i + N] > 0.06) lvl = Math.max(lvl, H[i + N] + W[i + N]);
      b.surf[i] = lvl > -1e9 ? Math.min(lvl, H[i] + 0.25) : H[i] + 0.04;
    }
  }
  normals(b.nor, b.surf);
}

function snapshot() {
  const b = buffers();
  prepare(b);
  const msg = {
    type: 'snap', b,
    year: world.year, season: world.seasonName,
    clouds: world.clouds.map((c) => [c.x, c.y, c.r, c.power]),
    springs: world.springs.map((s) => [s.x, s.y]),
    villages: world.villages.list.map((v) => [v.id, v.x, v.y, Math.round(v.pop), v.ruinSince ? 1 : 0]),
    people: world.villages.people,
    alive: world.villages.alive,
  };
  const transfer = [b.surf.buffer, b.vis.buffer, b.spd.buffer, b.nor.buffer];
  // The ground changes slowly: send it about twice a second when it has changed.
  if (world.terrainDirty && world.steps - lastTerrainSent > 40) {
    msg.terrain = terrain();
    transfer.push(...Object.values(msg.terrain).map((a) => a.buffer));
    world.terrainDirty = false;
    lastTerrainSent = world.steps;
  }
  postMessage(msg, transfer);
}

function terrain() {
  const nor = new Float32Array(N * N * 3);
  normals(nor, world.H);
  return { H: world.H.slice(), D: world.D.slice(), F: world.F.slice(), nor };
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
  }
  // Fell far behind (slow phone): stop trying to catch up and just run as fast as it can.
  if (due - simClock > 1) { wallStart = now - (simClock / rate) * 1000; }
  if (wanted) { wanted = false; snapshot(); }
  setTimeout(loop, simClock < due ? 0 : 4);
}

function startWorld(seed, years) {
  running = false;
  world = new World(N, seed);
  vis = null;
  slowQ = null;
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
  if (m.type === 'init') { N = m.N; startWorld(m.seed, m.years || 0); }
  else if (m.type === 'new') startWorld(m.seed, 0);
  else if (m.type === 'want') { if (m.b) pool.push(m.b); wanted = true; }
  else if (m.type === 'fast') {
    // keep the simulated clock continuous when the speed changes
    const now = performance.now();
    fast = m.on;
    wallStart = now - (simClock / (RATE * (fast ? 3 : 1))) * 1000;
  }
  else if (m.type === 'spring') {
    const near = world.springs.findIndex((s) => Math.hypot(s.x - m.x, s.y - m.y) < 4 * world.k);
    if (near >= 0) world.springs.splice(near, 1);
    else if (world.springs.length < 12) world.addSpring(m.x, m.y);
  }
  else if (m.type === 'demo') {
    for (const s of world.pickHighSpots(m.count)) world.addSpring(s.x, s.y);
  }
};
