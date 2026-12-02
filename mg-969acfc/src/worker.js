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
// 1. Channels come from the ground itself: every cell drains to its steepest lower neighbour, and a
//    cell that collects water from enough cells upstream (its catchment) is part of the river
//    network. Downhill paths always join up, so the network is one connected tree with no gaps.
// 2. On a channel, any steady flow is drawn as river. Flow (depth x speed) is averaged over a third
//    of a season so a stream does not blink with each passing cloud.
// 3. Off the channels, only deep standing water (lakes, floods) or a lot of flow is drawn, so a
//    sheet of rain running off a hillside is not mistaken for a river.
// 4. Each cell also takes 60% of its strongest side neighbour, so a river crossing the grid
//    diagonally stays one ribbon. The result is eased over a few frames.
const TAU = 10;           // seconds of simulated time the flow is averaged over
let slowQ = null, lastTime = 0;
let channel = null, channelAt = -1e9;
let down = null, order = null, qd = null; // drainage: next cell downhill, cells high to low
const raw = { m: null };

function channels() {
  const { H } = world, n = N * N;
  order = new Uint32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => H[b] - H[a]);
  down = new Int32Array(n).fill(-1);
  const acc = new Float32Array(n).fill(1);
  for (let k = 0; k < n; k++) {
    const i = order[k];
    const x = i % N, y = (i / N) | 0;
    if (x < 1 || y < 1 || x > N - 2 || y > N - 2) continue;
    let best = -1, bs = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy) continue;
      const j = i + dy * N + dx;
      const sl = (H[i] - H[j]) * (dx && dy ? 0.7071 : 1);
      if (sl > bs) { bs = sl; best = j; }
    }
    if (best >= 0) { acc[best] += acc[i]; down[i] = best; }
  }
  // about 5% of the map: a catchment of 150 cells on the 192-cell reference grid
  const thr = 150 * world.k * world.k;
  if (!channel) channel = new Uint8Array(n);
  for (let i = 0; i < n; i++) channel[i] = acc[i] > thr ? 1 : 0;
}

function prepare(b) {
  const { H, W, U, V } = world;
  if (!raw.m || raw.m.length !== N * N) raw.m = new Float32Array(N * N);
  if (!slowQ || slowQ.length !== N * N) { slowQ = new Float32Array(N * N); lastTime = world.time; }
  if (world.time - channelAt > 3) { channels(); channelAt = world.time; }
  const a = 1 - Math.exp(-Math.max(0, world.time - lastTime) / TAU);
  lastTime = world.time;
  const m = raw.m;
  for (let i = 0; i < N * N; i++) {
    const w = W[i];
    const sp = w > 0 ? Math.hypot(U[i], V[i]) : 0;
    b.spd[i] = sp;
    slowQ[i] += (w * sp - slowQ[i]) * a;
  }
  // Along a channel, a stretch is drawn at least as full as the stretch just above it (fading
  // slowly), so a stream that runs low in the dry season thins out instead of breaking into dashes.
  if (!qd || qd.length !== N * N) qd = new Float32Array(N * N);
  qd.set(slowQ);
  for (let k = 0; k < order.length; k++) {
    const i = order[k], j = down[i];
    if (j >= 0 && channel[i] && channel[j] && qd[i] * 0.97 > qd[j]) qd[j] = qd[i] * 0.97;
  }
  for (let i = 0; i < N * N; i++) {
    const w = W[i], q = slowQ[i];
    let show = w > 0.15 ? w : 0;                                   // lakes and floods
    if (channel[i]) { if (qd[i] > 0.02) show = Math.max(show, Math.min(0.6, 0.12 + qd[i] * 0.25)); }
    else if (q > 0.5) show = Math.max(show, Math.min(0.6, (q - 0.5) * 0.4));
    m[i] = show;
  }
  if (!vis || vis.length !== N * N) vis = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      let side = 0;
      if (x > 0 && m[i - 1] > side) side = m[i - 1];
      if (x < N - 1 && m[i + 1] > side) side = m[i + 1];
      if (y > 0 && m[i - N] > side) side = m[i - N];
      if (y < N - 1 && m[i + N] > side) side = m[i + N];
      const target = Math.max(m[i], side * 0.6);
      const v = vis[i] + (target - vis[i]) * 0.35;
      vis[i] = v;
      b.vis[i] = v;
      // A shown cell floats just above ground; a dry one sinks under it, so the water's edge
      // lands where the surface meets the terrain.
      b.surf[i] = v > 0.05 ? H[i] + Math.max(W[i], 0.1) : H[i] - 0.3;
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
  channel = null;
  channelAt = -1e9;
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
