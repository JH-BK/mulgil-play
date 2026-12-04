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
    wet: new Float32Array(N * N), line: new Float32Array(8 * N * N),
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
//    A river is a chain of cells: it starts at cells in the middle of a channel (more flow than
//    both neighbours across the flow) and runs on, cell by cell, to the neighbour ahead with the
//    most flow, until the water is gone or reaches the sea. The model's water moves between the
//    four side neighbours of a cell, so such chains step along the grid like streets. Each point
//    of a chain is therefore moved to a weighted average of the chain four cells up and down
//    (steps become curves) and then a few metres to the side by a fixed smooth noise (long
//    straight runs wander gently). The chain goes into a grid twice as fine as the model's (b.line)
//    as the signed distance from the line and its half width (see e. below), and the shader reads
//    it for every pixel, so the edge is smooth whatever the mesh. b.wet also marks these cells (for
//    keeping houses and roads off the water). Tried before: drawing the chain cells themselves
//    (with straight or B-spline blending), which kept the street-grid look.
// 4. A cell that is drawn but holds little water of its own takes the water level of its wettest
//    neighbour. Where the bank is higher than that level, the ground hides the water, so the
//    shoreline follows the shape of the land.
const TAU = 30;           // flow averaged over about a year (1 year = 30 s): rivers hold their course
const TAU_W = 3;          // depth averaged over about five weeks: floods still show, a passing cloud does not
// Where the player has just acted (a spring, rain they called), rivers are drawn from the flow of
// the last couple of weeks instead of the year, along the way the water will run from there: a
// new spring's stream runs down within seconds and called rain swells the streams below it, while
// the rest of the map stays calm.
const TAU_FAST = 1.5;
const FOCUS_YEARS = 1.5;  // how long after called rain its streams are drawn this way
const REF_CELL = 1500 / 42; // metres in a cell of the reference grid (the highest peak is ~1,500 m)
const EDGE = 0.07;        // the drawn shore: where the smoothly interpolated value crosses this
let slowQ = null, slowW = null, slowFx = null, slowFy = null, line = null, lastTime = 0;
let fastQ = null, fastFx = null, fastFy = null, focus = null, eQ = null, eFx = null, eFy = null;
let mark = null, down = null, up = null, posX = null, posY = null, touched = null, keep = null, lone = null, qRaw = null, qSm = null;
const nodes = [];
// weights along a river chain, for 0..4 cells away (a Gaussian about two cells wide)
const SMOOTH = [1, 0.88, 0.61, 0.32, 0.14];
// a stream shorter than this many cells (about 150 m on the reference grid) is not drawn
const MIN_RUN = 5;
const FAR = 9;            // signed distance stored where no stream is near
// smooth value noise in 0..1 on integer lattice points (the same in core/display.cpp)
function hash2(ix, iy) {
  let h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
function valueNoise(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
  const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy), b = hash2(ix + 1, iy), c = hash2(ix, iy + 1), d = hash2(ix + 1, iy + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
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
    fastQ = new Float32Array(n); fastFx = new Float32Array(n); fastFy = new Float32Array(n); focus = new Uint8Array(n);
    eQ = new Float32Array(n); eFx = new Float32Array(n); eFy = new Float32Array(n);
    mark = new Uint8Array(n); down = new Int32Array(n); up = new Int32Array(n); posX = new Float32Array(n); posY = new Float32Array(n);
    touched = new Uint8Array(n); keep = new Uint8Array(n); lone = new Uint8Array(n); qRaw = new Float32Array(n); qSm = new Float32Array(n);
    nodes.length = 0;
    slowW = Float32Array.from(W);
    lastTime = world.time;
  }
  const k = world.k, ik = 1 / k, ik2 = ik * ik;
  const el = Math.max(0, world.time - lastTime);
  if (!trace || trace.length !== n) trace = new Float32Array(n);
  const fade = Math.exp(-el / TAU_TRACE);
  const a = 1 - Math.exp(-el / TAU), aw = 1 - Math.exp(-el / TAU_W), af = 1 - Math.exp(-el / TAU_FAST);
  lastTime = world.time;
  for (let i = 0; i < n; i++) {
    const w = slowW[i] += (W[i] - slowW[i]) * aw;
    const sp = w > 0 ? Math.sqrt((U[i]) ** 2 + (V[i]) ** 2) : 0;
    b.spd[i] = sp * ik;
    const q = slowQ[i] += (w * sp * ik2 - slowQ[i]) * a;
    const wk = w > 0 ? w * ik2 : 0;
    slowFx[i] += (wk * U[i] - slowFx[i]) * a;
    slowFy[i] += (wk * V[i] - slowFy[i]) * a;
    fastQ[i] += (w * sp * ik2 - fastQ[i]) * af;
    fastFx[i] += (wk * U[i] - fastFx[i]) * af;
    fastFy[i] += (wk * V[i] - fastFy[i]) * af;
    const tr = q > 0.03 && !sea[i] ? 1 : trace[i] * fade;
    trace[i] = tr; b.trace[i] = tr;
    // standing water a metre or more deep (slower than about a cell a second), or a flood of half
    // a metre over ground that is usually dry: drawn to its full extent
    const wn = w * ik;
    const still = wn > 0.03 && sp * ik < 1;
    const flood = wn > 0.015 && WY[i] < 0.005;
    m[i] = still || flood ? Math.min(0.8, 0.1 + wn * 4) : 0;
    lone[i] = still && !flood ? 1 : 0;
    line[i] = 0; touched[i] = 0;
  }
  // a pool of a single cell or two (often just a slow stretch of a stream) is not drawn: a row of
  // them looked like beads; a pond needs deep water in at least two of the four cells around it
  for (let y = 1; y < N - 1; y++) {
    for (let x = 1; x < N - 1; x++) {
      const i = y * N + x;
      if (!lone[i]) continue;
      const d = 0.03 * k;
      const c = (slowW[i - 1] > d) + (slowW[i + 1] > d) + (slowW[i - N] > d) + (slowW[i + N] > d);
      if (c < 2) m[i] = 0;
    }
  }
  // where the player has acted: recent flow along the way the water runs from there
  focus.fill(0);
  const mark3 = (x, y, rr) => {
    for (let dy = -rr; dy <= rr; dy++) for (let dx = -rr; dx <= rr; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx >= 0 && yy >= 0 && xx < N && yy < N && dx * dx + dy * dy <= rr * rr + 1) focus[yy * N + xx] = 1;
    }
  };
  const downhill = (x, y) => { // the way water runs: always to the lowest neighbour of the surface
    mark3(x, y, 2);
    for (let t = 0; t < 4 * N; t++) {
      const i = y * N + x;
      if (sea[i] || x < 1 || y < 1 || x > N - 2 || y > N - 2) break;
      let best = i, bh = H[i] + W[i];
      for (const o of [-1, 1, -N, N, -N - 1, -N + 1, N - 1, N + 1]) {
        const h = H[i + o] + W[i + o];
        if (h < bh) { bh = h; best = i + o; }
      }
      if (best === i) break;
      x = best % N; y = (best - x) / N;
      mark3(x, y, 1);
    }
  };
  const rainy = (x, y, r) => {
    mark3(Math.round(x), Math.round(y), Math.ceil(r));
    for (let t = 0; t < 9; t++) {
      const ang = t * 0.698, rr = t ? 0.6 * r : 0;
      const px = Math.round(x + Math.cos(ang) * rr), py = Math.round(y + Math.sin(ang) * rr);
      if (px > 0 && py > 0 && px < N - 1 && py < N - 1) downhill(px, py);
    }
  };
  for (const sp of world.springs) downhill(sp.x, sp.y);
  for (const c of world.clouds) if (c.kind === 2) rainy(c.x, c.y, c.r);
  for (const rn of world.rains) if (world.time - rn.time < FOCUS_YEARS * YEAR) rainy(rn.x, rn.y, 14 * k);
  for (let i = 0; i < n; i++) {
    if (focus[i] && fastQ[i] > slowQ[i]) { eQ[i] = fastQ[i]; eFx[i] = fastFx[i]; eFy[i] = fastFy[i]; }
    else { eQ[i] = slowQ[i]; eFx[i] = slowFx[i]; eFy[i] = slowFy[i]; }
  }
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
      if (v <= 0.05 && !touched[i]) { b.dep[i] = -0.05 * k; continue; }
      const w = slowW[i];
      // a cell with water of its own sits on its own water
      // the real water level: shallow water stays shallow instead of floating on the ground
      if (own > 0.05) { b.dep[i] = Math.max(w, 0.004 * k); continue; }
      const floor = touched[i] ? 0.004 * k : -0.05 * k;  // under a drawn river line: on the ground
      // little water here: use the wettest neighbour's level, never far above this ground
      let lvl = -1e9;
      const wet = 0.01 * k;
      if (x > 0 && slowW[i - 1] > wet) lvl = Math.max(lvl, H[i - 1] + slowW[i - 1]);
      if (x < N - 1 && slowW[i + 1] > wet) lvl = Math.max(lvl, H[i + 1] + slowW[i + 1]);
      if (y > 0 && slowW[i - N] > wet) lvl = Math.max(lvl, H[i - N] + slowW[i - N]);
      if (y < N - 1 && slowW[i + N] > wet) lvl = Math.max(lvl, H[i + N] + slowW[i + N]);
      // the neighbour's level carried over: below this ground the bank hides it, so the water's
      // edge falls where the land rises above the water
      b.dep[i] = lvl > -1e9 ? Math.max(floor, Math.min(lvl - H[i], 0.05 * k)) : 0.004 * k;
    }
  }
  traceRivers(b, eQ, eFx, eFy, sea, k);
}

// ---- rivers as streamlines ----
// A river is drawn along a streamline of the water's flow (its direction averaged over the year, or
// over the last couple of weeks where the player has just acted), traced in small steps between
// cells, so its course follows the water and is not tied to the grid:
// 1. Starts: cells in the middle of a channel (more flow than both neighbours across the flow),
//    the smallest first, so headwaters start their streams and the larger rivers grow from them.
// 2. From a start the line runs downstream in half-cell steps (second-order Runge-Kutta on the
//    blended flow direction). After each step it is drawn a little toward the side with more flow,
//    so it keeps to the thalweg (the line of strongest flow) instead of drifting onto the banks.
// 3. It ends where the flow fades out, at the sea, in standing water, or where it meets a stream
//    already drawn (a confluence: it joins that stream's line). A start too close to a stream
//    already drawn is skipped, so a channel spread over several cells gets one line, not several.
// 4. Lines shorter than about 150 m (5 reference cells) that join nothing are dropped.
// 5. Width follows the discharge (the flow summed across the channel): 32 m x sqrt(discharge),
//    at least 8 m, narrowing over the first few steps from the source.
// Each step goes into the fine grid as before (signed distance and half width).
// Tried before: cells chained into a line and smoothed afterwards. The result still followed the
// grid in places, wandered by a made-up noise, and a big new stream came out as a braided fan.
const R_Q0 = 0.02;        // flow (reference units) at which a stream is drawn
const R_STEP = 0.5;       // cells per tracing step
let rOcc = null, rStep = null, rQx = null, rCell = null, rLineCache = null, rTick = 0;
function traceRivers(b, Q, Fx, Fy, sea, k) {
  const n = N * N, F = 2 * N, ik = 1 / k;
  if (!rOcc || rOcc.length !== F * F) {
    rOcc = new Int32Array(F * F); rStep = new Int32Array(F * F); rQx = new Float32Array(n); rCell = new Uint8Array(n);
    rLineCache = new Float32Array(2 * F * F); rTick = 0;
  }
  // rivers change slowly: they are traced on every third picture, and the last tracing is reused
  // in between
  if (rTick++ % 3) { b.line.set(rLineCache); markRiverCells(b, n, k); return; }
  const L = rLineCache;
  const at = (A, x, y) => {
    x = Math.min(N - 1.001, Math.max(0, x)); y = Math.min(N - 1.001, Math.max(0, y));
    const ix = x | 0, iy = y | 0, fx = x - ix, fy = y - iy, i = iy * N + ix;
    return A[i] * (1 - fx) * (1 - fy) + A[i + 1] * fx * (1 - fy) + A[i + N] * (1 - fx) * fy + A[i + N + 1] * fx * fy;
  };
  // the discharge across the channel at each flowing cell (for widths)
  const seeds = [];
  for (let y = 1; y < N - 1; y++) {
    for (let x = 1; x < N - 1; x++) {
      const i = y * N + x, q = Q[i];
      rQx[i] = 0;
      if (q <= R_Q0 || sea[i]) continue;
      const fx = Fx[i], fy = Fy[i], fl = Math.sqrt(fx * fx + fy * fy);
      if (fl < 1e-9) continue;
      const px = Math.round(-fy / fl), py = Math.round(fx / fl), step = py * N + px;
      let sum = q;
      for (const sgn of [1, -1]) {
        let prev = q;
        for (let t = 1, j = i; t <= 4; t++) {
          j += sgn * step;
          if (j < 0 || j >= n) break;
          const qj = Q[j];
          if (qj > prev || qj < 0.25 * q) break;
          sum += qj; prev = qj;
        }
      }
      rQx[i] = sum * ik;
      if (q > Q[i + step] && q > Q[i - step]) seeds.push(i);
    }
  }
  seeds.sort((u, v) => Q[u] - Q[v]);
  rOcc.fill(0); rCell.fill(0);
  for (let t = 0; t < L.length; t += 2) { L[t] = FAR; L[t + 1] = 0; }
  const lines = [];             // arrays of points [x, y, x, y, ...]
  const dsep = Math.max(1, Math.round(1.4 * k * 2));  // fine cells: keep starts this far from streams
  // a stream mark within rad fine cells: of another line (self = this line's id), or, with
  // before > 0, of this line itself from before that step (it is circling back)
  const near = (x, y, rad, self, before = 0) => {
    const cx = Math.round(x * 2), cy = Math.round(y * 2);
    let best = -1, bd = 1e9;
    for (let dy = -rad; dy <= rad; dy++) for (let dx = -rad; dx <= rad; dx++) {
      const xx = cx + dx, yy = cy + dy;
      if (xx < 0 || yy < 0 || xx >= F || yy >= F) continue;
      const o = rOcc[yy * F + xx];
      if (!o) continue;
      if (before > 0 ? o !== self || rStep[yy * F + xx] >= before : o === self) continue;
      const d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = yy * F + xx; }
    }
    return best;
  };
  const dir = (x, y) => {
    const fx = at(Fx, x, y), fy = at(Fy, x, y), fl = Math.sqrt(fx * fx + fy * fy);
    return fl > 1e-9 ? [fx / fl, fy / fl] : null;
  };
  for (const s0 of seeds) {
    let x = s0 % N, y = (s0 - x) / N;
    if (near(x, y, dsep, 0) >= 0) continue;
    const id = lines.length + 1, pts = [x, y];
    let joined = -1;
    for (let t = 0; t < 8 * N; t++) {
      const d1 = dir(x, y);
      if (!d1) break;
      const d2 = dir(x + d1[0] * R_STEP * 0.5, y + d1[1] * R_STEP * 0.5) || d1;
      let nx = x + d2[0] * R_STEP, ny = y + d2[1] * R_STEP;
      // keep to the thalweg: lean toward the side with more flow
      const qa = at(Q, nx - d2[1] * 0.35, ny + d2[0] * 0.35), qb = at(Q, nx + d2[1] * 0.35, ny - d2[0] * 0.35);
      const lean = Math.max(-1, Math.min(1, (qa - qb) / (qa + qb + 1e-9))) * 0.15;
      nx += -d2[1] * lean; ny += d2[0] * lean;
      if (nx < 1 || ny < 1 || nx > N - 2 || ny > N - 2) break;
      const ci = Math.round(ny) * N + Math.round(nx);
      if (sea[ci] || b.vis[ci] > 0.3) { pts.push(nx, ny); break; }      // reached the sea or a lake
      if (at(Q, nx, ny) < R_Q0 * 0.5) break;                             // the flow fades out
      const o = near(nx, ny, 1, id);                                     // another stream: join it
      if (o >= 0) { joined = o; pts.push((o % F) * 0.5, ((o / F) | 0) * 0.5); break; }
      if ((pts.length >> 1) > 8 && near(nx, ny, 1, id, (pts.length >> 1) - 6) >= 0) break;  // circling back
      pts.push(nx, ny);
      x = nx; y = ny;
      // mark as we go (only this line's own marks are tested above, by step)
      const fi = Math.round(ny * 2) * F + Math.round(nx * 2);
      if (!rOcc[fi]) { rOcc[fi] = id; rStep[fi] = pts.length >> 1; }
    }
    const len = (pts.length / 2 - 1) * R_STEP;
    if (len < 5 * k && joined < 0) {      // too short: take its marks back
      for (let p = 0; p < pts.length; p += 2) {
        const fi = Math.round(pts[p + 1] * 2) * F + Math.round(pts[p] * 2);
        if (rOcc[fi] === id) rOcc[fi] = 0;
      }
      lines.push(null);
      continue;
    }
    lines.push(pts);
  }
  // draw the lines: signed distance and half width on the fine grid
  for (const pts of lines) {
    if (!pts) continue;
    const m = pts.length / 2;
    for (let p = 0; p + 1 < m; p++) {
      const x0 = pts[2 * p], y0 = pts[2 * p + 1], x1 = pts[2 * p + 2], y1 = pts[2 * p + 3];
      const qx = Math.max(at(rQx, x0, y0), R_Q0 * ik);
      const width = Math.max(8, 32 * Math.sqrt(qx)) * Math.min(1, 0.45 + 0.14 * p);  // narrower at the source
      const hw = Math.min(1.2, 0.5 * width * k / REF_CELL);
      const sx = x1 - x0, sy = y1 - y0, len = Math.sqrt(sx * sx + sy * sy);
      if (len < 1e-6) continue;
      const ux = sx / len, uy = sy / len, reach = hw + 1;
      const tx0 = Math.max(0, Math.floor((Math.min(x0, x1) - reach) * 2)), tx1 = Math.min(F - 1, Math.ceil((Math.max(x0, x1) + reach) * 2));
      const ty0 = Math.max(0, Math.floor((Math.min(y0, y1) - reach) * 2)), ty1 = Math.min(F - 1, Math.ceil((Math.max(y0, y1) + reach) * 2));
      for (let ty = ty0; ty <= ty1; ty++) {
        for (let tx = tx0; tx <= tx1; tx++) {
          const gx = tx * 0.5 - x0, gy = ty * 0.5 - y0;
          const along = gx * ux + gy * uy, side = gx * -uy + gy * ux;
          const dist = along < 0 ? Math.sqrt(gx * gx + gy * gy) : along > len ? Math.sqrt((gx - sx) ** 2 + (gy - sy) ** 2) : Math.abs(side);
          if (dist > reach) continue;
          const ti = (ty * F + tx) * 2;
          if (dist < Math.abs(L[ti])) { L[ti] = side < 0 ? -dist : dist; L[ti + 1] = hw; }
          if (dist < hw) rCell[Math.min(N - 1, (ty + 1) >> 1) * N + Math.min(N - 1, (tx + 1) >> 1)] = 1;
        }
      }
    }
  }
  b.line.set(L);
  markRiverCells(b, n, k);
}
// cells under a drawn stream: kept off by houses and roads, and the water level on the ground
function markRiverCells(b, n, k) {
  for (let i = 0; i < n; i++) {
    if (!rCell[i]) continue;
    if (b.wet[i] < 0.1) b.wet[i] = 0.1;
    if (b.dep[i] < 0.004 * k) b.dep[i] = 0.004 * k;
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
  vis = null; slowQ = null; slowW = null; slowFx = null; slowFy = null; line = null; mark = null; fastQ = null; trace = null;
  return {
    kind: 'js',
    year: () => world.year,
    time: () => world.time,
    grids: () => ({ QY: world.QY, T: world.T, W: world.W, WY: world.WY }),
    step: (dt) => world.step(dt),
    prepare: (b) => prepare(b),
    state: (sel) => ({
      year: world.year, wet: world.clim.wet, warm: world.clim.warm,
      clouds: world.clouds.map((c) => [c.x, c.y, c.r, c.power, c.id, c.kind]),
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
    time: () => M._mg_time(c),
    grids: () => ({ QY: grid(8), T: grid(3), W: grid(5), WY: grid(9) }),
    step: (dt) => M._mg_step(c, dt, 1),
    prepare: (b) => {
      M._mg_prepare(c);
      b.dep.set(disp(0)); b.vis.set(disp(1)); b.spd.set(disp(2)); b.trace.set(disp(3)); b.wet.set(disp(4));
      traceRivers(b, disp(5), disp(6), disp(7), new Uint8Array(M.HEAPU8.buffer, M._mg_sea(c), n), N / 192);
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

// ---- the player's touches, and what came of them ----
// Each touch is remembered, and now and then the land around it is checked: a short note goes to
// the screen when something comes of it (a river moves past a stone, a planted wood closes, a
// spring's water becomes a stream, called rain floods a brook or a village), so a touch whose
// effect takes decades is not forgotten.
let touchLog = [];        // { kind, x, y, t0, before, villages, said, lastCheck }
const KINDS = ['stone', 'rain', 'tree', 'spring'];
const pendingNotes = [];  // [key, years]
function riverCellsNear(QY, x, y, R) {
  const out = [], r = Math.ceil(R);
  for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
    const xx = x + dx, yy = y + dy;
    if (xx < 0 || yy < 0 || xx >= N || yy >= N || dx * dx + dy * dy > R * R) continue;
    if (QY[yy * N + xx] > 0.02) out.push(yy * N + xx);
  }
  return out;
}
function remember(tool, x, y) {
  const kind = KINDS.indexOf(tool);
  if (kind < 0) return;
  const k = N / 192, g = eng.grids();
  const e = { kind, x, y, t0: eng.time(), said: {}, lastCheck: eng.time() };
  if (kind === 0) {
    e.before = riverCellsNear(g.QY, x, y, 6 * k);
    if (e.before.length < 3) { pendingNotes.push(['stoneDry', 0]); e.said.dry = true; }
  }
  if (kind === 2) pendingNotes.push(['treePlanted', 0]);
  e.villages = null; // the villages near it, filled in at the next check
  touchLog.push(e);
}
function followTouches(msg) {
  if (!touchLog.length) { msg.touchLog = []; return; }
  const now = eng.time(), k = N / 192;
  let g = null;
  const grids = () => g || (g = eng.grids());
  const alive = (msg.villages || []).filter((v) => !v[4]);
  for (const e of touchLog) {
    const years = (now - e.t0) / YEAR;
    if (!e.villages) e.villages = new Set(alive.filter((v) => Math.hypot(v[1] - e.x, v[2] - e.y) < 12 * k).map((v) => v[0]));
    // rain is checked often while its water runs off; the rest about once a year
    const every = e.kind === 1 && years < FOCUS_YEARS ? 0.05 : 1;
    if (now - e.lastCheck < every * YEAR) continue;
    e.lastCheck = now;
    const { QY, T, W, WY } = grids();
    if (e.kind === 0 && !e.said.dry && !e.said.moved && years >= 3) {
      const nowCells = new Set(riverCellsNear(QY, e.x, e.y, 6 * k));
      const lost = e.before.filter((i) => !nowCells.has(i)).length / e.before.length;
      const was = new Set(e.before);
      let gained = 0;
      for (const i of nowCells) if (!was.has(i)) gained++;
      if (lost > 0.5 && gained >= 3) { pendingNotes.push(['stoneMoved', Math.round(years)]); e.said.moved = true; }
    } else if (e.kind === 2 && !e.said.grown) {
      let sum = 0, cnt = 0;
      const R = 3 * k, r = Math.ceil(R);
      for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
        if (dx * dx + dy * dy > R * R) continue;
        const xx = e.x + dx, yy = e.y + dy;
        if (xx < 0 || yy < 0 || xx >= N || yy >= N) continue;
        sum += T[yy * N + xx]; cnt++;
      }
      if (cnt && sum / cnt > 0.6) { pendingNotes.push(['treeGrown', Math.round(years)]); e.said.grown = true; }
    } else if (e.kind === 3) {
      if (!e.said.river && years >= 0.3 && riverCellsNear(QY, e.x, e.y, 2.5 * k).length >= 2) {
        pendingNotes.push(['springRiver', Math.round(years)]); e.said.river = true;
      }
      if (!e.said.village) {
        const v = alive.find((u) => !e.villages.has(u[0]) && Math.hypot(u[1] - e.x, u[2] - e.y) < 12 * k);
        if (v) { pendingNotes.push(['springVillage', Math.round(years)]); e.said.village = true; }
      }
    } else if (e.kind === 1 && years < FOCUS_YEARS + 0.1) {
      const R = 18 * k, r = Math.ceil(R);
      let flooded = 0;
      for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
        const xx = e.x + dx, yy = e.y + dy;
        if (xx < 0 || yy < 0 || xx >= N || yy >= N || dx * dx + dy * dy > R * R) continue;
        const i = yy * N + xx;
        if (W[i] > 0.015 * k && WY[i] < 0.005) flooded++;
      }
      if (!e.said.flood && flooded >= 15 * k * k) {
        e.said.flood = true;
        const hit = alive.some((v) => { const i = v[2] * N + v[1]; return Math.hypot(v[1] - e.x, v[2] - e.y) < R && W[i] > 0.015 * k; });
        pendingNotes.push([hit ? 'rainVillage' : 'rainFlood', 0]);
      }
      if (!e.said.flood && !e.said.quiet && years >= FOCUS_YEARS) { pendingNotes.push(['rainQuiet', 0]); e.said.quiet = true; }
    }
  }
  // a touch is followed for 60 years
  touchLog = touchLog.filter((e) => now - e.t0 < 60 * YEAR);
  msg.touchLog = touchLog.map((e) => [e.kind, e.x, e.y, (now - e.t0) / YEAR]);
  if (pendingNotes.length) msg.notes = pendingNotes.splice(0);
}

function snapshot() {
  const b = buffers();
  eng.prepare(b);
  const msg = { type: 'snap', b, ...eng.state(selected) };
  followTouches(msg);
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
  touchLog = []; pendingNotes.length = 0; rTick = 0;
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
    else if (r === 0) { lastTerrainSent = -1e9; remember(m.tool, m.x, m.y); } // show a new stone at once
  }
  else if (m.type === 'select') selected = m.id || 0;
  else if (m.type === 'demo') eng.demo(m.count);
};
let queued = [];
