// Terrain and water on a square grid. No DOM, so it runs in the browser and in Node.
//
// Heights are in cell units: one cell is 1 wide, a peak is about HEIGHT tall.
// Water uses the "virtual pipes" shallow-water model (Mei, Decaudin, Hu 2007):
// every cell keeps four outflow pipes, the pressure in a pipe grows with the
// difference in water surface height, and a cell never sends out more than it holds.
// That is enough for water to run down valleys, fill hollows into lakes and spill over.

export const HEIGHT = 42;
const G = 9.81;

export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeNoise(rand) {
  const p = new Uint8Array(256);
  for (let i = 0; i < 256; i++) p[i] = i;
  for (let i = 255; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const t = p[i]; p[i] = p[j]; p[j] = t;
  }
  const gx = new Float32Array(256), gy = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const a = rand() * Math.PI * 2;
    gx[i] = Math.cos(a); gy[i] = Math.sin(a);
  }
  const fade = (t) => t * t * t * (t * (t * 6 - 15) + 10);
  const dot = (X, Y, dx, dy) => { const h = p[(p[X] + Y) & 255]; return gx[h] * dx + gy[h] * dy; };
  return (x, y) => {
    const xi = Math.floor(x), yi = Math.floor(y);
    const xf = x - xi, yf = y - yi;
    const X = xi & 255, Y = yi & 255, X1 = (X + 1) & 255, Y1 = (Y + 1) & 255;
    const u = fade(xf), v = fade(yf);
    const a = dot(X, Y, xf, yf), b = dot(X1, Y, xf - 1, yf);
    const c = dot(X, Y1, xf, yf - 1), d = dot(X1, Y1, xf - 1, yf - 1);
    const ab = a + (b - a) * u, cd = c + (d - c) * u;
    return ab + (cd - ab) * v; // roughly -0.7..0.7
  };
}

const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// A mountain range: a bent spine across the map, ridged noise along it, low land at the edges.
// Then raindrops carve it, so valleys join into branching drainage before any water is placed.
export function makeTerrain(N, seed, drops = Math.round(N * N * 1.6)) {
  const rand = rng(seed);
  const ridge = makeNoise(rand), warp = makeNoise(rand), base = makeNoise(rand);
  const ang = rand() * Math.PI;
  const ca = Math.cos(ang), sa = Math.sin(ang);
  const H = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const u = x / (N - 1), v = y / (N - 1);
      const wx = u * 3 + 0.5 * warp(u * 2, v * 2), wy = v * 3 + 0.5 * warp(u * 2 + 5.2, v * 2 + 1.3);
      let r = 0, amp = 0.5, f = 1, w = 1;
      for (let o = 0; o < 6; o++) {
        let s = 1 - Math.abs(ridge(wx * f, wy * f) * 1.5);
        s = s * s * w;
        w = Math.min(1, Math.max(0, s * 1.3));
        r += s * amp; amp *= 0.5; f *= 2.03;
      }
      let b = 0; amp = 0.5; f = 1;
      for (let o = 0; o < 4; o++) { b += base(u * 2.5 * f + 9, v * 2.5 * f + 9) * amp; amp *= 0.5; f *= 2; }
      const along = (u - 0.5) * ca + (v - 0.5) * sa;
      const across = -(u - 0.5) * sa + (v - 0.5) * ca + 0.18 * warp(along * 2.2 + 3, 0.7);
      const range = 1 - smooth(0.0, 0.42, Math.abs(across));
      const edge = smooth(0.0, 0.16, Math.min(u, v, 1 - u, 1 - v));
      H[y * N + x] = (range * (0.3 + 0.75 * r) + 0.18 * (b + 0.5)) * (0.15 + 0.85 * edge);
    }
  }
  normalize(H);
  blur(H, N);
  carve(H, N, rand, drops);
  normalize(H);
  for (let i = 0; i < H.length; i++) H[i] *= HEIGHT;
  return H;
}

// One 3x3 average: takes the saw-tooth edge off the ridged noise before rain carves it.
function blur(H, N) {
  const T = H.slice();
  for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
    let s = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) s += T[(y + dy) * N + x + dx];
    H[y * N + x] = s / 9;
  }
}

function normalize(H) {
  let lo = Infinity, hi = -Infinity;
  for (const h of H) { if (h < lo) lo = h; if (h > hi) hi = h; }
  for (let i = 0; i < H.length; i++) H[i] = (H[i] - lo) / (hi - lo);
}

// Droplet erosion: each drop rolls downhill, picks up soil while it speeds up and drops it
// when it slows. Thousands of them cut the branching valleys that real rain leaves behind.
function carve(H, N, rand, drops) {
  const R = 2, brush = [];
  let wsum = 0;
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
    const w = R - Math.hypot(dx, dy);
    if (w > 0) { brush.push(dx, dy, w); wsum += w; }
  }
  for (let k = 2; k < brush.length; k += 3) brush[k] /= wsum;
  const inertia = 0.05, capacity = 4, minSlope = 0.01, erode = 0.3, deposit = 0.3, evap = 0.02, grav = 4;
  let h = 0, gx = 0, gy = 0;
  const sample = (x, y) => {
    const i = x | 0, j = y | 0, u = x - i, v = y - j, k = j * N + i;
    const a = H[k], b = H[k + 1], c = H[k + N], d = H[k + N + 1];
    h = a * (1 - u) * (1 - v) + b * u * (1 - v) + c * (1 - u) * v + d * u * v;
    gx = (b - a) * (1 - v) + (d - c) * v;
    gy = (c - a) * (1 - u) + (d - b) * u;
  };
  for (let n = 0; n < drops; n++) {
    let x = 2 + rand() * (N - 5), y = 2 + rand() * (N - 5);
    let dx = 0, dy = 0, speed = 1, water = 1, sed = 0;
    for (let step = 0; step < 80; step++) {
      sample(x, y);
      const h0 = h;
      dx = dx * inertia - gx * (1 - inertia);
      dy = dy * inertia - gy * (1 - inertia);
      const len = Math.hypot(dx, dy);
      if (len < 1e-9) break;
      dx /= len; dy /= len;
      const nx = x + dx, ny = y + dy;
      if (nx < 2 || ny < 2 || nx > N - 3 || ny > N - 3) break;
      sample(nx, ny);
      const dh = h - h0;
      const cap = Math.max(-dh, minSlope) * speed * water * capacity;
      const i = x | 0, j = y | 0, u = x - i, v = y - j, k = j * N + i;
      if (sed > cap || dh > 0) {
        const amt = dh > 0 ? Math.min(dh, sed) : (sed - cap) * deposit;
        sed -= amt;
        H[k] += amt * (1 - u) * (1 - v); H[k + 1] += amt * u * (1 - v);
        H[k + N] += amt * (1 - u) * v; H[k + N + 1] += amt * u * v;
      } else {
        const amt = Math.min((cap - sed) * erode, -dh);
        for (let b = 0; b < brush.length; b += 3) {
          const bi = i + brush[b], bj = j + brush[b + 1];
          if (bi < 0 || bj < 0 || bi >= N || bj >= N) continue;
          const take = Math.min(H[bj * N + bi], amt * brush[b + 2]);
          H[bj * N + bi] -= take; sed += take;
        }
      }
      speed = Math.sqrt(Math.max(0, speed * speed - dh * grav));
      water *= 1 - evap;
      x = nx; y = ny;
    }
  }
}

export class World {
  constructor(N, seed) {
    this.N = N;
    this.seed = seed;
    this.H = makeTerrain(N, seed);
    const n = N * N;
    this.W = new Float32Array(n);   // water depth
    this.S = new Float32Array(n);   // sediment carried by the water
    this.S2 = new Float32Array(n);
    this.fL = new Float32Array(n); this.fR = new Float32Array(n);
    this.fT = new Float32Array(n); this.fB = new Float32Array(n);
    this.U = new Float32Array(n); this.V = new Float32Array(n); // velocity, cells per second
    this.springs = [];
    this.rain = false;
    this.erosion = true;
    this.terrainDirty = false;
    this.rand = rng(seed ^ 0x9e3779b9);
    // Tuning. Friction keeps rivers from speeding up forever on long slopes.
    this.friction = 0.6;      // per second, fraction of pipe flux lost
    this.evaporation = 0.004; // per second, fraction of depth
    this.springRate = 9;      // water volume per second per spring
    this.rainRate = 0.004;    // depth per second over the whole map
    this.Kc = 0.06; this.Ks = 0.3; this.Kd = 0.4; // capacity, erosion, deposition
  }

  reset() {
    for (const a of [this.W, this.S, this.fL, this.fR, this.fT, this.fB, this.U, this.V]) a.fill(0);
  }

  addSpring(x, y) { this.springs.push({ x, y }); }

  step(dt) {
    const { N, H, W, fL, fR, fT, fB, U, V } = this;
    // 1. Sources: springs pour into a small disc, rain falls everywhere.
    for (const s of this.springs) {
      const amt = this.springRate * dt;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const x = s.x + dx, y = s.y + dy;
        if (x < 1 || y < 1 || x > N - 2 || y > N - 2) continue;
        W[y * N + x] += amt * (dx === 0 && dy === 0 ? 0.2 : 0.1);
      }
    }
    if (this.rain) {
      const amt = this.rainRate * dt;
      for (let i = 0; i < W.length; i++) W[i] += amt;
    }
    // 2. Pipe fluxes from the difference in water surface height.
    const c = dt * G, keep = Math.max(0, 1 - this.friction * dt);
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x, h = H[i] + W[i];
        let l = fL[i] * keep + c * (h - H[i - 1] - W[i - 1]); if (l < 0) l = 0;
        let r = fR[i] * keep + c * (h - H[i + 1] - W[i + 1]); if (r < 0) r = 0;
        let t = fT[i] * keep + c * (h - H[i - N] - W[i - N]); if (t < 0) t = 0;
        let b = fB[i] * keep + c * (h - H[i + N] - W[i + N]); if (b < 0) b = 0;
        const sum = (l + r + t + b) * dt;
        if (sum > W[i] && sum > 0) { const k = W[i] / sum; l *= k; r *= k; t *= k; b *= k; }
        fL[i] = l; fR[i] = r; fT[i] = t; fB[i] = b;
      }
    }
    // 3. Move the water and work out the velocity it carried.
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        const inflow = fR[i - 1] + fL[i + 1] + fB[i - N] + fT[i + N];
        const outflow = fL[i] + fR[i] + fT[i] + fB[i];
        const w0 = W[i];
        const w1 = Math.max(0, w0 + dt * (inflow - outflow));
        W[i] = w1;
        const d = Math.max(0.05, (w0 + w1) * 0.5);
        let u = (fR[i - 1] - fL[i] + fR[i] - fL[i + 1]) * 0.5 / d;
        let v = (fB[i - N] - fT[i] + fB[i] - fT[i + N]) * 0.5 / d;
        const sp = Math.hypot(u, v);
        if (sp > 20) { u *= 20 / sp; v *= 20 / sp; }
        U[i] = u; V[i] = v;
      }
    }
    // The border is the sea: whatever reaches it leaves the map.
    for (let k = 0; k < N; k++) {
      W[k] = 0; W[(N - 1) * N + k] = 0; W[k * N] = 0; W[k * N + N - 1] = 0;
    }
    // 4. Running water digs where it is fast and steep, and drops soil where it slows down.
    if (this.erosion) this.erode(dt);
    // 5. A little evaporation so standing water does not grow forever under rain.
    const ev = 1 - this.evaporation * dt;
    for (let i = 0; i < W.length; i++) W[i] *= ev;
  }

  erode(dt) {
    const { N, H, W, S, S2, U, V, Kc, Ks, Kd } = this;
    const maxCut = 0.6 * dt;
    let changed = false;
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        const w = W[i];
        if (w < 0.01 && S[i] < 1e-4) continue;
        const gx = (H[i + 1] - H[i - 1]) * 0.5, gy = (H[i + N] - H[i - N]) * 0.5;
        const g2 = gx * gx + gy * gy;
        const sin = Math.sqrt(g2 / (1 + g2));
        const depthFactor = Math.min(1, w / 0.6);
        const cap = Kc * Math.max(sin, 0.03) * Math.hypot(U[i], V[i]) * depthFactor;
        if (cap > S[i]) {
          const cut = Math.min(Ks * (cap - S[i]) * dt, maxCut);
          H[i] -= cut; S[i] += cut;
        } else {
          const drop = Kd * (S[i] - cap) * dt;
          H[i] += drop; S[i] -= drop;
        }
        changed = true;
      }
    }
    // Sediment rides along with the water (look back along the velocity and copy what is there).
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        let px = x - U[i] * dt, py = y - V[i] * dt;
        px = Math.min(N - 1.001, Math.max(0, px)); py = Math.min(N - 1.001, Math.max(0, py));
        const ix = px | 0, iy = py | 0, fx = px - ix, fy = py - iy, k = iy * N + ix;
        S2[i] = S[k] * (1 - fx) * (1 - fy) + S[k + 1] * fx * (1 - fy) + S[k + N] * (1 - fx) * fy + S[k + N + 1] * fx * fy;
      }
    }
    S.set(S2);
    if (changed) this.terrainDirty = true;
  }

  // Simple numbers to check that the model behaves (no NaN, water reaches the sea, etc.).
  stats() {
    let vol = 0, wet = 0, maxW = 0, maxV = 0, bad = 0;
    for (let i = 0; i < this.W.length; i++) {
      const w = this.W[i];
      if (!Number.isFinite(w) || !Number.isFinite(this.H[i])) bad++;
      vol += w; if (w > 0.05) wet++; if (w > maxW) maxW = w;
      const sp = Math.hypot(this.U[i], this.V[i]); if (w > 0.05 && sp > maxV) maxV = sp;
    }
    return { vol: +vol.toFixed(1), wet, maxW: +maxW.toFixed(2), maxV: +maxV.toFixed(2), bad };
  }

  // Spring spots for demos: high cells, spread apart.
  pickHighSpots(count) {
    const { N, H } = this;
    const spots = [];
    for (let tries = 0; tries < 4000 && spots.length < count; tries++) {
      const x = 8 + Math.floor(this.rand() * (N - 16)), y = 8 + Math.floor(this.rand() * (N - 16));
      if (H[y * N + x] < HEIGHT * 0.6) continue;
      if (spots.some((s) => Math.hypot(s.x - x, s.y - y) < N * 0.2)) continue;
      spots.push({ x, y });
    }
    return spots;
  }
}
