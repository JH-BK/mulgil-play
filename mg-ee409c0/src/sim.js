import { Villages } from './villages.js';

// Terrain and water on a square grid. No DOM, so it runs in the browser and in Node.
//
// Heights are in cell units: one cell is 1 wide, a peak is about HEIGHT tall on the reference
// 192-cell grid. Smaller grids (phones) scale heights down with the grid, so every slope, and so
// every rule that depends on slope, stays the same; the map just has fewer, larger cells.
// Water uses the "virtual pipes" shallow-water model (Mei, Decaudin, Hu 2007):
// every cell keeps four outflow pipes, the pressure in a pipe grows with the
// difference in water surface height, and a cell never sends out more than it holds.
// That is enough for water to run down valleys, fill hollows into lakes and spill over.

export const HEIGHT = 42;
export const REF_N = 192;
export const peakHeight = (N) => HEIGHT * N / REF_N;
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
  const top = peakHeight(N);
  for (let i = 0; i < H.length; i++) H[i] *= top;
  fillPits(H, N, 0.01);
  return H;
}

// Priority flood: walk inward from the sea edge, always from the lowest cell reached so far.
// A cell lower than the one it was reached from is raised to just above it, so every hollow
// fills up to its spill point and all water has a downhill path to the sea.
function fillPits(H, N, eps) {
  const done = new Uint8Array(N * N);
  const hv = [], hi = [];
  const push = (h, i) => {
    let k = hv.length;
    hv.push(h); hi.push(i);
    while (k > 0) {
      const p = (k - 1) >> 1;
      if (hv[p] <= h) break;
      hv[k] = hv[p]; hi[k] = hi[p]; k = p;
    }
    hv[k] = h; hi[k] = i;
  };
  const pop = () => {
    const i = hi[0], h = hv[0];
    const lh = hv.pop(), li = hi.pop();
    if (hv.length) {
      let k = 0;
      for (;;) {
        const a = 2 * k + 1, b = a + 1;
        let m = k, mh = lh;
        if (a < hv.length && hv[a] < mh) { m = a; mh = hv[a]; }
        if (b < hv.length && hv[b] < mh) { m = b; mh = hv[b]; }
        if (m === k) break;
        hv[k] = hv[m]; hi[k] = hi[m]; k = m;
      }
      hv[k] = lh; hi[k] = li;
    }
    return [h, i];
  };
  for (let k = 0; k < N; k++) for (const i of [k, (N - 1) * N + k, k * N, k * N + N - 1]) {
    if (!done[i]) { done[i] = 1; push(H[i], i); }
  }
  while (hv.length) {
    const [h, i] = pop();
    const x = i % N, y = (i / N) | 0;
    for (const j of [x > 0 ? i - 1 : -1, x < N - 1 ? i + 1 : -1, y > 0 ? i - N : -1, y < N - 1 ? i + N : -1]) {
      if (j < 0 || done[j]) continue;
      done[j] = 1;
      if (H[j] < h + eps) H[j] = h + eps;
      push(H[j], j);
    }
  }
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
    const w = R - Math.sqrt((dx) ** 2 + (dy) ** 2);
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
      const len = Math.sqrt((dx) ** 2 + (dy) ** 2);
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

// One year of the climate cycle, in simulated seconds.
export const YEAR = 30;
// No seasons: at a year every few seconds they only flickered. Instead the climate drifts over
// decades and centuries: wetter and drier spells, warmer and colder ones (see World.climateNow).
export const TOUCH_MAX = 3;      // light touches the player can hold
export const TOUCH_YEARS = 10;   // years for one touch to come back

export class World {
  constructor(N, seed) {
    this.N = N;
    this.seed = seed;
    const n = N * N;
    this.H = makeTerrain(N, seed);  // ground height = bedrock + soil
    this.top = peakHeight(N);       // highest ground at the start
    this.k = N / REF_N;             // map size relative to the reference grid
    this.D = new Float32Array(n);   // soil thickness on top of the bedrock
    this.F = new Float32Array(n);   // fresh silt left by floods (fertile ground, fades over years)
    this.T = new Float32Array(n);   // forest (trees) cover, 0 (open ground) to 1 (closed forest)
    this.works = new Float32Array(n); // built by villages: 1 earth levee, 2 stone dam (for drawing)
    this.dams = [];                   // { cells, orig, crest, x, y, by, built, broken }
    this.TK = new Float32Array(n);  // how much forest each cell could hold (scratch)
    this.W = new Float32Array(n);   // water depth
    this.GW = new Float32Array(n);  // water soaked into the soil (groundwater; wells will draw on it)
    this.S = new Float32Array(n);   // sediment carried by the water
    this.S2 = new Float32Array(n);
    this.fL = new Float32Array(n); this.fR = new Float32Array(n);
    this.fT = new Float32Array(n); this.fB = new Float32Array(n);
    // and the four diagonal pipes: to the upper left, upper right, lower left, lower right
    this.fTL = new Float32Array(n); this.fTR = new Float32Array(n);
    this.fBL = new Float32Array(n); this.fBR = new Float32Array(n);
    this.U = new Float32Array(n); this.V = new Float32Array(n); // velocity, cells per second
    this.dH = new Float32Array(n);  // scratch for soil slides and groundwater flow
    // Long-term records the villages read (see records()).
    this.QY = new Float32Array(n);  // flow averaged over about three years
    this.WY = new Float32Array(n);  // depth averaged over about a year
    this.FY = new Float32Array(n);  // share of time under deep water, over about five years
    this.YEAR = YEAR;
    this.springs = [];
    this.stones = [];               // { x, y, year } boulders the player has placed
    this.touches = TOUCH_MAX;       // light touches left; one comes back every TOUCH_YEARS
    this.clouds = [];               // { x, y, r, power, speed, drift, id, kind: 0 ordinary, 1 great storm, 2 called }
    this.cloudId = 0;
    this.rains = [];                // { x, y, time } rain the player has called
    this.erosion = true;
    this.terrainDirty = false;
    this.time = 0;
    this.steps = 0;
    this.rand = rng(seed ^ 0x9e3779b9);
    // Prevailing wind: clouds come from one side of the map.
    const wa = this.rand() * Math.PI * 2;
    this.wind = { x: Math.cos(wa), y: Math.sin(wa) };
    // Soil is thick on gentle ground and thin on steep ground; bare rock on the sharpest ridges.
    // Real depths: a metre or so on hillsides, up to about 9 m of valley fill (one cell is ~36 m).
    const H = this.H;
    for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
      const i = y * N + x;
      const s = Math.sqrt((H[i + 1] - H[i - 1]) ** 2 + (H[i + N] - H[i - N]) ** 2) * 0.5;
      this.D[i] = Math.max(0.02, Math.min(0.25, 0.27 - s * 0.4)) * this.k;
    }
    // Before anyone arrives the land is forest wherever forest can grow.
    this.forestRoom();
    this.T.set(this.TK);
    // Sea: the lowest ~7% of the land lies under it, filled from the map edge inward.
    this.sea = new Uint8Array(N * N);
    const sorted = Float32Array.from(this.H).sort();
    this.seaLevel = sorted[Math.floor(sorted.length * 0.07)];
    this.findSea();
    for (let i = 0; i < N * N; i++) if (this.sea[i]) this.W[i] = this.seaLevel - this.H[i];
    // Tuning.
    this.friction = 0.6;      // per second, fraction of pipe flux lost (keeps rivers from speeding up forever)
    this.shallowDrag = 0;     // extra friction for thin water (per second, divided by depth + 0.05)
    this.evaporation = 0.01;  // per second, fraction of depth
    // water volume per second per spring: about as much as the biggest river on the map (it was
    // six times that, which spread into a wide braided sheet down the valley)
    this.springRate = 1.5;
    // Scale: the highest peak (42 cells) is taken as about 1,500 m, so one cell is about 36 m and
    // one year is 30 simulated seconds. Rain then comes to about 1.3 m a year and a big river runs
    // 1-6 m deep, close to Korea. Erosion is set to real rates for a few centuries: a river bed
    // sinks well under 10 m per 100 years, while banks on the outside of bends wear back a few
    // metres a year, so rivers wander sideways across their valleys instead of cutting canyons.
    this.Kc = 0.06; this.Ks = 0.0056; this.Kd = 0.4; // sediment capacity, bed erosion, deposition
    this.rockHardness = 0.12; // bedrock wears this much as fast as soil
    this.morph = 1;           // ground change per unit of sediment moved (kept for tuning)
    this.bankRate = 0.012;    // outer-bank wear per second, per unit of speed x bend x depth
                              // (~1 m a year on active bends, up to ~9 m in 10 years; seed 7)
    this.floodSilt = 0.002;   // ground raised per second per unit of flood depth on dry land (cm per flood)
    this.floodFertile = 0.8;  // fertility added per second per unit of flood depth on dry land
    this.talusDry = 1.3;      // steepest stable soil slope on dry ground (height per cell)
    this.creep = 0;            // share of a height difference that dry soil creeps per slide pass
    this.talusWet = 0.55;     // ...and under water, where banks give way much sooner
    this.weathering = 0.0005; // soil made from bedrock per year where the rock is bare (~2 cm)
    this.cloudRate = 0.00135;   // rain depth per second under the middle of a cloud
    this.villages = new Villages(this);
    this.climatePhase = [0, 1, 2, 3].map(() => this.rand() * Math.PI * 2);
    this.stormYear = -1;      // the year yearWet was drawn for
    this.yearWet = 1;         // this year's rain relative to the climate of the time (dry and wet years)
    this.clim = this.climateNow();
    this.gwFlow = 0.4;        // how easily groundwater moves through soil (per second per unit of slope)
    this.infiltration = 0;    // standing water no longer soaks in; rain is split as it lands
    this.gwUse = 0.5;         // share of groundwater used by plants per year
    this.gwRelease = 1.0;     // share of groundwater seeping out to the surface per year
  }

  get year() { return Math.floor(this.time / YEAR) + 1; }

  // Slow climate swings made of a few long waves with random phases for each map:
  //   wet:  rain relative to normal, about 0.75-1.25, with spells lasting decades (waves of ~70
  //         and ~190 years); real wet and dry spells differ by tens of percent, not by half
  //   warm: -1 (cold) .. 1 (warm), waves of ~120 and ~300 years; moves the snowline and treeline
  //         and how fast water evaporates
  climateNow() {
    const y = this.time / YEAR, P = this.climatePhase;
    const wet = 1 + 0.15 * Math.sin(2 * Math.PI * y / 70 + P[0]) + 0.09 * Math.sin(2 * Math.PI * y / 190 + P[1]);
    const warm = 0.65 * Math.sin(2 * Math.PI * y / 120 + P[2]) + 0.35 * Math.sin(2 * Math.PI * y / 300 + P[3]);
    return { wet, warm };
  }
  // rain systems per second relative to the old yearly average, so total rain stays about the same
  get wetness() { return 0.9 * this.clim.wet * this.yearWet; } // ~1.5 m of rain a year at normal (seed 7, 12-year mean)

  reset() {
    for (const a of [this.W, this.S, this.fL, this.fR, this.fT, this.fB, this.fTL, this.fTR, this.fBL, this.fBR, this.U, this.V]) a.fill(0);
  }

  addSpring(x, y) { this.springs.push({ x, y }); }

  // ---- light touches: small acts whose effect the landscape grows over years ----
  // Each costs one touch; touches come back one every TOUCH_YEARS, up to TOUCH_MAX.
  spendTouch() {
    if (this.touches < 1) return false;
    this.touches -= 1;
    return true;
  }

  // A boulder about 4 m high (0.12 cells at the reference scale) over a few metres around.
  // In a stream bed a few metres deep it is enough to turn the flow; over the years the water
  // may cut a new way around it, and the river can settle into a different course.
  placeStone(x, y) {
    const { N, H } = this;
    const top = 0.12 * this.k, R = 1.6 * this.k, r = Math.ceil(R);
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx < 1 || yy < 1 || xx > N - 2 || yy > N - 2) continue;
      const d = Math.sqrt(dx * dx + dy * dy) / R;
      if (d >= 1) continue;
      H[yy * N + xx] += top * 0.5 * (1 + Math.cos(Math.PI * d)); // rock: the soil depth stays
    }
    this.stones.push({ x, y, year: this.year });
    this.terrainDirty = true;
  }

  // A heavy rain cloud that stays over a spot for about nine seconds (a week and a half) and then
  // is spent: about 25 cm of rain in the middle. (It used to drift off with the wind, but at this
  // speed of time that carried it across the map before anyone could see it raining.)
  callRain(x, y) {
    this.clouds.push({ x, y, r: 14 * this.k, power: 4, speed: 0, drift: 0, id: ++this.cloudId, kind: 2, life: 9 });
    this.rains.push({ x, y, time: this.time });
  }

  // Clouds blow in from upwind, drift across and rain more over high ground.
  climate(dt) {
    const { N, H, W, wind } = this;
    // Rain systems are wide and keep moving, so over a year every part of the map gets a share
    // (about 1-1.8 m, like Korea), and one passing system leaves tens of centimetres, not metres.
    // Each year draws its own amount of rain (0.8-1.2 times the climate of the time), so dry and
    // wet years follow each other unevenly.
    const yr = Math.floor(this.time / YEAR);
    if (yr !== this.stormYear) { this.stormYear = yr; this.yearWet = 0.8 + 0.4 * this.rand(); }
    if (this.rand() < dt * 0.8 * this.wetness) {
      const side = (this.rand() - 0.5) * N * 1.2;
      const r = (26 + this.rand() * 34) * this.k;
      const back = N * 0.5 + r;
      // About one rain system in 250 (one every ten years or so somewhere on the map) is a great
      // storm, like a typhoon or a monsoon front that stalls: three times as heavy and half as fast,
      // so the ground under it gets about six times the rain of an ordinary system. These make the
      // big floods, unevenly in time, and more often in wet spells.
      const cw = this.clim.wet, great = this.rand() < 0.004 * cw * cw * cw;
      this.clouds.push({
        x: N / 2 - wind.x * back - wind.y * side,
        y: N / 2 - wind.y * back + wind.x * side,
        r,
        power: (0.5 + this.rand()) * (great ? 3 : 1),
        speed: (6 + this.rand() * 6) * this.k * (great ? 0.5 : 1),
        drift: (this.rand() - 0.5) * 0.6,
        id: ++this.cloudId, kind: great ? 1 : 0,
      });
    }
    for (const c of this.clouds) {
      c.x += (wind.x - wind.y * c.drift) * c.speed * dt;
      c.y += (wind.y + wind.x * c.drift) * c.speed * dt;
      const x0 = Math.max(1, Math.floor(c.x - c.r)), x1 = Math.min(N - 2, Math.ceil(c.x + c.r));
      const y0 = Math.max(1, Math.floor(c.y - c.r)), y1 = Math.min(N - 2, Math.ceil(c.y + c.r));
      // rain is laid down every 4th step (4 times as much), which quarters the cost of wide clouds
      if (this.steps % 4) continue;
      const r2 = c.r * c.r, amt = this.cloudRate * c.power * dt * 4 * this.k;
      const { D, GW } = this, k = this.k;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const d2 = (x - c.x) ** 2 + (y - c.y) ** 2;
        if (d2 >= r2) continue;
        const i = y * N + x;
        const rain = amt * (1 - d2 / r2) * (0.7 + 0.6 * H[i] / this.top); // mountains get up to ~2x
        // Most rain soaks in. The wetter the ground already is, the more runs off over the surface
        // (saturation-excess runoff); bare rock sheds most of it.
        // Forest soil takes in more of it (roots, leaf litter), so cleared hillsides flood more.
        const full = Math.min(1, GW[i] / (0.2 * k + 3.5 * D[i]));
        const run = Math.min(1, (0.15 + 0.85 * full * full + (D[i] < 0.03 * k ? 0.5 : 0)) * (1 - 0.35 * this.T[i]));
        W[i] += rain * run;
        GW[i] += rain * (1 - run);
      }
    }
    // A cloud is gone once it has blown past the far side.
    for (const c of this.clouds) if (c.life !== undefined) c.life -= dt;
    this.clouds = this.clouds.filter((c) => (c.life === undefined ? (c.x - N / 2) * wind.x + (c.y - N / 2) * wind.y < N * 0.5 + c.r + 2 : c.life > 0));
  }

  step(dt) {
    const { N, H, W, fL, fR, fT, fB, fTL, fTR, fBL, fBR, U, V } = this;
    this.time += dt;
    if (this.steps % 20 === 0) this.clim = this.climateNow();
    if (this.touches < TOUCH_MAX) this.touches = Math.min(TOUCH_MAX, this.touches + dt / (YEAR * TOUCH_YEARS));
    this.steps++;
    // 1. Sources: clouds and springs.
    this.climate(dt);
    for (const s of this.springs) {
      const amt = this.springRate * this.k * this.k * this.k * dt;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const x = s.x + dx, y = s.y + dy;
        if (x < 1 || y < 1 || x > N - 2 || y > N - 2) continue;
        W[y * N + x] += amt * (dx === 0 && dy === 0 ? 0.2 : 0.1);
      }
    }
    // 2. Pipe fluxes from the difference in water surface height, to all eight neighbours.
    // With pipes to the four side neighbours only, water (and the valleys it cuts) kept to the
    // grid's directions and channels stepped like streets; flow-routing on grids has the same
    // known bias (Tarboton 1997). The side pipes carry 2/3 and the diagonal pipes 1/6 of the
    // single-pipe conductance: the weights of the isotropic nine-point Laplacian, so water runs
    // alike in every direction, and the total flow down a slope stays what it was with four pipes.
    // Friction grows as the water gets shallower (bed drag matters more for a thin sheet),
    // so rain on a hillside creeps down slowly while a deep channel runs fast.
    const ks = this.k, c = dt * G * ks, co = c * (2 / 3), cd = c / 6, f0 = this.friction, fs = this.shallowDrag;
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x, h = H[i] + W[i];
        const keep = Math.max(0, 1 - (f0 + fs / (W[i] + 0.05 * ks)) * dt);
        let l = fL[i] * keep + co * (h - H[i - 1] - W[i - 1]); if (l < 0) l = 0;
        let r = fR[i] * keep + co * (h - H[i + 1] - W[i + 1]); if (r < 0) r = 0;
        let t = fT[i] * keep + co * (h - H[i - N] - W[i - N]); if (t < 0) t = 0;
        let b = fB[i] * keep + co * (h - H[i + N] - W[i + N]); if (b < 0) b = 0;
        let tl = fTL[i] * keep + cd * (h - H[i - N - 1] - W[i - N - 1]); if (tl < 0) tl = 0;
        let tr = fTR[i] * keep + cd * (h - H[i - N + 1] - W[i - N + 1]); if (tr < 0) tr = 0;
        let bl = fBL[i] * keep + cd * (h - H[i + N - 1] - W[i + N - 1]); if (bl < 0) bl = 0;
        let br = fBR[i] * keep + cd * (h - H[i + N + 1] - W[i + N + 1]); if (br < 0) br = 0;
        const sum = (l + r + t + b + tl + tr + bl + br) * dt;
        if (sum > W[i] && sum > 0) { const k = W[i] / sum; l *= k; r *= k; t *= k; b *= k; tl *= k; tr *= k; bl *= k; br *= k; }
        fL[i] = l; fR[i] = r; fT[i] = t; fB[i] = b; fTL[i] = tl; fTR[i] = tr; fBL[i] = bl; fBR[i] = br;
      }
    }
    // 3. Move the water, let it evaporate (faster in warm spells), and work out its velocity.
    // A diagonal pipe moves its water one cell along x and one along y.
    const ev = 1 - this.evaporation * (1 + 0.3 * this.clim.warm) * dt;
    const dmin = 0.05 * ks, vmax = 20 * ks;
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        // what comes in from the left, right, above, below, and the four corners
        const inL = fR[i - 1] + fTR[i + N - 1] + fBR[i - N - 1];  // moving right, from the left column
        const inR = fL[i + 1] + fTL[i + N + 1] + fBL[i - N + 1];  // moving left, from the right column
        const inT = fB[i - N];                                     // moving down, straight from above
        const inB = fT[i + N];                                     // moving up, straight from below
        const outR = fR[i] + fTR[i] + fBR[i], outL = fL[i] + fTL[i] + fBL[i];
        const outB = fB[i] + fBL[i] + fBR[i], outT = fT[i] + fTL[i] + fTR[i];
        const inflow = inL + inR + inT + inB;
        const outflow = outL + outR + fT[i] + fB[i];
        const w0 = W[i];
        const w1 = Math.max(0, w0 + dt * (inflow - outflow));
        const we = w1 * ev;
        W[i] = we < 1e-6 ? 0 : we;
        const d = Math.max(dmin, (w0 + w1) * 0.5);
        // net movement through the cell: (in from one side - out to it) + (out the other - in from it)
        const downIn = fB[i - N] + fBL[i - N + 1] + fBR[i - N - 1], upIn = fT[i + N] + fTL[i + N + 1] + fTR[i + N - 1];
        let u = (inL - outL + outR - inR) * 0.5 / d;
        let v = (downIn - outT + outB - upIn) * 0.5 / d;
        const sp = Math.sqrt((u) ** 2 + (v) ** 2);
        if (sp > vmax) { u *= vmax / sp; v *= vmax / sp; }
        U[i] = u; V[i] = v;
      }
    }
    // The border is the open sea: its water stands at sea level (where the ground is above sea
    // level there, water simply leaves the map).
    const sl = this.seaLevel;
    for (let k = 0; k < N; k++) for (const i of [k, (N - 1) * N + k, k * N, k * N + N - 1]) {
      W[i] = Math.max(0, sl - H[i]);
    }
    // 4. Ground: running water digs and drops soil; over-steep soil slides down.
    if (this.erosion) {
      // every 2nd step, twice as far: the cut is capped per second, so this stays stable
      if (this.steps % 2 === 0) this.erode(dt * 2);
      if (this.steps % 8 === 0) this.slide(); // slopes settle slowly: every 8th step is plenty
    }
    if (this.steps % 4 === 2) this.groundwater(dt * 4);
    if (this.steps % 4 === 3) this.records(dt * 4);
    if (this.steps % 10 === 5 && this.dams.length) this.checkDams(dt * 10);
    if (this.erosion && this.steps % 4 === 1) this.banks(dt * 4);
    this.villages.watch();
    this.villages.tick();
    const GW = this.GW;
    if (this.steps % 20 === 0) {
      const years = (20 * dt) / YEAR;
      const slow = this.steps % 200 === 0; // weathering is so slow that every 10 s is plenty
      const fade = 1 - years / 15; // about 15 years to fade
      for (let i = 0; i < this.F.length; i++) this.F[i] *= fade;
      // Weathering turns the top of the bedrock into soil: fast on bare rock, slow under deep soil.
      // The ground height stays the same; only the boundary between rock and soil moves down.
      const D = this.D;
      const k = this.k, wk = 10 * years * this.weathering * k, dk = 0.1 * k;
      if (slow) for (let i = 0; i < D.length; i++) D[i] += wk * Math.exp(-D[i] / dk);
      if (slow) { this.forest(10 * years); this.findSea(); }
      // Groundwater as a slow bucket: plants draw some up and breathe it out (evapotranspiration),
      // and some seeps back out to the surface at a steady rate (baseflow), about 60% of the store
      // a year. Seeped water runs downhill like rain and is what keeps rivers going in dry months.
      const et = years * this.gwUse, out = years * this.gwRelease;
      for (let i = 0; i < GW.length; i++) {
        const g = GW[i];
        if (g <= 0) continue;
        const seep = g * out;
        GW[i] = g - seep - g * et;
        W[i] += seep;
      }
    }
  }

  // Sediment transport (Mei 2007) with two ground layers. Water that can carry more than it holds
  // picks up soil first and wears bedrock only slowly; water that slows down drops soil.
  // The ground changes `morph` times faster than the sediment the water carries, so a few minutes
  // of play cover decades of landscape change (a "morphological factor", as river models use).
  erode(dt) {
    const { N, H, D, F, W, S, S2, U, V, Kc, Ks, Kd, morph } = this;
    const k = this.k, ik = 1 / k, maxCut = 0.6 * dt * k, wmin = 0.01 * k, smin = 1e-4 * k, half = 0.5 * ik;
    let changed = false;
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        const w = W[i];
        if (w < wmin && S[i] < smin) continue;
        const gx = (H[i + 1] - H[i - 1]) * 0.5, gy = (H[i + N] - H[i - N]) * 0.5;
        const g2 = gx * gx + gy * gy;
        const sin = Math.sqrt(g2 / (1 + g2));
        // Carrying power grows with depth, so a thin sheet of rain barely scratches a hillside
        // while a river channel keeps digging (closer to stream power than a speed-only rule).
        const depthFactor = Math.min(1, w * half);
        const cap = Kc * Math.max(sin, 0.03) * Math.sqrt((U[i]) ** 2 + (V[i]) ** 2) * depthFactor;
        if (cap > S[i]) {
          // roots hold the soil: a forested slope loses far less to running water
          const want = Math.min(Ks * (cap - S[i]) * dt * (1 - 0.7 * this.T[i]), maxCut);
          // Soil goes first; once it is gone the water wears the bedrock, much more slowly.
          const soil = Math.min(want, D[i] / morph);
          const rock = (want - soil) * this.rockHardness;
          const cut = soil + rock;
          D[i] -= soil * morph;
          H[i] -= cut * morph;
          S[i] += cut;
          if (F[i] > 0) F[i] = Math.max(0, F[i] - soil * morph * ik);
        } else {
          const drop = Kd * (S[i] - cap) * dt;
          D[i] += drop * morph; H[i] += drop * morph; S[i] -= drop;
          F[i] += drop * morph * ik;
        }
        changed = true;
      }
    }
    // Sediment rides along with the water (look back along the velocity and copy what is there);
    // the look-back is stable at any step, so the doubled step of erode() is fine.
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        if (U[i] === 0 && V[i] === 0) { S2[i] = S[i]; continue; } // still water carries nothing anywhere
        let px = x - U[i] * dt, py = y - V[i] * dt;
        px = Math.min(N - 1.001, Math.max(0, px)); py = Math.min(N - 1.001, Math.max(0, py));
        const ix = px | 0, iy = py | 0, fx = px - ix, fy = py - iy, j = iy * N + ix;
        S2[i] = S[j] * (1 - fx) * (1 - fy) + S[j + 1] * fx * (1 - fy) + S[j + N] * (1 - fx) * fy + S[j + N + 1] * fx * fy;
      }
    }
    S.set(S2);
    if (changed) this.terrainDirty = true;
  }

  // Cells under sea level that the sea reaches from the edge (flood fill). Recomputed now and
  // then, since a delta can build land up out of the sea.
  findSea() {
    const { N, H, sea } = this, sl = this.seaLevel;
    sea.fill(0);
    const q = [];
    for (let k = 0; k < N; k++) for (const i of [k, (N - 1) * N + k, k * N, k * N + N - 1]) {
      if (H[i] < sl && !sea[i]) { sea[i] = 1; q.push(i); }
    }
    for (let h = 0; h < q.length; h++) {
      const i = q[h], x = i % N;
      for (const j of [x > 0 ? i - 1 : -1, x < N - 1 ? i + 1 : -1, i - N, i + N]) {
        if (j < 0 || j >= N * N || sea[j] || H[j] >= sl) continue;
        sea[j] = 1; q.push(j);
      }
    }
  }

  // ---- works built by villages ----
  // An earth levee along a bank: the cells rise about 4 m (as soil, so a river can wear it away).
  raiseLevee(cells) {
    const h = 0.11 * this.k;
    for (const i of cells) { this.H[i] += h; this.D[i] += h; this.works[i] = 1; }
    this.terrainDirty = true;
  }

  // A weir across a stream at (x, y), square to the flow, about 6 m above the stream bed and
  // reaching out until it meets ground as high as its crest. Returns the dam, or null.
  buildDam(x, y, by) {
    const { N, H, U, V } = this;
    const i0 = y * N + x;
    let fx = U[i0], fy = V[i0];
    const fl = Math.hypot(fx, fy);
    if (fl < 1e-3) {                       // no flow right now: use the downhill direction
      fx = H[i0 - 1] - H[i0 + 1]; fy = H[i0 - N] - H[i0 + N];
    }
    const l = Math.hypot(fx, fy) || 1;
    const ax = -fy / l, ay = fx / l;        // across the flow
    const crest = H[i0] + 0.17 * this.k;
    const cells = [i0];
    for (const side of [-1, 1]) {
      for (let t = 1; t <= 6 * Math.max(1, this.k); t++) {
        const cx = Math.round(x + ax * t * side), cy = Math.round(y + ay * t * side);
        if (cx < 1 || cy < 1 || cx > N - 2 || cy > N - 2) return null;
        const i = cy * N + cx;
        if (H[i] >= crest) break;          // reached the valley side
        if (!cells.includes(i)) cells.push(i);
        if (t === Math.round(6 * Math.max(1, this.k))) return null; // valley too wide for a weir
      }
    }
    const dam = { cells, orig: cells.map((i) => H[i]), crest, x, y, by, built: this.time / YEAR, broken: 0 };
    for (const i of cells) { H[i] = crest; this.works[i] = 2; }
    this.dams.push(dam);
    this.terrainDirty = true;
    return dam;
  }

  // A dam that the water flows over may give way; then the lake behind it rushes out.
  checkDams(dt) {
    const { H, W } = this;
    for (const d of this.dams) {
      if (d.broken) continue;
      let over = 0;
      for (const i of d.cells) over = Math.max(over, H[i] + W[i] - d.crest);
      if (over > 0.03 * this.k && this.rand() < dt * 0.15) {
        d.cells.forEach((i, j) => { H[i] = d.orig[j]; this.works[i] = 0; });
        d.broken = this.time / YEAR;
        this.terrainDirty = true;
        this.villages.damBroke(d);
      }
    }
  }

  // ---- forest ----
  // How much forest each cell could hold: none above the treeline, on cliffs, on bare rock or
  // under standing water; otherwise rain falls everywhere here, so nearly full cover.
  forestRoom() {
    const { N, H, D, WY, TK } = this;
    for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
      const i = y * N + x;
      const slope = Math.sqrt((H[i + 1] - H[i - 1]) ** 2 + (H[i + N] - H[i - N]) ** 2) * 0.5;
      const t = H[i] / this.top;
      const tl = 0.04 * (this.clim ? this.clim.warm : 0); // the treeline rises in warm spells
      const alt = 1 - smooth(0.52 + tl, 0.7 + tl, t);
      const steep = 1 - smooth(0.9, 1.5, slope);
      const soil = smooth(0.005, 0.03, D[i] / this.k);
      // very flat low ground (river plains) is a mix of meadow, marsh and woods
      const plain = 0.35 + 0.65 * smooth(0.05, 0.4, slope) + 0.65 * smooth(0.12, 0.3, t);
      TK[i] = WY[i] > 0.05 || (this.sea && this.sea[i]) ? 0 : alt * steep * soil * Math.min(1, plain);
    }
  }

  // Forest grows back slowly (about 30-50 years from open ground to closed forest), seeds into
  // open ground from the forest next to it, and dies back where it can no longer grow.
  forest(years) {
    const { N, T, TK } = this;
    this.forestRoom();
    const g = 0.12 * years;
    for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
      const i = y * N + x, v = T[i], k = TK[i];
      // where forest cannot grow it thins over a few years; under standing water trees drown in
      // about a year, so no forest stands on in a lake or a river bed
      if (v > k) { T[i] = v - (v - k) * Math.min(1, (this.WY[i] > 0.05 ? 1.5 : 0.3) * years); continue; }
      const nb = (T[i - 1] + T[i + 1] + T[i - N] + T[i + N]) * 0.25;
      const seed = Math.max(v, 0.01 + 0.3 * nb);
      T[i] = Math.min(k, v + g * seed * (1 - v / Math.max(k, 1e-3)));
    }
    this.terrainDirty = true;
  }

  // A touch: plant a stand of young trees (it still only grows where forest can grow)
  plantTrees(x, y) {
    const { N, T } = this;
    const R = 3 * this.k, r = Math.ceil(R);
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx < 1 || yy < 1 || xx > N - 2 || yy > N - 2 || dx * dx + dy * dy > R * R) continue;
      const i = yy * N + xx;
      T[i] = Math.max(T[i], 0.35);
    }
    this.terrainDirty = true;
  }

  // Slow averages of the water: where it reliably flows, where it stands, how often it floods.
  // Recorded from the start, so the first years already count; villages wait a few years anyway.
  records(dt) {
    const { W, U, V, QY, WY, FY } = this;
    // QY and WY are kept in reference-grid units (depth / k, flow / k^2), so the rules that read
    // them (villages, forest, the picture) need no change with the grid size.
    const a = dt / YEAR, a3 = dt / (YEAR * 3), b = dt / (YEAR * 5);
    const k = this.k, ik = 1 / k, ik2 = ik * ik, deep = 0.03 * k, flood = 0.02 * k;
    for (let i = 0; i < W.length; i++) {
      const w = W[i];
      if (w === 0 && QY[i] === 0 && WY[i] === 0 && FY[i] === 0) continue;
      QY[i] += ((w > 0 ? w * Math.sqrt((U[i]) ** 2 + (V[i]) ** 2) * ik2 : 0) - QY[i]) * a3;
      WY[i] += (w * ik - WY[i]) * a;
      FY[i] += ((w > deep ? 1 : 0) - FY[i]) * b;
      // A flood over ground that is usually dry leaves a thin layer of fine silt: a few tens of
      // centimetres in a big flood. It makes the best farmland.
      if (w > flood && WY[i] < 0.005) {
        const silt = this.floodSilt * w * dt;
        this.H[i] += silt; this.D[i] += silt;
        this.F[i] += this.floodFertile * w * dt * ik;
        this.terrainDirty = true;
      }
    }
  }

  // Bank erosion. In a bend the water keeps going straight a little longer than the channel does
  // and runs into the outer bank, which wears away; the soil joins the water's load and settles
  // where the water is slow, on the inside of the bend. So bends grow and the river shifts
  // sideways across its valley over decades. The bend is measured from the flow direction two
  // cells upstream to two cells downstream; a straight reach barely touches its banks.
  banks(dt) {
    const { N, H, D, W, U, V, S } = this;
    const k = this.k, K = this.bankRate * dt / k, wmin = 0.008 * k, qmin = 0.04 * k * k, vmin = 1e-3 * k, wcap = 0.1 * k;
    const at = (A, x, y) => {
      x = Math.min(N - 1.001, Math.max(0, x)); y = Math.min(N - 1.001, Math.max(0, y));
      const ix = x | 0, iy = y | 0, fx = x - ix, fy = y - iy, j = iy * N + ix;
      return A[j] * (1 - fx) * (1 - fy) + A[j + 1] * fx * (1 - fy) + A[j + N] * (1 - fx) * fy + A[j + N + 1] * fx * fy;
    };
    const nb = [-1, 1, -N, N], ox = [-1, 1, 0, 0], oy = [0, 0, -1, 1];
    let changed = false;
    for (let y = 3; y < N - 3; y++) {
      for (let x = 3; x < N - 3; x++) {
        const c = y * N + x;
        const w = W[c];
        if (w < wmin) continue;
        const sp = Math.sqrt((U[c]) ** 2 + (V[c]) ** 2);
        if (w * sp < qmin) continue;                // only larger rivers (top ~3% by flow) wander
        const tx = U[c] / sp, ty = V[c] / sp;
        const ux = at(U, x - 2 * tx, y - 2 * ty), uy = at(V, x - 2 * tx, y - 2 * ty);
        const dx = at(U, x + 2 * tx, y + 2 * ty), dy = at(V, x + 2 * tx, y + 2 * ty);
        const lu = Math.sqrt((ux) ** 2 + (uy) ** 2), ld = Math.sqrt((dx) ** 2 + (dy) ** 2);
        if (lu < vmin || ld < vmin) continue;
        const turn = (ux * dy - uy * dx) / (lu * ld);  // sine of the bend angle, signed
        if (Math.abs(turn) < 0.05) continue;
        // outer side of the bend: away from the centre the river is turning around
        const s = turn > 0 ? 1 : -1;
        const oxv = s * ty, oyv = -s * tx;
        // the inner bank: the side cell facing the centre of the bend, if it is low (a bar)
        let inner = -1, best = 0.3;
        for (let n = 0; n < 4; n++) {
          const into = -(ox[n] * oxv + oy[n] * oyv);
          const j = c + nb[n];
          if (into > best && H[j] < H[c] + w) { best = into; inner = j; }
        }
        for (let n = 0; n < 4; n++) {
          const out = ox[n] * oxv + oy[n] * oyv;
          if (out < 0.3) continue;
          const b = c + nb[n];
          const rise = H[b] - (H[c] + w);             // bank standing above the water surface
          if (rise <= 0) continue;
          const want = K * sp * Math.abs(turn) * out * Math.min(w, wcap) * (1 - 0.5 * this.T[b]); // a wooded bank holds
          const soil = Math.min(want, D[b]);
          const cut = Math.min(soil + (want - soil) * this.rockHardness, rise + w);
          if (cut <= 0) continue;
          H[b] -= cut;
          D[b] = Math.max(0, D[b] - cut);
          // What the outer bank loses builds the inner bank (a point bar), so the river keeps its
          // width and moves sideways; if there is no low inner side, the water carries it off.
          if (inner >= 0) { H[inner] += cut; D[inner] += cut; this.F[inner] += cut * 5 / k; }
          else S[c] += cut;
          changed = true;
        }
      }
    }
    if (changed) this.terrainDirty = true;
  }

  // Groundwater creeps downhill through the soil, far slower than surface water. Its level is the
  // ground height minus the room left in the soil. Where the soil is full (usually valley floors),
  // the rest comes out as seepage. That seepage keeps rivers running through the dry season.
  groundwater(dt) {
    const { N, H, D, GW, W, dH } = this;
    const k = this.gwFlow * dt * this.k, r0 = 0.2 * this.k;
    // Water is held in the soil and the weathered rock under it, so storage is several times the
    // soil depth.
    const room = (i) => r0 + 3.5 * D[i];
    dH.fill(0);
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        const g = GW[i];
        if (g <= 1e-5) continue;
        const head = H[i] - room(i) + g;
        let out = 0;
        const q0 = Math.max(0, head - (H[i - 1] - room(i - 1) + GW[i - 1]));
        const q1 = Math.max(0, head - (H[i + 1] - room(i + 1) + GW[i + 1]));
        const q2 = Math.max(0, head - (H[i - N] - room(i - N) + GW[i - N]));
        const q3 = Math.max(0, head - (H[i + N] - room(i + N) + GW[i + N]));
        out = (q0 + q1 + q2 + q3) * k;
        if (out <= 0) continue;
        const scale = out > g * 0.5 ? (g * 0.5) / out : 1;
        const f = k * scale;
        dH[i] -= out * scale;
        dH[i - 1] += q0 * f; dH[i + 1] += q1 * f; dH[i - N] += q2 * f; dH[i + N] += q3 * f;
      }
    }
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        let g = GW[i] + dH[i];
        const r = room(i);
        if (g > r) { W[i] += g - r; g = r; }
        GW[i] = g;
      }
    }
  }

  // Soil slides off slopes steeper than it can hold (thermal erosion). Under water the limit is
  // much lower, so a river undercuts its banks, the bank falls in, and the channel moves sideways.
  slide() {
    const { N, H, D, W, dH, talusDry, talusWet } = this;
    const dmin = 0.001 * this.k, shallow = 0.05 * this.k, under = 0.15 * this.k;
    const ex4 = [0, 0, 0, 0];
    dH.fill(0);
    const nb = [-1, 1, -N, N];
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        if (D[i] <= dmin) continue;
        let total = 0, most = 0, creep = 0;
        const ex = ex4;
        const dry = W[i] < shallow;
        for (let k = 0; k < 4; k++) {
          const j = i + nb[k];
          const drop = H[i] - H[j];
          // roots let a wooded slope stand steeper before it slides
          const talus = (W[i] > under || W[j] > under ? talusWet : talusDry) * (1 + 0.4 * this.T[i]);
          // Soil creep: on dry hillsides soil moves a little toward every lower neighbour, which
          // rounds off one-cell rills that the grid would otherwise leave as straight scratches.
          let e = drop > talus ? drop - talus : 0;
          if (dry && drop > 0 && W[j] < shallow) { const c = drop * this.creep; e += c; creep += c; }
          ex[k] = e; total += e; if (e > most) most = e;
        }
        if (total === 0) continue;
        const move = Math.min(D[i], Math.max(most - creep, 0) * 0.4 + creep);
        dH[i] -= move;
        for (let k = 0; k < 4; k++) if (ex[k] > 0) dH[i + nb[k]] += move * ex[k] / total;
      }
    }
    let changed = false;
    for (let i = 0; i < H.length; i++) {
      const d = dH[i];
      if (d === 0) continue;
      H[i] += d; D[i] += d; changed = true;
    }
    if (changed) this.terrainDirty = true;
  }

  // Simple numbers to check that the model behaves (no NaN, water reaches the sea, etc.).
  stats() {
    // in reference-grid units, so runs on different grids compare directly
    const k = this.k, deep = 0.1 * k;
    let vol = 0, wet = 0, maxW = 0, maxV = 0, bad = 0, soil = 0;
    for (let i = 0; i < this.W.length; i++) {
      const w = this.W[i];
      if (!Number.isFinite(w) || !Number.isFinite(this.H[i]) || this.D[i] < -1e-3) bad++;
      vol += w; if (w > deep) wet++; if (w > maxW) maxW = w;
      soil += this.D[i];
      const sp = Math.sqrt((this.U[i]) ** 2 + (this.V[i]) ** 2); if (w > deep && sp > maxV) maxV = sp;
    }
    return { year: this.year, wet: +this.clim.wet.toFixed(2), warm: +this.clim.warm.toFixed(2), villages: this.villages.alive, people: this.villages.people, clouds: this.clouds.length, vol: Math.round(vol / k ** 3), wet: Math.round(wet / k ** 2), maxW: +(maxW / k).toFixed(2), maxV: +(maxV / k).toFixed(1), soil: Math.round(soil / k ** 3), bad };
  }

  // Spring spots for demos: high cells, spread apart.
  pickHighSpots(count) {
    const { N, H } = this;
    const spots = [];
    for (let tries = 0; tries < 4000 && spots.length < count; tries++) {
      const x = 8 + Math.floor(this.rand() * (N - 16)), y = 8 + Math.floor(this.rand() * (N - 16));
      if (H[y * N + x] < this.top * 0.6) continue;
      if (spots.some((s) => Math.sqrt((s.x - x) ** 2 + (s.y - y) ** 2) < N * 0.2)) continue;
      spots.push({ x, y });
    }
    return spots;
  }
}
