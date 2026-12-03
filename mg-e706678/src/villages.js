// Villages: people settle where water is reliable, ground is flat and soil is good, grow until the
// land around them is full, send out settlers, and shrink or leave when the water goes or floods
// come. Plain arrays and numbers only (no DOM), like sim.js, so it ports to C++ the same way.
//
// The village rules read three long-term records the World keeps (see World.records):
//   QY  flow (depth x speed) averaged over about three years: rivers are where this stays high
//   WY  water depth averaged over about a year: lakes and marsh
//   FY  how often the cell has been under deep water, averaged over about five years: flood risk

export const TICK_YEARS = 0.5;     // villages are updated twice a year

// Village names: a first part and an ending, in the way Korean place names are often built
// (willow + valley, new + site, two waters + ferry...). Each village gets one not yet in use.
const NAME_A = ['버들', '느티', '새', '안', '윗', '아랫', '솔', '밤', '감', '돌', '배', '갈', '소', '샘',
  '달', '해', '두물', '모래', '숲', '바람', '물', '복숭', '살구', '배나무', '구름', '여울', '너른', '옛'];
const NAME_B = ['골', '터', '말', '마을', '실', '내', '들', '나루', '고개', '뜸', '바위', '여울'];

export class Villages {
  constructor(world) {
    this.w = world;
    this.list = [];                 // { id, x, y, pop, cap, founded, floods, ruinSince }
    this.nextId = 1;
    this.lastTick = 0;
    const n = world.N * world.N;
    this.score = new Float32Array(n); // how good a place each cell is to live (0..1)
    this.access = new Float32Array(n);
    this.events = [];               // recent happenings, newest last: { year, kind, id }
    this.hit = new Set();           // villages flooded since the last tick
    this.k = world.k;
    this.names = new Set();
  }

  newName() {
    const r = this.w.rand;
    for (let t = 0; t < 60; t++) {
      const n = NAME_A[Math.floor(r() * NAME_A.length)] + NAME_B[Math.floor(r() * NAME_B.length)];
      if (n === '해골') continue; // "skull"
      if (!this.names.has(n)) { this.names.add(n); return n; }
    }
    return '마을 ' + this.nextId;
  }

  // a village's own story, newest last; the first entry (its founding) is always kept
  note(v, kind, data = {}) {
    v.history.push({ year: Math.floor(this.w.time / this.w.YEAR) + 1, kind, ...data });
    if (v.history.length > 12) v.history.splice(1, v.history.length - 12);
  }

  get people() { let p = 0; for (const v of this.list) if (!v.ruinSince) p += v.pop; return Math.round(p); }
  get alive() { let c = 0; for (const v of this.list) if (!v.ruinSince) c++; return c; }

  // Called every simulation step: cheap flood check on the village cells only.
  watch() {
    const { W, N } = this.w;
    for (const v of this.list) {
      if (v.ruinSince) continue;
      if (W[v.y * N + v.x] > 0.03) this.hit.add(v.id); // about a metre or more of water in the village
    }
  }

  tick() {
    const w = this.w;
    const years = w.time / w.YEAR;
    if (years - this.lastTick < TICK_YEARS) return;
    const dy = years - this.lastTick;
    this.lastTick = years;
    this.scoreLand();
    // The first settlers arrive once the rivers have settled into their beds and a few floods
    // have shown where not to build; again later if every village has been lost.
    if (years > 6 && this.alive === 0 && (this.list.length === 0 || w.rand() < 0.15 * dy)) this.found(3);
    for (const v of this.list) this.live(v, dy, years);
    this.spread(dy, years);
    // ruins stay visible for 20 years
    this.list = this.list.filter((v) => !v.ruinSince || years - v.ruinSince < 20);
    this.hit.clear();
    if (this.events.length > 30) this.events.splice(0, this.events.length - 30);
  }

  // Where is it good to live?
  // access: 1 next to reliable water, falling to 0 about 7 cells away (on the 192 grid);
  //         groundwater shallow enough for a well gives up to 0.4 anywhere.
  // flat:   1 on level ground, 0 on slopes steeper than about 1 in 2.
  // soil:   deep soil and fresh flood silt are good for fields.
  // floods: places that are often under water are bad, and so is the water itself.
  scoreLand() {
    const { N, H, D, F, GW, QY, WY, FY } = this.w;
    const n = N * N, R = 7 * this.k;
    const dist = this.access;           // first holds distance to water, then access
    const q = [];
    for (let i = 0; i < n; i++) {
      // reliable water: about the top 5% of cells by 3-year flow (seed 7 measured), or a lake
      if (QY[i] > 0.02 || WY[i] > 0.02) { dist[i] = 0; q.push(i); } else dist[i] = 1e9;
    }
    // breadth-first distance in cells from reliable water
    for (let h = 0; h < q.length; h++) {
      const i = q[h], d = dist[i] + 1;
      if (d > R) continue;
      const x = i % N;
      if (x > 0 && dist[i - 1] > d) { dist[i - 1] = d; q.push(i - 1); }
      if (x < N - 1 && dist[i + 1] > d) { dist[i + 1] = d; q.push(i + 1); }
      if (i >= N && dist[i - N] > d) { dist[i - N] = d; q.push(i - N); }
      if (i < n - N && dist[i + N] > d) { dist[i + N] = d; q.push(i + N); }
    }
    const top = this.w.top;
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        const river = dist[i] < 1e9 ? Math.max(0, 1 - dist[i] / R) : 0;
        const well = Math.min(0.4, GW[i] * 1.5);
        const access = Math.max(river, well);
        dist[i] = access;
        const slope = Math.sqrt((H[i + 1] - H[i - 1]) ** 2 + (H[i + N] - H[i - N]) ** 2) * 0.5;
        const flat = Math.max(0, 1 - slope / 0.5);
        const soil = Math.min(1, 0.3 + D[i] * 2.5 + F[i] * 0.4); // D is metres-thin: 0.25 is ~9 m
        const wet = WY[i] > 0.005 || QY[i] > 0.004 ? 0 : 1; // not on ground that is usually wet
        const safe = Math.max(0, 1 - FY[i] * 4);
        const cold = H[i] > top * 0.7 ? 0.3 : 1; // high ground is a hard place to live
        this.score[i] = access * flat * soil * wet * safe * cold;
      }
    }
  }

  // How many people the land within a few cells can feed.
  capacity(x, y) {
    const { N } = this.w;
    const r = Math.max(2, Math.round(4 * this.k));
    let s = 0;
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx < 1 || yy < 1 || xx > N - 2 || yy > N - 2 || dx * dx + dy * dy > r * r) continue;
      s += this.score[yy * N + xx];
    }
    return s * 6 / (this.k * this.k); // same numbers of people on any grid size
  }

  best(fromX, fromY, minR, maxR, gap = 7 * this.k) {
    const { N } = this.w;
    const edge = Math.round(6 * this.k); // the map edge is the sea shore where rivers vanish
    let best = -1, bs = 0.25;
    // sample rather than scan every cell: cheap and gives villages some variety
    for (let t = 0; t < 400; t++) {
      let x, y;
      if (fromX < 0) { x = 2 + Math.floor(this.w.rand() * (N - 4)); y = 2 + Math.floor(this.w.rand() * (N - 4)); }
      else {
        const a = this.w.rand() * Math.PI * 2, r = minR + this.w.rand() * (maxR - minR);
        x = Math.round(fromX + Math.cos(a) * r); y = Math.round(fromY + Math.sin(a) * r);
        if (x < 2 || y < 2 || x > N - 3 || y > N - 3) continue;
      }
      if (x < edge || y < edge || x >= N - edge || y >= N - edge) continue;
      const s = this.score[y * N + x];
      if (s <= bs) continue;
      if (this.list.some((v) => Math.sqrt((v.x - x) ** 2 + (v.y - y) ** 2) < gap)) continue;
      bs = s; best = y * N + x;
    }
    return best;
  }

  found(count) {
    const { N } = this.w;
    const years = this.w.time / this.w.YEAR;
    for (let c = 0; c < count; c++) {
      // first settlers come to different valleys, far apart
      const i = this.best(-1, -1, 0, 0, this.w.N * 0.45);
      if (i < 0) break;
      const v = { id: this.nextId++, x: i % N, y: (i / N) | 0, pop: 12, cap: 0, founded: years, floods: 0, ruinSince: 0,
        name: this.newName(), peak: 12, history: [] };
      this.note(v, 'found');
      this.list.push(v);
      this.events.push({ year: Math.floor(years) + 1, kind: 'found', id: v.id });
    }
  }

  // A village clears fields around it and cuts firewood and timber from the forest beyond.
  // Fields: the inner circle grows with the village and is kept open.
  // Wood: about 0.05 cells of grown forest per person per year, taken from the ring outside the
  // fields, most from the densest stands. If that ring is bare the village goes short of wood.
  // Returns how well the village is supplied with wood (0..1).
  useLand(v, dy) {
    const { N, T } = this.w;
    const k = this.k;
    const rf = (1.5 + Math.sqrt(v.pop) * 0.25) * k, rw = rf * 2.6;
    const r = Math.ceil(rw);
    let stock = 0;
    const ring = [];
    for (let yy = v.y - r; yy <= v.y + r; yy++) for (let xx = v.x - r; xx <= v.x + r; xx++) {
      if (xx < 1 || yy < 1 || xx > N - 2 || yy > N - 2) continue;
      const d = Math.sqrt((xx - v.x) ** 2 + (yy - v.y) ** 2), i = yy * N + xx;
      if (d <= rf) T[i] *= Math.max(0, 1 - 0.8 * dy);
      else if (d <= rw) { stock += T[i]; ring.push(i); }
    }
    const need = 0.05 * v.pop * dy * k * k;
    if (stock > 0) {
      const take = Math.min(1, need / stock);
      for (const i of ring) T[i] -= T[i] * take;
    }
    return Math.min(1, stock / Math.max(1e-6, need * 8)); // ~8 years of wood standing = well supplied
  }

  live(v, dy, years) {
    if (v.ruinSince) return;
    const wood = this.useLand(v, dy);
    v.wood = wood;
    // short of wood: fewer people can live there (no fuel, no timber)
    v.cap = this.capacity(v.x, v.y) * (0.7 + 0.3 * wood);
    // Logistic growth toward what the land can feed. Above it, people drift away: at most 15% a
    // year, so one dry year thins a village instead of wiping it out.
    const r = 0.25;     // about 3 years to double while there is plenty of room
    if (v.pop < v.cap) v.pop += r * v.pop * (1 - v.pop / v.cap) * dy;
    else v.pop -= Math.min(v.pop - v.cap, 0.15 * v.pop * dy);
    if (this.hit.has(v.id)) {
      const lost = Math.round(v.pop * 0.35);
      v.pop *= 0.65;
      v.floods++;
      this.events.push({ year: Math.floor(years) + 1, kind: 'flood', id: v.id });
      this.note(v, 'flood', { lost });
    }
    if (v.pop > v.peak) v.peak = v.pop;
    // wood: note when it runs short and when it is back (with a gap so it does not flicker)
    if (!v.short && wood < 0.4) { v.short = true; this.note(v, 'woodShort'); }
    else if (v.short && wood > 0.7) { v.short = false; this.note(v, 'woodOk'); }
    // where the water comes from: a river close by, or wells only
    // with a gap between the two marks, so a wet year and a dry year do not flip it back and forth
    // judged on about a five-year average: one dry year is not "the river is gone"
    const now = this.access[v.y * this.w.N + v.x];
    v.acc = v.acc === undefined ? now : v.acc + (now - v.acc) * Math.min(1, dy / 5);
    const acc = v.acc;
    const water = !v.water ? (acc < 0.45 ? 'well' : 'river') : v.water === 'river' ? (acc < 0.25 ? 'well' : 'river') : (acc > 0.65 ? 'river' : 'well');
    if (v.water && v.water !== water) this.note(v, water === 'well' ? 'riverGone' : 'riverBack');
    v.water = water;
    if (v.pop < 2) {
      v.ruinSince = years;
      v.pop = 0;
      this.events.push({ year: Math.floor(years) + 1, kind: 'ruin', id: v.id });
      this.note(v, 'ruin');
    }
  }

  // A village near its limit sends a group off to found a new one nearby.
  spread(dy, years) {
    const { N } = this.w;
    const k = this.k;
    const born = [];
    for (const v of this.list) {
      if (v.ruinSince || v.pop < 30 || v.pop < 0.7 * v.cap) continue;
      if (this.alive + born.length >= 60) break;
      if (this.w.rand() > 0.25 * dy) continue;
      // most settlers stay close; now and then a group goes far, over a ridge into another valley
      const far = this.w.rand() < 0.2;
      const i = far ? this.best(v.x, v.y, 30 * k, N * 0.6) : this.best(v.x, v.y, 8 * k, 24 * k);
      if (i < 0) continue;
      const settlers = Math.min(10, v.pop * 0.3);
      v.pop -= settlers;
      const c = { id: this.nextId++, x: i % N, y: (i / N) | 0, pop: settlers, cap: 0, founded: years, floods: 0, ruinSince: 0, from: v.id,
        name: this.newName(), peak: settlers, history: [] };
      this.note(c, 'found', { from: v.name, far });
      this.note(v, 'child', { name: c.name, far });
      born.push(c);
      this.list.push(c);
      this.events.push({ year: Math.floor(years) + 1, kind: 'found', id: c.id });
    }
  }
}
