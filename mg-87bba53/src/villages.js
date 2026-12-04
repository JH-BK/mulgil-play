// Villages: people settle where water is reliable, ground is flat and soil is good, grow until the
// land around them is full, send out settlers, and shrink or leave when the water goes or floods
// come. Plain arrays and numbers only (no DOM), like sim.js, so it ports to C++ the same way.
//
// The village rules read three long-term records the World keeps (see World.records):
//   QY  flow (depth x speed) averaged over about three years: rivers are where this stays high
//   WY  water depth averaged over about a year: lakes and marsh
//   FY  how often the cell has been under deep water, averaged over about five years: flood risk

export const TICK_YEARS = 0.5;     // villages are updated twice a year

// Village names come from the land around the village, the way Korean place names often do:
// a first part for what is nearby (two waters meeting, willows on the bank, pines, the sea...)
// and an ending for the lie of the land (ferry, rapids, valley, plain, hill...). The meanings are
// shown in the village's story card.
const ENDINGS = {
  나루: '나루터 마을', 여울: '여울목 마을', 골: '골짜기 마을', 들: '들판 마을',
  마루: '언덕 마을', 바위: '바위 마을', 터: '마을', 말: '마을', 실: '마을', 뜸: '마을',
};
const FIRSTS = {
  두물: '두 물줄기가 만나는 곳의', 갯: '바닷가의', 늪: '늪 곁의', 못: '연못 곁의',
  버들: '버드나무 우거진 물가의', 모래: '모래톱 쌓인 물가의', 솔: '소나무 숲 속의', 숲: '숲 속의',
  너른: '너른 벌판의', 윗: '높은 곳의', 아랫: '낮은 곳의', 샘: '샘이 솟는 곳의', 돌: '돌 많은 곳의',
  바람: '바람 센 언덕의', 안: '깊숙한 안쪽의', 새: '새로 생긴',
};
// The same names in English, built the way English place names often are (Willow + ford,
// Pine + dale, Broad + field). Each Korean part has its own English part, so the English names
// are as distinct as the Korean ones.
const ENDINGS_EN = {
  나루: ['ford', 'A ferry village'], 여울: ['shoal', 'A village at the rapids'], 골: ['dale', 'A valley village'],
  들: ['field', 'A field village'], 마루: ['hill', 'A hilltop village'], 바위: ['rock', 'A village of rocks'],
  터: ['stead', 'A village'], 말: ['ton', 'A village'], 실: ['by', 'A village'], 뜸: ['ham', 'A village'],
};
const FIRSTS_EN = {
  두물: ['Twin', 'where two streams meet'], 갯: ['Sea', 'by the sea'], 늪: ['Marsh', 'by a marsh'],
  못: ['Pond', 'by a pond'], 버들: ['Willow', 'among willows by the water'], 모래: ['Sand', 'by sandbanks'],
  솔: ['Pine', 'in the pines'], 숲: ['Wood', 'in the woods'], 너른: ['Broad', 'on a wide plain'],
  윗: ['Upper', 'on high ground'], 아랫: ['Nether', 'on low ground'], 샘: ['Spring', 'by a spring'],
  돌: ['Stone', 'among stones'], 바람: ['Windy', 'on a windy rise'], 안: ['Inner', 'deep in a valley'],
  새: ['New', 'newly settled'],
};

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
    this.firstUsed = {};            // how often each first part has been used, to keep variety
  }

  // Look at the land within a few cells and name the place for what stands out most.
  // Returns { name, meaning }.
  nameFor(x, y) {
    const w = this.w, { N, H, QY, WY, T, D, F } = w, k = this.k;
    const at = (xx, yy) => Math.min(N - 2, Math.max(1, Math.round(yy))) * N + Math.min(N - 2, Math.max(1, Math.round(xx)));
    const i0 = at(x, y), h0 = H[i0], top = w.top;
    // a window around the site
    const R = Math.max(3, Math.round(5 * k));
    let maxQ = 0, wet = 0, forest = 0, rock = 0, silt = 0, cells = 0, steepRiver = 0, springs = 0;
    for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
      if (dx * dx + dy * dy > R * R) continue;
      const i = at(x + dx, y + dy);
      cells++;
      if (QY[i] > maxQ) maxQ = QY[i];
      if (WY[i] > 0.03) wet++;
      forest += T[i];
      if (D[i] < 0.03 * k) rock++;
      if (QY[i] > 0.02) {
        silt += F[i];
        const sl = Math.sqrt((H[i + 1] - H[i - 1]) ** 2 + (H[i + N] - H[i - N]) ** 2) * 0.5;
        if (sl > 0.25 * k) steepRiver++;
      }
    }
    for (const s of w.springs) if (Math.hypot(s.x - x, s.y - y) < R * 1.5) springs++;
    forest /= cells; rock /= cells; wet /= cells;
    // a ring further out: how many times do rivers cross it, and is the site lower or higher?
    const ringR = Math.max(3, 4 * k), ringN = 40;
    let crossings = 0, prev = false, first = false, ringH = 0, ringMin = Infinity, ringMax = -Infinity;
    for (let t = 0; t <= ringN; t++) {
      const a = (t / ringN) * Math.PI * 2;
      const i = at(x + Math.cos(a) * ringR * 1.75, y + Math.sin(a) * ringR * 1.75);
      const river = QY[at(x + Math.cos(a) * ringR, y + Math.sin(a) * ringR)] > 0.02;
      if (t === 0) first = river; else if (river && !prev) crossings++;
      prev = river;
      if (t < ringN) { ringH += H[i]; ringMin = Math.min(ringMin, H[i]); ringMax = Math.max(ringMax, H[i]); }
    }
    if (first && prev && crossings > 0) crossings--; // a run that wraps around the start counts once
    ringH /= ringN;
    // how close the sea is
    let seaNear = 99;
    const SR = Math.round(10 * k);
    for (let dy = -SR; dy <= SR; dy += 2) for (let dx = -SR; dx <= SR; dx += 2) {
      if (w.sea[at(x + dx, y + dy)]) seaNear = Math.min(seaNear, Math.hypot(dx, dy) / k);
    }
    const relief = top * 0.08;                      // about 120 m
    const enclosed = (ringH - h0) / relief;         // >0: surrounded by higher ground
    const flat = (ringMax - ringMin) < top * 0.03;
    const high = h0 / top;

    // endings, strongest first
    const ends = [];
    if (maxQ > 0.12) ends.push(['나루', Math.min(1, maxQ / 0.3) + 0.3]);
    if (steepRiver > 1 && maxQ > 0.02) ends.push(['여울', 0.4 + steepRiver * 0.1]);
    if (enclosed > 0.6) ends.push(['골', Math.min(1.2, enclosed * 0.6)]);
    if (flat && high < 0.3) ends.push(['들', 0.7]);
    if (enclosed < -0.5) ends.push(['마루', Math.min(1, -enclosed * 0.5)]);
    if (rock > 0.25) ends.push(['바위', rock]);
    ends.sort((a, b) => b[1] - a[1]);
    const fallbacks = ['터', '말', '실', '뜸'];
    // first parts, strongest first
    const firsts = [];
    if (crossings >= 3) firsts.push(['두물', 1.5]);
    if (seaNear < 10) firsts.push(['갯', 1.1 - seaNear / 12]);
    if (wet > 0.15) firsts.push([flat ? '늪' : '못', 0.6 + wet]);
    if (springs) firsts.push(['샘', 1.2]);
    if (silt > 1.5) firsts.push([silt > 4 ? '모래' : '버들', 0.5 + Math.min(0.5, silt / 10)]);
    if (forest > 0.55) firsts.push([high > 0.3 ? '솔' : '숲', forest]);
    if (rock > 0.35) firsts.push(['돌', rock]);
    if (flat && high < 0.25) firsts.push(['너른', 0.35]);
    if (high > 0.45) firsts.push(['바람', 0.4]);
    if (high > 0.3) firsts.push(['윗', 0.3]);
    if (high < 0.12) firsts.push(['아랫', 0.25]);
    if (enclosed > 1.2) firsts.push(['안', 0.35]);
    // a first part loses a little appeal each time it is used, so a plain is not all 너른-
    for (const f of firsts) f[1] -= 0.15 * (this.firstUsed[f[0]] || 0);
    firsts.sort((a, b) => b[1] - a[1]);
    // the strongest pair not yet used; then weaker ones; at last "new" + a common ending
    const endList = [...ends.map((e) => e[0]), ...fallbacks];
    const firstList = [...firsts.map((f) => f[0]), '새'];
    for (const f of firstList) for (const e of endList) {
      if (f === e) continue;
      const name = f + e;
      if (name === '해골' || this.names.has(name)) continue;
      this.names.add(name);
      this.firstUsed[f] = (this.firstUsed[f] || 0) + 1;
      const meaning = f === '너른' && e === '들' ? '넓디넓은 들판 마을' : `${FIRSTS[f]} ${ENDINGS[e]}`;
      const [fe, fm] = FIRSTS_EN[f], [ee, em] = ENDINGS_EN[e];
      return { name, meaning, nameEn: fe + ee, meaningEn: `${em} ${fm}` };
    }
    const end = fallbacks[this.nextId % 4];
    return { name: '새' + end + ' ' + this.nextId, meaning: '새로 생긴 마을',
      nameEn: 'New' + ENDINGS_EN[end][0] + ' ' + this.nextId, meaningEn: 'A newly settled village' };
  }

  // a village's own story, newest last; the first entry (its founding) is always kept
  note(v, kind, data = {}) {
    v.history.push({ year: Math.floor(this.w.time / this.w.YEAR) + 1, kind, ...data });
    if (v.history.length > 12) v.history.splice(1, v.history.length - 12);
  }

  get people() { let p = 0; for (const v of this.list) if (!v.ruinSince && !v.gone) p += v.pop; return Math.round(p); }
  get alive() { let c = 0; for (const v of this.list) if (!v.ruinSince && !v.gone) c++; return c; }

  // Called every simulation step: cheap flood check over each village's houses (its centre and
  // four points around it), so water drawn over a village is a flood in its story too. Only water
  // where there usually is none counts: a point that lies in the river bed itself is not a flood.
  watch() {
    const { W, WY, N } = this.w, deep = 0.015 * this.k;
    for (const v of this.list) {
      if (v.ruinSince || this.hit.has(v.id)) continue;
      const r = Math.max(1, Math.round((0.8 + Math.sqrt(v.pop) * 0.15) * this.k));
      for (const [dx, dy] of [[0, 0], [r, 0], [-r, 0], [0, r], [0, -r]]) {
        const x = Math.min(N - 2, Math.max(1, v.x + dx)), y = Math.min(N - 2, Math.max(1, v.y + dy));
        const i = y * N + x;
        if (W[i] > deep && WY[i] < 0.005) { this.hit.add(v.id); break; } // half a metre where it is usually dry
      }
    }
  }

  // A village whose ground has become water most of the time (the river moved onto it, a lake
  // rose), or that floods nearly every other year (four floods in ten years), moves to the
  // nearest good dry ground; if there is none, its people go to a neighbour. A village that
  // floods now and then stays (and may raise a levee).
  relocate(v, years) {
    const { N, WY } = this.w;
    const often = (v.floodYears || []).filter((y) => years - y < 10).length >= 4;
    if (WY[v.y * N + v.x] < 0.02 && !often) return;
    const i = this.best(v.x, v.y, 2 * this.k, 10 * this.k, 3 * this.k, v);
    if (i >= 0) {
      v.x = i % N; v.y = (i / N) | 0;
      v.floodYears = []; // a new site, a new record
      this.note(v, 'moved');
    } else {
      const to = this.nearest(v, 20 * this.k);
      if (to) this.mergeInto(v, to, 'flooded');
    }
  }

  nearest(v, within) {
    let best = null, bd = within;
    for (const u of this.list) {
      if (u === v || u.ruinSince || u.gone) continue;
      const d = Math.hypot(u.x - v.x, u.y - v.y);
      if (d < bd) { bd = d; best = u; }
    }
    return best;
  }

  // v's people join u; v is gone from the map (not a ruin: nobody left, they moved)
  mergeInto(v, u, why) {
    u.pop += v.pop;
    if (u.pop > u.peak) u.peak = u.pop;
    this.note(u, 'joined', { name: v.name, nameEn: v.nameEn });
    this.note(v, why === 'flooded' ? 'floodedOut' : 'merged', { name: u.name, nameEn: u.nameEn });
    v.gone = u.id;
    v.pop = 0;
  }

  // Villages that have grown into each other become one; a small village that has stayed small
  // for many years next to a much bigger one is drawn into it.
  gather(dy, years) {
    const k = this.k;
    const live = this.list.filter((v) => !v.ruinSince && !v.gone);
    const fields = (v) => (1.5 + Math.sqrt(v.pop) * 0.25) * k;
    for (const v of live) {
      if (v.gone) continue;
      for (const u of live) {
        if (u === v || u.gone || v.gone) continue;
        const d = Math.hypot(u.x - v.x, u.y - v.y);
        const big = u.pop >= v.pop ? u : v, small = big === u ? v : u;
        if (d < 1.6 * (fields(u) + fields(v))) { this.mergeInto(small, big, 'merged'); continue; } // grown into each other
        if (small.pop < 15 && years - small.founded > 15 && big.pop > 3 * small.pop && d < 14 * k && this.w.rand() < 0.1 * dy) {
          this.mergeInto(small, big, 'merged');
        }
      }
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
    for (const v of this.list) if (!v.gone && !v.ruinSince) this.relocate(v, years);
    for (const v of this.list) if (!v.gone) this.live(v, dy, years);
    this.gather(dy, years);
    this.spread(dy, years);
    // ruins stay visible for 20 years; merged villages leave at once
    this.list = this.list.filter((v) => !v.gone && (!v.ruinSince || years - v.ruinSince < 20));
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
      // (sea water is salt: it is not water to live by)
      if ((QY[i] > 0.02 || WY[i] > 0.02) && !this.w.sea[i]) { dist[i] = 0; q.push(i); } else dist[i] = 1e9;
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
        const soil = Math.min(1, 0.3 + D[i] / this.k * 2.5 + F[i] * 0.4); // D / k is metres-thin: 0.25 is ~9 m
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
    const r = Math.max(3, Math.round(6 * this.k)); // fields and pasture a few hundred metres out
    let s = 0;
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx < 1 || yy < 1 || xx > N - 2 || yy > N - 2 || dx * dx + dy * dy > r * r) continue;
      s += this.score[yy * N + xx];
    }
    return s * 6 / (this.k * this.k); // same numbers of people on any grid size
  }

  best(fromX, fromY, minR, maxR, gap = 12 * this.k, ignore = null) {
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
      if (this.list.some((v) => v !== ignore && !v.gone && Math.sqrt((v.x - x) ** 2 + (v.y - y) ** 2) < gap)) continue;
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
      const nm = this.nameFor(i % N, (i / N) | 0);
      const v = { id: this.nextId++, x: i % N, y: (i / N) | 0, pop: 12, cap: 0, founded: years, floods: 0, ruinSince: 0,
        name: nm.name, meaning: nm.meaning, nameEn: nm.nameEn, meaningEn: nm.meaningEn, peak: 12, history: [] };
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
    // fields: about 20 ha for 100 people (old farming villages needed 0.2-0.3 ha a head); fuel and
    // timber from the woods around, about 2 t of wood a head a year (ondol heating), which is about
    // a tenth of a cell's standing wood (a full cell holds about 25 t). With less than that the
    // woods around a village barely thinned, where real villages left their hills bare.
    const rf = (1.5 + Math.sqrt(v.pop) * 0.4) * k, rw = rf * 2.6;
    const r = Math.ceil(rw);
    let stock = 0;
    const ring = [];
    for (let yy = v.y - r; yy <= v.y + r; yy++) for (let xx = v.x - r; xx <= v.x + r; xx++) {
      if (xx < 1 || yy < 1 || xx > N - 2 || yy > N - 2) continue;
      const d = Math.sqrt((xx - v.x) ** 2 + (yy - v.y) ** 2), i = yy * N + xx;
      if (d <= rf) T[i] *= Math.max(0, 1 - 0.8 * dy);
      else if (d <= rw) { stock += T[i]; ring.push(i); }
    }
    const need = 0.1 * v.pop * dy * k * k;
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
    // About 9 years to double while there is plenty of room: newcomers keep arriving on top of the
    // villagers' own children (old farming villages grew 1-3% a year on their own).
    const r = 0.08;
    if (v.pop < v.cap) v.pop += r * v.pop * (1 - v.pop / v.cap) * dy;
    else v.pop -= Math.min(v.pop - v.cap, 0.15 * v.pop * dy);
    // a flood costs a tenth of the people (drowned, or gone with their fields and houses); a
    // village counts at most one flood a year
    if (this.hit.has(v.id) && !(years - (v.lastFlood ?? -9) < 1)) {
      v.lastFlood = years;
      (v.floodYears ||= []).push(years);
      const lost = Math.round(v.pop * 0.1);
      v.pop *= 0.9;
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
    this.build(v, years);
    if (v.pop < 2) {
      v.ruinSince = years;
      v.pop = 0;
      this.events.push({ year: Math.floor(years) + 1, kind: 'ruin', id: v.id });
      this.note(v, 'ruin');
    }
  }

  // Works a village builds for itself.
  //   levee: after two or more floods in 25 years, an earth bank along the river on its side
  //   weir:  after eight years on wells (or in a dry spell with poor water), a dam on a stream
  //          4-12 cells away; the pond behind it is water close at hand
  build(v, years) {
    const w = this.w, { N, QY, WY } = w, k = this.k;
    if (v.pop < 30) return;
    const recent = (v.floodYears || []).filter((y) => years - y < 25).length;
    if (!v.levee && recent >= 2) {
      const R = (3 + Math.sqrt(v.pop) * 0.3) * k, r = Math.ceil(R);
      const cells = [];
      for (let y = v.y - r; y <= v.y + r; y++) for (let x = v.x - r; x <= v.x + r; x++) {
        if (x < 2 || y < 2 || x > N - 3 || y > N - 3) continue;
        const i = y * N + x, d = Math.hypot(x - v.x, y - v.y);
        if (d > R || QY[i] > 0.004 || WY[i] > 0.005 || w.works[i]) continue;
        // a bank cell: dry, next to the river, and on the village's side of it
        for (const j of [i - 1, i + 1, i - N, i + N]) {
          if (QY[j] < 0.01 && WY[j] < 0.01) continue;
          const jx = j % N, jy = (j / N) | 0;
          if (Math.hypot(jx - v.x, jy - v.y) > d) { cells.push(i); break; }
        }
      }
      if (cells.length >= 3) { w.raiseLevee(cells); v.levee = years; this.note(v, 'levee'); }
      else v.levee = -1; // no river close enough to bank
    }
    const dry = (v.water === 'well' && years - (v.wellSince ?? years) > 8) || (w.clim.wet < 0.88 && (v.acc ?? 1) < 0.5);
    if (v.water !== 'well') v.wellSince = undefined; else v.wellSince ??= years;
    if (dry && !(v.weir > 0) && !(v.weir < 0 && years + v.weir < 20)) {
      // the best stream within reach: enough flow, a little above the village, narrow enough
      let tries = 0;
      for (; tries < 40; tries++) {
        const a = w.rand() * Math.PI * 2, rr = (4 + w.rand() * 8) * k;
        const x = Math.round(v.x + Math.cos(a) * rr), y = Math.round(v.y + Math.sin(a) * rr);
        if (x < 3 || y < 3 || x > N - 4 || y > N - 4) continue;
        const i = y * N + x;
        if (QY[i] < 0.006 || QY[i] > 0.2 || WY[i] > 0.05 || w.works[i]) continue;
        if (w.H[i] < w.H[v.y * N + v.x]) continue;     // upstream of the village, not below it
        const dam = w.buildDam(x, y, v.id);
        if (dam) { v.weir = years; this.note(v, 'weir'); break; }
      }
      if (tries === 40) v.weir = -years; // nowhere to dam for now; try again in 20 years
    }
  }

  // called by the World when a dam gives way
  damBroke(d) {
    const v = this.list.find((u) => u.id === d.by);
    if (v) { this.note(v, 'damBreak'); v.weir = -(d.broken); }
    this.events.push({ year: Math.floor(d.broken) + 1, kind: 'damBreak', id: d.by });
  }

  // A village near its limit sends a group off to found a new one nearby.
  spread(dy, years) {
    const { N } = this.w;
    const k = this.k;
    const born = [];
    for (const v of this.list) {
      // only a village that is big and full sends people off, and not often
      if (v.ruinSince || v.gone || v.pop < 45 || v.pop < 0.8 * v.cap) continue;
      if (this.alive + born.length >= 30) break;
      if (this.w.rand() > 0.12 * dy) continue;
      // most settlers stay close; now and then a group goes far, over a ridge into another valley
      const far = this.w.rand() < 0.2;
      const i = far ? this.best(v.x, v.y, 30 * k, N * 0.6) : this.best(v.x, v.y, 12 * k, 28 * k);
      if (i < 0) continue;
      const settlers = Math.min(10, v.pop * 0.3);
      v.pop -= settlers;
      const nm = this.nameFor(i % N, (i / N) | 0);
      const c = { id: this.nextId++, x: i % N, y: (i / N) | 0, pop: settlers, cap: 0, founded: years, floods: 0, ruinSince: 0, from: v.id,
        name: nm.name, meaning: nm.meaning, nameEn: nm.nameEn, meaningEn: nm.meaningEn, peak: settlers, history: [] };
      this.note(c, 'found', { from: v.name, fromEn: v.nameEn, far });
      this.note(v, 'child', { name: c.name, nameEn: c.nameEn, far });
      born.push(c);
      this.list.push(c);
      this.events.push({ year: Math.floor(years) + 1, kind: 'found', id: c.id });
    }
  }
}
