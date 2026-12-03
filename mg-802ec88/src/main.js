import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { peakHeight } from './sim.js';

const params = new URLSearchParams(location.search);
// Phones get a coarser grid (about half the work per step); the map keeps the same shape.
const phone = matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 900;
const N = +(params.get('n') || (phone ? 144 : 192));
const TOP = peakHeight(N);
let seed = +(params.get('seed') || Math.floor(Math.random() * 1e6));

const dpr = Math.min(devicePixelRatio, phone ? 1.5 : 2);
const renderer = new THREE.WebGLRenderer({ antialias: dpr < 2, preserveDrawingBuffer: params.has('shot') });
renderer.setPixelRatio(dpr);
document.getElementById('stage').appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x040a18);
const camera = new THREE.PerspectiveCamera(42, 1, 0.5, N * 6);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.47;
controls.minDistance = N * 0.25;
controls.maxDistance = N * 5;
controls.target.set(0, TOP * 0.25, 0);

// One vertex per cell; cell (x, y) sits at world (x - c, height, y - c).
function gridGeometry() {
  const g = new THREE.BufferGeometry();
  const pos = new Float32Array(N * N * 3), nor = new Float32Array(N * N * 3);
  const c = (N - 1) / 2;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const k = (y * N + x) * 3;
    pos[k] = x - c; pos[k + 2] = y - c; nor[k + 1] = 1;
  }
  const idx = new Uint32Array((N - 1) * (N - 1) * 6);
  let n = 0;
  for (let y = 0; y < N - 1; y++) for (let x = 0; x < N - 1; x++) {
    const a = y * N + x, b = a + 1, d = a + N, e = d + 1;
    idx[n++] = a; idx[n++] = d; idx[n++] = b; idx[n++] = b; idx[n++] = d; idx[n++] = e;
  }
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage));
  g.setAttribute('normal', new THREE.BufferAttribute(nor, 3).setUsage(THREE.DynamicDrawUsage));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  return g;
}

const LIGHT = new THREE.Vector3(-0.55, 0.7, -0.45).normalize();

const terrainMat = new THREE.ShaderMaterial({
  uniforms: { uMaxH: { value: TOP }, uContour: { value: 2.5 * N / 192 }, uLight: { value: LIGHT } },
  vertexShader: `
    attribute float aSoil; attribute float aFert;
    varying float vH, vSoil, vFert; varying vec3 vN;
    void main() {
      vH = position.y; vN = normal; vSoil = aSoil; vFert = aFert;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }`,
  fragmentShader: `
    uniform float uMaxH, uContour; uniform vec3 uLight;
    varying float vH, vSoil, vFert; varying vec3 vN;
    void main() {
      float t = clamp(vH / uMaxH, 0.0, 1.0);
      vec3 low = vec3(0.03, 0.07, 0.18), mid = vec3(0.09, 0.27, 0.58), high = vec3(0.72, 0.83, 0.98);
      vec3 col = t < 0.6 ? mix(low, mid, t / 0.6) : mix(mid, high, pow((t - 0.6) / 0.4, 1.3));
      // Bare rock is a paler slate; fresh flood silt (fertile ground) leans teal.
      float rock = 1.0 - smoothstep(0.05, 0.6, vSoil);
      col = mix(col, vec3(0.42, 0.50, 0.66) * (0.5 + t), rock * 0.45);
      col = mix(col, vec3(0.10, 0.52, 0.55), smoothstep(0.0, 1.5, vFert) * 0.6);
      float d = max(dot(normalize(vN), uLight), 0.0);
      col *= 0.35 + 0.85 * d;
      float c = vH / uContour;
      float line = 1.0 - min(abs(fract(c - 0.5) - 0.5) / fwidth(c), 1.0);
      float major = 1.0 - min(abs(fract(c / 4.0 - 0.5) - 0.5) / fwidth(c / 4.0), 1.0);
      col = mix(col, vec3(0.62, 0.80, 1.0), line * 0.16 + major * 0.22);
      gl_FragColor = vec4(col, 1.0);
    }`,
});

const waterMat = new THREE.ShaderMaterial({
  transparent: true,
  uniforms: { uLight: { value: LIGHT }, uTime: { value: 0 } },
  vertexShader: `
    attribute float aW; attribute float aS;
    varying float vW, vS; varying vec3 vN, vView, vPos;
    void main() {
      vW = aW; vS = aS; vN = normal; vPos = position;
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vView = normalize(cameraPosition - wp.xyz);
      gl_Position = projectionMatrix * viewMatrix * wp;
    }`,
  fragmentShader: `
    uniform vec3 uLight; uniform float uTime;
    varying float vW, vS; varying vec3 vN, vView, vPos;
    void main() {
      if (vW < 0.07) discard;  // the edge follows the smoothly interpolated value, not the triangles
      vec3 n = normalize(vN);
      float depth = smoothstep(0.03, 1.2, vW);
      float fast = clamp(vS / 9.0, 0.0, 1.0);
      vec3 col = mix(vec3(0.35, 0.85, 1.0), vec3(0.10, 0.45, 0.95), depth);
      float ripple = 0.5 + 0.5 * sin(vPos.x * 1.7 + vPos.z * 1.3 - uTime * (2.0 + 6.0 * fast));
      col = mix(col, vec3(0.92, 0.99, 1.0), fast * (0.45 + 0.35 * ripple));
      float spec = pow(max(dot(reflect(-uLight, n), vView), 0.0), 40.0);
      float fres = pow(1.0 - max(dot(n, vView), 0.0), 3.0);
      col += spec * 0.8 + fres * 0.25;
      gl_FragColor = vec4(col, 0.55 + 0.4 * max(depth, fast));
    }`,
});

const terrainGeo = gridGeometry();
terrainGeo.setAttribute('aSoil', new THREE.BufferAttribute(new Float32Array(N * N), 1).setUsage(THREE.DynamicDrawUsage));
terrainGeo.setAttribute('aFert', new THREE.BufferAttribute(new Float32Array(N * N), 1).setUsage(THREE.DynamicDrawUsage));
const waterGeo = gridGeometry();
waterGeo.setAttribute('aW', new THREE.BufferAttribute(new Float32Array(N * N), 1).setUsage(THREE.DynamicDrawUsage));
waterGeo.setAttribute('aS', new THREE.BufferAttribute(new Float32Array(N * N), 1).setUsage(THREE.DynamicDrawUsage));
const terrain = new THREE.Mesh(terrainGeo, terrainMat);
const water = new THREE.Mesh(waterGeo, waterMat);
water.renderOrder = 1;
scene.add(terrain, water);

// Base slab under the map so it reads as a model on a table.
const slab = new THREE.Mesh(new THREE.BoxGeometry(N - 1, 6, N - 1),
  new THREE.MeshBasicMaterial({ color: 0x0a1a3a }));
slab.position.y = -3.05;
scene.add(slab);

const springGroup = new THREE.Group();
scene.add(springGroup);
const springMat = new THREE.MeshBasicMaterial({ color: 0xe8fbff });
const ringMat = new THREE.MeshBasicMaterial({ color: 0x9fe8ff, transparent: true, side: THREE.DoubleSide });

// Clouds: soft discs floating over the map, drawn from the model's cloud list each frame.
const cloudTex = (() => {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.5, 'rgba(255,255,255,0.55)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
})();
const cloudGroup = new THREE.Group();
scene.add(cloudGroup);
const cloudGeo = new THREE.PlaneGeometry(2, 2).rotateX(-Math.PI / 2);
function drawClouds(cs) {
  const c = (N - 1) / 2;
  while (cloudGroup.children.length < cs.length) {
    cloudGroup.add(new THREE.Mesh(cloudGeo, new THREE.MeshBasicMaterial({
      map: cloudTex, transparent: true, depthWrite: false, color: 0xdfeeff })));
  }
  cloudGroup.children.forEach((m, k) => {
    const cl = cs[k];
    m.visible = !!cl;
    if (!cl) return;
    const [x, y, r, power] = cl;
    m.position.set(x - c, TOP + 14 * N / 192, y - c);
    m.scale.setScalar(r * 1.25);
    // fade in and out at the map edge so clouds do not pop
    const edge = Math.min(x, y, N - x, N - y);
    m.material.opacity = 0.11 * Math.min(1, power) * Math.max(0, Math.min(1, (edge + r) / r));
  });
}

// ---- villages: warm lights on the blue ground ----
// Each village is a cluster of small lights (more lights for more people) with a soft glow at its
// centre; roads are faint lines to the nearest neighbouring village. Ruins are a few dim grey dots.
const lightMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  uniforms: { uScale: { value: 1 }, uTime: { value: 0 } },
  vertexShader: `
    attribute float aSize; attribute vec3 aColor; attribute float aSeed;
    uniform float uScale, uTime;
    varying vec3 vColor;
    void main() {
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      float flicker = 0.85 + 0.15 * sin(uTime * (1.5 + aSeed * 2.0) + aSeed * 40.0);
      vColor = aColor * flicker;
      gl_PointSize = aSize * uScale / -mv.z;
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `
    varying vec3 vColor;
    void main() {
      float d = length(gl_PointCoord - 0.5) * 2.0;
      float a = exp(-d * d * 3.5);
      if (a < 0.02) discard;
      gl_FragColor = vec4(vColor * a, a);
    }`,
});
const lightGeo = new THREE.BufferGeometry();
const lights = new THREE.Points(lightGeo, lightMat);
lights.renderOrder = 3;
lights.frustumCulled = false;
const roadMat = new THREE.LineBasicMaterial({ color: 0xffa040, transparent: true, opacity: 0.28, blending: THREE.AdditiveBlending, depthWrite: false });
const roads = new THREE.LineSegments(new THREE.BufferGeometry(), roadMat);
roads.renderOrder = 2;
roads.frustumCulled = false;
scene.add(roads, lights);
let villagesKey = '';

function hash(a, b) { // small deterministic random in 0..1
  let h = Math.imul(a * 374761393 + b * 668265263, 1274126177) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1103515245) >>> 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function drawVillages(list) {
  const key = list.map((v) => v.join(',')).join(';');
  if (key === villagesKey) return;
  villagesKey = key;
  const c = (N - 1) / 2, k = N / 192;
  const pos = [], size = [], col = [], seed = [];
  const ground = (x, y) => groundH[Math.min(N - 1, Math.max(0, Math.round(y))) * N + Math.min(N - 1, Math.max(0, Math.round(x)))];
  for (const [id, x, y, pop, ruin] of list) {
    if (ruin) {
      for (let j = 0; j < 3; j++) {
        const a = hash(id, j) * 6.283, r = hash(id, j + 50) * 1.5 * k;
        const px = x + Math.cos(a) * r, py = y + Math.sin(a) * r;
        pos.push(px - c, ground(px, py) + 0.3, py - c); size.push(2.2); col.push(0.35, 0.42, 0.55); seed.push(hash(id, j + 9));
      }
      continue;
    }
    // centre glow
    pos.push(x - c, ground(x, y) + 0.6, y - c);
    size.push((4 + Math.sqrt(pop) * 1.1) * k); col.push(0.32, 0.15, 0.04); seed.push(hash(id, 99));
    // houses
    const n = Math.max(2, Math.min(36, Math.round(pop / 4)));
    const R = (1 + Math.sqrt(pop) * 0.3) * k;
    for (let j = 0; j < n; j++) {
      const a = hash(id, j) * 6.283, r = Math.sqrt(hash(id, j + 100)) * R;
      const px = x + Math.cos(a) * r, py = y + Math.sin(a) * r;
      pos.push(px - c, ground(px, py) + 0.35, py - c);
      size.push((2.4 + hash(id, j + 200) * 1.6) * k);
      const warm = hash(id, j + 300);
      col.push(1.0, 0.62 + warm * 0.2, 0.25 + warm * 0.15);
      seed.push(hash(id, j + 400));
    }
  }
  lightGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  lightGeo.setAttribute('aSize', new THREE.Float32BufferAttribute(size, 1));
  lightGeo.setAttribute('aColor', new THREE.Float32BufferAttribute(col, 3));
  lightGeo.setAttribute('aSeed', new THREE.Float32BufferAttribute(seed, 1));
  // roads: each living village to its nearest living neighbour within reach, draped on the ground
  const alive = list.filter((v) => !v[4]);
  const seg = [], done = new Set();
  for (const v of alive) {
    let best = null, bd = 30 * k;
    for (const u of alive) {
      if (u === v) continue;
      const d = Math.hypot(u[1] - v[1], u[2] - v[2]);
      if (d < bd) { bd = d; best = u; }
    }
    if (!best) continue;
    const id = v[0] < best[0] ? `${v[0]}-${best[0]}` : `${best[0]}-${v[0]}`;
    if (done.has(id)) continue;
    done.add(id);
    const steps = Math.ceil(bd);
    let px = v[1], py = v[2];
    for (let t = 1; t <= steps; t++) {
      const nx = v[1] + (best[1] - v[1]) * t / steps, ny = v[2] + (best[2] - v[2]) * t / steps;
      seg.push(px - c, ground(px, py) + 0.25, py - c, nx - c, ground(nx, ny) + 0.25, ny - c);
      px = nx; py = ny;
    }
  }
  roads.geometry.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3));
}

// ---- simulation worker ----
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
let groundH = new Float32Array(N * N); // latest ground heights, for tapping
let pending = null;                     // newest snapshot not yet drawn
let springsKey = '';

function useTerrain(t) {
  groundH = t.H;
  const pos = terrainGeo.attributes.position.array;
  for (let i = 0; i < N * N; i++) pos[i * 3 + 1] = t.H[i];
  terrainGeo.attributes.normal.array.set(t.nor);
  terrainGeo.attributes.aSoil.array.set(t.D);
  terrainGeo.attributes.aFert.array.set(t.F);
  for (const k of ['position', 'normal', 'aSoil', 'aFert']) terrainGeo.attributes[k].needsUpdate = true;
  terrainGeo.computeBoundingSphere();
}

function useSnapshot(m) {
  const b = m.b;
  const pos = waterGeo.attributes.position.array;
  for (let i = 0; i < N * N; i++) pos[i * 3 + 1] = b.surf[i];
  waterGeo.attributes.normal.array.set(b.nor);
  waterGeo.attributes.aW.array.set(b.vis);
  waterGeo.attributes.aS.array.set(b.spd);
  for (const k of ['position', 'normal', 'aW', 'aS']) waterGeo.attributes[k].needsUpdate = true;
  if (m.terrain) useTerrain(m.terrain);
  drawClouds(m.clouds);
  drawVillages(m.villages);
  ui.clock.textContent = m.alive ? `${m.year}년 · ${m.season} · 마을 ${m.alive}곳 ${m.people}명` : `${m.year}년 · ${m.season}`;
  const key = m.springs.join(';');
  if (key !== springsKey) { springsKey = key; rebuildSprings(m.springs); }
  // hand the buffers back so the worker can reuse them, and ask for the next picture
  worker.postMessage({ type: 'want', b }, [b.surf.buffer, b.vis.buffer, b.spd.buffer, b.nor.buffer]);
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'world') {
    seed = m.seed;
    useTerrain(m.terrain);
    const u = new URL(location.href);
    u.searchParams.set('seed', seed);
    history.replaceState(null, '', u);
  } else if (m.type === 'terrain') useTerrain(m.terrain);
  else if (m.type === 'progress') ui.clock.textContent = `${m.year}년까지 계산 중`;
  else if (m.type === 'snap') {
    if (pending) worker.postMessage({ type: 'want', b: pending.b }); // drop an undrawn picture
    pending = m;
  }
};

function rebuildSprings(list) {
  springGroup.clear();
  const c = (N - 1) / 2;
  for (const [x, y] of list) {
    const h = groundH[y * N + x];
    const dot = new THREE.Mesh(new THREE.SphereGeometry(1.6, 16, 12), springMat);
    dot.position.set(x - c, h + 1.4, y - c);
    const ring = new THREE.Mesh(new THREE.RingGeometry(2.4, 3.1, 32), ringMat.clone());
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(x - c, h + 0.3, y - c);
    springGroup.add(dot, ring);
  }
}

// ---- UI ----
const ui = {
  fast: document.getElementById('fast'),
  regen: document.getElementById('regen'),
  clock: document.getElementById('clock'),
  hint: document.getElementById('hint'),
};
ui.fast.onclick = () => {
  ui.fast.classList.toggle('on');
  worker.postMessage({ type: 'fast', on: ui.fast.classList.contains('on') });
};
ui.regen.onclick = () => worker.postMessage({ type: 'new', seed: Math.floor(Math.random() * 1e6) });

// A short tap (not a drag) places a spring; tapping an existing spring removes it.
const raycaster = new THREE.Raycaster();
let down = null, pointers = 0;
renderer.domElement.addEventListener('pointerdown', (e) => {
  pointers++;
  down = pointers === 1 ? { x: e.clientX, y: e.clientY, t: performance.now() } : null;
});
const release = (e) => {
  pointers = Math.max(0, pointers - 1);
  if (!down || e.type !== 'pointerup') { down = null; return; }
  const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
  const quick = performance.now() - down.t < 400;
  down = null;
  if (moved < 10 && quick) tapAt(e.clientX, e.clientY);
};
renderer.domElement.addEventListener('pointerup', release);
renderer.domElement.addEventListener('pointercancel', release);

function tapAt(cx, cy) {
  const r = renderer.domElement.getBoundingClientRect();
  const p = new THREE.Vector2(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(p, camera);
  const hit = raycaster.intersectObject(terrain)[0];
  if (!hit) return;
  const c = (N - 1) / 2;
  const x = Math.round(hit.point.x + c), y = Math.round(hit.point.z + c);
  if (x < 2 || y < 2 || x > N - 3 || y > N - 3) return;
  worker.postMessage({ type: 'spring', x, y });
  ui.hint.classList.add('gone');
}

function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h);
  // point sizes are in world units: scale by the drawing height so they match the ground
  lightMat.uniforms.uScale.value = h * dpr / (2 * Math.tan(THREE.MathUtils.degToRad(42 / 2)));
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();

function frameCamera() {
  // Portrait screens need to stand farther back to fit the map's width.
  if (camera.aspect < 1) {
    // Look down more steeply on a tall screen: the map then fills the height instead of the width.
    // Distance at which the map's width fits the narrow horizontal field of view.
    const halfFov = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
    const dist = (N * 0.5) / halfFov;
    camera.position.set(0, dist * 0.72, dist * 0.69);
  } else {
    const dist = N * 1.15;
    camera.position.set(dist * 0.35, dist * 0.62, dist * 0.7);
  }
  controls.update();
}

frameCamera();
// ?zoom=1.5 moves the camera closer (posters); ?clean hides the buttons and text.
if (params.has('zoom')) {
  const z = +params.get('zoom') || 1;
  camera.position.sub(controls.target).divideScalar(z).add(controls.target);
  controls.update();
}
if (params.has('clean')) document.body.classList.add('clean');

// ?years=30 runs 30 years before showing; ?demo=3 puts 3 springs on high ground.
worker.postMessage({ type: 'init', N, seed, years: +(params.get('years') || 0) });
if (params.has('demo')) {
  worker.postMessage({ type: 'demo', count: +params.get('demo') || 3 });
  ui.hint.classList.add('gone');
}

// ?perf logs frames per second and simulated years per minute to the console.
const perf = params.has('perf') ? { t: performance.now(), frames: 0, year: 0 } : null;
let frame = 0;
renderer.setAnimationLoop((now) => {
  const t0 = performance.now();
  if (pending) { const m = pending; pending = null; useSnapshot(m); }
  const t1 = performance.now();
  waterMat.uniforms.uTime.value = now / 1000;
  lightMat.uniforms.uTime.value = now / 1000;
  const pulse = 1 + 0.35 * Math.sin(now / 300);
  springGroup.children.forEach((m, i) => {
    if (i % 2) { m.scale.setScalar(pulse); m.material.opacity = 1.3 - pulse * 0.7; }
  });
  controls.update();
  renderer.render(scene, camera);
  frame++;
  if (perf) {
    perf.frames++;
    perf.snapMs = (perf.snapMs || 0) + (t1 - t0);
    perf.drawMs = (perf.drawMs || 0) + (performance.now() - t1);
    if (now - perf.t > 3000) {
      const y = parseInt(ui.clock.textContent) || 0;
      console.log(`perf fps ${(perf.frames * 1000 / (now - perf.t)).toFixed(1)} years/min ${((y - perf.year) * 60000 / (now - perf.t)).toFixed(1)} N ${N} snap ${(perf.snapMs / perf.frames).toFixed(1)}ms draw ${(perf.drawMs / perf.frames).toFixed(1)}ms`);
      perf.t = now; perf.frames = 0; perf.year = y; perf.snapMs = 0; perf.drawMs = 0;
    }
  }
});
