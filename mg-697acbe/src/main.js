import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { World, HEIGHT } from './sim.js';

const params = new URLSearchParams(location.search);
const N = +(params.get('n') || 192);
let seed = +(params.get('seed') || Math.floor(Math.random() * 1e6));
const DT = 0.05, SUBSTEPS = 4;

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: params.has('shot') });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
document.getElementById('stage').appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x040a18);
const camera = new THREE.PerspectiveCamera(42, 1, 0.5, N * 6);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.47;
controls.minDistance = N * 0.25;
controls.maxDistance = N * 5;
controls.target.set(0, HEIGHT * 0.25, 0);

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

// Normals straight from the height grid (central differences); cheaper than three's general version.
function writeNormals(nor, h) {
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = y * N + x;
    const gx = h(x < N - 1 ? i + 1 : i) - h(x > 0 ? i - 1 : i);
    const gy = h(y < N - 1 ? i + N : i) - h(y > 0 ? i - N : i);
    const l = Math.hypot(gx, 2, gy);
    nor[i * 3] = -gx / l; nor[i * 3 + 1] = 2 / l; nor[i * 3 + 2] = -gy / l;
  }
}

const LIGHT = new THREE.Vector3(-0.55, 0.7, -0.45).normalize();

const terrainMat = new THREE.ShaderMaterial({
  uniforms: { uMaxH: { value: HEIGHT }, uContour: { value: 2.5 }, uLight: { value: LIGHT } },
  vertexShader: `
    varying float vH; varying vec3 vN;
    void main() { vH = position.y; vN = normal; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: `
    uniform float uMaxH, uContour; uniform vec3 uLight;
    varying float vH; varying vec3 vN;
    void main() {
      float t = clamp(vH / uMaxH, 0.0, 1.0);
      vec3 low = vec3(0.03, 0.07, 0.18), mid = vec3(0.09, 0.27, 0.58), high = vec3(0.72, 0.83, 0.98);
      vec3 col = t < 0.6 ? mix(low, mid, t / 0.6) : mix(mid, high, pow((t - 0.6) / 0.4, 1.3));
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
      if (vW < 0.07) discard;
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

let world;

function uploadTerrain() {
  const pos = terrainGeo.attributes.position.array, H = world.H;
  for (let i = 0; i < N * N; i++) pos[i * 3 + 1] = H[i];
  writeNormals(terrainGeo.attributes.normal.array, (i) => H[i]);
  terrainGeo.attributes.position.needsUpdate = true;
  terrainGeo.attributes.normal.needsUpdate = true;
  terrainGeo.computeBoundingSphere();
}

function uploadWater() {
  const pos = waterGeo.attributes.position.array, aW = waterGeo.attributes.aW.array, aS = waterGeo.attributes.aS.array;
  const { H, W, U, V } = world;
  for (let i = 0; i < N * N; i++) {
    const w = W[i];
    // Dry cells sink just under the ground, so the shoreline is where water meets terrain.
    pos[i * 3 + 1] = w > 0.03 ? H[i] + w : H[i] - 0.4;
    aW[i] = w;
    aS[i] = w > 0.03 ? Math.hypot(U[i], V[i]) : 0;
  }
  writeNormals(waterGeo.attributes.normal.array, (i) => H[i] + W[i]);
  for (const k of ['position', 'normal', 'aW', 'aS']) waterGeo.attributes[k].needsUpdate = true;
}

function rebuildSprings() {
  springGroup.clear();
  const c = (N - 1) / 2;
  for (const s of world.springs) {
    const h = world.H[s.y * N + s.x];
    const dot = new THREE.Mesh(new THREE.SphereGeometry(1.6, 16, 12), springMat);
    dot.position.set(s.x - c, h + 1.4, s.y - c);
    const ring = new THREE.Mesh(new THREE.RingGeometry(2.4, 3.1, 32), ringMat.clone());
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(s.x - c, h + 0.3, s.y - c);
    springGroup.add(dot, ring);
  }
}

function newWorld(s) {
  seed = s;
  world = new World(N, seed);
  world.rain = ui.rain.classList.contains('on');
  world.erosion = ui.erosion.classList.contains('on');
  uploadTerrain();
  uploadWater();
  rebuildSprings();
  const u = new URL(location.href);
  u.searchParams.set('seed', seed);
  history.replaceState(null, '', u);
}

// ---- UI ----
const ui = {
  rain: document.getElementById('rain'),
  erosion: document.getElementById('erosion'),
  drain: document.getElementById('drain'),
  regen: document.getElementById('regen'),
  hint: document.getElementById('hint'),
};
ui.rain.onclick = () => { ui.rain.classList.toggle('on'); world.rain = ui.rain.classList.contains('on'); };
ui.erosion.onclick = () => { ui.erosion.classList.toggle('on'); world.erosion = ui.erosion.classList.contains('on'); };
ui.drain.onclick = () => { world.reset(); uploadWater(); };
ui.regen.onclick = () => newWorld(Math.floor(Math.random() * 1e6));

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
  const near = world.springs.findIndex((s) => Math.hypot(s.x - x, s.y - y) < 4);
  if (near >= 0) world.springs.splice(near, 1);
  else if (world.springs.length < 12) world.addSpring(x, y);
  rebuildSprings();
  ui.hint.classList.add('gone');
}

function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h);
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

newWorld(seed);
frameCamera();
// ?zoom=1.5 moves the camera closer (posters); ?clean hides the buttons and text.
if (params.has('zoom')) {
  const z = +params.get('zoom') || 1;
  camera.position.sub(controls.target).divideScalar(z).add(controls.target);
  controls.update();
}
if (params.has('clean')) document.body.classList.add('clean');

// Demo and screenshot options: ?demo=3 puts 3 springs on high ground, ?ff=40 runs 40 seconds first.
if (params.has('demo')) {
  for (const s of world.pickHighSpots(+params.get('demo') || 3)) world.addSpring(s.x, s.y);
  rebuildSprings();
  ui.hint.classList.add('gone');
}
if (params.has('ff')) {
  const steps = Math.round(+params.get('ff') / DT);
  for (let k = 0; k < steps; k++) world.step(DT);
  if (world.terrainDirty) { uploadTerrain(); world.terrainDirty = false; }
  rebuildSprings();
}

let frame = 0, last = performance.now();
renderer.setAnimationLoop((now) => {
  const elapsed = Math.min(0.1, (now - last) / 1000);
  last = now;
  // Simulation time runs faster than real time so a river reaches the sea in seconds.
  const sub = elapsed > 0.03 ? SUBSTEPS : Math.max(2, Math.round(SUBSTEPS * elapsed / 0.0167));
  for (let k = 0; k < sub; k++) world.step(DT);
  uploadWater();
  if (world.terrainDirty && frame % 10 === 0) { uploadTerrain(); world.terrainDirty = false; }
  waterMat.uniforms.uTime.value = now / 1000;
  const pulse = 1 + 0.35 * Math.sin(now / 300);
  springGroup.children.forEach((m, i) => {
    if (i % 2) { m.scale.setScalar(pulse); m.material.opacity = 1.3 - pulse * 0.7; }
  });
  controls.update();
  renderer.render(scene, camera);
  frame++;
});
