import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { peakHeight } from './sim.js';
import { TEXT, storyLine, pickLang } from './i18n.js';

const params = new URLSearchParams(location.search);
let lang = pickLang(params);
let T = TEXT[lang];
// Phones get a coarser grid (about a third of the work per step); the map keeps the same shape,
// and the model works in real lengths, so rivers and villages behave alike on every grid.
const phone = matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 900;
const N = +(params.get('n') || (phone ? 144 : 256));
const TOP = peakHeight(N);
let seed = +(params.get('seed') || Math.floor(Math.random() * 1e6));

const dpr = Math.min(devicePixelRatio, 2);
const renderer = new THREE.WebGLRenderer({ antialias: dpr < 2, alpha: true, preserveDrawingBuffer: params.has('shot') });
renderer.setPixelRatio(dpr);
document.getElementById('stage').appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x040a18);
const camera = new THREE.PerspectiveCamera(42, 1, 0.5, N * 6);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.47;
controls.minDistance = N * 0.06; // close enough to see the houses of a village
controls.maxDistance = N * 5;
controls.target.set(0, TOP * 0.25, 0);

// ---- drawing finer than the simulation ----
// The model runs on an N x N grid; the picture is drawn on a mesh R times finer. The grids go to
// the GPU as small float textures, and the vertex shaders read them: ground heights are joined with
// smooth Catmull-Rom curves (and their slopes come from the same curves), soil, silt and water are
// blended linearly, and steep or high ground gets small crags from noise. So ridges and river banks
// are curves instead of grid steps, and the CPU no longer rewrites vertices every frame.
// (a fine grid needs less: 256 x 2 is already about as many points as 192 x 3)
const R = +(params.get('r') || (phone || N >= 224 ? 2 : 3));
const C = (N - 1) / 2;
function fineMesh() {
  const M = (N - 1) * R + 1;
  const pos = new Float32Array(M * M * 3);
  for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
    const k = (y * M + x) * 3;
    pos[k] = x / R - C; pos[k + 2] = y / R - C;
  }
  const idx = new Uint32Array((M - 1) * (M - 1) * 6);
  let n = 0;
  for (let y = 0; y < M - 1; y++) for (let x = 0; x < M - 1; x++) {
    const a = y * M + x, b = a + 1, d = a + M, e = d + 1;
    idx[n++] = a; idx[n++] = d; idx[n++] = b; idx[n++] = b; idx[n++] = d; idx[n++] = e;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  return g;
}
function gridTexture() {
  const t = new THREE.DataTexture(new Float32Array(N * N), N, N, THREE.RedFormat, THREE.FloatType);
  t.minFilter = t.magFilter = THREE.NearestFilter;
  t.needsUpdate = true;
  return t;
}
const tex = { H: gridTexture(), D: gridTexture(), F: gridTexture(), T: gridTexture(), field: gridTexture(), works: gridTexture(), trace: gridTexture(), dep: gridTexture(), vis: gridTexture(), spd: gridTexture() };
function setGrid(t, data) { t.image.data.set(data); t.needsUpdate = true; }
const gridUniforms = {
  tH: { value: tex.H }, tSoil: { value: tex.D }, tFert: { value: tex.F }, tTree: { value: tex.T }, tField: { value: tex.field }, tWorks: { value: tex.works }, tTrace: { value: tex.trace },
  tDep: { value: tex.dep }, tVis: { value: tex.vis }, tSpd: { value: tex.spd },
  uN: { value: N }, uC: { value: C }, uTop: { value: TOP }, uDetail: { value: 0.35 * N / 192 },
};
const NOISE = `
  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
  }`;
const GRID = NOISE + `
  uniform sampler2D tH, tSoil, tFert, tTree, tField, tWorks, tTrace, tDep, tVis, tSpd;
  uniform float uN, uC, uTop, uDetail;
  float fetchG(sampler2D t, ivec2 p) { return texelFetch(t, clamp(p, ivec2(0), ivec2(int(uN) - 1)), 0).r; }
  float lin(sampler2D t, vec2 g) {
    vec2 b = floor(g), f = g - b; ivec2 i = ivec2(b);
    return mix(mix(fetchG(t, i), fetchG(t, i + ivec2(1, 0)), f.x), mix(fetchG(t, i + ivec2(0, 1)), fetchG(t, i + ivec2(1, 1)), f.x), f.y);
  }
  vec4 crW(float t) { float t2 = t * t, t3 = t2 * t;
    return vec4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2); }
  vec4 crD(float t) { float t2 = t * t;
    return vec4(-1.5 * t2 + 2.0 * t - 0.5, 4.5 * t2 - 5.0 * t, -4.5 * t2 + 4.0 * t + 0.5, 1.5 * t2 - t); }
  // Catmull-Rom height and its slope from the same 16 samples: x = height, y = d/dx, z = d/dz
  vec3 groundCurve(vec2 g) {
    vec2 b = floor(g), f = g - b; ivec2 i = ivec2(b);
    vec4 wx = crW(f.x), wy = crW(f.y), dx = crD(f.x), dy = crD(f.y);
    vec3 s = vec3(0.0);
    for (int y = 0; y < 4; y++) {
      vec4 row = vec4(fetchG(tH, i + ivec2(-1, y - 1)), fetchG(tH, i + ivec2(0, y - 1)),
                      fetchG(tH, i + ivec2(1, y - 1)), fetchG(tH, i + ivec2(2, y - 1)));
      float rw = dot(row, wx), rd = dot(row, dx);
      s += vec3(rw * wy[y], rd * wy[y], rw * dy[y]);
    }
    return s;
  }
  float crag(vec2 g) { return vnoise(g * 0.8) * 0.5 + vnoise(g * 1.9 + 7.3) * 0.32 + vnoise(g * 4.1 + 3.1) * 0.18 - 0.5; }
  // ground height with crags on steep or high ground, none where water is drawn
  vec4 groundAt(vec2 g, out float soil, out float fert) {
    vec3 c = groundCurve(g);
    soil = lin(tSoil, g) * 192.0 / uN; fert = lin(tFert, g); // soil in reference-grid cells
    float slope = length(c.yz);
    float rocky = max(smoothstep(0.4, 1.1, slope), smoothstep(0.55, 0.9, c.x / uTop));
    rocky = max(rocky, 1.0 - smoothstep(0.012, 0.04, soil));
    float amp = uDetail * rocky * (1.0 - smoothstep(0.0, 0.08, lin(tVis, g)));
    float e = 0.15;
    float n0 = crag(g), nx = crag(g + vec2(e, 0.0)), nz = crag(g + vec2(0.0, e));
    return vec4(c.x + amp * n0, c.y + amp * (nx - n0) / e, c.z + amp * (nz - n0) / e, rocky);
  }`;
// Both looks share these vertex shaders; only the colouring differs.
const TERRAIN_VS = GRID + `
  varying float vH, vSoil, vFert, vTree, vWet, vField, vWorks, vTrace, vCav, vDist; varying vec3 vN; varying vec2 vXZ;
  void main() {
    vec2 g = position.xz + uC;
    // cavity: how far this point lies below the ground about two cells around it
    // (hollows and valley floors darker, ridges lighter), so the relief reads crisply
    float around = (lin(tH, g + vec2(2.0, 0.0)) + lin(tH, g - vec2(2.0, 0.0)) + lin(tH, g + vec2(0.0, 2.0)) + lin(tH, g - vec2(0.0, 2.0))) * 0.25;
    vCav = clamp((around - lin(tH, g)) / (uTop * 0.03), -1.0, 1.0);
    vTree = lin(tTree, g);
    vTrace = lin(tTrace, g);
    vWorks = lin(tWorks, g);
    vField = lin(tField, g);
    vWet = lin(tVis, g);
    float soil, fert;
    vec4 h = groundAt(g, soil, fert);
    vec3 p = vec3(position.x, h.x, position.z);
    vH = h.x; vSoil = soil; vFert = fert; vXZ = position.xz;
    vN = normalize(vec3(-h.y, 1.0, -h.z));
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    vDist = length(mv.xyz);
    gl_Position = projectionMatrix * mv;
  }`;
const WATER_VS = GRID + `
  varying float vW, vS, vDist; varying vec3 vN, vView, vPos;
  void main() {
    vec2 g = position.xz + uC;
    // The water surface is a level, joined in straight lines between cells, so a pond is flat and
    // a river only tilts along its course. The curved ground then rises through it at the banks,
    // which is where the shore appears.
    float e = 0.5;
    float l0 = lin(tH, g) + lin(tDep, g);
    float lx = lin(tH, g + vec2(e, 0.0)) + lin(tDep, g + vec2(e, 0.0));
    float lz = lin(tH, g + vec2(0.0, e)) + lin(tDep, g + vec2(0.0, e));
    vec3 p = vec3(position.x, l0, position.z);
    vW = lin(tVis, g); vS = lin(tSpd, g); vPos = p;
    vN = normalize(vec3(-(lx - l0) / e, 1.0, -(lz - l0) / e));
    vec4 wp = modelMatrix * vec4(p, 1.0);
    vView = normalize(cameraPosition - wp.xyz);
    vec4 mv = viewMatrix * wp;
    vDist = length(mv.xyz);
    gl_Position = projectionMatrix * mv;
  }`;

const LIGHT = new THREE.Vector3(-0.55, 0.7, -0.45).normalize();
// the sun's direction moves a shadow this far sideways for each unit of height
const SUN_SHIFT = new THREE.Vector2(-LIGHT.x / LIGHT.y, -LIGHT.z / LIGHT.y);

const terrainMat = new THREE.ShaderMaterial({
  uniforms: { ...gridUniforms, uMaxH: { value: TOP }, uContour: { value: 2.5 * N / 192 }, uLight: { value: LIGHT } },
  vertexShader: TERRAIN_VS,
  fragmentShader: `
    uniform float uMaxH, uContour; uniform vec3 uLight;
    varying float vH, vSoil, vFert, vTree, vWorks, vTrace, vWet; varying vec3 vN;
    void main() {
      float t = clamp(vH / uMaxH, 0.0, 1.0);
      vec3 low = vec3(0.03, 0.07, 0.18), mid = vec3(0.09, 0.27, 0.58), high = vec3(0.72, 0.83, 0.98);
      vec3 col = t < 0.6 ? mix(low, mid, t / 0.6) : mix(mid, high, pow((t - 0.6) / 0.4, 1.3));
      // forest is a deeper, greener shade; cleared land stays the plain map blue
      col = mix(col, col * vec3(0.55, 0.85, 0.75), vTree * 0.6);
      // old river courses as faint pale lines
      col = mix(col, vec3(0.45, 0.65, 0.85), smoothstep(0.12, 0.6, vTrace) * (1.0 - smoothstep(0.02, 0.12, vWet)) * 0.35);
      // levees and weirs as bright lines on the map
      col = mix(col, vec3(1.0, 0.78, 0.45), smoothstep(0.3, 0.8, vWorks) * 0.7);
      // Bare rock is a paler slate; fresh flood silt (fertile ground) leans teal.
      float rock = 1.0 - smoothstep(0.01, 0.06, vSoil);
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
  polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -4,
  uniforms: { ...gridUniforms, uLight: { value: LIGHT }, uTime: { value: 0 } },
  vertexShader: WATER_VS,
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

// ---- natural look ----
// A simplified realistic landscape, all worked out from the data on the fly: meadow on low gentle
// ground, forest higher up, alpine grass, grey rock on steep slopes and where the soil is thin,
// snow above a snowline that drops in winter, lusher green on fresh flood silt, a light haze with
// distance. A little value noise breaks up flat colour.
const SKY = new THREE.Color(0xdce9ef);
const naturalTerrainMat = new THREE.ShaderMaterial({
  uniforms: {
    ...gridUniforms, uMaxH: { value: TOP }, uSnow: { value: 0.8 }, uLight: { value: LIGHT }, uSky: { value: SKY },
    uFog: { value: new THREE.Vector2(N * 1.1, N * 3.2) }, uScale: { value: 192 / N },
    tObjShadow: { value: null }, tRoad: { value: null },
  },
  vertexShader: TERRAIN_VS,
  fragmentShader: NOISE + `
    uniform float uMaxH, uSnow, uScale, uN, uC; uniform vec3 uLight, uSky; uniform vec2 uFog;
    uniform sampler2D tObjShadow, tRoad;
    varying float vH, vSoil, vFert, vTree, vWet, vField, vWorks, vTrace, vCav, vDist; varying vec3 vN; varying vec2 vXZ;
    void main() {
      vec3 n = normalize(vN);
      float t = clamp(vH / uMaxH, 0.0, 1.0);
      float slope = 1.0 - n.y;                       // 0 flat, ~0.3 at 45 degrees
      // fine bumps in the shading on rough ground, smaller than the mesh can show
      vec2 fq = vXZ * uScale * 1.3;
      float b0 = vnoise(fq), bx = vnoise(fq + vec2(0.3, 0.0)), bz = vnoise(fq + vec2(0.0, 0.3));
      float rough = smoothstep(0.15, 0.4, slope) + (1.0 - smoothstep(0.012, 0.04, vSoil));
      float near = 1.0 - smoothstep(uFog.x * 0.5, uFog.x * 1.2, vDist); // fade before it shimmers
      n = normalize(n + vec3(b0 - bx, 0.0, b0 - bz) * 0.6 * min(rough, 1.0) * near);
      // forest canopy: a lumpy texture of tree crowns, also only up close
      vec2 cq = vXZ * uScale * 1.1;
      float c0 = vnoise(cq), cx = vnoise(cq + vec2(0.35, 0.0)), cz = vnoise(cq + vec2(0.0, 0.35));
      float canopy = smoothstep(0.45, 0.85, vTree);
      n = normalize(n + vec3(c0 - cx, 0.0, c0 - cz) * 0.1 * canopy * near);
      vec2 q = vXZ * uScale;
      float nz = vnoise(q * 0.12) * 0.6 + vnoise(q * 0.5) * 0.4;
      vec3 meadow = vec3(0.70, 0.80, 0.50), lush = vec3(0.50, 0.72, 0.36);
      vec3 forest = vec3(0.47, 0.65, 0.39), alpine = vec3(0.63, 0.66, 0.52);
      vec3 rock = vec3(0.60, 0.57, 0.52), snow = vec3(0.97, 0.98, 1.0);
      // open ground: meadow low down, alpine grass higher; fresh flood silt is lusher
      vec3 col = mix(meadow, alpine, smoothstep(0.45, 0.7, t + (nz - 0.5) * 0.08));
      col = mix(col, lush, smoothstep(0.0, 1.0, vFert) * 0.7);
      // forest where the model has it: darker green, a little patchy
      // (no autumn colour: at a year every few seconds it flashed on and off like orange stains)
      vec3 woods = forest * (0.9 + c0 * 0.16);
      // a crisp, ragged forest edge: a narrow cut-off shifted by fine noise, anti-aliased to a pixel
      float edgeN = vnoise(q * 1.7) * 0.6 + vnoise(q * 4.3) * 0.4;
      // no forest under water that is drawn (a flood, a new lake): the trees stop at the shore
      float fv = vTree + (nz - 0.5) * 0.3 + (edgeN - 0.5) * 0.35 - smoothstep(0.03, 0.08, vWet) * 1.5;
      float fw = max(fwidth(fv), 0.01);
      float inWoods = smoothstep(0.5 - fw, 0.5 + fw, fv);
      // the canopy up close: clumps of crowns with darker gaps, in a few tones of green. (Round
      // crowns each lit on the sun side, packed close, looked like blisters up close.)
      float canopyShade = 1.0;
      if (inWoods > 0.0) {
        vec2 tq = vXZ * uScale * 1.6;
        float cl = vnoise(tq) * 0.55 + vnoise(tq * 2.3 + 4.1) * 0.3 + vnoise(tq * 5.1 + 1.7) * 0.15;
        canopyShade = mix(1.0, 0.74 + 0.36 * smoothstep(0.25, 0.75, cl), near);
        woods *= mix(vec3(1.0), vec3(0.9, 1.05, 0.94), smoothstep(0.45, 0.8, vnoise(tq * 0.37 + 9.0)) * near);
      }
      col = mix(col, woods * canopyShade, inWoods);
      // farmland around villages: a patchwork of plots, each with its own crop and furrow direction
      float fld = smoothstep(0.15, 0.55, vField);
      if (fld > 0.0) {
        vec2 bq = vXZ * uScale / 1.4;
        vec2 plot = floor(bq);
        float r1 = hash(plot), r2 = hash(plot + 7.13);
        float fa = r1 * 3.1416;
        float furrow = 0.5 + 0.5 * sin(dot(vXZ * uScale, vec2(cos(fa), sin(fa))) * 11.0);
        vec3 crop = r2 < 0.35 ? vec3(0.83, 0.76, 0.43) : r2 < 0.7 ? vec3(0.60, 0.73, 0.37) : vec3(0.71, 0.77, 0.45);
        crop *= 0.9 + 0.13 * furrow * near;
        vec2 fb = abs(fract(bq) - 0.5);
        crop *= 1.0 - 0.18 * smoothstep(0.44, 0.5, max(fb.x, fb.y)) * near; // hedges between plots
        col = mix(col, crop, fld * 0.9);
      }
      float rk = smoothstep(0.3, 0.5, slope + (nz - 0.5) * 0.15);
      rk = max(rk, (1.0 - smoothstep(0.012, 0.04, vSoil)) * 0.85);
      rk = max(rk, smoothstep(0.7, 0.92, t) * 0.6);
      col = mix(col, rock * (0.88 + nz * 0.24), rk);
      float sn = smoothstep(uSnow, uSnow + 0.05, t + (nz - 0.5) * 0.08) * (1.0 - smoothstep(0.42, 0.62, slope));
      col = mix(col, snow, sn);
      // an old river course the water has left: a darker, damp-meadow strip
      float old = smoothstep(0.12, 0.6, vTrace) * (1.0 - smoothstep(0.02, 0.12, vWet));
      col = mix(col, col * vec3(0.80, 0.90, 0.82), old * 0.7);
      // works built by villages: an earth levee (1) is a pale grassy bank, a weir (2) grey stone
      float lev = smoothstep(0.3, 0.8, vWorks) * (1.0 - smoothstep(1.2, 1.6, vWorks));
      float dam = smoothstep(1.3, 1.8, vWorks);
      col = mix(col, vec3(0.70, 0.72, 0.50), lev * 0.75);
      col = mix(col, vec3(0.62, 0.61, 0.58), dam * 0.9);
      // a dirt track (see buildRoads): worn earth with a little grain
      float road = texture2D(tRoad, (vXZ + uC) / (uN - 1.0)).a;
      if (road > 0.01) {
        vec3 dirt = vec3(0.66, 0.58, 0.45) * (0.88 + 0.22 * vnoise(vXZ * uScale * 30.0));
        col = mix(col, dirt, smoothstep(0.05, 0.6, road) * 0.9);
      }
      // ground along the water is damp: darker and a little greener, so the shore blends in
      col *= mix(vec3(1.0), vec3(0.86, 0.91, 0.87), smoothstep(0.02, 0.2, vWet));
      float d = max(dot(n, uLight), 0.0);
      vec3 lit = col * (0.46 + 0.72 * d) + vec3(0.03, 0.05, 0.08) * n.y;
      lit *= 0.95 + nz * 0.1;
      lit *= 1.0 - 0.22 * clamp(vCav, 0.0, 1.0) + 0.08 * clamp(-vCav, 0.0, 1.0);
      lit *= 1.0 - 0.6 * texture2D(tObjShadow, (vXZ + uC) / (uN - 1.0)).a;  // shadows of houses
      float haze = smoothstep(uFog.x, uFog.y, vDist);
      gl_FragColor = vec4(mix(lit, uSky, haze * 0.35), 1.0);
    }`,
});
const naturalWaterMat = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  // water lying almost on the ground wins the depth test instead of flickering with it
  polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -4,
  uniforms: { ...gridUniforms, uLight: { value: LIGHT }, uTime: { value: 0 }, uSky: { value: SKY }, uFog: { value: new THREE.Vector2(N * 1.1, N * 3.2) } },
  vertexShader: WATER_VS,
  fragmentShader: NOISE + `
    uniform vec3 uLight, uSky; uniform float uTime, uN; uniform vec2 uFog;
    varying float vW, vS, vDist; varying vec3 vN, vView, vPos;
    // a ripple height: two layers of smooth noise drifting different ways, so there is no
    // repeating pattern (sines along x and z made a grid of bright dots on open water)
    float ripple(vec2 p, float t) {
      return vnoise(p + vec2(t * 0.31, t * 0.17)) + 0.55 * vnoise(p * 2.3 + vec2(-t * 0.23, t * 0.41) + 5.1);
    }
    void main() {
      if (vW < 0.04) discard;
      vec3 n = normalize(vN);
      // small moving ripples in the shading only, about the same size in metres on any grid,
      // fading out with distance before they shimmer
      float t = uTime * 0.6;
      vec2 rp = vPos.xz * 1.1 * 192.0 / uN;
      float e = 0.2, r0 = ripple(rp, t);
      vec2 grad = vec2(ripple(rp + vec2(e, 0.0), t) - r0, ripple(rp + vec2(0.0, e), t) - r0) / e;
      float rnear = 1.0 - smoothstep(uFog.x * 0.3, uFog.x * 1.1, vDist);
      n = normalize(n - vec3(grad.x, 0.0, grad.y) * 0.05 * (0.35 + 0.65 * rnear));
      float depth = smoothstep(0.05, 0.6, vW);
      float fast = clamp(vS / 9.0, 0.0, 1.0);
      vec3 col = mix(vec3(0.33, 0.58, 0.66), vec3(0.17, 0.38, 0.54), depth);
      col = mix(col, vec3(0.70, 0.80, 0.80), fast * 0.18);
      float spec = pow(max(dot(reflect(-uLight, n), vView), 0.0), 80.0);
      float fres = pow(1.0 - max(dot(n, vView), 0.0), 4.0);
      col = mix(col, uSky * 0.95, fres * 0.5) + spec * 0.35;
      float haze = smoothstep(uFog.x, uFog.y, vDist);
      // a crisp edge (about a pixel wide whatever the distance) with a thin light rim where it
      // meets the land; shallow water still lets the ground show through
      float ew = max(fwidth(vW), 0.004);
      float a = smoothstep(0.07 - ew, 0.07 + ew, vW) * (0.78 + 0.2 * depth);
      float rim = 1.0 - smoothstep(0.07 + ew, 0.07 + ew * 3.0, vW);
      col = mix(col, vec3(0.86, 0.93, 0.95), rim * 0.25);
      gl_FragColor = vec4(mix(col, uSky, haze * 0.35), a);
    }`,
});

const mesh = fineMesh();
const terrain = new THREE.Mesh(mesh, terrainMat);
const water = new THREE.Mesh(mesh, waterMat);
terrain.frustumCulled = water.frustumCulled = false; // heights come from the GPU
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
      map: cloudTex, transparent: true, depthWrite: false, color: 0xffffff })));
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
    m.material.color.setHex(cloudLook[0]);
    m.material.opacity = cloudLook[1] * Math.min(1, power) * Math.max(0, Math.min(1, (edge + r) / r));
  });
}

// ---- villages: warm lights on the blue ground ----
// Each village is a cluster of small lights (more lights for more people) with a soft glow at its
// centre; roads are faint lines to the nearest neighbouring village. Ruins are a few dim grey dots.
const lightMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  uniforms: { uScale: { value: 1 }, uTime: { value: 0 }, uDay: { value: 0 } },
  vertexShader: `
    attribute float aSize; attribute vec3 aColor; attribute float aSeed; attribute float aKind;
    attribute vec3 aRoof; attribute float aFoot;
    uniform float uScale, uTime, uDay;
    varying vec3 vColor; varying float vKind;
    void main() {
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      float flicker = 0.85 + 0.15 * sin(uTime * (1.5 + aSeed * 2.0) + aSeed * 40.0);
      // by day a house seen from afar is a dot in its own roof colour, about its own size, where
      // the little house stands when seen up close
      vColor = uDay > 0.5 ? aRoof : aColor * flicker;
      vKind = aKind;
      gl_PointSize = (uDay > 0.5 ? aFoot : aSize) * uScale / -mv.z;
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `
    uniform float uDay;
    varying vec3 vColor; varying float vKind;
    void main() {
      float d = length(gl_PointCoord - 0.5) * 2.0;
      if (uDay > 0.5) {
        if (vKind > 0.5 && vKind < 1.5) discard;      // no glow by day
        if (d > 0.8) discard;
        gl_FragColor = vec4(vColor * (1.0 - 0.25 * d), 1.0);
        return;
      }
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

let waterSeen = new Float32Array(N * N); // latest drawn water (visibility), for houses and roads

// ---- shadows of houses and trees on the ground ----
// Drawn into a texture over the whole map (4 texels a cell, at most 1024 across) whenever the
// houses or the near trees change, and the ground shader darkens by it, so the shadows lie on the
// slopes exactly. A house casts its footprint swept away from the sun as far as its height
// reaches (several faint copies, so the shadow is darkest at the wall); a tree casts a soft round
// shadow of its crown, plus a little dark at its foot.
const SH_S = Math.min(1024, 4 * N);
const shadowCanvas = document.createElement('canvas');
shadowCanvas.width = shadowCanvas.height = SH_S;
const shadowCtx = shadowCanvas.getContext('2d');
const shadowTex = new THREE.CanvasTexture(shadowCanvas);
shadowTex.flipY = false;
const shadowDot = (() => {
  const c = document.createElement('canvas');
  c.width = c.height = 32;
  const g = c.getContext('2d'), gr = g.createRadialGradient(16, 16, 0, 16, 16, 16);
  gr.addColorStop(0, 'rgba(0,0,0,1)'); gr.addColorStop(0.55, 'rgba(0,0,0,0.75)'); gr.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 32, 32);
  return c;
})();
let shadowHomes = [], shadowTrees = [];
naturalTerrainMat.uniforms.tObjShadow.value = shadowTex;
function drawObjectShadows() {
  const ctx = shadowCtx, sc = SH_S / (N - 1);
  ctx.clearRect(0, 0, SH_S, SH_S);
  ctx.fillStyle = 'rgba(0,0,0,0.16)';
  for (const h of shadowHomes) {
    const H = (h.ruin ? 0.3 : 0.9) * h.s;
    for (let t = 0; t <= 4; t++) {
      const f = t / 4;
      ctx.save();
      ctx.translate((h.x + SUN_SHIFT.x * H * f) * sc, (h.y + SUN_SHIFT.y * H * f) * sc);
      ctx.rotate(h.a);
      ctx.fillRect(-0.55 * h.s * sc, -0.4 * h.s * sc, 1.1 * h.s * sc, 0.8 * h.s * sc);
      ctx.restore();
    }
  }
  for (const [x, y, hgt, r] of shadowTrees) {
    const R = r * sc;
    ctx.globalAlpha = 0.45;
    ctx.drawImage(shadowDot, (x + SUN_SHIFT.x * hgt * 0.55) * sc - R, (y + SUN_SHIFT.y * hgt * 0.55) * sc - R, 2 * R, 2 * R);
    ctx.globalAlpha = 0.35;
    ctx.drawImage(shadowDot, x * sc - R * 0.5, y * sc - R * 0.5, R, R);
  }
  ctx.globalAlpha = 1;
  shadowTex.needsUpdate = true;
}

// ---- houses and trees, shaded like the land ----
// One shader for walls, roofs and trees, with the same light, sky light and distance haze as the
// ground, and the surface worked out from the position on the object: lime-plastered walls with
// timber posts and beams, a stone footing, dark lattice windows and a door; roofs in courses of
// tiles (or slates) with seams, or combed thatch, darker at the eaves, with a ridge; tree crowns in
// clumps of leaves, darker underneath and inside, lit through at the edges against the sun, on
// barked trunks. Plain flat colours made them look like toys next to the land.
const objUniforms = { uLight: { value: LIGHT }, uSky: { value: SKY }, uFog: naturalTerrainMat.uniforms.uFog };
function objectMaterial(part) {
  return new THREE.ShaderMaterial({
    defines: { PART: part },
    vertexColors: part === 2,
    side: part === 1 ? THREE.DoubleSide : THREE.FrontSide,
    uniforms: objUniforms,
    vertexShader: `
      #if PART == 1
      attribute float aStyle;
      varying float vStyle;
      #endif
      varying vec3 vN, vLocal, vCol, vView; varying float vDist, vLeaf;
      void main() {
        mat4 im = mat4(1.0);
        #ifdef USE_INSTANCING
        im = instanceMatrix;
        #endif
        vec4 wp = modelMatrix * im * vec4(position, 1.0);
        vN = normalize(mat3(modelMatrix * im) * normal);
        vLocal = position;
        vec3 c = vec3(1.0);
        #ifdef USE_COLOR
        c *= color;
        #endif
        #ifdef USE_INSTANCING_COLOR
        c *= instanceColor;
        #endif
        vCol = c;
        vLeaf = 0.0;
        #if PART == 1
        vStyle = aStyle;
        #endif
        #if PART == 2
        // white vertex colour marks the leaves, tinted per tree; the trunk keeps its bark colour
        vLeaf = step(0.9, color.g);
        #ifdef USE_INSTANCING_COLOR
        vCol = vLeaf > 0.5 ? instanceColor : color;
        #endif
        #endif
        vView = normalize(cameraPosition - wp.xyz);
        vec4 mv = viewMatrix * wp;
        vDist = length(mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: NOISE + `
      uniform vec3 uLight, uSky; uniform vec2 uFog;
      #if PART == 1
      varying float vStyle;
      #endif
      varying vec3 vN, vLocal, vCol, vView; varying float vDist, vLeaf;
      float band(float x, float a, float b) { return step(a, x) * step(x, b); }
      void main() {
        vec3 n = normalize(vN);
        if (!gl_FrontFacing) n = -n;
        vec3 p = vLocal, col = vCol;
        float wrap = 0.0;
        #if PART == 0
          // walls of a box 1 x 0.55 x 0.7 standing on y = 0
          bool front = abs(n.z) > 0.7, side = abs(n.x) > 0.7;
          float u = front ? p.x : p.z;
          col *= 0.94 + 0.1 * vnoise(p.xy * 40.0 + p.z * 17.0);
          vec3 timber = vec3(0.33, 0.24, 0.17);
          float post = front ? max(band(abs(p.x), 0.45, 0.6), band(abs(abs(p.x) - 0.17), 0.0, 0.022))
                             : band(abs(p.z), 0.3, 0.4);
          float beam = max(band(p.y, 0.47, 0.6), band(abs(p.y - 0.3), 0.0, 0.012));
          col = mix(col, timber, max(post, beam) * (side || front ? 1.0 : 0.0));
          col = mix(col, vec3(0.52, 0.5, 0.46) * (0.85 + 0.3 * vnoise(p.xz * 60.0)), band(p.y, -0.1, 0.06));   // stone footing
          if (front) {
            float win = band(p.y, 0.16, 0.3) * band(abs(abs(p.x) - 0.32), 0.0, 0.07);
            float lat = step(0.5, fract(p.x * 70.0)) * step(0.5, fract(p.y * 70.0));
            col = mix(col, mix(vec3(0.16, 0.12, 0.09), vec3(0.62, 0.55, 0.42), lat * 0.5), win);
            col = mix(col, vec3(0.28, 0.2, 0.13), band(p.y, 0.06, 0.36) * band(abs(p.x), 0.0, 0.06) * step(0.0, p.z));   // door
          }
          col *= mix(0.72, 1.0, smoothstep(0.0, 0.18, p.y));      // darker at the foot
          col *= mix(1.0, 0.78, smoothstep(0.42, 0.55, p.y));     // under the eaves
        #elif PART == 1
          // the gable roof: ridge along x at y = 0.9, eaves at y = 0.55, |z| = 0.44
          float down = clamp((0.9 - p.y) / 0.35, 0.0, 1.0);        // 0 at the ridge, 1 at the eave
          if (abs(n.x) > 0.8) { col *= 0.62; }                      // the gable ends
          else if (vStyle > 1.5) {                                  // thatch: combed straw
            float straw = vnoise(vec2(p.x * 55.0, down * 5.0)) * 0.6 + vnoise(vec2(p.x * 140.0, down * 12.0)) * 0.4;
            col *= 0.78 + 0.38 * straw;
            col *= mix(1.0, 0.72, smoothstep(0.82, 1.0, down));
          } else {                                                  // tiles or slates in courses
            float rows = vStyle > 0.5 ? 13.0 : 10.0;
            float rr = down * rows, row = floor(rr), fr = fract(rr);
            float seam = fract(p.x * (vStyle > 0.5 ? 13.0 : 18.0) + row * 0.5);
            float tile = smoothstep(0.0, 0.18, fr) * (0.82 + 0.18 * smoothstep(0.0, 0.1, seam) * smoothstep(1.0, 0.9, seam));
            if (vStyle < 0.5) tile *= 0.9 + 0.1 * sin(seam * 6.2832);   // the curve of round tiles
            col *= (0.7 + 0.32 * tile) * (0.92 + 0.16 * hash(vec2(row, floor(p.x * 18.0 + row * 0.5))));
          }
          col *= mix(0.8, 1.0, smoothstep(0.0, 0.06, down));      // the ridge
        #elif PART == 2
          if (vLeaf > 0.5) {
            float c1 = vnoise(p.xz * 11.0 + p.y * 7.0) * 0.6 + vnoise(vec2(p.x + p.z, p.y) * 24.0) * 0.4;
            col *= 0.66 + 0.5 * c1;                                 // clumps of leaves
            col *= mix(0.62, 1.0, smoothstep(0.25, 0.85, p.y));      // shade low in the crown
            col *= mix(0.75, 1.0, smoothstep(-0.6, 0.5, n.y));       // and underneath
            wrap = 0.35;
          } else {
            col *= 0.8 + 0.3 * vnoise(vec2(atan(p.x, p.z) * 3.0, p.y * 40.0));
          }
        #else
          // a bridge: weathered planks laid across, darker in the gaps
          col = vec3(0.5, 0.39, 0.28) * (0.8 + 0.2 * smoothstep(0.08, 0.16, fract(p.x * 14.0))) * (0.88 + 0.24 * vnoise(p.xz * vec2(14.0, 3.0)));
        #endif
        float d = clamp((dot(n, uLight) + wrap) / (1.0 + wrap), 0.0, 1.0);
        vec3 lit = col * (0.46 + 0.72 * d) + vec3(0.03, 0.05, 0.08) * max(n.y, 0.0);
        #if PART == 2
          // sun through the edges of the leaves when looking toward it
          lit += vCol * 0.35 * pow(1.0 - max(dot(n, vView), 0.0), 2.0) * max(dot(-vView, uLight), 0.0) * vLeaf;
        #endif
        float haze = smoothstep(uFog.x, uFog.y, vDist);
        gl_FragColor = vec4(mix(lit, uSky, haze * 0.35), 1.0);
      }`,
  });
}

// ---- houses (natural look): small 3D houses along a street, fields around ----
const MAX_HOUSES = 3000;
const bodyGeo = new THREE.BoxGeometry(1, 0.55, 0.7).translate(0, 0.275, 0);
const roofGeo = (() => {
  // a gable roof, ridge along x, with a little overhang at the eaves
  const L = 0.58, W = 0.44, a = 0.55, b = 0.9;
  const p = [
    -L, a, -W, L, a, -W, L, b, 0, -L, a, -W, L, b, 0, -L, b, 0,
    -L, a, W, -L, b, 0, L, b, 0, -L, a, W, L, b, 0, L, a, W,
    -L, a, -W, -L, b, 0, -L, a, W, L, a, -W, L, a, W, L, b, 0,
  ];
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
  g.computeVertexNormals();
  return g;
})();
roofGeo.setAttribute('aStyle', new THREE.InstancedBufferAttribute(new Float32Array(MAX_HOUSES), 1));
const bodies = new THREE.InstancedMesh(bodyGeo, objectMaterial(0), MAX_HOUSES);
const roofs = new THREE.InstancedMesh(roofGeo, objectMaterial(1), MAX_HOUSES);
bodies.count = roofs.count = 0;
bodies.frustumCulled = roofs.frustumCulled = false;
const houseGroup = new THREE.Group();
houseGroup.add(bodies, roofs);
scene.add(houseGroup);
// bridges where a road crosses a stream: a plank deck from bank to bank
// a plank deck (unit length along x, unit width along z) with a low rail on each side
const bridgeGeo = (() => {
  const parts = [new THREE.BoxGeometry(1, 0.14, 1).translate(0, -0.07, 0),
    new THREE.BoxGeometry(1, 0.22, 0.08).translate(0, 0.11, 0.46), new THREE.BoxGeometry(1, 0.22, 0.08).translate(0, 0.11, -0.46)];
  const pos = [], nrm = [];
  for (const g of parts) { const ng = g.toNonIndexed(); pos.push(...ng.attributes.position.array); nrm.push(...ng.attributes.normal.array); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
  return g;
})();
const bridges = new THREE.InstancedMesh(bridgeGeo, objectMaterial(3), 400);
bridges.count = 0;
bridges.frustumCulled = false;
scene.add(bridges);
const ROOF_STYLES = [
  [0.70, 0.31, 0.22], // tiles
  [0.42, 0.45, 0.50], // slate
  [0.74, 0.62, 0.40], // thatch
];

// The ground as the GPU draws it: the same Catmull-Rom curve over the height grid (x, y in grid
// cells) and its slope. Houses stand on this curve, so they neither float nor sink into it.
function crW(t) { const t2 = t * t, t3 = t2 * t; return [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2]; }
function crD(t) { const t2 = t * t; return [-1.5 * t2 + 2 * t - 0.5, 4.5 * t2 - 5 * t, -4.5 * t2 + 4 * t + 0.5, 1.5 * t2 - t]; }
function surfaceAt(x, y) {
  x = Math.min(N - 1.001, Math.max(0, x)); y = Math.min(N - 1.001, Math.max(0, y));
  const bx = Math.floor(x), by = Math.floor(y), wx = crW(x - bx), wy = crW(y - by), dx = crD(x - bx), dy = crD(y - by);
  let h = 0, sx = 0, sy = 0;
  for (let j = 0; j < 4; j++) {
    const row = Math.min(N - 1, Math.max(0, by + j - 1)) * N;
    let rw = 0, rd = 0;
    for (let i = 0; i < 4; i++) { const v = groundH[row + Math.min(N - 1, Math.max(0, bx + i - 1))]; rw += v * wx[i]; rd += v * dx[i]; }
    h += rw * wy[j]; sx += rd * wy[j]; sy += rw * dy[j];
  }
  return [h, sx, sy];
}
const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
// How much the shader roughens the ground here with crags (as in groundAt): houses keep off it.
function rockyAt(x, y) {
  const [h, sx, sy] = surfaceAt(x, y);
  const soil = groundD[Math.round(y) * N + Math.round(x)] * 192 / N;
  return Math.max(sstep(0.4, 1.1, Math.hypot(sx, sy)), sstep(0.55, 0.9, h / TOP), 1 - sstep(0.012, 0.04, soil));
}
function slopeAt(x, y) { const [, sx, sy] = surfaceAt(x, y); return [sx, sy]; }
// the lowest ground under a house's footprint, so the downhill side never hangs in the air
function baseOf(home) {
  const ca = Math.cos(home.a), sa = Math.sin(home.a), L = 0.5 * home.s, W = 0.35 * home.s;
  let low = Infinity;
  for (const [u, v] of [[L, W], [L, -W], [-L, W], [-L, -W], [0, 0]]) {
    low = Math.min(low, surfaceAt(home.x + u * ca - v * sa, home.y + u * sa + v * ca)[0]);
  }
  return low;
}

// Where a village's houses go, the way many old villages sit: against the hill with the water and
// fields in front. The cluster's centre is nudged uphill from the village point; houses are added
// one by one next to houses already there (a little apart, unevenly), skipping water, rocky or
// steep ground and overlaps, nearest the centre first. Each faces downhill, its ridge along the
// contour.
// A village keeps its houses: they are remembered between redraws, a house goes only when water
// reaches it (or the village shrinks: newest first), and new ones are added as it grows. Only a
// village that moves to a new site is laid out afresh.
const houseCache = new Map(); // village id -> { x, y, up, ridge, homes, tries, made }
function layoutVillage(id, x, y, pop, out) {
  const k = N / 192, hs = 0.75 * k;           // a house is about 0.75 cells long (drawn larger than life)
  let c = houseCache.get(id);
  if (!c || c.x !== x || c.y !== y) {
    const [gx, gz] = slopeAt(x, y);
    const gl = Math.hypot(gx, gz);
    const up = gl > 0.02 ? [gx / gl, gz / gl] : [Math.cos(hash(id, 7) * 6.28), Math.sin(hash(id, 7) * 6.28)];
    c = { x, y, up, ridge: Math.atan2(up[1], up[0]) + Math.PI / 2, homes: [], tries: 0, made: 0 };
    houseCache.set(id, c);
  }
  c.seen = true;
  const n = Math.max(3, Math.min(60, Math.round(pop / 3.5)));
  const Rmax = (1.0 + Math.sqrt(pop) * 0.38) * k;
  const cx = x + c.up[0] * Rmax * 0.25, cy = y + c.up[1] * Rmax * 0.25;
  const wetAt = (px, py) => waterSeen[Math.round(py) * N + Math.round(px)] > 0.07;
  const ok = (px, py) => {
    if (px < 2 || py < 2 || px > N - 3 || py > N - 3) return false;
    if (Math.hypot(px - cx, py - cy) > Rmax) return false;
    if (wetAt(px, py) || rockyAt(px, py) > 0.03) return false;
    return !c.homes.some((o) => Math.hypot(o.x - px, o.y - py) < hs * 1.15);
  };
  c.homes = c.homes.filter((h) => !wetAt(h.x, h.y));
  while (c.homes.length > n) c.homes.pop();
  const add = (px, py) => {
    const j = c.made++;
    c.homes.push({ x: px, y: py, a: c.ridge + (hash(id, j + 700) - 0.5) * 0.5, s: hs * (0.85 + hash(id, j + 800) * 0.35), id, j });
  };
  if (!c.homes.length) {
    if (ok(cx, cy)) add(cx, cy);
    else if (ok(x, y)) add(x, y);
  }
  let budget = c.homes.length ? (n - c.homes.length) * 30 : 0;
  while (c.homes.length < n && budget > 0) {
    // try a handful of spots next to existing houses; keep the one nearest the centre
    let best = null, bs = Infinity;
    for (let t = 0; t < 10; t++, c.tries++, budget--) {
      const seed = c.tries;
      const from = c.homes[Math.floor(hash(id, 1000 + seed) * c.homes.length)];
      const a = hash(id, 2000 + seed) * 6.2832, d = hs * (1.2 + hash(id, 3000 + seed) * 0.7);
      const px = from.x + Math.cos(a) * d, py = from.y + Math.sin(a) * d;
      if (!ok(px, py)) continue;
      const score = Math.hypot(px - cx, py - cy) + hash(id, 4000 + seed) * hs;
      if (score < bs) { bs = score; best = [px, py]; }
    }
    if (best) add(best[0], best[1]);
  }
  for (const h of c.homes) out.push(h);
}
// a village mostly has one roof style (tiles about 45%, thatch 35%, slate 20%), with a few others
// mixed in; the far-away roof dots use the same colour as the house
function roofColour(home, out) {
  const v = hash(home.id, home.j + 900);
  const pickStyle = (r) => (r < 0.45 ? 0 : r < 0.8 ? 2 : 1);
  const style = hash(home.id, 31) < 0.8 ? pickStyle(hash(home.id, 32)) : pickStyle(v);
  const st = hash(home.id, home.j + 950) < 0.85 ? style : (style + 1) % 3;
  home.style = st;
  const [r, g, b] = ROOF_STYLES[st];
  return out.setRGB(r * (0.9 + v * 0.2), g * (0.9 + v * 0.2), b * (0.9 + v * 0.2));
}

// Fields: flat, dry, not rocky ground within a village's field circle (as the model keeps open)
function drawFields(alive) {
  const f = tex.field.image.data;
  f.fill(0);
  const k = N / 192;
  for (const [id, x, y, pop] of alive) {
    // an uneven edge: the reach of the fields wobbles with direction, different for each village
    const p1 = hash(id, 41) * 6.28, p2 = hash(id, 42) * 6.28, p3 = hash(id, 43) * 6.28;
    // fields spread further downhill (toward the water) than up the slope behind the village
    const [gx, gz] = slopeAt(x, y), gl = Math.hypot(gx, gz) || 1;
    const reach = (a) => (0.8 + 0.22 * Math.sin(2 * a + p1) + 0.15 * Math.sin(3 * a + p2) + 0.1 * Math.sin(5 * a + p3))
      * (1 - 0.35 * (Math.cos(a) * gx + Math.sin(a) * gz) / gl);
    const rf = (1.5 + Math.sqrt(pop) * 0.4) * k * 1.1, r = Math.ceil(rf * 1.5);
    for (let yy = y - r; yy <= y + r; yy++) for (let xx = x - r; xx <= x + r; xx++) {
      if (xx < 1 || yy < 1 || xx > N - 2 || yy > N - 2) continue;
      const d = Math.hypot(xx - x, yy - y) / (rf * reach(Math.atan2(yy - y, xx - x)));
      if (d > 1) continue;
      const i = yy * N + xx;
      if (waterSeen[i] > 0.05) continue;
      const slope = Math.abs(groundH[i + 1] - groundH[i - 1]) + Math.abs(groundH[i + N] - groundH[i - N]);
      if (slope > 0.5 * k) continue;
      f[i] = Math.max(f[i], Math.min(1, (1 - d) * 3));
    }
  }
  tex.field.needsUpdate = true;
}
let villagesAt = 0;
function drawVillages(list) {
  const key = list.map((v) => v.join(',')).join(';');
  // redraw when villages change, and every couple of seconds as the water moves
  if (key === villagesKey && performance.now() - villagesAt < 2000) return;
  villagesKey = key;
  villagesAt = performance.now();
  const wet = (x, y) => waterSeen[Math.min(N - 1, Math.max(0, Math.round(y))) * N + Math.min(N - 1, Math.max(0, Math.round(x)))] > 0.07;
  const c = (N - 1) / 2, k = N / 192;
  const ground = (x, y) => surfaceAt(x, y)[0];
  // houses (the natural look draws them up close; the dots below stand in for them from afar)
  const homes = [];
  for (const [id, x, y, pop, ruin] of list) {
    if (ruin) {
      houseCache.delete(id);
      for (let j = 0; j < 3; j++) homes.push({ x: x + (hash(id, j) - 0.5) * 2 * k, y: y + (hash(id, j + 9) - 0.5) * 2 * k,
        a: hash(id, j + 3) * 3, s: 0.7 * k, id, j, ruin: true });
    } else layoutVillage(id, x, y, pop, homes);
  }
  for (const [id, hc] of houseCache) { if (!hc.seen) houseCache.delete(id); else hc.seen = false; }
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
  const p3 = new THREE.Vector3(), s3 = new THREE.Vector3(), wall = new THREE.Color(), roofC = new THREE.Color();
  // lights (simulation look) and roof dots (natural look from afar): one per house, same place
  const pos = [], size = [], col = [], seed = [], kind = [], roof = [], foot = [];
  for (const [id, x, y, pop, ruin] of list) {
    if (ruin) continue;
    pos.push(x - c, surfaceAt(x, y)[0] + 0.6, y - c); // centre glow
    size.push((4 + Math.sqrt(pop) * 1.1) * k); col.push(0.32, 0.15, 0.04); seed.push(hash(id, 99)); kind.push(1);
    roof.push(0, 0, 0); foot.push(0);
  }
  let h = 0;
  for (const home of homes) {
    if (h >= MAX_HOUSES) break;
    const base = baseOf(home);
    q.setFromAxisAngle(up, -home.a);
    p3.set(home.x - C, base - 0.03 * home.s, home.y - C);
    s3.set(home.s, home.ruin ? home.s * 0.45 : home.s, home.s);
    m4.compose(p3, q, s3);
    bodies.setMatrixAt(h, m4);
    if (home.ruin) { s3.set(0, 0, 0); m4.compose(p3, q, s3); }
    roofs.setMatrixAt(h, m4);
    const v = hash(home.id, home.j + 900);
    if (home.ruin) wall.setRGB(0.55, 0.53, 0.5);
    else wall.setRGB(0.92 - v * 0.08, 0.89 - v * 0.08, 0.83 - v * 0.06);
    bodies.setColorAt(h, wall);
    if (home.ruin) roofC.setRGB(0.55, 0.52, 0.48); else roofColour(home, roofC);
    roofs.setColorAt(h, roofC);
    roofGeo.attributes.aStyle.array[h] = home.ruin ? 0 : home.style;   // 0 tiles, 1 slate, 2 thatch
    h++;
    pos.push(home.x - c, base + (home.ruin ? 0.3 : 0.75) * home.s, home.y - c);
    if (home.ruin) { size.push(2.2); col.push(0.35, 0.42, 0.55); kind.push(2); }
    else {
      size.push((2.4 + hash(home.id, home.j + 200) * 1.6) * k);
      const warm = hash(home.id, home.j + 300);
      col.push(1.0, 0.62 + warm * 0.2, 0.25 + warm * 0.15);
      kind.push(0);
    }
    seed.push(hash(home.id, home.j + 400));
    roof.push(roofC.r, roofC.g, roofC.b);
    foot.push(home.s * 1.25); // the dot is drawn 0.8 of its size: about the house's own length
  }
  bodies.count = roofs.count = h;
  bodies.instanceMatrix.needsUpdate = roofs.instanceMatrix.needsUpdate = true;
  roofGeo.attributes.aStyle.needsUpdate = true;
  shadowHomes = homes.slice(0, h);
  drawObjectShadows();
  if (bodies.instanceColor) bodies.instanceColor.needsUpdate = true;
  if (roofs.instanceColor) roofs.instanceColor.needsUpdate = true;
  lightGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  lightGeo.setAttribute('aSize', new THREE.Float32BufferAttribute(size, 1));
  lightGeo.setAttribute('aColor', new THREE.Float32BufferAttribute(col, 3));
  lightGeo.setAttribute('aSeed', new THREE.Float32BufferAttribute(seed, 1));
  lightGeo.setAttribute('aKind', new THREE.Float32BufferAttribute(kind, 1));
  lightGeo.setAttribute('aRoof', new THREE.Float32BufferAttribute(roof, 3));
  lightGeo.setAttribute('aFoot', new THREE.Float32BufferAttribute(foot, 1));
  drawFields(list.filter((v) => !v[4]));
  // roads: each living village to its nearest living neighbour within reach (see buildRoads)
  buildRoads(list.filter((v) => !v[4]));
}

// ---- roads and bridges ----
// A road between two villages takes the cheapest way over the land (A* search on the grid, eight
// directions). A step costs its length times 1 + (grade / 12%)^2, so a road climbs at a gentle
// grade where it can and winds along the contours instead of going straight up a slope (old roads
// were laid out the same way: carts and pack animals manage about a tenth). Water adds the cost of
// a bridge per cell, so a road crosses a stream once, where it is narrow, and goes round lakes.
// The way found (cell to cell) is smoothed (Chaikin's corner cutting, twice) and drawn on the
// ground as a dirt track (the natural look; the forest opens along it) or as a faint line (the
// simulation look). Where it crosses water, a plank bridge with rails spans from bank to bank.
// Roads are worked out again only when the villages change, or every 20 seconds as the land does.
let roadKey = '', roadAt = 0, roadPaths = [];
function roadSearch(ax, ay, bx, by) {
  const k = N / 192, margin = Math.round(14 * k);
  const x0 = Math.max(1, Math.min(ax, bx) - margin), x1 = Math.min(N - 2, Math.max(ax, bx) + margin);
  const y0 = Math.max(1, Math.min(ay, by) - margin), y1 = Math.min(N - 2, Math.max(ay, by) + margin);
  const W = x1 - x0 + 1, Hh = y1 - y0 + 1, n = W * Hh;
  const g = new Float32Array(n).fill(Infinity), from = new Int32Array(n).fill(-1), shut = new Uint8Array(n);
  const heap = [];   // [f, node], a binary heap on f
  const push = (f, v) => {
    heap.push([f, v]);
    for (let i = heap.length - 1; i > 0;) { const p = (i - 1) >> 1; if (heap[p][0] <= heap[i][0]) break; [heap[p], heap[i]] = [heap[i], heap[p]]; i = p; }
  };
  const pop = () => {
    const top = heap[0], last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      for (let i = 0; ;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
        if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]]; i = m;
      }
    }
    return top;
  };
  const start = (ay - y0) * W + (ax - x0), goal = (by - y0) * W + (bx - x0);
  g[start] = 0; push(Math.hypot(bx - ax, by - ay), start);
  const steps = [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, Math.SQRT2], [1, -1, Math.SQRT2], [-1, 1, Math.SQRT2], [-1, -1, Math.SQRT2]];
  while (heap.length) {
    const [, v] = pop();
    if (v === goal) break;
    if (shut[v]) continue;
    shut[v] = 1;
    const vx = v % W, vy = (v - vx) / W, gi = (vy + y0) * N + vx + x0;
    for (const [dx, dy, len] of steps) {
      const nx = vx + dx, ny = vy + dy;
      if (nx < 0 || ny < 0 || nx >= W || ny >= Hh) continue;
      const u = ny * W + nx, gj = (ny + y0) * N + nx + x0;
      if (shut[u]) continue;
      const grade = Math.abs(groundH[gj] - groundH[gi]) / len;   // rise over run (both in cells)
      let c = len * (1 + (grade / 0.12) ** 2);
      const wv = waterSeen[gj];
      if (wv > 0.07) c += wv > 0.3 ? 40 : 8;                     // a bridge; wide water is avoided
      const ng = g[v] + c;
      if (ng < g[u]) { g[u] = ng; from[u] = v; push(ng + Math.hypot(bx - nx - x0, by - ny - y0), u); }
    }
  }
  if (!isFinite(g[goal])) return null;
  const pts = [];
  for (let v = goal; v >= 0; v = from[v]) pts.push([(v % W) + x0, ((v / W) | 0) + y0]);
  pts.reverse();
  // smooth: Chaikin's corner cutting, twice
  let q = pts;
  for (let it = 0; it < 2; it++) {
    const out = [q[0]];
    for (let i = 0; i + 1 < q.length; i++) {
      const [x0p, y0p] = q[i], [x1p, y1p] = q[i + 1];
      out.push([0.75 * x0p + 0.25 * x1p, 0.75 * y0p + 0.25 * y1p], [0.25 * x0p + 0.75 * x1p, 0.25 * y0p + 0.75 * y1p]);
    }
    out.push(q[q.length - 1]);
    q = out;
  }
  return q;
}
const ROAD_S = SH_S;
const roadCanvas = document.createElement('canvas');
roadCanvas.width = roadCanvas.height = ROAD_S;
const roadCtx = roadCanvas.getContext('2d');
const roadTex = new THREE.CanvasTexture(roadCanvas);
roadTex.flipY = false;
naturalTerrainMat.uniforms.tRoad.value = roadTex;
function buildRoads(alive) {
  const k = N / 192, c = (N - 1) / 2;
  const key = alive.map((v) => `${v[0]}:${v[1]}:${v[2]}`).join(';');
  if (key !== roadKey || performance.now() - roadAt > 20000) {
    roadKey = key; roadAt = performance.now();
    roadPaths = [];
    const done = new Set();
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
      const path = roadSearch(v[1], v[2], best[1], best[2]);
      if (path) roadPaths.push(path);
    }
  }
  const wetAt = (x, y) => waterSeen[Math.min(N - 1, Math.max(0, Math.round(y))) * N + Math.min(N - 1, Math.max(0, Math.round(x)))] > 0.07;
  // the track on the ground, with gaps where bridges carry it
  const ctx = roadCtx, sc = ROAD_S / (N - 1), cellM = 1500 / 42 / k;
  ctx.clearRect(0, 0, ROAD_S, ROAD_S);
  ctx.strokeStyle = '#fff'; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.lineWidth = Math.max(1.5, (7 / cellM) * sc);   // about 7 m wide (drawn a little wide, like the houses)
  const seg = [], bridgeList = [];
  for (const path of roadPaths) {
    let open = false, dry = null;
    for (let i = 0; i < path.length; i++) {
      const [x, y] = path[i], w = wetAt(x, y);
      if (!w) {
        if (!open) { ctx.beginPath(); ctx.moveTo(x * sc, y * sc); open = true; } else ctx.lineTo(x * sc, y * sc);
        if (dry && dry.wet) {
          // just back on dry land: a bridge from the last dry point to here
          if (Math.hypot(x - dry.x, y - dry.y) <= 2.5 * Math.max(1, k) && bridgeList.length < 400) bridgeList.push([dry.x, dry.y, x, y]);
        }
        dry = { x, y, wet: false };
        if (i > 0) {
          const [px, py] = path[i - 1];
          if (!wetAt(px, py)) seg.push(px - c, surfaceAt(px, py)[0] + 0.2, py - c, x - c, surfaceAt(x, y)[0] + 0.2, y - c);
        }
      } else {
        if (open) { ctx.stroke(); open = false; }
        if (dry) dry.wet = true;
      }
    }
    if (open) ctx.stroke();
  }
  roadTex.needsUpdate = true;
  roads.geometry.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3));
  roads.visible = look !== 'natural';
  // bridges: a deck from bank to bank, level with the higher bank
  const bm = new THREE.Matrix4(), bq = new THREE.Quaternion(), bp = new THREE.Vector3(), bs = new THREE.Vector3(), yAxis = new THREE.Vector3(0, 1, 0);
  bridges.count = 0;
  for (const [x0, y0, x1, y1] of bridgeList) {
    const len = Math.hypot(x1 - x0, y1 - y0);
    const top = Math.max(surfaceAt(x0, y0)[0], surfaceAt(x1, y1)[0]) + 0.08 * k;
    bq.setFromAxisAngle(yAxis, -Math.atan2(y1 - y0, x1 - x0));
    bp.set((x0 + x1) / 2 - c, top, (y0 + y1) / 2 - c);
    bs.set(len + 0.5 * k, 0.6 * k, (8 / cellM) * 1.0);
    bm.compose(bp, bq, bs);
    bridges.setMatrixAt(bridges.count++, bm);
  }
  bridges.instanceMatrix.needsUpdate = true;
}

// ---- simulation worker ----
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
let groundH = new Float32Array(N * N); // latest ground heights, for tapping
let groundD = new Float32Array(N * N); // latest soil depths, for where houses can stand
let pending = null;                     // newest snapshot not yet drawn
let springsKey = '';

function useTerrain(t) {
  groundH = t.H; groundD = t.D;
  setGrid(tex.H, t.H); setGrid(tex.D, t.D); setGrid(tex.F, t.F); setGrid(tex.T, t.T); setGrid(tex.works, t.works);
}

function useSnapshot(m) {
  const b = m.b;
  setGrid(tex.dep, b.dep); setGrid(tex.vis, b.vis); setGrid(tex.spd, b.spd); setGrid(tex.trace, b.trace);
  if (m.terrain) useTerrain(m.terrain);
  drawClouds(m.clouds);
  drawVillages(m.villages);
  villageList = m.villages;
  // ?pick opens the story of the largest village once there is one (for screenshots)
  if (params.has('pick') && !picked && !storyKey && villageList.length) {
    const big = villageList.filter((v) => !v[4]).sort((a, b) => b[3] - a[3])[0];
    if (big) {
      picked = big[0]; worker.postMessage({ type: 'select', id: picked });
      // with ?zoom as well, look at that village (for close-up screenshots)
      if (params.has('zoom')) {
        const to = new THREE.Vector3(big[1] - C, groundH[big[2] * N + big[1]], big[2] - C);
        const back = new THREE.Vector3(0.35, 1, 0.75).normalize().multiplyScalar(N * 1.4 / (+params.get('zoom') || 1));
        controls.target.copy(to);
        camera.position.copy(to).add(back);
        controls.update();
      }
    }
  }
  if (picked) showStory(m.story);
  // snowline follows the slow climate: lower in cold spells, higher in warm ones
  naturalTerrainMat.uniforms.uSnow.value = 0.72 + 0.1 * m.warm;
  const spell = T.climate(m.wet, m.warm);
  ui.clock.textContent = m.alive ? T.clockVillages(m.year, spell, m.alive, m.people) : T.clock(m.year, spell);
  waterSeen = b.vis.slice();
  const key = m.springs.join(';') + '|' + m.stones.join(';');
  if (key !== springsKey || m.terrain) { springsKey = key; rebuildSprings(m.springs, m.stones); }
  showTouches(m.touches);
  // hand the buffers back so the worker can reuse them, and ask for the next picture
  worker.postMessage({ type: 'want', b }, [b.dep.buffer, b.vis.buffer, b.spd.buffer, b.trace.buffer]);
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'world') {
    if (params.has('perf')) console.log('engine', m.engine);
    seed = m.seed;
    useTerrain(m.terrain);
    const u = new URL(location.href);
    u.searchParams.set('seed', seed);
    history.replaceState(null, '', u);
  } else if (m.type === 'terrain') useTerrain(m.terrain);
  else if (m.type === 'perf') console.log(m.text);
  else if (m.type === 'nope') nope();
  else if (m.type === 'progress') ui.clock.textContent = T.computing(m.year);
  else if (m.type === 'snap') {
    if (pending) worker.postMessage({ type: 'want', b: pending.b }); // drop an undrawn picture
    pending = m;
  }
};

const stoneGeo = new THREE.DodecahedronGeometry(1, 0);
const stoneMat = new THREE.MeshLambertMaterial({ color: 0x8d877e, flatShading: true });
scene.add(new THREE.HemisphereLight(0xeef6ff, 0x55604a, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.copy(LIGHT);
scene.add(sun);
function rebuildSprings(list, stones = []) {
  springGroup.clear();
  const c = (N - 1) / 2;
  // a boulder marker: the stone itself is only a few metres, too small to see at map scale
  for (const [x, y] of stones) {
    const m = new THREE.Mesh(stoneGeo, stoneMat);
    const r = 2.2 * N / 192;
    m.scale.set(r * 1.2, r * 0.8, r);
    m.rotation.set(hash(x, y) * 3, hash(y, x) * 3, 0);
    m.position.set(x - c, groundH[y * N + x] + r * 0.5, y - c);
    springGroup.add(m);
  }
  for (const [x, y] of list) {
    const h = groundH[y * N + x];
    const dot = new THREE.Mesh(new THREE.SphereGeometry(1.6, 16, 12), springMat);
    dot.position.set(x - c, h + 1.4, y - c);
    const ring = new THREE.Mesh(new THREE.RingGeometry(2.4, 3.1, 32), ringMat.clone());
    ring.userData.pulse = true;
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
  touches: document.getElementById('touches'),
  look: document.getElementById('look'),
  hint: document.getElementById('hint'),
};
// ---- village stories: tap a village to read its story ----
let villageList = [];   // latest [id, x, y, pop, ruin] from the worker
let picked = 0;
let storyKey = '';
const storyEl = {
  box: document.getElementById('story'), name: document.getElementById('storyName'), meaning: document.getElementById('storyMeaning'),
  now: document.getElementById('storyNow'), facts: document.getElementById('storyFacts'),
  log: document.getElementById('storyLog'),
};
const pickRing = new THREE.Mesh(new THREE.RingGeometry(3.2, 3.9, 40), new THREE.MeshBasicMaterial({
  color: 0xfff2d0, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
pickRing.rotation.x = -Math.PI / 2;
pickRing.renderOrder = 4;
pickRing.visible = false;
scene.add(pickRing);

function showStory(st) {
  if (!st) return;
  if (st.gone) { closeStory(); return; }
  const key = JSON.stringify(st);
  if (key === storyKey) return;
  storyKey = key;
  const en = lang === 'en';
  storyEl.name.textContent = en ? st.nameEn : st.name;
  const mean = en ? st.meaningEn : st.meaning;
  storyEl.meaning.textContent = mean ? T.meaning(mean) : '';
  storyEl.now.textContent = st.ruin ? T.ruinNow(st.ruin, st.peak) : T.now(st.pop, st.peak, st.cap);
  const wood = T.woodLevels[st.wood > 0.7 ? 0 : st.wood > 0.4 ? 1 : 2];
  storyEl.facts.innerHTML = '';
  for (const t of [T.founded(st.founded), st.water === 'river' ? T.river : T.well, T.wood(wood), T.floods(st.floods)]) {
    const span = document.createElement('span');
    span.textContent = t;
    storyEl.facts.append(span);
  }
  storyEl.log.innerHTML = '';
  for (const e of [...st.history].reverse()) {
    const li = document.createElement('li');
    const b = document.createElement('b');
    b.textContent = T.year(e.year);
    li.append(b, storyLine(lang, e));
    storyEl.log.append(li);
  }
  pickRing.position.set(st.x - C, groundH[st.y * N + st.x] + 0.4, st.y - C);
  pickRing.scale.setScalar(N / 192 * 1.2);
  pickRing.visible = true;
  storyEl.box.hidden = false;
}
function closeStory() {
  picked = 0; storyKey = '';
  storyEl.box.hidden = true;
  pickRing.visible = false;
  worker.postMessage({ type: 'select', id: 0 });
}
document.getElementById('storyClose').onclick = closeStory;
// the village nearest a tap on screen, if one is close enough to mean it
function villageAt(cx, cy) {
  const r = renderer.domElement.getBoundingClientRect();
  let best = null, bd = 26;
  const v3 = new THREE.Vector3();
  for (const [id, x, y] of villageList) {
    v3.set(x - C, groundH[y * N + x], y - C).project(camera);
    if (v3.z > 1) continue;
    const sx = r.left + (v3.x + 1) / 2 * r.width, sy = r.top + (1 - v3.y) / 2 * r.height;
    const d = Math.hypot(sx - cx, sy - cy);
    if (d < bd) { bd = d; best = id; }
  }
  return best;
}

// ---- light touches: pick a tool, then tap the ground ----
let tool = 'stone';
const toolButtons = [...document.querySelectorAll('#tools button')];
for (const b of toolButtons) b.onclick = () => {
  tool = b.dataset.tool;
  toolButtons.forEach((o) => o.classList.toggle('on', o === b));
};
function showTouches(t) {
  const full = Math.floor(t + 1e-6);
  ui.touches.textContent = '●'.repeat(full) + '○'.repeat(Math.max(0, 3 - full));
}
function nope() { ui.touches.classList.remove('nope'); void ui.touches.offsetWidth; ui.touches.classList.add('nope'); }

// ---- look: natural (default) or the original simulation style ----
const looks = {
  natural: { terrain: naturalTerrainMat, water: naturalWaterMat, bg: null, slab: 0x7a6a55, day: 1,
    road: { color: 0xb59e78, opacity: 0.75, blending: THREE.NormalBlending }, cloud: [0xffffff, 0.1], other: 'sim', label: 'toSim' },
  sim: { terrain: terrainMat, water: waterMat, bg: new THREE.Color(0x040a18), slab: 0x0a1a3a, day: 0,
    road: { color: 0xffa040, opacity: 0.28, blending: THREE.AdditiveBlending }, cloud: [0xdfeeff, 0.11], other: 'natural', label: 'toNatural' },
};
let look = params.get('look') || localStorage.getItem('look') || 'natural';
if (!looks[look]) look = 'natural';
let cloudLook = looks[look].cloud;
function applyLook(name) {
  look = name;
  const L = looks[name];
  terrain.material = L.terrain;
  water.material = L.water;
  scene.background = L.bg;
  slab.material.color.setHex(L.slab);
  lightMat.uniforms.uDay.value = L.day;
  // natural look: little houses up close, roof dots from afar (see the frame loop); simulation
  // look: lights
  houseGroup.visible = !!L.day;
  lights.visible = !L.day;
  // lights add up at night; roofs by day are solid and hide what is under them
  lightMat.blending = L.day ? THREE.NormalBlending : THREE.AdditiveBlending;
  lightMat.depthWrite = !!L.day;
  lightMat.needsUpdate = true;
  roadMat.color.setHex(L.road.color);
  roads.visible = !L.day;   // the natural look draws roads on the ground
  roadMat.opacity = L.road.opacity;
  roadMat.blending = L.road.blending;
  roadMat.needsUpdate = true;
  cloudLook = L.cloud;
  cloudGroup.children.forEach((m) => m.material.color.setHex(L.cloud[0]));
  document.body.dataset.look = name;
  ui.look.textContent = T[L.label];
  try { localStorage.setItem('look', name); } catch {}
}
ui.look.onclick = () => applyLook(looks[look].other);

// ---- language ----
function applyLang(l) {
  lang = l; T = TEXT[l];
  document.documentElement.lang = l;
  document.title = T.pageTitle;
  document.querySelector('meta[name="description"]').content = T.description;
  for (const el of document.querySelectorAll('[data-t]')) el.textContent = T[el.dataset.t];
  for (const el of document.querySelectorAll('[data-t-title]')) el.title = T[el.dataset.tTitle];
  for (const el of document.querySelectorAll('[data-t-label]')) el.setAttribute('aria-label', T[el.dataset.tLabel]);
  ui.look.textContent = T[looks[look].label];
  storyKey = '';                    // redraw an open story in the new language
  try { localStorage.setItem('lang', l); } catch {}
}
document.getElementById('lang').onclick = () => applyLang(lang === 'ko' ? 'en' : 'ko');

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

// The mesh gets its heights on the GPU, so a tap is found by walking along the view ray over the
// height grid until it dips below the ground, then narrowing down where it crossed.
function heightAt(wx, wz) {
  const gx = Math.min(N - 1.001, Math.max(0, wx + C)), gz = Math.min(N - 1.001, Math.max(0, wz + C));
  const ix = gx | 0, iz = gz | 0, fx = gx - ix, fz = gz - iz, k = iz * N + ix;
  return groundH[k] * (1 - fx) * (1 - fz) + groundH[k + 1] * fx * (1 - fz) + groundH[k + N] * (1 - fx) * fz + groundH[k + N + 1] * fx * fz;
}
function groundHit(ray) {
  const o = ray.origin, d = ray.direction, step = 0.5, far = N * 8;
  let prev = 0;
  for (let t = 0; t < far; t += step) {
    const x = o.x + d.x * t, y = o.y + d.y * t, z = o.z + d.z * t;
    if (Math.abs(x) > C || Math.abs(z) > C) { prev = t; continue; }
    if (y <= heightAt(x, z)) {
      let a = prev, b = t;
      for (let k = 0; k < 20; k++) {
        const m = (a + b) / 2;
        if (o.y + d.y * m <= heightAt(o.x + d.x * m, o.z + d.z * m)) b = m; else a = m;
      }
      return new THREE.Vector3(o.x + d.x * b, o.y + d.y * b, o.z + d.z * b);
    }
    prev = t;
  }
  return null;
}

function tapAt(cx, cy) {
  // a tap on a village opens its story; with a story open, a tap elsewhere just closes it
  const v = villageAt(cx, cy);
  if (v) { picked = v; storyKey = ''; worker.postMessage({ type: 'select', id: v }); ui.hint.classList.add('gone'); return; }
  if (picked) { closeStory(); return; }
  const r = renderer.domElement.getBoundingClientRect();
  const p = new THREE.Vector2(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(p, camera);
  const hit = groundHit(raycaster.ray);
  if (!hit) return;
  const x = Math.round(hit.x + C), y = Math.round(hit.z + C);
  if (x < 2 || y < 2 || x > N - 3 || y > N - 3) return;
  worker.postMessage({ type: 'touch', tool, x, y });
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
applyLook(look);
applyLang(lang);
// ?zoom=1.5 moves the camera closer (posters); ?clean hides the buttons and text.
if (params.has('zoom')) {
  const z = +params.get('zoom') || 1;
  camera.position.sub(controls.target).divideScalar(z).add(controls.target);
  controls.update();
}
if (params.has('clean')) document.body.classList.add('clean');

// ?years=30 runs 30 years before showing; ?demo=3 puts 3 springs on high ground.
worker.postMessage({ type: 'init', N, seed, years: +(params.get('years') || 0), perf: params.has('perf'), core: params.get('core') });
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
  naturalWaterMat.uniforms.uTime.value = now / 1000;
  lightMat.uniforms.uTime.value = now / 1000;
  const pulse = 1 + 0.35 * Math.sin(now / 300);
  if (pickRing.visible) pickRing.material.opacity = 0.55 + 0.35 * Math.sin(now / 250);
  springGroup.children.forEach((m) => {
    if (m.userData.pulse) { m.scale.setScalar(pulse); m.material.opacity = 1.3 - pulse * 0.7; }
  });
  controls.update();
  // haze starts a little behind the middle of the map and thickens toward the far edge,
  // however close or far the camera is
  const camDist = camera.position.distanceTo(controls.target);
  // natural look: real little houses only when close enough to see them; from afar, roof dots
  if (look === 'natural') {
    const close = camDist < N * 1.1;
    houseGroup.visible = close;
    lights.visible = !close;
  }
  naturalTerrainMat.uniforms.uFog.value.set(camDist + N * 0.2, camDist + N * 1.4);
  naturalWaterMat.uniforms.uFog.value.set(camDist + N * 0.2, camDist + N * 1.4);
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
