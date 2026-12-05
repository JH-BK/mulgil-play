import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
// the highest peak in cells: 42 at the 192 grid, in proportion on others (as in core/mulgil.h)
const peakHeight = (N) => 42 * N / 192;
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
const tex = { H: gridTexture(), D: gridTexture(), F: gridTexture(), T: gridTexture(), field: gridTexture(), works: gridTexture(), snow: gridTexture(), burn: gridTexture(), trace: gridTexture(), dep: gridTexture(), vis: gridTexture(), spd: gridTexture(), lake: gridTexture() };
function setGrid(t, data) { t.image.data.set(data); t.needsUpdate = true; }
// rivers as smooth ribbons (natural look; see drawRivers), or ?rivers=grid for the older drawing
// straight from the grid of cells
const RIVER_LINES = params.get('rivers') !== 'grid';
const blankTex = new THREE.DataTexture(new Uint8Array(4), 1, 1); blankTex.needsUpdate = true;
const gridUniforms = {
  tRiver: { value: blankTex },
  tH: { value: tex.H }, tSoil: { value: tex.D }, tFert: { value: tex.F }, tTree: { value: tex.T }, tField: { value: tex.field }, tWorks: { value: tex.works }, tSnow: { value: tex.snow }, tBurn: { value: tex.burn }, tTrace: { value: tex.trace },
  tDep: { value: tex.dep }, tVis: { value: tex.vis }, tSpd: { value: tex.spd },
  uN: { value: N }, uC: { value: C }, uTop: { value: TOP }, uDetail: { value: 0.35 * N / 192 },
};
const NOISE = `
  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
  }`;
// Clouds of the natural look: one cumulus for each rain system of the model, drawn as a volume
// (see cloudVolumeMat). The ground under them is shaded where a cloud stands between it and the
// sun. Those shadows are painted once per update into a texture laid flat at the clouds' lower
// part (updateCloudField); a point of the ground looks along the sun to that height and reads it.
// (Looping over every cloud for every pixel of the ground halved the frame rate.)
const CLOUD_FN = `
  uniform sampler2D tCloudShadow; uniform float uCloudMid, uShadowHalf;
  float cloudShadow(vec3 wp, vec3 sun) {
    vec2 p = wp.xz + sun.xz / sun.y * (uCloudMid - wp.y);
    return texture2D(tCloudShadow, p / (2.0 * uShadowHalf) + 0.5).a;
  }`;
const MAX_CLOUDS = 40;
const SHADOW_S = 256;
const cloudShadowCanvas = document.createElement('canvas');
cloudShadowCanvas.width = cloudShadowCanvas.height = SHADOW_S;
const cloudShadowCtx = cloudShadowCanvas.getContext('2d');
const cloudShadowTex = new THREE.CanvasTexture(cloudShadowCanvas);
const cloudUniforms = {
  tCloudShadow: { value: cloudShadowTex }, uCloudMid: { value: 0 }, uShadowHalf: { value: N },
};
// The drawn water value read for every pixel with a smooth Catmull-Rom curve through the 4 x 4
// cells around it, instead of straight lines between mesh corners: the shore then curves instead
// of following the grid and the triangles (it looked angular).
const VIS_CR = `
  uniform sampler2D tVis; uniform float uC;
  float visAt(ivec2 p) { return texelFetch(tVis, clamp(p, ivec2(0), ivec2(int(uN) - 1)), 0).r; }
  vec4 crWv(float t) { float t2 = t * t, t3 = t2 * t;
    return vec4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2); }
  float visCR(vec2 g) {
    vec2 b = floor(g), f = g - b; ivec2 i = ivec2(b);
    vec4 wx = crWv(f.x), wy = crWv(f.y);
    float s = 0.0;
    for (int y = 0; y < 4; y++) {
      vec4 row = vec4(visAt(i + ivec2(-1, y - 1)), visAt(i + ivec2(0, y - 1)), visAt(i + ivec2(1, y - 1)), visAt(i + ivec2(2, y - 1)));
      s += dot(row, wx) * wy[y];
    }
    return max(s, 0.0);
  }
`;
const GRID = NOISE + `
  uniform sampler2D tH, tSoil, tFert, tTree, tField, tWorks, tTrace, tDep, tVis, tSpd, tSnow, tBurn;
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
  varying float vH, vSoil, vFert, vTree, vWet, vField, vWorks, vTrace, vCav, vDist, vSnow, vBurn; varying vec3 vN; varying vec2 vXZ;
  void main() {
    vec2 g = position.xz + uC;
    // cavity: how far this point lies below the ground about two cells around it
    // (hollows and valley floors darker, ridges lighter), so the relief reads crisply
    float around = (lin(tH, g + vec2(2.0, 0.0)) + lin(tH, g - vec2(2.0, 0.0)) + lin(tH, g + vec2(0.0, 2.0)) + lin(tH, g - vec2(0.0, 2.0))) * 0.25;
    vCav = clamp((around - lin(tH, g)) / (uTop * 0.03), -1.0, 1.0);
    vTree = lin(tTree, g);
    vTrace = lin(tTrace, g);
    vWorks = lin(tWorks, g);
    vSnow = lin(tSnow, g) * 192.0 / uN;   // snow lying, as water (reference-grid height units)
    vBurn = lin(tBurn, g);                // a wildfire's mark (1 just burnt)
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
  uniform sampler2D tRiver;
  varying float vW, vS, vDist, vDepth; varying vec3 vN, vView, vPos; varying vec2 vFlow;
  void main() {
    vec2 g = position.xz + uC;
    // The water surface is a level, joined in straight lines between cells, so a pond is flat and
    // a river only tilts along its course. The curved ground then rises through it at the banks,
    // which is where the shore appears.
    float e = 0.5;
    float l0 = lin(tH, g) + lin(tDep, g);
    float lx = lin(tH, g + vec2(e, 0.0)) + lin(tDep, g + vec2(e, 0.0));
    float lz = lin(tH, g + vec2(0.0, e)) + lin(tDep, g + vec2(0.0, e));
    // A narrow stream on a slope: the straight line between two cells' levels passes under the
    // curved ground between them, and the stream showed as a row of beads. Where the cells around
    // hold water of their own (depth above zero), the surface stays just above the curved ground.
    float sT, fT;
    float lift = groundAt(g, sT, fT).x + 0.004 * uN / 192.0;
    float own = smoothstep(0.0, 0.004 * uN / 192.0, lin(tDep, g));
    own = max(own, smoothstep(0.05, 0.3, texture2D(tRiver, g / (uN - 1.0)).a));   // under a river ribbon
    l0 = max(l0, mix(l0, lift, own));
    vec3 p = vec3(position.x, l0, position.z);
    vW = lin(tVis, g); vS = lin(tSpd, g); vPos = p;
    vN = normalize(vec3(-(lx - l0) / e, 1.0, -(lz - l0) / e));
    // water depth here, and the way the surface falls (the way the water runs)
    vDepth = lin(tDep, g);
    vFlow = -vec2(lx - l0, lz - l0) / e;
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
    uniform vec3 uLight; uniform float uTime, uN;
    ` + VIS_CR + `
    varying float vS; varying vec3 vN, vView, vPos;
    void main() {
      float vW = visCR(vPos.xz + uC);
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
    tObjShadow: { value: null }, tRoad: { value: null }, ...cloudUniforms, uDry: { value: 0 },
    tBank: { value: null }, tLevee: { value: null },
  },
  vertexShader: TERRAIN_VS,
  fragmentShader: NOISE + CLOUD_FN + `
    uniform float uMaxH, uSnow, uScale, uN, uC, uDry; uniform vec3 uLight, uSky; uniform vec2 uFog;
    uniform sampler2D tObjShadow, tRoad, tH, tRiver, tBank, tLevee;
    // the slope of the ground (uphill, rise per cell) at a world point, over four cells
    float hAt(vec2 g) { return texelFetch(tH, ivec2(clamp(g, vec2(0.0), vec2(uN - 1.0))), 0).r; }
    vec2 fieldSlope(vec2 xz) {
      vec2 g = xz + uC;
      return vec2(hAt(g + vec2(2.0, 0.0)) - hAt(g - vec2(2.0, 0.0)), hAt(g + vec2(0.0, 2.0)) - hAt(g - vec2(0.0, 2.0))) * 0.25;
    }
    varying float vH, vSoil, vFert, vTree, vWet, vField, vWorks, vTrace, vCav, vDist, vSnow, vBurn; varying vec3 vN; varying vec2 vXZ;
    void main() {
      // wet ground: standing water from the grid, running water from the river ribbons
      float wetAll = max(vWet, texture2D(tRiver, (vXZ + uC) / (uN - 1.0)).a * 0.25);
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
      // a dry climate turns the grass to straw and the woods a duller olive
      vec3 meadow = mix(vec3(0.70, 0.80, 0.50), vec3(0.80, 0.76, 0.52), uDry), lush = mix(vec3(0.50, 0.72, 0.36), vec3(0.62, 0.68, 0.4), uDry);
      vec3 forest = mix(vec3(0.47, 0.65, 0.39), vec3(0.5, 0.58, 0.38), uDry), alpine = mix(vec3(0.63, 0.66, 0.52), vec3(0.7, 0.66, 0.52), uDry);
      vec3 rock = vec3(0.60, 0.57, 0.52), snow = vec3(0.97, 0.98, 1.0);
      // open ground: meadow low down, alpine grass higher; fresh flood silt is lusher
      vec3 col = mix(meadow, alpine, smoothstep(0.45, 0.7, t + (nz - 0.5) * 0.08));
      col = mix(col, lush, smoothstep(0.0, 1.0, vFert) * 0.7);
      // forest where the model has it: darker green, a little patchy
      // (no autumn colour: at a year every few seconds it flashed on and off like orange stains)
      // higher up the woods turn to darker, bluer conifers (spruce and fir above the broadleaf woods)
      vec3 conifer = mix(vec3(0.3, 0.45, 0.36), vec3(0.36, 0.45, 0.34), uDry);
      vec3 woods = mix(forest, conifer, smoothstep(0.3, 0.52, t + (nz - 0.5) * 0.08)) * (0.9 + c0 * 0.16);
      // a crisp, ragged forest edge: a narrow cut-off shifted by fine noise, anti-aliased to a pixel
      float edgeN = vnoise(q * 1.7) * 0.6 + vnoise(q * 4.3) * 0.4;
      // no forest under water that is drawn (a flood, a new lake): the trees stop at the shore
      float fv = vTree + (nz - 0.5) * 0.3 + (edgeN - 0.5) * 0.35 - smoothstep(0.03, 0.08, wetAll) * 1.5;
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
      // a wildfire's mark: charred ground and black stems, greening again over about eight years
      float charred = smoothstep(0.05, 0.6, vBurn) * (0.75 + 0.25 * vnoise(q * 3.0));
      col = mix(col, vec3(0.2, 0.18, 0.15) * (0.8 + 0.4 * edgeN), charred * 0.8);
      // farmland around villages: fields of uneven size and shape, long along the contours as
      // fields on a slope are laid out (on the flat, in no one direction), each with its own crop,
      // rows that follow the contour, and grassy balks between them. (A square grid of plots looked
      // like a chessboard, which old fields never are.)
      float fld = smoothstep(0.15, 0.55, vField);
      if (fld > 0.0) {
        // Each field has a centre and takes the lie of the land there: it is long along the
        // contour and its rows run along the contour, straight within the field. (Turning the
        // frame point by point bent the field edges and rows into zigzag bands.)
        vec2 p = vXZ * uScale;
        p += (vec2(vnoise(p * 0.5), vnoise(p * 0.5 + 3.7)) - 0.5) * 0.2;
        vec2 cg = p / 1.6, fb = floor(cg);
        float d1 = 9.0, d2 = 9.0; vec2 id = vec2(0.0), cBest = vec2(0.0), dnBest = vec2(0.0, 1.0);
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
          vec2 cid = fb + vec2(float(i), float(j));
          vec2 c = (cid + 0.15 + 0.7 * vec2(hash(cid), hash(cid + 5.3))) * 1.6;   // centre, in p units
          vec2 gr = fieldSlope(c / uScale);
          float gl = length(gr);
          vec2 dn = normalize(mix(vec2(0.6, 0.8), gr / max(gl, 1e-5), smoothstep(0.01, 0.06, gl)));
          vec2 dv = p - c;
          float d = length(vec2(dot(dv, vec2(-dn.y, dn.x)) * 0.5, dot(dv, dn)));
          if (d < d1) { d2 = d1; d1 = d; id = cid; cBest = c; dnBest = dn; } else if (d < d2) d2 = d;
        }
        float r2 = hash(id + 7.13), r3 = hash(id + 2.9);
        vec3 crop = r2 < 0.3 ? vec3(0.86, 0.76, 0.4)             // ripe grain
                  : r2 < 0.55 ? vec3(0.5, 0.68, 0.3)             // green crop
                  : r2 < 0.78 ? vec3(0.72, 0.8, 0.46)            // young crop
                  : vec3(0.6, 0.5, 0.37);                         // ploughed or fallow
        crop *= 0.92 + 0.16 * r3;
        float rf = 10.0 + 4.0 * r3;                               // rows per 36 m
        float rowsVis = 1.0 - smoothstep(0.08, 0.2, length(fwidth(p)) * rf);
        float rows = 0.5 + 0.5 * sin(dot(p - cBest, dnBest) * rf * 6.2832);
        crop *= 1.0 - 0.1 * rows * rowsVis;
        float balk = 1.0 - smoothstep(0.0, 0.05, d2 - d1);       // the strip between two fields
        crop = mix(crop, vec3(0.52, 0.63, 0.38), balk * 0.55 * near);
        col = mix(col, crop, fld * 0.9);
      }
      float rk = smoothstep(0.3, 0.5, slope + (nz - 0.5) * 0.15);
      rk = max(rk, (1.0 - smoothstep(0.012, 0.04, vSoil)) * 0.85);
      rk = max(rk, smoothstep(0.7, 0.92, t) * 0.6);
      col = mix(col, rock * (0.88 + nz * 0.24), rk);
      // Snow, drawn as a snow line looks: above the line it fades in over a band of height (about
      // 100 m), patchy with the ground, lingering in hollows and on faces turned from the sun; where
      // it lies at all comes from the core (SN, spread wide here so it only says where snow can
      // be), and deep snow that has crept below the line (glacier tongues) shows there too. (The
      // core's snow field drawn directly gave an edge as if cut with a knife: it is nearly all or
      // nothing from one cell to the next.)
      float sunOn = dot(normalize(vN), uLight);
      float can = smoothstep(0.0003, 0.006, vSnow);
      float band = smoothstep(uSnow - 0.03, uSnow + 0.05, t + (nz - 0.5) * 0.08 + (edgeN - 0.5) * 0.03 + clamp(vCav, -1.0, 1.0) * 0.02 - sunOn * 0.015);
      float tongue = smoothstep(0.008, 0.04, vSnow);
      float sn = max(band, tongue) * can * (1.0 - smoothstep(0.42, 0.66, slope));
      // below the snow line, deep snow that has crept down is glacier ice: blue-grey, with streaks
      // along the slope
      float ice = smoothstep(0.0, 0.05, uSnow - t) * smoothstep(0.006, 0.03, vSnow);
      snow = mix(snow, vec3(0.7, 0.8, 0.88) * (0.88 + 0.16 * vnoise(vXZ * uScale * vec2(6.0, 22.0))), ice * 0.85);
      col = mix(col, snow, sn);
      // an old river course the water has left: a darker, damp-meadow strip
      float old = smoothstep(0.12, 0.6, vTrace) * (1.0 - smoothstep(0.02, 0.12, wetAll));
      col = mix(col, col * vec3(0.80, 0.90, 0.82), old * 0.7);
      // works built by villages: an earth levee (1) is a pale grassy bank, a weir (2) grey stone
      float lev = smoothstep(0.3, 0.8, vWorks) * (1.0 - smoothstep(1.2, 1.6, vWorks));
      float dam = smoothstep(1.3, 1.8, vWorks);
      // a levee: an earth bank with a pale trodden crest, its sides lit or shaded by the sun (the
      // band painted along its cells gives the slope; the raised ground alone was hard to see)
      vec2 luv = (vXZ + uC) / (uN - 1.0);
      // (coverage is in alpha: a canvas keeps the full red in every pixel a blurred stroke touches)
      float lv = texture2D(tLevee, luv).a;
      if (lv > 0.02) {
        float lo = 0.35 / (uN - 1.0);
        vec2 lg = vec2(texture2D(tLevee, luv + vec2(lo, 0.0)).a - texture2D(tLevee, luv - vec2(lo, 0.0)).a,
                       texture2D(tLevee, luv + vec2(0.0, lo)).a - texture2D(tLevee, luv - vec2(0.0, lo)).a);
        float sun = dot(-lg / (length(lg) + 1e-4), normalize(uLight.xz + 1e-4)) * min(1.0, length(lg) * 4.0);
        vec3 flank = vec3(0.45, 0.56, 0.3) * (0.82 + 0.3 * sun) * (0.9 + 0.2 * vnoise(vXZ * uScale * 40.0));
        vec3 crest = vec3(0.82, 0.76, 0.58) * (0.9 + 0.2 * vnoise(vXZ * uScale * 70.0));
        col = mix(col, mix(flank, crest, smoothstep(0.72, 0.9, lv)), smoothstep(0.08, 0.3, lv));
      }
      col = mix(col, vec3(0.62, 0.61, 0.58), dam * 0.9);
      // banks a village keeps: a rim of stone (upland, coast) or of wattle and willow stakes along
      // the river's edge, just outside the ribbon
      vec4 bk = texture2D(tBank, (vXZ + uC) / (uN - 1.0));
      float gd = bk.a;   // coverage (the colour says which kind)
      if (gd > 0.02) {
        // the rim: just outside the ribbon's edge (within about a quarter of a cell of it); the
        // band painted on the bank picture only says along which reaches
        vec2 ruv = (vXZ + uC) / (uN - 1.0);
        float o = 0.25 / (uN - 1.0);
        float ra = texture2D(tRiver, ruv).a;
        float rm = max(max(texture2D(tRiver, ruv + vec2(o, 0.0)).a, texture2D(tRiver, ruv - vec2(o, 0.0)).a),
                       max(texture2D(tRiver, ruv + vec2(0.0, o)).a, texture2D(tRiver, ruv - vec2(0.0, o)).a));
        rm = max(rm, max(max(texture2D(tRiver, ruv + vec2(o, o) * 0.7).a, texture2D(tRiver, ruv - vec2(o, o) * 0.7).a),
                         max(texture2D(tRiver, ruv + vec2(o, -o) * 0.7).a, texture2D(tRiver, ruv - vec2(o, -o) * 0.7).a)));
        float rim = smoothstep(0.3, 0.7, gd) * smoothstep(0.1, 0.45, rm) * (1.0 - smoothstep(0.3, 0.6, ra));
        float st = bk.r / max(bk.r + bk.g, 0.001);
        vec3 stone = vec3(0.63, 0.61, 0.57) * (0.78 + 0.4 * vnoise(vXZ * uScale * 55.0));
        vec3 wattle = vec3(0.47, 0.37, 0.24) * (0.8 + 0.35 * vnoise(vec2(vXZ.x + vXZ.y, vXZ.x - vXZ.y) * uScale * 70.0));
        col = mix(col, mix(wattle, stone, st), rim * 0.92);
      }
      // a dirt track (see buildRoads): worn earth with a little grain
      float road = texture2D(tRoad, (vXZ + uC) / (uN - 1.0)).a;
      if (road > 0.01) {
        vec3 dirt = vec3(0.66, 0.58, 0.45) * (0.88 + 0.22 * vnoise(vXZ * uScale * 30.0));
        col = mix(col, dirt, smoothstep(0.05, 0.6, road) * 0.9);
      }
      // ground along the water is damp: darker and a little greener, so the shore blends in
      col *= mix(vec3(1.0), vec3(0.86, 0.91, 0.87), smoothstep(0.02, 0.2, wetAll));
      // a cloud overhead takes the direct sun, not the light of the sky
      float shade = cloudShadow(vec3(vXZ.x, vH, vXZ.y), uLight);
      float d = max(dot(n, uLight), 0.0) * (1.0 - 0.8 * shade);
      vec3 lit = col * (0.46 * (1.0 - 0.12 * shade) + 0.72 * d) + vec3(0.03, 0.05, 0.08) * n.y;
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
  uniforms: { ...gridUniforms, ...cloudUniforms, uLight: { value: LIGHT }, uTime: { value: 0 }, uSky: { value: SKY }, uFog: { value: new THREE.Vector2(N * 1.1, N * 3.2) } },
  vertexShader: WATER_VS,
  fragmentShader: NOISE + CLOUD_FN + `
    uniform vec3 uLight, uSky; uniform float uTime, uN; uniform vec2 uFog; uniform sampler2D tRiver;
    ` + VIS_CR + `
    varying float vS, vDist, vDepth; varying vec3 vN, vView, vPos; varying vec2 vFlow;
    // a ripple height: two layers of smooth noise drifting different ways, so there is no
    // repeating pattern (sines along x and z made a grid of bright dots on open water)
    float ripple(vec2 p, float t) {
      return vnoise(p + vec2(t * 0.31, t * 0.17)) + 0.55 * vnoise(p * 2.3 + vec2(-t * 0.23, t * 0.41) + 5.1);
    }
    void main() {
      float vW = visCR(vPos.xz + uC);
      // a river ribbon: alpha 1 inside, its depth (0-1) in green
      vec4 rb = texture2D(tRiver, (vPos.xz + uC) / (uN - 1.0));
      if (vW < 0.04 && rb.a < 0.3) discard;
      vec3 n = normalize(vN);
      // small moving ripples in the shading only, about the same size in metres on any grid,
      // fading out with distance before they shimmer
      float t = uTime * 0.6;
      vec2 rp = vPos.xz * 1.1 * 192.0 / uN;
      float e = 0.2, r0 = ripple(rp, t);
      vec2 grad = vec2(ripple(rp + vec2(e, 0.0), t) - r0, ripple(rp + vec2(0.0, e), t) - r0) / e;
      float rnear = 1.0 - smoothstep(uFog.x * 0.3, uFog.x * 1.1, vDist);
      // Running water: ripples drawn out along the way the surface falls and carried downstream,
      // faster where the water is fast; on still water (lakes, the sea) the ripples above stay.
      vec2 fl = vFlow * uN / 192.0;                          // fall per cell, the same on any grid
      float run = smoothstep(0.004, 0.03, length(fl));
      vec2 fdir = normalize(fl + 1e-6), fperp = vec2(-fdir.y, fdir.x);
      vec2 pp = vPos.xz * 192.0 / uN;
      float fast = clamp(vS / 9.0, 0.0, 1.0);
      float tf = uTime * (0.4 + 2.2 * fast);
      float a0 = dot(pp, fdir), c0 = dot(pp, fperp);
      float st = vnoise(vec2(a0 * 0.6 - tf, c0 * 2.2)) * 0.65 + vnoise(vec2(a0 * 1.3 - tf * 1.4, c0 * 4.4)) * 0.35;
      float sa = vnoise(vec2((a0 + 0.2) * 0.6 - tf, c0 * 2.2)) * 0.65 + vnoise(vec2((a0 + 0.2) * 1.3 - tf * 1.4, c0 * 4.4)) * 0.35;
      float sc = vnoise(vec2(a0 * 0.6 - tf, (c0 + 0.2) * 2.2)) * 0.65 + vnoise(vec2(a0 * 1.3 - tf * 1.4, (c0 + 0.2) * 4.4)) * 0.35;
      vec2 sgrad = ((sa - st) * fdir + (sc - st) * fperp) / 0.2;
      vec3 still = normalize(n - vec3(grad.x, 0.0, grad.y) * 0.05 * (0.35 + 0.65 * rnear));
      vec3 moving = normalize(normalize(vN) - vec3(sgrad.x, 0.0, sgrad.y) * 0.02 * (0.35 + 0.65 * rnear));
      n = normalize(mix(still, moving, run));
      // Colour from the real depth: shallow water shows its bed (sand and gravel, a little green),
      // deeper water turns blue-green and then dark, as light is taken up on the way down and back.
      float depthM = max(vDepth, 0.0) * 1500.0 / 42.0 * 192.0 / uN;
      depthM = max(depthM, (0.25 + 1.6 * rb.g) * smoothstep(0.3, 0.8, rb.a));
      float absorb = 1.0 - exp(-depthM / 1.2);
      // all water reads as water: a lighter blue where shallow, deepening to dark blue (no sandy
      // bed showing through: flooded fields and shallow sea looked like wet land)
      vec3 shallowC = vec3(0.24, 0.5, 0.63), deepC = vec3(0.1, 0.3, 0.45);
      vec3 col = mix(shallowC, deepC, smoothstep(0.15, 1.0, absorb));
      float depth = absorb;
      // a river in spate is brown with the mud it carries
      col = mix(col, vec3(0.5, 0.43, 0.31), rb.b * 0.65 * smoothstep(0.3, 0.8, rb.a));
      // white water where it runs fast: streaks of foam along the flow
      col = mix(col, vec3(0.88, 0.93, 0.94), smoothstep(0.7, 0.9, st) * smoothstep(0.55, 0.9, fast) * run * 0.45);
      // under a cloud the water is a little darker and has no sun glint
      float shade = cloudShadow(vPos, uLight);
      col *= 1.0 - 0.2 * shade;
      float spec = pow(max(dot(reflect(-uLight, n), vView), 0.0), 80.0) * (1.0 - shade);
      float fres = pow(1.0 - max(dot(n, vView), 0.0), 4.0);
      col = mix(col, uSky * 0.95, fres * 0.5) + spec * mix(0.35, 0.15, run);
      float haze = smoothstep(uFog.x, uFog.y, vDist);
      // a crisp edge (about a pixel wide whatever the distance) with a thin light rim where it
      // meets the land; shallow water still lets the ground show through
      float ew = max(fwidth(vW), 0.004), er = max(fwidth(rb.a), 0.02);
      float aL = smoothstep(0.07 - ew, 0.07 + ew, vW), aR = smoothstep(0.5 - er, 0.5 + er, rb.a);
      float a = max(aL, aR) * (0.86 + 0.12 * depth);   // mostly opaque: the land under the water does not show
      // the light rim only on the outer edge of lakes and ribbons together, not where one meets the other
      float rim = max((1.0 - smoothstep(0.07 + ew, 0.07 + ew * 3.0, vW)) * aL * (1.0 - aR), (1.0 - smoothstep(0.5 + er, 0.5 + er * 3.0, rb.a)) * aR * (1.0 - aL));
      col = mix(col, vec3(0.86, 0.93, 0.95), rim * 0.25);
      gl_FragColor = vec4(mix(col, uSky, haze * 0.35), a);
    }`,
});

// River ribbons: the C++ core hands over each river's centre line with its flow (Display::
// traceLines). Here each line is smoothed (Chaikin's corner cutting, twice: the lines run from cell
// to cell in eight directions), its flow kept from shrinking downstream, and it is painted as a
// ribbon whose width grows with the square root of the flow (as real channels widen downstream,
// width ~ discharge^0.5) onto a picture four times finer than the grid. Each new painting is
// blended into the last (30% at a time, about seven times a second), so a river that shifts glides
// instead of jumping a cell at a time, and joined pieces never part: a line is one stroke.
const RIVER_S = Math.min(1024, 4 * N);
const RIVER_SHOW = +(params.get('rivershow') || 0.035);   // flow from which a channel is drawn
const riverFresh = document.createElement('canvas'), riverAcc = document.createElement('canvas');
riverFresh.width = riverFresh.height = riverAcc.width = riverAcc.height = RIVER_S;
const riverFreshCtx = riverFresh.getContext('2d'), riverAccCtx = riverAcc.getContext('2d');
const riverTex = new THREE.CanvasTexture(riverAcc);
riverTex.flipY = false;
let riverFirst = true, riverTick = 0;
// Banks a village keeps (the core marks their channel cells: 1 stone, 2 wattle; see useTerrain)
// are painted as a band a little wider than the river along those reaches, red for stone, green
// for wattle; the ground shows it just outside the ribbon. Repainted only when the reaches change.
const bankKind = new Uint8Array(N * N);
const bankCanvas = document.createElement('canvas');
bankCanvas.width = bankCanvas.height = RIVER_S;
const bankCtx = bankCanvas.getContext('2d');
const bankTex = new THREE.CanvasTexture(bankCanvas);
bankTex.flipY = false;
bankTex.generateMipmaps = false;
bankTex.minFilter = THREE.LinearFilter;
let bankKey = '';
// Levees (works 1): a soft band along the levee's cells, which the ground draws as an earth bank
// (a pale crest, a sunny and a shaded side). Weirs (works 2): a wall of stone along the weir's cells.
const leveeCanvas = document.createElement('canvas');
leveeCanvas.width = leveeCanvas.height = RIVER_S;
const leveeCtx = leveeCanvas.getContext('2d');
const leveeTex = new THREE.CanvasTexture(leveeCanvas);
leveeTex.flipY = false; leveeTex.generateMipmaps = false; leveeTex.minFilter = THREE.LinearFilter;
let leveeKey = '', fakeLevee = [];   // fakeLevee: cells from ?debug's __fakeLevee
naturalTerrainMat.uniforms.tLevee.value = leveeTex;
function paintLevees(works) {
  const cells = [];
  for (let i = 0; i < works.length; i++) if (works[i] === 1) cells.push(i);
  cells.push(...fakeLevee);
  const key = cells.join(',');
  if (key === leveeKey) return;
  leveeKey = key;
  const g = leveeCtx, S = RIVER_S, sc = S / (N - 1), k = N / 192;
  g.clearRect(0, 0, S, S);
  g.filter = 'blur(1px)';
  g.strokeStyle = '#f00';
  g.lineCap = 'round'; g.lineJoin = 'round'; g.lineWidth = 0.75 * k * sc;
  g.beginPath();
  const on = new Set(cells);
  for (const i of cells) {
    const x = i % N, y = (i - x) / N;
    g.moveTo(x * sc + 0.01, y * sc); g.lineTo(x * sc, y * sc);
    for (const [dx, dy] of [[1, 0], [0, 1], [1, 1], [-1, 1]]) {
      if (!on.has(i + dy * N + dx)) continue;
      g.moveTo(x * sc, y * sc); g.lineTo((x + dx) * sc, (y + dy) * sc);
    }
  }
  g.stroke();
  leveeTex.needsUpdate = true;
}
function drawRivers(L) {
  const g = riverFreshCtx, S = RIVER_S, sc = S / (N - 1), k = N / 192;
  g.clearRect(0, 0, S, S);
  g.lineCap = 'round'; g.lineJoin = 'round';
  // segments are gathered by width (a dozen steps) and depth, and stroked a group at a time
  const groups = new Map(), banks = [];
  for (let p = 0; p < L.length;) {
    const n = L[p];
    let pts = [];
    let qmax = 0;
    for (let j = 0; j < n; j++) {
      const q = Math.max(L[p + 3 + 4 * j], qmax);          // the flow does not shrink downstream
      qmax = Math.max(qmax, q);
      pts.push([L[p + 1 + 4 * j], L[p + 2 + 4 * j], q, L[p + 4 + 4 * j]]);
    }
    p += 1 + 4 * n;
    for (let it = 0; it < 2; it++) {
      const out = [pts[0]];
      for (let i = 0; i + 1 < pts.length; i++) {
        const a = pts[i], b = pts[i + 1];
        out.push([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1], 0.75 * a[2] + 0.25 * b[2], 0.75 * a[3] + 0.25 * b[3]],
                 [0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1], 0.25 * a[2] + 0.75 * b[2], 0.25 * a[3] + 0.75 * b[3]]);
      }
      out.push(pts[pts.length - 1]);
      pts = out;
    }
    for (let i = 0; i + 1 < pts.length; i++) {
      const q = (pts[i][2] + pts[i + 1][2]) / 2;
      // small headwater channels (a metre or two wide, under the trees) are not drawn: a stream
      // shows from where it carries a visible flow on, and since flow only grows downstream it
      // stays unbroken from there
      if (q < RIVER_SHOW) continue;
      // after rain a river runs higher and wider for a while, and brown with mud when it is in
      // spate (the swell: its flow over the last weeks against its ten-year flow)
      const swell = (pts[i][3] + pts[i + 1][3]) / 2;
      const w0 = Math.min(2.3, Math.max(0.3, 0.28 * Math.sqrt(q / 0.025))) * k, w = w0 * Math.min(1.6, Math.max(0.8, swell));   // cells
      const bk = bankKind[Math.round(pts[i][1]) * N + Math.round(pts[i][0])];
      if (bk) banks.push(bk, Math.round(pts[i][0] * 8) / 8, Math.round(pts[i][1] * 8) / 8, Math.round(pts[i + 1][0] * 8) / 8, Math.round(pts[i + 1][1] * 8) / 8, Math.round(w0 * 4) / 4);
      const wb = Math.round(w * sc * 2) / 2, db = Math.round(Math.sqrt(Math.min(q * swell, 0.5) / 0.5) * 8);
      const tb = Math.round(Math.min(1, Math.max(0, (swell - 1.3) / 0.9)) * 4);
      const key = wb * 1000 + db * 10 + tb;
      let gr = groups.get(key);
      if (!gr) groups.set(key, gr = { w: wb, d: db, t: tb, seg: [] });
      gr.seg.push(pts[i][0] * sc, pts[i][1] * sc, pts[i + 1][0] * sc, pts[i + 1][1] * sc);
    }
  }
  for (const gr of [...groups.values()].sort((a, b) => a.w - b.w)) {
    g.lineWidth = Math.max(1, gr.w);
    g.strokeStyle = `rgb(255,${Math.round(gr.d * 255 / 8)},${Math.round(gr.t * 255 / 4)})`;
    g.beginPath();
    for (let i = 0; i < gr.seg.length; i += 4) { g.moveTo(gr.seg[i], gr.seg[i + 1]); g.lineTo(gr.seg[i + 2], gr.seg[i + 3]); }
    g.stroke();
  }
  const key = banks.join(',');
  if (key !== bankKey) {
    bankKey = key;
    const b = bankCtx;
    b.clearRect(0, 0, S, S);
    b.lineCap = 'round'; b.lineJoin = 'round';
    b.filter = 'blur(1px)';   // a soft edge: a hard one, magnified close up, shows the texture's pixels as steps
    for (let i = 0; i < banks.length; i += 6) {
      b.strokeStyle = banks[i] === 1 ? 'rgb(255,0,0)' : 'rgb(0,255,0)';
      b.lineWidth = (banks[i + 5] + 1.0 * k) * sc;   // the river and a strip of bank either side
      b.beginPath(); b.moveTo(banks[i + 1] * sc, banks[i + 2] * sc); b.lineTo(banks[i + 3] * sc, banks[i + 4] * sc); b.stroke();
    }
    bankTex.needsUpdate = true;
  }
  const a = riverAccCtx, f = riverFirst ? 1 : 0.15;
  riverFirst = false;
  a.globalCompositeOperation = 'destination-out';
  a.fillStyle = `rgba(0,0,0,${f})`;
  a.fillRect(0, 0, S, S);
  a.globalCompositeOperation = 'lighter';
  a.globalAlpha = f;
  a.drawImage(riverFresh, 0, 0);
  a.globalAlpha = 1;
  a.globalCompositeOperation = 'source-over';
  riverTex.needsUpdate = true;
}
if (RIVER_LINES) {
  // the natural look draws running water from the ribbons and standing water from the lake grid
  naturalWaterMat.uniforms.tVis = { value: tex.lake };
  naturalTerrainMat.uniforms.tVis = { value: tex.lake };
  naturalWaterMat.uniforms.tRiver = { value: riverTex };
  naturalTerrainMat.uniforms.tRiver = { value: riverTex };
  naturalTerrainMat.uniforms.tBank.value = bankTex;
} else { naturalTerrainMat.uniforms.tRiver = { value: blankTex }; naturalTerrainMat.uniforms.tBank.value = blankTex; }

// ?debug: window.__water() measures the running water as the screen draws it (both ways, on a
// 512 x 512 raster of the map, standing water left out): how many separate pieces, how many tiny
// ones, how many pixels, and the share of pixels that changed since the last call.
if (params.has('debug')) {
  window.__villages = () => villageList.map((v) => v.slice());
  // draw a levee along the given cells (to check how levees look without waiting for one)
  window.__fakeLevee = (cells) => { fakeLevee = cells.map(([x, y]) => y * N + x); leveeKey = ''; paintLevees(tex.works.image.data); };
  window.__burn = () => { const d = tex.burn.image.data; let best = -1, bv = 0; for (let i = 0; i < d.length; i++) if (d[i] > bv) { bv = d[i]; best = i; } return best < 0 ? null : [best % N, Math.floor(best / N), bv]; };
  window.__works = (kind) => { const d = tex.works.image.data, out = []; for (let i = 0; i < d.length; i++) if (d[i] === kind) out.push([i % N, Math.floor(i / N)]); return out; };
  // look straight down at a cell from a height (for close-up checks)
  window.__look = (x, y, h) => {
    const t = new THREE.Vector3(x - C, groundH[Math.round(y) * N + Math.round(x)], y - C);
    controls.target.copy(t); camera.position.set(t.x, t.y + h, t.z + h * 0.35); controls.update();
  };
  window.__guard = () => { const out = []; for (let i = 0; i < bankKind.length; i++) if (bankKind[i]) out.push([i % N, Math.floor(i / N), bankKind[i]]); return out; };
  window.__roofs = () => [...houseCache.values()].map((c) => c.homes.slice(0, 4).map((h) => [h.region, h.style, h.kind || '']));
  let prev = null;
  window.__water = () => {
    const R = 512, mask = new Uint8Array(R * R), lake = tex.lake.image.data, vis = tex.vis.image.data;
    const at = (d, gx, gy) => {   // bilinear, as the GPU reads it
      const x0 = Math.min(N - 2, Math.floor(gx)), y0 = Math.min(N - 2, Math.floor(gy)), fx = gx - x0, fy = gy - y0;
      const i = y0 * N + x0;
      return (d[i] * (1 - fx) + d[i + 1] * fx) * (1 - fy) + (d[i + N] * (1 - fx) + d[i + N + 1] * fx) * fy;
    };
    const img = RIVER_LINES ? riverAccCtx.getImageData(0, 0, RIVER_S, RIVER_S).data : null;
    let px = 0;
    for (let y = 0; y < R; y++) for (let x = 0; x < R; x++) {
      const gx = x * (N - 1) / R, gy = y * (N - 1) / R;
      // ribbons: any covered pixel of the finer picture in this one (thin lines are not chopped);
      // standing water is left out only for the grid drawing, which cannot tell the two apart
      let on;
      if (RIVER_LINES) {
        const f = RIVER_S / R, x0 = Math.floor(x * f), y0 = Math.floor(y * f);
        on = false;
        for (let yy = y0; yy < y0 + f && !on; yy++) for (let xx = x0; xx < x0 + f; xx++) if (img[(yy * RIVER_S + xx) * 4 + 3] > 127) { on = true; break; }
      } else {
        if (at(lake, gx, gy) > 0.07) continue;
        on = at(vis, gx, gy) > 0.07;
      }
      if (on) { mask[y * R + x] = 1; px++; }
    }
    const seen = new Uint8Array(R * R);
    let pieces = 0, small = 0;
    for (let s0 = 0; s0 < R * R; s0++) {
      if (!mask[s0] || seen[s0]) continue;
      pieces++; let size = 0; const q = [s0]; seen[s0] = 1;
      while (q.length) {
        const i = q.pop(), x = i % R; size++;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const j = i + dy * R + dx;
          if (x + dx < 0 || x + dx >= R || j < 0 || j >= R * R || seen[j] || !mask[j]) continue;
          seen[j] = 1; q.push(j);
        }
      }
      if (size < 16) small++;
    }
    let changed = 0, union = 0;
    if (prev) for (let i = 0; i < R * R; i++) { if (mask[i] !== prev[i]) changed++; if (mask[i] || prev[i]) union++; }
    prev = mask;
    return { year: parseInt(ui.clock.textContent) || 0, px, pieces, small, changed: union ? +(changed / union).toFixed(4) : null };
  };
}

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
// The map's sides, as a cut through a model: from the ground (or the sea's surface, where the
// edge is sea) down to the base, earth below the ground and water from the sea's surface down
// to its floor. Built again when the ground changes. The base sits just under the lowest ground.
const skirtGeo = new THREE.BufferGeometry();
const skirt = new THREE.Mesh(skirtGeo, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }));
skirt.frustumCulled = false;
scene.add(skirt);
function buildSkirt(H) {
  let lo = 0;
  for (let i = 0; i < H.length; i++) if (H[i] < lo) lo = H[i];
  const bottom = lo - 0.3;
  slab.position.y = bottom - 3;
  const pos = [], col = [];
  const earth = [0.45, 0.37, 0.29], deep = [0.12, 0.27, 0.38];
  const quad = (ax, ay, az, bx, by, bz, top0, top1, bot0, bot1, c) => {
    pos.push(ax, top0, az, bx, top1, bz, bx, bot1, bz, ax, top0, az, bx, bot1, bz, ax, bot0, az);
    for (let i = 0; i < 6; i++) col.push(...c);
  };
  const sides = [[0, 0, 1, 0], [N - 1, 0, 0, 1], [N - 1, N - 1, -1, 0], [0, N - 1, 0, -1]];
  for (const [x0, y0, dx, dy] of sides) {
    for (let t = 0; t < N - 1; t++) {
      const ax = x0 + dx * t, ay = y0 + dy * t, bx = ax + dx, by = ay + dy;
      const ha = H[ay * N + ax], hb = H[by * N + bx];
      const wa = Math.max(ha, 0), wb = Math.max(hb, 0);
      if (ha < 0 || hb < 0) quad(ax - C, ay, ay - C, bx - C, by, by - C, wa, wb, ha, hb, deep);   // sea, surface to floor
      quad(ax - C, ay, ay - C, bx - C, by, by - C, ha, hb, bottom, bottom, earth);
    }
  }
  skirtGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  skirtGeo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  skirtGeo.computeVertexNormals();
}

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

// Cumulus as volumes, after the clouds of real-time skies (Schneider, "The real-time volumetric
// cloudscapes of Horizon Zero Dawn", 2015): a shape that is flat at the base, widest low down and
// rounded at the top, carved by billowing cellular noise into the heaped lobes seen from a plane,
// and lit by marching toward the sun (light is lost on the way through, Beer-Lambert), so the
// sunlit tops are white and the far sides and folds blue-grey. Each cloud is drawn inside its
// own box; the ray is marched only where it crosses the box.
const cloudNoise = (() => {
  // tileable billows: 1 - distance to the nearest random point, at three sizes
  const S = 64, data = new Uint8Array(S * S * S);
  const layer = (cells, seed) => {
    const pts = new Float32Array(cells * cells * cells * 3);
    let r = seed;
    const rnd = () => ((r = (r * 1664525 + 1013904223) >>> 0) / 4294967296);
    for (let i = 0; i < pts.length; i++) pts[i] = rnd();
    const out = new Float32Array(S * S * S), cs = S / cells;
    for (let z = 0; z < S; z++) for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const fx = x / cs, fy = y / cs, fz = z / cs, bx = Math.floor(fx), by = Math.floor(fy), bz = Math.floor(fz);
      let best = 9;
      for (let k = -1; k <= 1; k++) for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const cx = bx + i, cy = by + j, cz = bz + k;
        const w = (((cz % cells) + cells) % cells * cells + ((cy % cells) + cells) % cells) * cells + ((cx % cells) + cells) % cells;
        const dx = cx + pts[w * 3] - fx, dy = cy + pts[w * 3 + 1] - fy, dz = cz + pts[w * 3 + 2] - fz;
        const d = dx * dx + dy * dy + dz * dz;
        if (d < best) best = d;
      }
      out[(z * S + y) * S + x] = Math.max(0, 1 - Math.sqrt(best));
    }
    return out;
  };
  const a = layer(4, 11), b = layer(8, 23), c = layer(16, 37);
  for (let i = 0; i < data.length; i++) data[i] = Math.round(255 * Math.min(1, a[i] * 0.6 + b[i] * 0.28 + c[i] * 0.12));
  const t = new THREE.Data3DTexture(data, S, S, S);
  t.format = THREE.RedFormat; t.type = THREE.UnsignedByteType;
  t.minFilter = t.magFilter = THREE.LinearFilter;
  t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping;
  t.unpackAlignment = 1;
  t.needsUpdate = true;
  return t;
})();
// Five kinds of cloud from the WMO Cloud Atlas, each with its own outline (type, in aCloud2.z):
//  0 cumulus humilis: small, flat fair-weather heaps;
//  1 stratocumulus: a wide, thin layer broken into rounded clumps with gaps between;
//  2 cumulus mediocris / congestus: heaped towers with cauliflower tops;
//  3 cumulonimbus: a tall column whose top spreads downwind into a flat, smooth anvil;
//  4 cirrus: thin ice streaks high up, drawn out along the wind.
const cloudVolumeMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false,
  uniforms: { tNoise: { value: cloudNoise }, uLight: { value: LIGHT }, uSky: { value: SKY }, uFog: { value: new THREE.Vector2(N * 1.1, N * 3.2) }, uN: { value: N }, uWind: { value: new THREE.Vector2(1, 0) } },
  vertexShader: `
    attribute vec4 aCloud, aCloud2, aCloud3;
    varying vec3 vP; varying vec4 vC, vC2, vC3;
    void main() {
      vec4 wp = modelMatrix * instanceMatrix * vec4(position, 1.0);
      vP = wp.xyz; vC = aCloud; vC2 = aCloud2; vC3 = aCloud3;
      gl_Position = projectionMatrix * viewMatrix * wp;
    }`,
  fragmentShader: `
    precision highp sampler3D;
    uniform sampler3D tNoise; uniform vec3 uLight, uSky; uniform vec2 uFog, uWind; uniform float uN;
    varying vec3 vP; varying vec4 vC, vC2, vC3;
    float remap(float v, float a, float b, float c, float d) { return c + (v - a) / (b - a) * (d - c); }
    // cloud (0..1) at p; vC = (centre x, base height, centre z, radius), vC2 = (height, seed, type,
    // amount: 0 while it forms or dissolves, 1 grown)
    float density(vec3 p, bool fineToo) {
      vec3 l = p - vC.xyz; float R = vC.w, H = vC2.x, type = vC2.z, amt = vC2.w;
      float h = l.y / H;
      if (h <= 0.0 || h >= 1.0) return 0.0;
      vec3 sp = p + vec3(vC2.y * 37.0, 0.0, vC2.y * 53.0);
      vec2 xz = l.xz;
      if (type > 3.5) {
        // cirrus: fine fibres along the wind
        vec2 q = vec2(dot(xz, uWind), dot(xz, vec2(-uWind.y, uWind.x)));
        float e = 1.0 - length(q / vec2(R, R * 0.55));
        if (e <= 0.0) return 0.0;
        vec3 cp = vec3(q.x / (R * 2.0), l.y / (R * 0.3), q.y / (R * 0.35)) + vC2.y * 13.0;
        float n = texture(tNoise, cp).r * 0.65 + texture(tNoise, cp * vec3(1.9, 1.0, 2.3) + 0.37).r * 0.35;
        return clamp((n - 0.3) * 3.0, 0.0, 1.0) * smoothstep(0.0, 0.5, e) * sin(h * 3.1416) * amt * 0.9;
      }
      float rad, bigS = 1.6, fineS = 0.75, ero = 0.45, add = 0.45;
      if (type < 0.5) {
        rad = R * (0.7 + 0.3 * smoothstep(0.0, 0.3, h)) * sqrt(max(0.0, 1.0 - h * h));
        bigS = 1.3; add = 0.4;
      } else if (type < 1.5) {
        rad = R * sqrt(max(0.0, 1.0 - pow(abs(2.0 * h - 1.0), 3.0)));
        bigS = 0.9; fineS = 0.6; add = 0.1; ero = 0.3;
      } else if (type < 2.5) {
        rad = R * (0.62 + 0.38 * smoothstep(0.0, 0.3, h)) * sqrt(max(0.0, 1.0 - h * h * h));
      } else {
        float col = R * (0.6 + 0.4 * smoothstep(0.0, 0.12, h)) * (1.0 - 0.2 * smoothstep(0.3, 0.7, h)) * (1.0 - smoothstep(0.78, 0.92, h));
        float an = smoothstep(0.66, 0.8, h);
        xz -= uWind * R * 0.7 * an;                      // the anvil is blown downwind
        float anvil = R * 1.7 * sqrt(max(0.0, 1.0 - pow((h - 0.85) / 0.15, 2.0))) * an;
        rad = max(col, anvil);
        ero = mix(0.4, 0.08, an); fineS = mix(1.0, 2.0, an); add += 0.35 * an;   // the anvil is smoother and fuller
      }
      float cov = 1.0 - length(xz) / max(rad, 0.001);
      if (cov < -0.45) return 0.0;             // well outside: no texture reads
      add = add * amt - (1.0 - amt) * 0.5;      // a forming or dissolving cloud is thinner and smaller
      float big = texture(tNoise, sp / (R * bigS)).r;
      // big billows push the outline in and out: the heaped lobes (or, in stratocumulus, the clumps)
      float d = remap(big, 1.0 - clamp(cov + add, 0.0, 1.0), 1.0, 0.0, 1.0) * smoothstep(-0.4, -0.1, cov);   // no loose specks far out
      if (d <= 0.0) return 0.0;
      if (!fineToo) return clamp(d * 2.5, 0.0, 1.0) * smoothstep(0.0, 0.06, h);
      // finer billows wear the edges into smaller rounded lumps (the cauliflower look)
      float fine = texture(tNoise, sp / (R * fineS)).r;
      d = remap(d, (1.0 - fine) * ero, 1.0, 0.0, 1.0);
      d *= smoothstep(0.0, 0.06, h);           // a flat base
      return clamp(d * 2.5, 0.0, 1.0);
    }
    void main() {
      vec3 ro = cameraPosition, rd = normalize(vP - cameraPosition);
      // where the ray is inside this cloud's box (half width vC3.y)
      vec3 hw = vec3(vC3.y, 0.0, vC3.y);
      vec3 bmin = vC.xyz - hw, bmax = vC.xyz + hw + vec3(0.0, vC2.x, 0.0);
      vec3 inv = 1.0 / rd, t0 = (bmin - ro) * inv, t1 = (bmax - ro) * inv;
      vec3 tn = min(t0, t1), tf = max(t0, t1);
      float a = max(max(max(tn.x, tn.y), tn.z), 0.0), b = min(min(tf.x, tf.y), tf.z);
      if (b <= a) discard;
      const int STEPS = 44;
      float ds = (b - a) / float(STEPS);
      float t = a + ds * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);   // jitter against banding
      float T = 1.0; vec3 col = vec3(0.0);
      float sigma = 1.6 / (uN / 192.0);   // per cell: a few cells of cloud are opaque
      float ls = min(vC.w, 16.0 * uN / 192.0) * 0.12;
      // more light scattered on toward the viewer when looking toward the sun (bright rims)
      float mu = dot(rd, uLight), g = 0.6;
      float phase = 1.0 + 0.9 * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * mu, 1.5) * 0.25;
      bool thin = vC2.z > 3.5;
      for (int i = 0; i < STEPS; i++) {
        vec3 p = ro + rd * t;
        float d = density(p, true);
        if (d > 0.01) {
          // light reaching this point from the sun (thin ice clouds are lit right through)
          float od = 0.0;
          if (!thin) for (int j = 1; j <= 4; j++) od += density(p + uLight * ls * float(j) * float(j) * 0.6, false) * ls * float(j) * 1.2;
          float sun = exp(-od * sigma * 0.4);
          float powder = thin ? 1.0 : 1.0 - exp(-d * 4.0);   // dark creases between sunlit lobes
          float h = (p.y - vC.y) / vC2.x;
          vec3 amb = mix(vec3(0.5, 0.53, 0.58), vec3(0.74, 0.78, 0.84), h);
          vec3 S = amb + vec3(1.05, 1.02, 0.97) * sun * mix(0.5, 1.0, powder) * phase;
          float a1 = 1.0 - exp(-d * sigma * ds);
          col += T * a1 * S;
          T *= 1.0 - a1;
          if (T < 0.02) break;
        }
        t += ds;
      }
      float alpha = (1.0 - T) * vC3.x;
      if (alpha < 0.003) discard;
      col /= max(1.0 - T, 1e-3);
      float haze = smoothstep(uFog.x, uFog.y, length(vP - cameraPosition));
      gl_FragColor = vec4(mix(col, uSky, haze * 0.3), alpha);
    }`,
});
const cloudBox = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
const cloudA = new THREE.InstancedBufferAttribute(new Float32Array(MAX_CLOUDS * 4), 4);
const cloudB = new THREE.InstancedBufferAttribute(new Float32Array(MAX_CLOUDS * 4), 4);
const cloudC = new THREE.InstancedBufferAttribute(new Float32Array(MAX_CLOUDS * 4), 4);
cloudBox.setAttribute('aCloud', cloudA);
cloudBox.setAttribute('aCloud2', cloudB);
cloudBox.setAttribute('aCloud3', cloudC);
const cloudVolumes = new THREE.InstancedMesh(cloudBox, cloudVolumeMat, MAX_CLOUDS);
cloudVolumes.count = 0;
cloudVolumes.frustumCulled = false;
cloudVolumes.renderOrder = 3;
scene.add(cloudVolumes);
const CLOUD_BASE = TOP + 5 * N / 192;
// Rain under a raining cloud: a grey curtain of falling streaks from the cloud base to the ground,
// leaning downwind. It always faces the camera (turning about the upright), the ground hides its
// foot, and its edges are ragged. From straight above it is edge-on and barely shows, as real rain
// seen from above.
const rainMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false,
  uniforms: { uTime: { value: 0 }, uWind: cloudVolumeMat.uniforms.uWind, uSky: { value: SKY }, uFog: { value: new THREE.Vector2(N * 1.1, N * 3.2) } },
  vertexShader: `
    attribute vec4 aRain, aRain2;
    uniform vec2 uWind;
    varying vec2 vUV; varying float vSeed, vStrength, vDist;
    void main() {
      // aRain = (centre x, top, centre z, half width); aRain2 = (height, seed, strength, -)
      vec3 toCam = cameraPosition - aRain.xyz;
      vec3 side = normalize(vec3(toCam.z, 0.0, -toCam.x) + vec3(1e-4, 0.0, 0.0));
      float down = -position.y;                      // 0 at the cloud base, 1 at the ground
      vec3 p = aRain.xyz + side * position.x * 2.0 * aRain.w - vec3(0.0, down * aRain2.x, 0.0)
             + vec3(uWind.x, 0.0, uWind.y) * down * aRain2.x * 0.25;   // falls leaning downwind
      vUV = vec2(position.x, down); vSeed = aRain2.y; vStrength = aRain2.z;
      vec4 mv = viewMatrix * vec4(p, 1.0);
      vDist = length(mv.xyz);
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: NOISE + `
    uniform float uTime; uniform vec3 uSky; uniform vec2 uFog;
    varying vec2 vUV; varying float vSeed, vStrength, vDist;
    void main() {
      float u = vUV.x, v = vUV.y;
      // ragged sides, wider toward the ground, thinning out as it falls
      float edge = abs(u) * (1.1 - 0.25 * v) + (vnoise(vec2(u * 3.0 + vSeed * 17.0, v * 2.5 + vSeed * 5.0)) - 0.5) * 0.25;
      float body = 1.0 - smoothstep(0.15, 0.5, edge);
      float streak = 0.6 + 0.25 * vnoise(vec2(u * 34.0 + vSeed * 31.0, v * 5.0 - uTime * 3.0)) + 0.15 * vnoise(vec2(u * 90.0, v * 12.0 - uTime * 6.0));
      float a = body * streak * smoothstep(0.0, 0.06, v) * (1.0 - 0.25 * v) * vStrength * 0.62;
      if (a < 0.004) discard;
      vec3 col = vec3(0.56, 0.6, 0.68);
      float haze = smoothstep(uFog.x, uFog.y, vDist);
      gl_FragColor = vec4(mix(col, uSky, haze * 0.3), a);
    }`,
});
const rainGeo = new THREE.PlaneGeometry(1, 1, 1, 8).translate(0, -0.5, 0);
const rainA = new THREE.InstancedBufferAttribute(new Float32Array(MAX_CLOUDS * 4), 4);
const rainB = new THREE.InstancedBufferAttribute(new Float32Array(MAX_CLOUDS * 4), 4);
rainGeo.setAttribute('aRain', rainA);
rainGeo.setAttribute('aRain2', rainB);
const rainShafts = new THREE.InstancedMesh(rainGeo, rainMat, MAX_CLOUDS);
rainShafts.count = 0;
rainShafts.frustumCulled = false;
rainShafts.renderOrder = 2;
scene.add(rainShafts);
cloudUniforms.uCloudMid.value = CLOUD_BASE + 8 * N / 192;

// ---- weather to look at (natural look) ----
// The model's rain systems cross the map in about a year of game time, which is a few seconds on
// screen: too fast to watch. So the clouds drawn here are their own slow weather: they drift
// across in a couple of minutes, form and dissolve, and only follow the model in the large: the
// wind's direction, how much rain is about (more and bigger heaps, then towers), and a great
// storm (a cumulonimbus). The model's rain itself is unchanged.
const KIND = [
  // radius (cells at N 192), height / radius, half width of the box / radius, shadow strength
  { r: [5, 9], h: [0.45, 0.6], w: 1.2, sh: 0.55 },     // 0 cumulus humilis
  { r: [20, 30], h: [0.14, 0.2], w: 1.1, sh: 0.6 },    // 1 stratocumulus
  { r: [9, 15], h: [0.8, 1.4], w: 1.2, sh: 0.8 },      // 2 cumulus mediocris / congestus
  { r: [10, 13], h: [3.0, 3.6], w: 3.0, sh: 0.9 },     // 3 cumulonimbus
  { r: [28, 42], h: [0.08, 0.12], w: 1.05, sh: 0.12 }, // 4 cirrus
];
const weather = { list: [], wind: new THREE.Vector2(1, 0), wet: 0.4, storm: 0, prev: new Map(), spawnIn: 0, frame: 0, started: false };
const wrand = (() => { let r = (seed * 2654435761) >>> 0 || 1; return () => ((r = (r * 1664525 + 1013904223) >>> 0) / 4294967296); })();
// from each picture of the model: the wind (systems matched by their radius, a random number of
// their own), how wet it is now, and whether a great storm is about
function readWeather(cs) {
  const k = N / 192;
  let sx = 0, sy = 0, cover = 0, storm = 0;
  const next = new Map();
  for (const [x, y, r, p] of cs) {
    const o = weather.prev.get(r);
    // the player's rain (the rain tool makes a small, strong system where it is tapped): a
    // towering cumulus appears right there, already grown
    if (!o && p >= 3.9 && Math.abs(r - 14 * k) < 1e-6 && weather.started) {
      const c = newCloud(false);
      Object.assign(c, { kind: 2, R: 13 * k, H: 13 * k * 1.4, rain: 1, tool: true, x: x - (N - 1) / 2, z: y - (N - 1) / 2, age: 12, life: 80, speed: N / 140 * 0.6 });
      weather.list.push(c);
    }
    if (o && Math.abs(x - o[0]) + Math.abs(y - o[1]) < 20 * k) { sx += x - o[0]; sy += y - o[1]; }
    next.set(r, [x, y]);
    cover += Math.min(p, 3) * r * r;
    if (p > 1.6) storm = 1;
  }
  weather.prev = next;
  weather.model = cs;
  if (Math.hypot(sx, sy) > 1e-6) {
    weather.wind.lerp(new THREE.Vector2(sx, sy).normalize(), 0.2).normalize();
    cloudVolumeMat.uniforms.uWind.value.copy(weather.wind);
  }
  weather.wet += (Math.min(1, cover / (N * N) / 2.5) - weather.wet) * 0.05;
  weather.storm = storm;
}
function pickKind() {
  if (params.has('cloudkind')) return +params.get('cloudkind');   // ?cloudkind=3: only that kind (screenshots)
  const w = weather.wet;
  // cirrus (4) is off for now: its fine streaks do not read yet from this far
  const weights = [1.0 - 0.6 * w, 0.25 + 0.45 * w, 0.15 + 1.0 * w, weather.storm ? 0.5 : 0.02 * w, 0];
  let t = wrand() * weights.reduce((a, b) => a + b);
  for (let i = 0; i < weights.length; i++) { t -= weights[i]; if (t <= 0) return i; }
  return 0;
}
function newCloud(anywhere) {
  const k = N / 192, kind = pickKind(), K = KIND[kind];
  const R = (K.r[0] + wrand() * (K.r[1] - K.r[0])) * k;
  const H = R * (K.h[0] + wrand() * (K.h[1] - K.h[0]));
  const w = weather.wind, side = (wrand() - 0.5) * N * 1.3;
  // upwind, just off the map, or (at the start) anywhere along the way across
  const back = anywhere ? (wrand() - 0.5) * N : -(N * 0.5 + R * K.w);
  // how hard a cloud of this kind rains where the model has rain falling (stepWeather): a
  // cumulonimbus hardest, a towering cumulus well, a stratocumulus a little, fair-weather heaps
  // and cirrus not at all
  const rain = [0, 0.4, 0.8, 1, 0][kind];
  return {
    kind, R, H, rain, seed: wrand(), age: anywhere ? 30 + wrand() * 60 : 0, life: 90 + wrand() * 120,
    x: w.x * back - w.y * side, z: w.y * back + w.x * side,
    speed: N / 140 * (kind === 4 ? 1.6 : 0.8 + 0.4 * wrand()),   // cells a second; high cirrus run faster
    base: kind === 4 ? CLOUD_BASE + 45 * k : CLOUD_BASE + (kind === 1 ? -2 * k : 0),
  };
}
function stepWeather(dt) {
  const L = weather.list, k = N / 192, half = (N - 1) / 2;
  if (!weather.started) { weather.started = true; for (let i = 0; i < 8; i++) L.push(newCloud(true)); }
  const target = Math.round(7 + 9 * weather.wet + weather.storm * 2);
  weather.spawnIn -= dt;
  if (L.length < Math.min(target, MAX_CLOUDS) && weather.spawnIn <= 0) { L.push(newCloud(false)); weather.spawnIn = 2 + wrand() * 4; }
  const w = weather.wind;
  for (const c of L) { c.x += w.x * c.speed * dt; c.z += w.y * c.speed * dt; c.age += dt; }
  // Rain shows only where the model has rain falling just now (its rain systems cross the map in
  // seconds; a cloud's shaft comes and goes with them, eased over about a second), so the shafts
  // seen and the rivers rising after them go together. The player's rain always falls.
  const M = weather.model || [];
  for (const c of L) {
    let here = c.tool ? 1 : 0;
    for (const [mx, my, mr, mp] of M) {
      const d2 = (mx - half - c.x) ** 2 + (my - half - c.z) ** 2;
      if (d2 < mr * mr) here += Math.min(mp, 2) * (1 - d2 / (mr * mr));
    }
    c.wetNow = (c.wetNow || 0) + (Math.min(1, here) - (c.wetNow || 0)) * Math.min(1, dt * 1.5);
  }
  // gone once it has dissolved or blown past the far side
  weather.list = L.filter((c) => c.age < c.life && (c.x * w.x + c.z * w.y) < N * 0.5 + c.R * KIND[c.kind].w);
  if (weather.list.length > MAX_CLOUDS) weather.list.length = MAX_CLOUDS;
  const m4 = new THREE.Matrix4(), blobs = [];
  // far clouds first: they are see-through at the edges and drawn without depth, so a cloud drawn
  // later lies over one drawn earlier; in list order a far cloud could cover a near one
  const cam = camera.position;
  let nRain = 0;
  const far = (c) => (c.x - cam.x) ** 2 + (c.base + c.H * 0.5 - cam.y) ** 2 + (c.z - cam.z) ** 2;
  weather.list.sort((a, b) => far(b) - far(a));
  weather.list.forEach((c, i) => {
    const K = KIND[c.kind], f = c.age / c.life;
    const amount = Math.min(1, f / 0.15) * Math.min(1, (1 - f) / 0.2);     // forms, then dissolves
    const edge = half - Math.max(Math.abs(c.x), Math.abs(c.z));            // grows in over the map's edge
    const grow = Math.max(0, Math.min(1, edge / (c.kind === 4 ? 0.3 * c.R : c.R)));
    const camUp = camera.position.y - (c.base + c.H);
    // fade when the camera comes down near the cloud's height, or close to the cloud itself
    const camD = Math.hypot(c.x - camera.position.x, c.base + c.H * 0.5 - camera.position.y, c.z - camera.position.z);
    const near = Math.min(1, Math.max(0, (camUp + 0.05 * N) / (0.12 * N))) * Math.min(1, Math.max(0, (camD - 1.3 * c.R * KIND[c.kind].w) / (0.4 * c.R * KIND[c.kind].w)));   // quickly: a half-faded cloud looked like a ghost
    const R = c.R * (0.4 + 0.6 * grow), H = c.H * (0.5 + 0.5 * grow), W = R * K.w;
    cloudA.setXYZW(i, c.x, c.base, c.z, R);
    cloudB.setXYZW(i, H, c.seed, c.kind, amount * Math.min(1, grow * 3));
    cloudC.setXYZW(i, near, W, 0, 0);
    m4.makeScale(2 * W, H, 2 * W).setPosition(c.x, c.base, c.z);
    cloudVolumes.setMatrixAt(i, m4);
    // rain from a grown cloud (not while it forms or dissolves); under a cumulonimbus only below
    // its column, not its anvil
    if (c.rain > 0) {
      const strength = c.rain * Math.min(1, (c.wetNow || 0) * 1.6) * Math.max(0, Math.min(1, (amount - 0.5) / 0.4)) * Math.min(1, grow * 3) * near;
      if (strength > 0.01 && nRain < MAX_CLOUDS) {
        rainA.setXYZW(nRain, c.x, c.base + 0.5 * k, c.z, R * (c.kind === 3 ? 0.8 : c.kind === 1 ? 0.75 : 0.7));
        rainB.setXYZW(nRain, c.base + 0.5 * k, c.seed, strength, 0);
        nRain++;
      }
    }
    // the shadow, moved to where it is read: the line to the sun crosses uCloudMid there
    const hc = c.base + H * 0.35 - cloudUniforms.uCloudMid.value;
    blobs.push([c.x - LIGHT.x / LIGHT.y * hc, c.z - LIGHT.z / LIGHT.y * hc, R * (c.kind === 3 ? 1.4 : 1), c.seed, K.sh * amount * Math.min(1, grow * 3), c.kind]);
  });
  cloudVolumes.count = weather.list.length;
  rainShafts.count = nRain;
  rainA.needsUpdate = rainB.needsUpdate = true;
  cloudVolumes.instanceMatrix.needsUpdate = true;
  cloudA.needsUpdate = cloudB.needsUpdate = cloudC.needsUpdate = true;
  if (weather.frame++ % 3 === 0) paintCloudShadows(blobs);
}
// A cloud's shadow: its footprint, a cluster of soft round patches (the heaps) with a seed of its
// own, so the edge is lumpy like the cloud's; a stratocumulus casts many small patches.
function paintCloudShadows(blobs) {
  const g = cloudShadowCtx, S = SHADOW_S, sc = S / (2 * N);
  g.clearRect(0, 0, S, S);
  for (const [x, z, R, seed, strength, kind] of blobs) {
    let r = Math.floor(seed * 1e6) || 1;
    const rnd = () => ((r = (r * 1664525 + 1013904223) >>> 0) / 4294967296);
    g.globalAlpha = strength;
    const n = kind === 1 ? 14 : 7;
    for (let k = 0; k < n; k++) {
      const a = rnd() * Math.PI * 2;
      const d = kind === 1 ? R * 0.85 * Math.sqrt(rnd()) : k ? R * (0.25 + 0.35 * rnd()) : 0;
      const rr = kind === 1 ? R * (0.12 + 0.12 * rnd()) : R * (k ? 0.35 + 0.25 * rnd() : 0.6);
      const px = (x + Math.cos(a) * d + N) * sc, pz = (z + Math.sin(a) * d + N) * sc;
      const gr = g.createRadialGradient(px, pz, 0, px, pz, rr * sc);
      // soft all the way out: a hard rim drew each small cloud's shadow as a disc
      gr.addColorStop(0, 'rgba(0,0,0,0.85)'); gr.addColorStop(0.45, 'rgba(0,0,0,0.6)'); gr.addColorStop(1, 'rgba(0,0,0,0)');
      g.fillStyle = gr;
      g.fillRect(px - rr * sc, pz - rr * sc, 2 * rr * sc, 2 * rr * sc);
    }
  }
  g.globalAlpha = 1;
  cloudShadowTex.needsUpdate = true;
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
    const H = (h.ruin ? 0.2 : 0.56) * h.s;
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
// tiles, slates or wooden shingles in courses, darker at the eaves, with a ridge; tree crowns in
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
          // walls of a box 1 x 0.34 x 0.7 standing on y = 0: render or stone (per house colour),
          // lighter stone at the corners, a plinth, plain windows with a light frame and a door
          bool front = abs(n.z) > 0.7, side = abs(n.x) > 0.7;
          col *= 0.93 + 0.1 * vnoise(p.xy * 38.0 + p.z * 17.0) + 0.04 * vnoise(p.xy * 120.0);
          float corner = front ? band(abs(p.x), 0.46, 0.6) : band(abs(p.z), 0.31, 0.4);
          col = mix(col, col * 1.08 + 0.04, corner * (front || side ? 0.8 : 0.0));
          col = mix(col, vec3(0.55, 0.53, 0.5) * (0.85 + 0.3 * vnoise(p.xz * 60.0)), band(p.y, -0.1, 0.035));   // plinth
          if (front) {
            float wx = abs(abs(p.x) - 0.28);
            float frame = band(p.y, 0.125, 0.255) * band(wx, 0.0, 0.08);
            float glass = band(p.y, 0.14, 0.24) * band(wx, 0.0, 0.065);
            col = mix(col, vec3(0.85, 0.83, 0.78), frame);
            col = mix(col, vec3(0.14, 0.15, 0.17), glass);
            col = mix(col, vec3(0.32, 0.24, 0.18), band(p.y, 0.035, 0.26) * band(abs(p.x), 0.0, 0.065) * step(0.0, p.z));   // door
          }
          col *= mix(0.74, 1.0, smoothstep(0.0, 0.1, p.y));       // darker at the foot
          col *= mix(1.0, 0.8, smoothstep(0.27, 0.34, p.y));      // under the eaves
        #elif PART == 1
          // the pitched roof: ridge along x at y = 0.56, eaves at y = 0.34, |z| = 0.44; clay tiles,
          // slates or wooden shingles, laid in courses with staggered joints
          float down = clamp((0.56 - p.y) / 0.22, 0.0, 1.0);        // 0 at the ridge, 1 at the eave
          if (abs(n.x) > 0.8) { col *= 0.62; }                      // the gable ends
          else {
            float rows = vStyle > 1.5 ? 16.0 : vStyle > 0.5 ? 13.0 : 10.0;
            float rr = down * rows, row = floor(rr), fr = fract(rr);
            float width = vStyle > 1.5 ? 0.6 + 0.8 * hash(vec2(row, 3.1)) : 1.0;   // shingles vary
            float seam = fract(p.x * (vStyle > 1.5 ? 22.0 : vStyle > 0.5 ? 13.0 : 18.0) / width + row * 0.5);
            float tile = smoothstep(0.0, 0.18, fr) * (0.82 + 0.18 * smoothstep(0.0, 0.1, seam) * smoothstep(1.0, 0.9, seam));
            if (vStyle < 0.5) tile *= 0.9 + 0.1 * sin(seam * 6.2832);   // the curve of round tiles
            float each = hash(vec2(row, floor(p.x * 18.0 / width + row * 0.5)));
            col *= (0.7 + 0.32 * tile) * (vStyle > 1.5 ? 0.82 + 0.3 * each : 0.92 + 0.16 * each);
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
        #elif PART == 4
          // a weir: a wall of dressed stone (box 1 x 1 x 1, long in x), blocks in courses with
          // staggered joints, a lighter coping on top, darker and wet toward the foot
          float course = p.y * 9.0, row = floor(course);
          float along = (abs(n.x) > 0.7 ? p.z : p.x) * 7.0 + row * 0.5;
          float joint = max(1.0 - smoothstep(0.0, 0.08, abs(fract(course) - 0.5) - 0.42), 1.0 - smoothstep(0.0, 0.06, abs(fract(along) - 0.5) - 0.44));
          col = vec3(0.62, 0.6, 0.56) * (0.82 + 0.3 * vnoise(vec2(floor(along), row) * 3.1));
          col = mix(col, vec3(0.36, 0.35, 0.33), joint * 0.7 * (1.0 - step(0.9, n.y)));
          if (n.y > 0.9) col = vec3(0.7, 0.68, 0.63) * (0.9 + 0.15 * vnoise(p.xz * 30.0));
          col *= mix(0.62, 1.0, smoothstep(0.0, 0.55, p.y));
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
// one-storey proportions: walls about a third of the length high, a roof pitch near 27 degrees
const bodyGeo = new THREE.BoxGeometry(1, 0.34, 0.7).translate(0, 0.17, 0);
const roofGeo = (() => {
  // a gable roof, ridge along x, with a little overhang at the eaves
  const L = 0.58, W = 0.44, a = 0.34, b = 0.56;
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
  [0.68, 0.33, 0.24], // clay tiles
  [0.40, 0.43, 0.48], // slate
  [0.58, 0.5, 0.42], // wooden shingles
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

// Where a village's houses go. A village grows the way old villages did:
//  - a hamlet (under about 25 people) is a few farmsteads, loosely apart;
//  - then the houses line a main street. The street runs along the slope's contour (a level
//    way along the hillside, so it curves with the ground), out both ways from the middle, on safe
//    dry ground only; houses face it from both sides, the nearest to the middle first, so the
//    village grows out along its street;
//  - from about 60 people there is an open square in the middle with a larger hall on its uphill
//    side, and a lane runs down from the square toward the fields and the water;
//  - once the street is lined, a second row fills in behind it.
// One house to a household of about five. The plan (street, lane, house spots) is worked out once
// for a village's site; the houses taken are remembered between redraws, a house goes only when
// water has stood on it for a while (or the village shrinks: newest first). The street and lane
// are drawn as tracks with the roads (as far as houses stand along them).
const houseCache = new Map(); // village id -> { x, y, plan, homes, seen }
let villageStreets = [];      // polylines (cells) of the streets and lanes in use, drawn with the roads
function villagePlan(id, x, y, region) {
  const k = N / 192, hs = 0.6 * k;
  const [gx, gz] = slopeAt(x, y);
  const gl = Math.hypot(gx, gz);
  const up = gl > 0.02 ? [gx / gl, gz / gl] : [Math.cos(hash(id, 7) * 6.28), Math.sin(hash(id, 7) * 6.28)];
  const cx = x + up[0] * 0.6 * k, cy = y + up[1] * 0.6 * k;
  const wetAt = (px, py) => waterSeen[Math.round(py) * N + Math.round(px)] > 0.07;
  const ground = (px, py) => px > 2 && py > 2 && px < N - 3 && py < N - 3 && !wetAt(px, py) && rockyAt(px, py) <= 0.03 &&
    !(groundSafe && groundSafe[Math.round(py) * N + Math.round(px)] < 0.25);
  // walk a way from the middle, turning to keep along (along = true) or across the contour
  const walk = (dir, along, maxLen) => {
    const pts = [];
    let px = cx, py = cy, tx = dir[0], ty = dir[1], bad = 0;
    for (let s = 0; s < maxLen / (0.5 * k); s++) {
      const [sx, sz] = slopeAt(px, py), l = Math.hypot(sx, sz);
      if (l > 0.02) {
        let nx = along ? -sz / l : -sx / l, ny = along ? sx / l : -sz / l;   // along the contour, or downhill
        if (nx * tx + ny * ty < 0) { nx = -nx; ny = -ny; }
        tx = tx * 0.6 + nx * 0.4; ty = ty * 0.6 + ny * 0.4;                    // turn gently
        const tl = Math.hypot(tx, ty); tx /= tl; ty /= tl;
      }
      px += tx * 0.5 * k; py += ty * 0.5 * k;
      if (!ground(px, py)) { if (++bad > 1) break; } else bad = 0;
      if (Math.hypot(sx, sz) > 0.22) break;                                   // too steep for a street
      pts.push([px, py, tx, ty]);
    }
    return pts;
  };
  const along = [-up[1], up[0]];
  // the street's reach by region: upland villages huddle (short street, more rows), lowland ones
  // stretch along a long street
  const reach = [18, 12, 8, 16][region] * k;
  const a = walk(along, true, reach), b = walk([-along[0], -along[1]], true, reach);
  const street = [...b.reverse(), [cx, cy, along[0], along[1]], ...a];
  const lane = walk([-up[0], -up[1]], false, 8 * k);
  // house spots: both sides of the street and the lane, one row and then a second behind
  const slots = [];
  const spot = (pts, i0, kind) => {
    for (let i = 0; i < pts.length; i++) {
      const [px, py, tx, ty] = pts[i], along = Math.abs(i - i0) * 0.5 * k;
      for (const side of [-1, 1]) for (const row of (region === 2 ? [1, 2, 3] : [1, 2])) {
        const off = [0, 0.95, 2.2, 3.45][row] * hs;
        const hx = px - ty * side * off, hy = py + tx * side * off;
        const pri = along * (kind === 'lane' ? 1.3 : 1) + (row - 1) * (region === 2 ? 1.5 : 3.5) * k + (kind === 'lane' ? 1.5 * k : 0) + hash(id, slots.length + 50) * 0.4 * k;
        slots.push({ x: hx, y: hy, a: Math.atan2(ty, tx), pri, kind, along, row });
      }
    }
  };
  spot(street, b.length, 'street');
  spot(lane, -1, 'lane');
  // the hamlet's farmsteads: spots a little way out, round the middle
  for (let t = 0; t < 10; t++) {
    const ang = hash(id, 300 + t) * 6.2832, r = (1.6 + hash(id, 320 + t) * 2.2) * k;
    slots.push({ x: cx + Math.cos(ang) * r, y: cy + Math.sin(ang) * r, a: Math.atan2(up[1], up[0]) + Math.PI / 2 + (hash(id, 340 + t) - 0.5) * 0.6, pri: -10 + t, kind: 'farm', along: r, row: 0 });
  }
  slots.sort((p, q) => p.pri - q.pri);
  const hall = { x: cx + up[0] * 1.25 * k, y: cy + up[1] * 1.25 * k, a: Math.atan2(along[1], along[0]) };
  // the tower across the square from the hall; the granary toward the fields, down the lane
  const tower = { x: cx - up[0] * 1.15 * k + along[0] * 0.6 * k, y: cy - up[1] * 1.15 * k + along[1] * 0.6 * k, a: Math.atan2(along[1], along[0]) };
  const gp = lane[Math.min(lane.length - 1, Math.round(3 * k / (0.5 * k)))] || [cx - up[0] * 2.5 * k, cy - up[1] * 2.5 * k, -up[0], -up[1]];
  const granary = { x: gp[0] - gp[3] * 1.3 * hs, y: gp[1] + gp[2] * 1.3 * hs, a: Math.atan2(gp[3], gp[2]) };   // beside the lane, along it
  return { cx, cy, up, street, streetMid: b.length, lane, slots, hall, tower, granary, hs };
}
function layoutVillage(id, x, y, pop, out, region = 0, works = 0) {
  let c = houseCache.get(id);
  if (!c || c.x !== x || c.y !== y) { c = { x, y, plan: villagePlan(id, x, y, region), homes: [] }; houseCache.set(id, c); }
  c.seen = true;
  const P = c.plan, k = N / 192, hs = P.hs;
  const hamlet = pop < 25, square = !!(works & 1);
  const n = Math.max(2, Math.min(70, Math.round(pop / 5)));
  const wetAt = (px, py) => waterSeen[Math.round(py) * N + Math.round(px)] > 0.07;
  const ground = (px, py) => px > 2 && py > 2 && px < N - 3 && py < N - 3 && !wetAt(px, py) && rockyAt(px, py) <= 0.03 &&
    !(groundSafe && groundSafe[Math.round(py) * N + Math.round(px)] < 0.25);
  // a house goes only when water has stood on it at three redraws running (about six seconds,
  // two years or so); a passing flood or a wavering stream edge no longer takes it
  for (const h of c.homes) h.wet = wetAt(h.x, h.y) ? (h.wet || 0) + 1 : 0;
  c.homes = c.homes.filter((h) => h.wet < 3);
  while (c.homes.filter((h) => !h.big).length > n) c.homes.splice(c.homes.findLastIndex((h) => !h.big), 1);
  // the works the village has built (the core decides when): the hall on the square, a tower
  // across it, a long granary down toward the fields (houses already in their way stay)
  const big = (kind, at, sx, sy, sz, j) => {
    if (c.homes.some((h) => h.kind === kind)) return;
    if (ground(at.x, at.y)) c.homes.unshift({ x: at.x, y: at.y, a: at.a, s: hs, sx, sy, sz, id, j, big: true, kind, hall: kind === 'hall' });
  };
  if (works & 1) big('hall', P.hall, 1.7, 1.25, 1.7, 9999);
  if (works & 32) big('tower', P.tower, 0.7, 3.2, 0.7, 9998);
  if (works & 16) big('granary', P.granary, 2.4, 0.95, 1.2, 9997);
  const taken = new Set(c.homes.map((h) => h.slot));
  const free = (sl) => ground(sl.x, sl.y) && !c.homes.some((o) => Math.hypot(o.x - sl.x, o.y - sl.y) < (o.big ? 1.1 * Math.max(o.sx, o.sz) : 1.05) * hs);
  for (let si = 0; si < P.slots.length && c.homes.filter((h) => !h.big).length < n; si++) {
    const sl = P.slots[si];
    if (taken.has(si)) continue;
    if (hamlet ? sl.kind !== 'farm' : sl.kind === 'farm') continue;          // a hamlet's farmsteads; then the street
    if (square && Math.hypot(sl.x - P.cx, sl.y - P.cy) < 1.1 * k) continue;  // the square stays open
    if (!free(sl)) continue;
    c.homes.push({ x: sl.x, y: sl.y, a: sl.a + (hash(id, si + 700) - 0.5) * 0.15, s: hs * (0.85 + hash(id, si + 800) * 0.35), id, j: si, slot: si });
    taken.add(si);
  }
  for (const h of c.homes) { h.region = region; out.push(h); }
  // the street and lane, as far out as houses stand along them
  let reachS = 0, reachL = 0;
  for (const h of c.homes) {
    if (h.slot === undefined) continue;
    const sl = P.slots[h.slot];
    if (sl.kind === 'street') reachS = Math.max(reachS, sl.along);
    if (sl.kind === 'lane') reachL = Math.max(reachL, sl.along);
  }
  if (reachS > 0) {
    const steps = Math.ceil(reachS / (0.5 * k)) + 1;
    villageStreets.push(P.street.slice(Math.max(0, P.streetMid - steps), P.streetMid + steps + 1).map(([px, py]) => [px, py]));
  }
  if (reachL > 0) villageStreets.push([[P.cx, P.cy], ...P.lane.slice(0, Math.ceil(reachL / (0.5 * k)) + 2).map(([px, py]) => [px, py])]);
}
// a village mostly has one roof style (clay tiles about 45%, shingles 35%, slate 20%), with a few others
// mixed in; the far-away roof dots use the same colour as the house
// Each region builds with what is to hand (the village's region, judged by the core where it was
// founded): lowland clay tiles, forest wooden shingles, upland slate, coast slate with a grey-blue
// cast; a few houses differ.
const REGION_ROOF = [0, 2, 1, 1];
function roofColour(home, out) {
  const v = hash(home.id, home.j + 900);
  if (home.big) { home.style = 1; return out.setRGB(0.33, 0.35, 0.4); }   // hall, tower, granary: dark slate
  const pickStyle = (r) => (r < 0.45 ? 0 : r < 0.8 ? 2 : 1);
  const style = home.region !== undefined ? REGION_ROOF[home.region] : hash(home.id, 31) < 0.8 ? pickStyle(hash(home.id, 32)) : pickStyle(v);
  const st = hash(home.id, home.j + 950) < 0.85 ? style : (style + 1) % 3;
  home.style = st;
  const [r, g, b] = ROOF_STYLES[st];
  if (home.region === 3 && st === 1) return out.setRGB(0.33 * (0.9 + v * 0.2), 0.48 * (0.9 + v * 0.2), 0.62 * (0.9 + v * 0.2));   // the coast's painted blue, apart from the upland's dark slate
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
  villageStreets = [];
  const features = [];
  for (const [id, x, y, pop, ruin, region, works, seaAt, millAt] of list) {
    if (ruin) {
      houseCache.delete(id);
      for (let j = 0; j < 3; j++) homes.push({ x: x + (hash(id, j) - 0.5) * 2 * k, y: y + (hash(id, j + 9) - 0.5) * 2 * k,
        a: hash(id, j + 3) * 3, s: 0.7 * k, id, j, ruin: true });
    } else {
      const from = homes.length, sFrom = villageStreets.length;
      layoutVillage(id, x, y, pop, homes, region || 0, works || 0);
      features.push({ id, x, y, pop, region, works: works || 0, seaAt, millAt, homes: homes.slice(from), streets: villageStreets.slice(sFrom) });
    }
  }
  drawVillageWorks(features, homes);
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
    s3.set(home.s * (home.sx || 1), home.ruin ? home.s * 0.6 : home.s * (home.sy || 1), home.s * (home.sz || 1));
    m4.compose(p3, q, s3);
    bodies.setMatrixAt(h, m4);
    if (home.ruin) { s3.set(0, 0, 0); m4.compose(p3, q, s3); }
    roofs.setMatrixAt(h, m4);
    const v = hash(home.id, home.j + 900);
    if (home.ruin) wall.setRGB(0.55, 0.53, 0.5);
    else {
      // walls by region: lowland cream render or pale ochre, forest timber, upland grey stone,
      // coast whitewash; a few houses differ
      const odd = hash(home.id, home.j + 970) < 0.12;
      const rg = home.region === undefined ? 0 : odd ? (home.region + 1) % 4 : home.region;
      if (rg === 1) wall.setRGB(0.56 - v * 0.06, 0.42 - v * 0.05, 0.3 - v * 0.04);
      else if (rg === 2) wall.setRGB(0.64 - v * 0.06, 0.63 - v * 0.06, 0.6 - v * 0.05);
      else if (rg === 3) wall.setRGB(0.96 - v * 0.03, 0.96 - v * 0.03, 0.94 - v * 0.03);
      else if (v < 0.6) wall.setRGB(0.93 - v * 0.06, 0.9 - v * 0.06, 0.82 - v * 0.05);
      else wall.setRGB(0.88 - v * 0.05, 0.8 - v * 0.05, 0.64 - v * 0.05);
    }
    bodies.setColorAt(h, wall);
    if (home.ruin) roofC.setRGB(0.55, 0.52, 0.48); else roofColour(home, roofC);
    roofs.setColorAt(h, roofC);
    roofGeo.attributes.aStyle.array[h] = home.ruin ? 0 : home.style;   // 0 clay tiles, 1 slate, 2 wooden shingles
    h++;
    pos.push(home.x - c, base + (home.ruin ? 0.2 : 0.47) * home.s, home.y - c);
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

// ---- a village's works on the map: harbor, watermill, palisade ----
// A harbor is a plank jetty from the shore out over the sea toward the cell the core found, with a
// few boats tied along it (more as the village grows). A watermill is a small house on the bank
// of the stream the core chose, its wheel in the water. A palisade is a ring of posts round the
// houses (their outline, a little out), open where the streets pass through.
const boatGeo = (() => {
  const g = new THREE.BoxGeometry(1, 0.16, 0.34, 6, 1, 1).translate(0, 0.08, 0);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) { const t = Math.min(1, Math.abs(p.getX(i)) / 0.5); p.setZ(i, p.getZ(i) * (1 - 0.8 * t * t)); }
  g.computeVertexNormals();
  return g;
})();
const piers = new THREE.InstancedMesh(bridgeGeo, objectMaterial(3), 60);
const boats = new THREE.InstancedMesh(boatGeo, objectMaterial(3), 240);
const wheels = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.5, 0.5, 0.16, 16).rotateX(Math.PI / 2), objectMaterial(3), 60);
const posts = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0), objectMaterial(3), 6000);
const rails = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0), objectMaterial(3), 6000);
for (const m of [piers, boats, wheels, posts, rails]) { m.count = 0; m.frustumCulled = false; houseGroup.add(m); }
// weirs: a stone wall from each of the weir's cells to the next, its top a little over the crest
// the core raised the ground to, its foot down in the stream bed
const weirs = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0), objectMaterial(4), 400);
weirs.count = 0; weirs.frustumCulled = false; houseGroup.add(weirs);
function buildWeirs(works) {
  const k = N / 192, c = (N - 1) / 2, m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), yAx = new THREE.Vector3(0, 1, 0);
  const on = new Set();
  for (let i = 0; i < works.length; i++) if (works[i] === 2) on.add(i);
  weirs.count = 0;
  const wall = (x0, y0, x1, y1, top, foot) => {
    if (weirs.count >= weirs.instanceMatrix.count) return;
    const len = Math.hypot(x1 - x0, y1 - y0) + 0.3 * k;
    q.setFromAxisAngle(yAx, -Math.atan2(y1 - y0, x1 - x0));
    m4.compose(new THREE.Vector3((x0 + x1) / 2 - c, foot, (y0 + y1) / 2 - c), q, new THREE.Vector3(len, top - foot, 0.28 * k));
    weirs.setMatrixAt(weirs.count++, m4);
  };
  for (const i of on) {
    const x = i % N, y = (i - x) / N;
    let linked = false;
    for (const [dx, dy] of [[1, 0], [0, 1], [1, 1], [-1, 1], [-1, 0], [0, -1], [-1, -1], [1, -1]]) {
      const j = i + dy * N + dx;
      if (!on.has(j)) continue;
      linked = true;
      if (j < i) continue;
      const top = Math.max(groundH[i], groundH[j]) + 0.06 * k, foot = Math.min(groundH[i], groundH[j]) - 0.35 * k;
      wall(x, y, x + dx, y + dy, top, foot);
    }
    if (!linked) wall(x - 0.3 * k, y, x + 0.3 * k, y, groundH[i] + 0.06 * k, groundH[i] - 0.35 * k);
  }
  weirs.instanceMatrix.needsUpdate = true;
}
function convexHull(pts) {
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], hi = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of p.reverse()) { while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], q) <= 0) hi.pop(); hi.push(q); }
  return lo.slice(0, -1).concat(hi.slice(0, -1));
}
function drawVillageWorks(features, homes) {
  const k = N / 192, c = (N - 1) / 2, hs = 0.6 * k;
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), yAx = new THREE.Vector3(0, 1, 0), p3 = new THREE.Vector3(), s3 = new THREE.Vector3();
  const idx = (x, y) => Math.min(N - 1, Math.max(0, Math.round(y))) * N + Math.min(N - 1, Math.max(0, Math.round(x)));
  const dep = tex.dep.image.data;
  const level = (x, y) => { const i = idx(x, y); return Math.max(groundH[i] + dep[i], surfaceAt(x, y)[0]); };
  const put = (mesh, x, y, h, ang, sx, sy, sz) => {
    if (mesh.count >= mesh.instanceMatrix.count) return;
    q.setFromAxisAngle(yAx, -ang); p3.set(x - c, h, y - c); s3.set(sx, sy, sz);
    m4.compose(p3, q, s3); mesh.setMatrixAt(mesh.count++, m4);
  };
  for (const m of [piers, boats, wheels, posts, rails]) m.count = 0;
  for (const f of features) {
    // harbor
    if (f.works & 2 && f.seaAt >= 0) {
      const sx = f.seaAt % N, sy = Math.floor(f.seaAt / N);
      let dx = sx - f.x, dy = sy - f.y; const dl = Math.hypot(dx, dy) || 1; dx /= dl; dy /= dl;
      let px = f.x, py = f.y, shore = null;
      for (let t = 0; t < 80; t++) {
        if (waterSeen[idx(px, py)] > 0.3) break;
        shore = [px, py]; px += dx * 0.25 * k; py += dy * 0.25 * k;
      }
      if (shore) {
        const L = 2.6 * k, ang = Math.atan2(dy, dx), top = level(shore[0] + dx * L, shore[1] + dy * L) + 0.07 * k;
        put(piers, shore[0] + dx * L / 2, shore[1] + dy * L / 2, top, ang, L, 0.35 * k, 0.28 * k);
        const nb = Math.min(6, 1 + Math.floor(f.pop / 35));
        for (let b = 0; b < nb; b++) {
          const along = 0.7 * k + Math.floor(b / 2) * 0.55 * k, side = b % 2 ? 1 : -1;
          const bx = shore[0] + dx * along - dy * side * 0.3 * k, by = shore[1] + dy * along + dx * side * 0.3 * k;
          put(boats, bx, by, level(bx, by) - 0.02 * k, ang + (hash(f.id, b + 60) - 0.5) * 0.3, 0.45 * k, 0.4 * k, 0.4 * k);
        }
      }
    }
    // watermill
    if (f.works & 4 && f.millAt >= 0) {
      const mx = f.millAt % N, my = Math.floor(f.millAt / N);
      let dx = f.x - mx, dy = f.y - my; const dl = Math.hypot(dx, dy) || 1; dx /= dl; dy /= dl;
      const hx = mx + dx * 0.95 * k, hy = my + dy * 0.95 * k;
      homes.push({ x: hx, y: hy, a: Math.atan2(dy, dx) + Math.PI / 2, s: hs * 1.1, id: f.id, j: 9995, region: f.region, kind: 'mill' });
      const wx = mx + dx * 0.4 * k, wy = my + dy * 0.4 * k;
      put(wheels, wx, wy, level(wx, wy) + 0.15 * k, -Math.atan2(dx, dy), 0.4 * k, 0.4 * k, 0.4 * k);
    }
    // palisade
    if (f.works & 8 && f.homes.length >= 3) {
      const hull = convexHull(f.homes.map((h) => [h.x, h.y]));
      let mx = 0, my = 0; for (const [x, y] of hull) { mx += x; my += y; } mx /= hull.length; my /= hull.length;
      const ring = hull.map(([x, y]) => { const d = Math.hypot(x - mx, y - my) || 1; return [x + (x - mx) / d * 0.9 * k, y + (y - my) / d * 0.9 * k]; });
      const gate = (x, y) => f.streets.some((st) => st.some(([sx, sy]) => Math.hypot(sx - x, sy - y) < 0.45 * k));
      // a fence about 5 m high at the houses' scale (they are drawn about twice life size): posts
      // every 0.3 cells, two rails between them
      const H = 0.15 * k;
      for (let r = 0; r < ring.length; r++) {
        const [x0, y0] = ring[r], [x1, y1] = ring[(r + 1) % ring.length];
        const len = Math.hypot(x1 - x0, y1 - y0), steps = Math.max(1, Math.round(len / (0.3 * k)));
        const ang = Math.atan2(y1 - y0, x1 - x0);
        for (let t = 0; t < steps; t++) {
          const x = x0 + (x1 - x0) * t / steps, y = y0 + (y1 - y0) * t / steps;
          const xn = x0 + (x1 - x0) * (t + 1) / steps, yn = y0 + (y1 - y0) * (t + 1) / steps;
          const ok = (px, py) => !gate(px, py) && waterSeen[idx(px, py)] <= 0.07;
          if (!ok(x, y)) continue;
          const g0 = surfaceAt(x, y)[0];
          put(posts, x, y, g0 - 0.02 * k, ang, 0.035 * k, H * (0.95 + hash(f.id, t + r * 17) * 0.15), 0.035 * k);
          if (ok(xn, yn)) {
            const gm = (g0 + surfaceAt(xn, yn)[0]) / 2, seg = Math.hypot(xn - x, yn - y);
            for (const h of [0.35, 0.75]) put(rails, (x + xn) / 2, (y + yn) / 2, gm + H * h, ang, seg, 0.02 * k, 0.018 * k);
          }
        }
      }
    }
  }
  for (const m of [piers, boats, wheels, posts, rails]) m.instanceMatrix.needsUpdate = true;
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
// Roads stay where they are once laid, as real roads do: a road is laid when a village first has a
// neighbour to reach, kept while both villages live (even once a nearer village appears), and laid
// again only when a village moves or the road has stood under water for years. A new road is
// cheaper to build along an old one, so roads join into a network. Bridges stay too: one is added
// where a stream has crossed the road for a few years running, and taken down only after its
// stream has been gone for a long time. (Before, every road was searched afresh whenever any
// village changed and every 20 seconds, and the bridges followed the water from moment to moment,
// so roads wandered and bridges blinked.)
const roadNet = new Map();   // 'a-b' (village ids) -> { a, b, ends, path, spans, wet }
let roadCheckAt = 0;
function roadSearch(ax, ay, bx, by, onRoad) {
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
      if (onRoad && onRoad[gj]) c *= 0.4;                        // along a road already there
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
// stretches of a road under water now: [first wet point, last wet point] index pairs
function wetRuns(path) {
  const wetAt = (x, y) => waterSeen[Math.min(N - 1, Math.max(0, Math.round(y))) * N + Math.min(N - 1, Math.max(0, Math.round(x)))] > 0.07;
  const runs = [];
  let start = -1;
  for (let i = 0; i < path.length; i++) {
    const w = wetAt(path[i][0], path[i][1]);
    if (w && start < 0) start = i;
    if (!w && start >= 0) { runs.push([start, i - 1]); start = -1; }
  }
  if (start >= 0) runs.push([start, path.length - 1]);
  return runs;
}
function layRoad(a, b, onRoad) {
  const path = roadSearch(a[1], a[2], b[1], b[2], onRoad);
  if (!path) return null;
  // bridges where it crosses water now, if the crossing is short enough for planks
  const k = N / 192, spans = [];
  for (const [s0, s1] of wetRuns(path)) {
    const i0 = Math.max(0, s0 - 1), i1 = Math.min(path.length - 1, s1 + 1);
    if (Math.hypot(path[i1][0] - path[i0][0], path[i1][1] - path[i0][1]) <= 2.5 * Math.max(1, k)) spans.push({ i0, i1, seen: 3, dry: 0 });
  }
  return { a: a[0], b: b[0], ends: `${a[1]},${a[2]},${b[1]},${b[2]}`, path, spans, wet: 0 };
}
function buildRoads(alive) {
  const k = N / 192, c = (N - 1) / 2, now = performance.now();
  const byId = new Map(alive.map((v) => [v[0], v]));
  // roads to villages that are gone or in ruins go; a road whose village moved is laid again
  for (const [key, r] of roadNet) {
    const a = byId.get(r.a), b = byId.get(r.b);
    if (!a || !b) roadNet.delete(key);
    else if (`${a[1]},${a[2]},${b[1]},${b[2]}` !== r.ends) roadNet.delete(key);
  }
  const onRoad = new Uint8Array(N * N);
  const mark = (r) => { for (const [x, y] of r.path) onRoad[Math.round(y) * N + Math.round(x)] = 1; };
  for (const r of roadNet.values()) mark(r);
  // every village keeps a road to its nearest neighbour within reach
  for (const v of alive) {
    let best = null, bd = 30 * k;
    for (const u of alive) {
      if (u === v) continue;
      const d = Math.hypot(u[1] - v[1], u[2] - v[2]);
      if (d < bd) { bd = d; best = u; }
    }
    if (!best) continue;
    const key = v[0] < best[0] ? `${v[0]}-${best[0]}` : `${best[0]}-${v[0]}`;
    if (roadNet.has(key)) continue;
    const r = layRoad(v[0] < best[0] ? v : best, v[0] < best[0] ? best : v, onRoad);
    if (r) { roadNet.set(key, r); mark(r); }
  }
  // about every 10 seconds (four years or so): bridges for streams that have stayed across a road,
  // old bridges whose stream has long gone come down, and a road long under deep water is laid again
  if (now - roadCheckAt > 10000) {
    roadCheckAt = now;
    for (const [key, r] of roadNet) {
      const runs = wetRuns(r.path);
      for (const sp of r.spans) {
        const wetNow = runs.some(([s0, s1]) => s1 >= sp.i0 && s0 <= sp.i1);
        sp.dry = wetNow ? 0 : sp.dry + 1;
      }
      r.spans = r.spans.filter((sp) => sp.dry < 12);   // about 50 years without water under it
      for (const [s0, s1] of runs) {
        if (r.spans.some((sp) => s0 >= sp.i0 && s1 <= sp.i1)) continue;
        const i0 = Math.max(0, s0 - 1), i1 = Math.min(r.path.length - 1, s1 + 1);
        if (Math.hypot(r.path[i1][0] - r.path[i0][0], r.path[i1][1] - r.path[i0][1]) > 2.5 * Math.max(1, k)) continue;
        const cand = r.spans.find((sp) => sp.cand && Math.abs(sp.i0 - i0) <= 2);
        if (cand) { cand.seen++; cand.i0 = Math.min(cand.i0, i0); cand.i1 = Math.max(cand.i1, i1); if (cand.seen >= 3) cand.cand = false; }
        else r.spans.push({ i0, i1, seen: 1, dry: 0, cand: true });
      }
      // a crossing that has not come back stops being a candidate
      r.spans = r.spans.filter((sp) => !sp.cand || sp.dry < 2);
      const deep = r.path.filter(([x, y]) => waterSeen[Math.round(y) * N + Math.round(x)] > 0.3).length;
      r.wet = deep > r.path.length * 0.15 ? r.wet + 1 : 0;
      if (r.wet >= 3) roadNet.delete(key);   // laid again (round the water) next time
    }
  }
  // draw: the track on the ground with gaps where bridges carry it, and the bridges
  const ctx = roadCtx, sc = ROAD_S / (N - 1), cellM = 1500 / 42 / k;
  ctx.clearRect(0, 0, ROAD_S, ROAD_S);
  ctx.strokeStyle = '#fff'; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.lineWidth = Math.max(1.5, (7 / cellM) * sc);   // about 7 m wide (drawn a little wide, like the houses)
  const seg = [], bridgeList = [];
  for (const r of roadNet.values()) {
    const spans = r.spans.filter((sp) => !sp.cand);
    const under = (i) => spans.some((sp) => i > sp.i0 && i < sp.i1);
    let open = false;
    for (let i = 0; i < r.path.length; i++) {
      const [x, y] = r.path[i];
      if (under(i)) { if (open) { ctx.stroke(); open = false; } continue; }
      if (!open) { ctx.beginPath(); ctx.moveTo(x * sc, y * sc); open = true; } else ctx.lineTo(x * sc, y * sc);
      if (i > 0 && !under(i - 1)) {
        const [px, py] = r.path[i - 1];
        seg.push(px - c, surfaceAt(px, py)[0] + 0.2, py - c, x - c, surfaceAt(x, y)[0] + 0.2, y - c);
      }
    }
    if (open) ctx.stroke();
    for (const sp of spans) if (bridgeList.length < 400) bridgeList.push([...r.path[sp.i0], ...r.path[sp.i1]]);
  }
  // the villages' own streets and lanes: narrower tracks between the houses
  ctx.lineWidth = Math.max(1.2, (5 / cellM) * sc);
  for (const st of villageStreets) {
    if (st.length < 2) continue;
    ctx.beginPath(); ctx.moveTo(st[0][0] * sc, st[0][1] * sc);
    for (let i = 1; i < st.length; i++) ctx.lineTo(st[i][0] * sc, st[i][1] * sc);
    ctx.stroke();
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
let groundSafe = null;                   // ground high enough above the water for houses (from the core)
let groundD = new Float32Array(N * N); // latest soil depths, for where houses can stand
let pending = null;                     // newest snapshot not yet drawn
let springsKey = '';

function useTerrain(t) {
  haveGround = true;
  groundH = t.H; groundD = t.D; groundSafe = t.safe;
  buildSkirt(t.H);
  setGrid(tex.H, t.H); setGrid(tex.D, t.D); setGrid(tex.F, t.F); setGrid(tex.T, t.T);
  if (t.burn) setGrid(tex.burn, t.burn);
  if (t.SN) {
    // the snow field spread wide (five passes of 1-2-1 each way): it says where snow can be drawn,
    // the height draws its edge (see the terrain shader)
    const a = t.SN.slice(), b = new Float32Array(a.length);
    for (let pass = 0; pass < 5; pass++) {
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const i = y * N + x; b[i] = (a[x > 0 ? i - 1 : i] + 2 * a[i] + a[x < N - 1 ? i + 1 : i]) * 0.25; }
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const i = y * N + x; a[i] = (b[y > 0 ? i - N : i] + 2 * b[i] + b[y < N - 1 ? i + N : i]) * 0.25; }
    }
    setGrid(tex.snow, a);
  }
  // faced banks (works 3 stone, 4 wattle) go to their own pictures; works keeps levees and weirs
  paintLevees(t.works); buildWeirs(t.works);
  const wk = t.works.slice();
  for (let i = 0; i < wk.length; i++) { bankKind[i] = wk[i] >= 3 ? wk[i] - 2 : 0; if (wk[i] >= 3) wk[i] = 0; }
  setGrid(tex.works, wk);
}

function useSnapshot(m) {
  const b = m.b;
  haveWater = true;
  setGrid(tex.dep, b.dep); setGrid(tex.vis, b.vis); setGrid(tex.spd, b.spd); setGrid(tex.trace, b.trace); setGrid(tex.lake, b.lake);
  if (RIVER_LINES && look === 'natural' && (riverTick++ % 4 === 0 || riverFirst)) {
    const r0 = performance.now();
    drawRivers(b.lines);
    if (params.has('debug')) window.__lines = b.lines;
    if (perf) { perf.river = (perf.river || 0) + performance.now() - r0; perf.rivers = (perf.rivers || 0) + 1; }
  }
  if (m.terrain) useTerrain(m.terrain);
  drawClouds(m.clouds);
  readWeather(m.clouds);
  drawVillages(m.villages);
  villageList = m.villages;
  if (m.past && !chronicle.length) notify(m.past, true);
  if (m.events && m.events.length) notify(m.events);
  if (m.series) addSeries(m.series);
  lastYear = m.year;
  // ?pick opens the story of the largest village once there is one (for screenshots)
  if (params.has('pick') && !picked && !storyKey && villageList.length) {
    const want = +params.get('pick');   // ?pick=3: that village (by id); ?pick alone: the largest
    const big = want ? villageList.find((v) => v[0] === want && !v[4]) : villageList.filter((v) => !v[4]).sort((a, b) => b[3] - a[3])[0];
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
    haveWater = false;   // pictures of the old map still on their way do not count
    if (params.has('perf')) console.log('engine', m.engine);
    seed = m.seed;
    if (!m.loaded) { chronicle = []; series = []; chronDirty = true; }   // a new world starts its own record
    useTerrain(m.terrain);
    const u = new URL(location.href);
    u.searchParams.set('seed', seed);
    history.replaceState(null, '', u);
  } else if (m.type === 'terrain') useTerrain(m.terrain);
  else if (m.type === 'perf') console.log(m.text);
  else if (m.type === 'fail') { ui.clock.textContent = T.noCore; loadingText.textContent = T.noCore; loadingEl.querySelector('.spin').remove(); console.error(m.text); }
  else if (m.type === 'nope') nope();
  else if (m.type === 'saved') saved(m);
  else if (m.type === 'loadFailed') { toast(T.loadFailed); loadingEl.classList.add('done'); }
  else if (m.type === 'progress') { ui.clock.textContent = T.computing(m.year); loadingText.textContent = T.computing(m.year); computing = true; }
  else if (m.type === 'snap') {
    computing = false;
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
  regen: document.getElementById('regen'),
  clock: document.getElementById('clock'),
  touches: document.getElementById('touches'),
  rain: document.getElementById('rainBtn'),
  menuBtn: document.getElementById('menuBtn'),
  menu: document.getElementById('menu'),
  toasts: document.getElementById('toasts'),
  tags: document.getElementById('tags'),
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
  for (const t of [T.founded(st.founded), st.water === 'river' ? T.river : st.coast ? T.wellCoast : T.well, T.wood(wood), T.floods(st.floods)]) {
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
  showFollow();
}
function closeStory() {
  picked = 0; storyKey = ''; following = 0;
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

// ---- picking a village: its story, the camera flown to it ----
function pickVillage(id) {
  picked = id; storyKey = '';
  chronEl.box.hidden = true;
  worker.postMessage({ type: 'select', id });
  
  closeMenu();
}
// a short glide of the camera to look at a spot (cells), keeping the angle, a little closer
let flight = null;
function flyTo(x, y) {
  const to = new THREE.Vector3(x - C, groundH[Math.round(y) * N + Math.round(x)], y - C);
  const off = camera.position.clone().sub(controls.target);
  off.setLength(Math.min(off.length(), N * 0.55));
  flight = { t0: performance.now(), fromT: controls.target.clone(), toT: to, fromP: camera.position.clone(), toP: to.clone().add(off) };
}
function stepFlight(now) {
  if (!flight) return;
  const f = Math.min(1, (now - flight.t0) / 900), e = f * f * (3 - 2 * f);
  controls.target.lerpVectors(flight.fromT, flight.toT, e);
  camera.position.lerpVectors(flight.fromP, flight.toP, e);
  if (f >= 1) flight = null;
}

// ---- notices: a line at the top when something happens; a tap goes there ----
// (great storms come every few years in a wet spell: they go to the chronicle, not to a notice)
const NOTICE = new Set(['found', 'flood', 'ruin', 'damBreak', 'hall', 'harbor', 'mill', 'palisade', 'granary', 'tower', 'levee', 'leveeUp', 'guardStone', 'guardWattle', 'woodlot', 'peat', 'stoneHouses', 'plant', 'fire', 'snowAdvance', 'snowRetreat']);
function toast(text, yearText, onTap) {
  if (ui.toasts.children.length >= 3) return;   // a few at a time, not a flood of them
  const el = document.createElement('div');
  el.className = 'toast';
  if (yearText) { const b = document.createElement('b'); b.textContent = yearText; el.append(b); }
  el.append(text);
  el.onclick = () => { if (onTap) onTap(); el.remove(); };
  ui.toasts.append(el);
  setTimeout(() => el.classList.add('out'), 5000);
  setTimeout(() => el.remove(), 5600);
}
// what an event says, and where it was: a village's (its name, its place) or the land's (a place)
function eventText(e) {
  if (e.name) return T.notice[e.kind] ? T.notice[e.kind](e.name) : e.kind;
  return T.land[e.kind] || e.kind;
}
function notify(events, quiet) {
  for (const e of events) {
    const v = e.id ? villageList.find((u) => u[0] === e.id) : null;
    const entry = { year: e.year, kind: e.kind, id: e.id, x: e.x, y: e.y, name: v ? v[9] : '', nameEn: v ? v[10] : '' };
    if (v && e.x < 0) { entry.x = v[1]; entry.y = v[2]; }
    if (!(e.id && !v)) record(entry);
    if (quiet || !NOTICE.has(e.kind) || (e.id && !v)) continue;
    const named = { ...entry, name: lang === 'en' ? entry.nameEn : entry.name };
    toast(eventText(named), T.year(e.year), () => { if (entry.x >= 0) flyTo(entry.x, entry.y); if (v) pickVillage(e.id); });
  }
}

// ---- the chronicle: everything that happened, with charts of the world year by year ----
let chronicle = [];   // {year, kind, id, x, y, name, nameEn}, oldest first
let series = [];      // [year, people, villages, woods %, snow %, warmth, wetness]
const chronEl = { box: document.getElementById('chron'), list: document.getElementById('chronList'), chart: document.getElementById('chart'), key: document.getElementById('chartKey') };
let chronDirty = true;
function record(entry) {
  chronicle.push(entry);
  if (chronicle.length > 600) chronicle.splice(0, chronicle.length - 600);
  chronDirty = true;
}
function addSeries(rows) { for (const r of rows) series.push(r); if (series.length > 3000) series.splice(0, series.length - 3000); chronDirty = true; }
const CHART = [
  ['people', '#c0563b', (r) => r[1]], ['woods', '#3f8a4a', (r) => r[3]], ['snow', '#7aa6c9', (r) => r[4]],
  ['warm', '#e0a030', (r) => r[5]], ['wet', '#4b6fb5', (r) => r[6]],
];
function drawChart() {
  const cv = chronEl.chart, dpr = Math.min(2, devicePixelRatio || 1);
  const W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  chronEl.key.innerHTML = '';
  if (series.length < 2) return;
  const y0 = series[0][0], y1 = series[series.length - 1][0], pad = 4;
  const sx = (y) => pad + (y - y0) / Math.max(1, y1 - y0) * (W - 2 * pad);
  g.strokeStyle = getComputedStyle(document.body).getPropertyValue('--line') || '#ccc';
  g.lineWidth = 1;
  g.font = '11px system-ui, sans-serif';
  g.fillStyle = getComputedStyle(chronEl.box).color;
  // a faint line every 50 years, with the year
  for (let y = Math.ceil(y0 / 50) * 50; y <= y1; y += 50) {
    g.globalAlpha = 0.35; g.beginPath(); g.moveTo(sx(y), 0); g.lineTo(sx(y), H - 14); g.stroke();
    g.globalAlpha = 0.7; g.fillText(T.year(y), sx(y) + 2, H - 3);
  }
  g.globalAlpha = 1;
  // each line on its own scale (its own lowest and highest), so all of them show their swings
  for (const [key, colour, get] of CHART) {
    let lo = Infinity, hi = -Infinity;
    for (const r of series) { const v = get(r); if (v < lo) lo = v; if (v > hi) hi = v; }
    if (hi - lo < 1e-6) { hi = lo + 1; }
    g.strokeStyle = colour; g.lineWidth = 1.6; g.beginPath();
    series.forEach((r, i) => { const x = sx(r[0]), y = 4 + (1 - (get(r) - lo) / (hi - lo)) * (H - 24); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();
    const last = get(series[series.length - 1]);
    const span = document.createElement('span');
    const sw = document.createElement('i'); sw.style.background = colour;
    span.append(sw, `${T.chartKey[key]} ${key === 'warm' || key === 'wet' ? last.toFixed(2) : Math.round(last)}`);
    chronEl.key.append(span);
  }
}
function drawChronicle() {
  if (chronEl.box.hidden || !chronDirty) return;
  chronDirty = false;
  drawChart();
  chronEl.list.innerHTML = '';
  if (!chronicle.length) { const li = document.createElement('li'); li.textContent = T.noChronicle; chronEl.list.append(li); return; }
  for (const e of [...chronicle].reverse().slice(0, 300)) {
    const li = document.createElement('li');
    if (!e.id) li.className = 'land';
    const b = document.createElement('b');
    b.textContent = T.year(e.year);
    li.append(b, eventText({ ...e, name: lang === 'en' ? e.nameEn : e.name }));
    li.onclick = () => { if (e.x >= 0) flyTo(e.x, e.y); if (e.id && villageList.some((v) => v[0] === e.id && !v[4])) pickVillage(e.id); };
    chronEl.list.append(li);
  }
}
document.getElementById('chronBtn').onclick = () => { closeMenu(); closeStory(); chronEl.box.hidden = false; chronDirty = true; drawChronicle(); };
document.getElementById('chronClose').onclick = () => { chronEl.box.hidden = true; };
setInterval(drawChronicle, 1000);

// ---- following a village: the camera keeps it in the middle (it may move, after a flood) ----
let following = 0;
const followBtn = document.getElementById('storyFollow');
followBtn.onclick = () => { following = following === picked ? 0 : picked; showFollow(); };
function showFollow() { followBtn.classList.toggle('on', !!following && following === picked); followBtn.textContent = following && following === picked ? T.following : T.follow; }
function stepFollow() {
  if (!following || flight) return;
  const v = villageList.find((u) => u[0] === following && !u[4]);
  if (!v) { following = 0; showFollow(); return; }
  const to = new THREE.Vector3(v[1] - C, groundH[v[2] * N + v[1]], v[2] - C);
  const d = to.clone().sub(controls.target);
  if (d.length() > N * 0.15) { flyTo(v[1], v[2]); return; }   // it moved far: fly there
  d.multiplyScalar(0.06);
  controls.target.add(d); camera.position.add(d);
}

// ---- saving the world, taking it up again, and a link to the same land ----
// One saved world is kept in the browser (IndexedDB, gzip-compressed): the core's state as bytes
// with the chronicle and charts so far. A save is for a map of the same grid size; one of another
// size opens the page again at that size.
const DB = () => new Promise((res, rej) => {
  const r = indexedDB.open('untitled-sim', 1);
  r.onupgradeneeded = () => r.result.createObjectStore('saves');
  r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
});
async function dbGet(key) { const db = await DB(); return new Promise((res, rej) => { const q = db.transaction('saves').objectStore('saves').get(key); q.onsuccess = () => res(q.result); q.onerror = () => rej(q.error); }); }
async function dbPut(key, val) { const db = await DB(); return new Promise((res, rej) => { const t = db.transaction('saves', 'readwrite'); t.objectStore('saves').put(val, key); t.oncomplete = () => res(); t.onerror = () => rej(t.error); }); }
const zip = async (bytes) => new Response(new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'))).blob();
const unzip = async (blob) => new Uint8Array(await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
let lastYear = 0;
async function showLoadButton() {
  try { const s = await dbGet('slot'); document.getElementById('loadBtn').textContent = s ? T.loadAt(s.year) : T.load; } catch {}
}
document.getElementById('saveBtn').onclick = () => { closeMenu(); toast(T.saving); worker.postMessage({ type: 'save' }); };
async function saved(m) {
  try {
    const data = await zip(m.bytes);
    await dbPut('slot', { seed, N, year: m.year, climate: climateName, date: Date.now(), chronicle, series, data });
    toast(T.saved(m.year));
    showLoadButton();
  } catch (err) { console.error(err); toast(T.loadFailed); }
}
async function loadSaved() {
  let s = null;
  try { s = await dbGet('slot'); } catch {}
  if (!s) { toast(T.noSave); return; }
  if (s.N !== N) { const u = new URL(location.href); u.searchParams.set('n', s.N); u.searchParams.set('load', '1'); u.searchParams.delete('years'); location.href = u; return; }
  const bytes = await unzip(s.data);
  climateName = s.climate || climateName; showClimate();
  chronicle = s.chronicle || []; series = s.series || []; chronDirty = true;
  closeStory(); following = 0;
  haveGround = false; haveWater = false; readyFrames = 0;
  loadingText.textContent = T.loading;
  loadingEl.classList.remove('done');
  worker.postMessage({ type: 'load', seed: s.seed, bytes, climate: CLIMATES[climateName] }, [bytes.buffer]);
}
document.getElementById('loadBtn').onclick = () => { closeMenu(); loadSaved(); };
document.getElementById('shareBtn').onclick = async () => {
  closeMenu();
  const u = new URL(location.origin + location.pathname);
  u.searchParams.set('seed', seed); u.searchParams.set('years', lastYear); u.searchParams.set('climate', climateName);
  try { await navigator.clipboard.writeText(u.toString()); toast(T.copied(lastYear)); } catch { prompt('', u.toString()); }
};
showLoadButton();

// ---- name tags over the villages when the camera is close enough to see them ----
const tagEls = new Map();
function updateTags() {
  const close = camera.position.distanceTo(controls.target) < N * 0.95;
  const seen = new Set();
  if (close && look === 'natural') {
    const r = renderer.domElement.getBoundingClientRect(), v3 = new THREE.Vector3();
    for (const v of villageList) {
      const [id, x, y, pop, ruin] = v;
      if (ruin) continue;
      v3.set(x - C, groundH[y * N + x] + 1.2 * N / 192, y - C).project(camera);
      if (v3.z > 1 || Math.abs(v3.x) > 1.05 || Math.abs(v3.y) > 1.05) continue;
      let el = tagEls.get(id);
      if (!el) {
        el = document.createElement('div');
        el.className = 'tag';
        el.onclick = () => { flyTo(x, y); pickVillage(id); };
        ui.tags.append(el);
        tagEls.set(id, el);
      }
      const label = (lang === 'en' ? v[10] : v[9]) || '';
      const text = `${label}<small>${pop}</small>`;
      if (el.dataset.text !== text) { el.innerHTML = text; el.dataset.text = text; }
      el.style.left = `${r.left + (v3.x + 1) / 2 * r.width}px`;
      el.style.top = `${r.top + (1 - v3.y) / 2 * r.height}px`;
      el.style.display = id === picked ? 'none' : '';
      seen.add(id);
    }
  }
  for (const [id, el] of tagEls) if (!seen.has(id)) { el.remove(); tagEls.delete(id); }
}

// ---- keys (computer): space pauses, F runs faster, R calls rain, Esc closes ----
addEventListener('keydown', (e) => {
  if (e.code === 'Space') { setSpeed(speed === 0 ? 1 : 0); e.preventDefault(); }
  else if (e.key === 'f' || e.key === 'F') setSpeed(speed === 3 ? 1 : 3);
  else if (e.key === 'r' || e.key === 'R') armRain(!rainArmed);
  else if (e.key === 'Escape') { armRain(false); closeMenu(); closeStory(); }
});

// ---- the light touch: call rain. Press the rain button, then tap the ground (a tap on the
// ground alone does nothing, so looking round does not spend a touch by mistake). ----
const tool = 'rain';   // the one touch left (stone, trees and springs were taken out)
let rainArmed = false;
function armRain(on) {
  rainArmed = on;
  ui.rain.classList.toggle('on', on);
  renderer.domElement.style.cursor = on ? 'crosshair' : '';
}
ui.rain.onclick = () => { armRain(!rainArmed); closeMenu(); };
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
  cloudGroup.visible = !L.day;   // the natural look draws its clouds as a lit layer instead
  cloudVolumes.visible = rainShafts.visible = !!L.day;
  cloudGroup.children.forEach((m) => m.material.color.setHex(L.cloud[0]));
  document.body.dataset.look = name;
  for (const b of document.querySelectorAll('#lookSeg button')) b.classList.toggle('on', b.dataset.look === name);
  try { localStorage.setItem('look', name); } catch {}
}
for (const b of document.querySelectorAll('#lookSeg button')) b.onclick = () => applyLook(b.dataset.look);

// ---- language ----
function applyLang(l) {
  lang = l; T = TEXT[l];
  document.documentElement.lang = l;
  document.title = T.pageTitle;
  document.querySelector('meta[name="description"]').content = T.description;
  for (const el of document.querySelectorAll('[data-t]')) el.textContent = T[el.dataset.t];
  for (const el of document.querySelectorAll('[data-t-title]')) el.title = T[el.dataset.tTitle];
  for (const el of document.querySelectorAll('[data-t-label]')) el.setAttribute('aria-label', T[el.dataset.tLabel]);
  for (const b of document.querySelectorAll('#langSeg button')) b.classList.toggle('on', b.dataset.lang === l);
  try { showClimate(); } catch {}   // (before the climate is set up at start, the button is labelled then)
  storyKey = '';                    // redraw an open story in the new language
  chronDirty = true; showFollow(); showLoadButton();
  try { localStorage.setItem('lang', l); } catch {}
}
for (const b of document.querySelectorAll('#langSeg button')) b.onclick = () => applyLang(b.dataset.lang);

// ---- speed: paused, normal, three times as fast (the weather keeps the same pace) ----
let speed = 1;
function setSpeed(v) {
  speed = v;
  for (const b of document.querySelectorAll('#speed button')) b.classList.toggle('on', +b.dataset.speed === v);
  worker.postMessage({ type: 'pause', on: v === 0 });
  if (v) worker.postMessage({ type: 'fast', on: v === 3 });
}
for (const b of document.querySelectorAll('#speed button')) b.onclick = () => setSpeed(+b.dataset.speed);

// ---- the menu ----
function closeMenu() { ui.menu.hidden = true; ui.menuBtn.classList.remove('on'); }
ui.menuBtn.onclick = () => { ui.menu.hidden = !ui.menu.hidden; ui.menuBtn.classList.toggle('on', !ui.menu.hidden); };
document.getElementById('resetView').onclick = () => { frameCamera(); closeMenu(); };
let regenAt = 0;
ui.regen.onclick = () => {
  // a new map throws this one away: the first press asks, a second within three seconds does it
  if (performance.now() - regenAt > 3000) {
    regenAt = performance.now();
    ui.regen.textContent = T.regenSure;
    setTimeout(() => { ui.regen.textContent = T.regen; }, 3000);
    return;
  }
  regenAt = 0;
  ui.regen.textContent = T.regen;
  closeMenu(); closeStory();
  // a new map: the loading screen again until its first whole picture is up
  haveGround = false; haveWater = false; readyFrames = 0;
  loadingText.textContent = T.loading;
  loadingEl.style.transition = 'none';             // cover at once; only the fading out is gradual
  loadingEl.classList.remove('done');
  void loadingEl.offsetWidth;
  loadingEl.style.transition = '';
  worker.postMessage({ type: 'new', seed: Math.floor(Math.random() * 1e6) });
};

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
  if (v) { pickVillage(v); return; }
  if (picked) { closeStory(); return; }
  if (!rainArmed) { closeMenu(); return; }
  const r = renderer.domElement.getBoundingClientRect();
  const p = new THREE.Vector2(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(p, camera);
  const hit = groundHit(raycaster.ray);
  if (!hit) return;
  const x = Math.round(hit.x + C), y = Math.round(hit.z + C);
  if (x < 2 || y < 2 || x > N - 3 || y > N - 3) return;
  worker.postMessage({ type: 'touch', tool, x, y });
  armRain(false);
  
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
// the climate: dry, temperate or wet (?climate=, or the button; kept for next time)
const CLIMATES = { dry: 0.55, temperate: 1, wet: 1.65 };
let climateName = params.get('climate') || (() => { try { return localStorage.getItem('climate'); } catch { return null; } })() || 'temperate';
if (!CLIMATES[climateName]) climateName = 'temperate';
function showClimate() {
  for (const b of document.querySelectorAll('#climateSeg button')) b.classList.toggle('on', b.dataset.climate === climateName);
  naturalTerrainMat.uniforms.uDry.value = climateName === 'dry' ? 1 : 0;
}
for (const b of document.querySelectorAll('#climateSeg button')) b.onclick = () => {
  climateName = b.dataset.climate;
  try { localStorage.setItem('climate', climateName); } catch {}
  showClimate();
  worker.postMessage({ type: 'climate', scale: CLIMATES[climateName] });
};
showClimate();
worker.postMessage({ type: 'init', N, seed, years: +(params.get('years') || 0), perf: params.has('perf'), noSimd: params.has('nosimd'), climate: CLIMATES[climateName] });   // ?nosimd: the build for browsers without SIMD
// ?load: take up the saved world (the page was opened again at the save's grid size)
if (params.has('load')) { const u = new URL(location.href); u.searchParams.delete('load'); history.replaceState(null, '', u); loadSaved(); }
if (params.has('demo')) {
  worker.postMessage({ type: 'demo', count: +params.get('demo') || 3 });
  
}

// ?perf logs frames per second and simulated years per minute to the console.
const perf = params.has('perf') ? { t: performance.now(), frames: 0, year: 0 } : null;
let frame = 0;
let lastNow = 0, computing = false;
// The loading screen stays until the first whole picture is up: the ground from the core, the
// first picture of the water (and the rivers painted from it), and two frames drawn with them,
// so the base never shows before the land.
const loadingEl = document.getElementById('loading'), loadingText = document.getElementById('loadingText');
let haveGround = false, haveWater = false, readyFrames = 0;
renderer.setAnimationLoop((now) => {
  const t0 = performance.now();
  // the weather keeps pace with the game: three times as fast when it runs faster
  if (look === 'natural') stepWeather(Math.min(0.1, lastNow ? (now - lastNow) / 1000 : 0) * speed);
  lastNow = now;
  if (pending) { const m = pending; pending = null; useSnapshot(m); }
  const t1 = performance.now();
  waterMat.uniforms.uTime.value = now / 1000;
  naturalWaterMat.uniforms.uTime.value = now / 1000;
  rainMat.uniforms.uTime.value = now / 1000;
  lightMat.uniforms.uTime.value = now / 1000;
  const pulse = 1 + 0.35 * Math.sin(now / 300);
  if (pickRing.visible) pickRing.material.opacity = 0.55 + 0.35 * Math.sin(now / 250);
  springGroup.children.forEach((m) => {
    if (m.userData.pulse) { m.scale.setScalar(pulse); m.material.opacity = 1.3 - pulse * 0.7; }
  });
  stepFlight(now);
  stepFollow();
  controls.update();
  updateTags();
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
  // while the worker runs ahead (?years) the picture does not change: draw it a few times a
  // second only, so the screen does not take time from the computation
  if (!computing || frame % 15 === 0) renderer.render(scene, camera);
  frame++;
  if (readyFrames < 2 && haveGround && haveWater && !computing && ++readyFrames === 2) loadingEl.classList.add('done');
  if (perf) {
    perf.frames++;
    perf.snapMs = (perf.snapMs || 0) + (t1 - t0);
    perf.drawMs = (perf.drawMs || 0) + (performance.now() - t1);
    if (now - perf.t > 3000) {
      const y = parseInt(ui.clock.textContent) || 0;
      console.log(`perf fps ${(perf.frames * 1000 / (now - perf.t)).toFixed(1)} years/min ${((y - perf.year) * 60000 / (now - perf.t)).toFixed(1)} N ${N} snap ${(perf.snapMs / perf.frames).toFixed(1)}ms draw ${(perf.drawMs / perf.frames).toFixed(1)}ms rivers ${((perf.river || 0) / Math.max(1, perf.rivers || 0)).toFixed(1)}ms x${perf.rivers || 0}`);
      perf.t = now; perf.frames = 0; perf.year = y; perf.snapMs = 0; perf.drawMs = 0; perf.river = 0; perf.rivers = 0;
    }
  }
});
