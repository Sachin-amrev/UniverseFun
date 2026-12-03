import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const MEDIAPIPE_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18';

// ============================================================================
// DOM Elements
// ============================================================================
const $ = (id) => document.getElementById(id);

const sceneContainer = $('scene-container');
const videoEl = $('webcam');
const canvasEl = $('landmark-canvas');
const canvasCtx = canvasEl.getContext('2d');

const statusDot = $('status-dot');
const statusText = $('status-text');
const gestureBadge = $('gesture-badge');
const fpsValue = $('fps-value');
const starCountBadge = $('star-count-badge');
const realmToast = $('realm-toast');

const instPinch = $('inst-pinch');
const instRotate = $('inst-rotate');
const instExpand = $('inst-expand');
const instZoom = $('inst-zoom');

const pinchReadout = $('pinch-readout');
const pinchBar = $('pinch-bar');
const pinchThresholdMarker = $('pinch-threshold-marker');

const rollVal = $('roll-val');
const pitchVal = $('pitch-val');
const yawVal = $('yaw-val');
const posVal = $('pos-val');
const zoomVal = $('zoom-val');
const handsVal = $('hands-val');

const shapeSelect = $('shape-select');
const realmPills = document.querySelectorAll('.realm-pill');
const lerpSlider = $('lerp-slider');
const lerpDisplay = $('lerp-display');
const rotLerpSlider = $('rot-lerp-slider');
const rotLerpDisplay = $('rot-lerp-display');
const pinchSlider = $('pinch-slider');
const pinchDisplay = $('pinch-display');
const starScaleSlider = $('star-scale-slider');
const starScaleDisplay = $('star-scale-display');
const bloomSlider = $('bloom-slider');
const bloomDisplay = $('bloom-display');

const warpBtn = $('warp-btn');
const resetBtn = $('reset-btn');
const cameraBtn = $('camera-btn');
const hudToggleBtn = $('hud-toggle-btn');
const restoreHudBtn = $('restore-hud-btn');
const hudLeft = $('hud-left');
const hudWebcam = $('hud-webcam');

const retryCameraBtn = $('retry-camera-btn');
const cameraOverlayMsg = $('camera-overlay-msg');
const cameraMsgText = $('camera-msg-text');
const cameraSpinner = $('camera-spinner');
const camLiveDot = $('cam-live-dot');
const handednessLabel = $('handedness-label');

const infoCard = $('info-card');
const infoKicker = $('info-kicker');
const infoTitle = $('info-title');
const infoBlurb = $('info-blurb');
const infoFacts = $('info-facts');
const soundBtn = $('sound-btn');
const snapBtn = $('snap-btn');
const helpBtn = $('help-btn');
const guideOverlay = $('guide');
const guideClose = $('guide-close');
const snapFlash = $('snap-flash');

// ============================================================================
// Small helpers
// ============================================================================
const clamp = THREE.MathUtils.clamp;
// Frame-rate independent version of "lerp by factor f every 60 fps frame".
const damp = (f, dt) => 1 - Math.pow(1 - f, dt * 60);
const easeOutBack = (t) => {
  const c1 = 1.4;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
};
function seededRandom(seed) {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => (s = (s * 16807) % 2147483647) / 2147483647;
}

// One Euro filter: kills jitter when the hand is still, stays responsive when it moves.
class OneEuroFilter {
  constructor(minCutoff, beta, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.reset();
  }
  reset() {
    this.x = null;
    this.dx = 0;
    this.t = null;
  }
  static alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }
  filter(v, t) {
    if (this.x === null) {
      this.x = v;
      this.t = t;
      return v;
    }
    const dt = Math.max(1e-3, t - this.t);
    this.t = t;
    const rawDx = (v - this.x) / dt;
    this.dx += OneEuroFilter.alpha(this.dCutoff, dt) * (rawDx - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += OneEuroFilter.alpha(cutoff, dt) * (v - this.x);
    return this.x;
  }
}

// ============================================================================
// Configuration & State
// ============================================================================
const config = {
  posSmooth: parseFloat(lerpSlider.value),
  rotSmooth: parseFloat(rotLerpSlider.value),
  pinchThreshold: parseFloat(pinchSlider.value),
  starBrilliance: parseFloat(starScaleSlider.value),
  bloom: parseFloat(bloomSlider.value),
  bounds: { x: 4.2, y: 2.5, z: 2.6 },
  rotGain: 1.6,
  lostGraceMs: 250,
  minScale: 0.35,
  maxScale: 3.2
};

const state = {
  handLandmarker: null,
  cameraActive: false,
  lastVideoTime: -1,
  handDetected: false,
  hands: new Map(),
  primaryLabel: null,
  handsCount: 0,
  lastHandSeen: 0,
  mode: 'idle', // idle | hover | grab | zoom
  isPinching: false,
  pinchRatio: 1,
  grabOffset: new THREE.Vector3(),
  zoomBase: { d: 1, s: 1 },
  depthBase: null,
  rotAnchor: {
    hand: new THREE.Quaternion(),
    obj: new THREE.Quaternion(),
    uni: new THREE.Quaternion()
  },
  targetPosition: new THREE.Vector3(),
  targetQuaternion: new THREE.Quaternion(),
  universeTarget: new THREE.Quaternion(),
  targetScale: 1,
  displayScale: 1,
  handCursorPos: new THREE.Vector3(),
  wristAnglesDeg: { roll: 0, pitch: 0, yaw: 0 },
  supernovaPulse: 0,
  currentRealm: 'solar',
  intro: 1,
  idleSpin: 0,
  lastPointerTime: -1e9,
  frameCount: 0,
  lastFpsUpdate: performance.now(),
  lastUiUpdate: 0,
  fps: 60
};

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
];

// ============================================================================
// Renderer, Camera, Bloom & Adaptive Quality
// ============================================================================
const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x02040d, 0.012);

const camera = new THREE.PerspectiveCamera(52, window.innerWidth / window.innerHeight, 0.1, 200);
camera.position.set(0, 0.55, 6.6);
camera.lookAt(0, 0, 0);

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  alpha: false,
  powerPreference: 'high-performance'
});
renderer.setClearColor(0x02030a, 1);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
sceneContainer.appendChild(renderer.domElement);

const quality = {
  max: Math.min(window.devicePixelRatio || 1, 1.75),
  pr: Math.min(window.devicePixelRatio || 1, 1.75),
  lowFor: 0,
  highFor: 0
};

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  config.bloom,
  0.38,
  0.68
);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

const sharedUniforms = {
  uTime: { value: 0 },
  uScale: { value: 400 },
  uBrill: { value: 1 }
};

function applySize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(quality.pr);
  renderer.setSize(w, h);
  composer.setPixelRatio(quality.pr);
  composer.setSize(w, h);
  sharedUniforms.uScale.value = (h * quality.pr) / 2;
}
applySize();

// ============================================================================
// Shaders
// ============================================================================
const NOISE_GLSL = /* glsl */ `
  float hash3(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
  }
  float noise3(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(mix(hash3(i + vec3(0,0,0)), hash3(i + vec3(1,0,0)), f.x),
          mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
      mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x),
          mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z);
  }
  float fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
      v += a * noise3(p);
      p *= 2.03;
      a *= 0.5;
    }
    return v;
  }
`;

const STAR_POINT_VERT = /* glsl */ `
  uniform float uTime;
  uniform float uScale;
  uniform float uSize;
  uniform float uBrill;
  attribute float aSize;
  attribute float aPhase;
  attribute vec3 aColor;
  varying vec3 vColor;
  varying float vTw;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float tw = 0.72 + 0.28 * sin(uTime * (0.7 + aPhase * 2.2) + aPhase * 43.0);
    float ps = aSize * uSize * uBrill * uScale / max(0.1, -mv.z);
    // Tiny points shimmer and alias; keep a 2px floor but dim them instead.
    vTw = tw * clamp(ps / 2.5, 0.25, 1.0);
    vColor = aColor;
    gl_PointSize = clamp(ps, 2.0, 96.0);
  }
`;

const STAR_POINT_FRAG = /* glsl */ `
  varying vec3 vColor;
  varying float vTw;
  void main() {
    vec2 c = gl_PointCoord - 0.5;
    float d2 = dot(c, c);
    if (d2 > 0.25) discard;
    float core = exp(-d2 * 95.0);
    float halo = exp(-d2 * 18.0) * 0.16;
    float spikes = (exp(-abs(c.x) * 70.0) * exp(-abs(c.y) * 8.0) +
                    exp(-abs(c.y) * 70.0) * exp(-abs(c.x) * 8.0)) * 0.28;
    vec3 col = vColor * (halo + spikes + core * 0.6) + vec3(core * 0.55);
    gl_FragColor = vec4(col * vTw, 1.0);
  }
`;

const STAR_SURFACE_VERT = /* glsl */ `
  varying vec3 vPos;
  varying vec3 vNormal;
  varying vec3 vView;
  void main() {
    vPos = position;
    vNormal = normalize(normalMatrix * normal);
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vView = normalize(-mv.xyz);
    gl_Position = projectionMatrix * mv;
  }
`;

const STAR_SURFACE_FRAG = /* glsl */ `
  uniform float uTime;
  uniform vec3 uC1;
  uniform vec3 uC2;
  uniform vec3 uC3;
  uniform float uIntensity;
  uniform float uNoiseScale;
  varying vec3 vPos;
  varying vec3 vNormal;
  varying vec3 vView;
  ${NOISE_GLSL}
  void main() {
    vec3 p = normalize(vPos) * uNoiseScale;
    float n = fbm3(p + vec3(0.0, uTime * 0.12, uTime * 0.05));
    float n2 = fbm3(p * 2.3 - vec3(uTime * 0.08, 0.0, uTime * 0.1));
    float t = clamp(n * 0.65 + n2 * 0.45, 0.0, 1.0);
    vec3 col = mix(uC1, uC2, smoothstep(0.25, 0.6, t));
    col = mix(col, uC3, smoothstep(0.55, 0.85, t));
    float mu = max(dot(vNormal, vView), 0.0);
    col *= 0.55 + 0.45 * pow(mu, 0.5);
    col += uC2 * pow(1.0 - mu, 3.0) * 0.6;
    gl_FragColor = vec4(col * uIntensity, 1.0);
  }
`;

const FRESNEL_VERT = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vView;
  void main() {
    vNormal = normalize(normalMatrix * normal);
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vView = normalize(-mv.xyz);
    gl_Position = projectionMatrix * mv;
  }
`;

const FRESNEL_FRAG = /* glsl */ `
  uniform vec3 uColor;
  uniform float uIntensity;
  uniform float uPower;
  varying vec3 vNormal;
  varying vec3 vView;
  void main() {
    float f = pow(1.0 - max(dot(vNormal, vView), 0.0), uPower);
    gl_FragColor = vec4(uColor * f * uIntensity, 1.0);
  }
`;

const DISK_VERT = /* glsl */ `
  varying vec2 vP;
  varying float vSide;
  uniform float uOuter;
  void main() {
    vP = position.xy;
    vec4 world = modelMatrix * vec4(position, 1.0);
    vec4 center = modelMatrix * vec4(0.0, 0.0, 0.0, 1.0);
    vSide = clamp((world.x - center.x) / uOuter, -1.0, 1.0);
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

const DISK_FRAG = /* glsl */ `
  uniform float uTime;
  uniform float uInner;
  uniform float uOuter;
  uniform float uIntensity;
  uniform vec3 uHot;
  uniform vec3 uWarm;
  uniform vec3 uCool;
  varying vec2 vP;
  varying float vSide;
  ${NOISE_GLSL}
  void main() {
    float r = length(vP);
    float t = clamp((r - uInner) / (uOuter - uInner), 0.0, 1.0);
    float n = fbm3(vec3(vP * 3.5, uTime * 0.15));
    float streaks = 0.5 + 0.5 * sin(r * 46.0 + n * 7.0);
    vec3 col = mix(uHot, uWarm, smoothstep(0.0, 0.45, t));
    col = mix(col, uCool, smoothstep(0.45, 1.0, t));
    float fade = smoothstep(0.0, 0.06, t) * (1.0 - smoothstep(0.62, 1.0, t));
    float doppler = 1.0 + 0.6 * vSide;
    float b = (0.45 + 0.55 * n + 0.35 * streaks) * fade * doppler * uIntensity;
    gl_FragColor = vec4(col * b, 1.0);
  }
`;

const BEAM_VERT = /* glsl */ `
  varying float vAlong;
  uniform float uLength;
  void main() {
    vAlong = clamp(-position.y / uLength, 0.0, 1.0);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const BEAM_FRAG = /* glsl */ `
  uniform vec3 uColor;
  uniform float uIntensity;
  varying float vAlong;
  void main() {
    float a = pow(1.0 - vAlong, 1.8);
    gl_FragColor = vec4(uColor * a * uIntensity, 1.0);
  }
`;

// ============================================================================
// Material factories (all realm-owned materials get cleaned up on switch)
// ============================================================================
const timeMaterials = new Set();

function createStarPointsMaterial(size) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: sharedUniforms.uTime,
      uScale: sharedUniforms.uScale,
      uBrill: sharedUniforms.uBrill,
      uSize: { value: size }
    },
    vertexShader: STAR_POINT_VERT,
    fragmentShader: STAR_POINT_FRAG,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending
  });
}

function createStarGeometry(positions, colors, sizes, seed = 7) {
  const count = positions.length / 3;
  const rnd = seededRandom(seed);
  const phases = new Float32Array(count);
  for (let i = 0; i < count; i++) phases[i] = rnd();
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
  geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
  geo.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));
  return geo;
}

function createStarSurfaceMaterial(c1, c2, c3, intensity = 1.6, noiseScale = 3.2) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: sharedUniforms.uTime,
      uC1: { value: new THREE.Color(c1) },
      uC2: { value: new THREE.Color(c2) },
      uC3: { value: new THREE.Color(c3) },
      uIntensity: { value: intensity },
      uNoiseScale: { value: noiseScale }
    },
    vertexShader: STAR_SURFACE_VERT,
    fragmentShader: STAR_SURFACE_FRAG
  });
}

function createFresnelMaterial(color, intensity = 1.0, power = 2.5) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(color) },
      uIntensity: { value: intensity },
      uPower: { value: power }
    },
    vertexShader: FRESNEL_VERT,
    fragmentShader: FRESNEL_FRAG,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending
  });
}

// ============================================================================
// Canvas textures
// ============================================================================
const sharedTextures = new Set();

function createSoftHaloTexture() {
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const half = size / 2;
  const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0.0, 'rgba(255, 245, 200, 0.75)');
  grad.addColorStop(0.35, 'rgba(251, 191, 36, 0.22)');
  grad.addColorStop(0.7, 'rgba(245, 158, 11, 0.04)');
  grad.addColorStop(1.0, 'rgba(0, 0, 0, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  sharedTextures.add(tex);
  return tex;
}

function createCursorTexture() {
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const half = size / 2;
  const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0.0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.14, 'rgba(255,255,255,0.9)');
  grad.addColorStop(0.32, 'rgba(255,255,255,0.25)');
  grad.addColorStop(1.0, 'rgba(255,255,255,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  ctx.fillStyle = 'rgba(255,255,255,0.7)';
  ctx.beginPath();
  ctx.ellipse(half, half, half * 0.8, 1.2, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.ellipse(half, half, 1.2, half * 0.8, 0, 0, Math.PI * 2);
  ctx.fill();
  const tex = new THREE.CanvasTexture(c);
  sharedTextures.add(tex);
  return tex;
}

function createNebulaTexture(seed) {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const rnd = seededRandom(seed);
  for (let i = 0; i < 46; i++) {
    const a = rnd() * Math.PI * 2;
    const r = Math.pow(rnd(), 0.7) * size * 0.22;
    const x = size / 2 + Math.cos(a) * r;
    const y = size / 2 + Math.sin(a) * r * 0.7;
    const rad = size * (0.06 + rnd() * 0.14);
    const g = ctx.createRadialGradient(x, y, 0, x, y, rad);
    g.addColorStop(0, `rgba(255,255,255,${0.04 + rnd() * 0.1})`);
    g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(c);
  sharedTextures.add(tex);
  return tex;
}

// Draw a blob that wraps across the left/right seam of an equirectangular map.
function wrapEllipse(ctx, w, x, y, rx, ry) {
  for (const off of [-w, 0, w]) {
    if (x + off + rx < 0 || x + off - rx > w) continue;
    ctx.beginPath();
    ctx.ellipse(x + off, y, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
  }
}

function createPlanetTexture(spec, seed) {
  const w = 512;
  const h = 256;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  const rnd = seededRandom(seed);
  const pal = spec.palette;
  const pick = () => pal[Math.floor(rnd() * pal.length)];

  if (spec.style === 'bands') {
    let y = 0;
    while (y < h) {
      const bh = 3 + rnd() * spec.bandSize;
      ctx.fillStyle = pick();
      ctx.fillRect(0, y, w, bh + 1);
      y += bh;
    }
    for (let i = 0; i < 320; i++) {
      ctx.globalAlpha = 0.05 + rnd() * 0.12;
      ctx.fillStyle = pick();
      wrapEllipse(ctx, w, rnd() * w, rnd() * h, 20 + rnd() * 90, 1 + rnd() * 3.5);
    }
    ctx.globalAlpha = 1;
    if (spec.spot) {
      ctx.fillStyle = 'rgba(176, 82, 52, 0.9)';
      wrapEllipse(ctx, w, w * 0.62, h * 0.64, 26, 12);
      ctx.fillStyle = 'rgba(222, 140, 100, 0.8)';
      wrapEllipse(ctx, w, w * 0.62, h * 0.64, 15, 6);
    }
  } else if (spec.style === 'rocky') {
    ctx.fillStyle = pal[0];
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 900; i++) {
      ctx.globalAlpha = 0.05 + rnd() * 0.15;
      ctx.fillStyle = pick();
      const r = 2 + rnd() * 24;
      wrapEllipse(ctx, w, rnd() * w, rnd() * h, r, r * (0.6 + rnd() * 0.4));
    }
    ctx.globalAlpha = 1;
    for (let i = 0; i < 70; i++) {
      const r = 1.5 + rnd() * 7;
      const x = rnd() * w;
      const y = 10 + rnd() * (h - 20);
      ctx.fillStyle = 'rgba(0,0,0,0.12)';
      wrapEllipse(ctx, w, x, y, r, r);
      ctx.fillStyle = 'rgba(255,255,255,0.06)';
      wrapEllipse(ctx, w, x - r * 0.25, y - r * 0.25, r * 0.6, r * 0.6);
    }
    if (spec.caps) {
      const g = ctx.createLinearGradient(0, 0, 0, h);
      g.addColorStop(0, 'rgba(255,255,255,0.85)');
      g.addColorStop(0.07, 'rgba(255,255,255,0)');
      g.addColorStop(0.93, 'rgba(255,255,255,0)');
      g.addColorStop(1, 'rgba(255,255,255,0.75)');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
    }
  } else if (spec.style === 'earth') {
    const ocean = ctx.createLinearGradient(0, 0, 0, h);
    ocean.addColorStop(0, '#0a2f6b');
    ocean.addColorStop(0.5, '#1565c0');
    ocean.addColorStop(1, '#0a2f6b');
    ctx.fillStyle = ocean;
    ctx.fillRect(0, 0, w, h);
    const land = ['#2f6b2f', '#3f7a35', '#6b7a3a', '#9a8550', '#4f8a3f'];
    for (let k = 0; k < 9; k++) {
      const cx = rnd() * w;
      const cy = h * (0.22 + rnd() * 0.56);
      const spread = 18 + rnd() * 34;
      for (let i = 0; i < 70; i++) {
        ctx.fillStyle = land[Math.floor(rnd() * land.length)];
        const ox = (rnd() + rnd() - 1) * spread * 1.6;
        const oy = (rnd() + rnd() - 1) * spread;
        const r = 3 + rnd() * 11;
        wrapEllipse(ctx, w, cx + ox, cy + oy, r, r * 0.8);
      }
    }
    const caps = ctx.createLinearGradient(0, 0, 0, h);
    caps.addColorStop(0, 'rgba(255,255,255,0.95)');
    caps.addColorStop(0.08, 'rgba(255,255,255,0)');
    caps.addColorStop(0.92, 'rgba(255,255,255,0)');
    caps.addColorStop(1, 'rgba(255,255,255,0.95)');
    ctx.fillStyle = caps;
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 150; i++) {
      ctx.fillStyle = `rgba(255,255,255,${0.1 + rnd() * 0.28})`;
      wrapEllipse(ctx, w, rnd() * w, rnd() * h, 10 + rnd() * 46, 2 + rnd() * 6);
    }
  }

  if ('filter' in ctx) {
    ctx.filter = 'blur(1.2px)';
    ctx.drawImage(c, 0, 0);
    ctx.filter = 'none';
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function createRingTexture() {
  const w = 512;
  const h = 4;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  const rnd = seededRandom(91);
  const inner = new THREE.Color('#bfa77a');
  const outer = new THREE.Color('#f3e6c8');
  const tmp = new THREE.Color();
  for (let x = 0; x < w; x++) {
    const t = x / w;
    let a = 0.3 + 0.55 * (0.5 + 0.5 * Math.sin(t * 70 + Math.sin(t * 13) * 2)) * (0.7 + rnd() * 0.3);
    if (t > 0.58 && t < 0.64) a *= 0.1; // Cassini-style gap
    a *= Math.min(1, t / 0.05) * Math.min(1, (1 - t) / 0.08);
    tmp.copy(inner).lerp(outer, t);
    ctx.fillStyle = `rgba(${Math.round(tmp.r * 255)},${Math.round(tmp.g * 255)},${Math.round(tmp.b * 255)},${a.toFixed(3)})`;
    ctx.fillRect(x, 0, 1, h);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createRadialRingGeometry(inner, outer, segments = 128) {
  const geo = new THREE.RingGeometry(inner, outer, segments, 1);
  const pos = geo.attributes.position;
  const uv = geo.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    const r = Math.hypot(pos.getX(i), pos.getY(i));
    uv.setXY(i, (r - inner) / (outer - inner), 0.5);
  }
  return geo;
}

function createTextLabelSprite(name, subtitle, colorHex) {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 128;
  const ctx = c.getContext('2d');
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;

  const draw = () => {
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.font = '700 44px "Space Grotesk", sans-serif';
    ctx.fillStyle = '#ffffff';
    ctx.shadowColor = colorHex;
    ctx.shadowBlur = 16;
    ctx.fillText(`✦ ${name}`, 24, 56);
    ctx.font = '500 28px "JetBrains Mono", monospace';
    ctx.fillStyle = '#bae6fd';
    ctx.shadowBlur = 0;
    ctx.fillText(subtitle, 32, 98);
    tex.needsUpdate = true;
  };
  draw();

  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: tex, transparent: true, opacity: 0.88, depthWrite: false })
  );
  sprite.scale.set(1.25, 0.31, 1);
  sprite.userData.redraw = draw;
  return sprite;
}

const softHaloTexture = createSoftHaloTexture();
const cursorTexture = createCursorTexture();

// ============================================================================
// Lighting
// ============================================================================
scene.add(new THREE.AmbientLight(0x94a3b8, 0.28));
scene.add(new THREE.HemisphereLight(0x7dd3fc, 0x1e1b4b, 0.35));

const sunPointLight = new THREE.PointLight(0xfffaed, 7.5, 40, 1.1);
scene.add(sunPointLight);

const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.9);
rimLight.position.set(8, 10, 6);
scene.add(rimLight);

const backLight = new THREE.DirectionalLight(0xc084fc, 0.6);
backLight.position.set(-8, -6, -5);
scene.add(backLight);

// ============================================================================
// Layer 1: Deep-space galaxy band, nebulae & shooting stars (rotates with wrist)
// ============================================================================
const universeGroup = new THREE.Group();
scene.add(universeGroup);

const starColorsPalette = [
  new THREE.Color(0xffffff),
  new THREE.Color(0xfff1c1),
  new THREE.Color(0x93c5fd),
  new THREE.Color(0x38bdf8),
  new THREE.Color(0xd8b4fe),
  new THREE.Color(0xfda4af)
];

const DEEP_STAR_COUNT = 9000;
{
  const rnd = seededRandom(1234);
  const pos = new Float32Array(DEEP_STAR_COUNT * 3);
  const col = new Float32Array(DEEP_STAR_COUNT * 3);
  const size = new Float32Array(DEEP_STAR_COUNT);
  for (let i = 0; i < DEEP_STAR_COUNT; i++) {
    const i3 = i * 3;
    if (i < DEEP_STAR_COUNT * 0.7) {
      const arms = 4;
      const radius = 4.5 + Math.pow(rnd(), 1.4) * 32;
      const branch = ((i % arms) / arms) * Math.PI * 2;
      const spin = radius * 0.38;
      const spread = (rnd() - 0.5) * 2.4;
      pos[i3] = Math.cos(branch + spin) * radius + spread;
      pos[i3 + 1] = (rnd() - 0.5) * (1.2 + radius * 0.14);
      pos[i3 + 2] = Math.sin(branch + spin) * radius + spread - 5;
    } else {
      const r = 9 + rnd() * 35;
      const theta = rnd() * Math.PI * 2;
      const phi = Math.acos(2 * rnd() - 1);
      pos[i3] = r * Math.sin(phi) * Math.cos(theta);
      pos[i3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      pos[i3 + 2] = r * Math.cos(phi) - 5;
    }
    const c = starColorsPalette[Math.floor(rnd() * starColorsPalette.length)];
    const b = 0.5 + rnd() * 0.5;
    col[i3] = c.r * b;
    col[i3 + 1] = c.g * b;
    col[i3 + 2] = c.b * b;
    size[i] = 0.45 + Math.pow(rnd(), 6) * 2.6;
  }
  universeGroup.add(new THREE.Points(createStarGeometry(pos, col, size, 11), createStarPointsMaterial(0.26)));
}

// Soft nebula clouds far behind everything
[
  { color: 0x7c3aed, pos: [-14, 6, -32], scale: 30, opacity: 0.22 },
  { color: 0x2563eb, pos: [16, -4, -36], scale: 34, opacity: 0.2 },
  { color: 0xdb2777, pos: [4, 10, -40], scale: 26, opacity: 0.13 },
  { color: 0x0d9488, pos: [-20, -10, -28], scale: 24, opacity: 0.13 },
  { color: 0x6366f1, pos: [24, 12, -26], scale: 22, opacity: 0.15 },
  { color: 0xf59e0b, pos: [-6, -14, -38], scale: 20, opacity: 0.08 }
].forEach((n, i) => {
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: createNebulaTexture(300 + i * 17),
      color: n.color,
      transparent: true,
      opacity: n.opacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      fog: false
    })
  );
  sprite.position.set(...n.pos);
  sprite.scale.set(n.scale, n.scale * 0.75, 1);
  sprite.material.rotation = i * 1.1;
  universeGroup.add(sprite);
});

// Shooting stars
const shootingStars = [];
for (let i = 0; i < 4; i++) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array([1, 1, 1, 0, 0, 0]), 3));
  const line = new THREE.Line(
    geo,
    new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      fog: false
    })
  );
  line.visible = false;
  line.frustumCulled = false;
  scene.add(line);
  shootingStars.push({ line, life: 0, maxLife: 1, pos: new THREE.Vector3(), vel: new THREE.Vector3() });
}
let nextShootingStar = 1.5;

function updateShootingStars(dt) {
  nextShootingStar -= dt;
  if (nextShootingStar <= 0) {
    nextShootingStar = 1.8 + Math.random() * 4.5;
    const s = shootingStars.find((x) => x.life <= 0);
    if (s) {
      s.pos.set((Math.random() - 0.5) * 40, 6 + Math.random() * 10, -14 - Math.random() * 14);
      const dir = Math.random() < 0.5 ? 1 : -1;
      s.vel.set(dir * (14 + Math.random() * 10), -(6 + Math.random() * 6), 0);
      s.maxLife = 0.7 + Math.random() * 0.6;
      s.life = s.maxLife;
      s.line.visible = true;
    }
  }
  for (const s of shootingStars) {
    if (s.life <= 0) continue;
    s.life -= dt;
    s.pos.addScaledVector(s.vel, dt);
    const fade = Math.sin(Math.PI * clamp(1 - s.life / s.maxLife, 0, 1));
    const p = s.line.geometry.attributes.position;
    p.setXYZ(0, s.pos.x, s.pos.y, s.pos.z);
    p.setXYZ(1, s.pos.x - s.vel.x * 0.12, s.pos.y - s.vel.y * 0.12, s.pos.z);
    p.needsUpdate = true;
    const c = s.line.geometry.attributes.color;
    c.setXYZ(0, fade, fade, fade);
    c.needsUpdate = true;
    if (s.life <= 0) s.line.visible = false;
  }
}

// ============================================================================
// Layer 2: Near-field interactive Taras + named stars
// ============================================================================
const NEAR_STAR_COUNT = 1500;
const nearHomePositions = new Float32Array(NEAR_STAR_COUNT * 3);
let nearStarGeo;
{
  const rnd = seededRandom(777);
  const pos = new Float32Array(NEAR_STAR_COUNT * 3);
  const col = new Float32Array(NEAR_STAR_COUNT * 3);
  const size = new Float32Array(NEAR_STAR_COUNT);
  for (let i = 0; i < NEAR_STAR_COUNT; i++) {
    const i3 = i * 3;
    pos[i3] = (rnd() - 0.5) * 13.5;
    pos[i3 + 1] = (rnd() - 0.5) * 8.5;
    pos[i3 + 2] = (rnd() - 0.5) * 8.0 - 0.2;
    nearHomePositions[i3] = pos[i3];
    nearHomePositions[i3 + 1] = pos[i3 + 1];
    nearHomePositions[i3 + 2] = pos[i3 + 2];
    const c = starColorsPalette[(i * 3) % starColorsPalette.length];
    col[i3] = c.r;
    col[i3 + 1] = c.g;
    col[i3 + 2] = c.b;
    size[i] = 0.55 + Math.pow(rnd(), 4) * 1.4;
  }
  nearStarGeo = createStarGeometry(pos, col, size, 23);
  const nearPoints = new THREE.Points(nearStarGeo, createStarPointsMaterial(0.3));
  nearPoints.frustumCulled = false;
  scene.add(nearPoints);
}

const totalStars = DEEP_STAR_COUNT + NEAR_STAR_COUNT;
if (starCountBadge) starCountBadge.textContent = `${totalStars.toLocaleString()} TARAS`;

const namedTarasGroup = new THREE.Group();
scene.add(namedTarasGroup);

const NAMED_TARAS_SPEC = [
  { name: 'DHRUVA TARA', sub: 'Pole Star • α UMi', pos: [0.0, 2.35, -1.5], color: 0xfef08a, hex: '#fef08a' },
  { name: 'SIRIUS (VYADHA)', sub: 'Brightest Star • -1.46M', pos: [-3.2, -1.2, 0.6], color: 0x7dd3fc, hex: '#38bdf8' },
  { name: 'ROHINI (ALDEBARAN)', sub: 'Red Giant • α Tau', pos: [3.1, 1.35, 0.4], color: 0xfda4af, hex: '#fb7185' },
  { name: 'VEGA (ABHIJIT)', sub: 'Lyra Alpha • 25 ly', pos: [-2.7, 1.55, -0.8], color: 0xbae6fd, hex: '#7dd3fc' },
  { name: 'ANTARES (JYESHTHA)', sub: 'Supergiant • α Sco', pos: [2.9, -1.45, -0.5], color: 0xfbbf24, hex: '#fbbf24' },
  { name: 'SPICA (CHITRA)', sub: 'Blue Binary • α Vir', pos: [-1.8, -2.0, 1.1], color: 0xc084fc, hex: '#c084fc' }
];

const namedTaraNodes = NAMED_TARAS_SPEC.map((spec) => {
  const holder = new THREE.Group();
  holder.position.set(...spec.pos);
  const starSprite = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: cursorTexture,
      color: new THREE.Color(spec.color).multiplyScalar(1.6),
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    })
  );
  starSprite.scale.set(0.6, 0.6, 1);
  const label = createTextLabelSprite(spec.name, spec.sub, spec.hex);
  label.position.set(0.45, 0.24, 0);
  holder.add(starSprite, label);
  namedTarasGroup.add(holder);
  return { holder, home: new THREE.Vector3(...spec.pos), starSprite, label, glow: 0 };
});

if (document.fonts && document.fonts.ready) {
  document.fonts.ready.then(() => namedTaraNodes.forEach((n) => n.label.userData.redraw()));
}

// Constellation filaments from hand to the nearest Taras (bright at the hand, fading out)
const MAX_CONSTELLATION_LINES = 48;
const constellationGeo = new THREE.BufferGeometry();
constellationGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAX_CONSTELLATION_LINES * 6), 3));
constellationGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(MAX_CONSTELLATION_LINES * 6), 3));
const constellationLines = new THREE.LineSegments(
  constellationGeo,
  new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  })
);
constellationLines.frustumCulled = false;
scene.add(constellationLines);

// ============================================================================
// Central celestial system (4 realms)
// ============================================================================
const objectGroup = new THREE.Group();
scene.add(objectGroup);

const parts = {
  orbiters: [],
  spinners: [],
  rings: [],
  glowSprites: [],
  billboards: [],
  shockwaves: [],
  inspectables: []
};

function disposeTree(root) {
  root.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    const mats = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
    for (const m of mats) {
      if (m.map && !sharedTextures.has(m.map)) m.map.dispose();
      timeMaterials.delete(m);
      m.dispose();
    }
  });
}

function clearObjectGroup() {
  for (const key of Object.keys(parts)) parts[key] = [];
  while (objectGroup.children.length > 0) {
    const child = objectGroup.children[0];
    objectGroup.remove(child);
    disposeTree(child);
  }
}

// ============================================================================
// Facts shown when you point at something (point-to-inspect)
// ============================================================================
const INFO = {
  sun: {
    kicker: 'Star • G-type main sequence', title: 'The Sun (Surya)',
    blurb: 'A yellow dwarf holding 99.8% of the Solar System’s mass.',
    facts: [['Diameter', '~1.39 million km'], ['Surface', '~5,500 °C'], ['Age', '~4.6 billion years'], ['Light to Earth', '~8 min 20 s']]
  },
  Mercury: {
    kicker: 'Planet • Rocky', title: 'Mercury (Budha)',
    blurb: 'Smallest planet and closest to the Sun, with almost no atmosphere.',
    facts: [['From Sun', '0.39 AU'], ['Year', '88 Earth days'], ['Solar day', '176 Earth days'], ['Moons', '0']]
  },
  Venus: {
    kicker: 'Planet • Rocky', title: 'Venus (Shukra)',
    blurb: 'Hottest planet: a runaway greenhouse under thick CO₂ clouds. It spins backwards.',
    facts: [['From Sun', '0.72 AU'], ['Year', '225 Earth days'], ['Surface', '~465 °C'], ['Moons', '0']]
  },
  Earth: {
    kicker: 'Planet • Rocky', title: 'Earth (Prithvi)',
    blurb: 'The only world known to host life, with liquid water oceans on its surface.',
    facts: [['From Sun', '1 AU (149.6 M km)'], ['Year', '365.25 days'], ['Day', '24 hours'], ['Moons', '1']]
  },
  Moon: {
    kicker: 'Natural satellite', title: 'The Moon (Chandra)',
    blurb: 'Tidally locked, so the same face always points toward Earth.',
    facts: [['From Earth', '~384,400 km'], ['Orbit', '27.3 days'], ['Diameter', '~3,475 km']]
  },
  Mars: {
    kicker: 'Planet • Rocky', title: 'Mars (Mangala)',
    blurb: 'The red planet, home to Olympus Mons, the tallest volcano known.',
    facts: [['From Sun', '1.52 AU'], ['Year', '687 Earth days'], ['Day', '24 h 37 min'], ['Moons', '2 (Phobos, Deimos)']]
  },
  Jupiter: {
    kicker: 'Planet • Gas giant', title: 'Jupiter (Guru)',
    blurb: 'Largest planet. Its Great Red Spot is a storm wider than Earth.',
    facts: [['From Sun', '5.2 AU'], ['Year', '11.9 Earth years'], ['Day', '~9 h 56 min'], ['Largest moon', 'Ganymede']]
  },
  Saturn: {
    kicker: 'Planet • Gas giant', title: 'Saturn (Shani)',
    blurb: 'Its rings are mostly water ice. Less dense than water on average.',
    facts: [['From Sun', '9.5 AU'], ['Year', '29.4 Earth years'], ['Day', '~10 h 33 min'], ['Largest moon', 'Titan']]
  },
  Uranus: {
    kicker: 'Planet • Ice giant', title: 'Uranus',
    blurb: 'Rolls around the Sun on its side, tilted about 98°.',
    facts: [['From Sun', '19.2 AU'], ['Year', '84 Earth years'], ['Axial tilt', '~98°']]
  },
  Neptune: {
    kicker: 'Planet • Ice giant', title: 'Neptune',
    blurb: 'Found in 1846 by mathematics before telescopes confirmed it. Fastest winds in the Solar System.',
    facts: [['From Sun', '30.1 AU'], ['Year', '~165 Earth years'], ['Winds', 'up to ~2,000 km/h']]
  },
  blackhole: {
    kicker: 'Galactic core', title: 'Supermassive Black Hole',
    blurb: 'Like Sagittarius A* at the heart of our Milky Way. Not even light escapes its event horizon.',
    facts: [['Sgr A* mass', '~4 million Suns'], ['Distance', '~26,000 light-years'], ['Disk', 'Gas heated to millions of °C']]
  },
  pulsar: {
    kicker: 'Neutron star', title: 'Pulsar',
    blurb: 'A collapsed stellar core whose radio beams sweep past us like a lighthouse.',
    facts: [['Size', '~20 km across'], ['Fastest spin', '~716 turns per second'], ['Discovered', '1967, Jocelyn Bell Burnell']]
  },
  dyson: {
    kicker: 'Hypothetical megastructure', title: 'Dyson Sphere',
    blurb: 'A swarm of collectors around a star to harvest its energy, proposed by Freeman Dyson in 1960.',
    facts: [['Sun’s output', '~3.8 × 10²⁶ W'], ['Idea', 'Search for alien tech by infrared glow']]
  },
  'DHRUVA TARA': {
    kicker: 'Named star • Pole Star', title: 'Dhruva Tara (Polaris)',
    blurb: 'Sits almost exactly above Earth’s north pole, so the sky seems to turn around it.',
    facts: [['Distance', '~430 light-years'], ['Type', 'Yellow supergiant'], ['Constellation', 'Ursa Minor']]
  },
  'SIRIUS (VYADHA)': {
    kicker: 'Named star • Brightest in the night sky', title: 'Sirius (Vyadha)',
    blurb: 'A close binary: a bright white star with a faint white-dwarf companion.',
    facts: [['Distance', '8.6 light-years'], ['Magnitude', '−1.46'], ['Constellation', 'Canis Major']]
  },
  'ROHINI (ALDEBARAN)': {
    kicker: 'Named star • Nakshatra Rohini', title: 'Rohini (Aldebaran)',
    blurb: 'An orange giant marking the eye of Taurus, the Bull.',
    facts: [['Distance', '~65 light-years'], ['Size', '~44× the Sun'], ['Constellation', 'Taurus']]
  },
  'VEGA (ABHIJIT)': {
    kicker: 'Named star • Nakshatra Abhijit', title: 'Vega (Abhijit)',
    blurb: 'A fast-spinning white star and a classic reference point for star brightness.',
    facts: [['Distance', '25 light-years'], ['Magnitude', '~0.03'], ['Constellation', 'Lyra']]
  },
  'ANTARES (JYESHTHA)': {
    kicker: 'Named star • Nakshatra Jyeshtha', title: 'Antares (Jyeshtha)',
    blurb: 'A red supergiant, the heart of the Scorpion. It will one day explode as a supernova.',
    facts: [['Distance', '~550 light-years'], ['Size', '~700× the Sun'], ['Constellation', 'Scorpius']]
  },
  'SPICA (CHITRA)': {
    kicker: 'Named star • Nakshatra Chitra', title: 'Spica (Chitra)',
    blurb: 'Two hot blue stars orbiting so closely they are squeezed into egg shapes.',
    facts: [['Distance', '~250 light-years'], ['Type', 'Blue giant binary'], ['Constellation', 'Virgo']]
  }
};

function inspectable(object, key, radius) {
  parts.inspectables.push({ object, info: INFO[key], radius });
}

const PLANETS = [
  { name: 'Mercury', r: 0.82, size: 0.055, speed: 2.4, tilt: 0.05, style: 'rocky', palette: ['#8b8680', '#a8a29e', '#57534e', '#78716c'] },
  { name: 'Venus', r: 1.06, size: 0.085, speed: 1.85, tilt: -0.06, style: 'bands', bandSize: 30, palette: ['#f5deb3', '#e8c48a', '#d9a55b', '#f2d6a0'] },
  { name: 'Earth', r: 1.36, size: 0.105, speed: 1.4, tilt: 0.08, style: 'earth', hasMoon: true, atmosphere: 0x60a5fa },
  { name: 'Mars', r: 1.64, size: 0.075, speed: 1.08, tilt: -0.09, style: 'rocky', caps: true, palette: ['#b4400f', '#d0602a', '#8a2e0a', '#e07a4a'] },
  { name: 'Jupiter', r: 2.08, size: 0.19, speed: 0.72, tilt: 0.11, style: 'bands', bandSize: 14, spot: true, palette: ['#d8b48a', '#f1e2c6', '#b07a4f', '#e9c99a', '#8f5b3c'] },
  { name: 'Saturn', r: 2.54, size: 0.16, speed: 0.52, tilt: -0.14, style: 'bands', bandSize: 18, hasRing: true, palette: ['#e8d3a2', '#f5e6c4', '#c9a96b', '#dcc08a'] },
  { name: 'Uranus', r: 2.94, size: 0.115, speed: 0.36, tilt: 0.16, style: 'bands', bandSize: 40, palette: ['#9fe3e8', '#b8eef0', '#86d2da'], atmosphere: 0x67e8f9 },
  { name: 'Neptune', r: 3.3, size: 0.11, speed: 0.26, tilt: -0.12, style: 'bands', bandSize: 22, palette: ['#3b6fd8', '#5b8ef0', '#2c4fa8', '#7aa5f5'], atmosphere: 0x3b82f6 }
];

function addCorona(radius, color, intensity, power = 2.2) {
  const corona = new THREE.Mesh(
    new THREE.SphereGeometry(radius, 48, 48),
    createFresnelMaterial(color, intensity, power)
  );
  objectGroup.add(corona);
  return corona;
}

function addHaloSprite(color, scale, opacity) {
  const halo = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: softHaloTexture,
      color,
      transparent: true,
      opacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    })
  );
  halo.scale.set(scale, scale, 1);
  halo.userData.baseScale = scale;
  objectGroup.add(halo);
  parts.glowSprites.push(halo);
}

function buildSolar() {
  const sun = new THREE.Mesh(
    new THREE.SphereGeometry(0.56, 64, 64),
    createStarSurfaceMaterial(0xc2410c, 0xfb923c, 0xfff1c1, 1.7, 3.4)
  );
  objectGroup.add(sun);
  inspectable(sun, 'sun', 0.56);
  addCorona(0.66, 0xf59e0b, 1.4, 2.0);
  addHaloSprite(0xfbbf24, 2.1, 0.45);

  PLANETS.forEach((cfg, idx) => {
    const orbitPivot = new THREE.Group();
    orbitPivot.rotation.x = cfg.tilt;
    orbitPivot.rotation.z = idx * 0.35;
    objectGroup.add(orbitPivot);

    const pts = [];
    for (let i = 0; i < 160; i++) {
      const a = (i / 160) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(a) * cfg.r, 0, Math.sin(a) * cfg.r));
    }
    orbitPivot.add(
      new THREE.LineLoop(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({
          color: 0x93c5fd,
          transparent: true,
          opacity: 0.16,
          blending: THREE.AdditiveBlending,
          depthWrite: false
        })
      )
    );

    const planetHolder = new THREE.Group();
    const planet = new THREE.Mesh(
      new THREE.SphereGeometry(cfg.size, 40, 28),
      new THREE.MeshStandardMaterial({
        map: createPlanetTexture(cfg, 100 + idx * 31),
        roughness: 0.85,
        metalness: 0.0,
        emissive: 0xffffff,
        emissiveIntensity: 0.04
      })
    );
    planet.position.x = cfg.r;
    planet.rotation.z = 0.3 * (idx % 2 ? 1 : -1) * 0.4;
    planetHolder.add(planet);
    parts.spinners.push({ mesh: planet, speed: 0.6 + (idx % 3) * 0.3 });
    inspectable(planet, cfg.name, cfg.size * (cfg.hasRing ? 2.2 : 1));

    if (cfg.atmosphere) {
      const atm = new THREE.Mesh(
        new THREE.SphereGeometry(cfg.size * 1.14, 32, 24),
        createFresnelMaterial(cfg.atmosphere, 1.3, 2.6)
      );
      planet.add(atm);
    }

    if (cfg.hasRing) {
      const ring = new THREE.Mesh(
        createRadialRingGeometry(cfg.size * 1.3, cfg.size * 2.5),
        new THREE.MeshBasicMaterial({
          map: createRingTexture(),
          side: THREE.DoubleSide,
          transparent: true,
          depthWrite: false
        })
      );
      ring.rotation.x = Math.PI / 2.3;
      planetHolder.add(ring);
      ring.position.copy(planet.position);
    }

    if (cfg.hasMoon) {
      const moonPivot = new THREE.Group();
      const moon = new THREE.Mesh(
        new THREE.SphereGeometry(0.03, 20, 16),
        new THREE.MeshStandardMaterial({
          map: createPlanetTexture({ style: 'rocky', palette: ['#a8a29e', '#d6d3d1', '#78716c'] }, 4242),
          roughness: 0.95
        })
      );
      moon.position.x = cfg.size * 2.1;
      moonPivot.add(moon);
      inspectable(moon, 'Moon', 0.03);
      moonPivot.position.copy(planet.position);
      planetHolder.add(moonPivot);
      parts.orbiters.push({ holder: moonPivot, speed: 4.2, phase: 0 });
    }

    orbitPivot.add(planetHolder);
    parts.orbiters.push({ holder: planetHolder, speed: cfg.speed, phase: idx * 1.4 });
  });

  // Asteroid belt
  const rnd = seededRandom(55);
  const count = 700;
  const pos = new Float32Array(count * 3);
  const col = new Float32Array(count * 3);
  const size = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const r = 1.85 + (rnd() - 0.5) * 0.2;
    const a = rnd() * Math.PI * 2;
    pos[i * 3] = Math.cos(a) * r;
    pos[i * 3 + 1] = (rnd() - 0.5) * 0.07;
    pos[i * 3 + 2] = Math.sin(a) * r;
    const g = 0.35 + rnd() * 0.3;
    col[i * 3] = g;
    col[i * 3 + 1] = g * 0.95;
    col[i * 3 + 2] = g * 0.85;
    size[i] = 0.25 + rnd() * 0.35;
  }
  const belt = new THREE.Points(createStarGeometry(pos, col, size, 56), createStarPointsMaterial(0.2));
  objectGroup.add(belt);
  parts.rings.push({ mesh: belt, speedY: 0.25 });

  sunPointLight.color.setHex(0xffd38a);
}

function createDiskMaterial(inner, outer, intensity) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: sharedUniforms.uTime,
      uInner: { value: inner },
      uOuter: { value: outer },
      uIntensity: { value: intensity },
      uHot: { value: new THREE.Color(0xfff7e0).multiplyScalar(1.5) },
      uWarm: { value: new THREE.Color(0xf59e0b) },
      uCool: { value: new THREE.Color(0x9a3412) }
    },
    vertexShader: DISK_VERT,
    fragmentShader: DISK_FRAG,
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending
  });
}

function buildGalaxy() {
  const hole = new THREE.Mesh(new THREE.SphereGeometry(0.4, 48, 48), new THREE.MeshBasicMaterial({ color: 0x000000 }));
  objectGroup.add(hole);
  inspectable(hole, 'blackhole', 0.9);

  const disk = new THREE.Mesh(new THREE.RingGeometry(0.5, 1.35, 160, 4), createDiskMaterial(0.5, 1.35, 0.85));
  disk.rotation.x = Math.PI / 2.25;
  objectGroup.add(disk);

  // Lensed image of the far side of the disk, always facing the camera
  const lensed = new THREE.Mesh(new THREE.RingGeometry(0.44, 0.78, 128, 2), createDiskMaterial(0.44, 0.78, 0.4));
  objectGroup.add(lensed);
  parts.billboards.push(lensed);

  const photonRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.43, 0.012, 16, 128),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0xfff1c1).multiplyScalar(3) })
  );
  objectGroup.add(photonRing);
  parts.billboards.push(photonRing);

  const rnd = seededRandom(2024);
  const count = 7000;
  const pos = new Float32Array(count * 3);
  const col = new Float32Array(count * 3);
  const size = new Float32Array(count);
  const coreC = new THREE.Color(0xffe8a3);
  const armC = new THREE.Color(0x7dd3fc);
  const outerC = new THREE.Color(0xa78bfa);
  const pinkC = new THREE.Color(0xf472b6);
  const tmp = new THREE.Color();
  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    const r = 0.7 + Math.pow(rnd(), 1.6) * 2.7;
    const branch = ((i % 4) / 4) * Math.PI * 2;
    const curve = r * 2.3;
    const jitter = (rnd() - 0.5) * 0.12 * (1 + r * 0.6);
    const jitter2 = (rnd() - 0.5) * 0.12 * (1 + r * 0.6);
    pos[i3] = Math.cos(branch + curve) * r + jitter;
    pos[i3 + 1] = (rnd() - 0.5) * 0.12 * (3.6 - r);
    pos[i3 + 2] = Math.sin(branch + curve) * r + jitter2;
    const t = clamp((r - 0.7) / 2.7, 0, 1);
    tmp.copy(coreC).lerp(armC, Math.min(1, t * 1.8)).lerp(outerC, Math.max(0, t - 0.5));
    if (rnd() < 0.06) tmp.copy(pinkC);
    col[i3] = tmp.r;
    col[i3 + 1] = tmp.g;
    col[i3 + 2] = tmp.b;
    size[i] = 0.35 + Math.pow(rnd(), 5) * 1.6 + (1 - t) * 0.3;
  }
  const arms = new THREE.Points(createStarGeometry(pos, col, size, 77), createStarPointsMaterial(0.17));
  // Tilt the spiral toward the viewer so the arms read as a spiral, not an edge-on band
  const galaxyTilt = new THREE.Group();
  galaxyTilt.rotation.x = 0.62;
  galaxyTilt.add(arms);
  objectGroup.add(galaxyTilt);
  parts.rings.push({ mesh: arms, speedY: -0.45 });
  parts.rings.push({ mesh: disk, speedZ: 1.4 });

  sunPointLight.color.setHex(0xc084fc);
}

function buildPulsar() {
  const core = new THREE.Mesh(
    new THREE.SphereGeometry(0.34, 48, 48),
    createStarSurfaceMaterial(0x1e3a8a, 0x38bdf8, 0xe0f2fe, 2.0, 4.0)
  );
  objectGroup.add(core);
  inspectable(core, 'pulsar', 0.5);
  addCorona(0.42, 0x38bdf8, 1.6, 2.0);
  addHaloSprite(0x60a5fa, 1.6, 0.35);

  // Lighthouse beams
  const beamPivot = new THREE.Group();
  beamPivot.rotation.z = 0.45;
  const spinner = new THREE.Group();
  beamPivot.add(spinner);
  const beamLength = 3.4;
  for (const dir of [1, -1]) {
    const geo = new THREE.ConeGeometry(0.22, beamLength, 32, 1, true);
    geo.translate(0, -beamLength / 2, 0);
    const beam = new THREE.Mesh(
      geo,
      new THREE.ShaderMaterial({
        uniforms: {
          uColor: { value: new THREE.Color(0x7dd3fc) },
          uIntensity: { value: 0.75 },
          uLength: { value: beamLength }
        },
        vertexShader: BEAM_VERT,
        fragmentShader: BEAM_FRAG,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending
      })
    );
    beam.rotation.x = dir > 0 ? 0 : Math.PI;
    beam.rotation.z = 0.0;
    spinner.add(beam);
  }
  spinner.rotation.x = 0.6;
  objectGroup.add(beamPivot);
  parts.rings.push({ mesh: beamPivot, speedY: 2.4 });

  const webGeo = new THREE.IcosahedronGeometry(1.85, 1);
  const webWire = new THREE.Mesh(
    webGeo,
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.32,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    })
  );
  objectGroup.add(webWire);
  parts.rings.push({ mesh: webWire, speedY: 0.45, speedX: 0.22 });

  const vCount = webGeo.attributes.position.count;
  const col = new Float32Array(vCount * 3);
  const size = new Float32Array(vCount);
  const gold = new THREE.Color(0xfef08a);
  for (let i = 0; i < vCount; i++) {
    col[i * 3] = gold.r;
    col[i * 3 + 1] = gold.g;
    col[i * 3 + 2] = gold.b;
    size[i] = 1.4;
  }
  webWire.add(
    new THREE.Points(
      createStarGeometry(new Float32Array(webGeo.attributes.position.array), col, size, 5),
      createStarPointsMaterial(0.3)
    )
  );

  // Expanding shockwave rings
  for (let i = 0; i < 3; i++) {
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.96, 1.0, 128),
      new THREE.MeshBasicMaterial({
        color: 0x7dd3fc,
        transparent: true,
        opacity: 0,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      })
    );
    ring.rotation.x = Math.PI / 2 + 0.3;
    objectGroup.add(ring);
    parts.shockwaves.push({ mesh: ring, offset: i / 3 });
  }

  sunPointLight.color.setHex(0x38bdf8);
}

function buildDyson() {
  const star = new THREE.Mesh(
    new THREE.SphereGeometry(0.5, 48, 48),
    createStarSurfaceMaterial(0x065f46, 0x34d399, 0xecfdf5, 1.7, 3.0)
  );
  objectGroup.add(star);
  inspectable(star, 'dyson', 0.8);
  addCorona(0.6, 0x34d399, 1.3, 2.2);
  addHaloSprite(0x6ee7b7, 1.9, 0.35);

  [
    { r: 1.05, tube: 0.034, col: 0xfbbf24, sx: 1.1, sy: 0.4 },
    { r: 1.44, tube: 0.038, col: 0x38bdf8, sx: -0.6, sy: 1.0 },
    { r: 1.84, tube: 0.042, col: 0xc084fc, sx: 0.3, sy: -0.8 }
  ].forEach((spec, idx) => {
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(spec.r, spec.tube, 24, 160),
      new THREE.MeshStandardMaterial({
        color: spec.col,
        emissive: spec.col,
        emissiveIntensity: 0.7,
        metalness: 0.85,
        roughness: 0.25
      })
    );
    ring.rotation.set(idx * 0.8, idx * 0.5, 0);
    objectGroup.add(ring);
    parts.rings.push({ mesh: ring, speedX: spec.sx, speedY: spec.sy });
  });

  // Geodesic collector frame
  const frame = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(2.25, 2)),
    new THREE.LineBasicMaterial({
      color: 0x6ee7b7,
      transparent: true,
      opacity: 0.12,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    })
  );
  objectGroup.add(frame);
  parts.rings.push({ mesh: frame, speedY: 0.08, speedX: 0.03 });

  // Swarm of collector satellites
  const rnd = seededRandom(808);
  const count = 600;
  const pos = new Float32Array(count * 3);
  const col = new Float32Array(count * 3);
  const size = new Float32Array(count);
  const c = new THREE.Color(0xa7f3d0);
  for (let i = 0; i < count; i++) {
    const r = 0.8 + rnd() * 1.3;
    const theta = rnd() * Math.PI * 2;
    const phi = Math.acos(2 * rnd() - 1);
    pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
    pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta) * 0.5;
    pos[i * 3 + 2] = r * Math.cos(phi);
    col[i * 3] = c.r;
    col[i * 3 + 1] = c.g;
    col[i * 3 + 2] = c.b;
    size[i] = 0.3 + rnd() * 0.4;
  }
  const swarm = new THREE.Points(createStarGeometry(pos, col, size, 9), createStarPointsMaterial(0.2));
  objectGroup.add(swarm);
  parts.rings.push({ mesh: swarm, speedY: 0.6 });

  sunPointLight.color.setHex(0x34d399);
}

const REALMS = {
  solar: { name: 'Solar System', build: buildSolar },
  galaxy: { name: 'Spiral Galaxy & Black Hole', build: buildGalaxy },
  supernova: { name: 'Pulsar & Tara Web', build: buildPulsar },
  dyson: { name: 'Celestial Dyson Sphere', build: buildDyson }
};

function buildRealm(realmType) {
  clearObjectGroup();
  state.currentRealm = realmType;
  REALMS[realmType].build();
}

buildRealm('solar');

// ============================================================================
// Hand cursor & tether
// ============================================================================
const cursorGroup = new THREE.Group();
cursorGroup.visible = false;
scene.add(cursorGroup);

const cursorStarSprite = new THREE.Sprite(
  new THREE.SpriteMaterial({
    map: cursorTexture,
    color: 0xfbbf24,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  })
);
cursorStarSprite.scale.set(0.6, 0.6, 1);

const cursorRingMesh = new THREE.Mesh(
  new THREE.RingGeometry(0.15, 0.175, 48),
  new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.85,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  })
);
cursorGroup.add(cursorStarSprite, cursorRingMesh);

const tetherGeo = new THREE.BufferGeometry();
tetherGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
const tetherMat = new THREE.LineBasicMaterial({
  color: 0xfbbf24,
  transparent: true,
  opacity: 0,
  blending: THREE.AdditiveBlending,
  depthWrite: false
});
const tetherLine = new THREE.Line(tetherGeo, tetherMat);
tetherLine.frustumCulled = false;
scene.add(tetherLine);

// ============================================================================
// MediaPipe HandLandmarker & webcam
// ============================================================================
async function initHandLandmarker() {
  try {
    setStatus('loading', 'Loading hand tracking model…');
    const { FilesetResolver, HandLandmarker } = await import(`${MEDIAPIPE_URL}/vision_bundle.mjs`);
    const vision = await FilesetResolver.forVisionTasks(`${MEDIAPIPE_URL}/wasm`);
    const options = (delegate) => ({
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        delegate
      },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.6,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.5
    });
    try {
      state.handLandmarker = await HandLandmarker.createFromOptions(vision, options('GPU'));
    } catch (gpuError) {
      console.warn('GPU delegate unavailable, falling back to CPU:', gpuError);
      state.handLandmarker = await HandLandmarker.createFromOptions(vision, options('CPU'));
    }
    setStatus('ready', 'Model ready — connecting camera…');
    await startWebcam();
  } catch (err) {
    console.error('Failed to initialize MediaPipe HandLandmarker:', err);
    setStatus('error', 'Hand tracking unavailable');
    cameraSpinner.classList.add('hidden');
    cameraMsgText.textContent = `Could not load the hand model (${err.message}). Mouse & touch controls still work.`;
  }
}

async function startWebcam() {
  if (!state.handLandmarker) return;
  try {
    cameraOverlayMsg.classList.remove('hidden');
    cameraSpinner.classList.remove('hidden');
    retryCameraBtn.classList.add('hidden');
    cameraMsgText.textContent = 'Opening Astral Hand Scanner…';

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 60 }, facingMode: 'user' },
      audio: false
    });
    videoEl.srcObject = stream;
    await videoEl.play();

    canvasEl.width = videoEl.videoWidth || 640;
    canvasEl.height = videoEl.videoHeight || 480;

    state.cameraActive = true;
    cameraOverlayMsg.classList.add('hidden');
    camLiveDot.classList.remove('paused');
    cameraBtn.textContent = 'Pause Camera';
    setStatus('ready', 'Universe link active');
  } catch (err) {
    console.error('Webcam access error:', err);
    state.cameraActive = false;
    camLiveDot.classList.add('paused');
    setStatus('error', 'Camera permission needed');
    cameraSpinner.classList.add('hidden');
    cameraMsgText.textContent = 'Allow webcam access to steer the universe with your hands. Mouse & touch work meanwhile.';
    retryCameraBtn.classList.remove('hidden');
  }
}

function stopWebcam() {
  if (videoEl.srcObject) {
    videoEl.srcObject.getTracks().forEach((t) => t.stop());
    videoEl.srcObject = null;
  }
  state.cameraActive = false;
  loseHands();
  camLiveDot.classList.add('paused');
  cameraBtn.textContent = 'Start Camera';
  cameraOverlayMsg.classList.remove('hidden');
  cameraSpinner.classList.add('hidden');
  retryCameraBtn.classList.remove('hidden');
  cameraMsgText.textContent = 'Astral Scanner paused.';
  setStatus('loading', 'Scanner paused');
}

// ============================================================================
// Hand tracking: filtering, gestures, mapping
// ============================================================================
function createHandTrack(label) {
  const make = (minCutoff, beta) => Array.from({ length: 63 }, () => new OneEuroFilter(minCutoff, beta));
  const pts = () => Array.from({ length: 21 }, () => ({ x: 0, y: 0, z: 0 }));
  return {
    label,
    imgFilters: make(1.5, 6.0),
    worldFilters: make(1.5, 40.0),
    lm: pts(),
    wl: pts(),
    lastSeen: -1e9,
    pinching: false,
    pinchRatio: 1,
    mid: { x: 0.5, y: 0.5 },
    palmPx: 0.2,
    extended: 0,
    curled: 0,
    isFist: false
  };
}

const dist3 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
// [tip, pip] for index, middle, ring, pinky
const FINGERS = [[8, 6], [12, 10], [16, 14], [20, 18]];

function ingestHand(track, rawImg, rawWorld, now) {
  const t = now / 1000;
  if (now - track.lastSeen > 300) {
    track.imgFilters.forEach((f) => f.reset());
    track.worldFilters.forEach((f) => f.reset());
    track.pinching = false;
  }
  track.lastSeen = now;
  for (let i = 0; i < 21; i++) {
    const a = rawImg[i];
    const o = track.lm[i];
    o.x = track.imgFilters[i * 3].filter(a.x, t);
    o.y = track.imgFilters[i * 3 + 1].filter(a.y, t);
    o.z = track.imgFilters[i * 3 + 2].filter(a.z, t);
    const b = rawWorld ? rawWorld[i] : a;
    const p = track.wl[i];
    p.x = track.worldFilters[i * 3].filter(b.x, t);
    p.y = track.worldFilters[i * 3 + 1].filter(b.y, t);
    p.z = track.worldFilters[i * 3 + 2].filter(b.z, t);
  }

  // Pinch measured relative to palm length => same feel near or far from the camera.
  const w = track.wl;
  const palm = Math.hypot(w[0].x - w[9].x, w[0].y - w[9].y, w[0].z - w[9].z) || 1e-3;
  const pinch = Math.hypot(w[4].x - w[8].x, w[4].y - w[8].y, w[4].z - w[8].z);
  track.pinchRatio = pinch / palm;
  const enter = config.pinchThreshold;
  const exit = enter * 1.35;
  if (!track.pinching && track.pinchRatio < enter) track.pinching = true;
  else if (track.pinching && track.pinchRatio > exit) track.pinching = false;

  // Finger states: a fingertip farther from the wrist than its middle joint is extended.
  let extended = 0;
  let curled = 0;
  for (const [tip, pip] of FINGERS) {
    const r = dist3(w[0], w[tip]) / (dist3(w[0], w[pip]) || 1e-3);
    if (r > 1.15) extended++;
    else if (r < 1.0) curled++;
  }
  track.extended = extended;
  track.curled = curled;
  track.isFist = curled === 4;
  // In a fist the thumb rests on the index finger; that is not a pinch.
  if (track.isFist) track.pinching = false;

  const l = track.lm;
  track.mid.x = (l[4].x + l[8].x) * 0.5;
  track.mid.y = (l[4].y + l[8].y) * 0.5;
  track.palmPx = Math.hypot(l[0].x - l[9].x, l[0].y - l[9].y);
}

const _v0 = new THREE.Vector3();
const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v3 = new THREE.Vector3();
const _bx = new THREE.Vector3();
const _by = new THREE.Vector3();
const _bz = new THREE.Vector3();
const _m4 = new THREE.Matrix4();
const _hq = new THREE.Quaternion();
const _dq = new THREE.Quaternion();
const _dqa = new THREE.Quaternion();
const _dqu = new THREE.Quaternion();
const _qi = new THREE.Quaternion();
const _axis = new THREE.Vector3();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');

// Mirror x (the preview is mirrored) and flip y/z into three.js space.
const toScene = (p, out) => out.set(-p.x, -p.y, -p.z);

function handQuaternion(w, out) {
  const wrist = toScene(w[0], _v0);
  const middle = toScene(w[9], _v1);
  const index = toScene(w[5], _v2);
  const pinky = toScene(w[17], _v3);
  _by.subVectors(middle, wrist).normalize();
  _bx.subVectors(index, pinky);
  _bz.crossVectors(_bx, _by).normalize();
  _bx.crossVectors(_by, _bz).normalize();
  _m4.makeBasis(_bx, _by, _bz);
  return out.setFromRotationMatrix(_m4);
}

function amplifyRotation(q, gain, out) {
  let { x, y, z, w } = q;
  if (w < 0) {
    x = -x; y = -y; z = -z; w = -w;
  }
  const s = Math.sqrt(Math.max(0, 1 - w * w));
  if (s < 1e-5) return out.identity();
  const angle = Math.min(Math.PI * 0.98, 2 * Math.acos(clamp(w, -1, 1)) * gain);
  _axis.set(x / s, y / s, z / s);
  return out.setFromAxisAngle(_axis, angle);
}

function anchorRotation(track) {
  handQuaternion(track.wl, state.rotAnchor.hand);
  state.rotAnchor.obj.copy(state.targetQuaternion);
  state.rotAnchor.uni.copy(state.universeTarget);
}

function updateCursorFromHand(track) {
  const nx = clamp((0.5 - track.mid.x) / 0.4, -1.15, 1.15);
  const ny = clamp((0.5 - track.mid.y) / 0.38, -1.15, 1.15);
  if (state.depthBase === null) state.depthBase = track.palmPx;
  const z = clamp(Math.log(track.palmPx / state.depthBase) * 4.5, -config.bounds.z, config.bounds.z);
  state.handCursorPos.set(nx * config.bounds.x, ny * config.bounds.y, z);
}

function enterMode(mode, primary, secondary) {
  const prev = state.mode;
  if (mode === 'grab' && prev !== 'grab') sfx.lock();
  else if (mode === 'zoom' && prev !== 'zoom') sfx.zoom();
  else if (prev === 'grab' || prev === 'zoom') sfx.release();
  anchorRotation(primary);
  if (mode === 'grab') {
    state.grabOffset.subVectors(state.targetPosition, state.handCursorPos);
  } else if (mode === 'zoom') {
    state.zoomBase.d = Math.max(0.02, Math.hypot(primary.mid.x - secondary.mid.x, primary.mid.y - secondary.mid.y));
    state.zoomBase.s = state.targetScale;
  }
  state.mode = mode;
}

function loseHands() {
  state.handDetected = false;
  state.isPinching = false;
  state.mode = 'idle';
  state.depthBase = null;
  state.primaryLabel = null;
  state.handsCount = 0;
  clearOverlayCanvas();
  updateIdleUI();
}

function detectHands(now) {
  if (!(state.handLandmarker && state.cameraActive && videoEl.readyState >= 2)) return;
  if (videoEl.currentTime === state.lastVideoTime) return;
  state.lastVideoTime = videoEl.currentTime;

  let results;
  try {
    results = state.handLandmarker.detectForVideo(videoEl, now);
  } catch (err) {
    console.warn('detectForVideo failed:', err);
    return;
  }

  const lms = results.landmarks || [];
  const worlds = results.worldLandmarks || [];
  const handed = results.handedness || results.handednesses || [];
  const seen = [];

  for (let i = 0; i < lms.length; i++) {
    let label = handed[i] && handed[i][0] ? handed[i][0].categoryName : `H${i}`;
    if (seen.some((t) => t.label === label)) label = `${label}#2`;
    if (!state.hands.has(label)) state.hands.set(label, createHandTrack(label));
    const track = state.hands.get(label);
    ingestHand(track, lms[i], worlds[i], now);
    seen.push(track);
  }

  if (seen.length === 0) {
    if (state.handDetected && now - state.lastHandSeen > config.lostGraceMs) loseHands();
    if (!state.handDetected) clearOverlayCanvas();
    return;
  }

  state.lastHandSeen = now;
  const wasDetected = state.handDetected;
  state.handDetected = true;
  state.handsCount = seen.length;

  let primary = seen.find((t) => t.label === state.primaryLabel);
  if (!primary) {
    primary = seen[0];
    state.primaryLabel = primary.label;
    state.depthBase = null;
  }
  const secondary = seen.find((t) => t !== primary) || null;

  updateCursorFromHand(primary);

  const newMode = secondary && primary.pinching && secondary.pinching
    ? 'zoom'
    : primary.pinching
      ? 'grab'
      : 'hover';
  if (!wasDetected || newMode !== state.mode) enterMode(newMode, primary, secondary);

  if (state.mode === 'grab') {
    state.targetPosition.addVectors(state.handCursorPos, state.grabOffset);
    state.targetPosition.x = clamp(state.targetPosition.x, -config.bounds.x, config.bounds.x);
    state.targetPosition.y = clamp(state.targetPosition.y, -config.bounds.y, config.bounds.y);
    state.targetPosition.z = clamp(state.targetPosition.z, -config.bounds.z, config.bounds.z);
  }

  if (state.mode === 'zoom') {
    const d = Math.hypot(primary.mid.x - secondary.mid.x, primary.mid.y - secondary.mid.y);
    state.targetScale = clamp((state.zoomBase.s * d) / state.zoomBase.d, config.minScale, config.maxScale);
  } else {
    // Relative wrist rotation: twist from wherever your hand started.
    handQuaternion(primary.wl, _hq);
    _dq.copy(_hq).multiply(_qi.copy(state.rotAnchor.hand).invert());
    amplifyRotation(_dq, config.rotGain, _dqa);
    state.targetQuaternion.copy(_dqa).multiply(state.rotAnchor.obj);
    amplifyRotation(_dq, config.rotGain * 0.4, _dqu);
    state.universeTarget.copy(_dqu).multiply(state.rotAnchor.uni);

    _euler.setFromQuaternion(_dqa, 'YXZ');
    state.wristAnglesDeg.pitch = Math.round(THREE.MathUtils.radToDeg(_euler.x));
    state.wristAnglesDeg.yaw = Math.round(THREE.MathUtils.radToDeg(_euler.y));
    state.wristAnglesDeg.roll = Math.round(THREE.MathUtils.radToDeg(_euler.z));
  }

  state.isPinching = primary.pinching;
  state.pinchRatio = primary.pinchRatio;
  updateGestures(primary, now);
  drawHandOverlay(seen, primary);
}

// ============================================================================
// Extra gestures: open-palm swipe (change realm) & fist hold (re-center)
// ============================================================================
const REALM_ORDER = ['solar', 'galaxy', 'supernova', 'dyson'];
const gesture = { history: [], lastSwipe: 0, fistStart: 0, fistFired: false, fistProgress: 0, flash: '', flashUntil: 0 };
const SWIPE_WINDOW_MS = 350;
const SWIPE_MIN_DX = 0.22;
const FIST_HOLD_MS = 800;

function cycleRealm(dir) {
  const i = REALM_ORDER.indexOf(state.currentRealm);
  selectRealm(REALM_ORDER[(i + dir + REALM_ORDER.length) % REALM_ORDER.length]);
}

function updateGestures(track, now) {
  const hover = state.mode === 'hover';
  const open = track.extended === 4;

  // Swipe: palm center travels fast sideways while the hand stays open the whole time.
  const h = gesture.history;
  h.push({ t: now, x: track.lm[9].x, y: track.lm[9].y, open });
  while (h.length && now - h[0].t > SWIPE_WINDOW_MS) h.shift();
  if (hover && open && h.length >= 4 && now - gesture.lastSwipe > 900 && h.every((s) => s.open)) {
    const dx = track.lm[9].x - h[0].x;
    const dy = track.lm[9].y - h[0].y;
    if (Math.abs(dx) > SWIPE_MIN_DX && Math.abs(dy) < Math.abs(dx) * 0.6) {
      gesture.lastSwipe = now;
      h.length = 0;
      // The preview is mirrored: image x shrinking means the hand moved right on screen.
      const dir = dx < 0 ? 1 : -1;
      sfx.swipe();
      cycleRealm(dir);
      gesture.flash = dir > 0 ? 'Swipe → next realm' : '← Swipe: previous realm';
      gesture.flashUntil = now + 900;
    }
  }

  // Fist: hold to re-center everything.
  if (hover && track.isFist) {
    if (!gesture.fistStart) gesture.fistStart = now;
    gesture.fistProgress = clamp((now - gesture.fistStart) / FIST_HOLD_MS, 0, 1);
    if (gesture.fistProgress >= 1 && !gesture.fistFired) {
      gesture.fistFired = true;
      resetCosmos();
      sfx.reset();
      showToast('Cosmos centered');
    }
  } else {
    gesture.fistStart = 0;
    gesture.fistProgress = 0;
    gesture.fistFired = false;
  }
}

// ============================================================================
// Mouse / touch fallback (works with no camera)
// ============================================================================
const pointers = new Map();
let pinchStart = null;
const _rq = new THREE.Quaternion();
const AXIS_X = new THREE.Vector3(1, 0, 0);
const AXIS_Y = new THREE.Vector3(0, 1, 0);

function rotateTargetsBy(dx, dy) {
  _rq.setFromAxisAngle(AXIS_Y, dx * 0.006);
  state.targetQuaternion.premultiply(_rq);
  _rq.setFromAxisAngle(AXIS_X, dy * 0.006);
  state.targetQuaternion.premultiply(_rq);
  _rq.setFromAxisAngle(AXIS_Y, dx * 0.0015);
  state.universeTarget.premultiply(_rq);
}

const canvasDom = renderer.domElement;
canvasDom.style.touchAction = 'none';
canvasDom.addEventListener('contextmenu', (e) => e.preventDefault());

canvasDom.addEventListener('pointerdown', (e) => {
  canvasDom.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button, shift: e.shiftKey });
  state.lastPointerTime = performance.now();
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    pinchStart = { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, s: state.targetScale };
  }
});

canvasDom.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId);
  if (!p || state.handDetected) return;
  const dx = e.clientX - p.x;
  const dy = e.clientY - p.y;
  p.x = e.clientX;
  p.y = e.clientY;
  state.lastPointerTime = performance.now();

  if (pointers.size === 1) {
    if (p.button === 2 || e.shiftKey) {
      const k = 0.0085;
      state.targetPosition.x = clamp(state.targetPosition.x + dx * k, -config.bounds.x, config.bounds.x);
      state.targetPosition.y = clamp(state.targetPosition.y - dy * k, -config.bounds.y, config.bounds.y);
    } else {
      rotateTargetsBy(dx, dy);
    }
  } else if (pointers.size === 2 && pinchStart) {
    const [a, b] = [...pointers.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    state.targetScale = clamp((pinchStart.s * d) / pinchStart.d, config.minScale, config.maxScale);
  }
});

canvasDom.addEventListener('pointermove', (e) => {
  mouseHover.x = e.clientX;
  mouseHover.y = e.clientY;
  mouseHover.at = performance.now();
  mouseHover.inside = true;
});
canvasDom.addEventListener('pointerleave', () => {
  mouseHover.inside = false;
});

const endPointer = (e) => {
  pointers.delete(e.pointerId);
  if (pointers.size < 2) pinchStart = null;
};
canvasDom.addEventListener('pointerup', endPointer);
canvasDom.addEventListener('pointercancel', endPointer);

canvasDom.addEventListener(
  'wheel',
  (e) => {
    e.preventDefault();
    state.lastPointerTime = performance.now();
    state.targetScale = clamp(state.targetScale * Math.exp(-e.deltaY * 0.0012), config.minScale, config.maxScale);
  },
  { passive: false }
);

canvasDom.addEventListener('dblclick', () => triggerPulse());

// ============================================================================
// Near-field Tara physics & constellation filaments
// ============================================================================
const bestIdx = new Int32Array(MAX_CONSTELLATION_LINES);
const bestDist = new Float32Array(MAX_CONSTELLATION_LINES);
const _local = new THREE.Vector3();
const _home = new THREE.Vector3();

function updateNearFieldTaras(now, dt) {
  const arr = nearStarGeo.attributes.position.array;
  const lineArr = constellationGeo.attributes.position.array;
  const colArr = constellationGeo.attributes.color.array;
  const t = now * 0.001;
  const f60 = dt * 60;

  const kHome = damp(0.035, dt);
  const kMag = damp(0.03, dt);
  const handOn = state.handDetected;
  const grabbing = state.mode === 'grab';

  const hx = cursorGroup.position.x;
  const hy = cursorGroup.position.y;
  const hz = cursorGroup.position.z;
  const cx = objectGroup.position.x;
  const cy = objectGroup.position.y;
  const cz = objectGroup.position.z;

  const pulse = state.supernovaPulse;
  state.supernovaPulse *= Math.pow(0.92, f60);

  let nBest = 0;
  const LINE_RADIUS = 2.1;
  const SHELL = 0.6;

  for (let i = 0; i < NEAR_STAR_COUNT; i++) {
    const i3 = i * 3;
    let x = arr[i3];
    let y = arr[i3 + 1];
    let z = arr[i3 + 2];
    const driftX = nearHomePositions[i3] + Math.sin(t * 0.5 + i) * 0.16;
    const driftY = nearHomePositions[i3 + 1] + Math.cos(t * 0.4 + i * 0.7) * 0.16;
    const driftZ = nearHomePositions[i3 + 2];
    let goHome = true;

    if (handOn && grabbing) {
      const dx = cx - x;
      const dy = cy - y;
      const dz = cz - z;
      const distSq = dx * dx + dy * dy + dz * dz;
      if (distSq < 25 && distSq > 0.3) {
        const dist = Math.sqrt(distSq);
        const pull = (0.045 / (0.4 + dist * 0.35)) * f60;
        x += dx * pull - dy * 0.022 * f60;
        y += dy * pull + dx * 0.022 * f60;
        z += dz * pull;
        goHome = false;
      }
    } else if (handOn) {
      const dx = hx - x;
      const dy = hy - y;
      const dz = hz - z;
      const dist = Math.hypot(dx, dy, dz);
      if (dist < 2.6) {
        // Gather into a loose shell around the hand instead of collapsing onto it.
        const f = (1 - SHELL / Math.max(dist, 0.05)) * kMag;
        x += dx * f - dy * 0.008 * f60;
        y += dy * f + dx * 0.008 * f60;
        z += dz * f;
        goHome = false;

        if (dist < LINE_RADIUS) {
          if (nBest < MAX_CONSTELLATION_LINES) {
            let j = nBest++;
            while (j > 0 && bestDist[j - 1] > dist) {
              bestDist[j] = bestDist[j - 1];
              bestIdx[j] = bestIdx[j - 1];
              j--;
            }
            bestDist[j] = dist;
            bestIdx[j] = i;
          } else if (dist < bestDist[nBest - 1]) {
            let j = nBest - 1;
            while (j > 0 && bestDist[j - 1] > dist) {
              bestDist[j] = bestDist[j - 1];
              bestIdx[j] = bestIdx[j - 1];
              j--;
            }
            bestDist[j] = dist;
            bestIdx[j] = i;
          }
        }
      }
    }

    if (goHome) {
      x += (driftX - x) * kHome;
      y += (driftY - y) * kHome;
      z += (driftZ - z) * kHome;
    }

    if (pulse > 0.01) {
      const rx = x - cx;
      const ry = y - cy;
      const rz = z - cz;
      const rLen = Math.hypot(rx, ry, rz) || 1;
      const push = pulse * 0.38 * f60;
      x += (rx / rLen) * push;
      y += (ry / rLen) * push;
      z += (rz / rLen) * push;
    }

    arr[i3] = x;
    arr[i3 + 1] = y;
    arr[i3 + 2] = z;
  }
  nearStarGeo.attributes.position.needsUpdate = true;

  for (let k = 0; k < nBest; k++) {
    const i3 = bestIdx[k] * 3;
    const l6 = k * 6;
    const fade = 1 - bestDist[k] / LINE_RADIUS;
    lineArr[l6] = hx;
    lineArr[l6 + 1] = hy;
    lineArr[l6 + 2] = hz;
    lineArr[l6 + 3] = arr[i3];
    lineArr[l6 + 4] = arr[i3 + 1];
    lineArr[l6 + 5] = arr[i3 + 2];
    colArr[l6] = 0.45 * fade;
    colArr[l6 + 1] = 0.8 * fade;
    colArr[l6 + 2] = 1.0 * fade;
    colArr[l6 + 3] = 0.15 * fade;
    colArr[l6 + 4] = 0.3 * fade;
    colArr[l6 + 5] = 0.5 * fade;
  }
  constellationGeo.setDrawRange(0, nBest * 2);
  constellationGeo.attributes.position.needsUpdate = true;
  constellationGeo.attributes.color.needsUpdate = true;

  // Named Taras lean toward your hand and brighten
  _local.copy(cursorGroup.position);
  namedTarasGroup.worldToLocal(_local);
  const kNamed = damp(0.05, dt);
  for (let i = 0; i < namedTaraNodes.length; i++) {
    const node = namedTaraNodes[i];
    _home.set(
      node.home.x + Math.sin(t * 0.7 + i * 1.5) * 0.12,
      node.home.y + Math.cos(t * 0.6 + i * 1.2) * 0.12,
      node.home.z
    );
    const near = handOn && node.holder.position.distanceTo(_local) < 2.2;
    node.holder.position.lerp(near ? _local : _home, near ? damp(0.035, dt) : kNamed);
    node.glow += ((near ? 1 : 0) - node.glow) * kNamed;
    const s = 0.58 + Math.sin(t * 4 + i) * 0.06 + node.glow * 0.35;
    node.starSprite.scale.set(s, s, 1);
    node.label.material.opacity = 0.75 + node.glow * 0.25;
  }
}

// ============================================================================
// Webcam overlay
// ============================================================================
function clearOverlayCanvas() {
  canvasCtx.clearRect(0, 0, canvasEl.width, canvasEl.height);
}

function drawHandOverlay(tracks, primary) {
  const w = canvasEl.width;
  const h = canvasEl.height;
  canvasCtx.clearRect(0, 0, w, h);
  canvasCtx.lineCap = 'round';
  canvasCtx.lineJoin = 'round';

  for (const track of tracks) {
    const lm = track.lm;
    const isPrimary = track === primary;
    const pinching = track.pinching;

    canvasCtx.lineWidth = isPrimary ? 2.4 : 1.8;
    canvasCtx.strokeStyle = pinching
      ? 'rgba(251, 191, 36, 0.9)'
      : isPrimary
        ? 'rgba(125, 211, 252, 0.8)'
        : 'rgba(192, 132, 252, 0.7)';
    canvasCtx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      canvasCtx.moveTo(lm[a].x * w, lm[a].y * h);
      canvasCtx.lineTo(lm[b].x * w, lm[b].y * h);
    }
    canvasCtx.stroke();

    const tx = lm[4].x * w;
    const ty = lm[4].y * h;
    const ix = lm[8].x * w;
    const iy = lm[8].y * h;
    const mx = (tx + ix) * 0.5;
    const my = (ty + iy) * 0.5;

    canvasCtx.beginPath();
    canvasCtx.moveTo(tx, ty);
    canvasCtx.lineTo(ix, iy);
    canvasCtx.lineWidth = pinching ? 3.5 : 1.6;
    canvasCtx.strokeStyle = pinching ? '#fbbf24' : '#38bdf8';
    canvasCtx.stroke();

    const orb = pinching ? 12 : clamp(track.pinchRatio * 14, 5, 18);
    const grad = canvasCtx.createRadialGradient(mx, my, 1, mx, my, orb * 1.6);
    if (pinching) {
      grad.addColorStop(0, 'rgba(255,255,255,1)');
      grad.addColorStop(0.4, 'rgba(251,191,36,0.85)');
      grad.addColorStop(1, 'rgba(251,191,36,0)');
    } else {
      grad.addColorStop(0, 'rgba(125,211,252,0.8)');
      grad.addColorStop(1, 'rgba(56,189,248,0)');
    }
    canvasCtx.beginPath();
    canvasCtx.arc(mx, my, orb * 1.6, 0, Math.PI * 2);
    canvasCtx.fillStyle = grad;
    canvasCtx.fill();

    for (let i = 0; i < 21; i++) {
      let r = 3;
      let fill = isPrimary ? '#7dd3fc' : '#d8b4fe';
      if (i === 4 || i === 8) {
        r = 5.5;
        fill = '#fbbf24';
      } else if (i === 0) {
        r = 5.2;
        fill = '#c084fc';
      }
      canvasCtx.beginPath();
      canvasCtx.arc(lm[i].x * w, lm[i].y * h, r, 0, Math.PI * 2);
      canvasCtx.fillStyle = fill;
      canvasCtx.fill();
    }
  }
}

// ============================================================================
// UI status & telemetry
// ============================================================================
function setStatus(mode, message) {
  statusDot.className = `status-dot ${mode}`;
  statusText.textContent = message;
}

const PINCH_OPEN = 0.95;
const PINCH_CLOSED = 0.12;
const pinchToMeter = (ratio) => clamp((PINCH_OPEN - ratio) / (PINCH_OPEN - PINCH_CLOSED), 0, 1);

const MODE_LABELS = {
  idle: ['Awaiting Hand', 'gesture-badge'],
  hover: ['Cosmos Coupled', 'gesture-badge tracking'],
  grab: ['✦ Gravity Lock', 'gesture-badge pinching'],
  zoom: ['⤢ Cosmic Zoom', 'gesture-badge pinching']
};

function updateTelemetryUI(now = performance.now()) {
  const p = objectGroup.position;
  posVal.textContent = `${p.x.toFixed(1)}, ${p.y.toFixed(1)}, ${p.z.toFixed(1)}`;
  zoomVal.textContent = `${state.displayScale.toFixed(2)}×`;
  handsVal.textContent = state.handDetected ? String(state.handsCount) : '0';

  if (!state.handDetected) return;

  pinchBar.style.width = `${Math.round(pinchToMeter(state.pinchRatio) * 100)}%`;
  pinchReadout.textContent = `${state.pinchRatio.toFixed(2)}${state.isPinching ? ' ✦ LOCK' : ''}`;
  rollVal.textContent = `${state.wristAnglesDeg.roll}°`;
  pitchVal.textContent = `${state.wristAnglesDeg.pitch}°`;
  yawVal.textContent = `${state.wristAnglesDeg.yaw}°`;

  let [label, cls] = MODE_LABELS[state.mode];
  if (gesture.fistProgress > 0) {
    label = gesture.fistFired ? '✊ Centered' : `✊ Centering ${Math.round(gesture.fistProgress * 100)}%`;
    cls = 'gesture-badge pinching';
  } else if (now < gesture.flashUntil) {
    label = gesture.flash;
    cls = 'gesture-badge pinching';
  }
  if (gestureBadge.textContent !== label) {
    gestureBadge.textContent = label;
    gestureBadge.className = cls;
  }
  handednessLabel.textContent =
    state.mode === 'zoom' ? 'Two-hand zoom' : state.mode === 'grab' ? 'Singularity active' : state.handsCount > 1 ? '2 hands coupled' : 'Hand coupled';

  instPinch.classList.toggle('active-gesture', state.mode === 'grab');
  instZoom.classList.toggle('active-gesture', state.mode === 'zoom');
  instRotate.classList.toggle('active-rotate', state.mode !== 'zoom');
  instExpand.classList.toggle('active-rotate', state.mode === 'hover');
}

function updateIdleUI() {
  gestureBadge.textContent = MODE_LABELS.idle[0];
  gestureBadge.className = MODE_LABELS.idle[1];
  handednessLabel.textContent = 'Scanning space…';
  pinchBar.style.width = '0%';
  pinchReadout.textContent = '—';
  instPinch.classList.remove('active-gesture');
  instZoom.classList.remove('active-gesture');
  instRotate.classList.remove('active-rotate');
  instExpand.classList.remove('active-rotate');
}

function updateThresholdMarker() {
  pinchThresholdMarker.style.left = `${Math.round(clamp(pinchToMeter(config.pinchThreshold), 0.03, 0.97) * 100)}%`;
}
updateThresholdMarker();

let toastTimer = null;
function showToast(text) {
  realmToast.textContent = text;
  realmToast.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => realmToast.classList.remove('visible'), 1600);
}

// ============================================================================
// Point-to-inspect: hover the hand cursor (or mouse) over an object for facts
// ============================================================================
const namedInspectables = namedTaraNodes.map((node, i) => ({
  object: node.starSprite,
  info: INFO[NAMED_TARAS_SPEC[i].name],
  radius: 0.22
}));

const mouseHover = { x: 0, y: 0, at: -1e9, inside: false };
const inspect = { current: null, lastSeen: 0 };
const _wp = new THREE.Vector3();
const _ws = new THREE.Vector3();
const _ndc = new THREE.Vector3();

const selectRing = new THREE.Mesh(
  new THREE.RingGeometry(1, 1.07, 72),
  new THREE.MeshBasicMaterial({
    color: 0xfef08a,
    transparent: true,
    opacity: 0,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    depthTest: false
  })
);
selectRing.renderOrder = 10;
scene.add(selectRing);

function pointerScreenPos(now) {
  if (state.handDetected) {
    if (state.mode !== 'hover') return null;
    _ndc.copy(cursorGroup.position).project(camera);
    return { x: ((_ndc.x + 1) / 2) * window.innerWidth, y: ((1 - _ndc.y) / 2) * window.innerHeight };
  }
  if (mouseHover.inside && pointers.size === 0 && now - mouseHover.at < 4000) return { x: mouseHover.x, y: mouseHover.y };
  return null;
}

function screenInfo(item) {
  item.object.getWorldPosition(_wp);
  _ndc.copy(_wp).project(camera);
  if (_ndc.z > 1 || _ndc.z < -1) return null;
  item.object.getWorldScale(_ws);
  const depth = camera.position.distanceTo(_wp);
  const pxPerUnit = window.innerHeight / 2 / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  return {
    x: ((_ndc.x + 1) / 2) * window.innerWidth,
    y: ((1 - _ndc.y) / 2) * window.innerHeight,
    r: (item.radius * _ws.x * pxPerUnit) / Math.max(depth, 0.1)
  };
}

function updateInspect(now) {
  const p = pointerScreenPos(now);
  let best = null;
  let bestScore = Infinity;
  if (p) {
    for (const list of [parts.inspectables, namedInspectables]) {
      for (const item of list) {
        if (!item.info) continue;
        const si = screenInfo(item);
        if (!si) continue;
        const score = Math.hypot(si.x - p.x, si.y - p.y) - si.r;
        const limit = item === inspect.current ? 46 : 26; // stickier once selected
        if (score < limit && score < bestScore) {
          best = item;
          bestScore = score;
        }
      }
    }
  }
  if (best) inspect.lastSeen = now;
  // Hold the card briefly after the pointer slips off so it doesn't flicker.
  if (!best && inspect.current && now - inspect.lastSeen < 450) best = inspect.current;
  if (best !== inspect.current) {
    inspect.current = best;
    if (best) {
      showInfo(best.info);
      sfx.hover();
    } else {
      infoCard.classList.remove('visible');
    }
  }
}

function showInfo(info) {
  infoKicker.textContent = info.kicker;
  infoTitle.textContent = info.title;
  infoBlurb.textContent = info.blurb;
  infoFacts.replaceChildren(
    ...info.facts.map(([k, v]) => {
      const row = document.createElement('div');
      const dt = document.createElement('dt');
      const dd = document.createElement('dd');
      dt.textContent = k;
      dd.textContent = v;
      row.append(dt, dd);
      return row;
    })
  );
  infoCard.classList.add('visible');
}

function updateSelectRing(now, dt) {
  const item = inspect.current;
  const target = item ? 0.45 : 0;
  selectRing.material.opacity += (target - selectRing.material.opacity) * damp(0.2, dt);
  if (!item) return;
  item.object.getWorldPosition(_wp);
  item.object.getWorldScale(_ws);
  selectRing.position.copy(_wp);
  const r = item.radius * _ws.x * 1.45 + 0.05 + Math.sin(now * 0.006) * 0.012;
  selectRing.scale.set(r, r, r);
  selectRing.lookAt(camera.position);
}

// ============================================================================
// Sound: generated in the browser with Web Audio (no files). Off until enabled.
// ============================================================================
const REALM_CHORDS = {
  solar: [110, 164.81, 220, 277.18],
  galaxy: [98, 146.83, 196, 233.08],
  supernova: [123.47, 185, 246.94, 311.13],
  dyson: [130.81, 196, 261.63, 329.63]
};

const audio = { ctx: null, master: null, droneOscs: [], noiseBuf: null, enabled: false };

function ensureAudio() {
  if (audio.ctx) return true;
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return false;
  const ctx = new AC();
  audio.ctx = ctx;
  audio.master = ctx.createGain();
  audio.master.gain.value = 0;
  const comp = ctx.createDynamicsCompressor();
  audio.master.connect(comp).connect(ctx.destination);

  // White noise buffer reused for whooshes and the space-wind bed
  const len = ctx.sampleRate * 2;
  audio.noiseBuf = ctx.createBuffer(1, len, ctx.sampleRate);
  const data = audio.noiseBuf.getChannelData(0);
  for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;

  // Ambient drone: detuned triangles through a slowly breathing low-pass
  const filter = ctx.createBiquadFilter();
  filter.type = 'lowpass';
  filter.frequency.value = 520;
  filter.Q.value = 0.8;
  const lfo = ctx.createOscillator();
  const lfoGain = ctx.createGain();
  lfo.frequency.value = 0.06;
  lfoGain.gain.value = 260;
  lfo.connect(lfoGain).connect(filter.frequency);
  lfo.start();
  const droneGain = ctx.createGain();
  droneGain.gain.value = 0.05;
  filter.connect(droneGain).connect(audio.master);
  REALM_CHORDS[state.currentRealm].forEach((f, i) => {
    const osc = ctx.createOscillator();
    osc.type = i === 0 ? 'sine' : 'triangle';
    osc.frequency.value = f;
    osc.detune.value = (i % 2 ? 1 : -1) * 6;
    const g = ctx.createGain();
    g.gain.value = i === 0 ? 0.9 : 0.35;
    osc.connect(g).connect(filter);
    osc.start();
    audio.droneOscs.push(osc);
  });

  const wind = ctx.createBufferSource();
  wind.buffer = audio.noiseBuf;
  wind.loop = true;
  const windFilter = ctx.createBiquadFilter();
  windFilter.type = 'bandpass';
  windFilter.frequency.value = 380;
  windFilter.Q.value = 0.6;
  const windGain = ctx.createGain();
  windGain.gain.value = 0.012;
  wind.connect(windFilter).connect(windGain).connect(audio.master);
  wind.start();
  return true;
}

function setSound(on) {
  if (on && !ensureAudio()) return;
  audio.enabled = on;
  if (audio.ctx) {
    if (on) audio.ctx.resume();
    audio.master.gain.setTargetAtTime(on ? 0.9 : 0, audio.ctx.currentTime, 0.25);
  }
  soundBtn.classList.toggle('on', on);
  soundBtn.setAttribute('aria-pressed', String(on));
  soundBtn.title = on ? 'Sound on (M)' : 'Sound off (M)';
}

function retuneDrone(realm) {
  if (!audio.ctx) return;
  const t = audio.ctx.currentTime;
  REALM_CHORDS[realm].forEach((f, i) => audio.droneOscs[i] && audio.droneOscs[i].frequency.setTargetAtTime(f, t, 0.6));
}

function tone(freq, dur, { type = 'sine', vol = 0.1, to = null, delay = 0 } = {}) {
  if (!audio.enabled) return;
  const ctx = audio.ctx;
  const t = ctx.currentTime + delay;
  const osc = ctx.createOscillator();
  const g = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, t);
  if (to) osc.frequency.exponentialRampToValueAtTime(to, t + dur);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(vol, t + 0.012);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  osc.connect(g).connect(audio.master);
  osc.start(t);
  osc.stop(t + dur + 0.05);
}

function whoosh(dur, from, to, vol) {
  if (!audio.enabled) return;
  const ctx = audio.ctx;
  const t = ctx.currentTime;
  const src = ctx.createBufferSource();
  src.buffer = audio.noiseBuf;
  const f = ctx.createBiquadFilter();
  f.type = 'bandpass';
  f.Q.value = 1.4;
  f.frequency.setValueAtTime(from, t);
  f.frequency.exponentialRampToValueAtTime(to, t + dur);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(vol, t + dur * 0.3);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  src.connect(f).connect(g).connect(audio.master);
  src.start(t);
  src.stop(t + dur + 0.05);
}

const sfx = {
  lock: () => tone(660, 0.22, { vol: 0.1, to: 990 }),
  release: () => tone(520, 0.16, { vol: 0.06, to: 380 }),
  zoom: () => {
    tone(440, 0.2, { vol: 0.07, to: 660 });
    tone(660, 0.2, { vol: 0.05, to: 880, delay: 0.06 });
  },
  hover: () => tone(1320, 0.08, { vol: 0.025 }),
  swipe: () => whoosh(0.45, 500, 2600, 0.18),
  pulse: () => {
    whoosh(1.1, 180, 3200, 0.22);
    tone(90, 0.9, { vol: 0.22, to: 40 });
  },
  realm: () => [523.25, 659.25, 783.99].forEach((f, i) => tone(f, 0.5, { type: 'triangle', vol: 0.05, delay: i * 0.08 })),
  reset: () => [783.99, 587.33, 392].forEach((f, i) => tone(f, 0.35, { type: 'triangle', vol: 0.06, delay: i * 0.07 })),
  snap: () => tone(1800, 0.06, { type: 'square', vol: 0.03 })
};

// ============================================================================
// Snapshot & first-run guide
// ============================================================================
function takeSnapshot() {
  composer.render();
  renderer.domElement.toBlob((blob) => {
    if (!blob) return;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `tara-cosmos-${state.currentRealm}-${new Date().toISOString().replace(/[:.]/g, '-')}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 3000);
  }, 'image/png');
  sfx.snap();
  snapFlash.classList.remove('flash');
  void snapFlash.offsetWidth;
  snapFlash.classList.add('flash');
  showToast('Snapshot saved');
}

const GUIDE_KEY = 'taraCosmos.guideSeen';
function openGuide() {
  guideOverlay.classList.remove('hidden');
  guideClose.focus();
}
function closeGuide() {
  guideOverlay.classList.add('hidden');
  try {
    localStorage.setItem(GUIDE_KEY, '1');
  } catch (_) {
    /* storage may be blocked; the guide simply shows again next time */
  }
}

// ============================================================================
// Main loop
// ============================================================================
let lastFrameTime = performance.now();
const _scaleTarget = new THREE.Vector3();

function adaptQuality() {
  // Hidden or throttled pages report bogus FPS; don't let that degrade quality.
  if (document.visibilityState !== 'visible' || !document.hasFocus()) {
    quality.lowFor = 0;
    quality.highFor = 0;
    return;
  }
  if (state.fps < 42 && quality.pr > 0.85) {
    quality.lowFor += 0.5;
    quality.highFor = 0;
    if (quality.lowFor >= 2) {
      quality.pr = Math.max(0.75, quality.pr - 0.25);
      quality.lowFor = 0;
      applySize();
    }
  } else if (state.fps >= 57 && quality.pr < quality.max) {
    quality.highFor += 0.5;
    quality.lowFor = 0;
    if (quality.highFor >= 6) {
      quality.pr = Math.min(quality.max, quality.pr + 0.25);
      quality.highFor = 0;
      applySize();
    }
  } else {
    quality.lowFor = 0;
    quality.highFor = 0;
  }
}

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min((now - lastFrameTime) * 0.001, 0.1);
  lastFrameTime = now;
  sharedUniforms.uTime.value = now * 0.001;

  state.frameCount++;
  if (now - state.lastFpsUpdate >= 500) {
    state.fps = Math.round((state.frameCount * 1000) / (now - state.lastFpsUpdate));
    fpsValue.textContent = state.fps;
    state.frameCount = 0;
    state.lastFpsUpdate = now;
    adaptQuality();
  }

  // 1. Hands
  detectHands(now);

  // 2. Idle drift when nobody is steering
  const userIdle = !state.handDetected && now - state.lastPointerTime > 2500;
  state.idleSpin += ((userIdle ? 1 : 0) - state.idleSpin) * damp(0.02, dt);
  if (state.idleSpin > 0.001) {
    _rq.setFromAxisAngle(AXIS_Y, dt * 0.25 * state.idleSpin);
    state.targetQuaternion.premultiply(_rq);
    _rq.setFromAxisAngle(AXIS_Y, dt * 0.04 * state.idleSpin);
    state.universeTarget.premultiply(_rq);
  }

  // 3. Smoothly follow targets
  const kp = damp(config.posSmooth, dt);
  const kr = damp(config.rotSmooth, dt);
  objectGroup.position.lerp(state.targetPosition, kp);
  objectGroup.quaternion.slerp(state.targetQuaternion, kr);
  universeGroup.quaternion.slerp(state.universeTarget, kr * 0.6);
  namedTarasGroup.quaternion.slerp(state.universeTarget, kr * 0.4);
  sunPointLight.position.copy(objectGroup.position);

  state.intro = Math.min(1, state.intro + dt / 0.9);
  const grabBoost = state.mode === 'grab' ? 1.08 : 1;
  state.displayScale += (state.targetScale * grabBoost - state.displayScale) * damp(0.12, dt);
  const introScale = Math.max(0.001, easeOutBack(state.intro));
  objectGroup.scale.copy(_scaleTarget.setScalar(state.displayScale * introScale));

  // 4. Cursor & tether
  if (state.handDetected) {
    cursorGroup.visible = true;
    cursorGroup.position.lerp(state.handCursorPos, damp(0.4, dt));
    cursorGroup.lookAt(camera.position);
    const active = state.mode === 'grab' || state.mode === 'zoom';
    const color = active ? 0xfbbf24 : 0x38bdf8;
    cursorStarSprite.material.color.setHex(color);
    cursorRingMesh.material.color.setHex(color);
    if (gesture.fistProgress > 0) {
      cursorStarSprite.material.color.setHex(0xffffff);
      cursorRingMesh.material.color.setHex(0xffffff);
      cursorRingMesh.scale.setScalar(1.6 - gesture.fistProgress * 1.0);
    } else {
      cursorRingMesh.scale.setScalar(active ? 0.78 : 1.12 + Math.sin(now * 0.008) * 0.08);
    }

    const tp = tetherGeo.attributes.position;
    tp.setXYZ(0, cursorGroup.position.x, cursorGroup.position.y, cursorGroup.position.z);
    tp.setXYZ(1, objectGroup.position.x, objectGroup.position.y, objectGroup.position.z);
    tp.needsUpdate = true;
    tetherMat.opacity += ((state.mode === 'grab' ? 0.75 : 0.15) - tetherMat.opacity) * damp(0.2, dt);
    tetherMat.color.setHex(color);
  } else {
    cursorGroup.visible = false;
    tetherMat.opacity = 0;
  }

  // 5. Realm animation
  for (const o of parts.orbiters) o.holder.rotation.y = now * 0.001 * o.speed + o.phase;
  for (const s of parts.spinners) s.mesh.rotation.y += dt * s.speed;
  for (const r of parts.rings) {
    if (r.speedX) r.mesh.rotation.x += dt * r.speedX;
    if (r.speedY) r.mesh.rotation.y += dt * r.speedY;
    if (r.speedZ) r.mesh.rotation.z += dt * r.speedZ;
  }
  for (let i = 0; i < parts.glowSprites.length; i++) {
    const sp = parts.glowSprites[i];
    const s = sp.userData.baseScale * (1 + Math.sin(now * 0.004 + i) * 0.05);
    sp.scale.set(s, s, 1);
  }
  for (const b of parts.billboards) b.lookAt(camera.position);
  for (const sw of parts.shockwaves) {
    const phase = (now * 0.00045 + sw.offset) % 1;
    const s = 0.5 + phase * 2.8;
    sw.mesh.scale.set(s, s, s);
    sw.mesh.material.opacity = Math.pow(1 - phase, 2) * 0.55;
  }

  // 6. Particles
  updateNearFieldTaras(now, dt);
  updateShootingStars(dt);

  // 7. UI at ~15 Hz (DOM writes every frame are wasted work)
  if (now - state.lastUiUpdate > 66) {
    state.lastUiUpdate = now;
    updateTelemetryUI(now);
    updateInspect(now);
  }
  updateSelectRing(now, dt);

  composer.render();
}

// ============================================================================
// Controls & events
// ============================================================================
function selectRealm(realm) {
  if (!REALMS[realm]) return;
  shapeSelect.value = realm;
  realmPills.forEach((pill) => pill.classList.toggle('active', pill.dataset.realm === realm));
  buildRealm(realm);
  state.intro = 0;
  state.supernovaPulse = Math.max(state.supernovaPulse, 0.6);
  inspect.current = null;
  infoCard.classList.remove('visible');
  retuneDrone(realm);
  sfx.realm();
  showToast(REALMS[realm].name);
}

function triggerPulse() {
  state.supernovaPulse = 1.6;
  sfx.pulse();
  bloomPass.strength = config.bloom + 1.2;
  const start = performance.now();
  const decay = () => {
    const k = Math.min(1, (performance.now() - start) / 700);
    bloomPass.strength = config.bloom + 1.2 * (1 - k);
    if (k < 1) requestAnimationFrame(decay);
  };
  requestAnimationFrame(decay);
}

function resetCosmos() {
  state.targetPosition.set(0, 0, 0);
  state.targetQuaternion.identity();
  state.universeTarget.identity();
  state.targetScale = 1;
  const primary = state.hands.get(state.primaryLabel);
  if (state.handDetected && primary) {
    state.depthBase = primary.palmPx;
    updateCursorFromHand(primary);
    anchorRotation(primary);
    if (state.mode === 'grab') state.grabOffset.subVectors(state.targetPosition, state.handCursorPos);
  }
}

realmPills.forEach((pill) => pill.addEventListener('click', () => selectRealm(pill.dataset.realm)));
shapeSelect.addEventListener('change', (e) => selectRealm(e.target.value));

lerpSlider.addEventListener('input', (e) => {
  config.posSmooth = parseFloat(e.target.value);
  lerpDisplay.textContent = config.posSmooth.toFixed(2);
});
rotLerpSlider.addEventListener('input', (e) => {
  config.rotSmooth = parseFloat(e.target.value);
  rotLerpDisplay.textContent = config.rotSmooth.toFixed(2);
});
pinchSlider.addEventListener('input', (e) => {
  config.pinchThreshold = parseFloat(e.target.value);
  pinchDisplay.textContent = config.pinchThreshold.toFixed(2);
  updateThresholdMarker();
});
const BRILLIANCE_DEFAULT = parseFloat(starScaleSlider.defaultValue || '1.3');
starScaleSlider.addEventListener('input', (e) => {
  config.starBrilliance = parseFloat(e.target.value);
  starScaleDisplay.textContent = `${config.starBrilliance.toFixed(1)}x`;
  sharedUniforms.uBrill.value = config.starBrilliance / BRILLIANCE_DEFAULT;
});
bloomSlider.addEventListener('input', (e) => {
  config.bloom = parseFloat(e.target.value);
  bloomDisplay.textContent = config.bloom.toFixed(2);
  bloomPass.strength = config.bloom;
});

warpBtn.addEventListener('click', triggerPulse);
resetBtn.addEventListener('click', resetCosmos);
cameraBtn.addEventListener('click', () => (state.cameraActive ? stopWebcam() : startWebcam()));
retryCameraBtn.addEventListener('click', startWebcam);

function toggleHudPanels() {
  const collapsed = hudLeft.classList.toggle('collapsed');
  hudWebcam.classList.toggle('collapsed', collapsed);
  restoreHudBtn.classList.toggle('hidden', !collapsed);
}
hudToggleBtn.addEventListener('click', toggleHudPanels);
restoreHudBtn.addEventListener('click', toggleHudPanels);

const REALM_KEYS = { 1: 'solar', 2: 'galaxy', 3: 'supernova', 4: 'dyson' };
window.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = e.target && e.target.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
  const key = e.key.toLowerCase();
  if (!guideOverlay.classList.contains('hidden')) {
    if (key === 'escape' || key === 'enter') {
      e.preventDefault();
      closeGuide();
    }
    return;
  }
  if (key === '?' || key === '/') openGuide();
  else if (key === 'm') setSound(!audio.enabled);
  else if (key === 'p') takeSnapshot();
  else if (key === 'arrowright') cycleRealm(1);
  else if (key === 'arrowleft') cycleRealm(-1);
  else if (REALM_KEYS[key]) selectRealm(REALM_KEYS[key]);
  else if (key === 'h') toggleHudPanels();
  else if (key === 'r') resetCosmos();
  else if (key === 'c') state.cameraActive ? stopWebcam() : startWebcam();
  else if (key === ' ' && tag !== 'BUTTON') {
    e.preventDefault();
    triggerPulse();
  }
});

window.addEventListener('resize', applySize);

soundBtn.addEventListener('click', () => setSound(!audio.enabled));
snapBtn.addEventListener('click', takeSnapshot);
helpBtn.addEventListener('click', openGuide);
guideClose.addEventListener('click', closeGuide);
guideOverlay.addEventListener('click', (e) => {
  if (e.target === guideOverlay) closeGuide();
});

let guideSeen = false;
try {
  guideSeen = localStorage.getItem(GUIDE_KEY) === '1';
} catch (_) {
  /* ignore */
}
if (!guideSeen) openGuide();

// Boot: render immediately, load hand tracking in the background
requestAnimationFrame(animate);
initHandLandmarker();
