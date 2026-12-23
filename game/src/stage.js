// The 3D stage: renderer, camera, instruments on the tables, picking and movement.
import * as THREE from 'three';
import { makeInstrument, MAT } from './models.js';
import { buildTheatre, environment, TABLE_Y, MAYO_Y } from './theatre.js';

const V = (x, y, z) => new THREE.Vector3(x, y, z);
const ease = (t) => t < .5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;

// How much to draw, best first. A slow computer moves down this list until it keeps up.
const LEVELS = [
  { pixels: 4e6, idle: 30 },
  { pixels: 2.2e6, idle: 30, simple: true },
  { pixels: 1.2e6, idle: 24, simple: true },
  { pixels: .5e6, idle: 8, simple: true },
];
// Without the graphics chip the browser draws every pixel on the processor, tens of times slower.
function drawsInSoftware() {
  const gl = document.createElement('canvas').getContext('webgl2'); if (!gl) return false;
  let name = gl.getParameter(gl.RENDERER); // Chrome hides the name here, Firefox gives it
  if (name === 'WebKit WebGL') { const x = gl.getExtension('WEBGL_debug_renderer_info'); if (x) name = gl.getParameter(x.UNMASKED_RENDERER_WEBGL); }
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return /llvmpipe|softpipe|swiftshader|swrast|software|basic render/i.test(name);
}

export class Stage {
  constructor(canvas) {
    this.canvas = canvas;
    this.software = drawsInSoftware(); this.level = 0; this.shadowUntil = 0;
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: !this.software, powerPreference: 'high-performance' });
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap; r.shadowMap.autoUpdate = false; // see render()
    r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = .92;
    this.scene = new THREE.Scene(); this.scene.background = new THREE.Color(0x8fa9a8);
    this.scene.environment = environment(r); this.scene.environmentIntensity = .62;
    this.camera = new THREE.PerspectiveCamera(40, 1, .05, 20);
    this.theatre = buildTheatre(this.scene);
    this.items = []; this.tweens = new Set(); this.held = null; this.time = 0;
    this.cam = { target: V(0, .95, -.4), dist: 1, yaw: 0, pitch: .9 }; this.view = 'table'; this.pan = V(0, 0, 0); this.zoom = 1;
    const glow = document.createElement('canvas'); glow.width = glow.height = 128; const g = glow.getContext('2d'), gr = g.createRadialGradient(64, 64, 8, 64, 64, 64);
    gr.addColorStop(0, 'rgba(255,214,130,.95)'); gr.addColorStop(.55, 'rgba(255,196,90,.45)'); gr.addColorStop(1, 'rgba(255,190,80,0)'); g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
    this.glowMap = new THREE.CanvasTexture(glow);
    this.glows = [];
    new ResizeObserver(() => this.resize()).observe(canvas); this.resize(); this.snap();
    this.bindPointer();
  }

  // ---------- table contents ----------
  clear() { this.wake(); for (const o of this.items) this.scene.remove(o); this.items = []; this.held = null; this.highlight([]); this.tweens.clear(); }
  add(id, pos, { yaw = 0, area = 'table', tag = null } = {}) {
    const o = makeInstrument(id); o.position.copy(pos); o.rotation.y = yaw; o.userData.home = { pos: pos.clone(), yaw }; o.userData.area = area; o.userData.tag = tag;
    this.scene.add(o); this.items.push(o); this.wake(); return o;
  }
  layTable(rows, instruments, skip = new Set(), counts = {}) {
    const z0 = [.275, .0, -.27];
    rows.forEach((ids, r) => {
      const list = []; for (const id of ids) for (let i = 0; i < (counts[id] ?? instruments[id].default_tray_count); i++) list.push(id);
      const widths = list.map(id => Math.max(makeInstrument(id).userData.size.x, .012)), total = widths.reduce((a, b) => a + b, 0), gap = Math.min(.034, (1.25 - total) / Math.max(1, list.length - 1));
      let x = -(total + gap * (list.length - 1)) / 2;
      list.forEach((id, i) => { if (!skip.has(id)) this.add(id, V(x + widths[i] / 2, TABLE_Y + .001, z0[r] + (r === 2 ? 0 : 0))); x += widths[i] + gap; });
    });
  }
  toMayo(o, slot, n) { const p = V(.3 - .24 + .48 * (slot + .5) / n, MAYO_Y + .001, -.665); o.userData.home = { pos: p, yaw: 0 }; o.userData.area = 'mayo'; return this.move(o, p, { yaw: 0 }); }
  swabStack(n) { // unused swabs, on the count mat
    for (let i = 0; i < n; i++) this.add('swab', V(-.56, MAYO_Y - .018 + i * .0112, -.67), { area: 'clean', yaw: (i % 3 - 1) * .05 });
  }
  layCount(total, used, sharps) { // swabs in fives, plus the sharps pad
    this.wake();
    for (const o of this.items.filter(o => ['clean', 'mat', 'sharp'].includes(o.userData.area))) this.scene.remove(o);
    this.items = this.items.filter(o => !['clean', 'mat', 'sharp'].includes(o.userData.area));
    for (let i = 0; i < total; i++) {
      const c = Math.floor(i / 5), k = i % 5, o = this.add('swab', V(-.585 + c * .085, MAYO_Y - .018, -.78 + k * .055), { area: 'mat', yaw: ((i * 7) % 5 - 2) * .05 }); o.scale.set(.72, 1, .56);
      if (i < used) o.traverse(q => { if (q.isMesh && q.material === MAT.gauze) q.material = MAT.stained; });
    }
    this.sharps(sharps);
  }
  sharps({ blade, needle }) {
    const g = new THREE.Group(); g.position.set(-.155, MAYO_Y - .019, -.69); g.userData = { area: 'sharp', home: null };
    const mesh = (geo, mat, x, y, z) => { const o = new THREE.Mesh(geo, mat); o.position.set(x, y, z); o.castShadow = o.receiveShadow = true; g.add(o); return o; };
    mesh(new THREE.BoxGeometry(.105, .008, .15), new THREE.MeshStandardMaterial({ color: 0xc7472f, roughness: .7 }), 0, .004, 0);
    for (let i = 0; i < blade; i++) mesh(new THREE.BoxGeometry(.008, .0012, .042), MAT.mirror, -.03 + i * .02, .0092, -.035);
    for (let i = 0; i < needle; i++) mesh(new THREE.TorusGeometry(.0125, .0009, 8, 26, Math.PI).rotateX(-Math.PI / 2), MAT.mirror, -.028 + i * .029, .0092, .045);
    this.scene.add(g); this.items.push(g);
  }
  of(id, areas) { return this.items.filter(o => o.userData.id === id && (!areas || areas.includes(o.userData.area))); }

  highlight(objs) {
    this.wake();
    for (const g of this.glows) this.scene.remove(g); this.glows = [];
    for (const o of objs) {
      const s = o.userData.size ?? { x: .1, z: .15 }, g = new THREE.Mesh(new THREE.PlaneGeometry(Math.max(s.x * 2.1, .1), Math.max(s.z * 1.5, .1)).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: this.glowMap, transparent: true, depthWrite: false, toneMapped: false }));
      g.position.copy(o.position); g.position.y += .0025; g.renderOrder = 1; this.scene.add(g); this.glows.push(g);
    }
  }

  // ---------- movement ----------
  tween(ms, step) { return new Promise(res => { const t = { t: 0, ms, step, res }; this.tweens.add(t); if (!ms) this.advance(0); }); }
  move(o, to, { yaw = null, ms = 420, lift = .12, quat = null } = {}) {
    const from = o.position.clone(), q0 = o.quaternion.clone(), q1 = quat ?? new THREE.Quaternion().setFromEuler(new THREE.Euler(0, yaw ?? 0, 0)), s0 = o.scale.x;
    o.userData.moving = true;
    return this.tween(ms, k => { o.position.lerpVectors(from, typeof to === 'function' ? to() : to, k); o.position.y += Math.sin(k * Math.PI) * lift; o.quaternion.slerpQuaternions(q0, q1, k); o.scale.setScalar(s0 + (1 - s0) * k); if (k === 1) o.userData.moving = false; });
  }
  hold(o, handleFirst) { this.held = { o, flip: handleFirst ? 1 : 0, shown: handleFirst ? 1 : 0, k: 0, from: o.position.clone(), q: o.quaternion.clone() }; this.highlight([]); }
  turnHeld() { if (this.held) this.held.flip = 1 - this.held.flip; }
  release() { const o = this.held?.o; this.held = null; return o; }
  home(o, ms) { const h = o.userData.home; return this.move(o, h.pos, { yaw: h.yaw, ms }); }
  placeHeld(dt) {
    const h = this.held; if (!h) return;
    h.k = Math.min(1, h.k + dt * 3.4); h.shown += (h.flip - h.shown) * Math.min(1, dt * 11);
    const c = this.camera, len = Math.max(h.o.userData.size.z, h.o.userData.size.x, .1), land = c.aspect > 1;
    const want = land ? .46 : .36, d = len / (2 * Math.tan(c.fov * Math.PI / 360) * want);
    const p = V(0, (land ? -.1 : -.13) * 2 * d * Math.tan(c.fov * Math.PI / 360), -Math.max(d, .22)).applyMatrix4(c.matrixWorld);
    // Lie in the screen plane: long axis tilted off vertical, seen slightly from above.
    const q = c.quaternion.clone().multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(Math.PI / 2 - .28, 0, 0))).multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(0, -.55 + h.shown * Math.PI, 0)));
    const e = ease(h.k); h.o.position.lerpVectors(h.from, p, e); h.o.quaternion.slerpQuaternions(h.q, q, e);
  }

  // ---------- camera ----------
  look(view) { this.view = view; this.pan.set(0, 0, 0); this.zoom = 1; }
  lookAtItems(objs, extra = .16) { const b = new THREE.Box3(); for (const o of objs) b.expandByObject(o); const c = b.getCenter(V(0, 0, 0)), s = b.getSize(V(0, 0, 0)); this.look({ t: c, w: Math.max(s.x + extra, .42), h: Math.max(s.z + extra, .3), p: 1.12 }); }
  frame() {
    if (typeof this.view === 'object') return this.view;
    const a = this.camera.aspect, land = a > 1.05;
    const F = { // centre of attention, width and depth that must fit, pitch
      table: { t: V(0, 1.0, land ? -.66 : -.62), w: land ? 1.5 : 1.62, h: land ? 2.2 : 1.9, p: land ? .7 : .8 },
      tray: { t: V(0, .95, .02), w: 1.36, h: .9, p: 1.08 },
      title: { t: V(0, 1.12, land ? -.75 : -.7), w: land ? 1.3 : 1.16, h: land ? 1.2 : 1.6, p: land ? .52 : .62 },
    }[this.view];
    return F;
  }
  goal() {
    const f = this.frame(), v = this.camera.fov * Math.PI / 360, hv = Math.atan(Math.tan(v) * this.camera.aspect), side = this.camera.aspect > 1, open = !!this.sheetOpen?.(), pad = { ...(this.inset ?? { top: .1, bottom: .22 }) }; const shiftX = open && side ? .21 : side && this.canvas.clientHeight < 520 ? .13 : 0; if (open && !side) pad.bottom = Math.max(pad.bottom, .4);
    const usable = 1 - pad.top - pad.bottom;
    const dist = Math.max(f.w / 2 / Math.tan(hv) / (1 - 2 * shiftX), f.h * Math.sin(f.p) / 2 / Math.tan(v) / usable) / this.zoom + .12;
    const target = f.t.clone().add(this.pan); return { target, dist, pitch: f.p, shift: (pad.bottom - pad.top) / 2, shiftX };
  }
  snap() { const g = this.goal(); this.cam.target.copy(g.target); this.cam.dist = g.dist; this.cam.pitch = g.pitch; this.cam.shift = g.shift; this.cam.shiftX = g.shiftX; this.applyCamera(); }
  applyCamera() {
    const c = this.cam, h = 2 * c.dist * Math.tan(this.camera.fov * Math.PI / 360);
    this.camera.position.set(c.target.x, c.target.y + Math.sin(c.pitch) * c.dist, c.target.z + Math.cos(c.pitch) * c.dist);
    this.camera.lookAt(c.target); this.camera.translateY(-(c.shift ?? 0) * h); this.camera.translateX((c.shiftX ?? 0) * h * this.camera.aspect); this.camera.updateMatrixWorld();
  }
  resize() {
    const w = this.canvas.clientWidth || innerWidth, h = this.canvas.clientHeight || innerHeight; this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2, Math.sqrt(LEVELS[this.level].pixels / (w * h)))); this.renderer.setSize(w, h, false); this.wake();
    this.camera.aspect = w / h; this.camera.fov = w > h ? 36 : 44; this.camera.updateProjectionMatrix(); this.snap();
  }

  // ---------- picking ----------
  bindPointer() {
    const el = this.canvas, pts = new Map(); let moved = 0, start = null, pinch = 0;
    el.addEventListener('pointerdown', e => { el.setPointerCapture?.(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); if (pts.size === 1) { moved = 0; start = [e.clientX, e.clientY]; } });
    el.addEventListener('pointermove', e => {
      if (!pts.has(e.pointerId)) { if (e.pointerType === 'mouse') { const o = this.pickAt(e.clientX, e.clientY); el.style.cursor = o ? 'pointer' : ''; } return; }
      const p = pts.get(e.pointerId), dx = e.clientX - p[0], dy = e.clientY - p[1]; pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pts.size === 2) { const [a, b] = [...pts.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) this.setZoom(this.zoom * d / pinch); pinch = d; moved = 99; return; }
      moved = Math.max(moved, Math.hypot(e.clientX - start[0], e.clientY - start[1]));
      if (moved > 9) { const s = 2 * this.cam.dist * Math.tan(this.camera.fov * Math.PI / 360) / el.clientHeight; this.panBy(-dx * s, -dy * s * 1.3); }
    });
    const up = e => { if (!pts.delete(e.pointerId)) return; pinch = 0; if (moved <= 9 && e.type === 'pointerup' && !pts.size) { const o = this.pickAt(e.clientX, e.clientY); if (o) this.onPick?.(o); } };
    el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
    el.addEventListener('wheel', e => { e.preventDefault(); this.setZoom(this.zoom * Math.exp(-e.deltaY * .0012)); }, { passive: false });
  }
  setZoom(z) { this.zoom = Math.min(3, Math.max(1, z)); this.panBy(0, 0); }
  panBy(x, z) { const m = (1 - 1 / this.zoom) * .7; this.pan.x = THREE.MathUtils.clamp(this.pan.x + x, -m, m); this.pan.z = THREE.MathUtils.clamp(this.pan.z + z, -m, m); }
  screen(p) { const q = p.clone().project(this.camera), b = this.canvas.getBoundingClientRect(); return [b.left + (q.x + 1) / 2 * b.width, b.top + (1 - q.y) / 2 * b.height]; }
  pickAt(x, y) { // nearest instrument to the finger, measured to its long axis on screen
    if (!this.pickable) return null;
    let best = null, bd = 30;
    for (const o of this.items) {
      if (!o.userData.id || o.userData.moving || o === this.held?.o || !this.pickable(o)) continue;
      const s = o.userData.size, a = this.screen(V(0, s.y / 2, s.z / 2 * .92).applyQuaternion(o.quaternion).add(o.position)), b = this.screen(V(0, s.y / 2, -s.z / 2 * .92).applyQuaternion(o.quaternion).add(o.position)), c = this.screen(V(s.x / 2, s.y / 2, 0).applyQuaternion(o.quaternion).add(o.position)), m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const L = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2, t = L ? Math.max(0, Math.min(1, ((x - a[0]) * (b[0] - a[0]) + (y - a[1]) * (b[1] - a[1])) / L)) : 0;
      const d = Math.max(0, Math.hypot(x - a[0] - t * (b[0] - a[0]), y - a[1] - t * (b[1] - a[1])) - Math.hypot(c[0] - m[0], c[1] - m[1]) * .6);
      if (d < bd) { bd = d; best = o; }
    }
    return best;
  }

  // ---------- loop ----------
  advance(dt) {
    this.time += dt;
    for (const t of [...this.tweens]) { t.t += dt * 1000; const k = t.ms ? Math.min(1, t.t / t.ms) : 1; t.step(ease(k)); if (k === 1) { this.tweens.delete(t); t.res(); } }
    const g = this.goal(), k = Math.min(1, dt * 5); this.cam.target.lerp(g.target, k); this.cam.dist += (g.dist - this.cam.dist) * k; this.cam.pitch += (g.pitch - this.cam.pitch) * k; this.cam.shift += (g.shift - this.cam.shift) * k; this.cam.shiftX += (g.shiftX - this.cam.shiftX) * k;
    this.applyCamera(); this.placeHeld(dt); const reaching = this.theatre.update(this.time, dt), h = this.held;
    const panning = Math.abs(g.dist - this.cam.dist) + g.target.distanceTo(this.cam.target) + Math.abs(g.pitch - this.cam.pitch) + Math.abs(g.shift - this.cam.shift) + Math.abs(g.shiftX - this.cam.shiftX) > .002;
    if (this.tweens.size || reaching || (h && (panning || h.k < 1 || Math.abs(h.flip - h.shown) > .01))) this.wake();
    this.moving = panning || this.time < this.shadowUntil;
    for (const q of this.glows) q.material.opacity = .7 + Math.sin(this.time * 4) * .3;
    this.tick?.(dt);
  }
  wake() { this.shadowUntil = this.time + .4; } // something other than the camera moves: shadows are drawn again for a moment
  render() { this.renderer.shadowMap.needsUpdate = this.time <= this.shadowUntil; this.renderer.render(this.scene, this.camera); }
  setLevel(n) { this.level = n; if (LEVELS[n].simple) this.theatre.simplify(); this.resize(); }
  frameCost() { // milliseconds to draw one frame; reading a pixel back waits until it is really drawn
    const gl = this.renderer.getContext(), draw = () => { this.render(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); };
    draw(); const t = performance.now(); draw(); draw(); return (performance.now() - t) / 2; // the first one also prepares the shaders
  }
  run() {
    const last = LEVELS.length - 1; if (this.software) this.setLevel(last);
    while (this.level < last && this.frameCost() > 10) this.setLevel(this.level + 1);
    let then = performance.now(), drawn = 0, gaps = [];
    const f = (now) => {
      if (this.stopped) return; requestAnimationFrame(f);
      if (document.hidden || this.covered) { then = now; gaps = []; return; }
      const gap = now - then; then = now; this.advance(Math.min(.25, gap / 1000));
      if (!this.moving && now - drawn < 1000 / LEVELS[this.level].idle - 4) return; // little happens while the player thinks
      drawn = now; this.render();
      if (!this.moving) { gaps = []; return; }
      if (gaps.push(gap) < 24) return;
      // Some phones hold every page to 30 a second to save power, so a slow beat alone is not proof of slow drawing.
      const usual = gaps.sort((a, b) => a - b)[12]; gaps = []; if (this.level < last && (usual > 40 || (usual > 22 && this.frameCost() > 7))) { this.setLevel(this.level + 1); this.render(); }
    };
    requestAnimationFrame(f);
  }
}
