// Stand-in 3D instruments, built in code. Real scale (metres), handle toward +z, tip toward -z,
// lying flat on y = 0. A catalogue entry with "model_file" uses that .glb instead (see README).
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const V = (x, y, z) => new THREE.Vector3(x, y, z);

// ---------- textures ----------
function canvasTexture(size, draw, repeat = 1) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  draw(c.getContext('2d'), size);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(repeat, repeat);
  return t;
}
const brushed = canvasTexture(128, (g, s) => {
  g.fillStyle = '#888'; g.fillRect(0, 0, s, s);
  for (let i = 0; i < 900; i++) {
    const v = 105 + Math.random() * 60 | 0;
    g.fillStyle = `rgba(${v},${v},${v},.35)`;
    g.fillRect(Math.random() * s, Math.random() * s, 1, 6 + Math.random() * 30);
  }
}, 3);
const diamonds = canvasTexture(64, (g, s) => { // knurled grip
  g.fillStyle = '#444'; g.fillRect(0, 0, s, s); g.fillStyle = '#fff';
  g.beginPath(); g.moveTo(s / 2, 4); g.lineTo(s - 4, s / 2); g.lineTo(s / 2, s - 4); g.lineTo(4, s / 2); g.fill();
});
diamonds.repeat.set(36, 130);
export const weave = canvasTexture(64, (g, s) => {
  for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
    const v = 128 + ((x + y) % 4 < 2 ? 22 : -22) + (Math.random() - .5) * 40 | 0;
    g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(x, y, 1, 1);
  }
}, 1);

const std = (o) => new THREE.MeshStandardMaterial(o);
export const MAT = {
  steel: std({ color: 0xc9cdd0, metalness: 1, roughness: .3, roughnessMap: brushed }),
  satin: std({ color: 0xb4b8bb, metalness: 1, roughness: .55, roughnessMap: brushed }),
  mirror: std({ color: 0xe2e5e8, metalness: 1, roughness: .07 }),
  titanium: std({ color: 0x8f8d8c, metalness: 1, roughness: .5 }),
  gold: std({ color: 0xd9a93f, metalness: 1, roughness: .25 }),
  knurl: std({ color: 0xa9a8a4, metalness: 1, roughness: .45, bumpMap: diamonds, bumpScale: 2 }),
  dark: std({ color: 0x1b1f22, metalness: .3, roughness: .7 }),
  slot: std({ color: 0x07090a, metalness: 0, roughness: 1 }),
  phenolic: std({ color: 0x2d2320, metalness: 0, roughness: .45 }),
  silicone: std({ color: 0x33454d, metalness: 0, roughness: .6 }),
  housing: std({ color: 0xd9dcd8, metalness: 0, roughness: .38 }),
  battery: std({ color: 0x3a4146, metalness: 0, roughness: .5 }),
  bluePlastic: std({ color: 0x1f63b5, metalness: 0, roughness: .35 }),
  yellow: std({ color: 0xe0b12c, metalness: 0, roughness: .4 }),
  white: std({ color: 0xf1f0ea, metalness: 0, roughness: .34 }),
  trialPlastic: std({ color: 0x2f9a78, metalness: 0, roughness: .4 }),
  clear: new THREE.MeshPhysicalMaterial({ color: 0xcfe6ea, metalness: 0, roughness: .12, transparent: true, opacity: .5 }),
  gauze: std({ color: 0xf3f2ec, roughness: 1, bumpMap: weave, bumpScale: 1.4 }),
  stained: std({ color: 0xc9857c, roughness: 1, bumpMap: weave, bumpScale: 1.4 }),
  xray: std({ color: 0x2b64a8, roughness: 1 }),
};

// ---------- shape helpers ----------
// A tube with an elliptical, changing cross-section. Points: [x, y, z, halfWidth, halfHeight].
function sweep(pts, { segs = 28, sides = 12, up = V(0, 1, 0), square = 0, caps = true } = {}) {
  const curve = new THREE.CatmullRomCurve3(pts.map(p => V(p[0], p[1], p[2])), false, 'centripetal');
  const n = pts.length - 1, pos = [], uv = [], idx = [];
  for (let i = 0; i <= segs; i++) {
    const t = i / segs, c = curve.getPoint(t), tan = curve.getTangent(t);
    const k = Math.min(n - 1, Math.floor(t * n)), f = t * n - k;
    const w = pts[k][3] * (1 - f) + pts[k + 1][3] * f, h = pts[k][4] * (1 - f) + pts[k + 1][4] * f;
    const side = V(0, 0, 0).crossVectors(up, tan).normalize(), nor = V(0, 0, 0).crossVectors(tan, side);
    for (let j = 0; j <= sides; j++) {
      const a = j / sides * Math.PI * 2, e = square ? 1 - square * .75 : 1;
      const ca = Math.sign(Math.cos(a)) * Math.abs(Math.cos(a)) ** e, sa = Math.sign(Math.sin(a)) * Math.abs(Math.sin(a)) ** e;
      const p = c.clone().addScaledVector(side, ca * w).addScaledVector(nor, sa * h);
      pos.push(p.x, p.y, p.z); uv.push(j / sides, t * 4);
    }
  }
  const r = sides + 1;
  for (let i = 0; i < segs; i++) for (let j = 0; j < sides; j++) {
    const a = i * r + j; idx.push(a, a + 1, a + r, a + 1, a + r + 1, a + r);
  }
  if (caps) for (const i of [0, segs]) {
    const c = curve.getPoint(i / segs), b = pos.length / 3;
    pos.push(c.x, c.y, c.z); uv.push(.5, .5);
    for (let j = 0; j < sides; j++) { const a = i * r + j; i ? idx.push(a, a + 1, b) : idx.push(a + 1, a, b); }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx); g.computeVertexNormals();
  return g;
}
const tube = (pts, r, o) => sweep(pts.map(p => [...p, r, r]), o);
// Turned part along z: [[z, radius], …]
const lathe = (pr, seg = 24) => new THREE.LatheGeometry(pr.map(([z, r]) => new THREE.Vector2(Math.max(r, 1e-5), z)), seg).rotateX(Math.PI / 2);
const box = (x, y, z, w, h, d, r = .0012) => new RoundedBoxGeometry(w, h, d, 3, Math.min(r, w / 2.1, h / 2.1, d / 2.1)).translate(x, y, z);
const rod = (x, y, z, r, len, axis = 'y') => {
  const g = new THREE.CylinderGeometry(r, r, len, 20);
  if (axis === 'x') g.rotateZ(Math.PI / 2); if (axis === 'z') g.rotateX(Math.PI / 2);
  return g.translate(x, y, z);
};
// Flat outline in x (across) and z (along), thickness in y.
function plate(points, thick, { holes = [], bevel = .0006, curve = false, y = 0 } = {}) {
  const s = new THREE.Shape();
  if (curve) { s.moveTo(...points[0]); s.splineThru(points.slice(1).concat([points[0]]).map(p => new THREE.Vector2(...p))); }
  else points.forEach((p, i) => i ? s.lineTo(...p) : s.moveTo(...p));
  for (const [x, z, r] of holes) { const h = new THREE.Path(); h.absarc(x, z, r, 0, Math.PI * 2); s.holes.push(h); }
  const g = new THREE.ExtrudeGeometry(s, { depth: thick, bevelEnabled: bevel > 0, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 2, curveSegments: 20 });
  return g.rotateX(Math.PI / 2).translate(0, y + thick / 2, 0);
}
function bow(w, h, r) { // finger ring
  const g = new THREE.TorusGeometry(1, r / ((w + h) / 2), 10, 30); g.rotateX(Math.PI / 2); g.scale(w, (w + h) / 2, h); return g;
}

// ---------- instruments: each returns [[material, geometry], …] ----------
function ringed(L, { jaw = .045, curve = 0, open = .0035, jw = .0032, tooth = false, blade = false, grooves = 0, gold = false, ratchet = true }) {
  const out = [], back = L / 2, front = -L / 2, lock = front + jaw;
  for (const s of [1, -1]) {
    const rz = back - .013, y = s * .0011;
    out.push([gold ? MAT.gold : MAT.steel, bow(.0095, .0125, .0021).translate(s * .0175, y, rz)]);
    out.push([MAT.steel, sweep([[s * .0125, y, rz - .011, .0024, .002], [s * .0085, y, rz - .035, .0024, .0021], [s * .004, y, lock + .02, .0028, .0024], [s * .0008, y, lock, .0042, .0026], [-s * .0016, y * .5, lock - .008, .0042, .0026]], { square: .3 })]);
    const e = -s * open;
    if (blade) out.push([MAT.steel, sweep([[-s * .0014, y, lock - .004, .0052, .0018], [e * .8 - s * .0012, y, lock - jaw * .5, .0052, .0015], [e * 1.6, y, front + .004, .0034, .001], [e * 1.7, y, front, .0015, .0008]], { square: .7 })]);
    else out.push([MAT.steel, sweep([[-s * .0012, y * .4, lock - .006, .0042, .0028], [e * .6 - s * .0014 + curve * .15, 0, lock - jaw * .45, jw, .0028], [e - s * .0012 + curve * .55, 0, front + jaw * .22, jw * .8, .0024], [e * 1.1 - s * .0008 + curve, 0, front, jw * .5, .0016]], { square: .35 })]);
    for (let i = 0; i < grooves; i++) {
      const f = i / grooves, z = lock - jaw * .35 - f * jaw * .6;
      out.push([MAT.dark, box(e * (.6 + f * .5) - s * .0002 + curve * f * f * .95, 0, z, .0012, .0036, .00045, .0001)]);
    }
    if (ratchet) { out.push([MAT.steel, box(s * .0045, y * 1.2, rz - .021, .011, .0022, .0045, .0006)]); for (let i = 0; i < 3; i++) out.push([MAT.dark, box(s * (.001 + i * .0017), y * 1.2 + .0012, rz - .021, .0005, .0006, .004, .0001)]); }
  }
  if (tooth) for (const s of [1, -1]) out.push([MAT.steel, new THREE.ConeGeometry(.0012, .004, 8).rotateZ(s * Math.PI / 2).translate(s * .0012, 0, front + .0012)]);
  out.push([MAT.satin, rod(0, 0, lock, .0021, .0066)]);
  return out;
}
const knob = (L, shaftFrom) => lathe([[shaftFrom, .004], [shaftFrom + .006, .0085], [L / 2 - .05, .0098], [L / 2 - .02, .0112], [L / 2 - .006, .0105], [L / 2, .004], [L / 2, 0]]);

const kidney = (w, d, notch) => { // tibial outline: rounded, with a notch at the back (+z)
  const p = []; for (let i = 0; i < 36; i++) { const a = i / 36 * Math.PI * 2; const x = Math.cos(a) * w / 2, z = Math.sin(a) * d / 2; const n = Math.exp(-((x / (w * .13)) ** 2)) * (z > 0 ? notch : 0); p.push([x, z - n]); } return p;
};
function femoral(material, trial) {
  const out = [], R = .027;
  for (const s of [1, -1]) {
    const arc = []; for (let i = 0; i <= 14; i++) { const a = -Math.PI * .62 + i / 14 * Math.PI * 1.2; const r = R * (a > .3 ? .86 : 1); arc.push([s * (.0205 - (i < 4 ? (4 - i) * .0022 : 0)), Math.cos(a) * r, Math.sin(a) * r * 1.05, .0118, .0044]); }
    out.push([material, sweep(arc, { segs: 40, sides: 14, up: V(1, 0, 0) }).scale(1, 1, 1)]);
  }
  // rebuild condyles with width across x
  out.length = 0;
  for (const s of [1, -1]) {
    const arc = []; for (let i = 0; i <= 14; i++) { const a = -Math.PI * .62 + i / 14 * Math.PI * 1.2; const r = R * (a > .3 ? .86 : 1); arc.push([s * (.0205 - (i < 5 ? (5 - i) * .0019 : 0)), Math.cos(a) * r, Math.sin(a) * r * 1.05, .0044, .0122]); }
    out.push([material, sweep(arc, { segs: 40, sides: 14, up: V(1, 0, 0), square: .15 })]);
  }
  out.push([material, sweep([[-.012, -.006, -.0265, .004, .012], [0, -.006, -.0245, .003, .012], [.012, -.006, -.0265, .004, .012]], { up: V(0, 1, 0), square: .3 })]);
  out.push([material, box(0, .021, -.012, .02, .004, .014, .0015)]);
  if (trial) for (const s of [1, -1]) for (const a of [-.55, .35]) out.push([MAT.slot, rod(s * .0205, Math.cos(a) * (R + .0042), Math.sin(a) * (R + .0042) * 1.05, .0034, .0008).translate(0, 0, 0)]);
  else for (const s of [1, -1]) out.push([MAT.titanium, rod(s * .0205, .012, 0, .003, .018)]);
  return out;
}
function pistol({ body, bodyMat, grip, L }) {
  return [[bodyMat, body], [bodyMat, sweep([[0, 0, L * .2, .017, .015], [.03, 0, L * .27, .015, .014], [.072, 0, L * .31, .016, .015]], { square: .45, up: V(0, 1, 0) })], ...grip];
}

export const BUILD = {
  scalpel: L => [
    [MAT.steel, plate([[-.0032, L / 2], [.0032, L / 2], [.0042, L / 2 - .03], [.0032, L / 2 - .07], [.0026, -L / 2 + .042], [-.0026, -L / 2 + .042], [-.0032, L / 2 - .07], [-.0042, L / 2 - .03]], .0026)],
    ...[0, 1, 2, 3, 4].map(i => [MAT.dark, box(0, .0018, L / 2 - .045 - i * .004, .0055, .0004, .0009, .0001)]),
    [MAT.mirror, plate([[-.0026, -L / 2 + .046], [.0024, -L / 2 + .046], [.0034, -L / 2 + .03], [.0036, -L / 2 + .012], [.001, -L / 2 + .002], [-.0024, -L / 2], [-.0028, -L / 2 + .01]], .0005, { bevel: .0002 })],
  ],
  thumb: L => { const o = []; for (const s of [1, -1]) { o.push([MAT.steel, sweep([[s * .0006, 0, L / 2, .0013, .0045], [s * .0035, 0, L / 2 - .03, .0011, .0052], [s * .0075, 0, 0, .0012, .005], [s * .0042, 0, -L / 2 + .02, .0012, .0026], [s * .0014, 0, -L / 2, .001, .0014]], { square: .6 })]); for (let i = 0; i < 9; i++) o.push([MAT.dark, box(s * .0086, 0, .018 - i * .0036, .0006, .0075, .0008, .0001)]); } o.push([MAT.steel, new THREE.ConeGeometry(.0008, .0026, 6).rotateZ(Math.PI / 2).translate(0, 0, -L / 2 + .0006)]); return o; },
  scissors: L => ringed(L, { jaw: .062, blade: true, open: .003, ratchet: false }),
  needleholder: L => ringed(L, { jaw: .03, open: .0012, jw: .0036, grooves: 6, gold: true }).concat([[MAT.mirror, new THREE.TorusGeometry(.011, .0005, 6, 24, Math.PI).rotateX(Math.PI / 2).translate(-.011, 0, -L / 2 + .004)]]),
  artery: L => ringed(L, { jaw: .05, open: .0026, curve: .011, grooves: 12 }),
  kocher: L => ringed(L, { jaw: .058, open: .0026, grooves: 14, tooth: true, jw: .0034 }),
  curette: L => [[MAT.satin, knob(L, L / 2 - .11)], [MAT.steel, sweep([[0, 0, L / 2 - .1, .003, .003], [0, 0, -L / 2 + .03, .0024, .0024], [0, .003, -L / 2 + .01, .002, .002]])], [MAT.steel, new THREE.SphereGeometry(.0062, 20, 12, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2).scale(.85, .7, 1.3).translate(0, .0045, -L / 2 + .006)], [MAT.dark, new THREE.CircleGeometry(.0052, 20).rotateX(-Math.PI / 2).scale(.85, 1, 1.3).translate(0, .0038, -L / 2 + .006)]],
  elevator: L => [[MAT.phenolic, knob(L, L / 2 - .1)], [MAT.steel, sweep([[0, 0, L / 2 - .09, .0035, .0035], [0, 0, -L / 2 + .045, .0032, .0028], [0, .001, -L / 2 + .02, .0075, .0016], [0, .005, -L / 2 + .004, .0085, .001], [0, .0065, -L / 2, .004, .0006]])]],
  osteotome: L => [[MAT.satin, knob(L, L / 2 - .095)], [MAT.steel, sweep([[0, 0, L / 2 - .09, .0045, .004], [0, 0, 0, .0055, .003], [0, 0, -L / 2 + .05, .0092, .0018], [0, 0, -L / 2, .0095, .0003]], { square: .85 })]],
  langenbeck: L => [[MAT.steel, tube([[0, 0, L / 2 - .052], [.013, 0, L / 2 - .04], [.0145, 0, L / 2 - .014], [0, 0, L / 2], [-.0145, 0, L / 2 - .014], [-.013, 0, L / 2 - .04], [0, 0, L / 2 - .052]], .0026, { segs: 48 })], [MAT.steel, sweep([[0, 0, L / 2 - .05, .0042, .0026], [0, 0, 0, .0038, .0024], [0, 0, -L / 2 + .012, .0065, .002], [.004, 0, -L / 2 + .002, .008, .0015]], { square: .6 })], [MAT.steel, plate([[-.002, -L / 2 + .003], [-.002, -L / 2 - .0005], [.04, -L / 2 + .001], [.045, -L / 2 + .007], [.0425, -L / 2 + .009], [.038, -L / 2 + .0042]], .014, { bevel: .0008 })]],
  hohmann: L => [[MAT.steel, sweep([[0, 0, L / 2, .010, .0022], [0, 0, L / 2 - .05, .0085, .0024], [0, 0, 0, .0062, .0026], [0, 0, -L / 2 + .085, .0095, .002], [0, .004, -L / 2 + .045, .0125, .0016], [0, .012, -L / 2 + .016, .0085, .0014], [0, .010, -L / 2, .0012, .001]], { square: .5, segs: 44 })], [MAT.slot, rod(0, .0002, L / 2 - .012, .0045, .0052)]],
  suction: L => [[MAT.clear, sweep([[0, 0, L / 2 - .07, .006, .006], [0, 0, 0, .0052, .0052], [.004, 0, -L / 2 + .06, .0046, .0046], [.022, 0, -L / 2 + .012, .0042, .0042], [.027, 0, -L / 2, .0058, .0058]])], [MAT.clear, lathe([[L / 2 - .08, .006], [L / 2 - .07, .0095], [L / 2 - .02, .0095], [L / 2, .006]])], [MAT.housing, tube([[0, 0, L / 2 - .004], [.002, -.002, L / 2 + .012], [.012, -.003, L / 2 + .022]], .0058)]],
  diathermy: L => [[MAT.bluePlastic, sweep([[0, 0, L / 2, .0045, .0045], [0, 0, L / 2 - .05, .0058, .0056], [0, 0, -L / 2 + .06, .006, .0056], [0, 0, -L / 2 + .032, .0034, .0034]], { square: .2 })], [MAT.yellow, box(0, .0058, -.012, .0052, .0024, .0095)], [MAT.white, box(0, .0058, .003, .0052, .0024, .0095)], [MAT.steel, box(0, 0, -L / 2 + .015, .0024, .0007, .034, .0003)], [MAT.dark, tube([[0, 0, L / 2 - .002], [.004, -.002, L / 2 + .016], [.016, -.003, L / 2 + .024], [.024, -.003, L / 2 + .012]], .0016)]],
  mallet: L => [[MAT.steel, lathe([[-.036, 0], [-.036, .0145], [-.033, .017], [.033, .017], [.036, .0145], [.036, 0]], 32).rotateY(Math.PI / 2).translate(0, 0, -L / 2 + .02)], [MAT.steel, rod(0, 0, -.02, .0048, L * .55, 'z')], [MAT.silicone, lathe([[-.005, .007], [0, .0105], [.03, .0095], [L / 2 - .015, .012], [L / 2 - .002, .010], [L / 2, 0]])]],
  nibbler: L => { const o = []; for (const s of [1, -1]) o.push([MAT.satin, sweep([[s * .024, 0, L / 2, .0035, .005], [s * .025, 0, L / 2 - .05, .0035, .0055], [s * .013, 0, 0, .004, .0055], [s * .003, 0, -.035, .006, .0055], [-s * .006, 0, -.055, .0045, .005]], { square: .5 })], [MAT.steel, sweep([[s * .005, 0, -.045, .0055, .005], [s * .0085, 0, -.07, .005, .005], [s * .0042, 0, -L / 2 + .012, .0036, .0042], [s * .0018, 0, -L / 2, .0018, .003]], { square: .3 })], [MAT.steel, sweep([[s * .010, 0, -.005, .0008, .003], [s * .004, 0, .03, .0007, .003], [s * .001, 0, .055, .0006, .003]])]); for (const z of [-.036, -.058]) o.push([MAT.steel, rod(0, 0, z, .0036, .0125)]); return o; },
  impactor: L => [[MAT.silicone, lathe([[0, .008], [.004, .0125], [.05, .0115], [L / 2 - .016, .0135], [L / 2 - .012, .0135]])], [MAT.steel, lathe([[L / 2 - .012, .0155], [L / 2, .0155], [L / 2, 0]])], [MAT.steel, rod(0, 0, -.03, .0058, .07, 'z')], [MAT.white, lathe([[-L / 2, 0], [-L / 2, .015], [-L / 2 + .012, .018], [-L / 2 + .036, .016], [-L / 2 + .046, .008], [-L / 2 + .046, 0]])]],
  imrod: L => [[MAT.silicone, sweep([[-.042, 0, L / 2 - .012, .0075, .0085], [-.02, 0, L / 2 - .012, .0105, .0105], [.02, 0, L / 2 - .012, .0105, .0105], [.042, 0, L / 2 - .012, .0075, .0085]], { up: V(0, 1, 0) })], [MAT.steel, lathe([[-L / 2, 0], [-L / 2 + .012, .0042], [L / 2 - .06, .0042], [L / 2 - .055, .007], [L / 2 - .02, .007]])], ...[0, 1, 2, 3, 4, 5].map(i => [MAT.dark, box(0, .0042, -L / 2 + .03 + i * .018, .0052, .0005, .001, .0001)])],
  drill: L => pistol({ L, bodyMat: MAT.housing, body: lathe([[-.035, .012], [-.028, .019], [.05, .021], [.068, .018], [.072, 0]], 28).translate(0, 0, L * .02), grip: [[MAT.battery, box(.083, 0, .066, .03, .036, .052, .005)], [MAT.dark, box(.028, 0, .018, .012, .009, .012, .003)], [MAT.steel, lathe([[-.062, .006], [-.055, .012], [-.036, .0135], [-.028, .0135]])], [MAT.steel, rod(0, 0, -.085, .0042, .06, 'z')], [MAT.steel, new THREE.ConeGeometry(.0042, .009, 14).rotateX(-Math.PI / 2).translate(0, 0, -.1195)], ...[0, 1, 2, 3].map(i => [MAT.dark, rod(0, 0, -.075 - i * .01, .0044, .0012, 'z')])] }),
  saw: L => { const teeth = []; for (let i = 0; i < 11; i++) teeth.push([-.0118 + i * .00236 + .00118, -.1225], [-.0118 + (i + 1) * .00236, -.119]); return pistol({ L, bodyMat: MAT.housing, body: lathe([[-.03, .014], [-.024, .019], [.05, .021], [.068, .018], [.072, 0]], 28).translate(0, 0, L * .02), grip: [[MAT.battery, box(.083, 0, .07, .03, .036, .052, .005)], [MAT.dark, box(.028, 0, .022, .012, .009, .012, .003)], [MAT.steel, box(0, 0, -.034, .026, .016, .024, .004)], [MAT.steel, plate([[-.008, -.03], [-.0118, -.07], [-.0118, -.119], ...teeth, [.0142, -.119], [.0118, -.07], [.008, -.03]], .0011, { bevel: .0001 })]] }); },
  lavage: L => pistol({ L, bodyMat: MAT.housing, body: lathe([[-.03, .01], [-.024, .016], [.05, .018], [.064, 0]]).translate(0, 0, .02), grip: [[MAT.bluePlastic, box(.028, 0, .022, .012, .009, .014, .003)], [MAT.clear, rod(0, 0, -.05, .0065, .09, 'z')], [MAT.clear, lathe([[-.11, .021], [-.092, .009], [-.088, .006]])], [MAT.clear, tube([[.074, 0, .068], [.1, 0, .078], [.106, -.004, .105], [.085, -.006, .12], [.05, -.006, .112]], .0042)]] }),
  distalblock: () => [[MAT.steel, plate([[-.036, .014], [.036, .014], [.04, .004], [.036, -.014], [-.036, -.014], [-.04, .004]], .017, { holes: [[-.03, .003, .0018], [-.022, .003, .0018], [.022, .003, .0018], [.03, .003, .0018]], bevel: .0014 })], [MAT.slot, box(0, .0098, -.0065, .058, .0006, .0021, .0002)], [MAT.steel, box(0, -.001, .026, .016, .011, .026, .002)], [MAT.dark, rod(0, .0046, .032, .004, .0006)]],
  fourinone: () => [[MAT.satin, box(0, 0, 0, .062, .02, .05, .003)], ...[[-.016, 0], [-.006, .38], [.007, -.38], [.017, 0]].map(([z, a]) => [MAT.slot, box(0, 0, 0, .05, .0006, .0019, .0002).rotateY(a * .14).translate(0, .0102, z)]), ...[1, -1].flatMap(s => [[MAT.steel, rod(s * .037, 0, 0, .0042, .018, 'x')], [MAT.steel, rod(s * .047, 0, 0, .0066, .006, 'x')], [MAT.slot, rod(s * .024, .0102, .021, .0018, .0006)]])],
  tibialjig: L => [[MAT.steel, rod(0, 0, .005, .0048, L * .8, 'z')], [MAT.satin, rod(0, 0, .04, .0075, .06, 'z')], [MAT.steel, sweep([[-.032, .004, -L / 2 + .022, .006, .009], [-.018, .001, -L / 2 + .01, .006, .009], [0, 0, -L / 2 + .007, .006, .009], [.018, .001, -L / 2 + .01, .006, .009], [.032, .004, -L / 2 + .022, .006, .009]], { square: .6, segs: 30 })], [MAT.slot, box(0, .0092, -L / 2 + .008, .036, .0006, .0018, .0002)], [MAT.steel, tube([[-.03, .012, L / 2 - .006], [-.033, .002, L / 2 - .02], [0, 0, L / 2 - .025], [.033, .002, L / 2 - .02], [.03, .012, L / 2 - .006]], .0036, { segs: 40 })], [MAT.dark, rod(0, 0, L / 2 - .045, .0105, .014, 'x')]],
  spacer: L => [[MAT.steel, plate(kidney(.06, .042, .005), .012, { curve: true, bevel: .001 }).translate(0, 0, -L / 2 + .022)], [MAT.steel, rod(0, 0, -.022, .0045, .07, 'z')], [MAT.silicone, sweep([[0, 0, 0, .009, .006], [0, 0, .04, .0105, .0072], [0, 0, L / 2, .009, .006]], { square: .4 })], [MAT.dark, box(0, .0068, -L / 2 + .02, .012, .0005, .006, .0002)]],
  femtrial: () => femoral(MAT.satin, true),
  femimplant: () => femoral(MAT.mirror, false),
  tibtrial: () => [[MAT.satin, plate(kidney(.072, .047, .008), .004, { curve: true, holes: [[-.019, -.004, .0042], [.019, -.004, .0042], [0, -.009, .007]] })], [MAT.satin, box(0, 0, -.03, .012, .004, .016, .0015)]],
  tibimplant: () => [[MAT.mirror, plate(kidney(.072, .047, .008), .0042, { curve: true, y: .018 })], [MAT.mirror, tube([[-.032, .0215, .004], [-.026, .0215, -.015], [0, .0215, -.0215], [.026, .0215, -.015], [.032, .0215, .004]], .0013, { segs: 40 })], [MAT.titanium, rod(0, -.004, -.004, .0072, .042)], [MAT.titanium, box(-.014, .006, .001, .024, .018, .0028, .001).rotateY(.35)], [MAT.titanium, box(.014, .006, .001, .024, .018, .0028, .001).rotateY(-.35)]],
  instrial: () => insert(MAT.trialPlastic, true),
  insimplant: () => insert(MAT.white, false),
  cementgun: L => [[MAT.white, lathe([[-.115, .003], [-.085, .0045], [-.075, .016], [.012, .016], [.014, 0]])], [MAT.steel, tube([[-.019, 0, -.07], [-.019, 0, .02], [0, 0, .03], [.019, 0, .02], [.019, 0, -.07]], .0024, { segs: 40 })], [MAT.steel, rod(0, 0, .07, .0036, .13, 'z')], [MAT.steel, box(0, 0, .034, .034, .018, .022, .004)], [MAT.steel, sweep([[.012, 0, .038, .006, .0065], [.045, 0, .052, .0055, .0065], [.085, 0, .06, .0055, .0065]], { square: .4 })], [MAT.steel, sweep([[.012, 0, .026, .004, .005], [.045, 0, .028, .0035, .005], [.08, 0, .036, .0035, .005]], { square: .4 })], [MAT.steel, tube([[0, 0, L / 2 - .012], [.012, 0, L / 2 - .002], [.026, 0, L / 2 - .006]], .0034)]],
  swab: () => [[MAT.gauze, softPad()], [MAT.xray, box(.018, .0062, 0, .0022, .0006, .078, .0002)]],
};
function insert(m, trial) {
  const o = [[m, plate(kidney(.07, .045, .008), .009, { curve: true, bevel: .0015 })]];
  for (const s of [1, -1]) o.push([m === MAT.white ? dishWhite : dishGreen, new THREE.CircleGeometry(.0125, 28).rotateX(-Math.PI / 2).scale(.95, 1, 1.25).translate(s * .0185, .00615, -.002)]);
  o.push([m, box(0, .007, -.003, .007, .006, .024, .0025)]);
  if (trial) o.push([MAT.slot, rod(0, .0101, -.003, .0016, .0004)]);
  return o;
}
const dishWhite = std({ color: 0xdedcd3, roughness: .28 }), dishGreen = std({ color: 0x258065, roughness: .35 });
function softPad() {
  const g = new RoundedBoxGeometry(.085, .011, .08, 5, .005), p = g.attributes.position;
  for (let i = 0; i < p.count; i++) if (p.getY(i) > 0) p.setY(i, p.getY(i) + .0016 * Math.sin(p.getX(i) * 90) * Math.cos(p.getZ(i) * 70));
  g.computeVertexNormals(); return g;
}

const templates = new Map();
const gltf = new GLTFLoader();

function finish(root) { // centre it, rest it on y = 0
  const b = new THREE.Box3().setFromObject(root), c = b.getCenter(V(0, 0, 0));
  root.position.set(-c.x, -b.min.y, -c.z);
  const g = new THREE.Group(); g.add(root);
  g.userData.size = b.getSize(V(0, 0, 0));
  g.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  return g;
}
function fromCode(item) {
  const byMat = new Map();
  for (const [m, g] of BUILD[item.model](item.expected_length_mm / 1000)) {
    const n = g.index ? g.toNonIndexed() : g;
    for (const k of Object.keys(n.attributes)) if (!['position', 'normal', 'uv'].includes(k)) n.deleteAttribute(k);
    if (!byMat.has(m)) byMat.set(m, []); byMat.get(m).push(n);
  }
  const root = new THREE.Group();
  for (const [m, gs] of byMat) root.add(new THREE.Mesh(mergeGeometries(gs), m));
  return root;
}
// Photographs and .glb files agree on shape only: materials with a name from MAT use the game's own, so all steel matches.
async function fromFile(url) {
  const root = (await gltf.loadAsync(url)).scene;
  root.traverse(o => { if (o.isMesh) o.material = MAT[o.material.name.split('.')[0]] ?? o.material; });
  return root;
}
export async function loadInstruments(catalogue) {
  await Promise.all(Object.values(catalogue.instruments).map(async (item) => {
    let root;
    if (item.model_file) try { root = await fromFile(item.model_file); } catch (e) { console.warn(`${item.model_file} did not load, using the stand-in`, e); }
    templates.set(item.instrument_id, finish(root ?? fromCode(item)));
  }));
}
export function makeInstrument(id) {
  const t = templates.get(id), g = t.clone(); g.userData = { ...t.userData, id }; return g;
}
export { sweep, tube, lathe, box, rod };
