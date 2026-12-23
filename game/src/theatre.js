// The operating theatre: room, lights, tables, patient, surgeon. Everything is built in code.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { MAT, weave, sweep, lathe } from './models.js';

const V = (x, y, z) => new THREE.Vector3(x, y, z);
export const TABLE_Y = .95, MAYO_Y = 1.03;
export const HAND = V(.06, 1.3, -1.17);           // where the surgeon's open palm waits
const WORK_R = V(.1, 1.2, -1.42), WORK_L = V(-.16, 1.2, -1.45);

const m = (color, roughness = .8, metalness = 0, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness, metalness, ...extra });
const cloth = (color, rep = 14) => { const t = weave.clone(); t.repeat.set(rep, rep); t.needsUpdate = true; return m(color, .95, 0, { bumpMap: t, bumpScale: .7, side: THREE.DoubleSide }); };
const DRAPE = cloth(0x1d4c5c, 26), DRAPE2 = cloth(0x276073, 22), GOWN = cloth(0x2f6583, 8), GLOVE = m(0xcfc3a4, .45), HOOD = cloth(0x4c8199, 6);

function add(scene, geo, mat, x = 0, y = 0, z = 0, shadow = true) {
  const o = new THREE.Mesh(geo, mat); o.position.set(x, y, z); o.castShadow = shadow; o.receiveShadow = true; scene.add(o); return o;
}

export function environment(renderer) { // softboxes that the steel reflects
  const s = new THREE.Scene(); s.background = new THREE.Color(0x3d4a4e);
  const panel = (w, h, x, y, z, i, c = 0xffffff) => { const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(i), side: THREE.DoubleSide })); p.position.set(x, y, z); p.lookAt(0, 0, 0); s.add(p); };
  for (const [x, z, w] of [[-1.6, -2.2, 1.1], [.3, -3, 1.3], [1.9, -1.2, .9], [-.6, .4, .7], [-3, .2, .8]]) panel(w, w, x, 4.4, z, 5.5, 0xfff4e4); panel(9, 9, 0, 6, 0, .75, 0xc9dadb); panel(1.2, 5, -5, 2, 1, 5, 0xdcecff); panel(1, 5, 5, 2.4, 0, 4); panel(5, 1, 0, 2, 6, 1.6, 0xcfe3e6); panel(6, 2, 0, 2.5, -6, 1.6, 0xa9c9cc);
  panel(12, 12, 0, -4, 0, .7, 0x8fa3a5); // the lit drape, seen in faces that point down or sideways
  const p = new THREE.PMREMGenerator(renderer), t = p.fromScene(s, .025).texture; p.dispose(); return t;
}

function drapedTable(scene, w, d, y, x, z, mat, skirt) {
  add(scene, new RoundedBoxGeometry(w, .03, d, 4, .012), mat, x, y - .015, z);
  const N = 240, pos = [], idx = [], uv = [], hw = w / 2 - .004, hd = d / 2 - .004, per = 2 * (w + d);
  const at = (t) => { t = (t % 1 + 1) % 1 * per; if (t < w) return [t - hw, hd, 0, 1]; t -= w; if (t < d) return [hw, hd - t, 1, 0]; t -= d; if (t < w) return [hw - t, -hd, 0, -1]; t -= w; return [-hw, t - hd, -1, 0]; };
  for (let r = 0; r <= 8; r++) for (let i = 0; i <= N; i++) {
    const [px, pz, nx, nz] = at(i / N), f = r / 8;
    const fold = (Math.sin(i * .52) * .5 + Math.sin(i * .21 + 1) * .5) * .022 * f ** .7 + .012 * f;
    pos.push(px + nx * fold, -.008 - f * skirt, pz + nz * fold); uv.push(i / N * 4, f);
    if (r < 8 && i < N) { const a = r * (N + 1) + i; idx.push(a, a + N + 1, a + 1, a + 1, a + N + 1, a + N + 2); }
  }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals();
  add(scene, g, mat, x, y, z);
}

function patient(scene) {
  // One sheet over both legs and the table, with an opening at the operated knee (x = 0).
  const w = 2.3, d = .86, nx = 130, nz = 60, g = new THREE.PlaneGeometry(w, d, nx, nz).rotateX(-Math.PI / 2), p = g.attributes.position;
  const leg = (z, c, r) => Math.max(0, 1 - ((z - c) / r) ** 2) ** .5;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), z = p.getZ(i), knee = Math.exp(-((x / .2) ** 2));
    let y = .125 * leg(z, .02, .15 + knee * .02) * (1 + knee * .18) + .1 * leg(z, -.25, .14);
    y = Math.max(y, .02) + (Math.sin(x * 23 + z * 9) * .004 + Math.sin(x * 9 - z * 31) * .005 + Math.sin(x * 61 + Math.sin(z * 14) * 2) * .0022) * (1 - Math.exp(-((x / .25) ** 4) - ((z / .17) ** 4)));
    const e = Math.max(0, Math.abs(z) - .33); y -= e * e * 22;
    p.setY(i, y);
  }
  g.computeVertexNormals();
  add(scene, g, DRAPE2, 0, .95, -1.43);
  add(scene, new RoundedBoxGeometry(2.2, .12, .62, 3, .04), m(0x20272b, .6), 0, .86, -1.43);
  add(scene, new THREE.BoxGeometry(.5, .8, .4), m(0x8b9295, .4, .6), .1, .4, -1.43);
  // Skin seen through an iodine film, framed by the drape opening.
  const patch = (rx, rz, lift, mat, sx = 0) => {
    const c = new THREE.PlaneGeometry(2, 2, 26, 26).rotateX(-Math.PI / 2), a = c.attributes.position;
    
    for (let i = 0; i < a.count; i++) {
      let u = a.getX(i), v = a.getZ(i); const n = Math.hypot(u, v), k = Math.max(Math.abs(u), Math.abs(v)); if (n > 0) { u *= k / n; v *= k / n; }
      const x = u * rx + sx, z = v * rz; const knee = Math.exp(-((x / .2) ** 2));
      a.setXYZ(i, x, .125 * leg(z, 0, .15 + knee * .02) * (1 + knee * .18) + lift, z);
    }
    c.computeVertexNormals(); return add(scene, c, mat, 0, .95, -1.41, false);
  };
  patch(.185, .118, .006, cloth(0xe9eef0, 8));
  patch(.17, .105, .010, m(0xb9743f, .33));
  const wound = patch(.105, .017, .0135, m(0x7d1a18, .3)); const deep = patch(.09, .009, .0145, m(0x3c0908, .4));
  wound.visible = deep.visible = false;
  return { wound, deep };
}

function limb(r1, r2, mat) { const o = new THREE.Mesh(new THREE.CylinderGeometry(r2, r1, 1, 18, 1).translate(0, .5, 0), mat); o.castShadow = true; return o; }
function stretch(o, a, b) { o.position.copy(a); const d = b.clone().sub(a); o.scale.set(1, d.length(), 1); o.quaternion.setFromUnitVectors(V(0, 1, 0), d.normalize()); }

function hand(sign, open) { // palm up, fingers toward -y of the wrist frame = +z of the world
  const g = new THREE.Group(), add2 = (geo) => { const o = new THREE.Mesh(geo, GLOVE); o.castShadow = true; g.add(o); return o; };
  add2(sweep([[0, 0, -.045, .026, .02], [0, 0, 0, .036, .017], [0, .001, .035, .042, .014], [0, .002, .062, .04, .012]], { square: .3 }));
  const curl = open ? .35 : 1.5;
  [[-.031, .066, .066], [-.0105, .07, .076], [.0105, .068, .071], [.03, .06, .056]].forEach(([x, z, L], i) => {
    const pts = []; let y = .001, zz = z - .012, a = 0; for (let k = 0; k <= 4; k++) { pts.push([x * (1 + k * .04), y, zz, .0098 - k * .0008, .0092 - k * .0008]); a += curl / 4 * (1 + i * .06); y += Math.sin(a) * L / 4 * 1.05; zz += Math.cos(a) * L / 4 * 1.05; }
    add2(sweep(pts, { segs: 16, sides: 10 }));
  });
  add2(sweep([[sign * .026, 0, .0, .014, .012], [sign * .05, .006, .02, .012, .0105], [sign * .064, .015, .045, .0105, .0095], [sign * .066, .022, .066, .008, .0075]], { segs: 16, sides: 10 }));
  add2(sweep([[0, 0, -.09, .037, .035], [0, 0, -.04, .031, .027], [0, 0, -.025, .029, .023]], { segs: 8 }));
  return g;
}

function person(scene, x, z, scale, turn) {
  const g = new THREE.Group(); g.position.set(x, 0, z); g.rotation.y = turn; g.scale.setScalar(scale); scene.add(g);
  const put = (geo, mat, px, py, pz) => { const o = new THREE.Mesh(geo, mat); o.position.set(px, py, pz); o.castShadow = true; o.receiveShadow = true; g.add(o); return o; };
  const body = lathe([[0, .23], [.35, .23], [.75, .2], [1.05, .235], [1.3, .235], [1.42, .17], [1.47, .1], [1.49, 0]], 40).rotateX(-Math.PI / 2), p = body.attributes.position;
  for (let i = 0; i < p.count; i++) { const a = Math.atan2(p.getZ(i), p.getX(i)), y = p.getY(i); const f = 1 + Math.sin(a * 11 + y * 3) * .018 * (y < 1 ? 1.4 - y : .3); p.setXYZ(i, p.getX(i) * f * (y > .95 ? 1.06 : 1), y, p.getZ(i) * f * .7); }
  body.computeVertexNormals(); put(body, GOWN, 0, 0, 0);
  // Surgical helmet with hood and clear visor, as often worn for joint replacement.
  const hood = lathe([[1.36, .215], [1.44, .19], [1.52, .148], [1.6, .139], [1.7, .146], [1.79, .138], [1.85, .1], [1.885, .045], [1.89, 0]], 40).rotateX(-Math.PI / 2); hood.scale(1, 1, 1.12); put(hood, HOOD, 0, .0, .0);
  const face = new THREE.Mesh(new THREE.SphereGeometry(.128, 30, 22), m(0x9a6b4d, .6)); face.scale.set(.74, 1, .86); face.position.set(0, 1.665, .045); g.add(face);
  const visorGeo = new THREE.SphereGeometry(.152, 36, 24, Math.PI * .14, Math.PI * .72, Math.PI * .24, Math.PI * .5);
  const frame = put(visorGeo.clone().scale(1.03, 1.05, 1.08), m(0x56666b, .5), 0, 1.665, .012); frame.castShadow = false;
  const visor = put(visorGeo.clone().scale(.99, .98, 1.13), new THREE.MeshStandardMaterial({ color: 0x1b2c33, roughness: .06, metalness: .35 }), 0, 1.665, .012); visor.castShadow = false;
  put(sweep([[-.082, 0, .115, .008, .035], [0, 0, .16, .01, .04], [.082, 0, .115, .008, .035]], {}), m(0xbcd9e4, .9), 0, 1.6, .008); // mask line behind visor
  return g;
}

function arm(scene, sleeve = GOWN) {
  const up = limb(.075, .056, sleeve), low = limb(.056, .04, sleeve), el = new THREE.Mesh(new THREE.SphereGeometry(.057, 18, 14), sleeve); el.castShadow = true;
  scene.add(up, low, el);
  return (S, H, out) => { // two bones, elbow falls down and outward
    const a = .33, b = .3, d = Math.min(H.clone().sub(S).length(), a + b - .005), dir = H.clone().sub(S).normalize();
    const k = (a * a - b * b + d * d) / (2 * d), h = Math.sqrt(Math.max(0, a * a - k * k));
    const pole = V(out * .7, -1, 0); pole.addScaledVector(dir, -pole.dot(dir)).normalize();
    const E = S.clone().addScaledVector(dir, k).addScaledVector(pole, h); stretch(up, S, E); stretch(low, E, H); el.position.copy(E);
  };
}

function monitor(scene) {
  const c = document.createElement('canvas'); c.width = 512; c.height = 320; const g = c.getContext('2d'), t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const grp = new THREE.Group(); grp.position.set(-.92, 1.86, -2.25); grp.rotation.y = .3; scene.add(grp);
  grp.add(new THREE.Mesh(new RoundedBoxGeometry(.62, .41, .05, 3, .015), m(0x22282b, .5)));
  const s = new THREE.Mesh(new THREE.PlaneGeometry(.57, .356), new THREE.MeshBasicMaterial({ map: t, toneMapped: false })); s.position.z = .027; grp.add(s);
  let last = -1;
  const ecg = (u) => { u = (u % 1 + 1) % 1; const b = (c, w, a) => a * Math.exp(-(((u - c) / w) ** 2)); return b(.2, .03, .12) - b(.3, .008, .15) + b(.32, .01, 1) - b(.345, .01, .25) + b(.52, .05, .22); };
  return (time, v) => {
    if (time - last < .08) return; last = time;
    g.fillStyle = '#05090b'; g.fillRect(0, 0, 512, 320);
    const wave = (y, h, col, f) => { g.strokeStyle = col; g.lineWidth = 3; g.beginPath(); for (let x = 0; x < 370; x += 3) { const gap = ((time * 90) % 370) - x; if (gap > -14 && gap < 0) { g.moveTo(x + 3, y); continue; } const q = y - f((x / 370) * 4 * v.hr / 76) * h; x ? g.lineTo(x, q) : g.moveTo(x, q); } g.stroke(); };
    wave(90, 62, '#4be07b', ecg); wave(190, 40, '#5cc8f2', u => { u = (u % 1 + 1) % 1; return Math.sin(Math.min(u * 1.6, 1) * Math.PI) ** 1.4 + .18 * Math.exp(-(((u - .72) / .08) ** 2)); });
    wave(276, 26, '#e8d35c', u => { u = (u / 3 % 1 + 1) % 1; return u < .5 ? 1 / (1 + Math.exp(-(u - .08) * 60)) : 1 / (1 + Math.exp((u - .55) * 60)); });
    g.textAlign = 'right'; g.font = '600 62px system-ui'; g.fillStyle = '#4be07b'; g.fillText(Math.round(v.hr), 500, 100); g.fillStyle = v.spo2 < 92 ? '#ff6b57' : '#5cc8f2'; g.fillText(Math.round(v.spo2), 500, 200);
    g.font = '600 38px system-ui'; g.fillStyle = v.sys < 90 ? '#ff6b57' : '#f3f5f5'; g.fillText(`${Math.round(v.sys)}/${Math.round(v.sys * .62)}`, 502, 286);
    t.needsUpdate = true;
  };
}

export function buildTheatre(scene) {
  add(scene, new THREE.PlaneGeometry(9, 8).rotateX(-Math.PI / 2), m(0x6f7f80, .35), 0, 0, 0, false);
  const wall = m(0x9fb9b8, .7); add(scene, new THREE.PlaneGeometry(9, 4), wall, 0, 2, -3.2, false);
  for (let i = -4; i <= 4; i++) add(scene, new THREE.BoxGeometry(.008, 4, .006), m(0x86a19f, .7), i * .9 + .3, 2, -3.197, false);
  add(scene, new THREE.BoxGeometry(9, .012, .02), m(0xd7dfdd, .4, .5), 0, 1.02, -3.19, false);
  add(scene, new RoundedBoxGeometry(1.1, 1.5, .04, 3, .01), m(0xc3cfce, .35, .5), 1.45, 1.55, -3.18, false); // steel supply cabinet
  for (const y of [1.2, 1.55, 1.9]) add(scene, new THREE.BoxGeometry(1.0, .01, .05), m(0x7f9492, .4, .4), 1.45, y, -3.15, false);

  drapedTable(scene, 1.34, .86, TABLE_Y, 0, 0, DRAPE, .62);
  drapedTable(scene, .64, .34, MAYO_Y, .3, -.67, DRAPE2, .1);       // Mayo stand
  add(scene, new THREE.CylinderGeometry(.018, .018, 1, 16), MAT.steel, .62, .5, -.67);
  drapedTable(scene, .58, .34, MAYO_Y - .02, -.36, -.67, cloth(0xe8ecec, 10), .1); // count mat stand
  const wounds = patient(scene);

  // lamp
  for (const [x, z, r] of [[-.35, -1.55, .3], [.5, -1.75, .24]]) {
    const g = new THREE.Group(); g.position.set(x, 2.62, z); g.rotation.x = .18; scene.add(g);
    g.add(new THREE.Mesh(new THREE.CylinderGeometry(r * .7, r, .07, 40), m(0xe9eeee, .35)));
    for (let i = 0; i < 13; i++) { const a = i * 2.4, q = r * .82 * Math.sqrt(i / 13); const l = new THREE.Mesh(new THREE.CircleGeometry(r * .13, 18).rotateX(Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xfffaf0 })); l.position.set(Math.cos(a) * q, -.037, Math.sin(a) * q); g.add(l); }
    const armm = new THREE.Mesh(new THREE.CylinderGeometry(.025, .025, 1.2, 14), m(0xd5dcdc, .4)); armm.position.y = .6; g.add(armm);
  }
  scene.add(new THREE.HemisphereLight(0xe9f4f5, 0x3b5558, .55));
  const spot = new THREE.SpotLight(0xfff1dd, 27, 7, .62, .55, 1.7); spot.position.set(-.55, 3.0, -.55); spot.target.position.set(.02, .95, -.45);
  spot.castShadow = true; spot.shadow.mapSize.set(2048, 2048); spot.shadow.bias = -.0002; spot.shadow.normalBias = .004; spot.shadow.radius = 4; spot.shadow.camera.near = .8; spot.shadow.camera.far = 6; scene.add(spot, spot.target);
  const op = new THREE.SpotLight(0xfff6ea, 11, 5, .3, .5, 1.7); op.position.set(.35, 2.6, -1.7); op.target.position.set(0, 1, -1.4); scene.add(op, op.target);

  person(scene, .02, -1.88, 1, 0); person(scene, -.62, -1.84, .95, .35);
  const R = hand(1, true), L = hand(-1, false), A1 = hand(1, false), A2 = hand(-1, false); scene.add(R, L, A1, A2);
  const armR = arm(scene), armL = arm(scene), aR = arm(scene), aL = arm(scene);
  const sR = V(.2, 1.36, -1.83), sL = V(-.18, 1.36, -1.83);
  const pose = { reach: 0, target: 0 }; const cur = V(0, 0, 0);
  const place = (h, H, S, rx) => { h.position.copy(H); h.rotation.set(rx, Math.atan2(H.x - S.x, H.z - S.z) * .6, 0, 'YXZ'); };
  aR(V(-.47, 1.3, -1.74), V(-.2, 1.17, -1.5), .5); place(A1, V(-.19, 1.165, -1.46), V(-.47, 1.3, -1.74), .3);
  aL(V(-.78, 1.3, -1.86), V(-.33, 1.14, -1.5), -.6); place(A2, V(-.31, 1.135, -1.47), V(-.78, 1.3, -1.86), .3);
  const drawMonitor = monitor(scene), fixed = []; scene.traverse(o => { if (o.isMesh) fixed.push(o); });
  const vitals = { hr: 76, spo2: 99, sys: 118 }, want = { ...vitals };

  return {
    ...wounds, vitals: want,
    reach(on) { pose.target = on ? 1 : 0; },
    update(t, dt) {
      pose.reach += (pose.target - pose.reach) * Math.min(1, dt * 6);
      const e = pose.reach; cur.lerpVectors(WORK_R, HAND, e); cur.y += Math.sin(e * Math.PI) * .05 + Math.sin(t * 1.3) * .002 * e; cur.x += (1 - e) * Math.sin(t * 2.1) * .008;
      const wrist = cur.clone().add(V(0, 0, -.07)); armR(sR, wrist, .5); place(R, cur, sR, .12 * (1 - e) - .1 * e);
      const l = WORK_L.clone(); l.x += Math.sin(t * 1.7) * .006; armL(sL, l.clone().add(V(0, .01, -.06)), -.5); place(L, l, sL, .35);
      for (const k in vitals) vitals[k] += (want[k] - vitals[k]) * Math.min(1, dt * .5);
      drawMonitor(t, vitals);
      return Math.abs(pose.target - pose.reach) > .01;
    },
    simplify() { // cloth, walls and skin fill most of the picture; a plain material draws them far faster
      const plain = new Map();
      for (const o of fixed) {
        const a = o.material; if (!a.isMeshStandardMaterial || a.metalness > .3) continue;
        if (!plain.has(a)) plain.set(a, new THREE.MeshLambertMaterial({ color: a.color, side: a.side, emissive: a.color, emissiveIntensity: .17 }));
        o.material = plain.get(a);
      }
      fixed.length = 0;
    },
    handPoint: () => cur.clone().add(V(0, .03, .055)),
    now: vitals,
  };
}
