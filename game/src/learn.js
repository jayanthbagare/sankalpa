// "Know the instruments": turn each one round, and set it beside what it is mistaken for.
import * as THREE from 'three';
import { makeInstrument } from './models.js';
import { lower } from './game.js';
import { environment } from './theatre.js';
let r, scene, cam, root;
export function openLearn(catalogue, onClose) {
  const items = catalogue.instruments, ids = Object.keys(items); let at = 0, other = null, spin = { y: .5, x: .95 }, drag = null, alive = true;
  const page = document.createElement('main'); page.className = 'learn';
  page.innerHTML = '<div class="show"><canvas aria-label="3D instrument. Drag to turn it."></canvas><div class="tags"></div></div><div class="about"><div class="heading"><h1></h1><button class="round" data-x aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button></div><p class="use"></p><p class="aka"></p><div class="likes"></div><div class="two"><button data-n="-1">Previous</button><button data-n="1" class="main">Next</button></div><label class="pick">Go to<select></select></label></div>';
  document.getElementById('ui').append(page); const q = (s) => page.querySelector(s), canvas = q('canvas');
  r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); r.setPixelRatio(Math.min(devicePixelRatio, 2)); r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = .95;
  scene = new THREE.Scene(); scene.environment = environment(r); scene.environmentIntensity = .85; const l = new THREE.DirectionalLight(0xfff2de, 1.6); l.position.set(-1, 2, 1.4); scene.add(l); cam = new THREE.PerspectiveCamera(28, 1, .01, 10); root = new THREE.Group(); scene.add(root);
  q('select').innerHTML = ids.map((id, i) => `<option value="${i}">${items[id].canonical_name}</option>`).join('');
  const show = () => {
    const it = items[ids[at]]; q('h1').textContent = it.canonical_name; q('.use').textContent = it.use; q('.aka').textContent = `Also called: ${it.spoken_aliases.join(', ')}`; q('select').value = at;
    q('.likes').innerHTML = (it.look_alikes ?? []).map(o => `<button data-o="${o}" aria-pressed="${o === other}">Compare with ${lower(items[o].canonical_name)}</button>`).join('');
    root.clear(); const list = other ? [ids[at], other] : [ids[at]]; const objs = list.map(id => makeInstrument(id)), L = Math.max(...objs.map(o => Math.max(o.userData.size.z, o.userData.size.x))), w = Math.max(...objs.map(o => o.userData.size.x));
    objs.forEach((o, i) => { const g = new THREE.Group(); o.position.y = -o.userData.size.y / 2; g.add(o); g.position.x = other ? (i ? 1 : -1) * (w / 2 + L * .1) : 0; g.userData.turn = true; root.add(g); }); root.userData.L = L * (other ? 1.12 : 1); root.userData.W = other ? w * 2 + L * .6 : Math.max(w, .05);
    q('.tags').innerHTML = other ? list.map(id => `<span>${items[id].canonical_name}</span>`).join('') : ''; draw();
  };
  const draw = () => { if (!alive) return; const w = canvas.clientWidth, h = canvas.clientHeight; if (!w) return; r.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); const t = Math.tan(cam.fov * Math.PI / 360), L = root.userData.L, W = root.userData.W; cam.position.set(0, 0, Math.max(L * .62 / t, W * .62 / t / cam.aspect, other ? 0 : L * .4 / t / cam.aspect)); cam.lookAt(0, 0, 0); for (const g of root.children) g.rotation.set(spin.x, 0, 0), g.children[0].rotation.y = spin.y; r.render(scene, cam); };
  const ro = new ResizeObserver(draw); ro.observe(canvas);
  canvas.onpointerdown = e => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); }; canvas.onpointerup = canvas.onpointercancel = () => drag = null;
  canvas.onpointermove = e => { if (!drag) return; spin.y += (e.clientX - drag[0]) * .012; spin.x = Math.max(-1.5, Math.min(1.57, spin.x + (e.clientY - drag[1]) * .01)); drag = [e.clientX, e.clientY]; draw(); };
  page.onclick = e => { const b = e.target.closest('button'); if (!b) return; if ('x' in b.dataset) { alive = false; ro.disconnect(); r.dispose(); page.remove(); return onClose(); } if (b.dataset.n) { at = (at + +b.dataset.n + ids.length) % ids.length; other = null; show(); } if (b.dataset.o) { other = other === b.dataset.o ? null : b.dataset.o; show(); } };
  q('select').onchange = e => { at = +e.target.value; other = null; show(); }; show();
}
