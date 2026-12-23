import '@fontsource-variable/instrument-sans';
import './style.css';
import catalogue from './data/catalogue.json';
import script from './data/total_knee.json';
import { loadInstruments } from './models.js';
import { Stage } from './stage.js';
import { Game } from './game.js';
import { UI } from './ui.js';
import { LEVELS } from './score.js';
import { openLearn } from './learn.js';

const KEY = 'scrub-nurse-practice', store = { get: () => { try { return JSON.parse(localStorage.getItem(KEY)) ?? {}; } catch { return {}; } }, set: (v) => { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch { /* private mode */ } } };
const q = new URLSearchParams(location.search), ui = new UI(document.getElementById('ui'));
let stage, game;
function inset() { const p = innerHeight > innerWidth; return p ? { top: .2, bottom: .17 } : innerHeight < 520 ? { top: .08, bottom: .21 } : { top: .1, bottom: .21 }; }
function home() {
  const s = store.get(); stage.inset = { top: .1, bottom: innerHeight > innerWidth ? .5 : .05 }; stage.clear(); stage.layTable(script.table_rows, catalogue.instruments, new Set(['femoral_implant', 'tibial_implant', 'insert_implant'])); stage.look('title'); stage.snap();
  ui.home({ title: script.title, levels: LEVELS, best: s.best ?? {}, last: s.last ?? 'guided', onStart: start, onLearn: (page) => { page.hidden = true; stage.covered = true; openLearn(catalogue, () => { page.hidden = false; stage.covered = false; }); } });
}
async function start(levelId) {
  store.set({ ...store.get(), last: levelId }); stage.inset = inset(); game = new Game({ stage, ui, catalogue, script, levelId, seed: +(q.get('seed') ?? Date.now() % 1e9) }); window.__game = game; const g = game;
  const r = await g.run(); if (!r) return; g.stop(); const s = store.get(); store.set({ ...s, best: { ...s.best, [levelId]: Math.max(s.best?.[levelId] ?? 0, r.total) } });
  ui.report(r, { level: LEVELS[levelId].name, mixups: g.mixups, name: g.name.bind(g), onAgain: () => start(levelId), onHome: home });
}
ui.onQuit = async () => { game?.stop(); home(); };
try {
  await loadInstruments(catalogue); stage = new Stage(document.getElementById('view')); stage.sheetOpen = () => document.body.classList.contains('sheet-open'); window.__stage = stage; addEventListener('resize', () => { if (game?.alive) stage.inset = inset(); }); home(); if (!q.has('still')) stage.run(); document.documentElement.dataset.ready = '1';
} catch (e) { console.error(e); document.getElementById('ui').innerHTML = '<main class="home"><div class="intro"><h1>This device cannot show the 3D theatre</h1><p>Open the page in a current version of Chrome, Edge or Safari, with hardware graphics switched on.</p></div></main>'; }
