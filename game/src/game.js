// Runs one operation from the script: packs, first count, Mayo stand, handovers, emergencies, counts.
import { LEVELS, Score, plan, rng, shuffle } from './score.js';
import { speak, clink, wrongSound, heart } from './sound.js';

const LABEL = { swab: 'swabs', blade: 'scalpel blades', needle: 'needles' };
export const lower = (n) => /^(Kocher|Langenbeck|Hohmann|Mayo)/.test(n) ? n : n[0].toLowerCase() + n.slice(1);
const plural = (n) => /forceps|scissors$/.test(n) ? n : n + 's';

export class Game {
  constructor({ stage, ui, catalogue, script, levelId, seed }) {
    Object.assign(this, { stage, ui, script, items: catalogue.instruments }); this.level = LEVELS[levelId]; this.levelId = levelId;
    this.rand = rng(seed); this.score = new Score(); this.board = null; this.alive = true; this.usedSwabs = 0; this.clean = 0;
    stage.pickable = null; stage.onPick = (o) => this.picked(o); stage.tick = (dt) => { heart(dt, stage.theatre.now, this.alarm); };
    ui.onHeld = (a) => this.heldAction(a);
  }
  stop() { this.alive = false; this.stage.pickable = null; this.stage.tick = null; this.stage.release(); this.ui.clear(); this.waiter = null; }
  name(id) { return this.items[id]?.canonical_name ?? id; }
  many(id) { return LABEL[id] ?? plural(lower(this.items[id].canonical_name)); }
  wait(s) { return this.stage.tween(s * 1000, () => {}); }
  async run() {
    const { stage, script } = this, { steps, missingSwab } = plan(script, this.level, this.rand); this.steps = steps; this.missingSwab = missingSwab;
    stage.clear(); stage.theatre.wound.visible = stage.theatre.deep.visible = false; Object.assign(stage.theatre.vitals, { hr: 76, spo2: 99, sys: 118 });
    const skip = new Set(['femoral_implant', 'tibial_implant', 'insert_implant']); stage.layTable(script.table_rows, this.items, skip);
    this.clean = this.items.swab.default_tray_count; stage.layCount(this.clean, 0, script.sharps);
    if (this.level.short) { const id = shuffle(['artery_forceps', 'hohmann', 'langenbeck'], this.rand)[0], list = stage.of(id); this.short = { id, o: list[list.length - 1] }; stage.scene.remove(this.short.o); stage.items = stage.items.filter(o => o !== this.short.o); }
    await this.packs(); if (!this.alive) return;
    await this.count({ title: 'First count', first: true, rows: script.count_rows }); if (!this.alive) return;
    stage.layCount(0, 0, script.sharps); stage.swabStack(this.clean); await this.mayo(); if (!this.alive) return;
    stage.look('table'); this.ui.board(this.board);
    await this.ui.card({ kicker: 'Time-out done', title: 'Surgery starts', body: `Listen for the call, tap the instrument, then pass it. You may pick up the next one before the surgeon asks.${this.level.limit ? ` Aim to pass within ${this.level.limit} seconds.` : ''}`, button: 'Ready' });
    const total = steps.length;
    for (let i = 0; i < total && this.alive; i++) {
      const s = steps[i]; this.next = steps[i + 1]; this.ui.progress(s.stage, i / total);
      if (s.type === 'emergency') await this.emergency(s.emergency);
      else if (s.type === 'add_swabs') await this.addSwabs(s);
      else if (s.type === 'implant_check') await this.implants(s);
      else if (s.type === 'count') await this.closingCount(s);
      else await this.handover(s);
    }
    if (!this.alive) return; this.ui.progress('Finished', 1); await this.returnOut(); stage.pickable = null; stage.look('title');
    return this.score.result();
  }

  // ---------- before surgery ----------
  async packs() {
    this.ui.progress('Check the packs', 0); this.stage.look('title');
    const bad = new Set(shuffle(this.script.packs.map((_, i) => i), this.rand).slice(0, this.level.badPacks));
    let n = 0; for (const [i, p] of this.script.packs.entries()) {
      const fault = bad.has(i) ? shuffle(p.faults.filter(f => f !== 'ok'), this.rand)[0] : 'ok';
      const kept = await this.ui.pack({ ...p, fault, n: ++n, of: this.script.packs.length }); if (!this.alive) return;
      const right = kept === (fault === 'ok'); this.score.add('setup', right ? 100 : 0, right ? null : fault === 'ok' ? `${p.name}: it was sterile and could be opened.` : null);
      const why = { ok: 'The strip has changed colour, the wrap is whole and it is in date.', indicator: 'The indicator strip has not changed colour, so it may never have been sterilised.', wrap: 'The wrap is torn, so the contents are not sterile.', expiry: 'It is past its use-before date.' }[fault];
      if (!right && fault !== 'ok') this.score.fail(`Opened a pack that was not sterile (${p.name.toLowerCase()}). ${why}`);
      await this.ui.packResult({ right, text: fault === 'ok' ? (right ? why : `This one was safe. ${why}`) : (right ? `Correct. ${why} A replacement is brought.` : `${why} It should go back.`) }); if (!this.alive) return;
    }
  }
  async mayo() {
    const { stage, script } = this, want = [...script.mayo.items], n = want.length; let slot = 0, errors = 0; this.ui.progress('Set up the Mayo stand', 0); stage.look('table');
    this.ui.task(script.mayo.prompt, () => `${slot} of ${n} placed`);
    await new Promise(done => {
      this.waiter = done; stage.pickable = o => o.userData.area === 'table';
      const hint = () => stage.highlight(this.level.hintAfter === 3 ? want.map(id => stage.of(id, ['table'])[0]) : []); hint();
      this.tap = (o) => {
        const id = o.userData.id, k = want.indexOf(id);
        if (k < 0) { errors++; wrongSound(); const again = script.mayo.items.includes(id); this.ui.toast(again ? 'One is enough on the Mayo stand.' : `${this.level.names ? this.name(id) : 'That one'} is not needed first.`, 'bad'); return; }
        want.splice(k, 1); clink(); stage.toMayo(o, slot++, n); if (this.level.names) this.ui.toast(this.name(id)); this.ui.taskUpdate(); hint(); if (!want.length) { this.tap = null; done(); }
      };
    });
    if (!this.alive) return; stage.pickable = null; stage.highlight([]); this.ui.task(null);
    this.score.add('setup', Math.max(0, 100 - errors * 15), errors ? `Mayo stand: ${errors} item${errors > 1 ? 's' : ''} chosen that the first steps do not need.` : null); await this.wait(.6);
  }

  // ---------- counting ----------
  visible(id) { return id === 'swab' ? this.stage.of('swab').length : id in this.script.sharps ? this.script.sharps[id] : this.stage.of(id).length; }
  async count({ title, rows, first }) {
    const { stage } = this; const wrong = []; this.ui.progress(title, first ? 0 : null); this.ui.say(null);
    for (const [i, id] of rows.entries()) {
      const expected = this.board?.[id] ?? this.script.sharps[id] ?? this.items[id].default_tray_count;
      const objs = id in this.script.sharps ? stage.items.filter(o => o.userData.area === 'sharp') : stage.of(id); stage.lookAtItems(objs); if (id !== 'swab') stage.highlight(id in this.script.sharps ? [] : objs);
      const said = await this.ui.count({ title, what: this.many(id), expected, source: this.board ? 'Board' : 'Tray list', n: i + 1, of: rows.length, fives: id === 'swab' }); if (!this.alive) return;
      const actual = this.visible(id); this.score.add('counts', said === actual ? 100 : 0); if (said !== actual) wrong.push({ id, said, actual, expected });
      if (first && actual < expected) {
        const found = said === actual; if (!found) this.score.fail(`Accepted a tray that was short: ${this.many(id)}, ${actual} present and ${expected} listed.`);
        const s = this.short; stage.scene.add(s.o); stage.items.push(s.o); s.o.position.y += .5; stage.home(s.o, 700); clink();
        await this.ui.card({ kicker: found ? 'Well spotted' : 'Missed', tone: found ? 'good' : 'bad', title: `One short: ${this.many(id)}`, body: `The tray list says ${expected}, but only ${actual} ${actual === 1 ? 'was' : 'were'} on the table. The circulating nurse has brought another, and the count is now ${expected}.`, button: 'Continue' });
      } else if (said !== actual) { wrongSound(); await this.ui.card({ kicker: 'Count again', tone: 'bad', title: `There are ${actual} ${this.many(id)}`, body: `You counted ${said}. Point at each one and say the number aloud.`, button: 'Continue' }); }
      if (!this.alive) return; stage.highlight([]);
    }
    if (wrong.length) this.score.notes.push({ part: 'counts', note: `${title}: miscounted ${wrong.map(w => this.many(w.id)).join(', ')}.` });
    if (first) { this.board = {}; for (const id of rows) this.board[id] = this.script.sharps[id] ?? this.items[id].default_tray_count; this.ui.board(this.board); }
    return wrong;
  }
  async closingCount(s) {
    await this.returnOut(); if (!this.alive) return; const miss = s.may_miss && this.missingSwab, total = this.board.swab, { stage } = this;
    stage.layCount(total - (miss ? 1 : 0), Math.min(total, 6 + this.usedSwabs), this.script.sharps);
    this.ui.say('Surgeon', s.may_miss ? 'Ready to close. Count, please.' : 'Skin is closed. Final count, please.'); speak(s.may_miss ? 'Ready to close. Count, please.' : 'Skin is closed. Final count, please.'); await this.wait(1.6);
    const wrong = await this.count(s); if (!this.alive) return;
    if (miss) {
      if (wrong.some(w => w.id === 'swab' && w.said === total)) this.score.fail('Reported a full swab count before closure when one swab was missing.');
      const e = this.script.emergencies.missing_swab; await this.decide(e); if (!this.alive) return;
      stage.layCount(total, Math.min(total, 6 + this.usedSwabs), this.script.sharps); stage.lookAtItems(stage.of('swab')); await this.ui.card({ kicker: 'Search', tone: 'good', title: 'Swab found', body: e.found, button: 'Continue' });
    }
    stage.look('table'); this.ui.say(null);
  }
  async addSwabs(s) {
    await this.returnOut(); const now = this.board.swab, next = now + s.n; this.ui.say('Circulating nurse', `Opening ${s.n} more swabs.`); speak(`Opening ${s.n} more swabs.`, { who: 'Nurse' });
    const c = await this.ui.choose({ kicker: 'Count together', title: `The board says ${now} swabs. What should it say now?`, options: shuffle([next, now, next - 1], this.rand).map(String), right: String(next), why: `${now} and ${s.n} make ${next}. Added items are counted when they are opened, not at the end.` }); if (!this.alive) return;
    this.score.add('counts', c ? 100 : 0, c ? null : 'Swabs added during surgery were not recorded correctly.'); this.board.swab = next; this.ui.board(this.board);
    for (let i = 0; i < s.n; i++) { const top = this.stage.of('swab', ['clean']).length; const at = this.stage.of('swab', ['clean'])[0]?.position.clone(); if (at) { at.y += top * .0112; this.stage.add('swab', at, { area: 'clean' }); } } this.ui.say(null);
  }
  async implants(s) {
    await this.returnOut(); this.ui.say('Surgeon', s.say); speak(s.say); await this.wait(1.2);
    const ok = await this.ui.choose({ kicker: 'Read the label before it is opened', title: 'Which box do you confirm?', options: shuffle(s.options, this.rand), right: s.correct, labels: true, why: 'Part, size and side must all match what the surgeon asked for.' }); if (!this.alive) return;
    this.score.add('setup', ok ? 100 : 0); if (!ok) this.score.fail('Confirmed an implant with the wrong size or side.');
    const ids = this.script.table_rows[2], st = this.stage, before = new Set(st.items);
    st.layTable([[], [], ids], this.items); for (const o of st.items.filter(o => !before.has(o))) { if (s.adds.includes(o.userData.id)) { const h = o.userData.home; o.position.y += .45; st.move(o, h.pos, { ms: 800 }); } else { st.scene.remove(o); st.items = st.items.filter(q => q !== o); } }
    clink(); this.ui.say(null); await this.wait(.8);
  }

  // ---------- handing over ----------
  picked(o) {
    if (this.tap) return this.tap(o); if (!this.stage.pickable?.(o)) return;
    const old = this.stage.release(); if (old) this.stage.home(old, 300); clink();
    const id = o.userData.id, it = this.items[id]; this.stage.hold(o, it.orient ? this.rand() < .4 : true); this.ui.held({ name: this.level.names ? it.canonical_name : 'In your hand', orient: !!it.orient });
  }
  heldAction(a) {
    const h = this.stage.held; if (!h) return;
    if (a === 'turn') return this.stage.turnHeld();
    if (a === 'back') { const o = this.stage.release(); this.ui.held(null); return this.stage.home(o, 350); }
    if (this.onPass) this.onPass({ o: h.o, handleFirst: h.flip === 1, dish: a === 'dish' }); else this.ui.toast('Hold it ready. The surgeon has not asked yet.');
  }
  async returnOut() { if (this.out) { const o = this.out; this.out = null; await this.stage.home(o, 480); } }
  async handover(s) {
    const { stage, ui, level } = this, th = stage.theatre; stage.pickable = o => ['table', 'mayo', 'clean'].includes(o.userData.area); if (stage.view !== 'table') stage.look('table');
    if (!s.urgent) await this.wait(level.gap); if (!this.alive) return;
    const words = level.hard ? s.hard : s.say, early = stage.held?.o.userData.id === s.want; th.reach(true); ui.say(s.urgent ? 'Surgeon, urgent' : 'Surgeon', words, s.urgent); speak(words, { urgent: s.urgent, audio: s.audio });
    if (this.out && this.out.userData.id !== s.want) this.returnOut(); else if (this.out) await this.returnOut();
    const t0 = stage.time, limit = level.limit && (s.urgent ? Math.max(5, level.limit - 3) : level.limit), r = { wrong: 0, turned: true, way: true, slow: false, hinted: false, early }; let repeated = false;
    if (limit) ui.timer(limit);
    const watch = { done: false }; (async () => { while (!watch.done && this.alive) { await this.wait(.25); const t = stage.time - t0; if (watch.done) return; if (!this.onPass) continue; if (level.hintAfter && t > level.hintAfter && !stage.held && !stage.glows.length) { stage.highlight(stage.of(s.want, ['table', 'mayo', 'clean']).slice(-1)); if (level.hintAfter > 3) r.hinted = true; } if (limit && t > limit && !repeated) { repeated = r.slow = true; ui.say('Surgeon', `${s.hard.replace(/[.!]$/, '')}. I am waiting.`, true); speak(s.hard, { urgent: true }); } } })();
    for (;;) {
      const p = await new Promise(res => { this.onPass = res; this.waiter = res; }); this.onPass = null; if (!this.alive || !p) { watch.done = true; return; }
      const id = p.o.userData.id, right = id === s.want; stage.release(); ui.held(null); stage.highlight([]);
      await stage.move(p.o, () => th.handPoint(), { yaw: p.handleFirst ? Math.PI : 0, ms: 520, lift: .05 }); if (!this.alive) return;
      if (!right) { r.wrong++; wrongSound(); const n = lower(this.name(id).split(',')[0]), txt = `No, ${/forceps$|scissors$/.test(n) ? 'those are' : /^[aeiou]/i.test(n) ? 'that is an' : 'that is a'} ${n}. ${s.hard}`; ui.say('Surgeon', txt, true); speak(txt); (this.mixups ??= []).push([s.want, id]); await stage.home(p.o, 520); continue; }
      const it = this.items[id]; if (it.orient && !p.handleFirst) { r.turned = false; ui.toast('Right instrument, wrong way round. Handle first.', 'warn'); }
      if (!!p.dish !== (s.pass === 'dish')) { r.way = false; ui.toast(p.dish ? 'The dish is only for sharps.' : 'Sharps go in the dish, not hand to hand.', 'warn'); }
      watch.done = true; ui.timer(0); r.seconds = stage.time - t0; this.score.handover(r); clink(); if (early) ui.toast('Ready before the call.', 'good');
      th.reach(false); ui.say(null, s.done); this.out = p.o; if (id === 'swab') { this.usedSwabs++; }
      const work = stage.theatre.wound.position.clone(); work.set(.06, 1.17, -1.37); await stage.move(p.o, work, { yaw: Math.PI * .85, ms: 520, lift: .04 });
      if (s.id === 'skin') th.wound.visible = th.deep.visible = true; return;
    }
  }

  // ---------- emergencies ----------
  async decide(e) { const ok = await this.ui.choose({ kicker: e.title, title: e.ask, options: shuffle([e.right, ...e.wrong], this.rand), right: e.right, why: e.why, urgent: true }); if (!this.alive) return; this.score.add('emergencies', ok ? 100 : 0, ok ? null : `${e.title}: ${e.right}.`); return ok; }
  async emergency(k) {
    const e = this.script.emergencies[k], v = this.stage.theatre.vitals, ui = this.ui; await this.returnOut(); await this.wait(.5); if (!this.alive) return;
    const held = this.stage.release(); if (held) { ui.held(null); this.stage.home(held, 300); } this.alarm = !!e.urgent;
    if (k === 'contaminated') { const o = this.stage.of('hohmann')[0]; if (o) { this.stage.look('table'); const p = o.position.clone(); p.set(-.76, .35, .3); await this.stage.move(o, p, { yaw: 1.4, ms: 700, lift: .1 }); wrongSound(); o.visible = false; this.dropped = o; } }
    if (k === 'cement') Object.assign(v, { hr: 118, spo2: 84, sys: 72 }); if (k === 'bleeding') Object.assign(v, { hr: 108, sys: 92 });
    const line = e.intro ?? e.say; ui.say(e.speaker, line, e.urgent); speak(line, { who: e.speaker, urgent: e.urgent }); await this.wait(k === 'contaminated' ? 1.6 : 2.4); if (!this.alive) return;
    if (e.steps) { for (const s of e.steps) { if (!this.alive) return; const n = this.score.parts.handover.length; await this.handover(s); if (!this.alive) return; this.score.add('emergencies', this.score.parts.handover[n] ?? 0); } await this.returnOut(); } else await this.decide(e);
    if (!this.alive) return; if (this.dropped) { const o = this.dropped; this.dropped = null; o.visible = true; o.position.copy(o.userData.home.pos); o.position.y += .4; this.stage.home(o, 700); ui.toast('A sterile replacement is on your table. The dropped one stays in the count.', 'good'); }
    Object.assign(v, { hr: 78, spo2: 98, sys: 112 }); this.alarm = false; ui.say(null); await this.wait(.6);
  }
}
