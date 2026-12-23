import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { LEVELS, Score, handoverPoints, plan, rng } from '../src/score.js';
const read = (f) => JSON.parse(fs.readFileSync(new URL(`../src/data/${f}`, import.meta.url)));
const { instruments } = read('catalogue.json'), script = read('total_knee.json');
const calls = [...script.steps, ...Object.values(script.emergencies).flatMap(e => e.steps ?? [])].filter(s => s.want);

test('every instrument the surgeon calls for is on the table', () => {
  const laid = new Set([...script.table_rows.flat(), 'swab']);
  for (const s of calls) assert.ok(laid.has(s.want), `${s.id} wants ${s.want}`);
  for (const id of [...laid, ...script.mayo.items]) assert.ok(instruments[id], id);
});
test('implants are only called for after their label is checked', () => {
  const check = script.steps.findIndex(s => s.type === 'implant_check');
  script.steps.forEach((s, i) => { if (instruments[s.want]?.implant) assert.ok(i > check, s.id); });
  assert.ok(script.steps[check].options.includes(script.steps[check].correct));
});
test('sharps, and only sharps, go in the dish', () => { for (const s of calls) assert.equal(s.pass === 'dish', !!instruments[s.want].sharp, s.id); });
test('look-alikes and models exist', () => { for (const i of Object.values(instruments)) { for (const o of i.look_alikes ?? []) assert.ok(instruments[o], o); assert.ok(i.expected_length_mm > 0); } });
test('draft content is marked as unapproved', () => { assert.equal(script.approved_by, null); for (const i of Object.values(instruments)) assert.equal(i.approved_by, null); });
test('closure is always preceded by a count, and the script ends with one', () => {
  const ids = script.steps.map(s => s.id); assert.ok(ids.indexOf('count_closure') < ids.indexOf('suture')); assert.equal(script.steps.at(-1).type, 'count');
});
test('each level has the promised number of emergencies', () => {
  for (const l of Object.values(LEVELS)) for (let seed = 0; seed < 40; seed++) { const p = plan(script, l, rng(seed)); assert.equal(p.steps.filter(s => s.type === 'emergency').length + p.missingSwab, l.emergencies); assert.ok(!p.steps.some(s => s.type === 'slot')); }
});
test('scoring', () => {
  assert.equal(handoverPoints({}), 100); assert.equal(handoverPoints({ wrong: 1, turned: false }), 40); assert.equal(handoverPoints({ wrong: 4 }), 0);
  const s = new Score(); for (const k in s.parts) s.add(k, 100); assert.ok(s.result().passed); s.fail('x'); assert.equal(s.result().total, 100); assert.ok(!s.result().passed);
});
test('every model file named in the catalogue exists', () => {
  for (const i of Object.values(instruments)) if (i.model_file) assert.ok(fs.existsSync(new URL(`../public/${i.model_file}`, import.meta.url)), i.model_file);
});
