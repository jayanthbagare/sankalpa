// Scoring, kept free of 3D and page code so it can be tested on its own.
export const LEVELS = {
  guided: { name: 'Guided', about: 'Names shown and the right instrument glows. No emergencies.', names: true, hintAfter: 3, limit: 0, emergencies: 0, badPacks: 1, short: false, gap: 1.1, hard: false },
  practice: { name: 'Practice', about: 'You see the name once you pick it up. Two emergencies.', names: true, hintAfter: 14, limit: 14, emergencies: 2, badPacks: 1, short: true, gap: 2.2, hard: false },
  theatre: { name: 'Theatre', about: 'Short calls, no names, no help. Every emergency.', names: false, hintAfter: 0, limit: 8, emergencies: 4, badPacks: 2, short: true, gap: 2.6, hard: true },
};
export const WEIGHTS = { setup: .15, handover: .5, emergencies: .15, counts: .2 };

export function handoverPoints({ wrong = 0, turned = true, way = true, slow = false, hinted = false }) {
  return Math.max(0, 100 - wrong * 40 - (turned ? 0 : 20) - (way ? 0 : 20) - (slow ? 20 : 0) - (hinted ? 20 : 0));
}
export class Score {
  constructor() { this.parts = { setup: [], handover: [], emergencies: [], counts: [] }; this.serious = []; this.notes = []; this.firstTime = 0; this.handovers = 0; this.early = 0; this.times = []; }
  add(part, points, note) { this.parts[part].push(points); if (note) this.notes.push({ part, note }); }
  fail(text) { this.serious.push(text); }
  handover(r) { this.handovers++; if (!r.wrong) this.firstTime++; if (r.early) this.early++; if (r.seconds != null) this.times.push(r.seconds); this.add('handover', handoverPoints(r)); }
  result() {
    const parts = {}; let sum = 0, w = 0;
    for (const k in this.parts) { const a = this.parts[k]; if (!a.length) { parts[k] = null; continue; } parts[k] = Math.round(a.reduce((x, y) => x + y, 0) / a.length); sum += parts[k] * WEIGHTS[k]; w += WEIGHTS[k]; }
    const total = w ? Math.round(sum / w) : 0, t = [...this.times].sort((a, b) => a - b);
    return { total, parts, serious: this.serious, notes: this.notes, firstTime: this.firstTime, handovers: this.handovers, early: this.early, median: t.length ? t[t.length >> 1] : null, passed: total >= 80 && !this.serious.length };
  }
}
export function rng(seed) { let a = seed >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
export const shuffle = (a, r) => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
// Which emergencies happen this time, and the script with them slotted in.
export function plan(script, level, r) {
  const names = shuffle(Object.keys(script.emergencies), r).slice(0, level.emergencies);
  const steps = script.steps.flatMap(s => s.type !== 'slot' ? [s] : names.includes(s.emergency) ? [{ ...s, type: 'emergency' }] : []);
  return { steps, missingSwab: names.includes('missing_swab') };
}
