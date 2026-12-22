// Voice and theatre sounds. The browser's voice stands in for Dr Kushal's recordings:
// give a step "audio": "file.mp3" and that is played instead.
let ctx, on = true, beat = 0;
export const setSound = (v) => { on = v; if (!v) speechSynthesis?.cancel(); };
export const soundOn = () => on;
export function wake() { try { ctx ??= new AudioContext(); ctx.resume(); if ('speechSynthesis' in window) { const u = new SpeechSynthesisUtterance(' '); u.volume = 0; speechSynthesis.speak(u); } } catch { /* no audio here */ } }
function tone(f, len, vol, type = 'sine') {
  if (!ctx || !on || ctx.state !== 'running') return; const o = ctx.createOscillator(), g = ctx.createGain(), t = ctx.currentTime;
  o.type = type; o.frequency.value = f; g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + .006); g.gain.exponentialRampToValueAtTime(.0001, t + len); o.connect(g).connect(ctx.destination); o.start(t); o.stop(t + len);
}
export const clink = () => { tone(3150, .16, .03, 'triangle'); tone(4720, .11, .018); };
export const wrongSound = () => tone(190, .22, .06, 'triangle');
export function heart(dt, v, loud) { beat += dt * v.hr / 60; if (beat >= 1) { beat %= 1; tone(520 + (v.spo2 - 80) * 16, .09, loud ? .05 : .022); } }
const voices = () => window.speechSynthesis?.getVoices() ?? [];
export function speak(text, { who = 'Surgeon', urgent = false, audio = null } = {}) {
  if (!on) return; if (audio) { new Audio(audio).play().catch(() => {}); return; }
  if (!('speechSynthesis' in window)) return; speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(text), all = voices();
  const list = all.filter(v => /en[-_]IN/i.test(v.lang)).concat(all.filter(v => /^en/i.test(v.lang)));
  u.voice = (who === 'Surgeon' ? list[0] : list[1] ?? list[0]) ?? null; u.lang = u.voice?.lang ?? 'en-IN'; u.rate = urgent ? 1.18 : 1.02; u.pitch = who === 'Surgeon' ? .92 : 1.08; speechSynthesis.speak(u);
}
