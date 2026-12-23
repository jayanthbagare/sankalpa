// Plays whole games in a real browser, on the built site, and fails if any of them goes wrong.
//   npm run test:play                  every game below, two at a time
//   npm run test:play -- guided-phone  only the named games
// Uses the installed Chrome. Set CHROME_PATH to use another Chrome or Chromium.
// The game's clock is stepped by the test, so nothing here waits for real time.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { build, preview } from 'vite';
import { chromium } from 'playwright-core';

const GAMES = [
  { name: 'guided-phone', level: 'guided', size: [390, 844], seed: 5 },
  { name: 'theatre-phone', level: 'theatre', size: [390, 844], seed: 3 },
  { name: 'guided-phone-sideways', level: 'guided', size: [844, 390], seed: 4 },
  { name: 'theatre-tablet', level: 'theatre', size: [1180, 820], seed: 9 },
  { name: 'practice-laptop', level: 'practice', size: [1440, 900], seed: 7 },
  { name: 'practice-tablet-with-mistakes', level: 'practice', size: [1180, 820], seed: 21, mistakes: true },
];
const MAX_ROUNDS = 420; // a full game takes about 280 at most

// What the player can do now, read from the page.
const look = () => {
  const g = __game, q = (s) => document.querySelector(s), sheet = q('.sheet');
  return {
    report: !!q('.report'),
    pack: !!q('.packpic') && !!q('.two'),
    count: !!q('.stepper'),
    options: !!q('.options button:not(:disabled)'),
    next: !!sheet?.querySelector('.main.wide'),
    mayo: !!q('.task') && !q('.task').hidden,
    held: g.stage.held?.o.userData.id ?? null,
    turned: !!g.stage.held?.flip,
    call: g.onPass ? q('.call p').textContent : null,
  };
};
const packIsGood = () => {
  const v = document.querySelector('.packpic'), torn = v.innerHTML.includes('M288 139'), noIndicator = v.innerHTML.includes('#e9d9a9');
  return !torn && !noIndicator && new Date([...v.querySelectorAll('text')][1].textContent) >= new Date();
};
const visibleCount = () => {
  const g = __game, asked = document.querySelector('.sheet h2').textContent.slice('How many '.length, -1);
  return g.visible(['swab', 'blade', 'needle', ...Object.keys(g.items)].find(i => g.many(i) === asked));
};
const rightOption = () => {
  const g = __game, s = g.script, right = [...Object.values(s.emergencies).map(e => e.right), s.steps.find(x => x.correct).correct, String((g.board?.swab ?? 0) + 5)];
  const buttons = [...document.querySelectorAll('.options button')];
  return { right: buttons.findIndex(b => right.includes(b.lastElementChild.textContent)), of: buttons.length };
};
const called = (text) => {
  const s = __game.script, steps = [...s.steps, ...Object.values(s.emergencies).flatMap(e => e.steps ?? [])].filter(x => x.hard);
  const step = steps.find(x => text.includes(x.hard) || text.includes(x.say) || text.includes(x.hard.replace(/[.!]$/, '')));
  return step && { want: step.want, dish: step.pass === 'dish' };
};

async function play(browser, url, { name, level, size: [width, height], seed, mistakes }) {
  const page = await browser.newPage({ viewport: { width, height }, hasTouch: width < 900 }), problems = [];
  page.on('pageerror', e => problems.push(`page error: ${e.message}`));
  page.on('console', m => { if (m.type() === 'error' || m.text().includes('did not load')) problems.push(`console: ${m.text()}`); });
  const wait = (seconds) => page.evaluate(async (n) => { for (let i = 0; i < n; i++) { __stage.advance(.05); await new Promise(r => setTimeout(r)); } }, Math.round(seconds * 20));
  const tap = async (id, areas) => {
    const at = await page.evaluate(([id, areas]) => { const o = __stage.of(id, areas).at(-1); return o && __stage.screen(o.position.clone()); }, [id, areas]);
    assert.ok(at, `${id} is not in ${areas}`);
    await (width < 900 ? page.touchscreen.tap(...at) : page.mouse.click(...at));
    await wait(.6);
  };
  let calls = 0;
  try {
    await page.goto(`${url}?still&seed=${seed}`);
    await page.waitForFunction(() => document.documentElement.dataset.ready);
    await page.click(`input[value=${level}] + span`);
    await page.click('[data-go=start]');
    for (let round = 0; ; round++) {
      assert.ok(round < MAX_ROUNDS, 'the game got stuck');
      const now = await page.evaluate(look);
      if (now.report) break;
      if (now.pack) await page.click(`[data-k="${mistakes || await page.evaluate(packIsGood) ? 1 : 0}"]`);
      else if (now.count) {
        for (let i = await page.evaluate(visibleCount); i > 0; i--) await page.click('[data-d="1"]');
        await page.click('.sheet .main'); await wait(.5);
      } else if (now.options) {
        const o = await page.evaluate(rightOption); assert.ok(o.right >= 0, 'no right answer among the options');
        await page.click(`.options [data-i="${mistakes ? (o.right + 1) % o.of : o.right}"]`);
        await page.click('.sheet .main.wide'); await wait(.4);
      } else if (now.next) { await page.click('.sheet .main.wide'); await wait(.3); }
      else if (now.mayo) {
        await wait(1.2);
        const id = await page.evaluate(() => __game.script.mayo.items.find(i => !__stage.of(i, ['mayo']).length));
        if (id) await tap(id, ['table']);
        await wait(.8);
      } else if (now.call) {
        const step = await page.evaluate(called, now.call); assert.ok(step, `no step matches the call "${now.call}"`);
        if (!now.held) {
          const id = mistakes && calls++ % 5 === 4 ? 'kocher_clamp' : step.want;
          await tap(id, ['mayo', 'table', 'clean']);
          assert.equal(await page.evaluate(() => __stage.held?.o.userData.id), id, 'the tap picked up something else');
        } else {
          if (!now.turned && !await page.$('[data-h=turn]:disabled')) { await page.click('[data-h=turn]'); await wait(.5); }
          await page.click(`[data-h=${step.dish ? 'dish' : 'hand'}]`); await wait(1.2);
        }
      } else await wait(.5);
    }
    const report = await page.innerText('.report'), [, right, all] = report.match(/(\d+) of (\d+) instruments were right first time/);
    if (mistakes) assert.ok(+right < +all, 'the mistakes were not counted'); else assert.equal(right, all, 'a correct game lost marks');
    assert.deepEqual(problems, []);
    return `${right} of ${all} right first time`;
  } catch (e) {
    fs.mkdirSync('test-results', { recursive: true });
    await page.evaluate(() => __stage.render()).catch(() => {});
    await page.screenshot({ path: `test-results/${name}.png` }).catch(() => {});
    throw new Error([e.message, ...problems].join('\n    '));
  } finally { await page.close(); }
}

const names = process.argv.slice(2), queue = GAMES.filter(g => !names.length || names.includes(g.name));
assert.ok(queue.length, `no such game; choose from ${GAMES.map(g => g.name).join(', ')}`);
await build({ logLevel: 'warn' });
const server = await preview({ preview: { port: 0 }, logLevel: 'warn' }), url = server.resolvedUrls.local[0];
const browser = await chromium.launch({
  ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : { channel: 'chrome' }),
  args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--no-sandbox'],
});
let failed = 0;
const worker = async () => {
  for (let g; (g = queue.shift());) {
    const t = Date.now();
    await play(browser, url, g).then(
      (r) => console.log(`ok      ${g.name}: ${r} (${Math.round((Date.now() - t) / 1000)} s)`),
      (e) => { failed++; console.log(`FAILED  ${g.name} (picture in test-results)\n    ${e.message}`); });
  }
};
await Promise.all([worker(), worker()]);
await browser.close(); await server.close();
process.exit(failed ? 1 : 0);
