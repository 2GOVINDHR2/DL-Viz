/**
 * Learning phase · How Neural Networks Learn · Stage 3 (ADR-131: six slides) and the Training Lab, in the built app.
 * Every number is compared with an independent engine computation made in the test (`Trainer`, `traceAll`): the
 * page's values must be the engine's, never constants.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Locator, type Page } from '@playwright/test';
import { HOUSES, START_NETS } from '../../src/learn/learning/experiment';
import { traceAll } from '../../src/learn/learning/gradients';
import { DATASETS, PRESETS, startOf } from '../../src/learn/learning/lab';
import { Trainer, housesData, paramRefs, valueOf, withParam } from '../../src/learn/learning/train';

const P = (n: number) => `/#/learning/how-networks-learn/stage-3/${n}`;
const LAB = '/#/learning/training-lab';
const passage = (page: Page, n: number) => page.locator(`[data-passage="${n}"]`);
const fx = (v: number, d = 3) => {
  const s = v.toFixed(d);
  return (/^-0\.?0*$/.test(s) ? s.slice(1) : s).replace('-', '−');
};
const NET = START_NETS.n2221;
const DATA = housesData();
const RATES = { small: 0.00002, suitable: 0.0002, large: 0.0004 } as const;
const ITERS = 200;
const param = (id: string) => paramRefs().find((p) => p.id === id)!;
const mse = (layers: typeof NET) => {
  const t = traceAll(layers, DATA.xs, DATA.ys);
  return { preds: t.map((x) => x.yhat), L: t.reduce((a, x) => a + x.loss, 0) / t.length };
};
const L0 = mse(NET).L;
const c = (page: Page, n: number, k: string) =>
  passage(page, n).locator(`[data-control="${k}"]`).first().click();
const lossesOf = (t: Trainer) => [...t.history.map((h) => h.loss), t.history[t.history.length - 1].lossAfter];
const run = (lr: number, k = ITERS) => {
  const t = new Trainer(NET, DATA, lr);
  t.run(k);
  return t;
};
/**
 * Long runs are computed here in Node and on the page in Chromium, whose Math.exp can differ in the last bit; values
 * that come out of many iterations are compared to a relative tolerance, values from one update exactly.
 */
const near = async (loc: Locator, want: number, rel = 2e-3) => {
  const got = Number((await loc.innerText()).replace('−', '-').match(/-?\d+(\.\d+)?/)![0]);
  expect(Math.abs(got - want), `${got} vs ${want}`).toBeLessThanOrEqual(Math.max(1e-3, Math.abs(want) * rel));
};
const settle = (page: Page) =>
  page.waitForFunction(() =>
    document
      .getAnimations()
      .every((x) => x.playState !== 'running' || x.effect?.getTiming().iterations === Infinity),
  );

test('navigation: Stage 3 has six passages in three sections; the Training Lab apart', async ({ page }) => {
  await page.goto(P(1));
  const bar = page.locator('[data-value="stage-bar"]');
  await expect(bar.locator('[data-stage="3"]')).toHaveAttribute('aria-current', 'step');
  await expect(bar.locator('[data-stage="2"] a')).toHaveAttribute('href', /stage-2\/1$/);
  await expect(page.locator('.p21-seg')).toHaveCount(6);
  const titles = [
    'Why do parameters need updating?',
    'How does gradient descent update parameters?',
    'The effect of learning rate',
    'Why does choosing the learning rate matter?',
    'Watch the network learn',
    'Compare learning outcomes',
  ];
  await expect(page.locator('[data-passage="1"] h1')).toHaveText(
    new RegExp(titles[0].replace('?', '\\?'), 'i'),
  );
  for (let n = 2; n <= 6; n++) {
    await page.locator('[data-control="p21-next"]').click();
    await expect(page.locator('[data-value="passage-count"]')).toContainText(`Passage ${n} of 6`);
    await expect(page.locator(`[data-passage="${n}"] h1`)).toHaveText(
      new RegExp(titles[n - 1].replace('?', '\\?'), 'i'),
    );
  }
  await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
  for (const s of ['Updating network parameters', 'Understanding learning rates', 'Watching a network learn'])
    await expect(page.locator('main')).toContainText(new RegExp(s, 'i'));
  await page.goto(P(7));
  await expect(page.locator('main')).toContainText(/not found/i);
  // The Training Lab is its own page, reached from the main navigation, not a passage of Stage 3.
  await page.goto(P(1));
  await page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Training Lab' }).click();
  await expect(page).toHaveURL(/training-lab$/);
  await expect(page.locator('[data-page="training-lab"] h1')).toHaveText('Training Lab');
  await expect(page.locator('.p21-seg')).toHaveCount(0);
  // No sliders anywhere in Stage 3: every choice is predefined.
  await page.goto(P(1));
  await expect(page.locator('[data-passage] input[type="range"]')).toHaveCount(0);
});

test('1: changing one weight changes every prediction and the loss, better or worse, from the engine', async ({
  page,
}) => {
  await page.goto(P(1));
  const s = passage(page, 1);
  await expect(s.locator('[data-value="s31-L"]')).toHaveText(fx(L0));
  const p = param('w:G1-Out');
  for (const v of [89, 96]) {
    await c(page, 1, `s31-w:${v}`);
    const e = mse(withParam(NET, p, v));
    await expect(s.locator('[data-value="s31-L"]')).toContainText(`${fx(L0)} → ${fx(e.L)}`);
    await expect(s.locator('[data-value="s31-read"]')).toContainText(e.L < L0 ? 'falls' : 'rises');
    await expect(s.locator('[data-value="s31-net"] [data-value="edge-label-G1-Out"]')).toHaveText(`${v}.00`);
    const label = await s.locator('[data-value="s31-bars"] svg').getAttribute('aria-label');
    for (const y of e.preds) expect(label).toContain(`prediction ${fx(y, 2)}`);
  }
  await c(page, 1, 's31-reset');
  await expect(s.locator('[data-value="s31-L"]')).toHaveText(fx(L0));
  await expect(s.locator('[data-value="s31-points"]')).toContainText(`L = ${fx(L0)}`);
});

test('2: w_new = w_old − η ∂L/∂w, substituted with the engine’s gradient; the update of all fifteen', async ({
  page,
}) => {
  await page.goto(P(2));
  const s = passage(page, 2);
  const it = new Trainer(NET, DATA, RATES.suitable).step()!;
  const p = param('w:R-H1');
  const w0 = valueOf(p, it.before);
  const g = valueOf(p, it.grads);
  const w1 = valueOf(p, it.after);
  expect(w1).toBe(w0 - RATES.suitable * g);
  await expect(s.locator('[data-value="s32-sub"]')).toContainText(w1.toFixed(4));
  await expect(s.locator('[data-value="s32-sub"]')).toContainText(g.toFixed(3));
  await expect(s.locator('[data-value="s32-L1"]')).toHaveText(fx(it.lossAfter));
  await expect(s).toContainText(`from ${fx(L0)} to ${fx(mse(withParam(NET, p, w1)).L)}`);
  await c(page, 2, 's32-after');
  await expect(s.locator('[data-control="s32-after"]')).toHaveAttribute('aria-pressed', 'true');
  // The network shows each connection’s change: w R→H1 moved by −η·∂L/∂w.
  await expect(s.locator('[data-value="s32-net"] [data-value="edge-label-R-H1"]')).toContainText(
    fx(w1 - w0, 4).replace(/^(\d)/, '+$1'),
  );
  await c(page, 2, 's32-before');
  await expect(s.locator('[data-control="s32-before"]')).toHaveAttribute('aria-pressed', 'true');
});

test('3: one update at three rates — small lowers L a little, suitable more, large overshoots', async ({
  page,
}) => {
  await page.goto(P(3));
  const s = passage(page, 3);
  const L = Object.fromEntries(
    Object.entries(RATES).map(([k, lr]) => [k, new Trainer(NET, DATA, lr).step()!.lossAfter]),
  ) as Record<keyof typeof RATES, number>;
  expect(L.small).toBeLessThan(L0);
  expect(L.suitable).toBeLessThan(L.small);
  expect(L.large).toBeGreaterThan(L0);
  for (const k of Object.keys(RATES))
    await expect(s.locator(`[data-value="s33-L-${k}"]`)).toHaveText(fx(L[k as keyof typeof L]));
  await c(page, 3, 's33-r:large');
  await expect(s.locator('[data-value="s33-result"]')).toContainText(`${fx(L0)} → ${fx(L.large)}`);
  await expect(s.locator('[data-value="s33-read"]')).toContainText('past the low point');
  await expect(s.locator('[data-value="s33-eq"]')).toContainText('0.0004');
  await expect(s.locator('[data-value="s33-curve"] [data-step="large"]')).toHaveAttribute('data-on', 'true');
  await c(page, 3, 's33-r:small');
  await expect(s.locator('[data-value="s33-read"]')).toContainText('short step');
  await c(page, 3, 's33-r:suitable');
  await expect(s.locator('[data-value="s33-result"]')).toContainText(fx(L.suitable));
});

test('4: three independent 200-iteration runs; what each did, read from its own losses', async ({ page }) => {
  test.setTimeout(60_000);
  await page.goto(P(4));
  const s = passage(page, 4);
  await expect(s.locator('[data-value="s34-facts"]')).toBeVisible({ timeout: 20_000 });
  for (const [k, lr] of Object.entries(RATES)) {
    const Ls = lossesOf(run(lr));
    const rises = Ls.filter((v, i) => i > 0 && v > Ls[i - 1]).length;
    const cell = s.locator(`[data-value="s34-L-${k}"]`);
    await expect(cell).toContainText(`${fx(L0)} →`);
    const end = Number((await cell.innerText()).split('→')[1].trim());
    expect(Math.abs(end - Ls[ITERS])).toBeLessThanOrEqual(Math.max(1e-3, Ls[ITERS] * 2e-3));
    const r = Number((await s.locator(`[data-value="s34-rises-${k}"]`).innerText()).replace('×', ''));
    if (k === 'large') expect(Math.abs(r - rises)).toBeLessThanOrEqual(5);
    else expect(r).toBe(rises);
  }
  await expect(s.locator('[data-value="s34-reading-small"]')).toContainText(
    'fell at every iteration, but slowly',
  );
  await expect(s.locator('[data-value="s34-reading-suitable"]')).toContainText('fell at every iteration');
  await expect(s.locator('[data-value="s34-reading-large"]')).toContainText('overshot');
  // The network a run ends with, on request.
  await s.getByText('The network each run ends with').click();
  await c(page, 4, 's34-r:small');
  const small = run(RATES.small);
  await expect(s.locator('.lv-disclosure, details').last()).toContainText(lossesOf(small)[ITERS].toFixed(3));
});

test('5: watch the network learn — start, pause, resume, reset; one independent run per rate', async ({
  page,
}) => {
  test.setTimeout(90_000);
  await page.goto(P(5));
  const s = passage(page, 5);
  const status = s.locator('[data-value="s35-status"]');
  const play = s.locator('[data-control="s35-play"]');
  await expect(status).toHaveText(`iteration 0 of ${ITERS} · L = ${fx(L0)}`);
  await expect(play).toHaveText(/Start/);
  await expect(s.locator('[data-control="s35-reset"]')).toBeDisabled();
  await play.click();
  await expect(status).not.toContainText('iteration 0 ');
  await expect(play).toHaveText(/Pause/);
  await page.waitForTimeout(600);
  await play.click();
  await expect(play).toHaveText(/Resume/);
  const k = Number((await status.innerText()).match(/iteration (\d+)/)![1]);
  expect(k).toBeGreaterThan(0);
  const t = run(RATES.suitable, k);
  await expect(status).toHaveText(`iteration ${k} of ${ITERS} · L = ${fx(t.history[k - 1].lossAfter)}`);
  // The network shows the run’s parameters at that iteration.
  await expect(s.locator('[data-value="s35-net"] [data-value="edge-label-G1-Out"]')).toHaveText(
    fx(valueOf(param('w:G1-Out'), t.params()), 2),
  );
  // Another rate has its own run, not started; switching back finds the first where it was paused.
  await c(page, 5, 's35-r:large');
  await expect(status).toHaveText(`iteration 0 of ${ITERS} · L = ${fx(L0)}`);
  await c(page, 5, 's35-r:suitable');
  await expect(status).toContainText(`iteration ${k} of`);
  // Optional inspection: a connection's latest update.
  await s.locator('[data-control="edge:G1-Out"]').press('Enter');
  const last = t.history[k - 1];
  await expect(s.locator('[data-value="insp-param"]')).toContainText(`iteration ${k}`);
  await expect(s.locator('[data-value="insp-param"]')).toContainText(
    valueOf(param('w:G1-Out'), last.grads).toFixed(3),
  );
  await c(page, 5, 's35-reset');
  await expect(status).toHaveText(`iteration 0 of ${ITERS} · L = ${fx(L0)}`);
  // A full run of the small rate ends at the engine’s value and says so.
  await c(page, 5, 's35-r:small');
  await play.click();
  await expect(status).toContainText(`iteration ${ITERS} of`, { timeout: 40_000 });
  await expect(play).toHaveText(/Finished/);
  await expect(play).toBeDisabled();
  await expect(status).toHaveText(
    `iteration ${ITERS} of ${ITERS} · L = ${fx(lossesOf(run(RATES.small))[ITERS])}`,
  );
  await expect(s.locator('[data-value="closing"]')).toBeVisible();
});

test('6: compare outcomes — the selected run’s final network and predictions; takeaways; the lab link', async ({
  page,
}) => {
  test.setTimeout(60_000);
  await page.goto(P(6));
  const s = passage(page, 6);
  await expect(s.locator('[data-value="s36-table"]')).toBeVisible({ timeout: 20_000 });
  for (const k of ['large', 'small', 'suitable'] as const) {
    await c(page, 6, `s36-r:${k}`);
    const t = run(RATES[k]);
    const e = mse(t.params());
    for (let i = 0; i < 3; i++) await near(s.locator(`[data-value="s36-y-${i}"]`), e.preds[i]);
    await near(s.locator('[data-value="s36-L"]'), e.L);
    await expect(s.locator('[data-value="s36-read"]')).toContainText(`${ITERS} iterations`);
  }
  await expect(s.locator('[data-value="s36-depends"]')).toContainText('η = 0.0002 (suitable)');
  await expect(s.locator('[data-value="s36-takeaways"] li')).toHaveCount(3);
  await s.locator('[data-control="s36-lab"]').click();
  await expect(page).toHaveURL(/training-lab$/);
  // The targets shown are the houses’ own.
  await page.goto(P(6));
  for (const h of HOUSES) await expect(s.locator('[data-value="s36-table"]')).toContainText(String(h.actual));
});

test('Training Lab: presets, steps, a learning-rate change, kept runs, reset, and independent runs', async ({
  page,
}) => {
  await page.goto(LAB);
  const L = page.locator('[data-page="training-lab"]');
  const C = (k: string) => L.locator(`[data-control="${k}"]`).first().click();
  const x = PRESETS.find((q) => q.id === 'xor')!;
  await C('lab-preset:xor');
  await C('lab-100');
  await C('lab-lr:0.1');
  await C('lab-100');
  const t = new Trainer(startOf(x.start), DATASETS.xor(), 0.5);
  t.run(100);
  t.setLr(0.1);
  t.run(100);
  await expect(L.locator('[data-value="lab-status"]')).toContainText(
    `iteration 200 · η = 0.1 · L = ${fx(t.history[199].lossAfter, 4)}`,
  );
  const preds = t.predictions();
  for (let i = 0; i < 4; i++)
    await expect(L.locator(`[data-value="lab-yhat-${i}"]`)).toHaveText(fx(preds[i]));
  for (const p of paramRefs())
    await expect(L.locator(`[data-value="lab-v-${p.id}"]`)).toHaveText(fx(valueOf(p, t.params()), 4));
  await C('lab-keep');
  await C('lab-data:gaussians');
  await expect(L.locator('[data-value="lab-status"]')).toContainText('iteration 0');
  await C('lab-step');
  await expect(L.locator('[data-value="lab-chart"]')).toContainText(
    'XOR (4) · Random (seed 2) · η 0.5→0.1 · 200 it.',
  );
  await C('lab-reset');
  await expect(L.locator('[data-value="lab-status"]')).toContainText('iteration 0');
  // Stage 3’s runs are untouched by the lab: the shared network is still Stage 2’s.
  await page.goto(P(1));
  await expect(passage(page, 1).locator('[data-value="s31-L"]')).toHaveText(fx(L0));
});

test('accessibility of every Stage 3 slide and the Training Lab after interaction, both themes', async ({
  page,
}) => {
  test.setTimeout(180_000);
  const act: Record<number, string[]> = {
    1: ['s31-w:89'],
    2: ['s32-after'],
    3: ['s33-r:large'],
    4: [],
    5: ['s35-play', 's35-play'],
    6: ['s36-r:large'],
  };
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    for (let n = 1; n <= 6; n++) {
      await page.goto(P(n));
      await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
      if (n === 4 || n === 6)
        await expect(
          passage(page, n).locator(n === 4 ? '[data-value="s34-facts"]' : '[data-value="s36-table"]'),
        ).toBeVisible({ timeout: 20_000 });
      for (const k of act[n]) {
        await c(page, n, k);
        if (n === 5) await page.waitForTimeout(400);
      }
      if (n === 4) await passage(page, 4).getByText('The network each run ends with').click();
      await settle(page);
      const r = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
        .analyze();
      expect(
        r.violations.map((v) => `${v.id}: ${v.nodes.map((x) => x.target.join(' ')).join(' | ')}`),
        `slide ${n} (${scheme})`,
      ).toEqual([]);
    }
    await page.goto(LAB);
    await page.locator('[data-control="lab-100"]').click();
    await settle(page);
    const r = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
    expect(
      r.violations.map((v) => `${v.id}: ${v.nodes.map((x) => x.target.join(' ')).join(' | ')}`),
      `lab (${scheme})`,
    ).toEqual([]);
  }
});

test.describe('desktop layout', () => {
  for (const [w, h] of [
    [1920, 1080],
    [1440, 900],
    [1366, 768],
    [1280, 800],
    [1024, 768],
  ] as const) {
    test(`${w}×${h}: no Stage 3 slide or the lab overflows or clips a control`, async ({ page }) => {
      test.setTimeout(90_000);
      await page.setViewportSize({ width: w, height: h });
      const check = async (sel: string, name: string) => {
        const r = await page.evaluate((q) => {
          const sec = document.querySelector(q)!;
          const box = sec.getBoundingClientRect();
          const out: string[] = [];
          for (const el of sec.querySelectorAll<HTMLElement>('button, select, svg')) {
            if (el.closest('.lv-table-wrap, .s3-ptable')) continue; // tables scroll inside their own box
            const b = el.getBoundingClientRect();
            if (b.width === 0 && b.height === 0) continue;
            if (b.left < box.left - 1 || b.right > box.right + 1)
              out.push(`${el.tagName}${el.dataset.control ? ':' + el.dataset.control : ''}`);
          }
          return { overflow: document.documentElement.scrollWidth - window.innerWidth, clipped: out };
        }, sel);
        expect(r.overflow, name).toBeLessThanOrEqual(0);
        expect(r.clipped, name).toEqual([]);
      };
      for (let n = 1; n <= 6; n++) {
        await page.goto(P(n));
        await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
        if (n === 4 || n === 6)
          await expect(
            passage(page, n).locator(n === 4 ? '[data-value="s34-facts"]' : '[data-value="s36-table"]'),
          ).toBeVisible({ timeout: 20_000 });
        if (n === 4) await passage(page, 4).getByText('The network each run ends with').click();
        if (n === 5) {
          await c(page, 5, 's35-play');
          await page.waitForTimeout(400);
          await c(page, 5, 's35-play');
          await passage(page, 5).locator('[data-control="edge:G1-Out"]').press('Enter');
        }
        await check(`[data-passage="${n}"]`, `slide ${n}`);
      }
      await page.goto(LAB);
      await page.locator('[data-control="lab-100"]').click();
      await check('[data-page="training-lab"]', 'lab');
    });
  }
});
