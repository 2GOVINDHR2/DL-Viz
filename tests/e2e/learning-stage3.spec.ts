/**
 * Learning phase · How Neural Networks Learn · Stage 3 (ADR-132: five slides) and the Training Lab, in the built app.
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
const ETA = 0.0002;
const ITERS = 200;
const param = (id: string) => paramRefs().find((p) => p.id === id)!;
const ev = (layers: typeof NET) => {
  const t = traceAll(layers, DATA.xs, DATA.ys);
  return { t, preds: t.map((x) => x.yhat), L: t.reduce((a, x) => a + x.loss, 0) / t.length };
};
const L0 = ev(NET).L;
const first = new Trainer(NET, DATA, ETA).step()!;
const c = (page: Page, n: number, k: string) =>
  passage(page, n).locator(`[data-control="${k}"]`).first().click();
const lossesOf = (t: Trainer) => [...t.history.map((h) => h.loss), t.history[t.history.length - 1].lossAfter];
const run = (lr: number) => {
  const t = new Trainer(NET, DATA, lr);
  t.run(ITERS);
  return t;
};
/** Long runs: Node's and Chromium's Math.exp can differ in the last bit, so compare to a relative tolerance. */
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
/** Interactions that put each slide in a representative state (accessibility and layout checks). */
const ACT: Record<number, string[]> = {
  1: ['s31-w:89'],
  2: ['s32-apply', 's32-f:grad'],
  3: [],
  4: ['s34-run:A', 's34-add'],
  5: ['s35-phase:B', 's35-next', 's35-next', 's35-next'],
};

test('navigation: five passages in three sections; the Training Lab apart', async ({ page }) => {
  await page.goto(P(1));
  const bar = page.locator('[data-value="stage-bar"]');
  await expect(bar.locator('[data-stage="3"]')).toHaveAttribute('aria-current', 'step');
  await expect(page.locator('.p21-seg')).toHaveCount(5);
  const titles = [
    'Why do parameters need updating?',
    'How does gradient descent update parameters?',
    'How does learning rate affect parameter updates?',
    'Experimenting with learning rates',
    'Inside a complete learning iteration',
  ];
  for (let n = 1; n <= 5; n++) {
    if (n > 1) await page.locator('[data-control="p21-next"]').click();
    await expect(page.locator('[data-value="passage-count"]')).toContainText(`Passage ${n} of 5`);
    await expect(page.locator(`[data-passage="${n}"] h1`)).toHaveText(titles[n - 1]);
  }
  await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
  for (const s of ['Updating network parameters', 'Understanding learning rates', 'Watching a network learn'])
    await expect(page.locator('main')).toContainText(new RegExp(s, 'i'));
  // Sliders only where the learning rate is the experiment (slides 3 and 4).
  for (const [n, k] of [
    [1, 0],
    [2, 0],
    [3, 1],
    [4, 1],
    [5, 0],
  ])
    await expect(passage(page, n).locator('input[type="range"]')).toHaveCount(k);
  await page.goto(P(6));
  await expect(page.locator('main')).toContainText(/not found/i);
  await page.goto(P(1));
  await page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Training Lab' }).click();
  await expect(page).toHaveURL(/training-lab$/);
  await expect(page.locator('.p21-seg')).toHaveCount(0);
});

test('1: select a connection, change its weight: predictions and loss recalculated; the original kept', async ({
  page,
}) => {
  await page.goto(P(1));
  const s = passage(page, 1);
  await expect(s.locator('[data-value="s31-L"]')).toHaveText(fx(L0));
  const g1 = param('w:G1-Out');
  for (const v of [89, 91]) {
    await c(page, 1, `s31-w:${v}`);
    const e = ev(withParam(NET, g1, v));
    await expect(s.locator('[data-value="s31-L"]')).toContainText(`${fx(L0)} → ${fx(e.L)}`);
    await expect(s.locator('[data-value="s31-read"]')).toContainText(e.L < L0 ? 'falls' : 'rises');
    await expect(s.locator('[data-value="edge-label-G1-Out"]')).toHaveText(`${v}.00`);
    const label = await s.locator('[data-value="s31-bars"] svg').getAttribute('aria-label');
    e.preds.forEach((y, i) =>
      expect(label).toContain(
        `prediction ${fx(y, 2)}, target ${HOUSES[i].actual}, original ${fx(ev(NET).preds[i], 2)}`,
      ),
    );
  }
  // Another connection, selected on the network.
  await s.locator('[data-control="edge:H1-G1"]').press('Enter');
  await expect(s.locator('[data-value="s31-L"]')).toHaveText(fx(L0));
  await expect(s.locator('[data-control="edge:H1-G1"]')).toHaveAttribute('aria-pressed', 'true');
  const opt = s.locator('[data-control^="s31-w:"]').first();
  const v = Number((await opt.innerText()).trim());
  await opt.click();
  const e = ev(withParam(NET, param('w:H1-G1'), v));
  await expect(s.locator('[data-value="s31-L"]')).toContainText(fx(e.L));
  await expect(s.locator('[data-value="s31-flow"]')).toHaveAttribute('data-on', 'true');
  await c(page, 1, 's31-reset');
  await expect(s.locator('[data-value="s31-L"]')).toHaveText(fx(L0));
});

test('2: the update equation for a weight and a bias; every factor selectable; the update applied', async ({
  page,
}) => {
  await page.goto(P(2));
  const s = passage(page, 2);
  for (const id of ['w:A-H1', 'b:H1']) {
    await c(page, 2, `s32-p:${id}`);
    const p = param(id);
    const g = valueOf(p, first.grads);
    const w1 = valueOf(p, first.after);
    await expect(s.locator('[data-value="s32-v-old"]')).toHaveText(fx(valueOf(p, NET), 4));
    await expect(s.locator('[data-value="s32-v-grad"]')).toHaveText(fx(g));
    await expect(s.locator('[data-value="s32-v-eta"]')).toHaveText('0.0002');
    await expect(s.locator('[data-value="s32-v-new"]')).toHaveText('?');
    // The gradient: the mean of the three houses' gradients, from backpropagation.
    await c(page, 2, 's32-f:grad');
    const per = ev(NET).t.map((t) =>
      p.kind === 'w' ? t.back[p.layer].dw[p.j][p.i] : t.back[p.layer].db[p.j],
    );
    for (const x of per)
      await expect(s.locator('[data-value="s32-explain"]')).toContainText(Math.abs(x).toFixed(3));
    // The network highlights the parameter (and the loss, for the gradient).
    if (p.kind === 'w')
      await expect(s.locator('[data-value="s32-net"] [data-edge="A-H1"]').first()).toHaveClass(
        /p22-edge-selected/,
      );
    await c(page, 2, 's32-f:step');
    await expect(s.locator('[data-value="s32-explain"]')).toContainText(
      (-ETA * g).toFixed(4).replace(/0+$/, ''),
    );
    await c(page, 2, 's32-apply');
    await expect(s.locator('[data-value="s32-v-new"]')).toContainText(w1.toFixed(4).replace('-', '−'));
    const e = ev(withParam(NET, p, w1));
    await expect(s.locator('[data-value="s32-L1"]')).toHaveText(fx(e.L));
    for (let i = 0; i < 3; i++)
      await expect(s.locator(`[data-value="s32-y1-${i}"]`)).toHaveText(fx(e.preds[i], 2));
    await expect(s.locator('[data-value="s32-all"]')).toContainText(`${fx(L0)} → ${fx(first.lossAfter)}`);
    await c(page, 2, 's32-before');
  }
});

test('3: the learning-rate slider changes the step, not the gradient; network and loss follow', async ({
  page,
}) => {
  await page.goto(P(3));
  const s = passage(page, 3);
  const p = param('w:R-H1');
  const g = valueOf(p, first.grads);
  const slider = s.locator('[data-control="s33-slider"]');
  for (const pos of [0, 120, 200]) {
    await slider.fill(String(pos));
    const lr = Number(
      Math.exp(Math.log(0.00001) + ((Math.log(0.001) - Math.log(0.00001)) * pos) / 200).toPrecision(2),
    );
    await expect(s.locator('[data-value="s33-eta"]')).toHaveText(`η = ${lr}`);
    await expect(s.locator('[data-value="s33-g"]')).toContainText(fx(g));
    const w1 = -0.2 - lr * g;
    await expect(s.locator('[data-value="s33-step"]')).toHaveText(fx(w1 + 0.2, 4));
    const e = ev(withParam(NET, p, w1));
    await expect(s.locator('[data-value="s33-result"]')).toContainText(`${fx(L0)} → ${fx(e.L)}`);
    const gNew = e.t.reduce((a, t) => a + t.back[p.layer].dw[p.j][p.i], 0) / 3;
    await expect(s.locator('[data-value="s33-gnew"]')).toContainText(fx(gNew));
    await expect(s.locator('[data-value="s33-read"]')).toContainText(
      e.L > L0 ? 'Too far' : pos === 0 ? 'short step' : /useful|Past/,
    );
    await expect(s.locator('[data-value="edge-label-R-H1"]')).toHaveText(fx(w1, 2));
  }
});

test('4: up to three independent runs; locked runs unchanged by new ones; remove', async ({ page }) => {
  test.setTimeout(60_000);
  await page.goto(P(4));
  const s = passage(page, 4);
  await expect(s.locator('[data-control="s34-add"]')).toBeDisabled();
  await c(page, 4, 's34-run:A');
  const a = run(0.0001);
  await expect(s.locator('[data-value="s34-end-A"]')).toHaveText(fx(lossesOf(a)[ITERS]));
  await expect(s.locator('[data-value="s34-read-A"]')).toContainText('fell at every iteration');
  await c(page, 4, 's34-add');
  await s.locator('[data-control="s34-B-slider"]').fill('160');
  const lrB = Number(
    s.locator('[data-value="s34-B-eta"]') &&
      (await s.locator('[data-value="s34-B-eta"]').innerText()).replace('η = ', ''),
  );
  await c(page, 4, 's34-run:B');
  const b = run(lrB);
  await near(s.locator('[data-value="s34-end-B"]'), lossesOf(b)[ITERS]);
  // A is unchanged.
  await expect(s.locator('[data-value="s34-end-A"]')).toHaveText(fx(lossesOf(a)[ITERS]));
  await c(page, 4, 's34-add');
  await c(page, 4, 's34-run:C');
  await expect(s.locator('[data-control="s34-add"]')).toHaveCount(0);
  await expect(s.locator('[data-value="s34-chart"] svg').first()).toBeVisible();
  await expect(s.locator('[data-value="s34-summary"] tbody tr')).toHaveCount(3);
  await c(page, 4, 's34-remove:A');
  await expect(s.locator('[data-value="s34-summary"] tbody tr')).toHaveCount(2);
  await near(s.locator('[data-value="s34-end-B"]'), lossesOf(b)[ITERS]);
  // No network and no parameter table on this slide.
  await expect(s.locator('.s3-live')).toHaveCount(0);
});

test('5: one complete iteration — forward, loss, backpropagation, update, forward again — from the engine', async ({
  page,
}) => {
  test.setTimeout(90_000);
  await page.goto(P(5));
  const s = passage(page, 5);
  const status = s.locator('[data-value="s35-status"]');
  const t0 = ev(NET).t[0];
  // The animation runs on its own and follows the forward pass neuron by neuron.
  await c(page, 5, 's35-play');
  await expect(status).toContainText('Neuron H1', { timeout: 8000 });
  await expect(s.locator('[data-value="s35-nv-z"]')).toHaveText(fx(t0.layers[0].z[0]), { timeout: 8000 });
  await c(page, 5, 's35-play');
  await expect(s.locator('[data-control="s35-play"]')).toHaveText(/Resume/);
  // Selecting a connection on the network: its contribution w·x.
  await s.locator('[data-control="edge:R-H1"]').press('Enter');
  await expect(s.locator('[data-value="s35-explain"]')).toContainText(
    `${(-0.2 * 2).toFixed(3)}`.replace('-', '−').replace('−', '-'),
  );
  // Each neuron's weighted sum and activation, against the engine.
  await c(page, 5, 's35-phase:A');
  const names = ['H1', 'H2', 'G1', 'G2', 'Out'];
  for (let k = 0; k < 5; k++) {
    await c(page, 5, 's35-next');
    await expect(status).toContainText(`Neuron ${names[k]}`);
    const l = k < 2 ? 0 : k < 4 ? 1 : 2;
    const j = k === 4 ? 0 : k % 2;
    await expect(s.locator('[data-value="s35-nv-z"]')).toHaveText(fx(t0.layers[l].z[j]));
    if (k < 4) await expect(s.locator('[data-value="s35-nv-a"]')).toHaveText(fx(t0.layers[l].a[j]));
  }
  await c(page, 5, 's35-next');
  await expect(s.locator('[data-value="s35-loss0-L"]')).toHaveText(fx(L0));
  // Backpropagation: stage 4, a weight's gradient, then averaged over the houses.
  await c(page, 5, 's35-phase:B');
  for (let k = 0; k < 3; k++) await c(page, 5, 's35-next');
  await expect(status).toContainText('Weight and bias gradients');
  await s.locator('[data-control="edge:H1-G1"]').press('Enter');
  const pw = param('w:H1-G1');
  await expect(s.locator('[data-value="s35-bp-derive-engine"]')).toContainText(fx(t0.back[1].dw[0][0]));
  await expect(s.locator('[data-value="s35-mean-math"]')).toContainText(valueOf(pw, first.grads).toFixed(3));
  // A bias: ∂L/∂b = ∂L/∂z × 1.
  await s.getByRole('button', { name: /^Neuron G2/ }).click();
  await expect(s.locator('[data-value="s35-mean-math"]')).toContainText(
    Math.abs(valueOf(param('b:G2'), first.grads)).toFixed(3),
  );
  // Gradient descent: the update of the selected parameter, then all of them.
  await c(page, 5, 's35-phase:C');
  await expect(s.locator('[data-value="s35-upd-v-grad"]')).toHaveText(
    fx(valueOf(param('w:A-H1'), first.grads)),
  );
  await c(page, 5, 's35-next');
  await expect(s.locator('[data-value="s35-upd-v-new"]')).toContainText(
    valueOf(param('w:A-H1'), first.after).toFixed(4),
  );
  await expect(s.locator('[data-value="edge-label-A-H1"]')).toHaveText(
    `${valueOf(param('w:A-H1'), first.after) - 1.4 > 0 ? '+' : '−'}${Math.abs(valueOf(param('w:A-H1'), first.after) - 1.4).toFixed(4)}`,
  );
  // Forward again with the updated parameters; the comparison.
  await c(page, 5, 's35-phase:D');
  const t1 = ev(first.after).t[0];
  await expect(s.locator('[data-value="s35-nv-z"]')).toHaveText(fx(t1.layers[0].z[0]));
  for (let k = 0; k < 5; k++) await c(page, 5, 's35-next');
  await expect(s.locator('[data-value="s35-loss1-L"]')).toHaveText(fx(first.lossAfter));
  await c(page, 5, 's35-next');
  await expect(s.locator('[data-value="s35-L1"]')).toHaveText(fx(first.lossAfter));
  const e1 = ev(first.after);
  for (let i = 0; i < 3; i++)
    await expect(s.locator(`[data-value="s35-y1-${i}"]`)).toHaveText(fx(e1.preds[i], 2));
  await expect(s.locator('[data-value="s35-verdict"]')).toContainText('lowered the loss');
  await expect(s.locator('[data-value="s35-cycle"]')).toContainText('Gradient descent');
  // Replay starts again at the beginning.
  await c(page, 5, 's35-replay');
  await expect(status).toContainText('A · Forward propagation');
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
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    for (let n = 1; n <= 5; n++) {
      await page.goto(P(n));
      await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
      for (const k of ACT[n]) await c(page, n, k);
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
      for (let n = 1; n <= 5; n++) {
        await page.goto(P(n));
        await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
        for (const k of ACT[n]) await c(page, n, k);
        await check(`[data-passage="${n}"]`, `slide ${n}`);
      }
      await page.goto(LAB);
      await page.locator('[data-control="lab-100"]').click();
      await check('[data-page="training-lab"]', 'lab');
    });
  }
});
