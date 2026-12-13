/**
 * Learning phase · How Neural Networks Learn · Stage 3 (ADR-132: five slides) and the Training Lab, in the built app.
 * Every number is compared with an independent engine computation made in the test (`Trainer`, `traceAll`): the
 * page's values must be the engine's, never constants.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { START_NETS } from '../../src/learn/learning/experiment';
import { traceAll } from '../../src/learn/learning/gradients';
import { DATASETS, PRESETS, startOf } from '../../src/learn/learning/lab';
import { Trainer, housesData, paramRefs, valueOf, withParam } from '../../src/learn/learning/train';
import { NOT_REACHABLE, reachable } from './stripped';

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
  3: ['s32p-apply', 's32p-f:grad'],
  4: ['s33-scn:large', 's33-run'],
  5: ['s34-try:large', 's34-step', 's34-step', 's34-step'],
  6: ['s35-phase:B', 's35-next', 's35-next', 's35-next'],
};

test('navigation: six passages in three sections; the Training Lab is no longer a destination', async ({
  page,
}) => {
  await page.goto(P(1));
  const bar = page.locator('[data-value="stage-bar"]');
  await expect(bar.locator('[data-stage="3"]')).toHaveAttribute('aria-current', 'step');
  await expect(page.locator('.p21-seg')).toHaveCount(6);
  const titles = [
    'Why do parameters need updating?',
    'How does gradient descent update parameters?',
    'How does gradient descent update parameters? (previous version)',
    'How does learning rate affect parameter updates?',
    'Exploring the learning-rate landscape',
    'Inside a complete learning iteration',
  ];
  for (let n = 1; n <= 6; n++) {
    if (n > 1) await page.locator('[data-control="p21-next"]').click();
    await expect(page.locator('[data-value="passage-count"]')).toContainText(`Passage ${n} of 6`);
    await expect(page.locator(`[data-passage="${n}"] h1`)).toHaveText(titles[n - 1]);
  }
  await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
  for (const s of ['Updating network parameters', 'Understanding learning rates', 'Watching a network learn'])
    await expect(page.locator('main')).toContainText(new RegExp(s, 'i'));
  // A slider only on the landscape (slide 5).
  for (const [n, k] of [
    [1, 0],
    [2, 0],
    [3, 0],
    [4, 0],
    [5, 1],
    [6, 0],
  ])
    await expect(passage(page, n).locator('input[type="range"]')).toHaveCount(k);
  await page.goto(P(7));
  await expect(page.locator('main')).toContainText(/not found/i);
  // ADR-141: the Training Lab is not offered anywhere, and its old address answers "not available".
  await page.goto(P(1));
  await expect(page.locator('a[href="#/learning/training-lab"]')).toHaveCount(0);
  await page.goto(LAB);
  await expect(page.locator('[data-page="not-available"]')).toBeVisible();
});

const lakh = (v: number) => `₹${fx(v, 2)} lakh`;
/** The landscape of slide 4, written out again here (independent of the page's module). */
const Lw = (w: number) => w ** 4 / 4 - w ** 2 + 0.3 * w + 2;
const dLw = (w: number) => w ** 3 - 2 * w + 0.3;

test('1: change a weight: the loss box is coloured by the engine’s result; the price chart can be inspected', async ({
  page,
}) => {
  await page.goto(P(1));
  const s = passage(page, 1);
  const box = s.locator('[data-value="s31-box"]');
  await expect(s.locator('[data-value="s31-box-L"]')).toHaveText(fx(L0));
  await expect(box).toHaveAttribute('data-state', 'same');
  await expect(s.locator('[data-value="s31-bars"] figcaption')).toHaveText(
    'Predicted vs Actual House Prices',
  );
  await expect(s.locator('[data-value="s31-bars"]')).toContainText('House price (₹ lakh)');
  await expect(s.locator('[data-value="s31-bars"]')).toContainText('House 1');
  const g1 = param('w:G1-Out');
  const states = new Set<string>();
  for (const v of [89, 89.5, 90.5, 91]) {
    await c(page, 1, `s31-w:${v}`);
    const e = ev(withParam(NET, g1, v));
    const st = e.L < L0 ? 'down' : e.L > L0 ? 'up' : 'same';
    states.add(st);
    await expect(s.locator('[data-value="s31-box-L"]')).toContainText(`${fx(L0)} → ${fx(e.L)}`);
    await expect(box).toHaveAttribute('data-state', st);
    await expect(s.locator('[data-value="s31-box-read"]')).toContainText(
      st === 'down' ? 'Loss decreased' : 'Loss increased',
    );
    await expect(s.locator('[data-value="edge-label-G1-Out"]')).toHaveText(fx(v, 2));
    // Bars and tooltips carry the latest engine values.
    for (let i = 0; i < 3; i++)
      expect(Number(await s.locator(`[data-value="s31-bars-bar-pred-${i}"]`).getAttribute('data-v'))).toBe(
        e.preds[i],
      );
  }
  expect(states).toEqual(new Set(['down', 'up']));
  // Hover a bar: its value. Hover a house: prediction, actual and absolute error.
  const e = ev(withParam(NET, g1, 91));
  await s.locator('[data-value="s31-bars-bar-actual-2"]').hover();
  await expect(s.locator('[data-value="s31-bars-tip"]')).toContainText(`House 3 · 210 m², 4 rooms`);
  await expect(s.locator('[data-value="s31-bars-tip"]')).toContainText(`Actual price: ${lakh(80)}`);
  await s.locator('[data-value="s31-bars-house-0"] .s3-hb-bg').hover({ position: { x: 8, y: 8 } });
  const tip = s.locator('[data-value="s31-bars-tip"]');
  await expect(tip).toContainText(`Prediction now: ${lakh(e.preds[0])}`);
  await expect(tip).toContainText(`Absolute error: ${lakh(Math.abs(e.preds[0] - 45))}`);
  await expect(s.locator('[data-value="s31-bars-house-0"]')).toHaveAttribute('data-on', 'true');
  // The same by keyboard focus.
  await page.mouse.move(0, 0);
  await s.locator('[data-value="s31-bars-house-1"]').focus();
  await expect(tip).toContainText(`House 2 · 140 m², 3 rooms`);
  await expect(tip).toContainText(`Actual price: ${lakh(60)}`);
  await s.locator('[data-value="s31-bars-bar-pred-1"]').focus();
  await expect(tip).toContainText(`Prediction now: ${lakh(e.preds[1])}`);
  // Another connection, selected on the network; then the original.
  await s.locator('[data-control="edge:H1-G1"]').press('Enter');
  await expect(s.locator('[data-value="s31-box-L"]')).toHaveText(fx(L0));
  const opt = s.locator('[data-control^="s31-w:"]').first();
  const v = Number((await opt.innerText()).trim());
  await opt.click();
  await expect(s.locator('[data-value="s31-box-L"]')).toContainText(
    fx(ev(withParam(NET, param('w:H1-G1'), v)).L),
  );
  await expect(s.locator('[data-value="s31-flow"]')).toHaveAttribute('data-on', 'true');
  await c(page, 1, 's31-reset');
  await expect(s.locator('[data-value="s31-box-L"]')).toHaveText(fx(L0));
  await expect(box).toHaveAttribute('data-state', 'same');
});

test('2: why gradient descent works; the update equation; applied on a large network, with predictions shown automatically', async ({
  page,
}) => {
  await page.goto(P(2));
  const s = passage(page, 2);
  await expect(s.locator('[data-value="s32-roles"]')).toContainText(
    'Backpropagation calculates gradients. Gradient descent uses those gradients to update weights and biases.',
  );
  await expect(s.locator('[data-value="s32-why"]')).toContainText('Decrease the parameter');
  // No house selection here: all three houses together.
  await expect(s.locator('[data-control^="s32-house:"]')).toHaveCount(0);
  // The large network is drawn wider than the default.
  const w = await s.locator('[data-value="s32-net"] svg').first().boundingBox();
  expect(w!.width).toBeGreaterThan(800);
  for (const id of ['w:A-H1', 'b:H1']) {
    await c(page, 2, `s32-p:${id}`);
    const p = param(id);
    const g = valueOf(p, first.grads);
    const w1 = valueOf(p, first.after);
    await expect(s.locator('[data-value="s32-v-old"]')).toHaveText(fx(valueOf(p, NET), 4));
    await expect(s.locator('[data-value="s32-v-grad"]')).toHaveText(fx(g));
    await expect(s.locator('[data-value="s32-v-eta"]')).toHaveText('0.0002');
    await expect(s.locator('[data-value="s32-v-new"]')).toHaveText('?');
    await expect(s.locator('[data-value="s32-box"]')).toHaveAttribute('data-state', 'same');
    await expect(s.locator('[data-value="s32-why"] tr[data-on]')).toContainText(
      g > 0 ? 'Positive' : 'Negative',
    );
    // Each factor answers its question, with the numbers.
    await c(page, 2, 's32-f:grad');
    const per = ev(NET).t.map((t) =>
      p.kind === 'w' ? t.back[p.layer].dw[p.j][p.i] : t.back[p.layer].db[p.j],
    );
    await expect(s.locator('[data-value="s32-explain"]')).toContainText(
      'how the loss changes with this parameter',
    );
    for (const x of per)
      await expect(s.locator('[data-value="s32-explain"]')).toContainText(Math.abs(x).toFixed(3));
    // ADR-135: each house's number traced through the network by the chain rule, then averaged.
    const gt = s.locator('[data-value="s32-gt"]');
    await expect(gt).toBeVisible();
    await expect(gt).toContainText('through G1');
    await expect(gt).toContainText('through G2');
    for (let i = 0; i < 3; i++) {
      await c(page, 2, `s32-gt-h:${i}`);
      await expect(gt).toHaveAttribute('data-house', String(i));
      await expect(s.locator(`[data-value="s32-gt-hg-${i}"]`)).toHaveText(fx(per[i]));
      // The result of the chain rule, with the engine's own back-propagated value beside it.
      await expect(s.locator('[data-value="s32-gt-eq-derive-result"]')).toContainText(fx(per[i]));
      await expect(s.locator('[data-value="s32-gt-eq-derive-engine"]')).toContainText(fx(per[i]));
      // The first factor, ∂Lᵢ/∂ŷ = 2(ŷ − y), from this house's forward pass.
      await c(page, 2, 's32-gt-eq-term:0:0');
      const t = ev(NET).t[i];
      await expect(s.locator('[data-value="s32-gt-eq-derive"]')).toContainText(fx(2 * (t.yhat - t.y)));
    }
    await expect(s.locator('[data-value="s32-gt-mean"]')).toContainText(fx(g));
    await c(page, 2, 's32-f:eta');
    await expect(s.locator('[data-value="s32-explain"]')).toContainText('controls the update size');
    await c(page, 2, 's32-f:old');
    await expect(s.locator('[data-value="s32-explain"]')).toContainText('starting');
    await c(page, 2, 's32-f:step');
    await expect(s.locator('[data-value="s32-explain"]')).toContainText('the amount of change');
    await expect(s.locator('[data-value="s32-explain"]')).toContainText(
      (-ETA * g).toFixed(4).replace(/0+$/, ''),
    );
    if (p.kind === 'w')
      await expect(s.locator('[data-value="s32-net"] [data-edge="A-H1"]').first()).toHaveClass(
        /p22-edge-selected/,
      );
    // Apply: the network animates to the engine's new value; predictions and loss appear on their own.
    await c(page, 2, 's32-apply');
    await expect(s.locator('[data-value="s32-v-new"]')).toContainText(w1.toFixed(4).replace('-', '−'));
    const e = ev(withParam(NET, p, w1));
    await expect(s.locator('[data-value="s32-box-L"]')).toContainText(`${fx(L0)} → ${fx(e.L)}`);
    await expect(s.locator('[data-value="s32-box"]')).toHaveAttribute('data-state', e.L < L0 ? 'down' : 'up');
    for (let i = 0; i < 3; i++) {
      expect(Number(await s.locator(`[data-value="s32-bars-bar-after-${i}"]`).getAttribute('data-v'))).toBe(
        e.preds[i],
      );
      expect(Number(await s.locator(`[data-value="s32-bars-bar-before-${i}"]`).getAttribute('data-v'))).toBe(
        ev(NET).preds[i],
      );
    }
    await expect(s.locator('[data-value="s32-all"]')).toContainText(`${fx(L0)} → ${fx(first.lossAfter)}`);
    await c(page, 2, 's32-before');
    await expect(s.locator('[data-value="s32-bars-bar-after-0"]')).toHaveCount(0);
  }
});

test('3: the previous version of slide 2, kept for comparison: the same engine update, with a house selector and table', async ({
  page,
}) => {
  await page.goto(P(3));
  const s = passage(page, 3);
  await expect(s.locator('[data-value="s32p-note"]')).toContainText('Previous version, for comparison');
  await expect(s.locator('[data-value="s32p-table"]')).toContainText(fx(L0));
  await expect(s.locator('[data-value="s32p-L1"]')).toHaveText('?');
  for (const id of ['w:A-H1', 'b:H1']) {
    const p = param(id);
    const after = withParam(NET, p, valueOf(p, first.after));
    const e = ev(after);
    await c(page, 3, `s32p-p:${id}`);
    await c(page, 3, 's32p-apply');
    await expect(s.locator('[data-value="s32p-L1"]')).toHaveText(fx(e.L));
    for (let i = 0; i < 3; i++)
      await expect(s.locator(`[data-value="s32p-y1-${i}"]`)).toHaveText(fx(e.preds[i], 2));
    await expect(s.locator('[data-value="s32p-all"]')).toContainText(fx(first.lossAfter));
  }
  // The house selector is still there in the previous version (it was removed from slide 2).
  await expect(s.locator('[data-control^="s32p-house"]').first()).toBeVisible();
  await c(page, 3, 's32p-before');
  await expect(s.locator('[data-value="s32p-L1"]')).toHaveText('?');
});

test('4: one learning rate at a time, trained live by the engine: one loss chart and a reading from the run', async ({
  page,
}) => {
  test.setTimeout(90_000);
  await page.goto(P(4));
  const s = passage(page, 4);
  const exp = s.locator('[data-value="s33-exp"]');
  // No network, no statistics panel, one chart.
  await expect(s.locator('.s3-live')).toHaveCount(0);
  await expect(s.locator('[data-value="s33-facts"]')).toHaveCount(0);
  await expect(s.locator('figure')).toHaveCount(1);
  await expect(s.locator('[data-value="s33-causal"] li')).toHaveCount(5);
  await expect(s.locator('[data-value="s33-chart"]')).toContainText('Loss L (MSE, log scale)');
  await expect(s.locator('[data-value="s33-chart"]')).toContainText('Iteration');
  // Nothing is drawn until the learner trains.
  await expect(exp).toHaveAttribute('data-state', 'idle');
  await expect(s.locator('[data-value="s33-chart"] [data-series]')).toHaveCount(0);
  const want: Record<string, { lr: number; kind: string; first: number }> = {
    small: { lr: 0.00001, kind: 'slow', first: 0.0028 },
    suitable: { lr: 0.0002, kind: 'effective', first: 0.0557 },
    large: { lr: 0.0004, kind: 'overshoot', first: 0.1115 },
  };
  let trained = 0;
  for (const [id, w] of Object.entries(want)) {
    await c(page, 4, `s33-scn:${id}`);
    await expect(exp).toHaveAttribute('data-run', id);
    await expect(s.locator('[data-value="s33-status"]')).toContainText(`η = ${w.lr}`);
    await c(page, 4, 's33-run');
    await expect(exp).toHaveAttribute('data-state', 'done', { timeout: 20_000 });
    trained++;
    const L = lossesOf(run(w.lr));
    // The drawn curve is the engine's run: 201 points, starting at L0, ending at the 200th recalculated loss.
    const read = s.locator('[data-value="s33-read"]');
    await expect(read).toHaveAttribute('data-kind', w.kind);
    await expect(read).toContainText(fx(w.first, 4));
    if (w.kind !== 'effective') await expect(read).toContainText(fx(L[ITERS]));
    else await expect(read).toContainText(`${fx(L0)} → ${fx(L[ITERS])}`);
    await expect(read).not.toContainText('diverge');
    const d = await s.locator(`[data-value="s33-chart"] [data-series="${id}"] path`).getAttribute('d');
    expect(d!.match(/[ML]/g)).toHaveLength(ITERS + 1);
    await expect(s.locator(`[data-value="s33-chart"] [data-series="${id}"]`)).toHaveAttribute(
      'data-on',
      'true',
    );
    // Earlier runs stay on the chart, faded, for comparison.
    await expect(s.locator('[data-value="s33-chart"] [data-series]')).toHaveCount(trained);
    await expect(s.locator('[data-control="s33-run"]')).toContainText('Train again');
  }
  await expect(s.locator('[data-value="s33-read"]')).toContainText('alternating');
  await expect(s.locator('[data-value="s33-chart"] [data-series="small"]')).not.toHaveAttribute(
    'data-on',
    'true',
  );
  // Switching back shows that run's reading without retraining.
  await c(page, 4, 's33-scn:small');
  await expect(exp).toHaveAttribute('data-state', 'done');
});

test('5: the illustrative landscape: η moves w along a fixed curve; start, pause, resume, step, reset; four behaviours', async ({
  page,
}) => {
  test.setTimeout(90_000);
  await page.goto(P(5));
  const s = passage(page, 5);
  await expect(s.locator('[data-value="s34-land"]')).toContainText('Illustrative mathematical landscape');
  await expect(s.locator('[data-value="s34-causal"] li')).toHaveCount(6);
  const curve = await s.locator('[data-value="s34-land"] .s3-curve').getAttribute('d');
  // Step by hand: every number is w − η L′(w) of the formula.
  await c(page, 5, 's34-try:suitable');
  let w = -2.2;
  for (let k = 1; k <= 3; k++) {
    await c(page, 5, 's34-step');
    const g = dLw(w);
    const w1 = w - 0.1 * g;
    await expect(s.locator('[data-value="s34-status"]')).toContainText(`Update ${k} of`);
    await expect(s.locator('[data-value="s34-w"]')).toHaveText(fx(w, 4));
    await expect(s.locator('[data-value="s34-L"]')).toHaveText(fx(Lw(w), 4));
    await expect(s.locator('[data-value="s34-g"]')).toHaveText(fx(g, 4));
    await expect(s.locator('[data-value="s34-d"]')).toHaveText(fx(-0.1 * g, 4));
    await expect(s.locator('[data-value="s34-wnew"]')).toHaveText(fx(w1, 4));
    await expect(s.locator('[data-value="s34-Lnew"]')).toHaveText(fx(Lw(w1), 4));
    w = w1;
  }
  // Inspect an earlier update.
  await c(page, 5, 's34-prev');
  await expect(s.locator('[data-value="s34-wnew"]')).toHaveText(
    fx(-2.2 - 0.1 * dLw(-2.2) - 0.1 * dLw(-2.2 - 0.1 * dLw(-2.2)), 4),
  );
  // Start, pause, resume, to the end.
  await c(page, 5, 's34-play');
  await expect(s.locator('[data-control="s34-play"]')).toHaveText(/Pause/);
  await c(page, 5, 's34-play');
  await expect(s.locator('[data-control="s34-play"]')).toHaveText(/Resume/);
  const paused = await s.locator('[data-value="s34-status"]').innerText();
  await page.waitForTimeout(700);
  await expect(s.locator('[data-value="s34-status"]')).toHaveText(paused);
  await c(page, 5, 's34-play');
  await expect(s.locator('[data-value="s34-reading"]')).toHaveAttribute('data-state', 'settled', {
    timeout: 15_000,
  });
  await expect(s.locator('[data-value="s34-reading"]')).toHaveAttribute('data-near', 'global');
  await expect(s.locator('[data-value="s34-reading"]')).toContainText('appropriately selected learning rate');
  // Reset.
  await c(page, 5, 's34-reset');
  await expect(s.locator('[data-value="s34-status"]')).toContainText('Update 0 of');
  await expect(s.locator('[data-value="s34-reading"]')).toHaveCount(0);
  // Another start: the local minimum.
  await c(page, 5, 's34-try:local');
  await c(page, 5, 's34-play');
  await expect(s.locator('[data-value="s34-reading"]')).toHaveAttribute('data-near', 'local', {
    timeout: 15_000,
  });
  await expect(s.locator('[data-value="s34-minnote"]')).toContainText('local minimum');
  // Large: oscillation, reported only after the run; never divergence.
  await c(page, 5, 's34-try:large');
  for (let k = 0; k < 100; k++) {
    const b = s.locator('[data-control="s34-step"]');
    if (await b.isDisabled()) break;
    await b.click();
  }
  await expect(s.locator('[data-value="s34-reading"]')).toHaveAttribute('data-state', 'oscillating');
  await expect(s.locator('[data-value="s34-reading"]')).toContainText('jump across a minimum');
  await expect(s.locator('[data-value="s34-reading"]')).not.toContainText('diverg');
  // Small: still moving after the maximum number of updates.
  await c(page, 5, 's34-try:small');
  for (let k = 0; k < 100; k++) await s.locator('[data-control="s34-step"]').click();
  await expect(s.locator('[data-value="s34-reading"]')).toHaveAttribute('data-state', 'moving');
  await expect(s.locator('[data-value="s34-reading"]')).toContainText('very small learning rate');
  // The slider changes η and the path; the curve never changes.
  await s.locator('[data-control="s34-slider"]').fill('150');
  await expect(s.locator('[data-value="s34-eta"]')).toContainText('η = ');
  expect(await s.locator('[data-value="s34-land"] .s3-curve').getAttribute('d')).toBe(curve);
});

test('6: one complete iteration — forward, loss, backpropagation, update, forward again — from the engine', async ({
  page,
}) => {
  test.setTimeout(90_000);
  await page.goto(P(6));
  const s = passage(page, 6);
  const status = s.locator('[data-value="s35-status"]');
  const t0 = ev(NET).t[0];
  // The animation runs on its own and follows the forward pass neuron by neuron.
  await c(page, 6, 's35-play');
  await expect(status).toContainText('Neuron H1', { timeout: 8000 });
  await expect(s.locator('[data-value="s35-nv-z"]')).toHaveText(fx(t0.layers[0].z[0]), { timeout: 8000 });
  await c(page, 6, 's35-play');
  await expect(s.locator('[data-control="s35-play"]')).toHaveText(/Resume/);
  // Selecting a connection on the network: its contribution w·x.
  await s.locator('[data-control="edge:R-H1"]').press('Enter');
  await expect(s.locator('[data-value="s35-explain"]')).toContainText(
    `${(-0.2 * 2).toFixed(3)}`.replace('-', '−').replace('−', '-'),
  );
  // Each neuron's weighted sum and activation, against the engine.
  await c(page, 6, 's35-phase:A');
  const names = ['H1', 'H2', 'G1', 'G2', 'Out'];
  for (let k = 0; k < 5; k++) {
    await c(page, 6, 's35-next');
    await expect(status).toContainText(`Neuron ${names[k]}`);
    const l = k < 2 ? 0 : k < 4 ? 1 : 2;
    const j = k === 4 ? 0 : k % 2;
    await expect(s.locator('[data-value="s35-nv-z"]')).toHaveText(fx(t0.layers[l].z[j]));
    if (k < 4) await expect(s.locator('[data-value="s35-nv-a"]')).toHaveText(fx(t0.layers[l].a[j]));
  }
  await c(page, 6, 's35-next');
  await expect(s.locator('[data-value="s35-loss0-L"]')).toHaveText(fx(L0));
  // Backpropagation: stage 4, a weight's gradient, then averaged over the houses.
  await c(page, 6, 's35-phase:B');
  for (let k = 0; k < 3; k++) await c(page, 6, 's35-next');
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
  await c(page, 6, 's35-phase:C');
  await expect(s.locator('[data-value="s35-upd-v-grad"]')).toHaveText(
    fx(valueOf(param('w:A-H1'), first.grads)),
  );
  await c(page, 6, 's35-next');
  await expect(s.locator('[data-value="s35-upd-v-new"]')).toContainText(
    valueOf(param('w:A-H1'), first.after).toFixed(4),
  );
  await expect(s.locator('[data-value="edge-label-A-H1"]')).toHaveText(
    `${valueOf(param('w:A-H1'), first.after) - 1.4 > 0 ? '+' : '−'}${Math.abs(valueOf(param('w:A-H1'), first.after) - 1.4).toFixed(4)}`,
  );
  // Forward again with the updated parameters; the comparison.
  await c(page, 6, 's35-phase:D');
  const t1 = ev(first.after).t[0];
  await expect(s.locator('[data-value="s35-nv-z"]')).toHaveText(fx(t1.layers[0].z[0]));
  for (let k = 0; k < 5; k++) await c(page, 6, 's35-next');
  await expect(s.locator('[data-value="s35-loss1-L"]')).toHaveText(fx(first.lossAfter));
  await c(page, 6, 's35-next');
  await expect(s.locator('[data-value="s35-L1"]')).toHaveText(fx(first.lossAfter));
  const e1 = ev(first.after);
  for (let i = 0; i < 3; i++)
    await expect(s.locator(`[data-value="s35-y1-${i}"]`)).toHaveText(fx(e1.preds[i], 2));
  await expect(s.locator('[data-value="s35-verdict"]')).toContainText('lowered the loss');
  await expect(s.locator('[data-value="s35-cycle"]')).toContainText('Gradient descent');
  // Replay starts again at the beginning.
  await c(page, 6, 's35-replay');
  await expect(status).toContainText('A · Forward propagation');
});

test('Training Lab: presets, steps, a learning-rate change, kept runs, reset, and independent runs', async ({
  page,
}) => {
  test.skip(!reachable(LAB), NOT_REACHABLE);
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
  await expect(passage(page, 1).locator('[data-value="s31-box-L"]')).toHaveText(fx(L0));
});

test('accessibility of every Stage 3 slide and the Training Lab after interaction, both themes', async ({
  page,
}) => {
  test.setTimeout(180_000);
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    for (let n = 1; n <= 6; n++) {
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
    if (!reachable(LAB)) continue; // the Training Lab is not a destination (ADR-141)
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
        for (const k of ACT[n]) await c(page, n, k);
        await check(`[data-passage="${n}"]`, `slide ${n}`);
      }
      if (!reachable(LAB)) return; // the Training Lab is not a destination (ADR-141)
      await page.goto(LAB);
      await page.locator('[data-control="lab-100"]').click();
      await check('[data-page="training-lab"]', 'lab');
    });
  }
});
