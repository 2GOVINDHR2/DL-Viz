/**
 * Learning phase · How Neural Networks Learn · Stage 3 (ADR-129) and the Training Lab, in the built app. Every number
 * is compared with an independent engine computation in the test (`Trainer`, `traceHouse`): the page's values must be
 * the engine's, never constants.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { HOUSES, START_NETS } from '../../src/learn/learning/experiment';
import { traceHouse } from '../../src/learn/learning/gradients';
import { DATASETS, PRESETS, startOf } from '../../src/learn/learning/lab';
import { Trainer, housesData, paramRefs, valueOf, withParam } from '../../src/learn/learning/train';

const P = (n: number) => `/#/learning/how-networks-learn/stage-3/${n}`;
const LAB = '/#/learning/training-lab';
const passage = (page: Page, n: number) => page.locator(`[data-passage="${n}"]`);
const fx = (v: number, d = 3) => {
  const s = v.toFixed(d);
  return (/^-0\.?0*$/.test(s) ? s.slice(1) : s).replace('-', '−');
};
const sx = (v: number, d = 3) => (v > 0 ? `+${fx(v, d)}` : fx(v, d));
const NET = START_NETS.n2221;
const H0 = HOUSES[0];
const param = (id: string) => paramRefs().find((p) => p.id === id)!;
const c = (page: Page, n: number, k: string) =>
  passage(page, n).locator(`[data-control="${k}"]`).first().click();
const edge = (page: Page, n: number, id: string) =>
  passage(page, n).locator(`[data-control="edge:${id}"]`).press('Enter');

test('navigation: Stage 3 in the stage bar, fourteen passages in five sections; the Training Lab apart', async ({
  page,
}) => {
  await page.goto(P(1));
  const bar = page.locator('[data-value="stage-bar"]');
  await expect(bar.locator('[data-stage="3"]')).toHaveAttribute('aria-current', 'step');
  await expect(bar.locator('[data-stage="2"] a')).toHaveAttribute('href', /stage-2\/1$/);
  await expect(page.locator('.p21-seg')).toHaveCount(14);
  for (let n = 2; n <= 14; n++) {
    await page.locator('[data-control="p21-next"]').click();
    await expect(page.locator('[data-value="passage-count"]')).toContainText(`Passage ${n} of 14`);
  }
  await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
  await page.goto(P(15));
  await expect(page.locator('main')).toContainText(/not found/i);
  // The Training Lab is its own page, reached from the main navigation, not a passage of Stage 3.
  await page.goto(P(1));
  await page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Training Lab' }).click();
  await expect(page).toHaveURL(/training-lab$/);
  await expect(page.locator('[data-page="training-lab"] h1')).toHaveText('Training Lab');
  await expect(page.locator('.p21-seg')).toHaveCount(0);
});

test('1: one weight changed on a copy; original and modified side by side, from the engine', async ({
  page,
}) => {
  await page.goto(P(1));
  const s = passage(page, 1);
  const t0 = traceHouse(NET, H0);
  await c(page, 1, 's31-w:87');
  const t1 = traceHouse(withParam(NET, param('w:G1-Out'), 87), H0);
  await expect(s.locator('[data-value="s31-y0"]')).toHaveText(fx(t0.yhat));
  await expect(s.locator('[data-value="s31-L0"]')).toHaveText(fx(t0.loss));
  await expect(s.locator('[data-value="s31-y1"]')).toHaveText(fx(t1.yhat));
  await expect(s.locator('[data-value="s31-L1"]')).toHaveText(fx(t1.loss));
  await expect(s.locator('[data-value="s31-dL"]')).toHaveText(sx(t1.loss - t0.loss));
  await expect(s.locator('[data-value="edge-label-G1-Out"]')).toHaveText('87.00');
  await c(page, 1, 's31-w:93');
  const t2 = traceHouse(withParam(NET, param('w:G1-Out'), 93), H0);
  await expect(s.locator('[data-value="s31-L1"]')).toHaveText(fx(t2.loss));
  // The original column did not move.
  await expect(s.locator('[data-value="s31-L0"]')).toHaveText(fx(t0.loss));
  await expect(s.locator('[data-value="closing"]')).toBeVisible();
});

test('2: the gradient’s sign; predicted ΔL = ∂L/∂w·Δw against the actual change, for both signs', async ({
  page,
}) => {
  await page.goto(P(2));
  const s = passage(page, 2);
  const t0 = traceHouse(NET, H0);
  for (const [id, g, d] of [
    ['w:G1-Out', t0.back[2].dw[0][0], 3],
    ['w:A-H2', t0.back[0].dw[1][0], 0.03],
  ] as const) {
    await c(page, 2, `s32-p:${id}`);
    await expect(s.locator('[data-value="s32-grad"]')).toContainText(fx(g));
    await expect(s.locator('[data-value="s32-rule"]')).toContainText(
      g > 0 ? 'raising w raises L' : 'raising w lowers L',
    );
    const w0 = valueOf(param(id), NET);
    const actual = traceHouse(withParam(NET, param(id), w0 + d), H0).loss - t0.loss;
    await expect(s.locator(`[data-value="s32-pred:${d}"]`)).toContainText(`= ${sx(g * d)}`);
    await expect(s.locator(`[data-value="s32-act:${d}"]`)).toHaveText(sx(actual));
    await c(page, 2, `s32-d:${-d}`);
    await c(page, 2, `s32-d:${d}`);
  }
  await expect(s.locator('[data-value="closing"]')).toBeVisible();
});

test('3: the rule derived line by line; the worked example’s numbers', async ({ page }) => {
  await page.goto(P(3));
  const s = passage(page, 3);
  for (let i = 0; i < 3; i++) await c(page, 3, 's33-next');
  await expect(s.locator('[data-value="s33-line-4"]')).toHaveAttribute(
    'aria-label',
    'wnew = wold − η · ∂L/∂w',
  );
  // Each line lights its step on the zoomed curve: the step, the tangent, the direction, the new point.
  for (const part of ['step', 'tangent', 'dir', 'after'])
    await expect(s.locator(`[data-value="s33-plot-${part}"]`)).toHaveCount(1);
  const g = traceHouse(NET, H0).back[2].dw[0][0];
  const w1 = 90 - 0.0001 * g;
  await expect(s.locator('[data-value="s33-sub"]')).toContainText(fx(w1, 6));
  const actual = traceHouse(withParam(NET, param('w:G1-Out'), w1), H0).loss - traceHouse(NET, H0).loss;
  expect(Math.abs(actual - -0.0001 * g * g)).toBeLessThan(1e-5);
});

test('4–5: θ and ∇θL; the table and the network select the same parameter, both ways', async ({ page }) => {
  await page.goto(P(5));
  const s = passage(page, 5);
  const it = new Trainer(NET, housesData([H0]), 0.0001).step()!;
  for (const p of paramRefs()) {
    await expect(s.locator(`[data-value="s35-g-${p.id}"]`)).toHaveText(fx(valueOf(p, it.grads)));
    await expect(s.locator(`[data-value="s35-new-${p.id}"]`)).toHaveText(fx(valueOf(p, it.after), 6));
  }
  await edge(page, 5, 'H1-G2');
  await expect(s.locator('tr[data-row="w:H1-G2"]')).toHaveClass(/s3-row-on/);
  await s.getByText('All 15 parameters: value, gradient, value after one update').click();
  await c(page, 5, 's35-row:w:A-H1');
  await expect(s.locator('[data-control="edge:A-H1"]')).toHaveAttribute('aria-pressed', 'true');
  await c(page, 5, 's35-row:b:G2');
  await expect(s.locator('[data-neuron="G2"]')).toHaveAttribute('aria-pressed', 'true');
  await s.locator('[data-neuron="H1"]').press('Enter');
  await expect(s.locator('tr[data-row="b:H1"]')).toHaveClass(/s3-row-on/);
  await page.goto(P(4));
  await expect(passage(page, 4).locator('[data-value="s34-g-w:A-H1"]')).toHaveText(fx(it.grads[0].w[0][0]));
});

test('6: one complete step in seven phases; start, pause, resume, step; the new loss and gradients', async ({
  page,
}) => {
  await page.goto(P(6));
  const s = passage(page, 6);
  const it = new Trainer(NET, housesData([H0]), 0.0001).step()!;
  const t1 = traceHouse(it.after, H0);
  await c(page, 6, 's36-play');
  await expect(s.locator('[data-value="s36-phase"]')).toContainText('2/7', { timeout: 6000 });
  await c(page, 6, 's36-play');
  const held = await s.locator('[data-value="s36-phase"]').textContent();
  await page.waitForTimeout(3200);
  await expect(s.locator('[data-value="s36-phase"]')).toHaveText(held!);
  while (!(await s.locator('[data-value="s36-phase"]').textContent())!.startsWith('5/7'))
    await c(page, 6, 's36-next');
  for (const p of paramRefs())
    await expect(s.locator(`[data-value="s36-new-${p.id}"]`)).toHaveText(fx(valueOf(p, it.after), 6));
  await c(page, 6, 's36-next');
  await c(page, 6, 's36-next');
  await expect(s.locator('[data-value="s36-body"]')).toContainText(fx(t1.loss));
  await expect(s.locator('[data-value="s36-g1-w:A-H1"]')).toHaveText(fx(t1.back[0].dw[0][0]));
  expect(it.lossAfter).toBeCloseTo(t1.loss, 10);
  await c(page, 6, 's36-restart');
  await expect(s.locator('[data-value="s36-phase"]')).toContainText('1/7');
});

test('7: before and after one update; at η = 0.0005 the same step overshoots', async ({ page }) => {
  await page.goto(P(7));
  const s = passage(page, 7);
  for (const lr of [0.0001, 0.0005]) {
    await c(page, 7, `s37-lr:${lr}`);
    const it = new Trainer(NET, housesData([H0]), lr).step()!;
    await expect(s.locator('[data-value="s37-L0"]')).toHaveText(fx(it.loss));
    await expect(s.locator('[data-value="s37-L1"]')).toHaveText(fx(it.lossAfter));
    await expect(s.locator('[data-value="s37-verdict"]')).toContainText(
      it.lossAfter > it.loss ? 'went up' : 'went down',
    );
  }
});

test('8–9: three learning rates from one start; the curves, an iteration, a trajectory; what they show', async ({
  page,
}) => {
  test.setTimeout(90_000);
  await page.goto(P(8));
  const s = passage(page, 8);
  await c(page, 8, 's38-run');
  await expect(s.locator('[data-value="s38-chart"]')).toBeVisible({ timeout: 20_000 });
  const runs = [0.00002, 0.0002, 0.0004].map((lr) => {
    const t = new Trainer(NET, housesData(), lr);
    t.run(200);
    return t;
  });
  await c(page, 8, 's38-k:50');
  for (const [i, t] of runs.entries())
    await expect(s.locator(`[data-value="s38-L-${i}"]`)).toHaveText(fx(t.history[50].loss));
  await s.getByText('Weight trajectory: how one parameter moves in each run').click();
  await s.locator('[data-value="s38-trajectory"] [data-control="edge:A-H1"]').press('Enter');
  await expect(s.locator('[data-value="s38-traj-table"]')).toContainText(
    fx(runs[1].history[50].before[0].w[0][0], 4),
  );

  await page.locator('[data-control="p21-next"]').click();
  const b = passage(page, 9);
  const rises = (t: Trainer) => {
    const L = [...t.history.map((h) => h.loss), t.history.at(-1)!.lossAfter];
    return L.filter((v, i) => i > 0 && v > L[i - 1]).length;
  };
  for (const [i, t] of runs.entries())
    await expect(b.locator(`[data-value="s39-ups-${i}"]`)).toContainText(String(rises(t)));
  await expect(b.locator('[data-value="s39-reading-2"]')).toContainText('overshot');
  await c(page, 9, 's39-more');
  await expect(b.locator('[data-value="s39-flat"]')).toContainText('mean target 61.67');
  await expect(b.locator('[data-value="s39-diverge"]')).toContainText('after 40 iterations');
});

test('10: changing η while training affects later updates only; reset starts again', async ({ page }) => {
  await page.goto(P(10));
  const s = passage(page, 10);
  for (let i = 0; i < 3; i++) await c(page, 10, 's310-step');
  await c(page, 10, 's310-lr:0.0004');
  for (let i = 0; i < 2; i++) await c(page, 10, 's310-step');
  const t = new Trainer(NET, housesData(), 0.0002);
  t.run(3);
  t.setLr(0.0004);
  t.run(2);
  await expect(s.locator('[data-value="s310-status"]')).toContainText(
    `iteration 5 · η = 0.0004 · L = ${fx(t.history[4].lossAfter)}`,
  );
  await expect(s.locator('[data-value="s310-changes"]')).toContainText('iteration 3 (0.0002 → 0.0004)');
  await c(page, 10, 's310-play');
  await page.waitForTimeout(700);
  await c(page, 10, 's310-play');
  await c(page, 10, 's310-reset');
  await expect(s.locator('[data-value="s310-status"]')).toContainText('iteration 0');
});

test('11: the complete network, iteration by iteration; inspect an earlier iteration without losing the run', async ({
  page,
}) => {
  await page.goto(P(11));
  const s = passage(page, 11);
  const t = new Trainer(NET, housesData(), 0.0002);
  t.run(12);
  await c(page, 11, 's411-phase');
  await expect(s.locator('[data-value="s411-L"]')).toContainText(fx(t.history[0].loss));
  await c(page, 11, 's411-phase');
  await expect(s.locator('[data-value="s411-mean"]')).toContainText(fx(t.history[0].grads[2].w[0][0]));
  await c(page, 11, 's411-phase');
  await expect(s.locator('[data-value="s411-new-w:G1-Out"]')).toHaveText(
    fx(t.history[0].after[2].w[0][0], 5),
  );
  await c(page, 11, 's411-iter');
  await c(page, 11, 's411-iter');
  await expect(s.locator('[data-value="s411-where"]')).toContainText('Iteration 2');
  await c(page, 11, 's411-ten');
  await expect(s.locator('[data-value="s411-count"]')).toContainText('12 iterations run');
  await c(page, 11, 's411-prev');
  await expect(s.locator('[data-value="s411-next"]')).toContainText(fx(t.history[10].loss));
  await expect(s.locator('[data-value="s411-next"]')).toContainText(fx(t.history[10].lossAfter));
  await expect(s.locator('[data-value="s411-count"]')).toContainText('12 iterations run');
  await c(page, 11, 's411-play');
  await expect(s.locator('[data-value="s411-where"]')).toContainText('Forward', { timeout: 5000 });
  await c(page, 11, 's411-play');
});

test('12–14: one run read three ways — loss, parameters, predictions', async ({ page }) => {
  test.setTimeout(60_000);
  const t = new Trainer(NET, housesData(), 0.0002);
  t.run(1000);
  await page.goto(P(12));
  const a = passage(page, 12);
  for (const k of [0, 10, 100, 600])
    await expect(a.locator(`[data-value="s512-L-${k}"]`)).toHaveText(fx(k < 1000 ? t.history[k].loss : 0));
  await expect(a.locator('[data-value="s512-later"]')).toContainText('rose on');
  await page.goto(P(13));
  const b = passage(page, 13);
  await c(page, 13, 's513-k:100');
  await expect(b.locator('[data-value="s513-v-100"]')).toHaveText(fx(t.history[100].before[2].w[0][0], 4));
  const p = param('w:G1-Out');
  await expect(b.locator('[data-value="s513-sum"]')).toContainText(
    sx(valueOf(p, t.history[600].before) - valueOf(p, NET), 4),
  );
  await page.goto(P(14));
  const d = passage(page, 14);
  await c(page, 14, 's514-k:600');
  for (let i = 0; i < 3; i++)
    await expect(d.locator(`[data-value="s514-y-${i}"]`)).toHaveText(fx(t.history[600].preds[i], 2));
  await expect(d.locator('[data-value="closing"] a')).toHaveAttribute('href', '#/learning/training-lab');
});

test('the network as the teaching surface: signed weights, the change travelling through it, its states in sync', async ({
  page,
}) => {
  test.setTimeout(120_000);
  // Slide 1: signed weights; a chosen value travels weight → weighted input → prediction → loss.
  await page.goto(P(1));
  const a = passage(page, 1);
  await expect(a.locator('[data-value="s31-net"] [data-edge="G1-Out"]')).toHaveAttribute('data-sign', 'pos');
  await expect(a.locator('[data-value="s31-net"] [data-edge="A-H2"]')).toHaveAttribute('data-sign', 'neg');
  await c(page, 1, 's31-w:87');
  const t0 = traceHouse(NET, H0);
  const t87 = traceHouse(withParam(NET, param('w:G1-Out'), 87), H0);
  await expect(a.locator('[data-value="s31-why"]')).toHaveAttribute('data-stage', '3', { timeout: 6000 });
  await expect(a.locator('[data-value="s31-chain-1"]')).toContainText(
    fx(t87.layers[2].z[0] - t0.layers[2].z[0]),
  );
  await expect(a.locator('[data-value="s31-chain-3"]')).toContainText(fx(t87.loss));
  await expect(a.locator('[data-value="s31-net"] [data-value="node-Out"]')).toHaveText(fx(t87.yhat));
  await c(page, 1, 's31-w:93');
  await a.locator('[data-control="s31-dot:87"]').press('Enter');
  await expect(a.locator('[data-value="s31-w1"]')).toHaveText('87.000');

  // Slide 7: two actual updates side by side, and the loss along the step's direction.
  await page.goto(P(7));
  const b = passage(page, 7);
  for (const [i, lr] of [0.0001, 0.0005].entries()) {
    const it = new Trainer(NET, housesData([H0]), lr).step()!;
    await expect(b.locator(`[data-value="s37-out-${i}"]`)).toContainText(fx(it.lossAfter));
    await expect(b.locator(`[data-value="s37-verdict-${i}"]`)).toContainText(
      it.lossAfter > it.loss ? 'went up' : 'went down',
    );
  }
  await expect(b.locator('[data-value="s37-along"] svg')).toBeVisible();

  // Slide 11: the network shows the selected iteration's own state.
  await page.goto(P(11));
  const d = passage(page, 11);
  const t = new Trainer(NET, housesData(), 0.0002);
  t.run(12);
  await c(page, 11, 's411-ten');
  await c(page, 11, 's411-prev');
  await expect(d.locator('[data-value="s411-where"]')).toContainText('Iteration 10 · Next iteration');
  await expect(d.locator('[data-value="s411-net"] [data-value="node-Out"]')).toHaveText(
    fx(traceHouse(t.history[9].after, H0).yhat),
  );
  await c(page, 11, 's411-house:2');
  await expect(d.locator('[data-value="s411-net"] [data-value="node-Out"]')).toHaveText(
    fx(traceHouse(t.history[9].after, HOUSES[2]).yhat),
  );
  // The update phase draws the connections by their change and the inspector computes the update.
  await c(page, 11, 's411-prev');
  await c(page, 11, 's411-phase');
  await expect(d.locator('[data-value="s411-where"]')).toContainText('Iteration 10 · Forward');
  for (let i = 0; i < 3; i++) await c(page, 11, 's411-phase');
  await expect(d.locator('[data-value="s411-upd"]')).toContainText(
    fx(t.history[9].after[2].w[0][0], 4).slice(0, 6),
  );
  await expect(d.locator('[data-value="s411-net"] [data-value="edge-label-G1-Out"]')).toHaveText(
    sx(t.history[9].after[2].w[0][0] - t.history[9].before[2].w[0][0], 4),
  );

  // Slides 12–14 share one selection: the iteration chosen on one is the one shown on the next.
  const r = new Trainer(NET, housesData(), 0.0002);
  r.run(600);
  await page.goto(P(12));
  const e = passage(page, 12);
  await c(page, 12, 's512-k:50');
  for (let i = 0; i < 3; i++)
    await expect(e.locator(`[data-value="s512-y-${i}"]`)).toHaveText(fx(r.history[50].preds[i], 2));
  await expect(e.locator('[data-value="s512-net"] [data-value="node-L"]')).toHaveText(fx(r.history[50].loss));
  // A click on the curve selects an iteration too.
  const before = await e.locator('[data-value="s512-Lk"]').textContent();
  const pick = e.locator('[data-control="chart-pick"]').first();
  await pick.scrollIntoViewIfNeeded();
  const box = (await pick.boundingBox())!;
  await page.mouse.click(box.x + box.width - 2, box.y + box.height / 2);
  await expect(e.locator('[data-value="s512-Lk"]')).not.toHaveText(before!);
  await c(page, 12, 's512-k:50');
  await page.locator('[data-control="p21-next"]').click();
  await expect(passage(page, 13).locator('[data-value="insp-param"]')).toContainText('iteration 50');
  await page.locator('[data-control="p21-next"]').click();
  await expect(passage(page, 14).locator('[data-value="s514-y-0"]')).toHaveText(
    fx(r.history[50].preds[0], 2),
  );
});

test('9: an update inspected: the first-order prediction against the actual change', async ({ page }) => {
  test.setTimeout(60_000);
  await page.goto(P(8));
  await c(page, 8, 's38-run');
  await expect(passage(page, 8).locator('[data-value="s38-chart"]')).toBeVisible({ timeout: 20_000 });
  await page.locator('[data-control="p21-next"]').click();
  const s = passage(page, 9);
  const big = new Trainer(NET, housesData(), 0.0004);
  big.run(200);
  const L = [...big.history.map((h) => h.loss), big.history.at(-1)!.lossAfter];
  const first = L.findIndex((v, i) => i > 0 && v > L[i - 1]);
  await c(page, 9, 's39-pt:large-rise');
  const u = big.history[first - 1];
  await expect(s.locator('[data-value="s39-point-math"]')).toContainText(fx(u.loss));
  await expect(s.locator('[data-value="s39-point-math"]')).toContainText(fx(u.lossAfter));
  await expect(s.locator('[data-value="s39-point-read"]')).toContainText('the step overshot');
  await c(page, 9, 's39-more');
  await c(page, 9, 's39-pt:flat-end');
  await expect(s.locator('[data-value="s39-point-read"]')).toContainText('mean target 61.67');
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
  await expect(passage(page, 1).locator('[data-value="s31-L0"]')).toHaveText(fx(traceHouse(NET, H0).loss));
});

test('accessibility of every Stage 3 slide and the Training Lab after interaction, both themes', async ({
  page,
}) => {
  test.setTimeout(240_000);
  const act: Record<number, string[]> = {
    1: ['s31-w:87'],
    2: ['s32-d:3'],
    3: ['s33-next', 's33-next', 's33-next'],
    4: ['s34-p:w:A-H1'],
    5: ['s35-show'],
    6: ['s36-next', 's36-next', 's36-next', 's36-next'],
    7: ['s37-lr:0.0005'],
    8: ['s38-run'],
    9: ['s39-more'],
    10: ['s310-step', 's310-step', 's310-lr:0.0004', 's310-step'],
    11: ['s411-phase', 's411-phase', 's411-phase'],
    12: [],
    13: ['s513-k:100'],
    14: ['s514-k:600'],
  };
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    for (let n = 1; n <= 14; n++) {
      await page.goto(P(n));
      await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
      for (const k of act[n]) await c(page, n, k);
      if (n === 8)
        await expect(passage(page, 8).locator('[data-value="s38-chart"]')).toBeVisible({ timeout: 20_000 });
      await page.waitForFunction(() =>
        document
          .getAnimations()
          .every((x) => x.playState !== 'running' || x.effect?.getTiming().iterations === Infinity),
      );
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
    await page.waitForFunction(() =>
      document
        .getAnimations()
        .every((x) => x.playState !== 'running' || x.effect?.getTiming().iterations === Infinity),
    );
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
      for (let n = 1; n <= 14; n++) {
        await page.goto(P(n));
        await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
        if (n === 8) {
          await c(page, 8, 's38-run');
          await expect(passage(page, 8).locator('[data-value="s38-chart"]')).toBeVisible({ timeout: 20_000 });
        }
        if (n === 6) for (let k = 0; k < 4; k++) await c(page, 6, 's36-next');
        await check(`[data-passage="${n}"]`, `slide ${n}`);
      }
      await page.goto(LAB);
      await page.locator('[data-control="lab-100"]').click();
      await check('[data-page="training-lab"]', 'lab');
    });
  }
});
