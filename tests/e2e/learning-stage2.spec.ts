/**
 * Learning phase · How Neural Networks Learn · Stage 2 (ADR-121, ADR-123), in the built app. Every number is compared with the
 * engine (`gradients.ts`, `runNetwork`) or with the chain-rule terms built from its forward values (`chain.ts`); the
 * equation's selectable parts are checked against what they highlight in the graph.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { allWeights, backChains, introChain, weightChain, weightInfo } from '../../src/learn/learning/chain';
import { HOUSES, START, START_NETS, runNetwork } from '../../src/learn/learning/experiment';
import { f3, lakh } from '../../src/learn/learning/format';
import {
  lossCurve,
  neuronDataset,
  neuronGradients,
  traceHouse,
  zeroGradientW,
} from '../../src/learn/learning/gradients';
import { brightness, contrast, edit, makePhoto } from '../../src/learn/learning/photo';

const P = (n: number) => `/#/learning/how-networks-learn/stage-2/${n}`;
const passage = (page: Page, n: number) => page.locator(`[data-passage="${n}"]`);
/** Select a connection with the keyboard (crossing connections overlap where they cross, so a click in the middle
 *  of one can land on the other). */
const edge = (page: Page, n: number, id: string) =>
  passage(page, n).locator(`[data-control="edge:${id}"]`).press('Enter');
const N221 = START_NETS.n221;
const N2221 = START_NETS.n2221;

/** Whether a graph element (node id or "from-to") is highlighted. */
const lit = (page: Page, n: number, id: string) =>
  passage(page, n)
    .locator(id.includes('-') ? `g:has(> [data-edge="${id}"])` : `[data-neuron="${id}"]`)
    .first()
    .getAttribute('data-lit');

test('navigation: Stage 2 in the stage bar, its nine passages, Stage 1 as a link', async ({ page }) => {
  await page.goto(P(1));
  const bar = page.locator('[data-value="stage-bar"]');
  await expect(bar.locator('[data-stage="2"]')).toHaveAttribute('aria-current', 'step');
  await expect(bar.locator('[data-stage="3"]')).toContainText('not yet available');
  await expect(bar.locator('[data-stage="3"] a')).toHaveCount(0);
  await expect(page.locator('.p21-seg')).toHaveCount(9);
  await expect(page.locator('[data-value="passage-count"]')).toContainText('Stage 2 · Section 1');
  await expect(page.locator('main')).toContainText('Learning · How Neural Networks Learn · Stage 2');
  for (let n = 2; n <= 9; n++) {
    await page.locator('[data-control="p21-next"]').click();
    await expect(page.locator('[data-value="passage-count"]')).toContainText(`Passage ${n} of 9`);
  }
  await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
  await page.goto('/#/learning/how-networks-learn/stage-2/10');
  await expect(page.locator('main')).toContainText(/not found/i);
  await page.goto(P(1));
  await bar.locator('[data-control="stage-link:1"]').click();
  await expect(page).toHaveURL(/stage-1\/1$/);
});

const fixed3 = (v: number) => (v.toFixed(3) === '-0.000' ? '0.000' : v.toFixed(3)).replace('-', '−');
const n4 = (v: number) => (v.toFixed(4) === '-0.0000' ? '0.0000' : v.toFixed(4)).replace('-', '−');

/** Slides 1–3 share one trial copy of the parameters; check the network's own values are never written. */
const stage1Untouched = async (page: Page) => {
  await page.goto('/#/learning/how-networks-learn/stage-1/1');
  await expect(page.locator('[data-value="s1-prediction"]')).toHaveText('₹40 lakh');
};

test('1: cumulative nudges of w and b; before/after and the MSE verdict from the engine; resets', async ({
  page,
}) => {
  await page.goto(P(1));
  const s = passage(page, 1);
  const check = async (w: number, b: number) => {
    const before = runNetwork(START);
    const r = runNetwork({ w, b });
    for (let i = 0; i < 3; i++) {
      await expect(s.locator(`[data-value="s1-pred-${i}"]`)).toHaveText(lakh(r.predictions[i]));
      await expect(s.locator(`[data-value="s1-before-${i}"]`)).toHaveText(lakh(before.predictions[i]));
    }
    await expect(s.locator('[data-value="s1-mse-before"]')).toHaveText('19.000');
    await expect(s.locator('[data-value="s1-mse-after"]')).toHaveText(f3(r.mse));
    const d = r.mse - 19;
    if (Math.abs(d) > 1e-9) {
      await expect(s.locator('[data-value="s1-verdict"]')).toContainText(
        d < 0 ? 'Loss decreased' : 'Loss increased',
      );
      await expect(s.locator('[data-value="s1-mse-change"]')).toContainText(`by ${f3(Math.abs(d))}`);
      await expect(s.locator('[data-value="s1-mse-card"]')).toHaveClass(d < 0 ? /lr-down/ : /lr-up/);
    } else await expect(s.locator('[data-value="s1-verdict"]')).toContainText('No change');
    return r;
  };
  await check(0.4, 0);
  // Three nudges of +0.001 add up to w = 0.403.
  for (const w of [0.401, 0.402, 0.403]) {
    await s.locator('[data-control="s1-w-up"]').click();
    await expect(s.locator('[data-value="s1-w-current"]')).toHaveText(w.toFixed(3));
    await check(w, 0);
  }
  await expect(s.locator('[data-value="s1-explain"]')).toContainText('raised every prediction');
  await expect(s.locator('[data-value="s1-explain"]')).toContainText('the 210 m² house moved farther away');
  await expect(s.locator('[data-value="s1-explain"]')).toContainText('so the loss decreased by');
  // A bigger step, and down again.
  await s.locator('[data-control="s1-w-step:0.01"]').click();
  await s.locator('[data-control="s1-w-down"]').click();
  await check(0.393, 0);
  await expect(s.locator('[data-value="s1-verdict"]')).toContainText('Loss increased');
  await expect(s.locator('[data-value="s1-explain"]')).toContainText('lowered every prediction');
  // Bias, while w stays where it is.
  await s.locator('[data-control="s1-param:b"]').click();
  await s.locator('[data-control="s1-b-up"]').click();
  await s.locator('[data-control="s1-b-up"]').click();
  await check(0.393, 1);
  await expect(s.locator('[data-value="s1-held"]')).toContainText('w = 0.393');
  // Reset the selected parameter only, then everything.
  await s.locator('[data-control="s1-b-reset"]').click();
  await check(0.393, 0);
  await s.locator('[data-control="s1-reset-all"]').click();
  await check(0.4, 0);
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(4);
  await stage1Untouched(page);
});

test('2A: w 0.400 → 0.401, ΔMSE, Δw, the ratio, then ∂MSE/∂w as the mean of the engine’s per-house gradients', async ({
  page,
}) => {
  await page.goto(P(2));
  const s = passage(page, 2);
  await expect(s.locator('[data-value="s2a-step-2"]')).toHaveCount(0);
  await s.locator('[data-control="s2a-example"]').click();
  await expect(s.locator('[data-value="s2a-w"]')).toContainText('0.400');
  await expect(s.locator('[data-value="s2a-w"]')).toContainText('0.401');
  await s.locator('[data-control="s2a-next"]').click();
  const old = runNetwork({ w: 0.4, b: 0 }).mse;
  const now = runNetwork({ w: 0.401, b: 0 }).mse;
  expect(old).toBeCloseTo(19, 9);
  expect(now).toBeCloseTo(18.8779, 9);
  await expect(s.locator('[data-value="s2a-dmse"]')).toHaveText(
    `ΔMSE = MSEnew − MSEold = ${n4(now)} − ${n4(old)} = ${n4(now - old)}`,
  );
  await expect(s.locator('[data-value="s2a-dmse-meaning"]')).toContainText('the loss decreased, by 0.1221');
  await s.locator('[data-control="s2a-next"]').click();
  await expect(s.locator('[data-value="s2a-dw"]')).toContainText('= 0.001');
  const rate = (now - old) / 0.001;
  await expect(s.locator('[data-value="s2a-rate"]')).toContainText(`= ${rate.toFixed(1).replace('-', '−')}`);
  await expect(s.locator('[data-value="s2a-rate"]')).toContainText('−122.1');
  await expect(s.locator('[data-value="s2a-rate-meaning"]')).toContainText('estimate over a finite interval');
  await s.locator('[data-control="s2a-next"]').click();
  const d = neuronDataset({ w: 0.4, b: 0 });
  for (const [i, r] of d.rows.entries()) {
    expect(r.dw).toBeCloseTo(2 * (r.trace.yhat - r.house.actual) * r.house.area, 9);
    await expect(s.locator(`[data-value="s2a-dl-${i}"]`)).toHaveText(fixed3(r.dw));
  }
  expect(d.dw).toBeCloseTo(neuronGradients(START).dw, 9);
  await expect(s.locator('[data-value="s2a-grad"]')).toHaveText('−146.667');
  await expect(s.locator('[data-value="s2a-mean"]')).toContainText('(−1000.000) + (−1120.000) + (1680.000)');
  await expect(s.locator('[data-value="s2a-grad-b"]')).toHaveText('−3.333');
  await expect(s.locator('[data-value="s2a-sign"]')).toContainText(
    'increasing w slightly would locally decrease the loss',
  );
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(4);
  await stage1Untouched(page);
});

test('2B: the curve is the engine’s convex MSE(w); point and tangent follow the trial weight; three signs', async ({
  page,
}) => {
  await page.goto(P(3));
  const s = passage(page, 3);
  const g = s.locator('[data-figure="loss-graph"]');
  const at = async (w: number, b: number, sign: string) => {
    await expect(g).toHaveAttribute('data-w', String(w));
    const mse = runNetwork({ w, b }).mse;
    const grad = neuronGradients({ w, b }).dw;
    expect(Number(await g.getAttribute('data-mse'))).toBeCloseTo(mse, 9);
    expect(Number(await g.getAttribute('data-grad'))).toBeCloseTo(grad, 9);
    await expect(g).toHaveAttribute('data-sign', sign);
    // The tangent passes through the point with the engine's slope.
    const t = s.locator('[data-value="tangent"]');
    const [w1, m1, w2, m2] = await Promise.all(
      ['data-w1', 'data-m1', 'data-w2', 'data-m2'].map(async (a) => Number(await t.getAttribute(a))),
    );
    expect((m2 - m1) / (w2 - w1)).toBeCloseTo(grad, 6);
    expect((m1 + m2) / 2).toBeCloseTo(mse, 9);
    expect((w1 + w2) / 2).toBeCloseTo(w, 9);
    // And it agrees with the curve: a central difference of the engine's MSE.
    const h = 1e-5;
    expect((runNetwork({ w: w + h, b }).mse - runNetwork({ w: w - h, b }).mse) / (2 * h)).toBeCloseTo(
      grad,
      3,
    );
    await expect(s.locator('[data-value="s2b-grad"]')).toContainText(fixed3(grad));
  };
  await at(0.4, 0, 'negative');
  await expect(s.locator('[data-value="s2b-sign"]')).toContainText(
    'Increasing the weight locally decreases the loss',
  );
  await s.locator('[data-control="s2b-deriv"]').click();
  await expect(g).toHaveClass(/lr-lossgraph-hl/);
  for (const w of [0.401, 0.402]) {
    await s.locator('[data-control="s2b-w-up"]').click();
    await at(w, 0, 'negative');
  }
  await s.locator('[data-control="s2b-w-up"]').click();
  await at(0.403, 0, 'zero');
  await expect(s.locator('[data-value="s2b-sign"]')).toContainText('the flat point is its minimum');
  await expect(s.locator('[data-value="s2b-minimum"]')).toContainText(zeroGradientW(0).toFixed(5));
  await s.locator('[data-control="s2b-w-up"]').click();
  await at(0.404, 0, 'positive');
  await expect(s.locator('[data-value="s2b-sign"]')).toContainText(
    'decreasing it would locally reduce the loss',
  );
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(3);
  // The curve itself: every sampled point is the engine's MSE, and it is a convex quadratic in w.
  const pts = await s.locator('[data-value="loss-curve"]').getAttribute('d');
  expect(pts && pts.split('L').length).toBe(81);
  const lo = Number(await g.getAttribute('data-lo'));
  const hi = Number(await g.getAttribute('data-hi'));
  const c = lossCurve(0, lo, hi);
  const d2 = c.slice(2).map((p, k) => p.mse - 2 * c[k + 1].mse + c[k].mse);
  for (const x of d2) {
    expect(x).toBeGreaterThan(0);
    expect(x).toBeCloseTo(d2[0], 6);
  }
  // Bias changes redraw the curve with w held: same controls, same state as Slide 1.
  await s.locator('[data-control="s2b-param:b"]').click();
  await s.locator('[data-control="s2b-b-up"]').click();
  await at(0.404, 0.5, signOfGrad(neuronGradients({ w: 0.404, b: 0.5 }).dw));
  await expect(s.locator('[data-value="s2b-varying"]')).toContainText('Varying b');
  await page.locator('[data-control="passage:1"]').click();
  await expect(passage(page, 1).locator('[data-value="s1-pred-0"]')).toHaveText(
    lakh(runNetwork({ w: 0.404, b: 0.5 }).predictions[0]),
  );
  await passage(page, 1).locator('[data-control="s1-reset-all"]').click();
  await page.locator('[data-control="passage:3"]').click();
  await at(0.4, 0, 'negative');
  await stage1Untouched(page);
});

const signOfGrad = (g: number) => (Math.abs(g) < 2 ? 'zero' : g < 0 ? 'negative' : 'positive');

test('3A: brightness then contrast on real pixels; the final image follows the brightness-adjusted one', async ({
  page,
}) => {
  await page.goto(P(4));
  const s = passage(page, 4);
  const shown = (name: string, a: string, v: number) =>
    expect(s.locator(`[data-photo="${name}"]`)).toHaveAttribute(a, String(v));
  /** The pixels of a picture's front canvas. */
  const pixels = (name: string) =>
    s
      .locator(`[data-photo="${name}"] canvas[data-front="true"]`)
      .evaluate((c: HTMLCanvasElement) =>
        Array.from(c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data),
      );
  const orig = new Uint8ClampedArray(await pixels('original'));
  expect(differ(orig, makePhoto())).toBe(0);
  // Brightness +20 (two nudges of 10): the middle picture first, then the final one.
  await s.locator('[data-control="s3a-brightness-up"]').click();
  await s.locator('[data-control="s3a-brightness-up"]').click();
  await expect(s.locator('[data-value="s3a-brightness-current"]')).toHaveText('20');
  await shown('intermediate', 'data-brightness', 20);
  await shown('final', 'data-brightness', 20);
  await page.waitForTimeout(400);
  expect(differ(await pixels('intermediate'), brightness(orig, 20))).toBe(0);
  // Contrast +25 acts on the brightness-adjusted picture.
  await s.locator('[data-control="s3a-contrast-step:25"]').click();
  await s.locator('[data-control="s3a-contrast-up"]').click();
  await shown('final', 'data-contrast', 25);
  await page.waitForTimeout(400);
  const fin = await pixels('final');
  expect(differ(fin, edit(orig, 20, 25))).toBe(0);
  expect(differ(fin, contrast(brightness(orig, 20), 25))).toBe(0);
  expect(differ(fin, contrast(orig, 25))).toBeGreaterThan(1000);
  // Brightness again: the final picture changes although contrast did not.
  await s.locator('[data-control="s3a-brightness-down"]').click();
  await shown('final', 'data-brightness', 10);
  await page.waitForTimeout(400);
  expect(differ(await pixels('final'), edit(orig, 10, 25))).toBe(0);
  await expect(s.locator('[data-value="s3a-explain"]')).toContainText('so the final image changes as well');
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(4);
  await expect(s.locator('[data-value="closing"]')).toContainText(
    'The output of one operation becomes the input to the next. Therefore, changing an earlier operation can affect the final result.',
  );
  // Resets.
  await s.locator('[data-control="s3a-brightness-reset"]').click();
  await s.locator('[data-control="s3a-contrast-reset"]').click();
  await shown('final', 'data-brightness', 0);
  await shown('final', 'data-contrast', 0);
  await page.waitForTimeout(400);
  expect(differ(await pixels('final'), orig)).toBe(0);
});

test('3B: x → a → L; cumulative nudges and step sizes; the change reaches a, then L; reset', async ({
  page,
}) => {
  await page.goto(P(5));
  const s = passage(page, 5);
  const at = async (x: number) => {
    const c = introChain(x);
    await expect(s.locator('[data-value="s3b-x"]')).toHaveText(num4(x));
    await expect(s.locator('[data-value="s3b-a"]')).toHaveText(num4(c.a));
    await expect(s.locator('[data-value="s3b-L"]')).toHaveText(num4(c.L));
    await expect(s.locator('[data-value="s3b-L-eq"]')).toHaveText(`L = a2 = ${num4(c.a)}2 = ${num4(c.L)}`);
    await expect(s.locator('[data-value="s3b-dL"]')).toContainText(num4(Math.abs(c.L - 36)));
  };
  await at(3);
  await expect(s.locator('[data-value="s3b-explain"]')).toContainText('not a network weight');
  await s.locator('[data-control="s3b-x-up"]').click();
  // The change arrives at L after it reaches a.
  await expect(s.locator('[data-chain="a"]')).toHaveClass(/lr-chain-on/);
  await at(3.01);
  await expect(s.locator('[data-value="s3b-a"]')).toHaveText('6.02');
  await expect(s.locator('[data-value="s3b-L"]')).toHaveText('36.2404');
  await expect(s.locator('[data-value="s3b-dx"]')).toHaveText('+0.01');
  await expect(s.locator('[data-value="s3b-da"]')).toHaveText('+0.02');
  await expect(s.locator('[data-value="s3b-dL"]')).toHaveText('+0.2404');
  await s.locator('[data-control="s3b-x-up"]').click();
  await at(3.02);
  await s.locator('[data-control="s3b-x-down"]').click();
  await at(3.01);
  await s.locator('[data-control="s3b-x-step:1"]').click();
  await s.locator('[data-control="s3b-x-down"]').click();
  await at(2.01);
  await s.locator('[data-control="s3b-x-reset"]').click();
  await at(3);
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(4);
});

/** How many channel values differ between two pixel arrays (a number, so a failure prints no huge diff). */
const differ = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let n = a.length === b.length ? 0 : Infinity;
  for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) n++;
  return n;
};

const num4 = (v: number) => {
  const t = (Math.round(v * 1e4) / 1e4).toFixed(4).replace(/\.?0+$/, '');
  return (t === '-0' ? '0' : t).replace('-', '−');
};

test('6: the equation itself is the control; each part explains itself and lights up the graph', async ({
  page,
}) => {
  await page.goto(P(6));
  const s = passage(page, 6);
  const eq = s.locator('[data-equation="s4"]');
  const ex = s.locator('[data-value="s4-explain"]');
  const { chain } = introChain(3);
  // Every control sits inside the written equation.
  await expect(eq.locator('[data-control="s4-sym:a"]')).toHaveCount(2);
  await expect(eq.locator('[data-control="s4-term:0:0"]')).toHaveCount(1);
  await expect(eq.locator('[data-control="s4-lhs"]')).toHaveCount(1);
  await expect(s.locator('[data-value="s4-val-term:0:0"]')).toHaveText('?');

  await eq.locator('[data-control="s4-sym:a"]').first().click();
  await expect(ex).toHaveAttribute('data-kind', 'symbol');
  await expect(ex).toContainText('a = 2x = 2 × 3 = 6');
  await expect(eq.locator('[data-control="s4-sym:a"][aria-pressed="true"]')).toHaveCount(2);
  expect(await lit(page, 6, 'a')).toBe('true');
  expect(await lit(page, 6, 'x')).toBe('false');

  await eq.locator('[data-control="s4-term:0:0"]').click();
  await expect(ex).toHaveAttribute('data-kind', 'derivative');
  await expect(ex).toContainText('L = a²');
  await expect(ex).toContainText('a = 6');
  await expect(s.locator('[data-value="s4-term-result"]')).toHaveText('2 × 6 = 12');
  expect(await lit(page, 6, 'a-L')).toBe('true');
  expect(await lit(page, 6, 'x-a')).toBe('false');
  await expect(s.locator('[data-value="s4-val-term:0:0"]')).toHaveText(String(chain.rows[0].terms[0].value));

  await eq.locator('[data-control="s4-term:0:1"]').click();
  await expect(ex).toContainText('a = 2x');
  await expect(s.locator('[data-value="s4-term-result"]')).toHaveText('2');
  expect(await lit(page, 6, 'x-a')).toBe('true');
  expect(await lit(page, 6, 'a-L')).toBe('false');

  await expect(s.locator('[data-value="s4-val-lhs"]')).toHaveText('?');
  await eq.locator('[data-control="s4-lhs"]').click();
  await expect(s.locator('[data-value="s4-total"]')).toHaveText('12 × 2 = 24');
  await expect(s.locator('[data-value="s4-val-lhs"]')).toHaveText(String(chain.total));
  for (const id of ['x', 'a', 'L', 'x-a', 'a-L']) expect(await lit(page, 6, id)).toBe('true');
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(4);
  await expect(s.locator('[data-value="closing"]')).toContainText('12 × 2 = 24');
});

test('7: 2–2–1: a selected weight lights its forward path; values and a tried change come from the engine', async ({
  page,
}) => {
  await page.goto(P(7));
  const s = passage(page, 7);
  const t = traceHouse(N221, HOUSES[0]);
  await expect(s.locator('[data-value="node-H1"]')).toHaveText(f3(t.layers[0].a[0]));
  await expect(s.locator('[data-value="node-Out"]')).toHaveText(f3(t.yhat));
  await expect(s.locator('[data-value="node-L"]')).toHaveText(f3(t.loss));
  await edge(page, 7, 'A-H1');
  for (const id of ['A', 'H1', 'Out', 'L', 'A-H1', 'H1-Out', 'Out-L'])
    expect(await lit(page, 7, id), id).toBe('true');
  for (const id of ['R', 'H2', 'R-H1', 'H2-Out', 'A-H2']) expect(await lit(page, 7, id), id).toBe('false');
  await expect(s.locator('[data-value="s5-path"]')).toContainText(`A → H1 (a = ${f3(t.layers[0].a[0])})`);
  await s.locator('[data-control="s5-try:0.1"]').click();
  const tried = traceHouse([{ ...N221[0], w: [[1.5, -0.2], N221[0].w[1]] }, N221[1]], HOUSES[0]);
  await expect(s.locator('[data-value="s5-effect"]')).toContainText(
    `prediction ${f3(t.yhat)} → ${f3(tried.yhat)}`,
  );
  await expect(s.locator('[data-value="s5-effect"]')).toContainText(`loss ${f3(t.loss)} → ${f3(tried.loss)}`);
  // The tried change is not stored.
  await expect(s.locator('[data-value="node-Out"]')).toHaveText(f3(t.yhat));
  await edge(page, 7, 'H2-Out');
  expect(await lit(page, 7, 'A-H1')).toBe('false');
  expect(await lit(page, 7, 'H2-Out')).toBe('true');
  await s.locator('[data-control="s5-house:2"]').click();
  const t3 = traceHouse(N221, HOUSES[2]);
  await expect(s.locator('[data-value="node-Out"]')).toHaveText(f3(t3.yhat));
  await expect(s.locator('[data-value="closing"]')).toBeVisible();
});

test('8: forward refresher, one path, two paths, then the backward pass as equations with a derivation panel', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.goto(P(8));
  const s = passage(page, 8);
  const t = traceHouse(N2221, HOUSES[0]);
  const one = weightChain('n2221', N2221, t, 'H1', 'G1');
  const two = weightChain('n2221', N2221, t, 'A', 'H1');
  const steps = backChains('n2221', N2221, t);
  const eq = s.locator('[data-equation="bp"]');
  const c = (k: string) => s.locator(`[data-control="${k}"]`).first().click();
  const panel = s.locator('[data-value="bp-derive"]');
  const result = s.locator('[data-value="bp-derive-result"]');

  // A · Forward refresher: layer by layer, each layer's equation with the engine's values; Next waits for it.
  await expect(s.locator('[data-value="bp-step"]')).toContainText('1/9');
  await expect(s.locator('[data-control="bp-next"]')).toBeDisabled();
  await expect(s.locator('[data-value="fwd-in"]')).toContainText(`A = area ÷ 100 = ${fixed3(t.x[0])}`);
  await c('bp-fwd-next');
  for (const [j, n] of ['H1', 'H2'].entries())
    await expect(s.locator(`[data-value="fwd-${n}"]`)).toContainText(`= ${fixed3(t.layers[0].a[j])}`);
  await c('bp-fwd-next');
  for (const [j, n] of ['G1', 'G2'].entries())
    await expect(s.locator(`[data-value="fwd-${n}"]`)).toContainText(`= ${fixed3(t.layers[1].a[j])}`);
  await c('bp-fwd-next');
  await expect(s.locator('[data-value="fwd-Out"]')).toContainText(`= ${fixed3(t.yhat)}`);
  await c('bp-fwd-next');
  await expect(s.locator('[data-value="fwd-L"]')).toContainText(`= ${fixed3(t.loss)}`);
  await expect(s.locator('[data-value="node-L"]')).toHaveText(fixed3(t.loss));
  // Replay starts again from the inputs and plays; pause holds the layer; resume runs on to the loss.
  const fwd = s.locator('[data-value="bp-forward"]');
  await c('bp-replay');
  await expect(s.locator('[data-control="bp-play"]')).toHaveAttribute('aria-pressed', 'true');
  await expect(fwd).toHaveAttribute('data-stage', '1', { timeout: 10_000 });
  await c('bp-play');
  await expect(s.locator('[data-control="bp-play"]')).toContainText('Resume');
  const held = await fwd.getAttribute('data-stage');
  await page.waitForTimeout(3000);
  await expect(fwd).toHaveAttribute('data-stage', held!);
  await c('bp-play');
  await expect(fwd).toHaveAttribute('data-stage', '4', { timeout: 20_000 });

  // B · One path: H1 → G1, four factors; every kind of factor is derived in the panel.
  await c('bp-next');
  await expect(eq.locator('[data-row]')).toHaveCount(1);
  await expect(eq.locator('.eq-term')).toHaveCount(4);
  const kinds = ['loss', 'out', 'sigmoid', 'weight'];
  for (const [k, term] of one.rows[0].terms.entries()) {
    await c(`bp-term:0:${k}`);
    await expect(panel).toHaveAttribute('data-kind', kinds[k]);
    for (const part of ['Original operation', 'Differentiate', 'Substitute', 'Result', 'Contribution'])
      await expect(panel).toContainText(part, { ignoreCase: true });
    await expect(result).toContainText(`= ${fixed3(term.value)}`);
    await expect(s.locator('[data-value="bp-derive-contrib"]')).toContainText(`= ${fixed3(one.total)}`);
    // The factors before it are the incoming gradient.
    await expect(eq.locator('.eq-frac-in')).toHaveCount(k);
  }
  await c('bp-term:0:2');
  const a = t.layers[1].a[0];
  await expect(s.locator('[data-value="bp-derive-sub"]')).toContainText(`${fixed3(a)} × (1 − ${fixed3(a)})`);
  await c('bp-lhs');
  await expect(result).toContainText(fixed3(one.total));
  await expect(s.locator('[data-value="bp-derive-engine"]')).toContainText(fixed3(t.back[1].dw[0][0]));

  // C · Two paths of A → H1: path 1 lit, path 2 subdued; then path 2; then both, summed.
  await c('bp-next');
  await expect(eq.locator('[data-row]')).toHaveCount(2);
  await expect(eq.locator('[data-row="1"]')).toHaveClass(/eq-row-soft/);
  for (const id of ['G1', 'H1-G1']) expect(await lit(page, 8, id), id).toBe('true');
  for (const id of ['G2', 'H1-G2']) expect(await lit(page, 8, id), id).toBe('soft');
  await c('bp-next');
  await expect(eq.locator('[data-row="0"]')).toHaveClass(/eq-row-soft/);
  for (const id of ['G2', 'H1-G2']) expect(await lit(page, 8, id), id).toBe('true');
  for (const id of ['G1', 'H1-G1']) expect(await lit(page, 8, id), id).toBe('soft');
  await c('bp-next');
  await expect(panel).toHaveAttribute('data-kind', 'result');
  for (const [i, r] of two.rows.entries())
    await expect(s.locator(`[data-value="bp-derive-row-${i}"]`)).toContainText(`= ${fixed3(r.product)}`);
  await expect(result).toContainText(`= ${fixed3(two.total)}`);
  await expect(s.locator('[data-value="bp-derive-engine"]')).toContainText(fixed3(t.back[0].dw[0][0]));
  expect(two.total).toBeCloseTo(t.back[0].dw[0][0], 9);

  // D · Backward pass, four stages. Next waits until the stage's equations are all calculated.
  const check = async (id: string) => {
    const st = steps.find((x) => x.id === id)!;
    await expect(s.locator(`[data-control="bp-item:${id}"]`)).toBeVisible();
    await c(`bp-item:${id}`);
    await expect(panel).toHaveAttribute('data-kind', 'result');
    await expect(result).toContainText(fixed3(st.chain.total));
    await expect(s.locator('[data-value="bp-derive-engine"]')).toContainText(fixed3(st.engine));
  };
  await c('bp-next');
  await check('dyhat');
  expect(steps[0].engine).toBe(t.dyhat);
  await c('bp-term:0:0');
  await expect(panel).toHaveAttribute('data-kind', 'loss');
  await expect(s.locator('[data-value="bp-derive-sub"]')).toContainText(`2 × (${fixed3(t.yhat)} − ${t.y})`);
  for (const [stage, n] of [
    [2, 4],
    [3, 4],
    [4, 10],
  ] as const) {
    await c('bp-next');
    await expect(s.locator('[data-control="bp-next"]')).toBeDisabled();
    for (let k = 1; k < n; k++) await c('bp-calc');
    if (stage !== 4) for (const st of steps.filter((x) => x.stage === stage)) await check(st.id);
    if (stage === 2) {
      // ∂L/∂z_G1 reuses ∂L/∂a_G1: a gradient calculated earlier, with its own equation one click away.
      await c('bp-item:dz-G1');
      await c('bp-term:0:0');
      await expect(panel).toHaveAttribute('data-kind', 'grad');
      await expect(result).toContainText(fixed3(t.back[2].dIn[0]));
      await c('bp-open');
      await expect(eq.locator('.eq-term')).toHaveCount(2);
      await expect(result).toContainText(fixed3(t.back[2].dIn[0]));
    }
    if (stage === 3) {
      // ∂L/∂a_H1 is a sum over G1 and G2; each contribution is shown.
      await c('bp-item:da-H1');
      await expect(eq.locator('[data-row]')).toHaveCount(2);
      await expect(result).toContainText(fixed3(t.back[1].dIn[0]));
    }
  }
  await expect(s.locator('[data-control="bp-next"]')).toBeDisabled();
  await expect(s.locator('[data-value="closing"]')).toContainText('Section 5 explores');
  // All ten persist on the network.
  for (const [f, to] of allWeights('n2221')) {
    const wi = weightInfo('n2221', N2221, f, to);
    await expect(s.locator(`[data-value="edge-label-${f}-${to}"]`)).toHaveText(
      `∇ ${fixed3(t.back[wi.layer].dw[wi.j][wi.i])}`,
    );
  }

  // The final state: the last weight's complete chain rule is open, and every weight can be inspected.
  await expect(s.locator('[data-control="bp-w:G2-Out"]')).toHaveAttribute('aria-pressed', 'true');
  await expect(s.locator('[data-value="bp-weights"] [data-control^="bp-w:"]')).toHaveCount(10);
  await expect(s.locator('[data-value="bp-computed"] [data-control^="bp-item:"]')).toHaveCount(9);
  for (const [f, to] of allWeights('n2221')) {
    await c(`bp-w:${f}-${to}`);
    const ch = weightChain('n2221', N2221, t, f, to);
    const wi = weightInfo('n2221', N2221, f, to);
    const g = t.back[wi.layer].dw[wi.j][wi.i];
    const back = steps.find((x) => x.id === `w-${f}-${to}`)!;
    await expect(s.locator(`[data-control="bp-w:${f}-${to}"]`)).toHaveAttribute('aria-pressed', 'true');
    await expect(eq.locator('[data-row]')).toHaveCount(ch.rows.length);
    await expect(eq.locator('.eq-term')).toHaveCount(ch.rows.reduce((n, r) => n + r.terms.length, 0));
    await expect(panel).toHaveAttribute('data-kind', 'result');
    await expect(result).toContainText(fixed3(g));
    await expect(s.locator('[data-value="bp-derive-engine"]')).toContainText(fixed3(g));
    await expect(s.locator('[data-value="bp-wback"]')).toContainText(`= ${fixed3(back.engine)}`);
    await expect(s.locator('[data-control^="bp-path:"]')).toHaveCount(
      ch.rows.length > 1 ? ch.rows.length + 1 : 1,
    );
    for (const [i, r] of ch.rows.entries())
      await expect(s.locator(`[data-control="bp-path:${i}"]`)).toContainText(`= ${fixed3(r.product)}`);
    expect(await lit(page, 8, to), to).toBe('true');
  }
  // Selecting a weight on the network does the same.
  await edge(page, 8, 'H2-G1');
  await expect(s.locator('[data-control="bp-w:H2-G1"]')).toHaveAttribute('aria-pressed', 'true');

  // A → H1: path 2 alone (path 1 half-lit and muted), a factor in it, then a factor of path 1, then both.
  const two2 = weightChain('n2221', N2221, t, 'A', 'H1');
  await c('bp-w:A-H1');
  await c('bp-path:1');
  await expect(s.locator('[data-control="bp-path:1"]')).toHaveAttribute('aria-pressed', 'true');
  await expect(eq.locator('[data-row="0"]')).toHaveClass(/eq-row-soft/);
  for (const id of ['G2', 'H1-G2']) expect(await lit(page, 8, id), id).toBe('true');
  for (const id of ['G1', 'H1-G1']) expect(await lit(page, 8, id), id).toBe('soft');
  await expect(panel).toHaveAttribute('data-kind', 'row');
  await expect(result).toContainText(fixed3(two2.rows[1].product));
  await c('bp-term:1:3');
  await expect(panel).toHaveAttribute('data-kind', 'between');
  await expect(s.locator('[data-value="bp-derive-sub"]')).toContainText(fixed3(N2221[1].w[1][0]));
  await expect(s.locator('[data-value="bp-derive-contrib"]')).toContainText(
    `= ${fixed3(two2.rows[1].product)}`,
  );
  await expect(s.locator('[data-value="bp-wsum"] .lr-dv-sel')).toContainText(fixed3(two2.rows[1].product));
  await expect(s.locator('[data-value="bp-wsum"]')).toContainText(`= ${fixed3(two2.total)}`);
  // The whole equation stays: both rows, every factor.
  await expect(eq.locator('.eq-term')).toHaveCount(12);
  await c('bp-term:0:4');
  await expect(s.locator('[data-control="bp-path:0"]')).toHaveAttribute('aria-pressed', 'true');
  await expect(s.locator('[data-control="bp-w:A-H1"]')).toHaveAttribute('aria-pressed', 'true');
  await expect(panel).toHaveAttribute('data-kind', 'sigmoid');
  await c('bp-term:1:3');
  await expect(panel).toHaveAttribute('data-kind', 'between');
  await c('bp-path:all');
  for (const id of ['G1', 'G2']) expect(await lit(page, 8, id), id).toBe('true');
  for (const [i, r] of two2.rows.entries())
    await expect(s.locator(`[data-value="bp-derive-row-${i}"]`)).toContainText(`= ${fixed3(r.product)}`);
  await expect(result).toContainText(`= ${fixed3(two2.total)}`);

  // The backward-pass step for the weight is one click away, and back again.
  await c('bp-wstep');
  await expect(s.locator('[data-value="bp-wback"]')).toHaveCount(0);
  await expect(eq.locator('.eq-term')).toHaveCount(2);
  await expect(result).toContainText(fixed3(t.back[0].dw[0][0]));
  await c('bp-w:A-H1');
  await expect(eq.locator('.eq-term')).toHaveCount(12);
  // Going back keeps everything calculated, and nothing is recalculated.
  await c('bp-back');
  await c('bp-next');
  await expect(s.locator('[data-value="bp-weights"] [data-control^="bp-w:"]')).toHaveCount(10);
  await expect(s.locator('[data-control="bp-calc"]')).toBeDisabled();
});

test('9: inspect any weight: its paths, each factor derived in the same panel, the total against the engine', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.goto(P(9));
  const s = passage(page, 9);
  const t = traceHouse(N2221, HOUSES[0]);
  const eq = s.locator('[data-equation="s8"]');
  await expect(s.locator('[data-value="s8-start"]')).toContainText('from the engine’s backward pass');
  for (const [f, to] of allWeights('n2221')) {
    const wi = weightInfo('n2221', N2221, f, to);
    await expect(s.locator(`[data-value="edge-label-${f}-${to}"]`)).toHaveText(
      `∇ ${fixed3(t.back[wi.layer].dw[wi.j][wi.i])}`,
    );
  }
  for (const [f, to] of allWeights('n2221')) {
    await edge(page, 9, `${f}-${to}`);
    const c = weightChain('n2221', N2221, t, f, to);
    const wi = weightInfo('n2221', N2221, f, to);
    const engine = t.back[wi.layer].dw[wi.j][wi.i];
    expect(c.total).toBeCloseTo(engine, 9);
    await expect(s.locator('[data-value="s8-weight"]')).toContainText(
      `Weight ${f} → ${to} = ${fixed3(wi.w)}`,
    );
    await expect(eq.locator('[data-row]')).toHaveCount(c.rows.length);
    for (const [i, r] of c.rows.entries())
      await expect(s.locator(`[data-value="s8-path-${i}"]`)).toHaveText(fixed3(r.product));
    await expect(s.locator('[data-value="s8-engine"]')).toHaveText(fixed3(engine));
  }
  await expect(s.locator('[data-value="s8-seen"]')).toContainText('10 of 10');

  await edge(page, 9, 'A-H1');
  await s.locator('[data-control="s8-path:1"]').click();
  for (const id of ['G2', 'H1-G2', 'G2-Out']) expect(await lit(page, 9, id), id).toBe('true');
  for (const id of ['G1', 'H1-G1', 'G1-Out']) expect(await lit(page, 9, id), id).toBe('soft');
  const c = weightChain('n2221', N2221, t, 'A', 'H1');
  for (const [k, term] of c.rows[1].terms.entries()) {
    await eq.locator(`[data-control="s8-term:1:${k}"]`).click();
    await expect(s.locator('[data-value="s8-derive"]')).toHaveAttribute('data-kind', term.kind!);
    await expect(s.locator('[data-value="s8-derive-result"]')).toContainText(fixed3(term.value));
    await expect(s.locator('[data-value="s8-derive-contrib"]')).toContainText(
      `= ${fixed3(c.rows[1].product)}`,
    );
  }
  await eq.locator('[data-control="s8-lhs"]').click();
  await expect(s.locator('[data-value="s8-derive-result"]')).toContainText(`= ${fixed3(c.total)}`);
  await expect(s.locator('[data-value="closing"]')).toContainText(
    'how can we use these gradients to improve the network’s predictions?',
  );
  await expect(s.locator('[data-value="s8-next"]')).toContainText(
    'Stage 3 · Weight Updates and Observing Learning',
  );
  await expect(s.locator('[data-value="s8-next"] a')).toHaveCount(0);
  await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
});

test('no slide changes a parameter: after every interaction the networks still compute their starting values', async ({
  page,
}) => {
  await page.goto(P(7));
  await passage(page, 7).locator('[data-control="edge:A-H1"]').click();
  await passage(page, 7).locator('[data-control="s5-try:0.1"]').click();
  await page.goto(P(8));
  for (let k = 0; k < 4; k++) await passage(page, 8).locator('[data-control="bp-fwd-next"]').click();
  for (let k = 0; k < 5; k++) await passage(page, 8).locator('[data-control="bp-next"]').click();
  await page.goto(P(9));
  for (const e of ['H1-G2', 'G2-Out', 'A-H1']) await edge(page, 9, e);
  await passage(page, 9).locator('[data-control="s8-path:0"]').click();
  await page.locator('[data-control="passage:7"]').click();
  await passage(page, 7).locator('[data-control="s5-restore"]').click();
  await expect(passage(page, 7).locator('[data-value="node-Out"]')).toHaveText(
    f3(traceHouse(N221, HOUSES[0]).yhat),
  );
  await page.locator('[data-control="passage:9"]').click();
  await expect(passage(page, 9).locator('[data-value="node-Out"]')).toHaveText(
    fixed3(traceHouse(N2221, HOUSES[0]).yhat),
  );
  await expect(passage(page, 9).locator('[data-value="s8-weight"]')).toContainText('A → H1 = 1.400');
});

test('accessibility of every slide after interaction, both themes (axe, WCAG 2.1 AA)', async ({ page }) => {
  test.setTimeout(180_000);
  const act: Record<number, string[]> = {
    1: ['s1-w-up', 's1-w-up'],
    2: ['s2a-example', 's2a-next', 's2a-next', 's2a-next'],
    3: ['s2b-deriv', 's2b-w-up'],
    4: ['s3a-brightness-up', 's3a-contrast-up'],
    5: ['s3b-x-up'],
    6: ['s4-sym:a', 's4-term:0:0'],
    7: ['edge:A-H1', 's5-try:0.1'],
    8: [
      'bp-fwd-next',
      'bp-fwd-next',
      'bp-fwd-next',
      'bp-fwd-next',
      'bp-next',
      'bp-term:0:2',
      'bp-next',
      'bp-next',
      'bp-next',
      'bp-next',
      'bp-next',
      'bp-calc',
      'bp-term:0:0',
    ],
    9: ['s8-path:1', 's8-term:1:2'],
  };
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    for (let n = 1; n <= 9; n++) {
      await page.goto(P(n));
      await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
      for (const c of act[n]) await passage(page, n).locator(`[data-control="${c}"]`).first().click();
      await page.waitForFunction(() =>
        document
          .getAnimations()
          .every((a) => a.playState !== 'running' || a.effect?.getTiming().iterations === Infinity),
      );
      const r = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
        .analyze();
      expect(
        r.violations.map((v) => `${v.id}: ${v.nodes.map((x) => x.target.join(' ')).join(' | ')}`),
        `slide ${n} (${scheme})`,
      ).toEqual([]);
    }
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
    test(`${w}×${h}: no slide overflows or clips a control; the page uses the width`, async ({ page }) => {
      await page.setViewportSize({ width: w, height: h });
      for (let n = 1; n <= 9; n++) {
        await page.goto(P(n));
        await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
        if (n === 8) {
          // The widest state: both paths of A → H1, twelve factors, and the result derived.
          const c = (k: string) => passage(page, 8).locator(`[data-control="${k}"]`).click();
          for (let k = 0; k < 4; k++) await c('bp-fwd-next');
          for (let k = 0; k < 4; k++) await c('bp-next');
        }
        if (n === 2) {
          await passage(page, 2).locator('[data-control="s2a-example"]').click();
          for (let k = 0; k < 3; k++) await passage(page, 2).locator('[data-control="s2a-next"]').click();
        }
        const r = await page.evaluate((k) => {
          const sec = document.querySelector(`[data-passage="${k}"]`)!;
          const box = sec.getBoundingClientRect();
          const out: string[] = [];
          for (const el of sec.querySelectorAll<HTMLElement>('button, input, select, svg, table')) {
            if (el.closest('.eq, .lr-eq-wrap')) continue; // the equation scrolls inside its own box
            const b = el.getBoundingClientRect();
            if (b.width === 0 && b.height === 0) continue;
            if (b.left < box.left - 1 || b.right > box.right + 1)
              out.push(`${el.tagName}${el.dataset.control ? ':' + el.dataset.control : ''}`);
          }
          const eqs = [...sec.querySelectorAll<HTMLElement>('.eq')].map((e) => e.scrollWidth - e.clientWidth);
          return {
            overflow: document.documentElement.scrollWidth - window.innerWidth,
            width: box.width,
            clipped: out,
            eqScroll: Math.max(0, ...eqs),
          };
        }, n);
        expect(r.overflow, `slide ${n}`).toBeLessThanOrEqual(0);
        expect(r.clipped, `slide ${n}`).toEqual([]);
        expect(r.width, `slide ${n}`).toBeGreaterThanOrEqual(Math.min(w - 80, 1500));
        if (w >= 1280)
          expect(r.eqScroll, `slide ${n}: the equation fits without scrolling`).toBeLessThanOrEqual(1);
      }
    });
  }

  test('1280×800: the graph and the equation (or the calculation) are on screen together', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    const inView = async (sel: string) => {
      const [top, bottom] = await page
        .locator(sel)
        .first()
        .evaluate((el) => {
          const r = el.getBoundingClientRect();
          return [r.top + window.scrollY, r.bottom + window.scrollY];
        });
      expect(top, sel).toBeGreaterThanOrEqual(0);
      expect(bottom, sel).toBeLessThanOrEqual(800);
    };
    await page.goto(P(6));
    await inView('[data-passage="6"] [data-equation="s4"]');
    await inView('[data-passage="6"] [data-figure="layered-net"]');
    await page.goto(P(7));
    await inView('[data-passage="7"] [data-figure="layered-net"]');
    await page.goto(P(8));
    await inView('[data-passage="8"] [data-figure="layered-net"]');
    await inView('[data-passage="8"] [data-control="bp-fwd-next"]');
    await page.goto(P(9));
    await inView('[data-passage="9"] [data-figure="layered-net"]');
  });
});
