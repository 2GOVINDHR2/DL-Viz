/**
 * Learning phase · How Neural Networks Learn · Stage 2 (ADR-121, ADR-123), in the built app. Every number is compared with the
 * engine (`gradients.ts`, `runNetwork`) or with the chain-rule terms built from its forward values (`chain.ts`); the
 * equation's selectable parts are checked against what they highlight in the graph.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { introChain, weightChain, weightInfo } from '../../src/learn/learning/chain';
import { HOUSES, START, START_NETS, runNetwork } from '../../src/learn/learning/experiment';
import { f3, lakh } from '../../src/learn/learning/format';
import {
  datasetGradients,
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

test('navigation: Stage 2 in the stage bar, its eleven passages, Stage 1 as a link', async ({ page }) => {
  await page.goto(P(1));
  const bar = page.locator('[data-value="stage-bar"]');
  await expect(bar.locator('[data-stage="2"]')).toHaveAttribute('aria-current', 'step');
  await expect(bar.locator('[data-stage="3"]')).toContainText('not yet available');
  await expect(bar.locator('[data-stage="3"] a')).toHaveCount(0);
  await expect(page.locator('.p21-seg')).toHaveCount(11);
  await expect(page.locator('[data-value="passage-count"]')).toContainText('Stage 2 · Section 1');
  await expect(page.locator('main')).toContainText('Learning · How Neural Networks Learn · Stage 2');
  for (let n = 2; n <= 11; n++) {
    await page.locator('[data-control="p21-next"]').click();
    await expect(page.locator('[data-value="passage-count"]')).toContainText(`Passage ${n} of 11`);
  }
  await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
  await page.goto('/#/learning/how-networks-learn/stage-2/12');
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

test('8: 2–2–2–1, guided: one path for H1 → G1, then A → H1’s two paths one at a time, then their sum', async ({
  page,
}) => {
  await page.goto(P(8));
  const s = passage(page, 8);
  const t = traceHouse(N2221, HOUSES[0]);
  const one = weightChain('n2221', N2221, t, 'H1', 'G1');
  const two = weightChain('n2221', N2221, t, 'A', 'H1');
  const eq = s.locator('[data-equation="s6"]');
  const terms = eq.locator('.eq-term');
  const state = (id: string) => lit(page, 8, id);
  const explain = s.locator('[data-value="s6-explain"]');
  // Guided only: no free connection selection, no "reveal all".
  await expect(s.locator('[data-control^="edge:"]')).toHaveCount(0);
  await expect(s.locator('[data-control="s6-reveal-all"]')).toHaveCount(0);

  // Step 1: H1 → G1, one path of four terms; the first term explained in five parts.
  await expect(s.locator('[data-value="s6-step"]')).toContainText('Step 1 of 6');
  await expect(eq.locator('[data-row]')).toHaveCount(1);
  await expect(terms).toHaveCount(4);
  for (const id of ['H1', 'H1-G1', 'G1', 'G1-Out', 'Out', 'Out-L', 'L'])
    expect(await state(id), id).toBe('true');
  for (const id of ['G2', 'A-H1', 'H1-G2']) expect(await state(id), id).toBe('false');
  await expect(explain).toHaveAttribute('data-kind', 'loss');
  await expect(s.locator('[data-value="s6-term-result"]')).toHaveText(
    `2 × (${f3(t.yhat)} − ${t.y}) = ${fixed3(2 * (t.yhat - t.y))}`,
  );
  for (const k of [
    'What is differentiated',
    'What it tells us',
    'Where the formula comes from',
    'With the numbers',
    'What it means here',
  ])
    await expect(explain).toContainText(k, { ignoreCase: true });
  await eq.locator('[data-control="s6-term:0:2"]').click();
  await expect(explain).toHaveAttribute('data-kind', 'sigmoid');
  const aG1 = t.layers[1].a[0];
  await expect(s.locator('[data-value="s6-term-result"]')).toContainText(
    `${f3(aG1)} × (1 − ${f3(aG1)}) = ${fixed3(aG1 * (1 - aG1))}`,
  );
  await expect(s.locator('[data-neuron="G1"]')).toHaveAttribute('data-focus', 'true');
  expect(one.rows).toHaveLength(1);
  expect(one.total).toBeCloseTo(t.back[1].dw[0][0], 9);
  await expect(s.locator('[data-value="s6-one-total"]')).toContainText(`= ${fixed3(one.total)}`);
  await expect(s.locator('[data-value="s6-one-multiply"]')).toContainText(
    `The product, ${fixed3(one.rows[0].product)}`,
  );

  // Step 2: A → H1; H1 feeds both G1 and G2 (half-lit); no route highlighted yet.
  await s.locator('[data-control="s6-next"]').click();
  await expect(s.locator('[data-value="s6-two-routes"]')).toBeVisible();
  for (const id of ['A', 'A-H1', 'H1']) expect(await state(id), id).toBe('true');
  for (const id of ['G1', 'G2', 'H1-G1', 'H1-G2']) expect(await state(id), id).toBe('soft');

  // Step 3: path 1 only, revealed one term at a time; Next waits for all six.
  await s.locator('[data-control="s6-next"]').click();
  await expect(terms).toHaveCount(1);
  await expect(s.locator('[data-control="s6-next"]')).toBeDisabled();
  for (const id of ['A-H1', 'H1-G1', 'G1', 'G1-Out']) expect(await state(id), id).toBe('true');
  for (const id of ['G2', 'H1-G2', 'G2-Out']) expect(await state(id), id).toBe('false');
  for (let k = 2; k <= 6; k++) {
    await s.locator('[data-control="s6-reveal"]').click();
    await expect(terms).toHaveCount(k);
    // The new term is explained at once, with its actual number.
    await expect(s.locator('[data-value="s6-term-result"]')).toContainText(
      fixed3(two.rows[0].terms[k - 1].value),
    );
  }
  await expect(s.locator('[data-value="s6-p1"]')).toContainText(`= ${fixed3(two.rows[0].product)}`);
  await expect(s.locator('[data-value="s6-val-lhs"]')).toHaveText('?');
  // Revisit an earlier term: explanation and focus change, nothing is hidden or reset.
  await eq.locator('[data-control="s6-term:0:1"]').click();
  await expect(explain).toHaveAttribute('data-kind', 'out');
  await expect(s.locator('[data-value="s6-term-result"]')).toContainText('= 90.000');
  await expect(terms).toHaveCount(6);
  await expect(s.locator('[data-control="s6-next"]')).toBeEnabled();

  // Step 4: path 2 lit, path 1 kept half-lit; the same reveal.
  await s.locator('[data-control="s6-next"]').click();
  await expect(eq.locator('[data-row]')).toHaveCount(2);
  await expect(eq.locator('[data-row="0"]')).toHaveClass(/eq-row-soft/);
  for (const id of ['G2', 'H1-G2', 'G2-Out']) expect(await state(id), id).toBe('true');
  for (const id of ['G1', 'H1-G1', 'G1-Out']) expect(await state(id), id).toBe('soft');
  for (let k = 2; k <= 6; k++) await s.locator('[data-control="s6-reveal"]').click();
  await expect(terms).toHaveCount(12);
  await expect(s.locator('[data-value="s6-p2"]')).toContainText(`= ${fixed3(two.rows[1].product)}`);
  await eq.locator('[data-control="s6-term:0:3"]').click();
  await expect(explain).toHaveAttribute('data-kind', 'between');
  await expect(terms).toHaveCount(12);
  await eq.locator('[data-control="s6-term:1:3"]').click();
  await expect(s.locator('[data-value="s6-term-result"]')).toContainText('= −3.000');
  await expect(s.locator('[data-edge="H1-G2"]')).toHaveClass(/p22-edge-focus/);

  // Step 5: both paths lit; the sum equals the engine's gradient.
  await s.locator('[data-control="s6-next"]').click();
  for (const id of ['G1', 'G2', 'H1-G1', 'H1-G2', 'G1-Out', 'G2-Out'])
    expect(await state(id), id).toBe('true');
  const engine = t.back[0].dw[0][0];
  expect(two.rows).toHaveLength(2);
  expect(two.rows[0].product + two.rows[1].product).toBeCloseTo(engine, 9);
  await expect(s.locator('[data-value="s6-sum-total"]')).toContainText(`= ${fixed3(two.total)}`);
  await expect(s.locator('[data-value="s6-engine"]')).toContainText(`= ${fixed3(engine)}: the same number`);
  await expect(s.locator('[data-value="s6-val-lhs"]')).toHaveText(fixed3(two.total));
  await expect(s.locator('[data-value="s6-sum"]')).toContainText('Why the two paths add');

  // Step 6: comparison and recap; Back returns without losing anything.
  await s.locator('[data-control="s6-next"]').click();
  await expect(s.locator('[data-value="s6-compare"]')).toContainText('One downstream path');
  await expect(s.locator('[data-value="s6-compare"]')).toContainText('Sum of two chain-rule products');
  await expect(s.locator('[data-value="closing"]')).toContainText(
    'A weight can influence the loss through one or more downstream paths.',
  );
  await expect(s.locator('[data-control="s6-next"]')).toBeDisabled();
  await s.locator('[data-control="s6-back"]').click();
  await s.locator('[data-control="s6-back"]').click();
  await expect(terms).toHaveCount(12);
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(3);
});

test('9: backpropagation step by step; every number is the engine’s; backward is drawn apart from forward', async ({
  page,
}) => {
  await page.goto(P(9));
  const s = passage(page, 9);
  await expect(s.locator('[data-value="s7-definition"]')).toHaveText(
    'Backpropagation is the process of calculating gradients for the network’s parameters by propagating information about the loss backwards through the network using the chain rule.',
  );
  await expect(s.locator('[data-value="s7-forward"]')).toContainText('Forward pass');
  await expect(s.locator('[data-value="s7-backward"]')).toContainText('Backward pass');
  await s.locator('[data-control="s7-house:1"]').click();
  const t = traceHouse(N2221, HOUSES[1]);
  await expect(s.locator('[data-back]')).toHaveCount(0);
  await s.locator('[data-control="s7-step"]').click();
  await expect(s.locator('[data-value="s7-dyhat"]')).toHaveText(
    `∂L/∂ŷ = 2(ŷ − y) = 2 × (${f3(t.yhat)} − 60) = ${f3(t.dyhat)}`,
  );
  await expect(s.locator('[data-back]')).toHaveCount(1);
  await expect(s.locator('[data-value="note-Out"]')).toContainText(f3(t.dyhat));
  await s.locator('[data-control="s7-step"]').click();
  for (const [k, g] of ['G1', 'G2'].entries()) {
    await expect(s.locator(`[data-value="s7-${g}"]`)).toContainText(`= ${f3(t.back[2].dIn[k])}`);
    await expect(s.locator(`[data-value="s7-${g}"]`)).toContainText(`= ${f3(t.back[1].dz[k])}`);
    await expect(s.locator(`[data-value="note-${g}"]`)).toContainText(f3(t.back[1].dz[k]));
  }
  await expect(s.locator('[data-back]')).toHaveCount(3);
  await s.locator('[data-control="s7-step"]').click();
  for (const [k, h] of ['H1', 'H2'].entries()) {
    await expect(s.locator(`[data-value="s7-${h}"]`)).toContainText(`= ${f3(t.back[1].dIn[k])}`);
    await expect(s.locator(`[data-value="s7-${h}"]`)).toContainText(`= ${f3(t.back[0].dz[k])}`);
  }
  await expect(s.locator('[data-back]')).toHaveCount(7);
  await s.locator('[data-control="s7-step"]').click();
  await expect(s.locator('[data-back]')).toHaveCount(11); // every connection: 4 + 4 + 2 weights and Out → L
  const table = s.locator('[data-value="s7-weights"] tbody tr');
  await expect(table).toHaveCount(10);
  for (const [f, to] of [
    ['A', 'H1'],
    ['R', 'H2'],
    ['H2', 'G1'],
    ['G1', 'Out'],
  ]) {
    const wi = weightInfo('n2221', N2221, f, to);
    await expect(s.locator(`[data-value="s7-dw-${f}-${to}"]`)).toHaveText(
      f3(t.back[wi.layer].dw[wi.j][wi.i]),
    );
  }
  await expect(s.locator('[data-control="s7-step"]')).toBeDisabled();
});

test('10: one weight’s gradient: each local derivative, its graph step, and the total equal to the engine', async ({
  page,
}) => {
  await page.goto(P(10));
  const s = passage(page, 10);
  const eq = s.locator('[data-equation="s8"]');
  await s.locator('[data-control="s8-house:2"]').click();
  const t = traceHouse(N2221, HOUSES[2]);
  for (const [f, to] of [
    ['A', 'H1'],
    ['H2', 'G1'],
    ['G2', 'Out'],
  ] as const) {
    await edge(page, 10, `${f}-${to}`);
    const c = weightChain('n2221', N2221, t, f, to);
    const wi = weightInfo('n2221', N2221, f, to);
    const engine = t.back[wi.layer].dw[wi.j][wi.i];
    await expect(eq.locator('[data-row]')).toHaveCount(c.rows.length);
    for (const [ri, r] of c.rows.entries())
      for (const [ti, term] of r.terms.entries()) {
        await eq.locator(`[data-control="s8-term:${ri}:${ti}"]`).click();
        await expect(s.locator('[data-value="s8-term-result"]')).toContainText(f3(term.value));
        for (const m of term.marks)
          expect(await lit(page, 10, m), `${f}-${to} ${term.key} ${m}`).toBe('true');
      }
    await eq.locator('[data-control="s8-lhs"]').click();
    await expect(s.locator('[data-value="s8-total"]')).toContainText(`= ${f3(c.total)}`);
    await expect(s.locator('[data-value="s8-engine"]')).toContainText(`∂L/∂w = ${f3(engine)}`);
    expect(c.total).toBeCloseTo(engine, 9);
  }
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(3);
});

test('11: forward pass, MSE, backward pass, gradients of the MSE; conclusion; Stage 3 not available', async ({
  page,
}) => {
  await page.goto(P(11));
  const s = passage(page, 11);
  const g = datasetGradients(N2221);
  await expect(s.locator('[data-value="node-Out"]')).toHaveCount(0);
  await expect(s.locator('[data-control="s9-backward"]')).toBeDisabled();
  await s.locator('[data-control="s9-forward"]').click();
  for (let i = 0; i < 3; i++) {
    await expect(s.locator(`[data-value="s9-pred-${i}"]`)).toHaveText(f3(g.traces[i].yhat));
    await expect(s.locator(`[data-value="s9-loss-${i}"]`)).toHaveText(f3(g.traces[i].loss));
  }
  await expect(s.locator('[data-value="s9-mse"]')).toHaveText(`${f3(g.mse)} lakh²`);
  await expect(s.locator('[data-value="edge-label-A-H1"]')).toHaveText('1.4');
  await s.locator('[data-control="s9-backward"]').click();
  await expect(s.locator('[data-value="edge-label-A-H1"]')).toHaveText(`∇ ${f3(g.dw[0][0][0])}`);
  await edge(page, 11, 'H1-G2');
  const wi = weightInfo('n2221', N2221, 'H1', 'G2');
  await expect(s.locator('[data-value="s9-grad"]')).toHaveText(
    `∂MSE/∂w = (${g.traces.map((t) => f3(t.back[1].dw[wi.j][wi.i])).join(' + ')}) / 3 = ${f3(g.dw[1][wi.j][wi.i])}`,
  );
  await expect(s.locator('[data-value="s9-weight"]')).toContainText('= −3 (unchanged)');
  await expect(s.locator('[data-value="closing"]')).toContainText(
    'We can now calculate how each weight influences the network’s loss. The next step is to use these gradients to update the weights and improve the network’s predictions.',
  );
  await expect(s.locator('[data-value="s9-next"]')).toContainText(
    'Stage 3 · Updating Weights and Observing Learning',
  );
  await expect(s.locator('[data-value="s9-next"]')).toContainText('not available yet');
  await expect(s.locator('[data-value="s9-next"] a')).toHaveCount(0);
});

test('no slide changes a parameter: after every interaction the networks still compute their starting values', async ({
  page,
}) => {
  await page.goto(P(7));
  await passage(page, 7).locator('[data-control="edge:A-H1"]').click();
  await passage(page, 7).locator('[data-control="s5-try:0.1"]').click();
  await page.goto(P(9));
  for (let i = 0; i < 4; i++) await passage(page, 9).locator('[data-control="s7-step"]').click();
  await page.goto(P(11));
  await passage(page, 11).locator('[data-control="s9-forward"]').click();
  await passage(page, 11).locator('[data-control="s9-backward"]').click();
  await page.locator('[data-control="passage:7"]').click();
  await passage(page, 7).locator('[data-control="s5-restore"]').click();
  await expect(passage(page, 7).locator('[data-value="node-Out"]')).toHaveText(
    f3(traceHouse(N221, HOUSES[0]).yhat),
  );
  await page.locator('[data-control="passage:10"]').click();
  await expect(passage(page, 10).locator('[data-value="node-Out"]')).toHaveText(
    f3(traceHouse(N2221, HOUSES[0]).yhat),
  );
  await expect(passage(page, 10).locator('[data-value="edge-label-A-H1"]')).toHaveText('1.4');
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
    8: ['s6-term:0:2', 's6-next', 's6-next', 's6-reveal', 's6-reveal'],
    9: ['s7-step', 's7-step', 's7-step'],
    10: ['s8-term:0:2'],
    11: ['s9-forward', 's9-backward', 'edge:A-H1'],
  };
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    for (let n = 1; n <= 11; n++) {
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
      for (let n = 1; n <= 11; n++) {
        await page.goto(P(n));
        await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
        if (n === 8) {
          // The widest state: both paths, twelve terms.
          const c = (k: string) => passage(page, 8).locator(`[data-control="${k}"]`).click();
          await c('s6-next');
          await c('s6-next');
          for (let k = 0; k < 5; k++) await c('s6-reveal');
          await c('s6-next');
          for (let k = 0; k < 5; k++) await c('s6-reveal');
          await c('s6-next');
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
    await page.goto(P(9));
    await inView('[data-passage="9"] [data-figure="layered-net"]');
    await inView('[data-passage="9"] [data-control="s7-step"]');
    await page.goto(P(10));
    await inView('[data-passage="10"] [data-figure="layered-net"]');
  });
});
