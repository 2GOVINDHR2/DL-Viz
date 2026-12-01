/**
 * Learning phase · How Neural Networks Learn · Stage 1 (ADR-120), in the built app. Every value shown is compared with
 * `loss.ts` (the learner's predictions) or the engine run in `experiment.ts` (the network's predictions and loss).
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { HOUSES, START, runNetwork } from '../../src/learn/learning/experiment';
import { absoluteError, mse, signedError, squaredError } from '../../src/learn/learning/loss';

const P = (n: number) => `/#/learning/how-networks-learn/stage-1/${n}`;
const passage = (page: Page, n: number) => page.locator(`[data-passage="${n}"]`);
const fmt = (v: number) => {
  const s = (Math.round(v * 100) / 100).toFixed(2).replace(/\.?0+$/, '');
  return (s === '-0' ? '0' : s).replace('-', '−');
};
const set = async (page: Page, control: string, v: number) => {
  const f = page.locator(`[data-control="${control}:exact"]`);
  await f.fill(String(v));
  await f.press('Enter');
};
const net = runNetwork(START);

test('navigation: the stage bar shows Stage 1, Stage 2 as a link, and Stage 3 as not yet available', async ({
  page,
}) => {
  await page.goto('/#/');
  await page.locator('[data-control="go-learning"]').click();
  await expect(page).toHaveURL(/#\/learning\/how-networks-learn\/stage-1\/1$/);
  const bar = page.locator('[data-value="stage-bar"]');
  await expect(bar.locator('[data-stage="1"]')).toHaveAttribute('aria-current', 'step');
  await expect(bar.locator('[data-stage="2"] a')).toHaveAttribute(
    'href',
    '#/learning/how-networks-learn/stage-2/1',
  );
  await expect(bar.locator('[data-stage="2"]')).not.toContainText('not yet available');
  await expect(bar.locator('[data-stage="3"]')).toContainText('not yet available');
  await expect(bar.locator('[data-stage="3"] a')).toHaveCount(0);
  await expect(page.locator('[data-value="passage-count"]')).toContainText('Stage 1 · Section 1');
  await expect(page.locator('.p21-seg')).toHaveCount(5);
  await page.locator('[data-control="p21-next"]').click();
  await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 2 of 5');
  await expect(
    page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Learning' }),
  ).toHaveAttribute('aria-current', 'page');
  // Stage 3 has no address yet.
  await page.goto('/#/learning/how-networks-learn/stage-3/1');
  await expect(page.locator('main')).toContainText(/not found/i);
});

test('1: the network’s prediction (engine) against the actual price; the need to measure error', async ({
  page,
}) => {
  await page.goto(P(1));
  const s1 = passage(page, 1);
  expect(net.predictions[0]).toBeCloseTo(40, 9);
  await expect(s1.locator('[data-value="s1-area"]')).toHaveText('100 m²');
  await expect(s1.locator('[data-value="s1-prediction"]')).toHaveText(`₹${fmt(net.predictions[0])} lakh`);
  await expect(s1.locator('[data-value="s1-actual"]')).toHaveText('₹45 lakh');
  await expect(s1.locator('[data-value="node-Price"]')).toHaveText(fmt(net.predictions[0]));
  await expect(s1.locator('[data-value="closing"]')).toHaveCount(0);
  await expect(s1).not.toContainText(/\(y − ŷ\)|squared|MSE/);
  await s1.locator('[data-control="s1-answer:0"]').click();
  await expect(s1.locator('[data-value="s1-feedback"]')).toContainText('✕');
  await s1.locator('[data-control="s1-answer:1"]').click();
  await expect(s1.locator('[data-value="s1-feedback"]')).toContainText('₹5 lakh away');
  await expect(s1.locator('[data-value="closing"]')).toContainText(
    'we need a way to measure how far its predictions are from the actual values',
  );
});

test('2: signed and absolute error follow the prediction; the marker and distance follow too', async ({
  page,
}) => {
  await page.goto(P(2));
  const s2 = passage(page, 2);
  const check = async (p: number) => {
    await expect(s2.locator('[data-value="s2-prediction"]')).toHaveText(fmt(p));
    await expect(s2.locator('[data-control="s2-pred:exact"]')).toHaveValue(String(p));
    await expect(s2.locator('[data-control="s2-pred"]')).toHaveValue(String(p));
    const e = signedError(45, p);
    await expect(s2.locator('[data-value="s2-signed"]')).toHaveText(
      `45 − ${fmt(p)} = ${e > 0 ? '+' : ''}${fmt(e)}`,
    );
    await expect(s2.locator('[data-value="s2-absolute"]')).toHaveText(fmt(absoluteError(45, p)));
    await expect(s2.locator('[data-value="s2-direction"]')).toContainText(
      e > 0 ? 'underestimates' : e < 0 ? 'overestimates' : 'exact',
    );
    // The marker sits at the prediction on the line (x = 34 + (p − 20) / 50 × 572), and the distance shows |e|.
    const cx = Number(await s2.locator('[data-value="prediction-marker"]').getAttribute('cx'));
    expect(cx).toBeCloseTo(34 + ((p - 20) / 50) * 572, 6);
    if (e === 0) await expect(s2.locator('[data-value="distance"]')).toHaveCount(0);
    else await expect(s2.locator('[data-value="distance"]')).toContainText(`distance ${fmt(Math.abs(e))}`);
  };
  await check(40); // the network's own prediction
  await s2.locator('[data-control="s2-try:50"]').click();
  await check(50);
  await expect(s2.locator('[data-value="s2-signed"]')).toHaveText('45 − 50 = −5');
  await expect(s2.locator('[data-value="s2-absolute"]')).toHaveText('5');
  await s2.locator('[data-control="s2-try:45"]').click();
  await check(45);
  for (const v of [32.5, 61, 20, 70]) {
    await set(page, 's2-pred', v);
    await check(v);
  }
  // Drag the slider: values follow every position.
  const sl = s2.locator('[data-control="s2-pred"]');
  const b = (await sl.boundingBox())!;
  await page.mouse.move(b.x + 6, b.y + b.height / 2);
  await page.mouse.down();
  await page.mouse.move(b.x + b.width * 0.6, b.y + b.height / 2, { steps: 6 });
  await page.mouse.up();
  await check(Number(await sl.inputValue()));
  await s2.locator('[data-control="s2-pred-reset"]').click();
  await check(40);
  await expect(s2.locator('[data-value="closing"]')).toContainText(
    'Prediction error tells us how far the network’s prediction is from the actual target.',
  );
  await expect(s2).not.toContainText(/squared|MSE/i);
});

test('3: squared error follows the prediction; never negative, symmetric, grows faster', async ({ page }) => {
  await page.goto(P(3));
  const s3 = passage(page, 3);
  await expect(s3.locator('[data-value="formula"]')).toContainText('L = (y − ŷ)²');
  const check = async (p: number) => {
    const L = squaredError(45, p);
    await expect(s3.locator('[data-value="s3-prediction"]')).toHaveText(fmt(p));
    await expect(s3.locator('[data-value="s3-absolute"]')).toHaveText(fmt(absoluteError(45, p)));
    await expect(s3.locator('[data-value="s3-squared"]')).toHaveText(`(45 − ${fmt(p)})² = ${fmt(L)}`);
    await expect(s3.locator('[data-figure="loss-curve"]')).toContainText(
      `L = ${L % 1 === 0 ? L : L.toFixed(2)}`,
    );
    expect(L).toBeGreaterThanOrEqual(0);
  };
  await check(40);
  await expect(s3.locator('[data-value="s3-squared"]')).toHaveText('(45 − 40)² = 25');
  await set(page, 's3-pred', 50);
  await check(50);
  await expect(s3.locator('[data-value="s3-squared"]')).toHaveText('(45 − 50)² = 25');
  for (const v of [43, 41, 47.5, 20]) {
    await set(page, 's3-pred', v);
    await check(v);
  }
  for (const k of [1, 2, 3, 4, 5])
    await expect(s3.locator(`[data-value="s3-growth-${k}"]`)).toHaveText(String(k * k));
  await s3.locator('[data-control="s3-pred-reset"]').click();
  await check(40);
  await expect(s3).not.toContainText(/gradient|derivative/i);
});

test('4: each squared error and the MSE follow all three predictions; reset; the engine agrees', async ({
  page,
}) => {
  await page.goto(P(4));
  const s4 = passage(page, 4);
  const check = async (preds: number[]) => {
    const rows = HOUSES.map((h, i) => ({ y: h.actual, yhat: preds[i] }));
    for (const [i, h] of HOUSES.entries()) {
      await expect(s4.locator(`[data-value="s4-pred-${i}"]`)).toHaveText(fmt(preds[i]));
      await expect(s4.locator(`[data-value="s4-sq-${i}"]`)).toHaveText(
        `(${h.actual} − ${fmt(preds[i])})² = ${fmt(squaredError(h.actual, preds[i]))}`,
      );
      await expect(s4.locator(`[data-value="bar-${i}"]`)).toContainText(
        fmt(squaredError(h.actual, preds[i])),
      );
    }
    const m = mse(rows);
    await expect(s4.locator('[data-value="s4-mse"]')).toHaveText(
      `MSE = (${rows.map((r) => fmt(squaredError(r.y, r.yhat))).join(' + ')}) / 3 = ${fmt(m)} lakh²`,
    );
    await expect(s4.locator('[data-value="mean-line"]')).toContainText(
      `MSE = ${m % 1 === 0 ? m : m.toFixed(2)}`,
    );
  };
  await check([40, 56, 84]);
  await expect(s4.locator('[data-value="s4-mse"]')).toHaveText('MSE = (25 + 16 + 16) / 3 = 19 lakh²');
  // The network's own loss, from the engine.
  expect(net.mse).toBeCloseTo(19, 9);
  await expect(s4.locator('[data-value="s4-network"]')).toContainText(`MSE = ${fmt(net.mse)} lakh²`);
  // One prediction at a time.
  await set(page, 's4-pred:1', 60);
  await check([40, 60, 84]);
  await set(page, 's4-pred:2', 100);
  await check([40, 60, 100]);
  await set(page, 's4-pred:0', 45);
  await check([45, 60, 100]);
  await s4.locator('[data-control="s4-reset"]').click();
  await check([40, 56, 84]);
  await expect(s4.locator('[data-control="s4-reset"]')).toBeDisabled();
  await expect(s4).toContainText('lakh² (not in lakh)');
});

test('5: other loss functions, and the transition to Stage 2', async ({ page }) => {
  await page.goto(P(5));
  const s5 = passage(page, 5);
  for (const [name, use] of [
    ['Mean Squared Error', 'Regression'],
    ['Binary Cross-Entropy', 'Binary classification'],
    ['Categorical Cross-Entropy', 'Multiclass classification'],
  ])
    await expect(s5.locator('[data-value="s5-losses"]')).toContainText(`${name}${use}`);
  await expect(s5.locator('[data-value="closing"]')).toContainText(
    'How can it determine which weights need to change, and by how much?',
  );
  await expect(s5.locator('[data-value="s5-next"]')).toContainText('Stage 2 · Gradients and Backpropagation');
  await expect(s5.locator('[data-value="s5-next"]')).not.toContainText('not available yet');
  await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
  await s5.locator('[data-control="go-stage-2"]').click();
  await expect(page).toHaveURL(/#\/learning\/how-networks-learn\/stage-2\/1$/);
});

test('accessibility of every slide after interaction, both themes (axe, WCAG 2.1 AA)', async ({ page }) => {
  test.setTimeout(120_000);
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    for (let n = 1; n <= 5; n++) {
      await page.goto(P(n));
      await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
      if (n === 1) await page.locator('[data-control="s1-answer:1"]').click();
      if (n === 2) await page.locator('[data-control="s2-try:50"]').click();
      if (n === 4) await set(page, 's4-pred:1', 62);
      // Measure the settled page, not a frame of the passage's fade-in.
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
    test(`${w}×${h}: no slide overflows or clips a control; the page uses the width; one-row navigation`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: w, height: h });
      for (let n = 1; n <= 5; n++) {
        await page.goto(P(n));
        await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
        const r = await page.evaluate((k) => {
          const sec = document.querySelector(`[data-passage="${k}"]`)!;
          const box = sec.getBoundingClientRect();
          const out: string[] = [];
          for (const el of sec.querySelectorAll<HTMLElement>('button, input, select, svg, table')) {
            const b = el.getBoundingClientRect();
            if (b.width === 0 && b.height === 0) continue;
            if (b.left < box.left - 1 || b.right > box.right + 1)
              out.push(`${el.tagName}${el.dataset.control ? ':' + el.dataset.control : ''}`);
          }
          return {
            overflow: document.documentElement.scrollWidth - window.innerWidth,
            width: box.width,
            clipped: out,
          };
        }, n);
        expect(r.overflow, `slide ${n}`).toBeLessThanOrEqual(0);
        expect(r.clipped, `slide ${n}`).toEqual([]);
        expect(r.width, `slide ${n}`).toBeGreaterThanOrEqual(Math.min(w - 80, 1500));
      }
      expect(await page.locator('.lv-header').evaluate((e) => e.getBoundingClientRect().height)).toBeLessThan(
        80,
      );
    });
  }

  test('1280×800: each slide’s visual and its numbers are on screen together', async ({ page }) => {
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
    await page.goto(P(1));
    await inView('[data-value="s1-facts"]');
    await inView('[data-question="s1"]');
    await page.goto(P(2));
    await inView('[data-figure="price-line"]');
    await inView('[data-control="s2-pred"]');
    await inView('[data-value="s2-values"]');
    await page.goto(P(3));
    await inView('[data-figure="loss-curve"]');
    await inView('[data-control="s3-pred"]');
    await inView('[data-value="s3-values"]');
    await page.goto(P(4));
    await inView('[data-value="s4-table"]');
    await inView('[data-value="s4-mse"]');
    await inView('[data-figure="squared-bars"]');
  });
});
