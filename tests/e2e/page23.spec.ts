/**
 * Page 2.3 · From Inputs to Predictions (ADR-119), in the built app. Every number, region and curve the page shows is
 * compared with the same `compute.ts` functions it uses (engine forward passes; the step function's definition).
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { EMAILS, byId } from '../../src/learn/page21/data';
import {
  activationValues,
  composeLinear,
  correctCount,
  predict,
  runNet,
  scoreGrid,
} from '../../src/learn/page23/compute';
import { BIAS_POINTS, EMAIL_NET, XOR_POINTS, actNet } from '../../src/learn/page23/data';

const P = (n: number) => `/#/page-2-3/${n}`;
const s3 = (v: number) => v.toFixed(3).replace('-', '−');
const s2 = (v: number) => v.toFixed(2).replace('-', '−');
const passage = (page: Page, n: number) => page.locator(`[data-passage="${n}"]`);
const count = (page: Page) => page.locator('[data-value="passage-count"]');
const IDS = [['L', 'W', 'S', 'F'], ['H1', 'H2'], ['G1', 'G2'], ['Out']];
const press = async (page: Page, sel: string) => {
  await page.locator(sel).focus();
  await page.keyboard.press('Enter');
};

test('navigation: nine passages in three sections, from Home and the navigation bar', async ({ page }) => {
  await page.goto('/#/');
  await page.locator('[data-control="go-page-2-3"]').click();
  await expect(count(page)).toContainText(
    'Section 1 · From Network Computations to Prediction · Passage 1 of 9',
  );
  await expect(page.locator('.p21-seg')).toHaveCount(9);
  await expect(
    page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Inputs to Predictions' }),
  ).toHaveAttribute('aria-current', 'page');
  await page.locator('[data-control="p21-next"]').click();
  await expect(count(page)).toContainText('Passage 2 of 9');
  await page.locator('[data-control="passage:5"]').click();
  await expect(count(page)).toContainText(
    'Section 2 · Why Do Neurons Perform These Computations? · Passage 5 of 9',
  );
  await page.locator('[data-control="passage:9"]').click();
  await expect(count(page)).toContainText('Section 3 · Putting It All Together · Passage 9 of 9');
  await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
});

test('1: the 4–2–2–1 network and its four layers', async ({ page }) => {
  await page.goto(P(1));
  const p1 = passage(page, 1);
  const fig = p1.locator('[data-figure="layered-net"]');
  await expect(fig).toHaveAttribute('data-layers', '4-2-2-1');
  for (const [l, text] of [
    [0, 'four characteristics'],
    [1, 'H1 and H2 each combine'],
    [2, 'second stage of computation'],
    [3, 'final score'],
  ] as const) {
    await p1.locator(`[data-control="p1-layer:${l}"]`).click();
    await expect(p1.locator('[data-value="p1-role"]')).toContainText(text);
    await expect(fig.locator('.p22-band-on')).toHaveAttribute('data-layer-index', String(l));
  }
  await expect(p1).not.toContainText(/forward propagation/i);
});

test.describe('2: follow the computation', () => {
  test('every stage shows the engine’s values; every neuron can be inspected; on every email', async ({
    page,
  }) => {
    test.setTimeout(120_000);
    await page.goto(P(2));
    const p2 = passage(page, 2);
    const fig = p2.locator('[data-figure="layered-net"]');
    const stage = p2.locator('[data-value="p2-stage"]');
    for (const e of EMAILS) {
      await p2.locator(`[data-control="p2-email:${e.id}"]`).click();
      const run = runNet(EMAIL_NET, e.x);
      await expect(stage).toHaveAttribute('data-stage', '1');
      for (const [i, f] of IDS[0].entries())
        await expect(fig.locator(`[data-value="node-${f}"]`)).toHaveText(String(e.x[i]));
      await expect(fig.locator('[data-value="node-H1"]')).toHaveCount(0);
      // Stage 2: the inputs travel, then the first hidden layer's values appear.
      await press(page, '[data-control="p2-next"]');
      await expect(fig.locator('[data-packet]')).toHaveCount(8);
      for (const [j, h] of ['H1', 'H2'].entries())
        await expect(fig.locator(`[data-value="node-${h}"]`)).toHaveText(s3(run.layers[0][j].score), {
          timeout: 4000,
        });
      await expect(fig.locator('[data-value="node-G1"]')).toHaveCount(0);
      await press(page, '[data-control="p2-next"]'); // 3: H1, H2 → G1, G2
      await expect(p2.locator('[data-value="p2-handover-1"]')).toContainText(
        `H1 = ${s3(run.layers[0][0].score)} and H2 = ${s3(run.layers[0][1].score)}`,
      );
      await press(page, '[data-control="p2-next"]'); // 4
      for (const [j, g] of ['G1', 'G2'].entries())
        await expect(fig.locator(`[data-value="node-${g}"]`)).toHaveText(s3(run.layers[1][j].score));
      await press(page, '[data-control="p2-next"]'); // 5
      await press(page, '[data-control="p2-next"]'); // 6
      await expect(fig.locator('[data-value="node-Out"]')).toHaveText(`score ${s3(run.score)}`);
      await press(page, '[data-control="p2-next"]'); // 7
      await expect(stage).toHaveAttribute('data-stage', '7');
      await expect(p2.locator('[data-value="p2-prediction"] [data-label]').first()).toHaveAttribute(
        'data-label',
        predict(run.score) ? 'suspicious' : 'legitimate',
      );
      await expect(p2.locator('[data-value="p2-prediction"] [data-label]').last()).toHaveAttribute(
        'data-label',
        e.actual,
      );
      // Inspect every neuron: incoming values, contributions, bias, pre-activation, activation and output.
      for (let l = 1; l < 4; l++)
        for (const [j, id] of IDS[l].entries()) {
          await press(page, `[data-passage="2"] [data-neuron="${id}"]`);
          const n = run.layers[l - 1][j];
          const box = p2.locator(`[data-value="inspect-${id}"]`);
          for (let i = 0; i < n.x.length; i++)
            await expect(box.locator(`[data-value="inspect-${id}-c${i}"]`)).toContainText(
              s3(n.contributions[i]),
            );
          await expect(box.locator(`[data-value="inspect-${id}-z"]`)).toContainText(
            `bias ${n.b.toFixed(1).replace('-', '−')} = pre-activation z = ${s2(n.z)}`,
          );
          await expect(box.locator(`[data-value="inspect-${id}-out"]`)).toContainText(
            `output ${s3(n.score)}`,
          );
        }
    }
  });

  test('back, replay (which plays every stage in order) and restart', async ({ page }) => {
    await page.goto(P(2));
    const p2 = passage(page, 2);
    const stage = p2.locator('[data-value="p2-stage"]');
    await press(page, '[data-control="p2-stage:5"]');
    await expect(stage).toHaveAttribute('data-stage', '5');
    await press(page, '[data-control="p2-back"]');
    await expect(stage).toHaveAttribute('data-stage', '4');
    await press(page, '[data-control="p2-restart"]');
    await expect(stage).toHaveAttribute('data-stage', '1');
    await expect(p2.locator('[data-value="node-H1"]')).toHaveCount(0);
    await press(page, '[data-control="p2-replay"]');
    await expect(stage).toHaveAttribute('data-stage', '2', { timeout: 5000 });
    await expect(stage).toHaveAttribute('data-stage', '7', { timeout: 25_000 });
    await expect(p2.locator('[data-value="node-Out"]')).toHaveText(
      `score ${s3(runNet(EMAIL_NET, byId('main').x).score)}`,
    );
  });
});

test('3: the slice’s regions are the network’s; selecting a point runs it through the network', async ({
  page,
}) => {
  await page.goto(P(3));
  const p3 = passage(page, 3);
  const plot = p3.locator('[data-figure="region-plot"]');
  await expect(p3.locator('[data-value="p3-slice"]')).toContainText('two-dimensional slice');
  await expect(p3.locator('[data-value="p3-slice"]')).toContainText('four-dimensional input space');
  for (const [L, S] of [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
  ] as const) {
    await p3.locator(`[data-control="p3-fix-L:${L}"]`).click();
    await p3.locator(`[data-control="p3-fix-S:${S}"]`).click();
    const grid = scoreGrid(EMAIL_NET, (u, v) => [L, u, S, v], 40, -0.25, 1.25);
    const ones = grid.flat().filter((s) => s >= 0.5).length;
    await expect(plot.locator('.p22-region-1')).toHaveCount(ones);
    await expect(plot.locator('.p22-region-0')).toHaveCount(1600 - ones);
    const onSlice = EMAILS.filter((e) => e.x[0] === L && e.x[2] === S);
    await expect(plot.locator('[data-point]')).toHaveCount(onSlice.length);
    for (const e of onSlice) {
      await press(page, `[data-passage="3"] [data-point="${e.id}"]`);
      const run = runNet(EMAIL_NET, e.x);
      await expect(plot.locator(`[data-point="${e.id}"]`)).toHaveAttribute('aria-pressed', 'true');
      await expect(p3.locator('[data-value="p3-layers"]')).toContainText(
        `Layer 1: (${run.layers[0].map((n) => s3(n.score)).join(', ')}) → layer 2: (${run.layers[1].map((n) => s3(n.score)).join(', ')}) → score ${s3(run.score)}`,
      );
      await expect(p3.locator('[data-value="p3-sync"] [data-label]').first()).toHaveAttribute(
        'data-label',
        predict(run.score) ? 'suspicious' : 'legitimate',
      );
      await expect(p3.locator('[data-value="inspect-Out-out"]')).toContainText(s3(run.score));
      // The region under the point is the predicted class.
      const cell =
        grid[Math.min(39, Math.floor(((1.25 - e.x[3]) / 1.5) * 40))][
          Math.min(39, Math.floor(((e.x[1] + 0.25) / 1.5) * 40))
        ];
      expect(predict(cell)).toBe(predict(run.score));
    }
  }
  // Choosing an email elsewhere moves the slice to its links and sender values.
  await p3.locator('[data-control="p3-email:main"]').click();
  await expect(p3.locator('[data-control="p3-fix-L:1"]')).toHaveAttribute('aria-checked', 'true');
  await expect(p3.locator('[data-control="p3-fix-S:1"]')).toHaveAttribute('aria-checked', 'true');
  await expect(plot.locator('[data-point="main"]')).toHaveAttribute('aria-pressed', 'true');
});

test('4: forward propagation named after the experience; score, prediction and actual label apart; replay', async ({
  page,
}) => {
  await page.goto(P(4));
  const p4 = passage(page, 4);
  await expect(p4.locator('[data-value="p4-definition"]')).toContainText(
    'Forward propagation is the process through which information travels from the input layer',
  );
  for (const e of EMAILS) {
    await p4.locator(`[data-control="p4-email:${e.id}"]`).click();
    const s = runNet(EMAIL_NET, e.x).score;
    await expect(p4.locator('[data-value="term-score"]')).toHaveText(s3(s));
    await expect(p4.locator('[data-value="term-prediction"] [data-label]')).toHaveAttribute(
      'data-label',
      predict(s) ? 'suspicious' : 'legitimate',
    );
    await expect(p4.locator('[data-value="term-actual"] [data-label]')).toHaveAttribute(
      'data-label',
      e.actual,
    );
  }
  await expect(p4.locator('[data-term]')).toHaveCount(3);
  await press(page, '[data-control="p4fp-replay"]');
  await expect(p4.locator('[data-value="p4fp-stage"]')).toHaveAttribute('data-stage', '7', {
    timeout: 25_000,
  });
});

test('5: bias off keeps the boundary through the origin; bias on shifts it; weights unchanged', async ({
  page,
}) => {
  await page.goto(P(5));
  const p5 = passage(page, 5);
  const plot = p5.locator('[data-figure="region-plot"]');
  const check = async (b: number) => {
    const net = [{ w: [[1, 1]], b: [b], act: 'sigmoid' as const }];
    const grid = scoreGrid(net, (u, v) => [u, v], 40, -1, 3);
    await expect(plot.locator('.p22-region-1')).toHaveCount(grid.flat().filter((s) => s >= 0.5).length);
    await expect(p5.locator('[data-value="p5-count"]')).toContainText(
      `${correctCount(net, BIAS_POINTS)} of 8`,
    );
    await expect(p5.locator('[data-value="p5-eq"]')).toContainText(
      `x₁ + x₂ = ${(-b).toFixed(1).replace('-', '−')}`,
    );
    // The drawn line is where z = 0: its two ends satisfy x₁ + x₂ = −b (in plot coordinates).
    const l = plot.locator('[data-value="boundary-line"]');
    const toData = (px: number) => -1 + ((px - 48) / 304) * 4;
    const toDataY = (py: number) => -1 + ((352 - py) / 304) * 4;
    for (const [xa, ya] of [
      ['x1', 'y1'],
      ['x2', 'y2'],
    ])
      expect(
        toData(Number(await l.getAttribute(xa))) + toDataY(Number(await l.getAttribute(ya))),
      ).toBeCloseTo(-b, 6);
  };
  await expect(p5.locator('[data-value="origin"]')).toBeAttached();
  await check(0);
  await expect(p5.locator('[data-value="p5-count"]')).toContainText('4 of 8');
  await p5.locator('[data-control="p5-bias:on"]').click();
  await check(-2.5);
  await expect(p5.locator('[data-value="p5-count"]')).toContainText('8 of 8');
  for (const b of ['-1', '1.5', '-4']) {
    const f = p5.locator('[data-control="p5-b:exact"]');
    await f.fill(b);
    await f.press('Enter');
    await check(Number(b));
  }
  // The slider drags too.
  const s = p5.locator('[data-control="p5-b"]');
  const bb = (await s.boundingBox())!;
  await page.mouse.move(bb.x + 8, bb.y + bb.height / 2);
  await page.mouse.down();
  await page.mouse.move(bb.x + bb.width / 2, bb.y + bb.height / 2, { steps: 6 });
  await page.mouse.up();
  await check(Number(await s.inputValue()));
  await expect(p5).toContainText('Bias provides an adjustable offset that shifts the neuron’s response.');
  await expect(p5).not.toContainText(/nonlinear/i);
});

test('6: a line is enough, then not; curved regions; beyond two dimensions', async ({ page }) => {
  await page.goto(P(6));
  const p6 = passage(page, 6);
  await expect(p6.locator('[data-value="p6-text"]')).toContainText('8 of 8');
  await p6.locator('[data-control="p6-next"]').click();
  await expect(p6.locator('[data-value="p6-text"]')).toContainText(
    `${correctCount(actNet('linear'), XOR_POINTS)} of 4`,
  );
  await expect(p6.locator('[data-value="boundary-line"]')).toBeAttached();
  await p6.locator('[data-control="p6-next"]').click();
  await expect(p6.locator('[data-value="p6-text"]')).toContainText('4 of 4');
  await expect(p6.locator('[data-value="p6-text"]')).toContainText('not literally made of straight pieces');
  const grid = scoreGrid(actNet('sigmoid'), (u, v) => [u, v], 40, -0.5, 1.5);
  await expect(p6.locator('.p22-region-1')).toHaveCount(grid.flat().filter((s) => s >= 0.5).length);
  await p6.locator('[data-control="p6-next"]').click();
  for (const t of ['a straight line', 'a flat plane', 'a hyperplane'])
    await expect(p6.locator('[data-value="p6-text"]')).toContainText(t);
  await expect(p6.locator('[data-value="closing"]')).toContainText(
    'A single threshold-based neuron produces a linear decision boundary.',
  );
});

test('7: linear-only collapses to one line; sigmoid in the hidden layer bends the regions', async ({
  page,
}) => {
  await page.goto(P(7));
  const p7 = passage(page, 7);
  const c = composeLinear(actNet('linear'));
  for (const cfg of ['linear', 'sigmoid'] as const) {
    await p7.locator(`[data-control="p7-config:${cfg}"]`).click();
    const net = actNet(cfg);
    const grid = scoreGrid(net, (u, v) => [u, v], 40, -0.5, 1.5);
    await expect(p7.locator('.p22-region-1')).toHaveCount(grid.flat().filter((s) => s >= 0.5).length);
    for (const p of XOR_POINTS) {
      const s = runNet(net, [p.x, p.y]).score;
      await expect(p7.locator(`[data-row="${p.x}${p.y}"]`)).toContainText(`${s3(s)}${predict(s)}${p.c}`);
    }
    await expect(p7.locator('[data-value="p7-count"]')).toContainText(
      `${correctCount(net, XOR_POINTS)} of 4`,
    );
  }
  await p7.locator('[data-control="p7-config:linear"]').click();
  await expect(p7.locator('[data-value="p7-collapse"]')).toContainText(
    `Out’s z = ${c.w[0].toFixed(1)}·A + ${c.w[1].toFixed(1)}·B − ${(-c.b).toFixed(1)}`,
  );
  await expect(p7).toContainText('not that a nonlinear activation always gives better accuracy');
});

test('8: the four activation functions, drawn from their computed values, with ranges and uses', async ({
  page,
}) => {
  await page.goto(P(8));
  const p8 = passage(page, 8);
  await expect(p8.locator('[data-act]')).toHaveCount(4);
  for (const [a, formula, range] of [
    ['step', 'step(z) = 1 if z ≥ 0', '0 or 1'],
    ['relu', 'max(0, z)', '0 and above'],
    ['sigmoid', '1 / (1 + e^−z)', 'Between 0 and 1'],
    ['tanh', 'tanh(z)', 'Between −1 and 1'],
  ] as const) {
    const card = p8.locator(`[data-act="${a}"]`);
    await expect(card).toContainText(formula);
    await expect(card).toContainText(range);
    // The curve's points are the activation's values: check the drawn path against them.
    const d = (await card.locator('path.p23-curve').getAttribute('d'))!;
    const ys = [...d.matchAll(/[ML]([\d.]+) ([\d.]+)/g)].map((m) => Number(m[2]));
    const zs = Array.from({ length: 161 }, (_, i) => -4 + i * 0.05);
    const v = activationValues(a, zs);
    const lim = { step: [-0.2, 1.2], relu: [-0.5, 4], sigmoid: [-0.2, 1.2], tanh: [-1.2, 1.2] }[a];
    ys.forEach((y, i) => {
      const val = Math.min(lim[1], Math.max(lim[0], v[i]));
      expect(y).toBeCloseTo(170 - 26 - ((val - lim[0]) / (lim[1] - lim[0])) * 118, 0);
    });
  }
  await expect(p8.locator('[data-act="step"]')).toContainText(
    'derivative is zero almost everywhere and undefined at the threshold',
  );
  await expect(p8.locator('[data-value="p8-later"]')).toContainText('comes later');
});

test('9: the closing activity: computations shown; three questions with feedback', async ({ page }) => {
  await page.goto(P(9));
  const p9 = passage(page, 9);
  const net = actNet('sigmoid');
  for (const p of XOR_POINTS) {
    await p9.locator(`[data-control="p9-input:${p.x}${p.y}"]`).click();
    const r = runNet(net, [p.x, p.y]);
    await expect(p9.locator('[data-value="p9-result"]')).toContainText(
      `Score ${s3(r.score)} → prediction ${predict(r.score)}`,
    );
    await expect(p9.locator('[data-value="inspect-Out-out"]')).toContainText(s3(r.score));
  }
  await expect(p9.locator('[data-value="closing"]')).toHaveCount(0);
  await p9.locator('[data-control="p9-bias:1"]').click();
  await expect(p9.locator('[data-value="p9-bias-feedback"]')).toContainText('✕');
  await p9.locator('[data-control="p9-bias:0"]').click();
  await expect(p9.locator('[data-value="p9-bias-feedback"]')).toContainText('✓ Right.');
  await p9.locator('[data-control="p9-activation:2"]').click();
  await expect(p9.locator('[data-value="p9-activation-feedback"]')).toContainText(
    'z = 60.0·A + 60.0·B − 4.5',
  );
  await p9.locator('[data-control="p9-forward:1"]').click();
  const r = runNet(net, [1, 1]);
  await expect(p9.locator('[data-value="p9-forward-feedback"]')).toContainText(
    `score ${s3(r.score)} → prediction ${predict(r.score)}`,
  );
  await expect(p9.locator('[data-value="p9-score"]')).toContainText('3 of 3');
  await expect(p9.locator('[data-value="closing"]')).toContainText('Bias shifts a neuron’s boundary');
});

test('reduced motion: stages show their values at once, nothing travels', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(P(2));
  const p2 = passage(page, 2);
  await press(page, '[data-control="p2-next"]');
  await expect(p2.locator('[data-value="node-H1"]')).toBeVisible({ timeout: 500 });
  expect(await p2.locator('.p21-packet-move').count()).toBe(0);
});

test('accessibility of every passage after interaction, both themes (axe, WCAG 2.1 AA)', async ({ page }) => {
  test.setTimeout(180_000);
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    for (let n = 1; n <= 9; n++) {
      await page.goto(P(n));
      await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
      if (n === 1) await page.locator('[data-control="p1-layer:2"]').click();
      if (n === 2) {
        await press(page, '[data-control="p2-stage:7"]');
        await press(page, '[data-passage="2"] [data-neuron="G1"]');
      }
      if (n === 5) await page.locator('[data-control="p5-bias:on"]').click();
      if (n === 6) await page.locator('[data-control="p6-step:4"]').click();
      if (n === 7) await page.locator('[data-control="p7-config:sigmoid"]').click();
      if (n === 9) {
        await page.locator('[data-control="p9-bias:0"]').click();
        await page.locator('[data-control="p9-activation:0"]').click();
      }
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
        `passage ${n} (${scheme})`,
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
    test(`${w}×${h}: no passage overflows or clips a control, and the page uses the width`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: w, height: h });
      for (let n = 1; n <= 9; n++) {
        await page.goto(P(n));
        await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
        const r = await page.evaluate((k) => {
          const sec = document.querySelector(`[data-passage="${k}"]`)!;
          const box = sec.getBoundingClientRect();
          const out: string[] = [];
          for (const el of sec.querySelectorAll<HTMLElement>(
            'button, input, select, [role="button"], svg, table',
          )) {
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
        expect(r.overflow, `passage ${n}`).toBeLessThanOrEqual(0);
        expect(r.clipped, `passage ${n}`).toEqual([]);
        expect(r.width, `passage ${n}`).toBeGreaterThanOrEqual(Math.min(w - 80, 1500));
      }
      // The navigation stays on at most two rows.
      expect(await page.locator('.lv-header').evaluate((e) => e.getBoundingClientRect().height)).toBeLessThan(
        110,
      );
    });
  }

  test('1280×800: each passage’s main figure and its controls or result are on screen together', async ({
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
    await page.goto(P(1));
    await inView('[data-passage="1"] [data-figure="layered-net"]');
    await inView('[data-value="p1-role"]');
    await page.goto(P(2));
    await inView('[data-passage="2"] [data-figure="layered-net"]');
    await inView('[data-control="p2-next"]');
    await page.goto(P(3));
    await inView('[data-passage="3"] [data-figure="region-plot"]');
    await inView('[data-value="p3-sync"]');
    await page.goto(P(5));
    await inView('[data-passage="5"] [data-figure="region-plot"]');
    await inView('[data-value="p5-count"]');
    await page.goto(P(6));
    await inView('[data-passage="6"] [data-figure="region-plot"]');
    await page.goto(P(7));
    await inView('[data-passage="7"] [data-figure="region-plot"]');
    await inView('[data-value="p7-collapse"]');
  });
});
