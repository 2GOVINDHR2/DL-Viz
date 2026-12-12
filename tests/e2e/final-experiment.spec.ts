/**
 * The final experiment, "Build and train your own neural network" (ADR-136, ADR-137; the workspace in ADR-138), in the
 * built app. Everything on the page is compared with an independent engine replay made in the test — same data
 * settings, architecture, activations, learning rate, seed and number of epochs: which points are on the wrong side,
 * the losses, the activations in the network, the inspector's numbers, and the predictions for new points.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { fmt } from '../../src/learn/final/Inspector';
import {
  Experiment,
  LEARNING_RATES,
  defaultData,
  newExamples,
  points,
  type Act,
  type DataConfig,
  type DatasetId,
  type LayerSpec,
} from '../../src/learn/final/net';

const URL = '/#/learning/build-a-network';
const msg = (page: Page) => page.locator('[data-value="fx-message"]');
const ctl = (page: Page, id: string) => page.locator(`[data-control="${id}"]`);
const val = (page: Page, id: string) => page.locator(`[data-value="${id}"]`);
const chart = (page: Page, which = 'current') =>
  page.locator(`[data-value="fx-boundary"][data-which="${which}"]`);
const L = (units: number, act: Act = 'sigmoid'): LayerSpec => ({ units, act });
const cfg = (d: DatasetId, o: Partial<DataConfig> = {}): DataConfig => ({ ...defaultData(d), ...o });
const A11Y = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'];

async function open(page: Page, d: DatasetId) {
  await page.goto('about:blank'); // a real reload: the same hash URL would keep the page's state
  await page.goto(URL);
  await ctl(page, `fx-card:${d}`).click();
  await expect(page.locator('[data-slide="build"]')).toBeVisible();
}

async function settle(page: Page, timeout = 90_000) {
  await expect(msg(page)).toHaveAttribute('data-phase', /^(learned|stuck|limit)$/, { timeout });
}

/** The page's current model, rebuilt in the test from the same settings and its seed, trained the same epochs. */
async function replay(page: Page, data: DataConfig, hidden: LayerSpec[]) {
  const m = msg(page);
  const updates = Number(await m.getAttribute('data-updates'));
  const seed = Number(await m.getAttribute('data-seed'));
  const lr = Number(await m.getAttribute('data-lr'));
  const e = new Experiment(data, hidden, seed, lr);
  for (let i = 0; i < updates; i++) e.update();
  return e;
}

async function wrongOnPage(page: Page, which = 'current') {
  return chart(page, which)
    .locator('[data-value="fx-points"] > g')
    .evaluateAll((gs) => gs.flatMap((g, i) => (g.getAttribute('data-wrong') === 'true' ? [i] : [])));
}

/** The page shows exactly the engine's model: the same wrong points, losses, network shape and activations. */
async function expectEngine(page: Page, data: DataConfig, hidden: LayerSpec[]) {
  const e = await replay(page, data, hidden);
  const wrong = [...e.status.wrong, ...e.status.testWrong].sort((a, b) => a - b);
  expect(await wrongOnPage(page)).toEqual(wrong);
  await expect(val(page, 'fx-train-loss')).toHaveText(e.status.loss.toFixed(3));
  await expect(val(page, 'fx-test-loss')).toHaveText(e.status.testLoss.toFixed(3));
  await expect(val(page, 'fx-loss')).toHaveAttribute('data-epochs', String(e.status.updates));
  await expect(val(page, 'fx-net')).toHaveAttribute(
    'data-sizes',
    [2, ...hidden.map((l) => l.units), 1].join('-'),
  );
  return e;
}

/** The activations drawn in the network are the engine's forward pass of the followed point. */
async function expectActivations(page: Page, e: Experiment, xy: [number, number]) {
  const t = e.trace(xy);
  const acts = [xy, ...t.layers.map((l) => l.a)];
  const shown = await page
    .locator('[data-neuron]')
    .evaluateAll((ns) =>
      ns.map((n) => [n.getAttribute('data-neuron'), Number(n.getAttribute('data-a'))] as const),
    );
  expect(shown).toHaveLength(acts.flat().length);
  for (const [id, a] of shown) {
    const [c, j] = id!.split('-').map(Number);
    expect(a).toBeCloseTo(acts[c][j], 5);
  }
}

test('slide 1 is unchanged: five patterns, previews drawn from the actual points, no data controls', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(URL);
  await expect(page.locator('[data-slide="choose"]')).toBeVisible();
  const cards = page.locator('.fx-card');
  await expect(cards).toHaveCount(5);
  await expect(cards.locator('.fx-card-name')).toHaveText([
    'Two groups',
    'XOR',
    'Circles',
    'Two moons',
    'Spiral',
  ]);
  for (const id of ['linear', 'xor', 'circles', 'moons', 'spiral'] as const)
    await expect(page.locator(`[data-value="fx-preview:${id}"]`).first()).toHaveAttribute(
      'data-points',
      String(points(id).xs.length),
    );
  for (const c of ['fx-split', 'fx-noise:low', 'fx-new-data', 'fx-lr', 'fx-act:0'])
    await expect(ctl(page, c)).toHaveCount(0);
  await ctl(page, 'fx-card:circles').focus();
  await page.keyboard.press('Enter');
  await expect(val(page, 'fx-pattern-id')).toContainText('Circles');
});

test('workspace layout: the network is the largest area on the left; boundary and loss stacked on the right', async ({
  page,
}) => {
  for (const [w, h] of [
    [1920, 1080],
    [1440, 900],
    [1280, 800],
  ]) {
    await page.setViewportSize({ width: w, height: h });
    await open(page, 'xor');
    const m = await page.evaluate(() => {
      const box = (s: string) => document.querySelector(s)!.getBoundingClientRect().toJSON() as DOMRect;
      return {
        overflow: document.documentElement.scrollWidth - innerWidth,
        net: box('.fx-netpanel'),
        res: box('.fx-results'),
        chart: box('[data-value="fx-boundary"]'),
        loss: box('[data-value="fx-loss"]'),
      };
    });
    expect(m.overflow, `${w}`).toBeLessThanOrEqual(0);
    expect(m.net.width, `${w}`).toBeGreaterThan(m.res.width * 1.3); // not an equal split
    expect(m.res.left, `${w}`).toBeGreaterThanOrEqual(m.net.right);
    expect(m.loss.top, `${w}`).toBeGreaterThan(m.chart.bottom); // stacked on the right, not beneath the network
    expect(m.loss.left, `${w}`).toBeGreaterThanOrEqual(m.net.right);
  }
  // Narrower: one column, still no sideways scrolling.
  for (const w of [1100, 1024, 760]) {
    await page.setViewportSize({ width: w, height: 900 });
    await open(page, 'xor');
    const m = await page.evaluate(() => {
      const box = (s: string) => document.querySelector(s)!.getBoundingClientRect().toJSON() as DOMRect;
      return {
        overflow: document.documentElement.scrollWidth - innerWidth,
        net: box('.fx-netpanel'),
        res: box('.fx-results'),
      };
    });
    expect(m.overflow, `${w}`).toBeLessThanOrEqual(0);
    expect(m.res.top, `${w}`).toBeGreaterThanOrEqual(m.net.bottom);
  }
});

test('data settings: stratified split, noise on the coordinates, new arrangements — each a fresh model', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'circles');
  const testPts = () => chart(page).locator('[data-value="fx-points"] > g[data-split="test"]');
  await expect(testPts()).toHaveCount(points(cfg('circles')).test.length);
  await expect(val(page, 'fx-data-summary')).toContainText('120 training · 30 test');
  await ctl(page, 'fx-train').click();
  await page.waitForTimeout(500);
  await ctl(page, 'fx-train').click(); // pause after some training

  await ctl(page, 'fx-data-settings').click();
  await expect(val(page, 'fx-data-panel')).toBeVisible();
  await ctl(page, 'fx-split').fill('60');
  await expect(val(page, 'fx-split-value')).toHaveText('60% training · 40% test');
  const c60 = cfg('circles', { trainPct: 60 });
  await expect(testPts()).toHaveCount(points(c60).test.length);
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expect(msg(page)).toHaveAttribute('data-phase', 'ready');
  await expectEngine(page, c60, [L(4)]);
  // The test points on the page are exactly the split's test points.
  const splitOnPage = await chart(page)
    .locator('[data-value="fx-points"] > g')
    .evaluateAll((gs) => gs.flatMap((g, i) => (g.getAttribute('data-split') === 'test' ? [i] : [])));
  expect(splitOnPage).toEqual(points(c60).test);
  // The previous (trained) model was on different data: it is never offered as a comparison.
  await expect(ctl(page, 'fx-compare')).toHaveCount(0);

  await ctl(page, 'fx-noise:high').click();
  const noisy = cfg('circles', { trainPct: 60, noise: 'high' });
  await expect(val(page, 'fx-data-summary')).toContainText('high noise');
  await expectEngine(page, noisy, [L(4)]);

  const before = await chart(page).locator('[data-value="fx-points"]').innerHTML();
  await ctl(page, 'fx-new-data').click();
  const arr1 = { ...noisy, arrangement: 1 };
  expect(await chart(page).locator('[data-value="fx-points"]').innerHTML()).not.toBe(before);
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expectEngine(page, arr1, [L(4)]);

  // Changing pattern carries the noise and split over, starting from the first arrangement.
  await ctl(page, 'fx-change-pattern').click();
  await ctl(page, 'fx-card:xor').click();
  await expectEngine(page, cfg('xor', { trainPct: 60, noise: 'high' }), [L(4)]);
});

test('activations and learning rate: per layer, explained, and every change is a fresh untrained model', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'moons');
  const d = cfg('moons');
  const first = points(d).xs[points(d).train[0]];
  await expect(val(page, 'fx-act-note')).toContainText(
    'Sigmoid: Squashes any input into a value between 0 and 1',
  );
  await ctl(page, 'fx-add-layer').click();
  await ctl(page, 'fx-act:0').selectOption('tanh');
  await ctl(page, 'fx-act:1').selectOption('relu');
  await expect(val(page, 'fx-act-note')).toContainText('Tanh:');
  await expect(val(page, 'fx-act-note')).toContainText('ReLU: Passes positive inputs through unchanged');
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  const hidden = [L(4, 'tanh'), L(4, 'relu')];
  const e = await expectEngine(page, d, hidden);
  await expectActivations(page, e, first);

  await expect(val(page, 'fx-train-help')).toHaveText(
    'The learning rate controls how large each parameter adjustment is during learning.',
  );
  await expect(val(page, 'fx-lr-value')).toHaveText('0.03');
  await ctl(page, 'fx-train').click();
  await page.waitForTimeout(400);
  await ctl(page, 'fx-train').click(); // pause
  await ctl(page, 'fx-lr').fill(String(LEARNING_RATES.indexOf(0.1)));
  await expect(val(page, 'fx-lr-value')).toHaveText('0.1');
  await expect(msg(page)).toHaveAttribute('data-lr', '0.1');
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await ctl(page, 'fx-step').click();
  await ctl(page, 'fx-step').click();
  await expect(msg(page)).toHaveAttribute('data-updates', '2');
  const e2 = await expectEngine(page, d, hidden);
  expect(e2.lr).toBe(0.1);
  await expectActivations(page, e2, first);
});

test('train, pause, step, continue and stop: the epoch counter and the losses are the engine’s', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'xor');
  const d = cfg('xor');
  await expect(val(page, 'fx-epoch')).toHaveAttribute('data-epoch', '0');
  await ctl(page, 'fx-train').click();
  await expect(msg(page)).toHaveAttribute('data-phase', 'training');
  await page.waitForTimeout(300);
  await ctl(page, 'fx-train').click();
  await expect(msg(page)).toHaveAttribute('data-phase', 'paused');
  const n = Number(await msg(page).getAttribute('data-updates'));
  expect(n).toBeGreaterThan(0);
  await expect(val(page, 'fx-epoch')).toHaveAttribute('data-epoch', String(n));
  await page.waitForTimeout(300);
  await expect(msg(page)).toHaveAttribute('data-updates', String(n)); // paused means paused
  await expectEngine(page, d, [L(4)]);
  await ctl(page, 'fx-step').click();
  await expect(msg(page)).toHaveAttribute('data-updates', String(n + 1));
  await expect(msg(page)).toHaveAttribute('data-phase', 'paused');
  await expectEngine(page, d, [L(4)]);
  // No fake percentage anywhere.
  await expect(page.locator('.fx-trainbar')).not.toContainText('%');
  await ctl(page, 'fx-train').click(); // resume
  await settle(page);
  await expect(msg(page)).toHaveAttribute('data-phase', 'learned');
  const e = await expectEngine(page, d, [L(4)]);
  expect(e.status.wrong).toEqual([]);
  await expect(val(page, 'fx-feedback')).toContainText('learned the four-corner pattern');
  await expect(page.locator('.fx-epoch-cap')).toHaveText(
    'An epoch is one complete pass through all the training examples. Each epoch gives the network another opportunity to improve its predictions.',
  );
  // Continue after success: the same model, a new bounded session; Stop ends it with a friendly reason.
  const done = Number(await msg(page).getAttribute('data-updates'));
  await ctl(page, 'fx-train').click();
  await page.waitForTimeout(300);
  await ctl(page, 'fx-stop').click();
  await expect(msg(page)).toHaveAttribute('data-phase', 'stopped');
  expect(Number(await msg(page).getAttribute('data-updates'))).toBeGreaterThan(done);
  await expect(val(page, 'fx-feedback')).toContainText('You stopped training');
  await expectEngine(page, d, [L(4)]);
  // Start over: a fresh network.
  await ctl(page, 'fx-new').click();
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expectEngine(page, d, [L(4)]);
});

test('speeds change only the presentation: Slow shows fewer epochs per second, the same maths at every epoch', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  const rate = async (speed: 'slow' | 'normal' | 'fast') => {
    await open(page, 'spiral');
    await ctl(page, `fx-speed:${speed}`).click();
    await ctl(page, 'fx-train').click();
    await page.waitForTimeout(1000);
    await expect(msg(page)).toHaveAttribute('data-phase', 'training'); // still training: Pause is what we press
    await ctl(page, 'fx-train').click();
    await expect(msg(page)).toHaveAttribute('data-phase', 'paused');
    await expectEngine(page, cfg('spiral'), [L(4)]);
    return Number(await msg(page).getAttribute('data-updates'));
  };
  const slow = await rate('slow');
  const fast = await rate('fast');
  expect(slow).toBeGreaterThan(0);
  expect(slow).toBeLessThan(4);
  expect(fast).toBeGreaterThan(slow * 5);
});

test('the loss graph: real epochs on the x-axis, training and test loss both drawn and growing', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'moons');
  await expect(val(page, 'fx-loss')).toHaveAttribute('data-epochs', '0');
  for (let i = 0; i < 5; i++) await ctl(page, 'fx-step').click();
  await expect(val(page, 'fx-loss')).toHaveAttribute('data-epochs', '5');
  const e = await expectEngine(page, cfg('moons'), [L(4)]);
  for (const id of ['fx-loss-train', 'fx-loss-test']) {
    const d = await val(page, id).getAttribute('d');
    expect(d!.split(/[ML]/).filter(Boolean)).toHaveLength(6); // epochs 0..5
  }
  expect(e.history.map((h) => h.epoch)).toEqual([0, 1, 2, 3, 4, 5]);
});

test('inspection: a neuron’s z = Σ w·a + b and its activation, a connection’s weight — the engine’s numbers', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'circles');
  for (let i = 0; i < 3; i++) await ctl(page, 'fx-step').click();
  const d = cfg('circles');
  const e = await replay(page, d, [L(4)]);
  const xy = points(d).xs[points(d).train[0]];
  const t = e.trace(xy);
  await page.locator('[data-neuron="1-2"]').click();
  const insp = val(page, 'fx-inspector');
  await expect(insp).toHaveAttribute('data-kind', 'neuron');
  await expect(val(page, 'fx-insp-z')).toHaveText(fmt(t.layers[0].z[2]));
  await expect(val(page, 'fx-insp-a')).toHaveText(fmt(t.layers[0].a[2]));
  await expect(val(page, 'fx-insp-learn')).toContainText(fmt(e.lastUpdate![0].gradB[2]));
  await expect(insp.locator('table')).toHaveCount(0);
  const box = await insp.boundingBox();
  expect(box!.width).toBeLessThan(330); // a small card beside the element, not a panel
  // A term in the equation selects its connection.
  await ctl(page, 'fx-term:1').click();
  await expect(insp).toHaveAttribute('data-kind', 'edge');
  await expect(val(page, 'fx-insp-w')).toHaveText(fmt(e.params()[0].W[1][2]));
  await expect(val(page, 'fx-insp-learn')).toContainText(fmt(e.lastUpdate![0].dW[1][2]));
  // The output neuron, by keyboard.
  await page.locator('[data-neuron="2-0"]').focus();
  await page.keyboard.press('Enter');
  await expect(val(page, 'fx-insp-a')).toHaveText(fmt(t.layers[1].a[0]));
  await page.keyboard.press('Escape');
  await expect(insp).toHaveCount(0);
});

test('testing tools: own points at exact coordinates and new examples are predictions, never training points', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'xor');
  await expect(ctl(page, 'fx-test-toggle')).toHaveCount(0); // after training only
  await ctl(page, 'fx-speed:fast').click();
  await ctl(page, 'fx-train').click();
  await settle(page);
  const d = cfg('xor');
  const e = await replay(page, d, [L(4)]);
  const n = await chart(page).locator('[data-value="fx-points"] > g').count();

  await ctl(page, 'fx-test-toggle').click();
  await ctl(page, 'fx-x').fill('0.4');
  await ctl(page, 'fx-y').fill('-0.35');
  await ctl(page, 'fx-add-point').click();
  const own = chart(page).locator('[data-value="fx-test-points"] > g');
  await expect(own).toHaveCount(1);
  const p = e.predictAt([[0.4, -0.35]])[0];
  await expect(own.first()).toHaveAttribute('data-p', p.toFixed(6));
  await expect(val(page, 'fx-test-note')).toContainText(`group ${p >= 0.5 ? 'B' : 'A'}`);
  await expect(val(page, 'fx-test-note')).toContainText('there is no right answer');
  // The followed point is now this one: the network shows its forward pass.
  await expectActivations(page, e, [0.4, -0.35]);

  await ctl(page, 'fx-examples').click();
  const ex = newExamples(d, 0);
  const shown = chart(page).locator('[data-value="fx-example-points"] > g');
  await expect(shown).toHaveCount(ex.xs.length);
  const ps = e.predictAt(ex.xs);
  const dp = await shown.evaluateAll((gs) => gs.map((g) => g.getAttribute('data-p')));
  expect(dp).toEqual(ps.map((q) => q.toFixed(6)));
  const wrong = ps.filter((q, i) => q >= 0.5 !== (ex.ys[i] === 1)).length;
  await expect(val(page, 'fx-examples-result')).toHaveAttribute('data-wrong', String(wrong));
  // Nothing was added to the training data, and the model did not change.
  await expect(chart(page).locator('[data-value="fx-points"] > g')).toHaveCount(n);
  await expectEngine(page, d, [L(4)]);
});

test('comparison: offered only after a second trained model, side by side on identical points', async ({
  page,
}) => {
  test.setTimeout(150_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'moons');
  await ctl(page, 'fx-speed:fast').click();
  await ctl(page, 'fx-train').click();
  await settle(page);
  const prev = await replay(page, cfg('moons'), [L(4)]);
  await expect(ctl(page, 'fx-compare')).toHaveCount(0); // only one trained model so far
  for (let i = 0; i < 4; i++) await ctl(page, 'fx-more:0').click();
  await expect(ctl(page, 'fx-compare')).toHaveCount(0); // an untrained network doesn’t count
  await ctl(page, 'fx-train').click();
  await settle(page);
  const cur = await replay(page, cfg('moons'), [L(8)]);
  await expect(ctl(page, 'fx-compare')).toBeVisible();
  await expect(chart(page, 'previous')).toHaveCount(0); // never forced
  // Testing tools on the workspace carry into the comparison.
  await ctl(page, 'fx-examples').click();
  await ctl(page, 'fx-compare').click();
  await expect(chart(page, 'previous')).toBeVisible();
  await expect(chart(page, 'current')).toBeVisible();
  expect(await wrongOnPage(page, 'previous')).toEqual(
    [...prev.status.wrong, ...prev.status.testWrong].sort((a, b) => a - b),
  );
  expect(await wrongOnPage(page, 'current')).toEqual(
    [...cur.status.wrong, ...cur.status.testWrong].sort((a, b) => a - b),
  );
  // Identical points on both charts (same data, split and noise).
  const pts = (w: string) =>
    chart(page, w)
      .locator('[data-value="fx-points"]')
      .evaluate((g) => {
        const out: string[] = [];
        g.querySelectorAll(':scope > g').forEach((p) => {
          const m = p.querySelector('.fx-pt')!;
          out.push(`${p.getAttribute('data-split')}:${(m as SVGGraphicsElement).getBBox().x.toFixed(2)}`);
        });
        return out;
      });
  expect(await pts('previous')).toEqual(await pts('current'));
  // The same examples on both, each predicted by its own model; disagreements marked.
  const ex = newExamples(cfg('moons'), 0);
  for (const [w, m] of [
    ['previous', prev],
    ['current', cur],
  ] as const) {
    const dp = await chart(page, w)
      .locator('[data-value="fx-example-points"] > g')
      .evaluateAll((gs) => gs.map((g) => g.getAttribute('data-p')));
    expect(dp).toEqual(m.predictAt(ex.xs).map((q) => q.toFixed(6)));
  }
  const a = prev.predictAt(ex.xs);
  const b = cur.predictAt(ex.xs);
  const dis = a.filter((q, i) => q >= 0.5 !== b[i] >= 0.5).length;
  await expect(val(page, 'fx-disagree')).toHaveAttribute('data-count', String(dis));
  await expect(val(page, 'fx-compare-summary')).toContainText(
    /one layer of 4 neurons → one layer of 8 neurons/i,
  );
  // Narrow: side by side down to 720 px, then one at a time with a switch.
  await page.setViewportSize({ width: 760, height: 900 });
  await expect(page.locator('[data-value="fx-boundary"]')).toHaveCount(2);
  await page.setViewportSize({ width: 600, height: 900 });
  await expect(page.locator('[data-value="fx-boundary"]')).toHaveCount(1);
  await ctl(page, 'fx-show:previous').click();
  await expect(chart(page, 'previous')).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 900 });
  await ctl(page, 'fx-compare-close').click();
  await expect(chart(page, 'previous')).toHaveCount(0);
});

test('stays responsive while the largest allowed network trains', async ({ page }) => {
  test.setTimeout(120_000);
  await open(page, 'circles');
  for (let l = 0; l < 3; l++) await ctl(page, 'fx-add-layer').click();
  for (let l = 0; l < 4; l++)
    while ((await val(page, `fx-units:${l}`).textContent()) !== '32') await ctl(page, `fx-more:${l}`).click();
  await ctl(page, 'fx-add-layer').click({ force: true });
  await expect(val(page, 'fx-limit')).toContainText('as large as this experiment allows');
  await ctl(page, 'fx-train').click();
  const frames = await page.evaluate(
    () =>
      new Promise<number[]>((done) => {
        const ds: number[] = [];
        let last = performance.now();
        const f = () => {
          const t = performance.now();
          ds.push(t - last);
          last = t;
          if (ds.length < 60) requestAnimationFrame(f);
          else done(ds.slice(2).sort((a, b) => a - b));
        };
        requestAnimationFrame(f);
      }),
  );
  expect(frames[frames.length >> 1]).toBeLessThan(60);
  const t0 = Date.now();
  await ctl(page, 'fx-train').click(); // Pause
  await expect(msg(page)).toHaveAttribute('data-phase', 'paused');
  expect(Date.now() - t0).toBeLessThan(1000);
});

test('accessible in light and dark: workspace, data settings, inspector and comparison', async ({ page }) => {
  test.setTimeout(180_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  const scan = async (what: string) => {
    await page.waitForFunction(() => document.getAnimations().every((a) => a.playState !== 'running'));
    const r = await new AxeBuilder({ page }).withTags(A11Y).analyze();
    expect(
      r.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(', ')}`),
      what,
    ).toEqual([]);
  };
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    await page.goto(URL);
    await scan(`${scheme} slide 1`);
    await ctl(page, 'fx-card:linear').click();
    await ctl(page, 'fx-data-settings').click();
    await page.locator('[data-neuron="1-0"]').click();
    await scan(`${scheme} workspace`);
    await ctl(page, 'fx-speed:fast').click();
    await ctl(page, 'fx-train').click();
    await settle(page);
    await ctl(page, 'fx-more:0').click();
    await ctl(page, 'fx-train').click();
    await settle(page);
    await ctl(page, 'fx-test-toggle').click();
    await ctl(page, 'fx-add-point').click();
    await ctl(page, 'fx-examples').click();
    await scan(`${scheme} trained with tools`);
    await ctl(page, 'fx-compare').click();
    await scan(`${scheme} comparison`);
  }
});
