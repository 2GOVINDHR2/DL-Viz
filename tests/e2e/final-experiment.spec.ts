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
  ESTIMATE_NOTE,
  GENERATE_HELP,
  MANUAL_NOTE,
  PLACE_HELP,
  examplesSummary,
  testSetSummary,
} from '../../src/learn/final/copy';
import {
  Experiment,
  LEARNING_RATES,
  defaultData,
  lrAt,
  lrPos,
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

/** Opens layer i in the architecture editor (one layer at a time). */
async function editLayer(page: Page, i: number) {
  const chip = ctl(page, `fx-layer:${i}`);
  if ((await chip.getAttribute('aria-pressed')) !== 'true') await chip.click();
  await expect(val(page, 'fx-layer-editor')).toHaveAttribute('data-layer', String(i));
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
  for (const c of ['fx-split', 'fx-noise:low', 'fx-new-data', 'fx-lr', 'fx-act:0:tanh'])
    await expect(ctl(page, c)).toHaveCount(0);
  await ctl(page, 'fx-card:circles').focus();
  await page.keyboard.press('Enter');
  await expect(val(page, 'fx-pattern-id')).toContainText('Circles');
});

test('workspace layout: desktop-first at every width — the network on the left, boundary above loss on the right', async ({
  page,
}) => {
  for (const [w, h] of [
    [1920, 1080],
    [1440, 900],
    [1366, 768],
    [1280, 800],
    [1024, 768],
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
        bar: box('.fx-trainbar'),
        trace: box('[data-value="fx-trace"]'),
      };
    });
    expect(m.overflow, `${w}`).toBeLessThanOrEqual(0);
    expect(m.net.width, `${w}`).toBeGreaterThan(m.res.width * 1.25); // the network dominates
    expect(m.res.left, `${w}`).toBeGreaterThanOrEqual(m.net.right); // two columns, never stacked
    expect(m.loss.top, `${w}`).toBeGreaterThan(m.chart.bottom); // boundary above the loss graph
    expect(m.loss.left, `${w}`).toBeGreaterThanOrEqual(m.net.right);
    expect(m.bar.bottom, `${w}`).toBeLessThanOrEqual(m.net.top); // the training controls above
    expect(m.trace.top, `${w}`).toBeGreaterThanOrEqual(Math.max(m.net.bottom, m.res.bottom)); // trace beneath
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

  // ADR-141: the data settings are open from the start; the button only closes and reopens them.
  await expect(val(page, 'fx-data-panel')).toBeVisible();
  await expect(ctl(page, 'fx-data-settings')).toHaveAttribute('aria-expanded', 'true');
  await ctl(page, 'fx-split').fill('60');
  await expect(val(page, 'fx-split-value')).toContainText('60% training');
  await expect(val(page, 'fx-split-value')).toContainText('40% test');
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

  // Noise moves the same points (ADR-141): same count, same groups, same split; only the positions change.
  const ptsOnPage = () =>
    chart(page)
      .locator('[data-value="fx-points"] > g')
      .evaluateAll((gs) =>
        gs.map((g) => {
          const b = (g as SVGGElement).getBBox();
          return {
            group: g.getAttribute('data-group'),
            split: g.getAttribute('data-split'),
            x: b.x + b.width / 2,
            y: b.y + b.height / 2,
          };
        }),
      );
  await expect(val(page, 'fx-noise-moved')).toContainText('every point sits exactly on the pattern');
  const calm = await ptsOnPage();
  await ctl(page, 'fx-noise:high').click();
  await expect(chart(page).locator('[data-value="fx-points"]')).toHaveAttribute('data-moving', 'true');
  await expect(chart(page).locator('[data-value="fx-points"]')).not.toHaveAttribute('data-moving', 'true');
  const noisy = cfg('circles', { trainPct: 60, noise: 'high' });
  await expect(val(page, 'fx-data-summary')).toContainText('high noise');
  await expect(val(page, 'fx-noise-help')).toContainText('harder for the network to separate');
  await expect(val(page, 'fx-noise-moved')).toContainText(/on average \d\.\d\d from their pattern position/);
  const shaken = await ptsOnPage();
  expect(shaken.length).toBe(calm.length);
  expect(shaken.map((q) => `${q.group}${q.split}`)).toEqual(calm.map((q) => `${q.group}${q.split}`));
  const moved = shaken.filter((q, i) => Math.hypot(q.x - calm[i].x, q.y - calm[i].y) > 1).length;
  expect(moved).toBeGreaterThan(calm.length * 0.8);
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expectEngine(page, noisy, [L(4)]);
  // Back to no noise: the very same base sample returns (a stable sample, not a new draw).
  await ctl(page, 'fx-noise:none').click();
  await expect(chart(page).locator('[data-value="fx-points"]')).not.toHaveAttribute('data-moving', 'true');
  const back = await ptsOnPage();
  back.forEach((q, i) => {
    expect(Math.abs(q.x - calm[i].x)).toBeLessThan(0.5);
    expect(Math.abs(q.y - calm[i].y)).toBeLessThan(0.5);
  });
  await ctl(page, 'fx-noise:high').click();
  // Closing and reopening the settings keeps them.
  await ctl(page, 'fx-data-settings').click();
  await expect(val(page, 'fx-data-panel')).toBeHidden();
  await expect(ctl(page, 'fx-data-settings')).toHaveAttribute('aria-expanded', 'false');
  await ctl(page, 'fx-data-settings').click();
  await expect(val(page, 'fx-data-panel')).toBeVisible();
  await expect(ctl(page, 'fx-noise:high')).toHaveAttribute('aria-pressed', 'true');
  await expect(ctl(page, 'fx-split')).toHaveValue('60');

  const before = await chart(page).locator('[data-value="fx-points"]').innerHTML();
  await expect(ctl(page, 'fx-new-data')).toHaveText('Generate new data');
  await expect(ctl(page, 'fx-new-data')).toHaveAttribute('title', GENERATE_HELP);
  await ctl(page, 'fx-new-data').click();
  await expect(val(page, 'fx-data-summary')).toContainText('data set 2');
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
  // The new layer opens in the editor, and is highlighted in the network.
  await expect(val(page, 'fx-layer-editor')).toHaveAttribute('data-layer', '1');
  await expect(val(page, 'fx-col-sel')).toHaveAttribute('data-col', '2');
  await ctl(page, 'fx-act:1:relu').click();
  await editLayer(page, 0);
  await expect(val(page, 'fx-col-sel')).toHaveAttribute('data-col', '1');
  await ctl(page, 'fx-act:0:tanh').click();
  await expect(val(page, 'fx-layers')).toContainText('Layer 14 · Tanh');
  await expect(val(page, 'fx-layers')).toContainText('Layer 24 · ReLU');
  await expect(ctl(page, 'fx-act:1:relu')).toHaveCount(0); // one editor at a time
  await expect(ctl(page, 'fx-act:0:tanh')).toHaveAttribute('aria-pressed', 'true');
  await expect(ctl(page, 'fx-act:0:sigmoid')).toHaveAttribute('aria-pressed', 'false');
  await expect(val(page, 'fx-act-note')).toContainText('Tanh:');
  await expect(val(page, 'fx-act-note')).toContainText('ReLU: Passes positive inputs through unchanged');
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  const hidden = [L(4, 'tanh'), L(4, 'relu')];
  const e = await expectEngine(page, d, hidden);
  await expectActivations(page, e, first);

  await expect(val(page, 'fx-train-help')).toContainText('How large each adjustment of the weights is.');
  await expect(val(page, 'fx-lr-value')).toHaveText('0.03');
  await ctl(page, 'fx-train').click();
  await page.waitForTimeout(400);
  await ctl(page, 'fx-train').click(); // pause
  // An exact value typed in the field: the engine trains with exactly that value.
  await ctl(page, 'fx-lr-input').fill('0.1');
  await ctl(page, 'fx-lr-input').press('Enter');
  await expect(val(page, 'fx-lr-value')).toHaveText('0.1');
  await expect(msg(page)).toHaveAttribute('data-lr', '0.1');
  await expect(msg(page)).toHaveAttribute('data-updates', '0'); // a fresh model
  // The slider is large enough to use and labelled with the reference marks, placed on a log scale.
  const lrBox = await ctl(page, 'fx-lr').boundingBox();
  expect(lrBox!.width).toBeGreaterThan(250);
  expect(lrBox!.height).toBeGreaterThanOrEqual(28);
  await expect(page.locator('.fx-lr .fx-ticks span')).toHaveText(LEARNING_RATES.map(String));
  const marks = await page
    .locator('.fx-lr .fx-ticks span')
    .evaluateAll((ss) => ss.map((x) => x.getBoundingClientRect().x + x.getBoundingClientRect().width / 2));
  expect(marks[2] - marks[0]).toBeCloseTo(marks[4] - marks[2], 0); // 0.003→0.03 spans as far as 0.03→0.3
  // Keyboard: one step down is a value between the marks, not the next mark.
  await ctl(page, 'fx-lr').focus();
  await page.keyboard.press('ArrowLeft');
  const down = lrAt(lrPos(0.1) - 1);
  expect(down).toBeLessThan(0.1);
  expect(down).toBeGreaterThan(0.098);
  await expect(val(page, 'fx-lr-value')).toHaveText(String(down));
  await expect(msg(page)).toHaveAttribute('data-lr', String(down));
  await page.keyboard.press('ArrowRight');
  await expect(msg(page)).toHaveAttribute('data-lr', '0.1');
  // Out of range and invalid input: clamped, or refused with a reason.
  await ctl(page, 'fx-lr-input').fill('2');
  await ctl(page, 'fx-lr-input').press('Enter');
  await expect(msg(page)).toHaveAttribute('data-lr', '0.3');
  await expect(val(page, 'fx-lr-note')).toContainText('above the range, so 0.3 is used');
  await ctl(page, 'fx-lr-input').fill('fast');
  await ctl(page, 'fx-lr-input').press('Enter');
  await expect(val(page, 'fx-lr-note')).toHaveText('Enter a number between 0.003 and 0.3.');
  await expect(msg(page)).toHaveAttribute('data-lr', '0.3');
  await ctl(page, 'fx-lr-input').fill('0.1');
  await ctl(page, 'fx-lr-input').press('Enter');
  await expect(msg(page)).toHaveAttribute('data-lr', '0.1');
  // Speed never changes the learning rate.
  await ctl(page, 'fx-speed:slow').click();
  await ctl(page, 'fx-speed:normal').click();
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
  await expect(val(page, 'fx-feedback')).toContainText(
    'learned to classify the training examples of the four-corner pattern',
  );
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
  const rate = async (speed: 'slow' | 'normal' | 'fast', ms: number) => {
    await open(page, 'spiral');
    await ctl(page, `fx-speed:${speed}`).click();
    await ctl(page, 'fx-train').click();
    await page.waitForTimeout(ms);
    await expect(msg(page)).toHaveAttribute('data-phase', 'training'); // still training: Pause is what we press
    await ctl(page, 'fx-train').click();
    await expect(msg(page)).toHaveAttribute('data-phase', 'paused');
    await expectEngine(page, cfg('spiral'), [L(4)]);
    return Number(await msg(page).getAttribute('data-updates'));
  };
  // Fast can finish a run within a second, so it is watched for a shorter time; compared per second.
  const slow = await rate('slow', 1000);
  const fast = await rate('fast', 300);
  expect(slow).toBeGreaterThan(0);
  expect(slow).toBeLessThan(4);
  expect(fast / 0.3).toBeGreaterThan(slow * 5);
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

test('testing tools: click placement and new examples are predictions, never training points', async ({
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
  const trainMsg = await val(page, 'fx-feedback').textContent();
  // The training message and the rings agree exactly with the engine: training and test points counted separately.
  const tw = e.status.wrong.length;
  await expect(val(page, 'fx-feedback')).toContainText(
    tw === 0 ? `All ${e.pts.train.length} training points are on the correct side` : `${tw} training point`,
  );
  // The training message is about training only; the test set has its own result, from the same predictions.
  await expect(val(page, 'fx-feedback')).not.toContainText(/test point/i);
  await expect(val(page, 'fx-testset-result')).toContainText(
    testSetSummary('The network', e.status.testWrong.length, e.pts.test.length),
  );
  await expect(val(page, 'fx-testset-result')).toHaveAttribute(
    'data-wrong',
    String(e.status.testWrong.length),
  );
  await expect(chart(page).locator('[data-value="fx-points"] circle.fx-miss:not(.fx-miss-held)')).toHaveCount(
    tw,
  );
  await expect(chart(page).locator('[data-value="fx-points"] circle.fx-miss-held')).toHaveCount(
    e.status.testWrong.length,
  );

  // No coordinate boxes: points are placed on the chart.
  for (const c of ['fx-x', 'fx-y', 'fx-add-point']) await expect(ctl(page, c)).toHaveCount(0);
  await ctl(page, 'fx-test-toggle').click();
  await expect(ctl(page, 'fx-test-toggle')).toHaveText('Stop placing');
  await expect(val(page, 'fx-placing')).toContainText(PLACE_HELP);
  // The keyboard cursor starts at the centre of the chart: Enter places a point exactly there.
  const [x0, x1, y0, y1] = points(d).bounds;
  const xy: [number, number] = [(x0 + x1) / 2, (y0 + y1) / 2];
  await chart(page).focus();
  await page.keyboard.press('Enter');
  const own = chart(page).locator('[data-value="fx-test-points"] > g');
  await expect(own).toHaveCount(1);
  const p = e.predictAt([xy])[0];
  await expect(own.first()).toHaveAttribute('data-p', p.toFixed(6));
  const pct = Math.round(Math.max(p, 1 - p) * 100);
  await expect(val(page, 'fx-test-note')).toContainText(
    `Predicted: Group ${p >= 0.5 ? 'B' : 'A'} — estimated probability ${pct}%`,
  );
  await expect(val(page, 'fx-test-note')).toContainText(ESTIMATE_NOTE);
  await expect(val(page, 'fx-test-note')).toContainText(MANUAL_NOTE);
  await expect(val(page, 'fx-test-note')).not.toContainText(/classified correctly|incorrectly/);
  // The followed point is now this one: the network shows its forward pass.
  await expectActivations(page, e, xy);
  // A click places another point; several are allowed.
  const box = await chart(page).boundingBox();
  await chart(page).click({ position: { x: box!.width * 0.2, y: box!.height * 0.8 } });
  await expect(own).toHaveCount(2);

  await ctl(page, 'fx-examples').click();
  const ex = newExamples(d, 0);
  const shown = chart(page).locator('[data-value="fx-example-points"] > g');
  await expect(shown).toHaveCount(ex.xs.length);
  const ps = e.predictAt(ex.xs);
  const dp = await shown.evaluateAll((gs) => gs.map((g) => g.getAttribute('data-p')));
  expect(dp).toEqual(ps.map((q) => q.toFixed(6)));
  const wrong = ps.filter((q, i) => q >= 0.5 !== (ex.ys[i] === 1)).length;
  await expect(val(page, 'fx-examples-result')).toHaveAttribute('data-wrong', String(wrong));
  await expect(val(page, 'fx-examples-result')).toContainText(
    examplesSummary('The network', wrong, ex.xs.length),
  );
  // Another round: genuinely new points, evaluated at once; the message follows the new round.
  await ctl(page, 'fx-examples').click();
  const ex2 = newExamples(d, 1);
  expect(ex2.xs).not.toEqual(ex.xs);
  const ps2 = e.predictAt(ex2.xs);
  const wrong2 = ps2.filter((q, i) => q >= 0.5 !== (ex2.ys[i] === 1)).length;
  await expect(val(page, 'fx-examples-result')).toHaveAttribute('data-round', '1');
  await expect(val(page, 'fx-examples-result')).toHaveAttribute('data-wrong', String(wrong2));
  await expect(val(page, 'fx-examples-result')).toContainText(
    examplesSummary('The network', wrong2, ex2.xs.length),
  );
  expect(await shown.evaluateAll((gs) => gs.map((g) => g.getAttribute('data-p')))).toEqual(
    ps2.map((q) => q.toFixed(6)),
  );
  // Wrong examples are ringed dashed (held out), never like a wrong training point.
  await expect(chart(page).locator('[data-value="fx-example-points"] .fx-miss-held')).toHaveCount(wrong2);
  // Testing never rewrites what training said.
  await expect(val(page, 'fx-feedback')).toHaveText(trainMsg!);
  // Nothing was added to the training data, and the model did not change.
  await expect(chart(page).locator('[data-value="fx-points"] > g')).toHaveCount(n);
  await expectEngine(page, d, [L(4)]);
  await ctl(page, 'fx-test-toggle').click();
  await expect(val(page, 'fx-placing')).toHaveCount(0);
  await ctl(page, 'fx-clear-tests').click();
  await expect(own).toHaveCount(0);
  await expect(shown).toHaveCount(0);
});

test('history: any earlier epoch is restored exactly, never trains, and returns to the latest', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'moons');
  const d = cfg('moons');
  for (let i = 0; i < 6; i++) await ctl(page, 'fx-step').click();
  await expect(msg(page)).toHaveAttribute('data-updates', '6');
  await ctl(page, 'fx-epoch-prev').click();
  await ctl(page, 'fx-epoch-prev').click();
  await expect(val(page, 'fx-history-epoch')).toHaveAttribute('data-epoch', '4');
  await expect(val(page, 'fx-banner')).toContainText('Viewing an earlier training state — Epoch 4');
  await expect(msg(page)).toHaveAttribute('data-viewing', 'epoch');
  await expect(msg(page)).toHaveAttribute('data-updates', '6'); // the model itself is unchanged
  await expect(val(page, 'fx-loss-marker')).toHaveAttribute('data-epoch', '4');
  await expect(ctl(page, 'fx-train')).toBeDisabled();
  await expect(ctl(page, 'fx-step')).toBeDisabled();
  // Exactly the network after 4 epochs: wrong points, activations of the followed point, the inspector.
  const e4 = new Experiment(d, [L(4)], Number(await msg(page).getAttribute('data-seed')), 0.03);
  for (let i = 0; i < 4; i++) e4.update();
  expect(await wrongOnPage(page)).toEqual([...e4.status.wrong, ...e4.status.testWrong].sort((a, b) => a - b));
  const first = points(d).xs[points(d).train[0]];
  await expectActivations(page, e4, first);
  await page.locator('[data-neuron="1-1"]').click();
  await expect(val(page, 'fx-insp-z')).toHaveText(fmt(e4.trace(first).layers[0].z[1]));
  await expect(val(page, 'fx-insp-learn')).toContainText(fmt(e4.lastUpdate![0].gradB[1]));
  await page.keyboard.press('Escape');
  // Epoch 0: the starting values.
  for (let i = 0; i < 4; i++) await ctl(page, 'fx-epoch-prev').click();
  await expect(ctl(page, 'fx-epoch-prev')).toBeDisabled();
  await expect(val(page, 'fx-feedback')).toContainText('Before training');
  await ctl(page, 'fx-epoch-next').click();
  await expect(val(page, 'fx-history-epoch')).toHaveAttribute('data-epoch', '1');
  await ctl(page, 'fx-latest').click();
  await expect(val(page, 'fx-banner')).toHaveCount(0);
  await expect(msg(page)).toHaveAttribute('data-viewing', 'latest');
  await ctl(page, 'fx-step').click();
  await expect(msg(page)).toHaveAttribute('data-updates', '7');
  await expectEngine(page, d, [L(4)]);
});

test('execution trace: recorded, queried and opened at any instruction — the workspace shows that exact state', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'xor');
  const d = cfg('xor');
  await expect(val(page, 'fx-trace-empty')).toBeVisible();
  for (let i = 0; i < 3; i++) await ctl(page, 'fx-step').click();
  await ctl(page, 'fx-trace-record').click();
  await expect(val(page, 'fx-trace')).toHaveAttribute('data-status', 'ready', { timeout: 60_000 });
  // No free-form question box.
  await expect(ctl(page, 'fx-trace-question')).toHaveCount(0);
  await expect(ctl(page, 'fx-trace-ask')).toHaveCount(0);
  // All filters "All": the complete trace, page by page.
  const total = Number(await val(page, 'fx-trace-size').getAttribute('data-total'));
  const T = total.toLocaleString('en');
  await ctl(page, 'fx-trace-show').click();
  await expect(val(page, 'fx-trace-count')).toHaveText(`Showing 1–50 of ${T} matching instructions.`);
  await ctl(page, 'fx-trace-next-page').click();
  await expect(val(page, 'fx-trace-count')).toHaveText(`Showing 51–100 of ${T} matching instructions.`);
  await ctl(page, 'fx-trace-last-page').click();
  const lastStart = Math.floor((total - 1) / 50) * 50;
  await expect(val(page, 'fx-trace-count')).toHaveText(
    `Showing ${(lastStart + 1).toLocaleString('en')}–${T} of ${T} matching instructions.`,
  );
  await expect(ctl(page, 'fx-trace-ins').last()).toHaveAttribute('data-id', String(total - 1));
  await ctl(page, 'fx-trace-page').fill('3');
  await ctl(page, 'fx-trace-go').click();
  await expect(ctl(page, 'fx-trace-ins').first()).toHaveAttribute('data-id', '100');
  // A query by epoch, layer and operation: every training example's activation of layer 1 in epoch 2.
  await ctl(page, 'fx-trace-epoch').selectOption('1');
  await ctl(page, 'fx-trace-layer').selectOption('L1');
  await ctl(page, 'fx-trace-kind').selectOption('ACTIVATE');
  await expect(val(page, 'fx-trace-results')).toHaveCount(0); // changing a filter clears the old results
  await ctl(page, 'fx-trace-show').click();
  const rows = ctl(page, 'fx-trace-ins');
  const n = points(d).train.length;
  await expect(val(page, 'fx-trace-count')).toHaveText(
    `Showing 1–50 of ${n} matching instructions · ${T} in the whole run.`,
  );
  await expect(rows).toHaveCount(50);
  await ctl(page, 'fx-trace-last-page').click();
  await expect(rows).toHaveCount(n - 100);
  await ctl(page, 'fx-trace-first-page').click();
  await rows.nth(4).click();
  await expect(val(page, 'fx-trace-position')).toContainText(
    'Epoch 2 · example 5 of 120 · forward pass · layer 1',
  );
  await expect(val(page, 'fx-banner')).toHaveAttribute('data-kind', 'trace');
  await expect(val(page, 'fx-at-chip')).toHaveText('During epoch 2');
  await expect(page.locator('[data-value="fx-net"] svg')).toHaveAttribute('data-mark', '1');
  await expect(page.locator('[data-value="fx-net"] svg')).toHaveAttribute('data-reached', '1');
  // The network shows the parameters used in epoch 2 (after epoch 1) and example 5's own values.
  const e1 = new Experiment(d, [L(4)], Number(await msg(page).getAttribute('data-seed')), 0.03);
  e1.update();
  const xy = points(d).xs[points(d).train[4]];
  const t = e1.trace(xy);
  const shown = await page
    .locator('[data-neuron]')
    .evaluateAll((ns) =>
      ns.map((n) => [n.getAttribute('data-neuron'), Number(n.getAttribute('data-a'))] as const),
    );
  for (const [id, a] of shown) {
    const [c, j] = id!.split('-').map(Number);
    if (c === 0) expect(a).toBeCloseTo(xy[j], 5);
    if (c === 1) expect(a).toBeCloseTo(t.layers[0].a[j], 5);
  }
  expect(await wrongOnPage(page)).toEqual([...e1.status.wrong, ...e1.status.testWrong].sort((a, b) => a - b));
  await expect(val(page, 'fx-loss-marker')).toHaveAttribute('data-epoch', '1');
  // Step through instructions.
  const id = Number(await val(page, 'fx-trace-step').getAttribute('data-id'));
  await ctl(page, 'fx-trace-step-next').click();
  await expect(val(page, 'fx-trace-step')).toHaveAttribute('data-id', String(id + 1));
  await expect(ctl(page, 'fx-train')).toBeDisabled(); // no training from a trace state
  // A predefined question, answered from the trace, scoped to the chosen epoch.
  await ctl(page, 'fx-trace-q:largest-loss').click();
  await expect(val(page, 'fx-trace-answer')).toContainText('In epoch 2, training example');
  await expect(val(page, 'fx-trace-answer')).toContainText('had the largest loss');
  await expect(val(page, 'fx-trace-count')).toContainText('instructions behind this answer');
  await expect(ctl(page, 'fx-trace-ins').last()).toContainText('ℓ');
  // A filter that matches nothing says so.
  await ctl(page, 'fx-trace-text').fill('no such formula');
  await ctl(page, 'fx-trace-show').click();
  await expect(val(page, 'fx-trace-count')).toContainText('No instruction matches these filters');
  await expect(ctl(page, 'fx-trace-ins')).toHaveCount(0);
  await ctl(page, 'fx-trace-latest').click();
  await expect(val(page, 'fx-banner')).toHaveCount(0);
  await expectEngine(page, d, [L(4)]);
  // Training more makes the recording stale, and it says so.
  await ctl(page, 'fx-step').click();
  await expect(val(page, 'fx-trace')).toHaveAttribute('data-status', 'stale');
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
  // Inline in the workspace: one page header, the trainbar still there, and the comparison not under the header.
  await expect(page.locator('.lv-header')).toHaveCount(1);
  await expect(page.locator('h1')).toHaveCount(1);
  await expect(page.locator('.fx-trainbar')).toBeVisible();
  await expect(ctl(page, 'fx-train')).toBeDisabled();
  const headerBottom =
    (await page.locator('.lv-header').boundingBox())!.y +
    (await page.locator('.lv-header').boundingBox())!.height;
  expect((await val(page, 'fx-compare-view').boundingBox())!.y).toBeGreaterThanOrEqual(headerBottom - 1);
  await expect(val(page, 'fx-previous-id')).toContainText('one layer of 4 neurons');
  await expect(val(page, 'fx-current-id')).toContainText('one layer of 8 neurons');
  // Placing a point during the comparison: it appears on both, predicted by each model.
  await ctl(page, 'fx-test-toggle').click();
  await chart(page, 'previous').focus();
  await page.keyboard.press('Enter');
  const [x0, x1, y0, y1] = points(cfg('moons')).bounds;
  const xy: [number, number] = [(x0 + x1) / 2, (y0 + y1) / 2];
  for (const [w, m] of [
    ['previous', prev],
    ['current', cur],
  ] as const)
    await expect(chart(page, w).locator('[data-value="fx-test-points"] > g').first()).toHaveAttribute(
      'data-p',
      m.predictAt([xy])[0].toFixed(6),
    );
  await expect(val(page, 'fx-test-note')).toContainText('Current model: Group');
  await expect(val(page, 'fx-test-note')).toContainText('Previous model: Group');
  // Generating different examples during the comparison updates both charts.
  await ctl(page, 'fx-examples').click();
  const ex1 = newExamples(cfg('moons'), 1);
  const dp1 = await chart(page, 'previous')
    .locator('[data-value="fx-example-points"] > g')
    .evaluateAll((gs) => gs.map((g) => g.getAttribute('data-p')));
  expect(dp1).toEqual(prev.predictAt(ex1.xs).map((q) => q.toFixed(6)));
  await expect(val(page, 'fx-examples-previous')).toBeVisible();
  // Side by side at the narrowest desktop width too.
  await page.setViewportSize({ width: 1024, height: 768 });
  const [bp, bc] = [await chart(page, 'previous').boundingBox(), await chart(page, 'current').boundingBox()];
  expect(bc!.x).toBeGreaterThan(bp!.x + bp!.width - 1);
  expect(Math.abs(bc!.width - bp!.width)).toBeLessThan(2); // the same scale
  await page.setViewportSize({ width: 1440, height: 900 });
  await ctl(page, 'fx-compare-close').click();
  await expect(chart(page, 'previous')).toHaveCount(0);
  // The workspace is as it was: the same model, the point and the examples kept.
  await expect(chart(page).locator('[data-value="fx-test-points"] > g')).toHaveCount(1);
  await expect(chart(page).locator('[data-value="fx-example-points"] > g')).toHaveCount(ex1.xs.length);
  await expectEngine(page, cfg('moons'), [L(8)]);
  // And it can be opened again.
  await ctl(page, 'fx-compare').click();
  await expect(chart(page, 'previous')).toBeVisible();
});

test('stays responsive while the largest allowed network trains', async ({ page }) => {
  test.setTimeout(120_000);
  await open(page, 'circles');
  for (let l = 0; l < 3; l++) await ctl(page, 'fx-add-layer').click();
  for (let l = 0; l < 4; l++) {
    await editLayer(page, l);
    while ((await val(page, `fx-units:${l}`).textContent()) !== '32') await ctl(page, `fx-more:${l}`).click();
  }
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
    await expect(val(page, 'fx-data-panel')).toBeVisible();
    await page.locator('[data-neuron="1-0"]').click();
    await scan(`${scheme} workspace`);
    await ctl(page, 'fx-speed:fast').click();
    await ctl(page, 'fx-train').click();
    await settle(page);
    await ctl(page, 'fx-more:0').click();
    await ctl(page, 'fx-train').click();
    await settle(page);
    await ctl(page, 'fx-test-toggle').click();
    await chart(page).focus();
    await page.keyboard.press('Enter');
    await ctl(page, 'fx-examples').click();
    await scan(`${scheme} trained with tools`);
    await ctl(page, 'fx-epoch-prev').click();
    await scan(`${scheme} history`);
    await ctl(page, 'fx-latest').click();
    await ctl(page, 'fx-compare').click();
    await scan(`${scheme} comparison`);
    await ctl(page, 'fx-compare-close').click();
    await ctl(page, 'fx-trace-record').click();
    await expect(val(page, 'fx-trace')).toHaveAttribute('data-status', 'ready', { timeout: 60_000 });
    await ctl(page, 'fx-trace-q:most-changed').click();
    await ctl(page, 'fx-trace-ins').first().click();
    await scan(`${scheme} trace`);
  }
});
