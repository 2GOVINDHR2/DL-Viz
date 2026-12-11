/**
 * The final experiment, "Build and train your own neural network" (ADR-136), in the built app.
 * The boundary on the page is compared with an independent engine run made in the test (same dataset, architecture,
 * seed and number of updates): which points are on the wrong side, and where the boundary runs, must be the engine's.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { contourSegments } from '../../src/learn/viz/contour';
import { Experiment, paramCount, type DatasetId } from '../../src/learn/final/net';

const URL = '/#/learning/build-a-network';
const msg = (page: Page) => page.locator('[data-value="fx-message"]');
const chart = (page: Page) => page.locator('[data-value="fx-boundary"]');
const ctl = (page: Page, id: string) => page.locator(`[data-control="${id}"]`);

/** The page's grid resolution for a network (as in BuildNetwork.tsx). */
const res = (hidden: number[]) => (paramCount(hidden) > 1200 ? 32 : 44);

/** The indices of the points drawn as on the wrong side. */
async function wrongOnPage(page: Page): Promise<number[]> {
  return page
    .locator('[data-value="fx-points"] > g')
    .evaluateAll((gs) =>
      gs.map((g, i) => (g.getAttribute('data-wrong') === 'true' ? i : -1)).filter((i) => i >= 0),
    );
}

/** The engine's own run of the same experiment: same seed, same number of updates. */
function replay(d: DatasetId, hidden: number[], seed: number, updates: number) {
  const e = new Experiment(d, hidden, seed);
  for (let i = 0; i < updates; i++) e.update();
  return { wrong: e.status.wrong, segments: contourSegments(e.grid(res(hidden)), 0.5).length };
}

async function expectEngine(page: Page, d: DatasetId, hidden: number[], seed: number) {
  const updates = Number(await msg(page).getAttribute('data-updates'));
  const r = replay(d, hidden, seed, updates);
  expect(await wrongOnPage(page)).toEqual(r.wrong);
  // The boundary line: the same within a segment or two (the browser's and Node's floating-point maths can differ in
  // the last digits, which can move a crossing that lies exactly on a grid cell's edge).
  const segs = Number(await page.locator('[data-value="fx-line"]').getAttribute('data-segments'));
  expect(Math.abs(segs - r.segments)).toBeLessThanOrEqual(2);
  return updates;
}

async function settle(page: Page, timeout = 60_000) {
  await expect(msg(page)).not.toHaveAttribute('data-phase', 'training', { timeout });
}

test('opens with a dataset, an untrained network and its boundary from the engine', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('main h1')).toHaveText('Build and Train Your Own Neural Network');
  await expect(ctl(page, 'fx-data:linear')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('[data-value="fx-points"] > g')).toHaveCount(120);
  await expect(page.locator('[data-value="fx-points"] > g[data-group="a"]')).toHaveCount(60);
  await expect(page.locator('[data-value="fx-regions"]')).toHaveAttribute('href', /^data:image\/png/);
  await expect(page.locator('[data-value="fx-net"]')).toHaveAttribute('data-sizes', '2-4-1');
  await expect(msg(page)).toHaveAttribute('data-phase', 'ready');
  await expect(msg(page)).toContainText('random starting connections');
  await expectEngine(page, 'linear', [4], 1);
  // No technical vocabulary on the page.
  await page.locator('details[data-value="fx-options"]').evaluate((d) => d.setAttribute('open', ''));
  await expect(page.locator('main')).not.toContainText(
    /epoch|optimi[sz]er|batch|learning rate|initiali[sz]/i,
  );
});

test('changing the dataset shows it at once, with a fresh network', async ({ page }) => {
  await page.goto(URL);
  const before = await page
    .locator('[data-value="fx-points"] circle, [data-value="fx-points"] rect')
    .first()
    .getAttribute('cx');
  await ctl(page, 'fx-data:circles').click();
  await expect(ctl(page, 'fx-data:circles')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('[data-value="fx-pattern"]')).toContainText('surrounds');
  expect(await page.locator('[data-value="fx-points"] circle').first().getAttribute('cx')).not.toBe(before);
  await expectEngine(page, 'circles', [4], 2); // the second network of the session: seed 2
  await ctl(page, 'fx-data:moons').click();
  await expectEngine(page, 'moons', [4], 3);
});

test('the builder changes the network, and explains its limits', async ({ page }) => {
  await page.goto(URL);
  await ctl(page, 'fx-add-layer').click();
  await expect(page.locator('[data-value="fx-net"]')).toHaveAttribute('data-sizes', '2-4-4-1');
  await ctl(page, 'fx-more:1').click();
  await ctl(page, 'fx-more:1').click();
  await expect(page.locator('[data-value="fx-units:1"]')).toHaveText('6');
  await ctl(page, 'fx-less:0').click();
  await expect(page.locator('[data-value="fx-net"]')).toHaveAttribute('data-sizes', '2-3-6-1');
  await expect(page.locator('[data-value="fx-size"]')).toContainText(`${paramCount([3, 6])} connections`);
  await expectEngine(page, 'linear', [3, 6], 4);
  // Layers up to the limit, then a plain explanation.
  for (let i = 0; i < 3; i++) await ctl(page, 'fx-add-layer').click();
  await expect(ctl(page, 'fx-add-layer')).toHaveAttribute('aria-disabled', 'true');
  await ctl(page, 'fx-add-layer').click({ force: true });
  await expect(page.locator('[data-value="fx-limit"]')).toContainText('5 layers is the most');
  await expect(page.locator('[data-value="fx-net"]')).toHaveAttribute('data-sizes', '2-3-6-4-4-4-1');
  // Down to no hidden layer at all.
  for (let i = 0; i < 5; i++) await ctl(page, 'fx-remove:0').click();
  await expect(page.locator('[data-value="fx-net"]')).toHaveAttribute('data-sizes', '2-1');
  await expect(page.locator('[data-value="fx-no-hidden"]')).toBeVisible();
  await expect(page.locator('[data-value="fx-limit"]')).toHaveText('');
});

test('XOR: no hidden layer stops improving; one small hidden layer learns it — boundaries from the engine', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.goto(URL);
  await ctl(page, 'fx-data:xor').click(); // seed 2
  await ctl(page, 'fx-remove:0').click(); // seed 3
  await ctl(page, 'fx-train').click();
  await expect(msg(page)).toHaveAttribute('data-phase', 'training');
  await settle(page);
  await expect(msg(page)).toHaveAttribute('data-phase', 'stuck');
  await expect(msg(page)).toContainText('The network has stopped improving');
  await expect(msg(page)).toContainText('can only draw a straight boundary');
  await expect(ctl(page, 'fx-train')).toBeDisabled();
  await expectEngine(page, 'xor', [], 3);
  expect(Number(await chart(page).getAttribute('data-wrong'))).toBeGreaterThan(30);

  await ctl(page, 'fx-add-layer').click(); // seed 4: hidden [4]
  await expect(msg(page)).toHaveAttribute('data-phase', 'ready');
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expectEngine(page, 'xor', [4], 4); // fresh: not the previous network's predictions
  await ctl(page, 'fx-train').click();
  await settle(page);
  await expect(msg(page)).toHaveAttribute('data-phase', 'learned');
  await expect(msg(page)).toContainText('The network has learned to separate these groups.');
  await expect(chart(page)).toHaveAttribute('data-wrong', '0');
  await expect(page.locator('[data-value="fx-points"] > g[data-wrong]')).toHaveCount(0);
  await expectEngine(page, 'xor', [4], 4);
});

test('circles and moons: two neurons struggle, more neurons learn', async ({ page }) => {
  test.setTimeout(180_000);
  await page.goto(URL);
  let seed = 1;
  for (const d of ['circles', 'moons'] as const) {
    await ctl(page, `fx-data:${d}`).click();
    seed++;
    if ((await page.locator('[data-value="fx-units:0"]').textContent()) !== '2') {
      // From 4 neurons down to 2: two new networks.
      await ctl(page, 'fx-less:0').click();
      await ctl(page, 'fx-less:0').click();
      seed += 2;
    }
    await ctl(page, 'fx-train').click();
    await settle(page);
    await expect(msg(page)).toHaveAttribute('data-phase', 'stuck');
    await expectEngine(page, d, [2], seed);
    for (let i = 0; i < 6; i++) await ctl(page, 'fx-more:0').click();
    seed += 6;
    await ctl(page, 'fx-train').click();
    await settle(page);
    await expect(msg(page)).toHaveAttribute('data-phase', 'learned');
    await expectEngine(page, d, [8], seed);
    for (let i = 0; i < 6; i++) await ctl(page, 'fx-less:0').click();
    seed += 6;
  }
});

test('the boundary changes while training; stop pauses, continue resumes; a new experiment is fresh', async ({
  page,
}) => {
  await page.goto(URL);
  await ctl(page, 'fx-data:moons').click(); // seed 2
  const initial = await page.locator('[data-value="fx-regions"]').getAttribute('href');
  await ctl(page, 'fx-train').click();
  await expect.poll(async () => Number(await msg(page).getAttribute('data-updates'))).toBeGreaterThan(20);
  await ctl(page, 'fx-stop').click();
  await expect(msg(page)).toHaveAttribute('data-phase', 'paused');
  expect(await page.locator('[data-value="fx-regions"]').getAttribute('href')).not.toBe(initial);
  const n = await expectEngine(page, 'moons', [4], 2);
  await page.waitForTimeout(300);
  await expect(msg(page)).toHaveAttribute('data-updates', String(n)); // really stopped
  await ctl(page, 'fx-train').click(); // Continue
  await settle(page);
  expect(Number(await msg(page).getAttribute('data-updates'))).toBeGreaterThan(n);
  await expectEngine(page, 'moons', [4], 2); // one continuous run of the same network

  await ctl(page, 'fx-new').click(); // seed 3
  await expect(msg(page)).toHaveAttribute('data-phase', 'ready');
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expectEngine(page, 'moons', [4], 3);
});

test('more training options: collapsed, the adjustment size changes training, continue after a stop', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.goto(URL);
  const details = page.locator('details[data-value="fx-options"]');
  await expect(details).not.toHaveAttribute('open', '');
  await expect(ctl(page, 'fx-step:balanced')).toBeHidden();
  await details.locator('summary').click();
  await expect(ctl(page, 'fx-step:balanced')).toHaveAttribute('aria-pressed', 'true');
  await expect(ctl(page, 'fx-continue')).toBeDisabled();

  // Larger adjustments learn moons in fewer updates than smaller ones.
  const updatesWith = async (step: 'smaller' | 'larger') => {
    await ctl(page, `fx-step:${step}`).click();
    await ctl(page, 'fx-data:moons').click();
    await ctl(page, 'fx-data:xor').click();
    await ctl(page, 'fx-train').click();
    await settle(page);
    await expect(msg(page)).toHaveAttribute('data-phase', 'learned');
    return Number(await msg(page).getAttribute('data-updates'));
  };
  const small = await updatesWith('smaller');
  const large = await updatesWith('larger');
  expect(large).toBeLessThan(small);

  // After "stopped improving", continuing keeps the same network and trains on.
  await ctl(page, 'fx-data:circles').click();
  await ctl(page, 'fx-less:0').click();
  await ctl(page, 'fx-less:0').click();
  await ctl(page, 'fx-train').click();
  await settle(page);
  await expect(msg(page)).toHaveAttribute('data-phase', 'stuck');
  const n = Number(await msg(page).getAttribute('data-updates'));
  await expect(ctl(page, 'fx-continue')).toBeEnabled();
  await ctl(page, 'fx-continue').click();
  await settle(page);
  expect(Number(await msg(page).getAttribute('data-updates'))).toBeGreaterThan(n);
});

test('stays responsive while the largest allowed network trains', async ({ page }) => {
  test.setTimeout(120_000);
  await page.goto(URL);
  for (let l = 0; l < 3; l++) await ctl(page, 'fx-add-layer').click();
  for (let l = 0; l < 4; l++)
    while ((await page.locator(`[data-value="fx-units:${l}"]`).textContent()) !== '32')
      await ctl(page, `fx-more:${l}`).click();
  await expect(page.locator('[data-value="fx-net"]')).toHaveAttribute('data-sizes', '2-32-32-32-32-1');
  await ctl(page, 'fx-add-layer').click({ force: true });
  await expect(page.locator('[data-value="fx-limit"]')).toContainText('as large as this experiment allows');
  await ctl(page, 'fx-data:circles').click();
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
  expect(frames[frames.length >> 1]).toBeLessThan(60); // median frame
  // The stop button answers promptly.
  const t0 = Date.now();
  await ctl(page, 'fx-stop').click();
  await expect(msg(page)).toHaveAttribute('data-phase', 'paused');
  expect(Date.now() - t0).toBeLessThan(1000);
});

test('accessible in light and dark, and laid out without overflow at desktop widths', async ({ page }) => {
  test.setTimeout(120_000);
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(URL);
    await page.locator('details[data-value="fx-options"]').evaluate((d) => d.setAttribute('open', ''));
    const r = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
    expect(
      r.violations.map((v) => `${v.id}: ${v.nodes.length}`),
      scheme,
    ).toEqual([]);
  }
  for (const [w, h] of [
    [1920, 1080],
    [1440, 900],
    [1366, 768],
    [1280, 800],
    [1024, 768],
  ]) {
    await page.setViewportSize({ width: w, height: h });
    await page.goto(URL);
    const m = await page.evaluate(() => {
      const box = (s: string) => document.querySelector(s)!.getBoundingClientRect();
      return {
        overflow: document.documentElement.scrollWidth - window.innerWidth,
        chart: box('[data-value="fx-boundary"]'),
        side: box('.fx-side'),
      };
    });
    expect(m.overflow, `${w}`).toBeLessThanOrEqual(0);
    expect(m.chart.width, `${w}`).toBeGreaterThan(380);
    // Side by side: the controls sit beside the chart, not below it.
    expect(m.side.left, `${w}`).toBeGreaterThanOrEqual(m.chart.right);
  }
});
