/**
 * The final experiment, "Build and train your own neural network" (ADR-136, redesigned in ADR-137), in the built app.
 * The page is compared with an independent engine replay made in the test (same dataset, architecture, seed and
 * number of updates): which points are on the wrong side, where the boundary runs, what test points and new points
 * are predicted — all must be the engine's.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { contourSegments } from '../../src/learn/viz/contour';
import { compare } from '../../src/learn/final/feedback';
import { Experiment, paramCount, points, unseen, type DatasetId, type XY } from '../../src/learn/final/net';

const URL = '/#/learning/build-a-network';
const msg = (page: Page) => page.locator('[data-value="fx-message"]');
const ctl = (page: Page, id: string) => page.locator(`[data-control="${id}"]`);
const cur = (page: Page) => page.locator('[data-value="fx-boundary"][data-which="current"]');
const res = (hidden: number[]) => (paramCount(hidden) > 1200 ? 32 : 44);

async function open(page: Page, d: DatasetId) {
  await page.goto(URL);
  await ctl(page, `fx-card:${d}`).click();
  await expect(page.locator('[data-slide="build"]')).toBeVisible();
}

async function wrongOnPage(page: Page): Promise<number[]> {
  return cur(page)
    .locator('[data-value="fx-points"] > g')
    .evaluateAll((gs) =>
      gs.map((g, i) => (g.getAttribute('data-wrong') === 'true' ? i : -1)).filter((i) => i >= 0),
    );
}

function replay(d: DatasetId, hidden: number[], seed: number, updates: number) {
  const e = new Experiment(d, hidden, seed);
  for (let i = 0; i < updates; i++) e.update();
  return { e, wrong: e.status.wrong, segments: contourSegments(e.grid(res(hidden)), 0.5).length };
}

/** The page shows exactly the engine's network: same misclassified points, same boundary (within float noise). */
async function expectEngine(page: Page, d: DatasetId, hidden: number[], seed: number) {
  const updates = Number(await msg(page).getAttribute('data-updates'));
  const r = replay(d, hidden, seed, updates);
  expect(await wrongOnPage(page)).toEqual(r.wrong);
  const segs = Number(await cur(page).locator('[data-value="fx-line"]').getAttribute('data-segments'));
  expect(Math.abs(segs - r.segments)).toBeLessThanOrEqual(2);
  await expect(page.locator('[data-value="fx-net"]')).toHaveAttribute(
    'data-sizes',
    [2, ...hidden, 1].join('-'),
  );
  return { updates, e: r.e };
}

/** Wait for the slide's entrance animation to finish, so contrast is measured on the final colours. */
async function idle(page: Page) {
  await page.waitForFunction(() => document.getAnimations().every((a) => a.playState !== 'running'));
}

async function settle(page: Page, timeout = 90_000) {
  await expect(msg(page)).not.toHaveAttribute('data-phase', 'training', { timeout });
}

test('slide 1: five patterns together, previews drawn from the actual training points', async ({ page }) => {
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
  // All five visible at once, in one row, without scrolling sideways.
  const boxes = await cards.evaluateAll((cs) => cs.map((c) => c.getBoundingClientRect().toJSON()));
  for (const b of boxes) {
    expect(b.top).toBeCloseTo(boxes[0].top, 0);
    expect(b.bottom).toBeLessThan(900);
  }
  for (const id of ['linear', 'xor', 'circles', 'moons', 'spiral'] as const) {
    const p = points(id);
    const pv = page.locator(`[data-value="fx-preview:${id}"]`).first();
    await expect(pv).toHaveAttribute('data-points', String(p.xs.length));
    // The first point is drawn where it really is (preview square of 120 over the dataset's square).
    const [x0, x1] = p.bounds;
    const first = pv.locator('circle, rect').first();
    const cx = Number(await first.getAttribute('cx')) || Number(await first.getAttribute('x')) + 1.9;
    expect(Math.abs(cx - ((p.xs[0][0] - x0) / (x1 - x0)) * 120)).toBeLessThan(0.01);
    await expect(pv.locator('rect')).toHaveCount(p.ys.filter((y) => y === 1).length);
  }
  // Keyboard: the cards are buttons.
  await ctl(page, 'fx-card:circles').focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('[data-slide="build"]')).toBeVisible();
  await expect(page.locator('[data-value="fx-pattern-id"]')).toContainText('Circles');
});

test('slide 2: boundary and network together; the initial boundary is the untrained network’s own', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'spiral');
  await expect(page.locator('[data-value="fx-badge"]')).toHaveText('Before training');
  await expect(msg(page)).toHaveAttribute('data-phase', 'ready');
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expect(msg(page)).toContainText('initial predictions');
  await expectEngine(page, 'spiral', [4], 1);
  await expect(cur(page).locator('[data-value="fx-points"] > g')).toHaveCount(160);
  // Both visible together in the first screen.
  for (const sel of ['[data-value="fx-boundary"]', '[data-value="fx-net"]']) {
    const b = await page.locator(sel).first().boundingBox();
    expect(b!.y + b!.height / 2).toBeLessThan(900);
    expect(b!.width).toBeGreaterThan(300);
  }
  // No tools before training: nothing to explore yet.
  await expect(page.locator('[data-value="fx-tools"]')).toHaveCount(0);
  await expect(page.locator('main')).not.toContainText(
    /epoch|optimi[sz]er|batch|learning rate|initiali[sz]/i,
  );
});

test('changing the architecture builds a fresh network and never trains it', async ({ page }) => {
  await open(page, 'moons'); // seed 1
  await ctl(page, 'fx-add-layer').click(); // seed 2
  await expect(page.locator('[data-value="fx-hint"][data-hint="layers"]')).toBeVisible();
  await ctl(page, 'fx-more:1').click(); // seed 3
  await expect(page.locator('[data-value="fx-hint"][data-hint="neurons"]')).toBeVisible();
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expect(msg(page)).toHaveAttribute('data-phase', 'ready');
  await expectEngine(page, 'moons', [4, 5], 3);
  await page.waitForTimeout(400);
  await expect(msg(page)).toHaveAttribute('data-updates', '0'); // still untrained
  // Limits, explained.
  for (let i = 0; i < 3; i++) await ctl(page, 'fx-add-layer').click();
  await ctl(page, 'fx-add-layer').click({ force: true });
  await expect(page.locator('[data-value="fx-limit"]')).toContainText('5 layers is the most');
  for (let i = 0; i < 5; i++) await ctl(page, 'fx-remove:0').click();
  await expect(page.locator('[data-value="fx-no-hidden"]')).toContainText('straight line');
});

test('XOR: no hidden layer stands still; a layer helps — kept attempt, side-by-side comparison from the engine', async ({
  page,
}) => {
  test.setTimeout(150_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await open(page, 'xor'); // seed 1, [4]
  await ctl(page, 'fx-remove:0').click(); // seed 2, []
  await ctl(page, 'fx-train').click();
  await settle(page);
  await expect(msg(page)).toHaveAttribute('data-phase', 'stuck');
  await expect(msg(page)).toHaveAttribute('data-tone', 'struggling');
  await expect(page.locator('[data-value="fx-feedback"]')).toContainText('straight line');
  await expect(page.locator('[data-value="fx-feedback-tip"]')).toContainText('Add a layer');
  const before = await expectEngine(page, 'xor', [], 2);

  await ctl(page, 'fx-add-layer').click(); // seed 3, [4]: the previous attempt is kept
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expect(msg(page)).toContainText('previous attempt is kept');
  await expectEngine(page, 'xor', [4], 3);
  await ctl(page, 'fx-train').click();
  await settle(page);
  await expect(msg(page)).toHaveAttribute('data-phase', 'learned');
  const after = await expectEngine(page, 'xor', [4], 3);

  // The comparison opens by itself: two charts, same points; the previous one is the kept network's own boundary.
  const view = page.locator('[data-value="fx-compare-view"]');
  await expect(view).toBeVisible();
  await expect(page.locator('[data-value="fx-boundary"]')).toHaveCount(2);
  const prev = page.locator('[data-value="fx-boundary"][data-which="previous"]');
  await expect(prev).toHaveAttribute('data-wrong', String(before.e.status.wrong.length));
  const c = compare(
    { hidden: [], wrong: before.e.status.wrong, trained: true },
    { hidden: [4], wrong: after.e.status.wrong, trained: true },
    'xor',
    120,
  );
  await expect(cur(page).locator('[data-fixed="true"]')).toHaveCount(c.fixed.length);
  await expect(page.locator('[data-value="fx-compare-summary"]')).toHaveAttribute('data-verdict', 'better');
  await expect(page.locator('[data-value="fx-feedback"]')).toContainText(
    'Look at how the boundary has changed',
  );
  await ctl(page, 'fx-compare-close').click();
  await expect(page.locator('[data-value="fx-boundary"]')).toHaveCount(1);
  await expect(ctl(page, 'fx-compare')).toBeVisible();
});

test('continue training after learning keeps the same network; start over is fresh', async ({ page }) => {
  test.setTimeout(120_000);
  await open(page, 'circles'); // seed 1, [4]
  await ctl(page, 'fx-train').click();
  await settle(page);
  await expect(msg(page)).toHaveAttribute('data-phase', 'learned');
  const { updates: n } = await expectEngine(page, 'circles', [4], 1);
  await expect(ctl(page, 'fx-train')).toHaveText('Continue training');
  await ctl(page, 'fx-train').click();
  await expect(page.locator('[data-value="fx-hint"][data-hint="continue"]')).toBeVisible();
  await settle(page);
  const { updates: m } = await expectEngine(page, 'circles', [4], 1); // one continuous run of the same network
  expect(m).toBeGreaterThan(n);
  await expect(page.locator('[data-value="fx-feedback"]')).toContainText('already on the right side');

  await ctl(page, 'fx-new').click(); // seed 2
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expect(page.locator('[data-value="fx-hint"][data-hint="restart"]')).toBeVisible();
  await expectEngine(page, 'circles', [4], 2);
  await expect(ctl(page, 'fx-compare')).toBeVisible(); // the trained attempt is kept
});

test('pause and resume continue the same run', async ({ page }) => {
  await open(page, 'moons');
  await ctl(page, 'fx-train').click();
  await expect.poll(async () => Number(await msg(page).getAttribute('data-updates'))).toBeGreaterThan(15);
  await ctl(page, 'fx-train').click(); // Pause
  await expect(msg(page)).toHaveAttribute('data-phase', 'paused');
  const { updates: n } = await expectEngine(page, 'moons', [4], 1);
  await page.waitForTimeout(300);
  await expect(msg(page)).toHaveAttribute('data-updates', String(n));
  await expect(ctl(page, 'fx-train')).toHaveText('Resume training');
  await ctl(page, 'fx-train').click();
  await settle(page);
  await expectEngine(page, 'moons', [4], 1);
});

test('test points and new points are the trained network’s predictions, and never become training points', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await open(page, 'circles');
  await ctl(page, 'fx-train').click();
  await settle(page);
  const { updates, e } = await expectEngine(page, 'circles', [4], 1);

  await ctl(page, 'fx-test-toggle').click();
  await expect(page.locator('[data-value="fx-hint"][data-hint="test"]')).toBeVisible();
  // Keyboard placement: the cursor starts at the centre; Enter places a point there; arrows move by 1/20 of the square.
  const [x0, x1, y0, y1] = points('circles').bounds;
  await cur(page).focus();
  await page.keyboard.press('Enter');
  for (let i = 0; i < 6; i++) await page.keyboard.press('ArrowRight');
  for (let i = 0; i < 6; i++) await page.keyboard.press('ArrowUp');
  await page.keyboard.press('Enter');
  const step = (x1 - x0) / 20;
  const placed: XY[] = [
    [(x0 + x1) / 2, (y0 + y1) / 2],
    [(x0 + x1) / 2 + 6 * step, (y0 + y1) / 2 + 6 * step],
  ];
  const expected = e.predictAt(placed);
  const shown = await cur(page)
    .locator('[data-value="fx-test-points"] > g')
    .evaluateAll((gs) => gs.map((g) => Number(g.getAttribute('data-p'))));
  expect(shown).toHaveLength(2);
  shown.forEach((p, i) => expect(Math.abs(p - expected[i])).toBeLessThan(1e-5));
  await expect(page.locator('[data-value="fx-test-note"]')).toContainText(
    `group ${expected[1] >= 0.5 ? 'B' : 'A'}`,
  );
  // Nothing was trained or added.
  await expect(msg(page)).toHaveAttribute('data-updates', String(updates));
  await expect(cur(page).locator('[data-value="fx-points"] > g')).toHaveCount(120);
  await expectEngine(page, 'circles', [4], 1);

  await ctl(page, 'fx-unseen').click();
  const u = unseen('circles', 0);
  const uw = e.predictAt(u.xs).filter((q, i) => q >= 0.5 !== u.ys[i] >= 0.5).length;
  await expect(page.locator('[data-value="fx-unseen-result"]')).toHaveAttribute('data-wrong', String(uw));
  await expect(page.locator('[data-value="fx-unseen-result"]')).toContainText('hasn’t seen before');
  await expect(cur(page).locator('[data-value="fx-unseen-points"] > g')).toHaveCount(40);
  await ctl(page, 'fx-clear-tests').click();
  await expect(cur(page).locator('[data-value="fx-test-points"] > g')).toHaveCount(0);
  await expect(cur(page).locator('[data-value="fx-unseen-points"]')).toHaveCount(0);
});

test('Spiral: four neurons stop improving with friendly advice; sixteen learn it', async ({ page }) => {
  test.setTimeout(180_000);
  await open(page, 'spiral'); // seed 1, [4]
  await ctl(page, 'fx-train').click();
  await settle(page, 150_000);
  await expect(msg(page)).toHaveAttribute('data-phase', 'stuck');
  await expect(page.locator('[data-value="fx-feedback"]')).toContainText('challenging');
  await expect(page.locator('[data-value="fx-feedback-tip"]')).toContainText('more neurons');
  await expectEngine(page, 'spiral', [4], 1);
  for (let i = 0; i < 12; i++) await ctl(page, 'fx-more:0').click(); // seeds 2..13, [16]
  await ctl(page, 'fx-train').click();
  await settle(page, 150_000);
  await expect(msg(page)).toHaveAttribute('data-phase', 'learned');
  await expectEngine(page, 'spiral', [16], 13);
});

test('changing the pattern goes back to slide 1; a new pattern starts afresh, the same one keeps the experiment', async ({
  page,
}) => {
  await open(page, 'linear');
  await ctl(page, 'fx-train').click();
  await settle(page);
  const n = await msg(page).getAttribute('data-updates');
  await ctl(page, 'fx-change-pattern').click();
  await expect(page.locator('[data-slide="choose"]')).toBeVisible();
  await expect(ctl(page, 'fx-card:linear')).toHaveAttribute('aria-current', 'true');
  await ctl(page, 'fx-card:linear').click();
  await expect(msg(page)).toHaveAttribute('data-updates', n!); // kept
  await ctl(page, 'fx-new').click(); // keep an attempt, seed 2
  await ctl(page, 'fx-change-pattern').click();
  await ctl(page, 'fx-card:moons').click(); // seed 3
  await expect(msg(page)).toHaveAttribute('data-updates', '0');
  await expect(page.locator('[data-value="fx-tools"]')).toHaveCount(0); // the linear attempt does not carry over
  await expectEngine(page, 'moons', [4], 3);
});

test('more training options: collapsed, explained, and the adjustment size changes training', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await open(page, 'xor');
  const details = page.locator('details[data-value="fx-options"]');
  await expect(details).not.toHaveAttribute('open', '');
  await details.locator('summary').click();
  await expect(details).toContainText('How big each adjustment');
  const updatesWith = async (step: 'smaller' | 'larger') => {
    await ctl(page, `fx-step:${step}`).click();
    if (await ctl(page, 'fx-new').isEnabled()) await ctl(page, 'fx-new').click(); // a fresh network with this size
    await ctl(page, 'fx-train').click();
    await settle(page);
    await expect(msg(page)).toHaveAttribute('data-phase', 'learned');
    return Number(await msg(page).getAttribute('data-updates'));
  };
  const small = await updatesWith('smaller');
  const large = await updatesWith('larger');
  expect(large).toBeLessThan(small);
});

test('stays responsive while the largest allowed network trains', async ({ page }) => {
  test.setTimeout(120_000);
  await open(page, 'circles');
  for (let l = 0; l < 3; l++) await ctl(page, 'fx-add-layer').click();
  for (let l = 0; l < 4; l++)
    while ((await page.locator(`[data-value="fx-units:${l}"]`).textContent()) !== '32')
      await ctl(page, `fx-more:${l}`).click();
  await ctl(page, 'fx-add-layer').click({ force: true });
  await expect(page.locator('[data-value="fx-limit"]')).toContainText('as large as this experiment allows');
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

test('accessible in light and dark on both slides; layout without overflow; comparison adapts to width', async ({
  page,
}) => {
  test.setTimeout(150_000);
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank'); // a real reload: the same hash URL would keep the page's state
    await page.goto(URL);
    await idle(page);
    const a = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
    expect(
      a.violations.map((v) => `${v.id}: ${v.nodes.length}`),
      `${scheme} slide 1`,
    ).toEqual([]);
    await ctl(page, 'fx-card:linear').click();
    await ctl(page, 'fx-train').click();
    await settle(page);
    await ctl(page, 'fx-new').click();
    await page.locator('details[data-value="fx-options"]').evaluate((d) => d.setAttribute('open', ''));
    await idle(page);
    const b = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
    expect(
      b.violations.map((v) => `${v.id}: ${v.nodes.length}`),
      `${scheme} slide 2`,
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
    await page.goto('about:blank'); // a real reload: the same hash URL would keep the page's state
    await page.goto(URL);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth),
      `${w}`,
    ).toBeLessThanOrEqual(0);
    await ctl(page, 'fx-card:linear').click();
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
    expect(m.side.left, `${w}`).toBeGreaterThanOrEqual(m.chart.right);
  }
  // Narrow: the comparison is one chart at a time with a switch; wide: side by side.
  await page.setViewportSize({ width: 1024, height: 768 });
  await page.goto('about:blank');
  await page.goto(URL);
  await ctl(page, 'fx-card:linear').click();
  await ctl(page, 'fx-train').click();
  await settle(page);
  await ctl(page, 'fx-new').click();
  await ctl(page, 'fx-compare').click();
  await expect(page.locator('[data-value="fx-boundary"]')).toHaveCount(1);
  await ctl(page, 'fx-show:previous').click();
  await expect(page.locator('[data-value="fx-boundary"][data-which="previous"]')).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(page.locator('[data-value="fx-boundary"]')).toHaveCount(2);
});
