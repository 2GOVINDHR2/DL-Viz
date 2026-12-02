/**
 * Desktop proportions for the Orientation and Level 1 Experiment 01 (ADR-122): like the curriculum pages, they use
 * the window's width (up to 1560 px) and lay each part out to fit a monitor screen.
 */
import { expect, test, type Page } from '@playwright/test';

const ORIENT = '/#/level-1/orientation';
const EXP01 = '/#/level-1/experiment-01';

const box = (page: Page, sel: string) =>
  page
    .locator(sel)
    .first()
    .evaluate((el) => {
      const r = el.getBoundingClientRect();
      return { top: r.top, bottom: r.bottom, width: r.width };
    });

for (const [w, h] of [
  [1920, 1080],
  [1440, 900],
  [1366, 768],
  [1280, 800],
  [1024, 768],
] as const) {
  test(`${w}×${h}: both pages use the width, without horizontal scrolling`, async ({ page }) => {
    await page.setViewportSize({ width: w, height: h });
    for (const url of [ORIENT, EXP01]) {
      await page.goto(url);
      await expect(page.locator('h1')).toBeVisible();
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth),
        url,
      ).toBeLessThanOrEqual(0);
      expect((await box(page, '.lv-main')).width, url).toBeGreaterThanOrEqual(Math.min(w - 2, 1560));
      expect((await box(page, '.lv-header-inner')).width, url).toBeGreaterThanOrEqual(Math.min(w - 2, 1560));
    }
  });
}

test('1440×900: the Orientation fits one screen, diagram, definitions and the way on included', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(ORIENT);
  for (const sel of [
    '.lv-or-main svg',
    '[data-term="ai"]',
    '[data-term="ml"]',
    '[data-term="dl"]',
    '.lv-or-lab',
    '[data-control="next-experiment"]',
  ]) {
    const b = await box(page, sel);
    expect(b.top, sel).toBeGreaterThanOrEqual(0);
    expect(b.bottom, sel).toBeLessThanOrEqual(900);
  }
  // The three definitions sit side by side.
  const tops = await Promise.all(
    ['ai', 'ml', 'dl'].map(async (t) => Math.round((await box(page, `[data-term="${t}"]`)).top)),
  );
  expect(new Set(tops).size).toBe(1);
});

for (const [w, h] of [
  [1920, 1080],
  [1440, 900],
  [1280, 800],
] as const) {
  test(`${w}×${h}: Experiment 01's neuron, its sliders, graph and both stage results fit one screen`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: w, height: h });
    await page.goto(EXP01);
    await page
      .locator('#experiment')
      .evaluate((el) => window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 70));
    for (const sel of [
      '.lv-n1-svg',
      '[data-control="x1:exact"]',
      '[data-control="b:exact"]',
      '.lv-n1-a-graph svg',
      '[data-tour="activation-picker"]',
      '[data-value="z"]',
      '[data-value="a"]',
    ]) {
      const b = await box(page, sel);
      expect(b.top, sel).toBeGreaterThanOrEqual(60);
      expect(b.bottom, sel).toBeLessThanOrEqual(h);
    }
  });
}

test('1440×900: Experiment 01 sets its sections side by side', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(EXP01);
  // Introduction beside the objectives.
  const intro = await box(page, '.lv-n1-intro');
  const goals = await box(page, '.lv-exp-goals');
  expect(goals.top).toBeLessThan(intro.bottom);
  // Explore: all five challenges in one row; knowledge check: three questions per row.
  const ch = await page
    .locator('.lv-challenge')
    .evaluateAll((els) => els.map((e) => Math.round(e.getBoundingClientRect().top)));
  expect(new Set(ch).size).toBe(1);
  const q = await page
    .locator('.lv-question')
    .evaluateAll((els) => els.map((e) => Math.round(e.getBoundingClientRect().top)));
  expect(q.slice(0, 3).every((t) => t === q[0])).toBe(true);
});
