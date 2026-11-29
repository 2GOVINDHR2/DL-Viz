/**
 * Level 1 Experiment 03, Stage 3 (ADR-110): the controls sit beside or right under the graph they change.
 * Controls visible without opening anything; each control's effect lands in its own graph and direction;
 * dragging updates the value continuously; measured control-to-graph distances at five widths; no overflow.
 */
import { expect, test, type Locator, type Page } from '@playwright/test';

const URL = '/#/level-1/experiment-03';
/** The five widths from the brief, at the heights of common devices of that width. */
const SCREENS: [number, number][] = [
  [1440, 900],
  [1024, 768],
  [768, 1024],
  [390, 844],
  [320, 568],
];
const P1 = ['p1:w0', 'p1:w2', 'p1:b0', 'p1:w1', 'p1:w3', 'p1:b1'];
const P3 = ['p3:w0', 'p3:w1', 'p3:b'];
const P4 = ['p4:b0', 'p4:b1'];

const range = (page: Page, id: string) => page.locator(`[data-control="${id}"]`);
/** The whole control: its label, its number field and its slider. */
const control = (page: Page, id: string) =>
  range(page, id).locator('xpath=ancestor::div[contains(@class, "lv-control")][1]');
const exact = (page: Page, id: string) => page.locator(`[data-control="${id}:exact"]`);
const set = async (page: Page, id: string, v: string): Promise<void> => {
  await exact(page, id).fill(v);
  await exact(page, id).press('Enter');
};

/** The CSS selector of a graph locator built from `[data-plot=…]`. */
const sel = async (l: Locator): Promise<string> => `[data-plot="${await l.getAttribute('data-plot')}"]`;

/** Distance in px between two boxes: 0 when they touch, overlap or sit side by side. */
async function gap(a: Locator, b: Locator): Promise<number> {
  const p = (await a.boundingBox())!;
  const q = (await b.boundingBox())!;
  const dx = Math.max(0, q.x - (p.x + p.width), p.x - (q.x + q.width));
  const dy = Math.max(0, q.y - (p.y + p.height), p.y - (q.y + q.height));
  return Math.hypot(dx, dy);
}

/** Centres of the plotted points' markers, in pixels from the graph's top-left corner. */
async function centres(svg: Locator): Promise<{ x: number; y: number }[]> {
  return svg.evaluate((el) =>
    // Each point's own marker: a circle (r 7 in coordinate plots, 9 in decision charts) or a square, not its rings.
    [
      ...el.querySelectorAll(
        '[data-point] > rect, [data-point] > circle[r="7"], [data-point] > circle[r="9"]',
      ),
    ].map((m) => {
      const r = m.getBoundingClientRect();
      const o = el.getBoundingClientRect();
      return { x: r.x - o.x + r.width / 2, y: r.y - o.y + r.height / 2 };
    }),
  );
}

test('Part 1 and Part 4 controls are visible by default, with nothing to open', async ({ page }) => {
  await page.goto(URL);
  for (const id of [...P1, ...P3, ...P4]) {
    await expect(range(page, id)).toBeVisible();
    await expect(exact(page, id)).toBeVisible();
    expect(await range(page, id).evaluate((e) => e.closest('details'))).toBeNull();
  }
  await expect(page.locator('[data-tour="nonlinear-toggle"]')).toBeVisible();
  await expect(page.getByText('Set the weights and biases yourself')).toHaveCount(0);
  await expect(page.getByText('Change the hidden biases')).toHaveCount(0);
  // Default values are shown next to the sliders.
  await expect(exact(page, 'p1:w2')).toHaveValue('0.8');
  await expect(exact(page, 'p4:b0')).toHaveValue('0');
  await expect(exact(page, 'p4:b1')).toHaveValue('-1');
});

test('Part 1: the x′ row moves points only sideways, the y′ row only up or down', async ({ page }) => {
  await page.goto(URL);
  const x = page.locator('fieldset[data-axis="horizontal"]');
  const y = page.locator('fieldset[data-axis="vertical"]');
  await expect(x.locator('legend')).toContainText('x′: the new horizontal position');
  await expect(y.locator('legend')).toContainText('y′: the new vertical position');
  for (const id of ['p1:w0', 'p1:w2', 'p1:b0'])
    await expect(x.locator(`[data-control="${id}"]`)).toHaveCount(1);
  for (const id of ['p1:w1', 'p1:w3', 'p1:b1'])
    await expect(y.locator(`[data-control="${id}"]`)).toHaveCount(1);
  const after = page.locator('[data-plot="after"] svg');
  const before = await centres(after);
  expect(before).toHaveLength(8);
  await set(page, 'p1:b0', '0.5');
  const shifted = await centres(after);
  for (let i = 0; i < before.length; i++) {
    expect(shifted[i].x - before[i].x).toBeGreaterThan(5);
    expect(Math.abs(shifted[i].y - before[i].y)).toBeLessThan(0.5);
  }
  await set(page, 'p1:b1', '0.5');
  const lifted = await centres(after);
  for (let i = 0; i < before.length; i++) {
    expect(shifted[i].y - lifted[i].y).toBeGreaterThan(5);
    expect(Math.abs(lifted[i].x - shifted[i].x)).toBeLessThan(0.5);
  }
  // The engine's layer and its calculation follow (unchanged computation path).
  await expect(page.locator('[data-value="layer-now"]')).toContainText(
    'x′ = (x₁ × 1.00) + (x₂ × 0.80) + 0.50',
  );
  await expect(page.locator('[data-value="layer-now"]')).toContainText(
    'y′ = (x₁ × 0.00) + (x₂ × 1.00) + 0.50',
  );
});

test('Part 4: hidden bias 1 moves hidden points sideways, hidden bias 2 up or down (in a fixed frame)', async ({
  page,
}) => {
  await page.goto(URL);
  const hidden = page.locator('[data-plot="hidden"] svg[aria-label^="Hidden space"]');
  await expect(page.locator('.lv-p4-bias[data-axis="horizontal"] [data-control="p4:b0"]')).toHaveCount(1);
  await expect(page.locator('.lv-p4-bias[data-axis="vertical"] [data-control="p4:b1"]')).toHaveCount(1);
  const before = await centres(hidden);
  expect(before).toHaveLength(4);
  // Values that keep the hidden-space frame as it is (it grows in whole steps when points near an edge, ADR-109),
  // so a move on screen is a move of the point, not a change of scale.
  await set(page, 'p4:b0', '-0.2');
  const after = await centres(hidden);
  // No activation: every point moves left by the same amount and not vertically.
  for (let i = 0; i < before.length; i++) {
    expect(before[i].x - after[i].x).toBeGreaterThan(5);
    expect(Math.abs(after[i].y - before[i].y)).toBeLessThan(0.5);
  }
  await set(page, 'p4:b1', '-0.8');
  const up = await centres(hidden);
  for (let i = 0; i < before.length; i++) {
    expect(after[i].y - up[i].y).toBeGreaterThan(5);
    expect(Math.abs(up[i].x - after[i].x)).toBeLessThan(0.5);
  }
  await expect(page.locator('[data-value="output-inputs"]')).toContainText(
    'hidden 1 = 0.80, hidden 2 = 0.20',
  );
});

test('sliders: keyboard steps, and a continuous drag updates the value, the number and the graph', async ({
  page,
}) => {
  await page.goto(URL);
  // Keyboard: one arrow press is one step.
  await range(page, 'p3:b').focus();
  await page.keyboard.press('ArrowRight');
  await expect(exact(page, 'p3:b')).toHaveValue('-0.4');
  await expect(range(page, 'p3:b')).toHaveAttribute('aria-valuetext', '−0.40');
  // Drag the thumb of hidden bias 1 across the track, sampling the value on the way.
  const slider = range(page, 'p4:b0');
  await slider.scrollIntoViewIfNeeded();
  const box = (await slider.boundingBox())!;
  const y = box.y + box.height / 2;
  await page.mouse.move(box.x + box.width / 2, y);
  await page.mouse.down();
  const seen = new Set<string>();
  for (let k = 1; k <= 10; k++) {
    await page.mouse.move(box.x + box.width / 2 + (k * (box.width / 2 - 4)) / 10, y);
    seen.add(await exact(page, 'p4:b0').inputValue());
  }
  await page.mouse.up();
  expect(seen.size).toBeGreaterThanOrEqual(5);
  await expect(exact(page, 'p4:b0')).toHaveValue('2');
  await expect(page.locator('[data-value="output-inputs"]')).toContainText('hidden 1 = 3.00');
  // The track fill follows the value (the opt-in filled track).
  expect(await slider.evaluate((e) => (e as HTMLElement).style.getPropertyValue('--lv-fill'))).toBe('100%');
});

test('Part 3: changing the weights and bias still moves the boundary and updates score and feedback', async ({
  page,
}) => {
  await page.goto(URL);
  const path = page.locator('[data-plot="p3-boundary"] svg');
  const first = await path.innerHTML();
  await set(page, 'p3:w0', '-1');
  expect(await path.innerHTML()).not.toBe(first);
  await expect(page.locator('[data-value="p3-feedback"]')).toBeVisible();
  await expect(page.locator('[data-value="p3-score"]')).toContainText('correct now');
});

for (const [width, height] of SCREENS) {
  test(`at ${width}×${height}: readable graphs, controls next to them, immediate feedback, no overflow`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height });
    await page.goto(URL);
    await expect(page.locator('[data-plot="hidden"] svg')).toBeVisible();
    // 6. No horizontal overflow.
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth),
    ).toBeLessThanOrEqual(0);
    const parts = [
      { graph: page.locator('[data-plot="after"]'), ids: P1, poke: 'p1:b0' },
      { graph: page.locator('[data-plot="p3-boundary"]'), ids: P3, poke: 'p3:b' },
      { graph: page.locator('[data-plot="hidden"]'), ids: P4, poke: 'p4:b0' },
    ];
    const report: Record<string, number | string> = {};
    for (const { graph, ids, poke } of parts) {
      // 1. The graph is large enough: at least 300 px square wherever the screen allows (the full width of a
      //    320 px phone otherwise), and never squeezed below 340 px on a desktop.
      const svg = (await graph.locator('svg').first().boundingBox())!;
      report[`${poke} graph`] = `${Math.round(svg.width)}×${Math.round(svg.height)}`;
      expect(svg.width, 'graph width').toBeGreaterThanOrEqual(width >= 1000 ? 340 : width >= 390 ? 300 : 230);
      expect(Math.abs(svg.width - svg.height)).toBeLessThan(2);
      // 2–3. Every control is shown, and placed next to its graph.
      for (const id of ids) {
        await expect(range(page, id)).toBeVisible();
        const d = await gap(graph, control(page, id));
        report[id] = Math.round(d);
        if (width >= 600) expect(d, `${id} is ${Math.round(d)}px from its graph`).toBeLessThanOrEqual(600);
      }
      const nearest = Math.min(...ids.map((id) => report[id] as number));
      expect(nearest, `${ids[0]}… nearest control`).toBeLessThanOrEqual(200);
      // 7. Changing a control has an immediately visible effect: with the graph just under the site header and
      //    the slider scrolled into view as a learner would, one arrow key changes the plotted picture.
      // Scroll as a learner would: the top of the graph or of the slider, whichever is higher, just under the
      // site header; then, if the slider is still below the screen, just far enough to bring it up.
      const header = (await page.locator('.lv-header').boundingBox())!.height;
      const top = await page.evaluate(
        ([a, b]) =>
          Math.min(...[a, b].map((q) => document.querySelector(q)!.getBoundingClientRect().top)) +
          window.scrollY,
        [await sel(graph), `.lv-control:has([data-control="${poke}"])`],
      );
      await page.evaluate((y) => window.scrollTo(0, y), top - header - 8);
      const sb = (await control(page, poke).boundingBox())!;
      if (sb.y + sb.height > height - 8)
        await page.evaluate((dy) => window.scrollBy(0, dy), sb.y + sb.height - height + 8);
      const picture = graph.locator('svg').first();
      const was = await picture.innerHTML();
      await range(page, poke).evaluate((e) => (e as HTMLElement).focus({ preventScroll: true }));
      await page.keyboard.press('ArrowRight');
      await expect.poll(() => picture.innerHTML()).not.toBe(was);
      const g = (await picture.boundingBox())!;
      // The whole control counts: its label, its number field and its slider.
      const c = (await control(page, poke).boundingBox())!;
      // The control (label, number and slider) is fully on screen, and at least half of the graph is.
      const visible = Math.min(g.y + g.height, height) - Math.max(g.y, header);
      const together = c.y >= header - 1 && c.y + c.height <= height && visible >= g.height / 2;
      report[`${poke} on screen with its graph`] = String(together);
      // On the 568 px-tall phone the site header alone takes about 200 px; graph and slider cannot both fit.
      if (height >= 700) expect(together, `${poke} and its graph on screen together`).toBe(true);
      await page.keyboard.press('ArrowLeft');
    }
    test.info().annotations.push({ type: 'measured', description: JSON.stringify(report) });
    // 4. Numbers stay readable: the exact-value fields are not clipped.
    for (const id of [...P1, ...P3, ...P4]) {
      const f = exact(page, id);
      expect(await f.evaluate((e) => e.scrollWidth <= e.clientWidth + 1)).toBe(true);
      expect((await f.boundingBox())!.width).toBeGreaterThanOrEqual(48);
    }
    // 5. Every slider offers a touch-sized hit area.
    for (const id of [...P1, ...P3, ...P4])
      expect((await range(page, id).boundingBox())!.height).toBeGreaterThanOrEqual(44);
  });
}

test('on a phone, the “After” graph stays in view while the last Part 1 slider is used', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(URL);
  const plot = page.locator('[data-plot="after"]');
  const header = (await page.locator('.lv-header').boundingBox())!;
  // Scroll so that the last slider sits just below where the graph sticks.
  const p0 = (await plot.boundingBox())!;
  const s0 = (await control(page, 'p1:b1').boundingBox())!;
  await page.evaluate((dy) => window.scrollBy(0, dy), s0.y - (header.height + p0.height + 8));
  await page.waitForTimeout(150);
  const p = (await plot.boundingBox())!;
  const s = (await control(page, 'p1:b1').boundingBox())!;
  expect(p.y).toBeGreaterThanOrEqual(header.y + header.height - 1); // below the site header, not under it
  expect(s.y).toBeGreaterThanOrEqual(p.y + p.height - 1); // the slider is not covered by the graph
  expect(s.y + s.height).toBeLessThanOrEqual(844); // and both are on screen together
  const svg = page.locator('[data-plot="after"] svg');
  const before = await centres(svg);
  await range(page, 'p1:b1').focus();
  for (let k = 0; k < 5; k++) await page.keyboard.press('ArrowRight');
  await expect(exact(page, 'p1:b1')).toHaveValue('0.5');
  const after = await centres(svg);
  expect(before[0].y - after[0].y).toBeGreaterThan(5);
  // Scrolling to the end of the controls never leaves a slider under the graph: the group ends with a spacer.
  await control(page, 'p1:b1').scrollIntoViewIfNeeded();
  const p2 = (await plot.boundingBox())!;
  const s2 = (await control(page, 'p1:b1').boundingBox())!;
  expect(s2.y + s2.height <= p2.y + 1 || s2.y >= p2.y + p2.height - 1).toBe(true);
});
