/**
 * Level 1 Experiment 03, Stage 5 (ADR-112): Part 4's guided walk-through (with the movement between the two engine
 * results, and without it under reduced motion), the linked line on narrow screens, Part 2's layer links and
 * overlay, and the one affine sentence, plus an accessibility audit of the new states.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';

const URL = '/#/level-1/experiment-03';
const set = async (page: Page, control: string, value: string): Promise<void> => {
  const field = page.locator(`[data-control="${control}:exact"]`);
  await field.fill(value);
  await field.press('Enter');
};
/** The screen y of (0, 0)'s marker in the hidden-space graph, relative to the graph. */
const y00 = (page: Page) =>
  page.locator('[data-plot="hidden"] svg').evaluate((svg) => {
    const m = svg.querySelector('[data-point="0,0"] > rect') ?? svg.querySelector('[data-point] > rect')!;
    return m.getBoundingClientRect().y - svg.getBoundingClientRect().y;
  });
const ticks = (page: Page) => page.locator('[data-plot="hidden"] svg text').allTextContents();

test.describe('Part 4: the walk-through', () => {
  test('three steps set the network, say what happens, and step 2 moves (0, 0) smoothly to its ReLU place', async ({
    page,
  }) => {
    await page.goto(URL);
    const text = page.locator('[data-value="walk-text"]');
    await expect(text).toContainText('Start with step 1');
    await page.locator('[data-control="walk:1"]').click();
    await expect(page.locator('[data-control="nonlinear:linear"]')).toBeChecked();
    await expect(text).toContainText('(0, 0) → (0, −1)');
    await expect(text).toContainText('gets 3 of 4 right');
    // One frame for both activations while walking: it reaches −1.0 on the hidden 2 axis.
    expect(await ticks(page)).toContain('−1.0');
    const start = await y00(page);
    await page.locator('[data-control="walk:2"]').click();
    await expect(page.locator('[data-control="nonlinear:relu"]')).toBeChecked();
    await expect(text).toContainText('(0, 0) moves from (0, −1) to (0, 0)');
    const seen = new Set<number>();
    for (let k = 0; k < 16; k++) {
      seen.add(Math.round(await y00(page)));
      await page.waitForTimeout(70);
    }
    await page.waitForTimeout(600);
    const end = await y00(page);
    expect(end).toBeLessThan(start - 20); // it went up: from hidden 2 = −1 to 0
    const between = [...seen].filter((v) => v < start - 2 && v > end + 2);
    expect(between.length, 'positions strictly between start and end').toBeGreaterThan(1);
    await page.locator('[data-control="walk:3"]').click();
    await expect(text).toContainText('4 of 4 correct. That is XOR');
    await expect(page.locator('[data-control="p4-hidden-part:boundary"]')).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(page.locator('[data-plot="hidden"] figure')).toHaveAttribute('data-explaining', 'boundary');
    await expect(page.locator('[data-control="walk:3"]')).toHaveAttribute('aria-pressed', 'true');
  });

  test('with reduced motion the point is at its ReLU place at once', async ({ page }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto(URL);
    await page.locator('[data-control="walk:1"]').click();
    const start = await y00(page);
    await page.locator('[data-control="walk:2"]').click();
    await page.waitForTimeout(60);
    const now = await y00(page);
    await page.waitForTimeout(1000);
    expect(Math.abs((await y00(page)) - now)).toBeLessThan(0.5);
    expect(now).toBeLessThan(start - 20);
  });

  test('using any other control leaves the walk, and the frame returns to its usual size', async ({
    page,
  }) => {
    await page.goto(URL);
    await page.locator('[data-control="walk:3"]').click();
    expect(await ticks(page)).toContain('−1.0');
    await set(page, 'p4:b0', '0.1');
    for (const k of [1, 2, 3])
      await expect(page.locator(`[data-control="walk:${k}"]`)).toHaveAttribute('aria-pressed', 'false');
    await expect(page.locator('[data-value="walk-text"]')).toContainText('Start with step 1');
    expect(await ticks(page)).not.toContain('−1.0');
  });
});

test.describe('Part 4 on a phone', () => {
  test.use({ hasTouch: true, viewport: { width: 390, height: 844 } });
  test('the linked line shows the followed example’s whole path under each graph; step 2 brings the hidden graph into view', async ({
    page,
  }) => {
    await page.goto(URL);
    const linked = page.locator('[data-value="p4-linked"]');
    await expect(linked).toHaveCount(2);
    await expect(linked.first()).toBeVisible();
    await expect(linked.first()).toHaveText('Followed: input (0, 1) → hidden (1, 0) → output 1 ✓');
    await page.locator('[data-plot="input"] [data-point="0,0"]').tap();
    await expect(linked.last()).toHaveText('Followed: input (0, 0) → hidden (0, −1) → output 1 ✕');
    await page.locator('[data-control="walk:2"]').tap();
    await page.waitForTimeout(1500);
    const box = (await page.locator('[data-plot="hidden"] svg').boundingBox())!;
    expect(box.y + box.height / 2).toBeGreaterThan(0);
    expect(box.y + box.height / 2).toBeLessThan(844);
    await expect(linked.last()).toHaveText('Followed: input (0, 0) → hidden (0, 0) → output 0 ✓');
  });
});

test('on a desktop the linked line is not needed: the two graphs are side by side', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(URL);
  await expect(page.locator('[data-value="p4-linked"]').first()).toBeHidden();
});

test.describe('Part 2: what connects the plots', () => {
  test('each step names its layer and shows that layer’s equations', async ({ page }) => {
    await page.goto(URL);
    const one = page.locator('[data-value="p2-link-1"]');
    await expect(one).toContainText('① → Layer 1 (Turn) → ②');
    await expect(one).toContainText('x′ = (x₁ × 0.866)');
    await expect(one).toContainText('+ (x₂ × −0.500) + 0.000');
    await page.locator('[data-control="layer2:shift"]').check({ force: true });
    await expect(page.locator('[data-value="p2-link-2"]')).toContainText('② → Layer 2 (Shift) → ③');
    await expect(page.locator('[data-value="p2-link-2"]')).toContainText('+ (x₂ × 0.00) + 0.80');
  });

  test('the overlay puts the single layer’s result exactly on Layer 2’s, and a new layer clears it', async ({
    page,
  }) => {
    await page.goto(URL);
    await page.locator('[data-control="combine"]').click();
    await page.locator('[data-control="overlay"]').check();
    const third = page.locator('.lv-p3-flow li').nth(2).locator('svg');
    await expect(third.locator('[data-overlay]')).toHaveCount(8);
    await expect(page.locator('[data-value="p2-overlay-key"]')).toContainText(
      'Every ring sits exactly on a Layer 2 point',
    );
    const gaps = await third.evaluate((svg) => {
      const rings = [...svg.querySelectorAll('[data-overlay]')].map((e) => e.getBoundingClientRect());
      const marks = [...svg.querySelectorAll('[data-point] > :last-child')].map((e) =>
        e.getBoundingClientRect(),
      );
      const c = (r: DOMRect) => [r.x + r.width / 2, r.y + r.height / 2];
      return rings.map((r, i) => Math.hypot(c(r)[0] - c(marks[i])[0], c(r)[1] - c(marks[i])[1]));
    });
    for (const g of gaps) expect(g).toBeLessThan(0.5);
    await page.locator('[data-control="layer1:flip"]').check({ force: true });
    await expect(third.locator('[data-overlay]')).toHaveCount(0);
  });
});

test('Part 1: the Shift preset says, once, that a bias makes the layer affine', async ({ page }) => {
  await page.goto(URL);
  await page.locator('[data-control="preset:shift"]').check({ force: true });
  const fb = page.locator('[data-value="p1-feedback"]');
  await expect(fb).toContainText('Strictly, adding a bias makes a layer an affine transformation');
  await page.locator('[data-control="preset:rotate"]').check({ force: true });
  await expect(fb).not.toContainText('affine');
});

test('accessibility of the new states: walk at step 3, overlay on (WCAG 2.1 AA, axe)', async ({ page }) => {
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(URL);
    await page.locator('[data-control="combine"]').click();
    await page.locator('[data-control="overlay"]').check();
    await page.locator('[data-control="walk:3"]').click();
    await page.waitForTimeout(1200);
    const r = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
    expect(
      r.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(' | ')}`),
      scheme,
    ).toEqual([]);
  }
});
