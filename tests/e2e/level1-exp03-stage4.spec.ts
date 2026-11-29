/**
 * Level 1 Experiment 03, Stage 4 (ADR-111): every visualisation answers the three questions.
 *  A. What am I looking at? Named elements and parts, explained in words.
 *  B. What can I interact with? Keyboard and touch reach a point or a part.
 *  C. What changed? A change produces a note derived from the engine's state before and after, and faint marks in
 *     the graph show where things were.
 */
import { expect, test, type Page } from '@playwright/test';

const URL = '/#/level-1/experiment-03';
const set = async (page: Page, control: string, value: string): Promise<void> => {
  const field = page.locator(`[data-control="${control}:exact"]`);
  await field.fill(value);
  await field.press('Enter');
};

test.describe('Part 1: one linear layer', () => {
  test('A: every point is named, the ringed one is worked out in words and numbers', async ({ page }) => {
    await page.goto(URL);
    const before = page.locator('[data-plot="before"] [data-point]');
    await expect(before).toHaveCount(8);
    await expect(before.nth(4)).toHaveAttribute(
      'aria-label',
      'Circle point 5, at (0.70, 0.90). Follow this point.',
    );
    await expect(page.locator('[data-value="p1-pick-hint"]')).toContainText('Click, tap or Tab to a point');
    await expect(page.locator('[data-value="p1-trail-key"]')).toContainText('Dashed grid: the original');
    const calc = page.locator('[data-value="p1-point-calc"]');
    await expect(calc).toHaveCount(2);
    await expect(calc.first()).toHaveText(
      'x′ = (0.70 × 1.00) + (0.90 × 0.80) + 0.00 = 0.70 + 0.72 + 0.00 = 1.42',
    );
    await expect(calc.last()).toHaveText(
      'y′ = (0.70 × 0.00) + (0.90 × 1.00) + 0.00 = 0.00 + 0.90 + 0.00 = 0.90',
    );
  });

  test('B: keyboard and click choose the point to follow, in both graphs', async ({ page }) => {
    await page.goto(URL);
    const point = page.locator('[data-plot="before"] [data-point="0"]');
    await point.focus();
    await page.keyboard.press('Enter');
    await expect(point).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator('[data-plot="after"] [data-point="0"] [data-selected]')).toHaveCount(1);
    await expect(page.locator('[data-value="p1-selected"]')).toContainText('The ringed point (−1.40, −0.80)');
    await page.locator('[data-plot="after"] [data-point="7"]').click();
    await expect(page.locator('[data-value="p1-selected"]')).toContainText('(1.60, 1.20)');
  });

  test('C: a bias change is described from the engine’s points, and the old positions stay visible', async ({
    page,
  }) => {
    await page.goto(URL);
    await expect(page.locator('[data-value="p1-moved"]')).toHaveCount(0);
    await set(page, 'p1:b0', '0.3');
    await expect(page.locator('[data-value="p1-moved"]')).toContainText(
      'Every point moved by the same amount, 0.30 to the right: the whole picture shifted without changing shape. The highlighted point moved from (1.42, 0.90) to (1.72, 0.90).',
    );
    await expect(page.locator('[data-plot="after"] [data-trail]')).toHaveCount(8);
    await set(page, 'p1:w1', '0.5');
    await expect(page.locator('[data-value="p1-moved"]')).toContainText('Every point moved only up or down');
  });
});

test.describe('Part 1 on a touch screen', () => {
  test.use({ hasTouch: true, viewport: { width: 390, height: 844 } });
  test('B: tapping a point follows it', async ({ page }) => {
    await page.goto(URL);
    await page.locator('[data-plot="before"] [data-point="6"]').tap();
    await expect(page.locator('[data-value="p1-selected"]')).toContainText('(0.90, 1.50)');
  });
});

test.describe('Part 2: two linear layers', () => {
  test('A, B: one point is followed through every plot, by keyboard or by click', async ({ page }) => {
    await page.goto(URL);
    const note = page.locator('[data-value="p2-follow"]');
    await expect(note).toContainText('The highlighted point goes (0.70, 0.90) → Layer 1 →');
    const flow = page.locator('.lv-p3-flow');
    await expect(flow.locator('[data-selected]')).toHaveCount(3);
    const third = flow.locator('li').nth(2).locator('[data-point="1"]');
    await third.focus();
    await page.keyboard.press(' ');
    await expect(note).toContainText('The highlighted point goes (−0.90, −1.30)');
    await flow.locator('li').nth(0).locator('[data-point="5"]').click();
    await expect(note).toContainText('goes (1.30, 0.50)');
  });

  test('C: a new Layer 2 changes where the point ends, and the plots show where the points were', async ({
    page,
  }) => {
    await page.goto(URL);
    await page.locator('[data-control="layer2:flip"]').check({ force: true });
    await expect(page.locator('[data-value="p2-follow"]')).toContainText('now ends at');
    await expect(page.locator('[data-value="p2-follow"]')).toContainText('instead of');
    await expect(page.locator('.lv-p3-flow li').nth(2).locator('[data-trail]').first()).toBeAttached();
    await expect(page.locator('.lv-p3-flow li').nth(1).locator('[data-trail]')).toHaveCount(0);
  });
});

test.describe('Part 3: XOR with one straight line', () => {
  test('A, B, C: the legend names the marks; sliders by keyboard; the note names the points that changed side', async ({
    page,
  }) => {
    await page.goto(URL);
    const section = page.locator('section[aria-labelledby="lv-p3h"]');
    await expect(section.locator('.lv-legend, [class*="legend"]').first()).toContainText('decision boundary');
    await expect(section.locator('[data-value="p3-old-key"]')).toContainText('dashed grey line');
    // B: the bias slider by keyboard.
    await page.locator('[data-control="p3:b"]').focus();
    await page.keyboard.press('ArrowLeft');
    await expect(page.locator('[data-control="p3:b:exact"]')).toHaveValue('-0.6');
    // C: lower the bias until (0, 1) and (1, 0) cross to the output-0 side.
    await set(page, 'p3:b', '-1.5');
    const note = page.locator('[data-value="p3-change"]');
    await expect(note).toContainText('(0, 1) is now on the output-0 side (XOR expects 1 ✕)');
    await expect(note).toContainText('(1, 0) is now on the output-0 side (XOR expects 1 ✕)');
    await expect(note).toContainText('Score: 3 → 1 of 4.');
    await expect(section.locator('[data-old-boundary]').first()).toBeAttached();
  });
});

test.describe('Part 4: the hidden layer', () => {
  test('A: each graph’s parts are named and explained, and the part is emphasised in the graph', async ({
    page,
  }) => {
    await page.goto(URL);
    const axes = page.locator('[data-control="p4-hidden-part:axes"]');
    await axes.click();
    const hidden = page.locator('[data-plot="hidden"]');
    await expect(hidden.locator('.lv-explain-strip')).toContainText(
      'Across: hidden neuron 1’s output (hidden 1)',
    );
    await expect(hidden.locator('figure')).toHaveAttribute('data-explaining', 'axes');
    await expect(hidden.locator('figcaption')).toContainText('Across: hidden neuron 1’s output');
    await page.locator('[data-control="p4-input-part:boundary"]').hover();
    await expect(page.locator('[data-plot="input"] .lv-explain-strip')).toContainText('Decision boundary.');
    await expect(page.locator('[data-plot="input"] figure')).toHaveAttribute('data-explaining', 'boundary');
  });

  test('B: keyboard reaches a part and a point; Enter follows the point in both graphs', async ({ page }) => {
    await page.goto(URL);
    const chip = page.locator('[data-control="p4-hidden-part:boundary"]');
    await chip.focus();
    await page.keyboard.press('Enter');
    await expect(chip).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator('[data-plot="hidden"] .lv-explain-strip')).toContainText('z = (hidden 1 × 1)');
    const point = page.locator('[data-plot="hidden"] [data-point]').last();
    await point.focus();
    await page.keyboard.press('Enter');
    await expect(page.locator('[data-value="output-neuron"] h4')).toContainText('for input (1, 1)');
  });

  test('C: a hidden-bias change says which points moved, from where to where, with marks in the graphs', async ({
    page,
  }) => {
    await page.goto(URL);
    await set(page, 'p4:b0', '0.3');
    const note = page.locator('[data-value="p4-change"]:visible');
    await expect(note).toContainText('Hidden bias 1 changed.');
    await expect(note).toContainText('(0, 0) moved from (0, −1) to (0.3, −1)');
    await expect(note).toContainText('(1, 1) moved from (2, 1) to (2.3, 1)');
    await expect(page.locator('[data-plot="hidden"] [data-trail]')).toHaveCount(4);
    // Switching on ReLU next is a new change: measured from the setting just before it.
    await page.locator('[data-control="nonlinear:relu"]').check({ force: true });
    await expect(note).toContainText('The activation changed.');
    await expect(note).toContainText('(0, 0) moved from (0.3, −1) to (0.3, 0)');
  });
});

test.describe('Part 4 on a touch screen', () => {
  test.use({ hasTouch: true, viewport: { width: 390, height: 844 } });
  test('B: tapping a part explains it; tapping a point follows it; the note sits under the hidden graph', async ({
    page,
  }) => {
    await page.goto(URL);
    await page.locator('[data-control="p4-input-part:regions"]').tap();
    await expect(page.locator('[data-plot="input"] .lv-explain-strip')).toContainText('Shaded: inputs');
    await page.locator('[data-plot="input"] [data-point="0,0"]').tap();
    await expect(page.locator('[data-value="output-neuron"] h4')).toContainText('for input (0, 0)');
    await set(page, 'p4:b1', '-0.5');
    const note = page.locator('[data-value="p4-change"]:visible');
    await expect(note).toHaveCount(1);
    const graph = (await page.locator('[data-plot="hidden"]').boundingBox())!;
    expect((await note.boundingBox())!.y).toBeGreaterThan(graph.y + graph.height - 1);
  });
});
