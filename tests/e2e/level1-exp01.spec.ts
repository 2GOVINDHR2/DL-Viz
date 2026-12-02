/**
 * Level 1, Experiment 01 refined (ADR-105), in the built app:
 * the primer's one-input demonstration; the diagram's explanations by hover, click, keyboard and touch; the diagram,
 * stage results, graph and written calculation agreeing with each other after every change; Step and Sigmoid only;
 * the engine badge following the current run; and the guided exploration (hints in order, progress only on the
 * intended interaction, reflection, explanation with the current values).
 */
import { expect, test, type Page } from '@playwright/test';

const URL = '/#/level-1/experiment-01';
const set = async (page: Page, control: string, value: string): Promise<void> => {
  const field = page.locator(`[data-control="${control}:exact"]`);
  await field.fill(value);
  await field.press('Enter');
};
const num = (t: string): number => Number(t.trim().replace('−', '-'));
const card = (page: Page, id: string) => page.locator(`[data-challenge="${id}"]`);
const state = (page: Page, id: string) => card(page, id).locator('.lv-challenge-state');

test('introduction, objectives and the one-input demonstration', async ({ page }) => {
  await page.goto(URL);
  await expect(page.getByRole('heading', { name: 'How does a neuron work?' })).toBeVisible();
  await expect(page.getByText('What you will learn')).toBeVisible();
  await expect(page.getByText('By the end, you should understand')).toBeVisible();
  const product = page.locator('[data-value="primer-product"]');
  await expect(product).toHaveText('1.00 × 0.25 = 0.25');
  await set(page, 'primer:x', '-3.5');
  await set(page, 'primer:w', '1.2');
  await expect(product).toHaveText('−3.50 × 1.20 = −4.20');
  // Every slider on the page spans −5 to 5 in steps of 0.1, and a typed value outside the range is refused.
  const ranges = page.locator('input[type="range"]');
  await expect(ranges).toHaveCount(7);
  for (const r of await ranges.all()) {
    await expect(r).toHaveAttribute('min', '-5');
    await expect(r).toHaveAttribute('max', '5');
    await expect(r).toHaveAttribute('step', '0.1');
  }
  await set(page, 'x1', '7');
  await expect(
    page.getByRole('alert').filter({ hasText: 'Enter a number from −5.00 to 5.00.' }),
  ).toBeVisible();
  await expect(page.locator('[data-value="z"]')).toHaveText('0.70');
});

test.describe('on a device with touch', () => {
  test.use({ hasTouch: true });
  test('the parts of the neuron explain themselves on hover, click, keyboard and touch', async ({ page }) => {
    await page.goto(URL);
    const explain = page.locator('.lv-n1-explain');
    await expect(explain).toContainText('Point at, tap or tab');
    await page.locator('[data-part="bias"] circle').hover();
    await expect(explain).toContainText('Bias (b). An additional value added to the weighted inputs');
    await page.mouse.move(0, 0);
    await expect(explain).toContainText('Point at, tap or tab');
    // A click (or tap) pins the explanation; a second one releases it.
    await page.locator('[data-control="part:combine"]').click();
    await expect(explain).toContainText('Multiplies each input by its corresponding weight');
    await page.mouse.move(0, 0);
    await expect(explain).toContainText('Multiplies each input by its corresponding weight');
    await page.locator('[data-part="output"]').tap();
    await expect(explain).toContainText('The value produced by the neuron after applying');
    // Keyboard: focus shows the part, Escape releases a pinned one.
    await page.locator('[data-part="activation"]').focus();
    await expect(explain).toContainText('Takes the weighted sum as its input');
    await page.keyboard.press('Enter');
    await expect(page.locator('[data-part="activation"]')).toHaveAttribute('aria-pressed', 'true');
    await page.keyboard.press('Escape');
    await expect(page.locator('[data-part="activation"]')).toHaveAttribute('aria-pressed', 'false');
  });
});

test('the diagram, stage results, graph and calculation agree after every change', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('[data-tour="activation-picker"] input')).toHaveCount(2);
  await expect(page.locator('[data-control="activation:relu"]')).toHaveCount(0);
  const z = page.locator('[data-value="z"]');
  const a = page.locator('[data-value="a"]');
  await expect(page.locator('[data-eq="z1"]')).toHaveText('z = (1.00 × 0.80) + (0.50 × −0.40) + 0.10');
  await expect(page.locator('[data-eq="z2"]')).toHaveText('z = 0.80 − 0.20 + 0.10');
  await expect(z).toHaveText('0.70');
  await expect(a).toHaveText('0.668');

  for (const [x1, x2, w1, w2, b] of [
    ['2.5', '-1', '-0.6', '1.3', '0.4'],
    ['-4.2', '3.3', '1.1', '0.7', '-2'],
  ]) {
    await set(page, 'x1', x1);
    await set(page, 'x2', x2);
    await set(page, 'w1', w1);
    await set(page, 'w2', w2);
    await set(page, 'b', b);
    const zs = (+x1 * +w1 + +x2 * +w2 + +b).toFixed(2).replace('-', '−');
    await expect(z).toHaveText(zs);
    await expect(page.locator('[data-eq="z3"]')).toHaveText(`z = ${zs}`);
    await expect(page.locator('.lv-n1-svg')).toContainText(`z = ${zs}`);
    const shown = num(await a.innerText());
    expect(Math.abs(shown - 1 / (1 + Math.exp(-num(zs))))).toBeLessThanOrEqual(0.0006);
    await expect(page.locator('.lv-n1-a-graph svg')).toContainText(`z = ${zs}, a = ${await a.innerText()}`);
  }

  // Switching to Step changes the rule shown, the graph and the output, which is 0 or 1.
  await page.locator('[data-control="activation:step"]').check({ force: true });
  await expect(page.locator('[data-value="activation-equation"]')).toHaveText(
    'f(z) = 1 when z ≥ 0, and f(z) = 0 when z < 0',
  );
  await expect(page.locator('[data-eq="f"]')).toHaveText('f(z) = 1 when z ≥ 0, and f(z) = 0 when z < 0');
  await expect(page.locator('.lv-n1-a-graph svg title')).toHaveText('Step activation function');
  const zNow = num(await z.innerText());
  await expect(a).toHaveText(zNow >= 0 ? '1' : '0');

  // The calculation, collapsed until asked for, writes out both stages with the same values.
  await expect(page.locator('.lv-n1-calc')).toBeHidden();
  await page.getByText('Show the calculation').click();
  const calc = page.locator('.lv-n1-calc');
  await expect(calc).toContainText(`Is z ≥ 0? z = ${await z.innerText()}`);
  await expect(calc).toContainText(`a = ${await a.innerText()}`);
  // On the wide layout (ADR-122) the picker can sit under the sticky header once the calculation has opened.
  await page
    .locator('[data-tour="activation-picker"]')
    .evaluate((el) => el.scrollIntoView({ block: 'center' }));
  await page.locator('[data-control="activation:sigmoid"]').check({ force: true });
  await expect(calc).toContainText(`a = 1 / (1 + e−(${await z.innerText()}))`);
  await expect(calc).toContainText(`a ≈ ${await a.innerText()}`);
});

test('the engine badge belongs to the run on screen', async ({ page }) => {
  await page.goto(URL);
  const badge = page.locator('#experiment .lv-viz-title .lv-badge-engine');
  await expect(badge).toContainText('Live engine calculation');
  await expect(badge).toContainText(/\d+ steps recorded/);
  await page.getByText('Show the calculation').click();
  await page.getByText('See the engine’s record of this calculation').click();
  const record = page.locator('.lv-n1-calc');
  await set(page, 'b', '1.3');
  // The record lists this run's steps: the bias it added is the bias on screen.
  await expect(record).toContainText('1.3');
  await expect(page.locator('[data-value="z"]')).toHaveText('1.90');
});

test('exploration: hints in order, progress only on the intended interaction', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['raise', 'zero', 'flip', 'bias', 'compare'])
    await expect(state(page, id)).toHaveText('Not explored');

  // Hints appear one at a time, in order, and the button goes once all three are shown.
  const hint = card(page, 'raise').locator('[data-control="hint:raise"]');
  await expect(card(page, 'raise').locator('[data-hint]')).toHaveCount(0);
  await hint.click();
  await expect(card(page, 'raise').locator('[data-hint]')).toHaveCount(1);
  await expect(card(page, 'raise').locator('[data-hint="1"]')).toContainText('Hint 1 · Direction');
  await hint.click();
  await expect(card(page, 'raise').locator('[data-hint="2"]')).toContainText('Hint 2 · Concept');
  await hint.click();
  await expect(card(page, 'raise').locator('[data-hint="3"]')).toContainText('Hint 3 · Reasoning');
  await expect(hint).toHaveCount(0);

  // Raise one input: moving x₁ does nothing; lowering x₂ starts it; raising x₂ (w₂ < 0) completes it.
  await set(page, 'x1', '1.5');
  await expect(state(page, 'raise')).toHaveText('Not explored');
  await set(page, 'x2', '0.2');
  await expect(state(page, 'raise')).toHaveText('In progress');
  await expect(card(page, 'raise').locator('[data-reflection]')).toHaveCount(0);
  await set(page, 'x2', '2');
  await expect(state(page, 'raise')).toHaveText('Explored');
  await expect(card(page, 'raise').locator('[data-reflection]')).toContainText(
    'Did increasing the input increase or decrease the weighted sum?',
  );
  await card(page, 'raise').locator('[data-control="explain:raise"]').click();
  await expect(card(page, 'raise').locator('[data-explanation]')).toContainText('2.00 × −0.40 = −0.80');

  // Silence a connection: zeroing a weight starts it; moving that input completes it.
  await set(page, 'w1', '0');
  await expect(state(page, 'zero')).toHaveText('In progress');
  await set(page, 'x2', '1');
  await expect(state(page, 'zero')).toHaveText('In progress');
  await set(page, 'x1', '-3');
  await expect(state(page, 'zero')).toHaveText('Explored');

  // Flip a weight: from w₁ = 0 (its last sign was +) to negative.
  await expect(state(page, 'flip')).toHaveText('In progress');
  await set(page, 'w1', '-0.5');
  await expect(state(page, 'flip')).toHaveText('Explored');

  // Push with the bias: a bias change under Sigmoid does not count; under Step, 0 → 1 completes it.
  await page.locator('[data-control="reset"]').click();
  await set(page, 'b', '0.3');
  await expect(state(page, 'bias')).toHaveText('Not explored');
  await page.locator('[data-control="activation:step"]').check({ force: true });
  await set(page, 'b', '-2');
  await expect(page.locator('[data-value="a"]')).toHaveText('0');
  await expect(state(page, 'bias')).toHaveText('In progress');
  // z went negative: the Step-against-Sigmoid comparison has started.
  await expect(state(page, 'compare')).toHaveText('In progress');
  await set(page, 'b', '-0.7');
  await expect(state(page, 'bias')).toHaveText('In progress');
  await set(page, 'b', '0');
  await expect(page.locator('[data-value="a"]')).toHaveText('1');
  await expect(state(page, 'bias')).toHaveText('Explored');

  // Step against Sigmoid: switching while z is negative completes it.
  await set(page, 'b', '-1');
  await page.locator('[data-control="activation:sigmoid"]').check({ force: true });
  await expect(state(page, 'compare')).toHaveText('Explored');
  await card(page, 'compare').locator('[data-control="explain:compare"]').click();
  await expect(card(page, 'compare').locator('[data-explanation]')).toContainText('Step gives 0');
});
