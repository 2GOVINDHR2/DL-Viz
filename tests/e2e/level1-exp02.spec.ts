/**
 * Level 1, Experiment 02 refined (ADR-106), in the built app: z = 0 gives 1; the graph, table and score agree;
 * change-aware feedback; row explanations with the current values; NOT as a single input; the XOR explanation only
 * after five attempts; guided exploration whose progress needs the intended result (not the "one setting" button).
 */
import { expect, test, type Page } from '@playwright/test';

const URL = '/#/level-1/experiment-02';
const set = async (page: Page, control: string, value: string): Promise<void> => {
  const field = page.locator(`[data-control="${control}:exact"]`);
  await field.fill(value);
  await field.press('Enter');
};
const gate = (page: Page, g: string) => page.locator(`[data-control="gate:${g}"]`).check({ force: true });
const state = (page: Page, id: string) => page.locator(`[data-challenge="${id}"] .lv-challenge-state`);

test('z = 0 gives 1, and the table, graph and score agree', async ({ page }) => {
  await page.goto(URL);
  await set(page, 'w1', '1');
  await set(page, 'w2', '1');
  await set(page, 'b', '-1');
  // (0,1) and (1,0) have z = 0 exactly, so they output 1.
  const row = (x: string) => page.locator(`tr[data-row="${x}"] td`);
  await expect(row('0,1').nth(2)).toHaveText('0.00');
  await expect(row('0,1').nth(3)).toHaveText('1');
  await expect(row('0,0').nth(3)).toHaveText('0');
  await expect(page.locator('[data-value="score"]')).toHaveText('2 of 4');
  await expect(page.locator('[data-value="boundary-equation"]')).toHaveText(
    'Boundary: (x₁ × 1.00) + (x₂ × 1.00) + (−1.00) = 0',
  );
  // The graph's points carry the same verdicts as the table.
  await expect(page.locator('[data-point="0,1"] title')).toHaveText(
    'Input (0, 1): perceptron output 1, target 0, wrong',
  );
  await expect(page.locator('[data-point="1,1"] title')).toHaveText(
    'Input (1, 1): perceptron output 1, target 1, correct',
  );
});

test('feedback names the change; a row explains itself with the current values', async ({ page }) => {
  await page.goto(URL);
  const fb = page.locator('[data-value="change-feedback"]');
  await set(page, 'b', '-0.7');
  await expect(fb).toContainText('Changing the bias shifts the decision boundary.');
  await expect(fb).toContainText('(0, 1) now gives 0; (1, 0) now gives 0');
  await set(page, 'w1', '0.9');
  await expect(fb).toContainText('Changing a weight changes how strongly its input influences the decision.');
  await set(page, 'w2', '0.2');
  await expect(fb).toContainText('The contributions of both inputs have changed');
  await page.locator('[data-control="row:1,0"]').click();
  const why = page.locator('[data-explain-row="1,0"]');
  await expect(why).toContainText('z = (1 × 0.90) + (0 × 0.20) + (−0.70)');
  await expect(why).toContainText('z = 0.20');
  await expect(why).toContainText('greater than or equal to 0, so the perceptron outputs 1');
  await expect(why).toContainText('AND expects 0 for (1, 0)');
  // Choosing a point in the graph opens the same row.
  await page.locator('[data-point="1,1"]').click();
  await expect(page.locator('[data-explain-row="1,1"]')).toBeVisible();
  await expect(page.locator('[data-explain-row="1,0"]')).toHaveCount(0);
});

test('NOT has one input, and gate choice keeps the settings', async ({ page }) => {
  await page.goto(URL);
  await set(page, 'b', '-0.3');
  await gate(page, 'NOT');
  await expect(page.locator('[data-value="gate-behaviour"]')).toContainText('NOT reverses its single input');
  await expect(page.locator('[data-value="single-input-note"]')).toBeVisible();
  await expect(page.locator('input[type="range"]')).toHaveCount(2);
  await expect(page.locator('[data-tour="truth-table"] thead th').first()).toHaveText('x');
  await gate(page, 'OR');
  await expect(page.locator('[data-control="b:exact"]')).toHaveValue('-0.3');
  await expect(page.locator('[data-value="gate-behaviour"]')).toHaveText(
    'OR produces 1 when at least one input is 1.',
  );
});

test('XOR: the explanation appears only after five different settings', async ({ page }) => {
  await page.goto(URL);
  await gate(page, 'XOR');
  const explanation = page.locator('[data-value="xor-explanation"]');
  // Opening XOR counts the setting on screen as the first attempt.
  await expect(page.locator('[data-value="xor-panel"]')).toContainText('Settings tried: 1');
  for (const [i, b] of ['-0.5', '-1', '-1.5'].entries()) {
    await set(page, 'b', b);
    await expect(page.locator('[data-value="xor-panel"]')).toContainText(`Settings tried: ${i + 2}`);
    await expect(explanation).toHaveCount(0);
  }
  await set(page, 'b', '0.5');
  await expect(page.locator('[data-value="xor-panel"]')).toContainText('Settings tried: 5');
  await expect(explanation).toContainText(
    'A single perceptron cannot correctly classify all four XOR combinations',
  );
  await expect(page.locator('[data-value="xor-panel"]')).toContainText('not a mistake on your part');
  await expect(state(page, 'xor')).toHaveText('Explored');
});

test('exploration: hints in order; the "one setting" button does not count as building a gate', async ({
  page,
}) => {
  await page.goto(URL);
  const hint = page.locator('[data-control="hint:or"]');
  await hint.click();
  await hint.click();
  await expect(page.locator('[data-challenge="or"] [data-hint]')).toHaveCount(2);
  await expect(page.locator('[data-challenge="or"] [data-hint="2"]')).toContainText('Hint 2 · Concept');
  await gate(page, 'OR');
  await expect(state(page, 'or')).toHaveText('In progress');
  await page.locator('[data-control="solution"]').click();
  await expect(page.getByText('this perceptron is an OR gate')).toBeVisible();
  await expect(state(page, 'or')).toHaveText('In progress');
  await set(page, 'b', '-2');
  await set(page, 'b', '-0.3');
  await expect(state(page, 'or')).toHaveText('Explored');
  await expect(page.locator('[data-reflection="or"]')).toContainText('How did changing the bias affect');

  // Turn the line: a single weight change with the bias fixed, and the boundary in view.
  await gate(page, 'AND');
  await set(page, 'w1', '0.3');
  await expect(state(page, 'rotate')).toHaveText('Explored');

  // Build NOT by hand.
  await gate(page, 'NOT');
  await set(page, 'w1', '-1');
  await set(page, 'b', '0.5');
  await expect(state(page, 'not')).toHaveText('Explored');
  await page.locator('[data-control="explain:not"]').click();
  await expect(page.locator('[data-explanation="not"]')).toContainText('(1): z = −0.50 → 0, NOT expects 0 ✓');
});

test('the live prediction states the rule, the settings and the input, and shows the calculation', async ({
  page,
}) => {
  await page.goto(URL);
  const q = page.locator('[data-question="p-live"]');
  await expect(q.locator('legend')).toContainText('outputs 1 when z ≥ 0 and 0 when z < 0');
  await expect(q.locator('legend')).toContainText('w₁ = 0.50, w₂ = 0.50, b = 0.00');
  await expect(q.locator('legend')).toContainText('x₁ = 1 and x₂ = 0');
  await page.locator('[data-control="check:p-live:1"]').check({ force: true });
  await expect(q.locator('.lv-feedback')).toContainText('z = (1 × 0.50) + (0 × 0.50) + 0.00, so z = 0.50');
});
