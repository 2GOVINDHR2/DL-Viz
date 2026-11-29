/**
 * Level 1, Experiment 03 refined (ADR-107), in the built app: Part 1's presets, equations and change feedback;
 * squashing the plane; Part 2's equivalent layer; Part 3's expectation; Part 4's linked graphs, output neuron,
 * calculation and activation explanations; guided exploration on meaningful actions.
 */
import { expect, test, type Page } from '@playwright/test';

const URL = '/#/level-1/experiment-03';
const set = async (page: Page, control: string, value: string): Promise<void> => {
  const field = page.locator(`[data-control="${control}:exact"]`);
  await field.fill(value);
  await field.press('Enter');
};
const state = (page: Page, id: string) => page.locator(`[data-challenge="${id}"] .lv-challenge-state`);

test('Part 1: presets explain themselves, the equation is the engine’s, and equal rows squash the plane', async ({
  page,
}) => {
  await page.goto(URL);
  const fb = page.locator('[data-value="p1-feedback"]');
  await page.locator('[data-control="preset:shift"]').check({ force: true });
  await expect(fb).toContainText('0.8 to the right and 0.6 down');
  await expect(page.locator('[data-value="layer-now"]')).toContainText(
    'x′ = (x₁ × 1.00) + (x₂ × 0.00) + 0.80',
  );
  await expect(page.locator('[data-value="layer-now"]')).toContainText(
    'y′ = (x₁ × 0.00) + (x₂ × 1.00) + (−0.60)',
  );
  await expect(page.locator('[data-value="layer-now"]')).toContainText('moves to (1.50, 0.30)');
  await page.getByText('Set the weights and biases yourself').click();
  await set(page, 'p1:b1', '0.2');
  await expect(fb).toContainText('You changed the bias of y′.');
  await expect(state(page, 'flatten')).toHaveText('In progress');
  // Rows (x′: 1, 0) and (y′: 0, 1) → make y′'s row equal to x′'s.
  await set(page, 'p1:w1', '1');
  await expect(fb).toContainText('You changed how strongly x₁ influences y′.');
  await expect(state(page, 'flatten')).toHaveText('In progress');
  await set(page, 'p1:w3', '0');
  await expect(page.locator('[data-value="squashed"]')).toBeVisible();
  await expect(state(page, 'flatten')).toHaveText('Explored');
});

test('Part 2: the equivalent layer matches within numerical precision', async ({ page }) => {
  await page.goto(URL);
  await page.locator('[data-control="layer1:shear"]').check({ force: true });
  await page.locator('[data-control="combine"]').click();
  const eq = page.locator('[data-value="equivalent"]');
  await expect(eq).toContainText('x′ = (x₁ × 1.60) + (x₂ × 1.28) + 0.00');
  await expect(eq).toContainText('y′ = (x₁ × 0.00) + (x₂ × 0.60) + 0.00');
  await expect(page.locator('[data-value="match"]')).toContainText('✓ The results match.');
  await expect(page.locator('[data-value="match"]')).not.toContainText('e-');
  await expect(state(page, 'compose')).toHaveText('Explored');
});

test('Part 3: feedback after a change, and 4 of 4 is said to be impossible', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('[data-value="p3-expected"]')).toContainText('4 of 4 is impossible here');
  await expect(page.locator('[data-value="p3-feedback"]')).toHaveCount(0);
  await set(page, 'p3:b', '-1.2');
  await expect(page.locator('[data-value="p3-feedback"]')).toContainText(
    'one straight line cannot correctly separate all four XOR combinations',
  );
  await expect(page.locator('[data-value="p3-score"]')).toContainText(/[0-3] of 4/);
});

test('Part 4: ReLU, the linked graphs, the output neuron and the calculation', async ({ page }) => {
  await page.goto(URL);
  const exp = page.locator('[data-value="activation-explanation"]');
  await expect(exp).toContainText('The hidden neurons pass their calculated values forward');
  await expect(page.locator('[data-value="p4-score"]')).toHaveText('3 of 4 correct');
  await page.locator('[data-control="nonlinear:relu"]').check({ force: true });
  await expect(exp).toContainText('ReLU changes every negative value to zero');
  await expect(exp).toContainText('Negative value → 0');
  await expect(page.locator('[data-value="p4-score"]')).toHaveText('4 of 4 correct');
  await expect(state(page, 'hidden')).toHaveText('In progress');
  // Pointing at (1, 1) in the input graph highlights it in hidden space too, and the output neuron follows it.
  await page.locator('[data-point="1,1"] circle').first().hover();
  await expect(page.locator('[data-point="2,1"]')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('[data-value="output-inputs"]')).toHaveText('hidden 1 = 2.00, hidden 2 = 1.00');
  await expect(page.locator('[data-value="output-z"]')).toHaveText('−0.50');
  await expect(state(page, 'hidden')).toHaveText('Explored');
  await page.mouse.move(0, 0);
  // (0, 0): its second hidden value is −1 before ReLU and 0 after.
  await page.locator('[data-point="0,0"]').first().click();
  await page.getByText('Show the calculation').last().click();
  const calc = page.locator('[data-calc="0,0"]');
  await expect(calc).toContainText('hidden 2 = ReLU(−1.00) = 0.00');
  await expect(calc).toContainText('(negative → 0)');
  await expect(calc).toContainText('z = (0.00 × 1) + (0.00 × −2) + (−0.50)');
  await expect(calc).toContainText('z = −0.50 is below 0, so the output is 0');
});

test('Part 4: changing a hidden bias under ReLU can break the solution, and the question follows', async ({
  page,
}) => {
  await page.goto(URL);
  await page.locator('[data-control="nonlinear:relu"]').check({ force: true });
  await page.getByText('Change the hidden biases').click();
  await set(page, 'p4:b1', '-0.9');
  await expect(state(page, 'break')).toHaveText('In progress');
  await set(page, 'p4:b1', '0');
  await expect(page.locator('[data-value="p4-score"]')).not.toHaveText('4 of 4 correct');
  await expect(state(page, 'break')).toHaveText('Explored');
  const n = (await page.locator('[data-value="p4-score"]').innerText()).split(' ')[0];
  await expect(page.locator('[data-question="l-live"] legend')).toContainText('hidden biases 0.00 and 0.00');
  await expect(page.locator(`[data-question="l-live"] label`, { hasText: new RegExp(`^${n}$`) })).toHaveCount(
    1,
  );
});

test('Stage 2: near the threshold the calculation shows the digits it needs, and every hidden point stays in view', async ({
  page,
}) => {
  await page.goto(URL);
  await page.locator('[data-control="nonlinear:relu"]').check({ force: true });
  await page.getByText('Change the hidden biases').click();
  await set(page, 'p4:b0', '0.499');
  await expect(page.locator('[data-value="p4-score"]')).toHaveText('4 of 4 correct');
  await page.locator('[data-point="0,0"]').first().click();
  await expect(page.locator('[data-value="output-z"]')).toHaveText('−0.001');
  await expect(page.locator('[data-value="threshold-note"]')).toHaveText(
    'z = −0.001 is slightly below 0 (by 0.001), so the output is 0.',
  );
  await page.getByText('Show the calculation').last().click();
  const calc = page.locator('[data-calc="0,0"]');
  await expect(calc).toContainText('= 0.499 + 0.000 + (−0.500) = −0.001');
  await expect(calc).not.toContainText('e-');
  await expect(page.locator('[data-value="hidden-story"]')).toContainText(
    'ReLU moves (0, 0) from (0.499, −1) to (0.499, 0)',
  );
  // Larger biases: the hidden-space plot grows so that every point stays inside it.
  await set(page, 'p4:b0', '2');
  const svg = page.locator('svg[aria-label^="Hidden space"]');
  const box = (await svg.boundingBox())!;
  for (const g of await svg.locator('[data-point]').all()) {
    const b = (await g.locator('circle, rect').last().boundingBox())!;
    expect(b.x).toBeGreaterThanOrEqual(box.x);
    expect(b.x + b.width).toBeLessThanOrEqual(box.x + box.width);
    expect(b.y).toBeGreaterThanOrEqual(box.y);
    expect(b.y + b.height).toBeLessThanOrEqual(box.y + box.height);
  }
});
