/**
 * Level 1, Experiment 04 redesign (ADR-108), in the built app: the network explained before its controls; a
 * connection's real starting weight; one real training step; both losses; a real run whose record is read at the
 * individual-calculation level, linked to the network; one weight followed through its update; guided exploration
 * that completes only on the intended result.
 */
import { expect, test, type Page } from '@playwright/test';

const URL = '/#/level-1/experiment-04';
const state = (page: Page, id: string) => page.locator(`[data-challenge="${id}"] .lv-challenge-state`);
const train = async (page: Page): Promise<void> => {
  await page.locator('[data-control="train"]').click();
  await expect(page.locator('[aria-label="Training overview"]')).toBeVisible({ timeout: 60_000 });
};

test('Key Ideas and Part 1: the network, a real prediction, a connection’s weight, one neuron, the parameters', async ({
  page,
}) => {
  await page.goto(URL);
  await expect(page.getByRole('heading', { name: 'Key ideas' })).toBeVisible();
  await expect(page.locator('[data-value="key-prediction"]')).toContainText('0.63');
  await page.locator('[data-control="key:stage:3"]').click();
  await expect(page.locator('[data-value="key-stage"]')).toContainText('the network’s prediction: 0.63');
  await page.locator('[data-control="layer:output"]').click();
  await expect(page.locator('[data-value="layer-explanation"]')).toContainText(
    'Produces the network’s final prediction.',
  );
  await page.locator('[data-edge="2:0:0"]').click();
  await expect(page.locator('[data-value="edge-weight"]')).toContainText('starting weight 0.639');
  await expect(page.locator('[data-value="neuron-calc"]')).toContainText('1 × 0.26 = 0.26');
  await expect(page.locator('[data-value="param-count"]')).toContainText(
    'Hidden layer: 4 neurons × (2 weights + 1 bias) = 12',
  );
  await expect(page.locator('[data-value="param-total"]')).toHaveText('17 parameters');
  await page.getByText('Change the network (optional)').click();
  await page.locator('[data-control="arch:activation:relu"]').check({ force: true });
  await expect(page.locator('[data-value="activation-layers"]')).toContainText('The hidden layers use ReLU');
  await expect(page.locator('[data-value="activation-layers"]')).toContainText('always uses Sigmoid');
});

test('Part 2: one real learning step, and both loss functions', async ({ page }) => {
  await page.goto(URL);
  const body = page.locator('.lv-x4-loopbody');
  await page.locator('[data-control="loop:next"]').click();
  await expect(body).toContainText('0.630');
  await page.locator('[data-control="loop:no"]').click();
  await expect(page.locator('[data-value="loop-answer"]')).toContainText('still far from 1');
  for (let k = 0; k < 4; k++) await page.locator('[data-control="loop:next"]').click();
  await expect(page.locator('[data-value="loop-update"]')).toContainText('0.6388');
  await expect(page.locator('[data-value="loop-update"]')).toContainText('0.7344');
  await page.locator('[data-control="loop:next"]').click();
  await expect(body).toContainText('0.875');
  await page.locator('[data-control="loss:prediction:exact"]').fill('0.1');
  await page.locator('[data-control="loss:prediction:exact"]').press('Enter');
  await expect(page.locator('[data-value="loss-squared"]')).toHaveText('0.810');
  await expect(page.locator('[data-value="loss-ce"]')).toHaveText('2.303');
  await expect(page.locator('[data-value="lr-steps"] tr[data-lr="10"]')).toContainText('worse: overshooting');
  await page.locator('[data-control="batchintro:1"]').check({ force: true });
  await expect(page.locator('[data-value="batch-intro"] .lv-x4-update-mark')).toHaveCount(4);
});

test('Part 4: the default run learns XOR; the record is explained and linked to the network; a weight is followed', async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.goto(URL);
  await train(page);
  await expect(page.locator('[data-value="final-result"]')).toContainText('4 of 4');
  await expect(page.locator('[data-value="final-predictions"] .lv-mark-ok')).toHaveCount(4);
  await page.locator('[data-control="trace:detail:operations"]').check({ force: true });
  await expect(state(page, 'ops')).toHaveText('In progress');
  await page.locator('[data-control="trace:size:operation"]').check({ force: true });
  for (let k = 0; k < 9; k++) await page.locator('[data-control="trace:next"]').click();
  await expect(page.locator('[data-explain-kind="ADD_BIAS"]')).toContainText(
    'adds its bias to its weighted sum',
  );
  await expect(page.locator('[data-value="trace-network-where"]')).toContainText(
    'the biases of hidden layer',
  );
  await expect(state(page, 'ops')).toHaveText('Explored');
  await expect(page.getByText(/Advanced: The recorded instruction #\d+: ADD_BIAS/)).toBeVisible();
  // Follow the default weight (hidden 1 → output) to its first update: after = before + step.
  await page.locator('[data-control="follow:next"]').click();
  const u = page.locator('[data-value="followed-update"]');
  await expect(u).toBeVisible({ timeout: 20_000 });
  const [before, , step, after] = (await u.locator('dd.lv-mono').allInnerTexts()).map((t) =>
    Number(t.replace('−', '-')),
  );
  expect(Math.abs(before + step - after)).toBeLessThan(2e-4);
  await expect(state(page, 'compare')).toHaveText('Explored');
});

test('exploration: a 1-neuron run alone does not complete "Too small a network"; with the recommended run it does', async ({
  page,
}) => {
  test.setTimeout(180_000);
  await page.goto(URL);
  await page.getByText('Change the network (optional)').click();
  await page.locator('[data-control="arch:units:0:1"]').check({ force: true });
  await expect(state(page, 'tiny')).toHaveText('In progress');
  await train(page);
  await expect(state(page, 'tiny')).toHaveText('In progress');
  await page.locator('[data-control="arch:recommended"]').click();
  await page.locator('[data-control="train"]').click();
  await expect(page.getByText('Run 2 recorded.')).toBeVisible({ timeout: 60_000 });
  await expect(state(page, 'tiny')).toHaveText('Explored');
  // Batch size 1: training alone only starts it; opening an epoch completes it.
  await page.locator('[data-control="train:batch:1"]').check({ force: true });
  await page.locator('[data-control="train"]').click();
  await expect(page.getByText('Run 3 recorded.')).toBeVisible({ timeout: 60_000 });
  await expect(state(page, 'batch')).toHaveText('In progress');
  await page.locator('[data-control="trace:epoch"]').nth(2).click();
  await expect(state(page, 'batch')).toHaveText('Explored');
});
