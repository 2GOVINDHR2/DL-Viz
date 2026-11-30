/**
 * Level 1 Experiment 03, Stage 6 (ADR-113): the learner's label says what the numbers are; "How this was computed"
 * opens by keyboard, mouse or touch and shows the engine's provenance and step count; Experiment 01 keeps its label.
 */
import { expect, test } from '@playwright/test';

test('Experiment 03: the label says what the numbers are, the provenance is one click away', async ({
  page,
}) => {
  await page.goto('/#/level-1/experiment-03');
  const note = page.locator('[data-plot="after"] [data-badge="learner"]');
  await expect(note).toContainText('Calculated from your settings');
  const text = note.locator('.lv-badge-how-text');
  await expect(text).toBeHidden();
  await note.locator('summary').focus();
  await page.keyboard.press('Enter');
  await expect(text).toBeVisible();
  await expect(text).toContainText(
    'computed by the engine (DL-VizLab’s own neural-network code, running in your browser)',
  );
  await expect(text).toContainText(/: \d+ steps recorded\./);
  // No developer phrasing in what is visible on the page, closed disclosures aside.
  await note.locator('summary').click();
  const visible = await page.locator('main').evaluate((m) => (m as HTMLElement).innerText);
  expect(visible).not.toMatch(/Live engine calculation|steps recorded|The engine could not run/);
  await expect(page.getByText('Your layer’s equations:')).toBeVisible();
});

test('Experiment 01 is unchanged: its label still reads “Live engine calculation”', async ({ page }) => {
  await page.goto('/#/level-1/experiment-01');
  await expect(page.locator('.lv-badge-engine').first()).toContainText('Live engine calculation');
  await expect(page.locator('[data-badge="learner"]')).toHaveCount(0);
});
