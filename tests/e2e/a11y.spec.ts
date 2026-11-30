/**
 * WCAG 2.1 A/AA automated audit (axe-core) of every experiment's main screen,
 * the export panel, and every Study Mode screen. Findings are written to
 * reports/a11y.json; the test fails on any violation.
 */
import AxeBuilder from '@axe-core/playwright';
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { expect, test, type Page } from '@playwright/test';
import { EXPERIMENTS } from '../../src/experiments/registry';
import { LEVEL3_PAGES, LEVEL4_PAGES, openExperiment, trainLevel3, trainLevel4, unlockAll } from './helpers';
import { NOT_REACHABLE, reachable } from './stripped';

const TAGS = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'];
const results: Record<
  string,
  { violations: { id: string; impact: string | null; nodes: number; help: string }[]; passes: number }
> = {};

async function audit(page: Page, name: string): Promise<void> {
  const r = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  results[name] = {
    passes: r.passes.length,
    violations: r.violations.map((v) => ({
      id: v.id,
      impact: v.impact ?? null,
      nodes: v.nodes.length,
      help: v.help,
    })),
  };
  expect(
    r.violations.map(
      (v) =>
        `${v.id}: ${v.help} (${v.nodes
          .map((n) => n.target.join(' '))
          .slice(0, 3)
          .join(' | ')})`,
    ),
    name,
  ).toEqual([]);
}

test.describe('accessibility (WCAG 2.1 AA, automated)', () => {
  test.setTimeout(180_000);
  test.afterAll(() => {
    writeFileSync(
      resolve(import.meta.dirname, '../../reports/a11y.json'),
      JSON.stringify(results, null, 2) + '\n',
    );
  });

  const titles = [
    'A single neuron',
    'Activation functions',
    'Forward propagation',
    'Loss functions',
    'Gradient descent',
    'Back-propagation',
    'XOR needs a hidden layer',
    'A CNN on handwritten digits',
    'Vanishing gradients',
    'Learning-rate pathology',
  ];

  test('every experiment, mid-run, with the export panel open', async ({ page }) => {
    await unlockAll(page);
    await page.goto('/?mode=expert');
    for (const t of titles) {
      await openExperiment(page, t);
      await page.getByRole('button', { name: 'Step ▶' }).click();
      await page.keyboard.press('ArrowRight');
      await audit(page, `experiment: ${t}`);
    }
    await page.locator('details.export summary').click();
    await expect(page.locator('.export-fig').first()).toBeVisible();
    await audit(page, 'export panel');
  });

  test('parameter editor open and the bound inspector with a weight selected (Fix Round 2b)', async ({
    page,
  }) => {
    await unlockAll(page);
    await page.goto('/?mode=expert');
    await openExperiment(page, 'XOR needs a hidden layer');
    await page.locator('[data-control="param:L1.W"]').click();
    await page.getByLabel('Position', { exact: true }).fill('30');
    await page
      .getByRole('button', { name: /Weight from Input unit 2 to Hidden 1 \(tanh\) unit 3/ })
      .press('Enter');
    await expect(page.locator('.inspector [data-instruction]').first()).toBeVisible();
    await audit(page, 'parameter editor and inspector');
    await page.getByRole('button', { name: /^Hidden 1 \(tanh\), unit 2/ }).press('Enter');
    await expect(page.locator('.inspector')).toHaveAttribute('data-element', 'L1.unit[2]');
    await audit(page, 'inspector, a neuron selected');
  });

  test('typed parameter fields showing a refusal, both themes (Fix Round 3)', async ({ page }) => {
    await unlockAll(page);
    for (const scheme of ['light', 'dark'] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto('/?mode=expert');
      await openExperiment(page, 'XOR needs a hidden layer');
      // A Try-it field, a structure-editor field and a starting-value cell, each holding a refused entry.
      await page.locator('[data-control="tryit:0"]').fill('0');
      await page.locator('[data-control="tryit:0"]').press('Enter');
      await page.locator('[data-control="arch:epochs"]').fill('many');
      await page.locator('[data-control="arch:epochs"]').press('Enter');
      await page.locator('[data-control="param:L1.W"]').click();
      await page.locator('[data-control="param-value"]').first().fill('abc');
      await page.locator('[data-control="param-value"]').first().press('Enter');
      await expect(page.getByRole('alert')).toHaveCount(3);
      await audit(page, `parameter fields refusing entries (${scheme})`);
    }
  });

  test('every novice screen (Fix Round 2): first view, after a prediction and a step, every "going deeper" open, both themes', async ({
    page,
  }) => {
    await unlockAll(page);
    for (const scheme of ['light', 'dark'] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto('/#/workbench');
      for (const t of titles) {
        await page.getByRole('button', { name: new RegExp(`^\\S+\\. ${t}`) }).click();
        // This experiment's own purpose-built screen (not the previous one's), at the start of its run. Every
        // experiment has one, so a missing screen is a failure, not a fallback to the workbench.
        const id = EXPERIMENTS.find((e) => e.title === t)!.id;
        const screen = page.locator(`article.novice[data-screen="${id}"]`);
        await expect(screen).toBeVisible({ timeout: 90_000 });
        await expect(screen).toHaveAttribute('data-cursor', '-1');
        await expect(page.getByRole('button', { name: /^Next: / })).toBeEnabled({ timeout: 60_000 });
        await audit(page, `novice (${scheme}): ${t}`);
        const option = page.locator('.predict-options button').first();
        if (await option.count()) await option.click();
        await page.getByRole('button', { name: /^Next: / }).click();
        // Next moved the run forward: the screen is no longer at its start.
        await expect(screen).not.toHaveAttribute('data-cursor', '-1');
        const closed = page.locator('.deeper-buttons button[aria-expanded="false"]');
        while (await closed.count()) await closed.first().click();
        await audit(page, `novice (${scheme}), predicted, stepped, deeper open: ${t}`);
      }
    }
  });

  test('experiment 1, Fix Round 4 states, both themes: after learning with a solution, and the expert trace view filtered', async ({
    page,
  }) => {
    await unlockAll(page);
    for (const scheme of ['light', 'dark'] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto('/#/workbench');
      await expect(page.getByRole('button', { name: /^Next: / })).toBeEnabled({ timeout: 60_000 });
      await audit(page, `novice (${scheme}): experiment 1, worked example`);
      await page.locator('[data-control="worked:dismiss"]').click();
      await page
        .locator('fieldset.predict')
        .filter({ hasText: 'Prediction about learning' })
        .getByRole('button')
        .first()
        .click();
      await page.locator('table.outputs [data-control="row:pin"]').nth(3).click();
      await page.getByRole('button', { name: 'Let it learn' }).click();
      await expect(page.locator('section.before-after')).toHaveCount(1);
      await page.locator('[data-control="solution"]').click();
      await expect(
        page.locator('section.before-after').filter({ hasText: 'A working solution' }),
      ).toBeVisible({
        timeout: 30_000,
      });
      const closed = page.locator('.deeper-buttons button[aria-expanded="false"]');
      while (await closed.count()) await closed.first().click();
      await audit(page, `novice (${scheme}): experiment 1, learned, solution, attempts, deeper open`);
      await page.goto('/?mode=expert');
      await expect(page.locator('.position[data-cursor="-1"]')).toBeVisible({ timeout: 60_000 });
      await page.getByLabel('Position', { exact: true }).fill('150');
      await page.locator('[data-control="trace:phase"]').selectOption('backward');
      await expect(page.locator('[data-control="trace:clear"]')).toBeVisible();
      await audit(page, `experiment 1 expert, trace view filtered, landmarks (${scheme})`);
    }
  });

  test('every Level 1 page, both themes: as opened with every disclosure open, the guided tour, Experiment 04 trained at every level of detail', async ({
    page,
  }) => {
    const pages = [
      '/#/',
      '/#/levels',
      '/#/level-1',
      '/#/level-1/orientation',
      '/#/level-1/experiment-01',
      '/#/level-1/experiment-02',
      '/#/level-1/experiment-03',
      '/#/level-1/experiment-04',
      '/#/level-1/assessment',
      '/#/level-2',
      '/#/level-2/experiment-01',
      '/#/level-2/experiment-02',
      '/#/level-2/experiment-03',
      '/#/level-2/experiment-04',
      '/#/level-2/experiment-05',
    ].filter(reachable);
    for (const scheme of ['light', 'dark'] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      for (const url of pages) {
        await page.goto(url);
        await expect(page.locator('main h1').first()).toBeVisible();
        await page.evaluate(() =>
          document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')),
        );
        await audit(page, `Level 1 ${url} (${scheme})`);
      }
      await page.goto('/#/level-1/experiment-01');
      await page.locator('[data-control="tour:start"]').click();
      await page.locator('[data-control="check:n-stages:1"]').check();
      await audit(page, `Level 1 experiment 01: tour open, a wrong answer's feedback (${scheme})`);
      if (!reachable('/#/level-1/experiment-02')) continue; // The rest needs pages the stripped UI hides (ADR-115).
      await page.goto('/#/level-1/experiment-02');
      await page.locator('[data-control="gate:XOR"]').check({ force: true });
      await audit(page, `Level 1 experiment 02: XOR (${scheme})`);
      await page.goto('/#/level-2/experiment-03');
      await page.locator('[data-control="e:train"]').click();
      await expect(page.getByText('The first update, read from the record')).toBeVisible({ timeout: 60_000 });
      await page.locator('[data-control="e:reveal-all"]').click();
      await page.locator('[data-control="trace:detail:operations"]').check({ force: true });
      for (let k = 0; k < 4; k++) await page.locator('[data-control="trace:next"]').click();
      await page.evaluate(() =>
        document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')),
      );
      await audit(
        page,
        `Level 2 experiment 03 trained, every stage shown, explorer at operations (${scheme})`,
      );
      await page.goto('/#/level-2/experiment-04');
      await page.locator('[data-control="c:train"]').click();
      await expect(page.locator('.lv-where').first()).toContainText('example 1 of 4', { timeout: 60_000 });
      await page.locator('[data-control="c:to-backward-end"]').click();
      await page.locator('[data-control="c:param"]').selectOption('0');
      await page.locator('[data-control="c:apply"]').click();
      await page.evaluate(() =>
        document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')),
      );
      await audit(page, `Level 2 experiment 04 trained, example 1 backward and update (${scheme})`);
      await page.goto('/#/level-2/experiment-05');
      await page.locator('[data-control="b:end"]').click();
      await page.locator('label:has([data-control="a:expr:sigmoid"])').click();
      await page.locator('label:has([data-control="c:h:1"])').click();
      await page.locator('label:has([data-control="f:example:2"])').click();
      await page.locator('[data-record-node]').first().click();
      await expect(page.locator('[data-list="used-by"]')).toBeVisible();
      await page.locator('[data-control="g:train"]').click();
      await expect(page.locator('[data-update="1-1"]')).toBeVisible({ timeout: 60_000 });
      await page.locator('[data-control="g:show:gradients"]').click();
      await page.evaluate(() =>
        document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')),
      );
      await audit(
        page,
        `Level 2 experiment 05: reverse pass done, sigmoid with h = 1, a recorded step chosen, final challenge trained (${scheme})`,
      );
      await page.goto('/#/level-1/experiment-04');
      await page.locator('[data-control="train"]').click();
      await expect(page.getByText('The record of run 1')).toBeVisible({ timeout: 60_000 });
      for (const d of ['stages', 'layers', 'operations']) {
        await page.locator(`[data-control="trace:detail:${d}"]`).check({ force: true });
        for (let k = 0; k < 3; k++) await page.locator('[data-control="trace:next"]').click();
        await page.evaluate(() =>
          document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')),
        );
        await page.waitForTimeout(200);
        await audit(page, `Level 1 experiment 04 trained, ${d} (${scheme})`);
      }
    }
  });

  test('every Level 3 page, both themes: as opened with every disclosure open, the guided tour, and each experiment trained', async ({
    page,
  }) => {
    test.setTimeout(600_000);
    test.skip(!LEVEL3_PAGES.some(reachable), `Level 3: ${NOT_REACHABLE}`);
    for (const scheme of ['light', 'dark'] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      for (const url of LEVEL3_PAGES) {
        await page.goto(url);
        await expect(page.locator('main h1').first()).toBeVisible();
        await page.evaluate(() =>
          document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')),
        );
        await audit(page, `Level 3 ${url} (${scheme})`);
        const n = url.match(/experiment-0(\d)/)?.[1];
        if (!n) continue;
        if (n === '1') {
          await page.locator('[data-control="tour:start"]').click();
          await audit(page, `Level 3 experiment 01: tour open (${scheme})`);
          await page.getByRole('button', { name: 'Skip tour' }).click();
        }
        await trainLevel3(page, Number(n));
        await page.evaluate(() =>
          document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')),
        );
        await audit(page, `Level 3 experiment 0${n} trained (${scheme})`);
      }
    }
  });

  test('every Level 4 page, both themes: as opened with every disclosure open, the guided tour, and each experiment explored or trained', async ({
    page,
  }) => {
    test.setTimeout(900_000);
    test.skip(!LEVEL4_PAGES.some(reachable), `Level 4: ${NOT_REACHABLE}`);
    for (const scheme of ['light', 'dark'] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      for (const url of LEVEL4_PAGES) {
        await page.goto(url);
        await expect(page.locator('main h1').first()).toBeVisible();
        await page.evaluate(() =>
          document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')),
        );
        await audit(page, `Level 4 ${url} (${scheme})`);
        const n = url.match(/experiment-0(\d)/)?.[1];
        if (!n) continue;
        if (n === '1') {
          await page.locator('[data-control="tour:start"]').click();
          await audit(page, `Level 4 experiment 01: tour open (${scheme})`);
          await page.getByRole('button', { name: 'Skip tour' }).click();
        }
        await trainLevel4(page, Number(n));
        await page.evaluate(() =>
          document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')),
        );
        await audit(page, `Level 4 experiment 0${n} explored or trained (${scheme})`);
      }
    }
  });

  test('every Study Mode screen', async ({ page }) => {
    page.on('dialog', (d) => void d.accept());
    await page.goto('/#study');
    await audit(page, 'study: researcher');
    await page
      .getByLabel(/Load the ethics-approved consent file/)
      .setInputFiles(resolve(import.meta.dirname, 'fixtures/consent-filled.json'));
    await page.locator('#limit-intervention').fill('0.05');
    await page.getByLabel('Condition for the next participant').selectOption('C2');
    await page.getByRole('button', { name: 'Start a participant session' }).click();
    await audit(page, 'study: consent');
    for (const box of await page.getByRole('checkbox').all()) await box.check();
    await page.getByRole('button', { name: /I agree to all/ }).click();
    await audit(page, 'study: demographics');
    for (const n of ['year_of_study', 'prior_ml_course', 'programming_years', 'familiarity'])
      await page.locator(`input[name="${n}"]`).first().check();
    await page.getByRole('button', { name: 'Continue' }).click();
    await audit(page, 'study: test item');
    for (let k = 0; k < 20; k++) await page.getByRole('button', { name: 'Skip this question' }).click();
    await audit(page, 'study: intervention C2');
    await expect(page.getByText('Question 1 of 24.')).toBeVisible({ timeout: 20_000 });
    for (let k = 0; k < 24; k++) await page.getByRole('button', { name: 'Skip this question' }).click();
    await audit(page, 'study: questionnaires');
    for (let k = 0; k < 10; k++) await page.locator(`input[name="sus-${k}"]`).nth(2).check();
    // A rating left at the starting value still counts once the participant has touched the slider (keys here).
    for (const s of ['mental', 'physical', 'temporal', 'performance', 'effort', 'frustration']) {
      await page.locator(`#tlx-${s}`).focus();
      await page.keyboard.press('Home');
      await page.keyboard.press('End');
    }
    await page.getByRole('button', { name: 'Continue' }).click();
    await audit(page, 'study: feedback');
    await page.getByRole('button', { name: 'Finish' }).click();
    await audit(page, 'study: debrief');
  });
});
