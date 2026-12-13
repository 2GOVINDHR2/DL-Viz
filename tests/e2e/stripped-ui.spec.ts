/**
 * The stripped learning interface (ADR-115): only Home, the Orientation (Experiment 0), Level 1 Experiment 01 and
 * Page 2.1 (ADR-116) can be reached; the home page and the navigation show no levels; every other page answers "not available", and nothing
 * on the reachable pages links to one.
 */
import { expect, test } from '@playwright/test';
import { REACHABLE } from './stripped';

/** Every learning page of the full application that this version does not reach. */
const HIDDEN = [
  '/#/levels',
  '/#/level-1',
  '/#/level-2',
  '/#/level-3',
  '/#/level-4',
  '/#/level-1/assessment',
  ...['02', '03', '04'].map((n) => `/#/level-1/experiment-${n}`),
  ...['01', '02', '03', '04', '05'].map((n) => `/#/level-2/experiment-${n}`),
  ...['01', '02', '03', '04'].map((n) => `/#/level-3/experiment-${n}`),
  ...['01', '02', '03', '04', '05', '06'].map((n) => `/#/level-4/experiment-${n}`),
];

test('the navigation holds only the logo, Home and the theme selector (ADR-141)', async ({ page }) => {
  await page.goto('/#/');
  const nav = page.getByRole('navigation', { name: 'Main' });
  await expect(nav.getByRole('link')).toHaveText(['Home']);
  await expect(nav.locator('[data-control="theme"] option')).toHaveText(['System', 'Light', 'Dark']);
  await expect(page.locator('.lv-header a')).toHaveText(['DL-VizLab', 'Home']);
  await expect(page.locator('.lv-header')).not.toContainText(
    /Level|Orientation|Experiment|Page 2|Training Lab|Build/,
  );
  await expect(page.locator('main')).not.toContainText(
    /Level [1-4]|learning levels|Training Lab|Page 2\.\d/i,
  );
});

test('the home page shows the four sections in order, each with its entry action (ADR-141)', async ({
  page,
}) => {
  await page.goto('/#/');
  await expect(page.locator('.lv-hp-sec')).toHaveCount(4);
  await expect(page.locator('.lv-hp-label')).toHaveText([
    'Getting started',
    'Understand neural networks',
    'Understand how neural networks learn',
    'Independent experimentation',
  ]);
  const entries: [string, string, RegExp][] = [
    ['start-learning', '#/level-1/orientation', /AI, machine learning and deep learning/],
    ['go-experiment-01', '#/level-1/experiment-01', /Inside a Neuron/],
    ['go-page-2-1', '#/page-2-1/1', /./],
    ['go-page-2-2', '#/page-2-2/1', /./],
    ['go-page-2-3', '#/page-2-3/1', /./],
    ['go-learning', '#/learning/how-networks-learn/stage-1/1', /./],
    ['go-build', '#/learning/build-a-network', /Build and Train Your Own Neural Network/],
  ];
  for (const [control, to] of entries)
    await expect(page.locator(`[data-control="${control}"]`)).toHaveAttribute('href', to);
  await expect(page.locator('.lv-hp-steps .lv-hp-step-title')).toHaveText([
    'Inside a Neuron',
    'From a Neuron to a Network',
    'Understanding Network Architecture',
    'How a Neural Network Makes Predictions',
  ]);
  await expect(page.locator('.lv-hp-steps .lv-hp-step-n')).toHaveText(['1', '2', '3', '4']);
  await expect(page.locator('[data-section="experiment"]')).toContainText(
    'Choose a dataset, construct your own network, train it and explore how it learns to classify different patterns.',
  );
  for (const [control, , h1] of entries) {
    await page.goto('/#/');
    await page.locator(`[data-control="${control}"]`).click();
    await expect(page.locator('main h1:visible').first()).toHaveText(h1);
    await expect(page.locator('[data-page="not-available"]')).toHaveCount(0);
  }
});

test('breadcrumbs and titles use the new names, without page numbers (ADR-141)', async ({ page }) => {
  const names: [string, string][] = [
    ['/#/level-1/orientation', 'Getting Started with Deep Learning'],
    ['/#/level-1/experiment-01', 'Inside a Neuron'],
    ['/#/page-2-1/1', 'From a Neuron to a Network'],
    ['/#/page-2-2/1', 'Understanding Network Architecture'],
    ['/#/page-2-3/1', 'How a Neural Network Makes Predictions'],
    ['/#/learning/how-networks-learn/stage-1/1', 'How Neural Networks Learn · Stage 1'],
    ['/#/learning/build-a-network', 'Build and Train Your Own Neural Network'],
  ];
  for (const [url, name] of names) {
    await page.goto(url);
    await expect(
      page.getByRole('navigation', { name: 'Breadcrumb' }).locator('[aria-current="page"]'),
    ).toHaveText(name);
    await expect(page).toHaveTitle(`${name} · DL-VizLab`);
    await expect(page.locator('body')).not.toContainText(
      /Page 2\.\d|Experiment 0[01]\b|Learning ·|Orientation\b/,
    );
  }
});

test('the shared footer statements are gone (ADR-141)', async ({ page }) => {
  for (const url of ['/#/', '/#/learning/build-a-network', '/#/page-2-1/1']) {
    await page.goto(url);
    await expect(page.locator('main h1:visible').first()).toBeVisible();
    await expect(page.locator('body')).not.toContainText('Everything runs in your browser');
    await expect(page.locator('body')).not.toContainText('comes from a real run of the DL-VizLab engine');
    await expect(page.locator('.lv-footer')).toHaveCount(0);
  }
});

test('the Training Lab is no longer a destination (ADR-141)', async ({ page }) => {
  await page.goto('/#/learning/training-lab');
  await expect(page.locator('[data-page="not-available"]')).toBeVisible();
  await expect(page).toHaveTitle('Not available · DL-VizLab');
});

test('the reachable pages open, and link only to each other', async ({ page }) => {
  for (const url of REACHABLE) {
    await page.goto(url);
    await expect(page.locator('main h1:visible').first()).toBeVisible();
    await expect(page.locator('[data-page="not-available"]')).toHaveCount(0);
    const links = await page.$$eval('a[href^="#/"]', (as) => as.map((a) => a.getAttribute('href')!));
    for (const l of links) expect(REACHABLE, `${url} links to ${l}`).toContain(`/${l}`);
  }
});

test('every other page of the full application answers “not available”, and offers the way back', async ({
  page,
}) => {
  for (const url of HIDDEN) {
    await page.goto(url);
    await expect(page.getByRole('heading', { level: 1 }), url).toHaveText('This page is not available');
    await expect(page).toHaveTitle('Not available · DL-VizLab');
    await expect(page.locator('main a[href="#/level-1/orientation"]')).toBeVisible();
    await expect(page.locator('main a[href="#/level-1/experiment-01"]')).toBeVisible();
  }
  // An address that never existed is still "not found".
  await page.goto('/#/no-such-page');
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Page not found');
});
