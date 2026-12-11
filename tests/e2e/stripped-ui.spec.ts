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

test('the navigation offers Home, Orientation, Experiment 01 and Page 2.1, and no levels', async ({
  page,
}) => {
  await page.goto('/#/');
  const nav = page.getByRole('navigation', { name: 'Main' });
  await expect(nav.getByRole('link')).toHaveText([
    'Home',
    'Orientation',
    'Experiment 01',
    'Page 2.1',
    'Page 2.2',
    'Page 2.3',
    'Learning',
    'Training Lab',
    'Build a Network',
  ]);
  await expect(nav).not.toContainText(/Level|Learning levels/);
  await expect(page.locator('main')).not.toContainText(/Level [1-4]|learning levels/i);
  await expect(page.locator('[data-control="start-learning"]')).toHaveAttribute(
    'href',
    '#/level-1/orientation',
  );
  await expect(page.locator('[data-control="go-experiment-01"]')).toHaveAttribute(
    'href',
    '#/level-1/experiment-01',
  );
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
