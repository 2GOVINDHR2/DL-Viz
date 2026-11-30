/**
 * Level 1 Experiment 03, Stage 5 (ADR-112): screenshots of the new pieces after real interaction —
 * Part 4's walk-through (step 1, mid-movement in step 2, step 3), Part 2's layer links with the overlay on, and
 * Part 1's Shift preset with its one affine sentence.
 * Usage: npx tsx scripts/exp03-stage5-shots.ts   (needs the built app on http://localhost:4173)
 * Writes reports/screenshots/exp03-stage5/<name>-<width>.png.
 */
import { existsSync, mkdirSync } from 'node:fs';
import { chromium } from 'playwright';

const OUT = 'reports/screenshots/exp03-stage5';
const SCREENS: [number, number][] = [
  [1440, 900],
  [390, 844],
];
mkdirSync(OUT, { recursive: true });
const exe = ['/opt/pw-browsers/chromium-1194/chrome-linux/chrome', '/opt/pw-browsers/chromium'].find((p) =>
  existsSync(p),
);
const browser = await chromium.launch({ executablePath: process.env.PW_CHROMIUM ?? exe });
for (const [width, height] of SCREENS) {
  const page = await browser.newPage({
    viewport: { width, height },
    deviceScaleFactor: 1,
    hasTouch: width < 600,
  });
  await page.goto('http://localhost:4173/#/level-1/experiment-03');
  await page.waitForSelector('[data-plot="hidden"] svg');
  await page.addStyleTag({ content: '.lv-header { position: static !important; }' });
  // Part 1: the Shift preset and its affine sentence.
  await page.locator('[data-control="preset:shift"]').check({ force: true });
  await page
    .locator('section[aria-labelledby="lv-p1"]')
    .screenshot({ path: `${OUT}/part1-shift-${width}.png` });
  // Part 2: find the single layer, lay it over plot ③.
  await page.locator('[data-control="combine"]').click();
  await page.locator('[data-control="overlay"]').check();
  await page
    .locator('section[aria-labelledby="lv-p2h"]')
    .screenshot({ path: `${OUT}/part2-overlay-${width}.png` });
  // Part 4: the walk-through.
  const part4 = page.locator('section[aria-labelledby="lv-p4h"]');
  await page.locator('[data-control="walk:1"]').click();
  await part4.screenshot({ path: `${OUT}/part4-step1-${width}.png` });
  await page.locator('[data-control="walk:2"]').click();
  await page.waitForTimeout(width < 600 ? 800 : 420);
  await page.screenshot({ path: `${OUT}/part4-step2-moving-${width}.png` });
  await page.waitForTimeout(1200);
  await page.locator('[data-control="walk:3"]').click();
  await part4.screenshot({ path: `${OUT}/part4-step3-${width}.png` });
  await page.close();
}
await browser.close();
console.log('written to', OUT);
