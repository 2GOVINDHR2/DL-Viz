/**
 * Level 1 Experiment 03, Stage 4 (ADR-111): screenshots of each part after a real interaction, showing the three
 * questions answered: named parts (A), a followed point (B) and the "what changed" note with faint before-marks (C).
 * Usage: npx tsx scripts/exp03-stage4-shots.ts   (needs the built app on http://localhost:4173)
 * Writes reports/screenshots/exp03-stage4/<part>-<width>.png.
 */
import { existsSync, mkdirSync } from 'node:fs';
import { chromium, type Page } from 'playwright';

const OUT = 'reports/screenshots/exp03-stage4';
const SCREENS: [number, number][] = [
  [1440, 900],
  [390, 844],
];
const set = async (page: Page, control: string, value: string) => {
  const f = page.locator(`[data-control="${control}:exact"]`);
  await f.fill(value);
  await f.press('Enter');
};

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
  // Part 1: follow point 8, then shift x′ by 0.3.
  await page.locator('[data-plot="before"] [data-point="7"]').click();
  await set(page, 'p1:b0', '0.3');
  await page.locator('section[aria-labelledby="lv-p1"]').screenshot({ path: `${OUT}/part1-${width}.png` });
  // Part 2: follow point 6, then choose Mirror for Layer 2.
  await page.locator('.lv-p3-flow li').nth(0).locator('[data-point="5"]').click();
  await page.locator('[data-control="layer2:flip"]').check({ force: true });
  await page.locator('section[aria-labelledby="lv-p2h"]').screenshot({ path: `${OUT}/part2-${width}.png` });
  // Part 3: lower the bias until two points change side.
  await set(page, 'p3:b', '-1.5');
  await page.locator('section[aria-labelledby="lv-p3h"]').screenshot({ path: `${OUT}/part3-${width}.png` });
  // Part 4: explain the hidden graph's axes, follow (0, 0), raise hidden bias 1.
  await page.locator('[data-control="p4-hidden-part:axes"]').click();
  await page.locator('[data-plot="input"] [data-point="0,0"]').click();
  await set(page, 'p4:b0', '0.3');
  await page.locator('section[aria-labelledby="lv-p4h"]').screenshot({ path: `${OUT}/part4-${width}.png` });
  await page.close();
}
await browser.close();
console.log('written to', OUT);
