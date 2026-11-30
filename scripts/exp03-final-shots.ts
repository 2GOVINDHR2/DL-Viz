/**
 * Level 1 Experiment 03, Stage 7 (ADR-114): the final look at every part, at the five widths of the brief, in the
 * light and the dark theme; with an automated accessibility audit (axe, WCAG 2.1 AA) and a horizontal-overflow check
 * at each width and theme.
 * Usage: npx tsx scripts/exp03-final-shots.ts   (needs the built app on http://localhost:4173)
 * Writes reports/screenshots/exp03-final/<theme>-<part>-<width>.png and final-checks.json.
 */
import AxeBuilder from '@axe-core/playwright';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright';

const OUT = 'reports/screenshots/exp03-final';
const SCREENS: [number, number][] = [
  [1440, 900],
  [1024, 768],
  [768, 1024],
  [390, 844],
  [320, 568],
];
const PARTS: [string, string][] = [
  ['part1', 'section[aria-labelledby="lv-p1"]'],
  ['part2', 'section[aria-labelledby="lv-p2h"]'],
  ['part3', 'section[aria-labelledby="lv-p3h"]'],
  ['part4', 'section[aria-labelledby="lv-p4h"]'],
];
mkdirSync(OUT, { recursive: true });
const exe = ['/opt/pw-browsers/chromium-1194/chrome-linux/chrome', '/opt/pw-browsers/chromium'].find((p) =>
  existsSync(p),
);
const browser = await chromium.launch({ executablePath: process.env.PW_CHROMIUM ?? exe });
const checks: Record<string, unknown>[] = [];
for (const theme of ['light', 'dark'] as const)
  for (const [width, height] of SCREENS) {
    const context = await browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: 1,
      colorScheme: theme,
    });
    const page = await context.newPage();
    await page.goto('http://localhost:4173/#/level-1/experiment-03');
    await page.waitForSelector('[data-plot="hidden"] svg');
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    const axe = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
      .analyze();
    checks.push({
      theme,
      width,
      height,
      overflow,
      axeViolations: axe.violations.map((v) => `${v.id} (${v.nodes.length})`),
    });
    await page.addStyleTag({ content: '.lv-header { position: static !important; }' });
    for (const [name, sel] of PARTS)
      await page.locator(sel).screenshot({ path: `${OUT}/${theme}-${name}-${width}.png` });
    await context.close();
  }
await browser.close();
writeFileSync(`${OUT}/final-checks.json`, JSON.stringify(checks, null, 2) + '\n');
console.table(
  checks.map((c) => ({ ...c, axeViolations: (c.axeViolations as string[]).join(', ') || 'none' })),
);
