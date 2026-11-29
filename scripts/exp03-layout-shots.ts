/**
 * Level 1 Experiment 03, Stage 3 (ADR-110): screenshots of Parts 1, 3 and 4 at five widths, and the measured
 * vertical gap between each part's main graph and its first control.
 * Usage: npx tsx scripts/exp03-layout-shots.ts <label>   (needs the built app on http://localhost:4173)
 * Writes reports/screenshots/exp03-stage3/<label>-<part>-<width>.png and <label>-measure.json.
 */
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright';

const label = process.argv[2] ?? 'after';
const OUT = 'reports/screenshots/exp03-stage3';
const WIDTHS = [1440, 1024, 768, 390, 320];
// Graph and controls per part. After Stage 3 the graphs carry data-plot; before it, the selectors after the
// comma find the same graphs and the collapsed sections that hid the controls.
const PARTS: { id: string; section: string; graph: string; controls: string[] }[] = [
  {
    id: 'part1',
    section: 'section[aria-labelledby="lv-p1"]',
    graph: '[data-plot="after"]|section[aria-labelledby="lv-p1"] .lv-viz >> nth=1',
    controls: ['p1:w0', 'p1:w2', 'p1:b0', 'p1:w1', 'p1:w3', 'p1:b1'],
  },
  {
    id: 'part3',
    section: 'section[aria-labelledby="lv-p3h"]',
    graph: 'section[aria-labelledby="lv-p3h"] .lv-viz',
    controls: ['p3:w0', 'p3:w1', 'p3:b'],
  },
  {
    id: 'part4',
    section: 'section[aria-labelledby="lv-p4h"]',
    graph: '[data-plot="hidden"]|section[aria-labelledby="lv-p4h"] .lv-viz >> nth=1',
    controls: ['[data-tour="nonlinear-toggle"]', 'p4:b0', 'p4:b1'],
  },
];

mkdirSync(OUT, { recursive: true });
const exe = ['/opt/pw-browsers/chromium-1194/chrome-linux/chrome', '/opt/pw-browsers/chromium'].find((p) =>
  existsSync(p),
);
const browser = await chromium.launch({ executablePath: process.env.PW_CHROMIUM ?? exe });
const results: Record<string, unknown>[] = [];
for (const width of WIDTHS) {
  const page = await browser.newPage({ viewport: { width, height: 900 }, deviceScaleFactor: 1 });
  await page.goto('http://localhost:4173/#/level-1/experiment-03');
  await page.waitForSelector('section[aria-labelledby="lv-p4h"] svg');
  // The sticky site header would be stitched into the middle of tall section screenshots.
  await page.addStyleTag({ content: '.lv-header { position: static !important; }' });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  for (const p of PARTS) {
    const section = page.locator(p.section);
    const [now, old] = p.graph.split('|');
    const graph = (await page.locator(now).count()) ? page.locator(now).first() : page.locator(old).first();
    await section.scrollIntoViewIfNeeded();
    const g = await graph.boundingBox();
    // The distance between the graph's box and each control's box: 0 when they touch or sit side by side.
    const gaps: (number | null)[] = [];
    for (const id of p.controls) {
      const el = page.locator(id.startsWith('[') ? id : `[data-control="${id}"]`).first();
      const c = (await el.isVisible()) ? await el.boundingBox() : null;
      if (!g || !c) {
        gaps.push(null);
        continue;
      }
      const dy = Math.max(0, c.y - (g.y + g.height), g.y - (c.y + c.height));
      const dx = Math.max(0, c.x - (g.x + g.width), g.x - (c.x + c.width));
      gaps.push(Math.round(Math.hypot(dx, dy)));
    }
    const shown = gaps.filter((x) => x !== null) as number[];
    results.push({
      width,
      part: p.id,
      controlsVisible: `${shown.length}/${p.controls.length}`,
      maxGap: shown.length ? Math.max(...shown) : null,
      overflow,
    });
    await section.screenshot({ path: `${OUT}/${label}-${p.id}-${width}.png` });
  }
  await page.close();
}
await browser.close();
writeFileSync(`${OUT}/${label}-measure.json`, JSON.stringify(results, null, 2) + '\n');
console.table(results);
