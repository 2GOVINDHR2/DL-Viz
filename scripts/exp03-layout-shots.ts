/**
 * Level 1 Experiment 03, Stage 3 (ADR-110): what a learner actually sees at five screen sizes.
 * For Parts 1, 3 and 4: a screenshot of the whole part; the graph's rendered size; the distance from the graph to
 * each control; and an "interaction" screenshot of the screen itself, taken after a slider was changed with the
 * keyboard while the page is scrolled to put the graph just under the site header.
 * Usage: npx tsx scripts/exp03-layout-shots.ts <label>   (needs the built app on http://localhost:4173)
 * Writes reports/screenshots/exp03-stage3/<label>-<part>-<width>.png, <label>-interact-<part>-<width>.png and
 * <label>-measure.json.
 */
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { chromium, type Page } from 'playwright';

const label = process.argv[2] ?? 'after';
const OUT = 'reports/screenshots/exp03-stage3';
/** Widths from the brief; heights of common devices at those widths. */
const SCREENS: [number, number][] = [
  [1440, 900],
  [1024, 768],
  [768, 1024],
  [390, 844],
  [320, 568],
];
// After Stage 3 the graphs carry data-plot; before it, the selector after '|' finds the same graph.
const PARTS: { id: string; section: string; graph: string; controls: string[]; poke: string }[] = [
  {
    id: 'part1',
    section: 'section[aria-labelledby="lv-p1"]',
    graph: '[data-plot="after"]|section[aria-labelledby="lv-p1"] .lv-viz >> nth=1',
    controls: ['p1:w0', 'p1:w2', 'p1:b0', 'p1:w1', 'p1:w3', 'p1:b1'],
    poke: 'p1:b0',
  },
  {
    id: 'part3',
    section: 'section[aria-labelledby="lv-p3h"]',
    graph: '[data-plot="p3-boundary"]|section[aria-labelledby="lv-p3h"] .lv-viz',
    controls: ['p3:w0', 'p3:w1', 'p3:b'],
    poke: 'p3:b',
  },
  {
    id: 'part4',
    section: 'section[aria-labelledby="lv-p4h"]',
    graph: '[data-plot="hidden"]|section[aria-labelledby="lv-p4h"] .lv-viz >> nth=1',
    controls: ['[data-tour="nonlinear-toggle"]', 'p4:b0', 'p4:b1'],
    poke: 'p4:b0',
  },
];

const pick = async (page: Page, sel: string) => {
  const [now, old] = sel.split('|');
  return (await page.locator(now).count()) ? page.locator(now).first() : page.locator(old!).first();
};

mkdirSync(OUT, { recursive: true });
const exe = ['/opt/pw-browsers/chromium-1194/chrome-linux/chrome', '/opt/pw-browsers/chromium'].find((p) =>
  existsSync(p),
);
const browser = await chromium.launch({ executablePath: process.env.PW_CHROMIUM ?? exe });
const results: Record<string, unknown>[] = [];
for (const [width, height] of SCREENS) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  await page.goto(`${process.env.BASE ?? 'http://localhost:4173'}/#/level-1/experiment-03`);
  await page.waitForSelector('section[aria-labelledby="lv-p4h"] svg');
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  for (const p of PARTS) {
    const section = page.locator(p.section);
    const graph = await pick(page, p.graph);
    await section.scrollIntoViewIfNeeded();
    const g = (await graph.boundingBox())!;
    const svg = (await graph.locator('svg').first().boundingBox())!;
    // The distance between the graph's box and each control's box: 0 when they touch or sit side by side.
    const gaps: (number | null)[] = [];
    for (const id of p.controls) {
      const el = page.locator(id.startsWith('[') ? id : `[data-control="${id}"]`).first();
      const c = (await el.isVisible()) ? await el.boundingBox() : null;
      if (!c) {
        gaps.push(null);
        continue;
      }
      const dy = Math.max(0, c.y - (g.y + g.height), g.y - (c.y + c.height));
      const dx = Math.max(0, c.x - (g.x + g.width), g.x - (c.x + c.width));
      gaps.push(Math.round(Math.hypot(dx, dy)));
    }
    const shown = gaps.filter((x) => x !== null) as number[];
    // Section screenshot with the sticky header unpinned, so it is not stitched into the middle.
    await page.addStyleTag({ content: '.lv-header { position: static !important; }' });
    await section.screenshot({ path: `${OUT}/${label}-${p.id}-${width}.png` });
    await page.addStyleTag({ content: '.lv-header { position: sticky !important; }' });
    // The learner's view: graph just under the header, one slider changed with the keyboard.
    let together: boolean | null = null;
    const slider = page.locator(`[data-control="${p.poke}"]`);
    // The whole control: label, number field and slider.
    const ctl = page.locator(`.lv-control:has([data-control="${p.poke}"])`);
    if (await slider.isVisible()) {
      const header = (await page.locator('.lv-header').boundingBox())!.height;
      // The top of the graph or of the slider, whichever is higher, just under the site header.
      const gTop = await graph.evaluate((e) => e.getBoundingClientRect().top);
      const sTop = await ctl.evaluate((e) => e.getBoundingClientRect().top);
      const top = Math.min(gTop, sTop) + (await page.evaluate(() => window.scrollY));
      await page.evaluate((y) => window.scrollTo(0, y), top - header - 8);
      // If the slider is below the screen, scroll just far enough to bring it up, as a learner would.
      const sb = (await ctl.boundingBox())!;
      if (sb.y + sb.height > height - 8)
        await page.evaluate((dy) => window.scrollBy(0, dy), sb.y + sb.height - height + 8);
      await slider.evaluate((e) => (e as HTMLElement).focus({ preventScroll: true }));
      for (let k = 0; k < 3; k++) await page.keyboard.press('ArrowRight');
      await page.waitForTimeout(150);
      const gv = (await graph.locator('svg').first().boundingBox())!;
      const sv = (await ctl.boundingBox())!;
      // The slider fully on screen, and at least half of the graph.
      const shown = Math.min(gv.y + gv.height, height) - Math.max(gv.y, header);
      together = sv.y >= header - 1 && sv.y + sv.height <= height && shown >= gv.height / 2;
      await page.screenshot({ path: `${OUT}/${label}-interact-${p.id}-${width}.png` });
      for (let k = 0; k < 3; k++) await page.keyboard.press('ArrowLeft');
    }
    results.push({
      width,
      height,
      part: p.id,
      graphPx: `${Math.round(svg.width)}×${Math.round(svg.height)}`,
      controlsVisible: `${shown.length}/${p.controls.length}`,
      nearestGap: shown.length ? Math.min(...shown) : null,
      farthestGap: shown.length ? Math.max(...shown) : null,
      graphAndSliderOnScreen: together,
      overflow,
    });
  }
  await page.close();
}
await browser.close();
writeFileSync(`${OUT}/${label}-measure.json`, JSON.stringify(results, null, 2) + '\n');
console.table(results);
