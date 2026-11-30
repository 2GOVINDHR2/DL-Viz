/**
 * The capability inventory (Fix Round 5, Part 0; ADR-068).
 *
 * Every screen (experiment × mode), in two states (as opened, and part-way through the run), with every
 * disclosure open, is read for what a learner can see and do:
 *  - **panel:** each labelled region (`section[aria-label]`);
 *  - **control:** each declared control, by its `data-control` id and accessible name;
 *  - **disclosure:** each `<details>` summary and each "Going deeper" item;
 *  - **information:** each heading, figure caption, table caption and legend.
 * Numbers are replaced by "#" so a capability is the same capability whatever values the run holds.
 *
 * With CAPTURE=1 the result is written as the baseline: reports/capability-inventory.json and
 * docs/CAPABILITY-INVENTORY.md. With CAPTURE=append only screens new to the baseline are added (ADR-086). Without it, the test fails if any baseline capability is missing, unless it is
 * listed in reports/capability-removed.json with the ADR that removed it. A feature that disappears silently
 * therefore fails a test (Part 0.4).
 */
import { expect, test, type Page } from '@playwright/test';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { EXPERIMENTS } from '../../src/experiments/registry';
import { LEVEL3_PAGES, LEVEL4_PAGES, trainLevel3, trainLevel4, unlockAll } from './helpers';
import { reachable } from './stripped';

type Kind = 'panel' | 'control' | 'disclosure' | 'information';
export interface Capability {
  screen: string;
  kind: Kind;
  text: string;
}

const ROOT = resolve(import.meta.dirname, '../..');
const BASELINE = resolve(ROOT, 'reports/capability-inventory.json');
const REMOVED = resolve(ROOT, 'reports/capability-removed.json');

async function openAll(page: Page): Promise<void> {
  const closed = page.locator('.deeper-buttons button[aria-expanded="false"]');
  for (let k = 0; k < 12 && (await closed.count()); k++) await closed.first().click();
  await page.evaluate(() => document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')));
  await page.waitForTimeout(300);
}

async function read(page: Page): Promise<{ kind: Kind; text: string }[]> {
  return page.evaluate(() => {
    const norm = (s: string | null | undefined): string =>
      (s ?? '')
        .replace(/[−-]?\d[\d,]*(\.\d+)?(×10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?(e[-+]?\d+)?/g, '#')
        .replace(/\s+/g, ' ')
        .trim()
        .slice(0, 120);
    const out: { kind: 'panel' | 'control' | 'disclosure' | 'information'; text: string }[] = [];
    const main = document.querySelector('main') ?? document.body;
    for (const s of main.querySelectorAll('section[aria-label]'))
      out.push({ kind: 'panel', text: norm(s.getAttribute('aria-label')) });
    for (const e of main.querySelectorAll('[data-control]')) {
      const id = e.getAttribute('data-control')!;
      const el = e as HTMLElement;
      const label =
        e.getAttribute('aria-label') ??
        (el.id ? document.querySelector(`label[for="${el.id}"]`)?.textContent : null) ??
        e.closest('label')?.textContent ??
        e.textContent;
      const kind = (e.getAttribute('type') ?? e.tagName).toLowerCase();
      out.push({ kind: 'control', text: `${id} (${kind}): ${norm(label)}` });
    }
    for (const s of main.querySelectorAll('details > summary'))
      out.push({ kind: 'disclosure', text: norm(s.textContent) });
    for (const b of main.querySelectorAll('.deeper-buttons button'))
      out.push({ kind: 'disclosure', text: `going deeper: ${norm(b.textContent).replace(/^[▸▾⧉] ?/, '')}` });
    for (const h of main.querySelectorAll('h2, h3, h4, figcaption, caption, .legend, legend'))
      out.push({ kind: 'information', text: `${h.tagName.toLowerCase()}: ${norm(h.textContent)}` });
    return out;
  });
}

async function screen(
  page: Page,
  mode: 'novice' | 'expert',
  id: string,
  number: string,
): Promise<Capability[]> {
  await page.getByRole('button', { name: new RegExp(`^${number}\\. `) }).click();
  await expect(
    page.locator(`.position[data-cursor="-1"], article.novice[data-screen="${id}"]`).first(),
  ).toBeVisible({ timeout: 120_000 });
  await page.waitForTimeout(600);
  const name = `${id} (${mode})`;
  const caps: Capability[] = [];
  await openAll(page);
  for (const c of await read(page)) caps.push({ screen: name, ...c });
  // Part-way through the run: the workbench's position slider, or the guided screen's Next button.
  const scrub = page.getByLabel('Position', { exact: true });
  if (await scrub.count()) {
    const max = Number(await scrub.getAttribute('max'));
    await scrub.fill(String(Math.floor(max / 2)));
  } else {
    const next = page.getByRole('button', { name: /^Next: / });
    for (let k = 0; k < 4 && (await next.count()) && (await next.isEnabled()); k++) await next.click();
  }
  await page.waitForTimeout(500);
  await openAll(page);
  for (const c of await read(page)) caps.push({ screen: name, ...c });
  return caps;
}

const key = (c: Capability): string => `${c.screen}|${c.kind}|${c.text}`;

/** The Level 1 learning interface (ADR-080): every page as opened, and Experiment 04 after a real run. */
const LEVEL1_PAGES: [string, string][] = [
  ['learn: home', '/#/'],
  ['learn: levels', '/#/levels'],
  ['learn: level 1', '/#/level-1'],
  ['learn: orientation', '/#/level-1/orientation'],
  ['learn: experiment 01', '/#/level-1/experiment-01'],
  ['learn: experiment 02', '/#/level-1/experiment-02'],
  ['learn: experiment 03', '/#/level-1/experiment-03'],
  ['learn: experiment 04', '/#/level-1/experiment-04'],
  ['learn: assessment', '/#/level-1/assessment'],
];

async function level1(page: Page): Promise<Capability[]> {
  const caps: Capability[] = [];
  for (const [name, url] of LEVEL1_PAGES.filter(([, u]) => reachable(u))) {
    await page.goto(url);
    await expect(page.locator('main h1').first()).toBeVisible();
    await openAll(page);
    for (const c of await read(page)) caps.push({ screen: name, ...c });
    if (name === 'learn: experiment 04') {
      await page.locator('[data-control="train"]').click();
      await expect(page.getByText('The record of run 1')).toBeVisible({ timeout: 60_000 });
      for (const d of ['stages', 'layers', 'operations']) {
        await page.locator(`[data-control="trace:detail:${d}"]`).check({ force: true });
        for (let k = 0; k < 3; k++) await page.locator('[data-control="trace:next"]').click();
        await page.waitForTimeout(300);
        await openAll(page);
        for (const c of await read(page)) caps.push({ screen: `${name} (trained)`, ...c });
      }
    }
  }
  return caps;
}

/** Level 2 (ADR-095): every page as opened, and Experiments 03, 04 and 05 after real runs. */
const LEVEL2_PAGES: [string, string][] = [
  ['learn: level 2', '/#/level-2'],
  ['learn: L2 experiment 01', '/#/level-2/experiment-01'],
  ['learn: L2 experiment 02', '/#/level-2/experiment-02'],
  ['learn: L2 experiment 03', '/#/level-2/experiment-03'],
  ['learn: L2 experiment 04', '/#/level-2/experiment-04'],
  ['learn: L2 experiment 05', '/#/level-2/experiment-05'],
];

async function level2(page: Page): Promise<Capability[]> {
  const caps: Capability[] = [];
  const take = async (name: string): Promise<void> => {
    await openAll(page);
    for (const c of await read(page)) caps.push({ screen: name, ...c });
  };
  for (const [name, url] of LEVEL2_PAGES.filter(([, u]) => reachable(u))) {
    await page.goto(url);
    await expect(page.locator('main h1').first()).toBeVisible();
    await take(name);
    if (name === 'learn: L2 experiment 03') {
      await page.locator('[data-control="e:train"]').click();
      await expect(page.getByText('The first update, read from the record')).toBeVisible({ timeout: 60_000 });
      await take(`${name} (trained)`);
    } else if (name === 'learn: L2 experiment 04') {
      await page.locator('[data-control="c:train"]').click();
      await expect(page.locator('.lv-where').first()).toContainText('example 1 of 4', { timeout: 60_000 });
      await page.locator('[data-control="c:to-backward-end"]').click();
      await page.locator('[data-control="c:apply"]').click();
      await expect(page.locator('[data-note="after-update"]')).toBeVisible();
      await take(`${name} (trained)`);
    } else if (name === 'learn: L2 experiment 05') {
      await page.locator('[data-control="b:end"]').click();
      await page.locator('[data-record-node]').first().click();
      await page.locator('[data-control="g:train"]').click();
      await expect(page.locator('[data-update="1-1"]')).toBeVisible({ timeout: 60_000 });
      await page.locator('[data-control="g:show:update"]').click();
      await take(`${name} (trained)`);
    }
  }
  return caps;
}

/** Level 3 (ADR-099): every page as opened, and each experiment after its comparison and a recorded run. */
async function level3(page: Page): Promise<Capability[]> {
  const caps: Capability[] = [];
  const take = async (name: string): Promise<void> => {
    await openAll(page);
    for (const c of await read(page)) caps.push({ screen: name, ...c });
  };
  for (const url of LEVEL3_PAGES.filter(reachable)) {
    const n = url.match(/experiment-0(\d)/)?.[1];
    const name = n ? `learn: L3 experiment 0${n}` : 'learn: level 3';
    await page.goto(url);
    await expect(page.locator('main h1').first()).toBeVisible();
    await take(name);
    if (!n) continue;
    await trainLevel3(page, Number(n));
    await take(`${name} (trained)`);
  }
  return caps;
}

/** Level 4 (ADR-101–103): every page as opened, and each experiment explored or trained. */
async function level4(page: Page): Promise<Capability[]> {
  const caps: Capability[] = [];
  const take = async (name: string): Promise<void> => {
    await openAll(page);
    for (const c of await read(page)) caps.push({ screen: name, ...c });
  };
  for (const url of LEVEL4_PAGES.filter(reachable)) {
    const n = url.match(/experiment-0(\d)/)?.[1];
    const name = n ? `learn: L4 experiment 0${n}` : 'learn: level 4';
    await page.goto(url);
    await expect(page.locator('main h1').first()).toBeVisible();
    await take(name);
    if (!n) continue;
    await trainLevel4(page, Number(n));
    await take(`${name} (trained)`);
  }
  return caps;
}

test('capability inventory: nothing in the baseline disappears without an ADR', async ({ page }) => {
  test.setTimeout(900_000);
  await page.setViewportSize({ width: 1280, height: 720 });
  await unlockAll(page);
  const all: Capability[] = [];
  for (const mode of ['novice', 'expert'] as const) {
    await page.goto(`/?mode=${mode}`);
    for (const e of EXPERIMENTS) all.push(...(await screen(page, mode, e.id, e.number)));
  }
  all.push(...(await level1(page)));
  all.push(...(await level2(page)));
  all.push(...(await level3(page)));
  all.push(...(await level4(page)));
  const unique = [...new Map(all.map((c) => [key(c), c])).values()].sort((a, b) =>
    key(a).localeCompare(key(b)),
  );

  if (process.env.CAPTURE === '1') {
    writeFileSync(BASELINE, JSON.stringify(unique, null, 2) + '\n');
    writeFileSync(resolve(ROOT, 'docs/CAPABILITY-INVENTORY.md'), markdown(unique));
    return;
  }
  // CAPTURE=append adds screens the baseline does not have yet, and never rewrites an existing screen's entries,
  // so entries removed under an ADR (capability-removed.json) stay on record (ADR-086).
  if (process.env.CAPTURE === 'append') {
    const base: Capability[] = JSON.parse(readFileSync(BASELINE, 'utf8'));
    const known = new Set(base.map((c) => c.screen));
    const merged = [...base, ...unique.filter((c) => !known.has(c.screen))].sort((a, b) =>
      key(a).localeCompare(key(b)),
    );
    writeFileSync(BASELINE, JSON.stringify(merged, null, 2) + '\n');
    writeFileSync(resolve(ROOT, 'docs/CAPABILITY-INVENTORY.md'), markdown(merged));
    return;
  }
  const baseline: Capability[] = JSON.parse(readFileSync(BASELINE, 'utf8'));
  const removed: { key: string; adr: string }[] = existsSync(REMOVED)
    ? JSON.parse(readFileSync(REMOVED, 'utf8'))
    : [];
  const allowed = new Set(removed.map((r) => r.key));
  const now = new Set(unique.map(key));
  const lost = baseline.map(key).filter((k) => !now.has(k) && !allowed.has(k));
  mkdirSync(resolve(ROOT, '.tmp'), { recursive: true });
  writeFileSync(resolve(ROOT, '.tmp/capabilities-now.json'), JSON.stringify(unique, null, 2) + '\n');
  expect(lost).toEqual([]);
});

function markdown(caps: Capability[]): string {
  const screens = [...new Set(caps.map((c) => c.screen))];
  const out: string[] = [
    '# Capability Inventory',
    '',
    '**What this is (Fix Round 5, Part 0).** Every capability of every screen, read from the running build by `tests/e2e/capabilities.spec.ts`:',
    '- every experiment of the workbench, in both modes;',
    '- every page of the Level 1 learning interface, and Experiment 04 after a real run at each level of detail;',
    '- in two states, as opened and part-way through the run;',
    '- with every disclosure section open.',
    '',
    'Numbers are shown as `#`, so an entry means the same capability whatever values the run holds.',
    '',
    '**It is generated, not written by hand.** Regenerate it with `CAPTURE=1 npx playwright test tests/e2e/capabilities.spec.ts`, which also writes the JSON baseline (`reports/capability-inventory.json`). `CAPTURE=append` adds only screens new to the baseline and leaves every existing entry as it was (ADR-086); the Level 1 screens were added this way.',
    '',
    '**How it protects the baseline.** Without `CAPTURE`, the same test fails if any baseline capability is missing from the current build, unless `reports/capability-removed.json` lists it with the ADR that removed it. A capability can be removed deliberately; it cannot disappear silently.',
    '',
    `**Totals:** ${caps.length} capabilities over ${screens.length} screens.`,
    '',
    '**What it does not cover.** States that appear only after a particular interaction (a revealed prediction, a pinned comparison) are not captured here. They are covered by the e2e tests named in PROGRESS, Fix Round 5.',
    '',
  ];
  const KIND: Record<Kind, string> = {
    panel: 'Panels',
    control: 'Controls (data-control id, element, accessible name)',
    disclosure: 'Disclosure sections',
    information: 'Information shown (headings, captions, legends)',
  };
  for (const s of screens) {
    out.push(`## ${s}`, '');
    for (const k of ['panel', 'control', 'disclosure', 'information'] as Kind[]) {
      const rows = caps.filter((c) => c.screen === s && c.kind === k);
      if (!rows.length) continue;
      out.push(`**${KIND[k]}** (${rows.length})`, '');
      for (const r of rows) out.push(`- ${r.text.replace(/\|/g, '/')}`);
      out.push('');
    }
  }
  return out.join('\n');
}
