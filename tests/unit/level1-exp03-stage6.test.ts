/**
 * Level 1, Experiment 03, Stage 6 (ADR-113): the learner reads what the numbers are, not how the software makes
 * them. Experiment 03's always-visible text has no developer phrasing; the engine's provenance stays one click away
 * in "How this was computed"; and EngineBadge without the opt-in is exactly as before for every other page.
 */
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { EngineBadge } from '../../src/learn/components/ui';
import { Experiment03, xorQuestions } from '../../src/learn/level1/Experiment03';
import { level1ById } from '../../src/experiments/level1';

const html = renderToStaticMarkup(createElement(Experiment03));
/** What is on screen before anything is opened: the page without its closed disclosures' bodies. */
const visible = html
  .replace(/<details[\s\S]*?<\/details>/g, (d) => d.match(/<summary[\s\S]*?<\/summary>/)?.[0] ?? '')
  .replace(/<[^>]+>/g, ' ')
  .replace(/&#x27;/g, "'");

describe('Experiment 03 speaks to the learner', () => {
  it('no developer phrasing in the always-visible text', () => {
    for (const phrase of [/\bengine\b/i, /steps recorded/i, /\bprobe\b/i, /Live engine calculation/])
      expect(visible, String(phrase)).not.toMatch(phrase);
  });
  it('says what the numbers are, and keeps how they were computed one click away', () => {
    expect(visible).toContain('Calculated from your settings');
    expect(visible).toContain('How this was computed');
    expect(html).toMatch(
      /computed by the engine \(DL-VizLab’s own neural-network code, running in your browser\)/,
    );
    expect(html).toMatch(/: \d+ steps recorded\./);
  });
  it('the sentences of the plan read in plain words', () => {
    expect(visible).toContain('Your layer’s equations:');
    expect(visible).not.toContain('The layer the engine is running now');
    const q = xorQuestions({ activation: 'relu', hiddenBias: [0, -1] })
      .map((x) => JSON.stringify(x))
      .join(' ');
    expect(q).toContain('With these settings:');
    expect(q).not.toMatch(/engine/i);
    const exp = level1ById('03')!;
    expect(JSON.stringify(exp)).not.toMatch(/The engine moves/);
  });
});

describe('EngineBadge without the opt-in is unchanged for every other page', () => {
  it('renders the same markup as before (captured from the version before ADR-113)', () => {
    expect(
      renderToStaticMarkup(
        createElement(EngineBadge, { text: 'Live engine calculation', instructions: 653 }),
      ),
    ).toBe(
      '<span class="lv-badge-engine" title="Every number here was computed by the DL-VizLab engine and read back from its record of the run.">Live engine calculation<span class="lv-muted"> · 653 steps recorded</span></span>',
    );
    expect(renderToStaticMarkup(createElement(EngineBadge, {}))).toContain('>Computed by the engine<');
  });
});
