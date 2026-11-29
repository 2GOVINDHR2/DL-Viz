/**
 * Level 1, Experiment 03, Stage 2 (ADR-109): the correctness fixes M1–M4 of the Stage 1 audit.
 *  - M1: Part 4's written calculation shows enough decimals that its operands reproduce its results, never uses
 *    scientific notation, and says which side of 0 a value near the threshold falls on, agreeing with the engine;
 *  - M2: the hidden-space explanation names exactly the points that ReLU moves, from the engine's rows;
 *  - M3: every hidden point lies inside the hidden-space plot, the frame never shrinks below the default and moves
 *    in whole steps;
 *  - the shared formatting keeps Experiments 01 and 02 unchanged.
 */
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { EXP03_XOR_NET } from '../../src/experiments/level1';
import { digitsFor as digitsFromCalc, plus as plusFromCalc } from '../../src/learn/level1/exp01/calc';
import {
  HIDDEN_MARGIN,
  HIDDEN_VIEW,
  hiddenFrame,
  hiddenStory,
  rowPrecision,
  xorNetRun,
  XorCalculation,
  type XorNetSetting,
} from '../../src/learn/level1/Experiment03';
import { digitsFor, fixed, plus, precisionFor, thresholdWords } from '../../src/learn/format';

const num = (t: string): number => Number(t.replace(/−/g, '-').replace(/[()]/g, ''));
const text = (h: string) =>
  h
    .replace(/<[^>]+>/g, '')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&#x27;/g, "'");
/** The text of the element carrying `data-eq="key"` (or `data-value`). */
const line = (html: string, attr: string) => {
  const m = new RegExp(`${attr}"[^>]*>([\\s\\S]*?)</p>`).exec(html);
  return m ? text(m[1]).replace(/\s+/g, ' ').trim() : '';
};
const render = (s: XorNetSetting, i: number) => {
  const row = xorNetRun(s).rows[i];
  return {
    row,
    html: renderToStaticMarkup(createElement(XorCalculation, { row, s })),
    d: rowPrecision(row, s).d,
  };
};

const BIASES = [0, 0.5, 0.499, 0.501, -0.999, 0.4999, 1.3, -2, 2, 0.123456];
const settings: XorNetSetting[] = BIASES.flatMap((b1) =>
  [-1, -0.5, 0.25].flatMap((b2) =>
    (['relu', 'linear'] as const).map((activation) => ({ activation, hiddenBias: [b1, b2] })),
  ),
);

describe('shared formatting', () => {
  it('digitsFor and plus are unchanged, and still reachable from Experiment 01’s module', () => {
    expect(digitsFromCalc).toBe(digitsFor);
    expect(plusFromCalc).toBe(plus);
    expect([digitsFor([1, 0.8, -0.4]), digitsFor([1.234])]).toEqual([2, 4]);
    expect([plus(0.1), plus(-0.7)]).toEqual(['+ 0.10', '+ (−0.70)']);
  });
  it('precisionFor finds the fewest exact decimals; fixed never uses scientific notation', () => {
    expect(precisionFor([0.5, -1, 2])).toEqual({ d: 2, exact: true });
    expect(precisionFor([0.499, -0.001])).toEqual({ d: 3, exact: true });
    expect(precisionFor([0.4999 - 0.5])).toEqual({ d: 4, exact: true });
    expect(precisionFor([1 / 3]).exact).toBe(false);
    for (const v of [-0.001, 1e-17, -1e-17, 0, 123.456, -0.0000004])
      for (const d of [2, 3, 6]) expect(fixed(v, d)).not.toMatch(/e/i);
    expect([fixed(-0.001, 3), fixed(-1e-17, 2), fixed(0, 2)]).toEqual(['−0.001', '0.00', '0.00']);
  });
  it('thresholdWords: exact zero, just below, just above, too small to show, and far from 0', () => {
    expect(thresholdWords(0, 2)).toMatchObject({ side: 'at', output: 1 });
    expect(thresholdWords(-0.001, 3).text).toBe(
      'z = −0.001 is slightly below 0 (by 0.001), so the output is 0',
    );
    expect(thresholdWords(0.001, 3).text).toBe(
      'z = 0.001 is slightly above 0 (by 0.001), so the output is 1',
    );
    expect(thresholdWords(-1e-17, 2)).toMatchObject({ side: 'below', output: 0 });
    expect(thresholdWords(-1e-17, 2).text).toContain('a tiny amount below 0');
    expect(thresholdWords(0.5, 2).text).toBe('z = 0.50 is at least 0, so the output is 1');
    expect(thresholdWords(-0.5, 2).text).toBe('z = −0.50 is below 0, so the output is 0');
    for (const z of [-2, -0.01, -1e-9, 0, 1e-9, 0.01, 2])
      expect(thresholdWords(z, 3).output).toBe(z >= 0 ? 1 : 0);
  });
});

describe('M1: Part 4’s written calculation adds up', () => {
  it('hidden bias 1 = 0.499: z = −0.001, slightly below 0, output 0 (and 4 of 4, as the engine says)', () => {
    const s: XorNetSetting = { activation: 'relu', hiddenBias: [0.499, -1] };
    const { row, html, d } = render(s, 0);
    expect(d).toBe(3);
    expect(line(html, 'data-eq="hz0')).toBe(
      'hidden 1: z = (x₁ × 1) + (x₂ × 1) + 0.499 = 0.000 + 0.000 + 0.499 = 0.499',
    );
    expect(line(html, 'data-eq="z')).toBe(
      'z = (0.499 × 1) + (0.000 × −2) + (−0.500) = 0.499 + 0.000 + (−0.500) = −0.001',
    );
    expect(line(html, 'data-value="decision')).toBe(
      'z = −0.001 is slightly below 0 (by 0.001), so the output is 0. XOR expects 0: ✓ correct.',
    );
    expect(row.output).toBe(0);
    expect(xorNetRun(s).rows.filter((r) => r.output === r.target)).toHaveLength(4);
  });

  it('hidden bias 1 = 0.5: z is exactly 0, which reaches the threshold: output 1, wrong (2 of 4)', () => {
    const { html } = render({ activation: 'relu', hiddenBias: [0.5, -1] }, 0);
    expect(line(html, 'data-value="decision')).toBe(
      'z is exactly 0, which counts as reaching the threshold, so the output is 1. XOR expects 0: ✕ wrong.',
    );
  });

  for (const s of settings)
    it(`${s.activation}, hidden biases ${s.hiddenBias.join(' / ')}: operands reproduce results, no e-notation, decision = engine`, () => {
      for (let i = 0; i < 4; i++) {
        const { row, html, d } = render(s, i);
        const t = text(html);
        expect(t, 'no scientific notation').not.toMatch(/\de[+-−]?\d/i);
        const exact = rowPrecision(row, s).exact;
        const round = (v: number) => Math.round(v * 10 ** d) / 10 ** d;
        for (const j of [0, 1]) {
          // "hidden j: z = (x₁ × w) + (x₂ × w) + b = p₁ + p₂ + b = z"
          const parts = line(html, `data-eq="hz${j}`).split(/ [=≈] /);
          const [p1, p2, b] = parts[2].split(/ \+ /).map(num);
          const shown = num(parts[3]);
          if (exact) expect(round(p1 + p2 + b), `hidden ${j + 1} of ${row.x}`).toBe(shown);
        }
        const zParts = line(html, 'data-eq="z').split(/ [=≈] /);
        const [o1, o2, ob] = zParts[2].split(/ \+ /).map(num);
        if (exact) expect(round(o1 + o2 + ob), `z of ${row.x}`).toBe(num(zParts[3]));
        // The written decision states the engine's output.
        expect(line(html, 'data-value="decision')).toContain(`so the output is ${row.output}`);
        expect(thresholdWords(row.z, d).output).toBe(row.output);
      }
    });
});

describe('M2: the explanation names the points that actually move', () => {
  it('default biases: (0, 0) moves from (0, −1) to (0, 0); (0, 1) and (1, 0) share a spot; never “(1, 1) moves”', () => {
    const t = hiddenStory({ activation: 'relu', hiddenBias: [0, -1] });
    expect(t).toContain('ReLU moves (0, 0) from (0, −1) to (0, 0)');
    expect(t).toContain('(0, 1) and (1, 0) land on the same spot');
    expect(t).toContain('separates the two classes');
    expect(t).not.toMatch(/\(1, 1\) (moves|from)/);
    expect(hiddenStory({ activation: 'linear', hiddenBias: [0, -1] })).toContain(
      'with the two 1s between the two 0s',
    );
  });
  for (const s of settings.filter((q) => q.activation === 'relu'))
    it(`biases ${s.hiddenBias.join(' / ')}: exactly the moved points are named`, () => {
      const relu = xorNetRun(s).rows;
      const lin = xorNetRun({ ...s, activation: 'linear' }).rows;
      const story = hiddenStory(s);
      relu.forEach((r, i) => {
        const moved = r.hidden.some((v, k) => Math.abs(v - lin[i].hidden[k]) > 1e-12);
        expect(story.includes(`(${r.x.join(', ')}) from`), `${r.x}`).toBe(moved);
      });
      if (relu.every((r, i) => r.hidden.every((v, k) => v === lin[i].hidden[k])))
        expect(story).toContain('changes no point');
    });
});

describe('M3: every hidden point is inside the hidden-space plot', () => {
  const visible = (b: [number, number, number, number]) => b;
  it('the default view is unchanged: hidden values −0.6 … 2.4', () => {
    const g = xorNetRun({ activation: 'relu', hiddenBias: [...EXP03_XOR_NET.hidden.b] }).hiddenGrid;
    const [x0, x1, y0, y1] = visible(g.bounds);
    [x0, x1, y0, y1].forEach((v, i) => expect(v).toBeCloseTo([...HIDDEN_VIEW, ...HIDDEN_VIEW][i], 9));
  });
  for (const b1 of [-2, -1, 0, 0.5, 1, 2])
    for (const b2 of [-2, -1, 0, 2])
      for (const activation of ['relu', 'linear'] as const)
        it(`${activation}, biases ${b1} / ${b2}: all points inside with a margin; square; never smaller than the default`, () => {
          const r = xorNetRun({ activation, hiddenBias: [b1, b2] });
          const [x0, x1, y0, y1] = r.hiddenGrid.bounds;
          expect(x1 - x0).toBeCloseTo(y1 - y0, 9);
          expect(x0).toBeLessThanOrEqual(HIDDEN_VIEW[0] + 1e-9);
          expect(x1).toBeGreaterThanOrEqual(HIDDEN_VIEW[1] - 1e-9);
          for (const p of r.rows) {
            expect(p.hidden[0]).toBeGreaterThanOrEqual(x0 + HIDDEN_MARGIN - 1e-9);
            expect(p.hidden[0]).toBeLessThanOrEqual(x1 - HIDDEN_MARGIN + 1e-9);
            expect(p.hidden[1]).toBeGreaterThanOrEqual(y0 + HIDDEN_MARGIN - 1e-9);
            expect(p.hidden[1]).toBeLessThanOrEqual(y1 - HIDDEN_MARGIN + 1e-9);
          }
        });
  it('small bias changes do not re-zoom: the frame grows in whole steps and stays put within a step', () => {
    const f = (b: number) =>
      hiddenFrame(xorNetRun({ activation: 'relu', hiddenBias: [b, -1] }).rows.map((r) => r.hidden));
    expect(f(0)).toEqual([...HIDDEN_VIEW, ...HIDDEN_VIEW]);
    expect(f(0.2)).toEqual(f(0.6));
    expect(f(0.6)).toEqual(f(1));
    expect(f(1)[1] - f(0)[1]).toBeCloseTo(1, 12);
    expect(f(-0.3)).toEqual(f(0));
  });
});
