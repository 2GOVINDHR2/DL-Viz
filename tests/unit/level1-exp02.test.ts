/**
 * Level 1, Experiment 02 refined (ADR-106): the threshold convention (z = 0 gives 1) end to end; AND, OR and NOT
 * representable; XOR never better than 3 of 4 over a dense sweep of weights and biases; weights and bias moving the
 * boundary as the page says; the graph's shading, the table and the row explanations reading the same engine run;
 * the live prediction's stated settings and step-by-step answer; the page's approved wording.
 */
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { GATES, level1ById, type GateName } from '../../src/experiments/level1';
import { probeGrid, stepRule } from '../../src/learn/engine/probe';
import {
  Experiment02,
  GATE_BEHAVIOUR,
  perceptronQuestions,
  perceptronRows,
  rowLines,
  rowVerdict,
} from '../../src/learn/level1/Experiment02';
import { shareAbove } from '../../src/learn/viz/contour';

const score = (gate: GateName, w: number[], b: number) =>
  perceptronRows({ gate, w, b }).rows.filter((r) => r.output === r.target).length;
const linear2 = {
  inputShape: [2],
  layers: [{ type: 'dense' as const, units: 1, activation: 'linear' as const }],
};

describe('the threshold convention', () => {
  it('a weighted sum of exactly 0 gives output 1, in the rows and in the graph’s shading', () => {
    const { rows } = perceptronRows({ gate: 'AND', w: [1, 1], b: -1 });
    const [r00, r01, r10, r11] = rows;
    expect([r01.z, r10.z]).toEqual([0, 0]);
    expect([r00.output, r01.output, r10.output, r11.output]).toEqual([0, 1, 1, 1]);
    expect(stepRule(0)).toBe(1);
    // The grid is shaded where z ≥ 0 (level 0): with w = (0, 0) and b = 0, z is 0 everywhere, so all of it.
    expect(
      shareAbove(probeGrid(linear2, { 'L1.W': [0, 0], 'L1.b': [0] }, [-0.5, 1.5, -0.5, 1.5], 20), 0),
    ).toBe(1);
  });
});

describe('what one perceptron can and cannot do', () => {
  it('AND, OR and NOT are representable (4/4, 4/4, 2/2)', () => {
    expect(score('AND', [1, 1], -1.5)).toBe(4);
    expect(score('OR', [1, 1], -0.5)).toBe(4);
    expect(score('OR', [0.5, 0.5], -0.3)).toBe(4);
    expect(score('NOT', [-1], 0.5)).toBe(2);
  });
  it('XOR: no setting in a sweep of 21 × 21 × 21 weights and biases reaches 4 of 4; 3 of 4 is reached', () => {
    let best = 0;
    const vals = Array.from({ length: 21 }, (_, i) => -5 + i * 0.5);
    for (const a of vals)
      for (const c of vals) for (const b of vals) best = Math.max(best, score('XOR', [a, c], b));
    expect(best).toBe(3);
  });
  it('the bias slides the boundary (a more negative bias shrinks the output-1 region); a weight turns it', () => {
    const share = (w: number[], b: number) =>
      shareAbove(probeGrid(linear2, { 'L1.W': w, 'L1.b': [b] }, [-0.5, 1.5, -0.5, 1.5], 40), 0);
    expect(share([0.5, 0.5], -0.6)).toBeLessThan(share([0.5, 0.5], -0.2));
    expect(share([0.5, 0.5], -0.2)).toBeLessThan(share([0.5, 0.5], 0.3));
    // Negative weights reverse an input's influence: with w = −1 the larger input gives the smaller z.
    const [lo, hi] = perceptronRows({ gate: 'NOT', w: [-1], b: 0.5 }).rows;
    expect(hi.z).toBeLessThan(lo.z);
  });
});

describe('the table, the row explanations and the live question read the engine', () => {
  it('each row’s products are engine results and add up, with the bias, to its z', () => {
    for (const gate of ['AND', 'OR', 'NOT', 'XOR'] as GateName[]) {
      const w = GATES[gate].inputs === 1 ? [-1.3] : [0.7, -2.1];
      const { rows } = perceptronRows({ gate, w, b: 0.4 });
      for (const r of rows) {
        r.products.forEach((p, k) => expect(p).toBeCloseTo(r.x[k] * w[k], 12));
        expect(r.z).toBeCloseTo(
          r.products.reduce((a, b) => a + b, 0.4),
          12,
        );
        expect(r.output).toBe(stepRule(r.z));
      }
    }
  });
  it('a row’s calculation and verdict, in the brief’s form', () => {
    const s = { gate: 'AND' as GateName, w: [0.5, 0.5], b: 0 };
    const row = perceptronRows(s).rows[1]; // (0, 1)
    expect(rowLines(row, s)).toEqual([
      'z = (x₁ × w₁) + (x₂ × w₂) + b',
      'z = (0 × 0.50) + (1 × 0.50) + 0.00',
      'z = 0.00 + 0.50 + 0.00',
      'z = 0.50',
    ]);
    const v = rowVerdict(row, 'AND');
    expect(v.predicted).toBe('z = 0.50 is greater than or equal to 0, so the perceptron outputs 1.');
    expect(v.expected).toBe('AND expects 0 for (0, 1).');
    expect(v.why).toMatch(/^Wrong: the perceptron outputs 1, but AND expects 0\./);
    const not = perceptronRows({ gate: 'NOT', w: [-1], b: 0.5 }).rows[1];
    expect(rowLines(not, { gate: 'NOT', w: [-1], b: 0.5 })[1]).toBe('z = (1 × −1.00) + 0.50');
  });
  it('the live prediction states the settings, the input and the rule, and shows the calculation', () => {
    const [q] = perceptronQuestions({ gate: 'AND', w: [0.5, 0.5], b: 0 });
    expect(q.prompt).toContain('outputs 1 when z ≥ 0 and 0 when z < 0');
    expect(q.prompt).toContain('w₁ = 0.50, w₂ = 0.50, b = 0.00');
    expect(q.prompt).toContain('x₁ = 1 and x₂ = 0');
    const right = q.options.filter((o) => o.correct);
    expect(right.map((o) => o.text)).toEqual(['1']);
    expect(right[0].feedback).toContain('z = (1 × 0.50) + (0 × 0.50) + 0.00, so z = 0.50');
    expect(right[0].feedback).toContain('greater than or equal to 0, the output is 1');
    const [n] = perceptronQuestions({ gate: 'NOT', w: [-1], b: 0.5 });
    expect(n.options.find((o) => o.correct)!.text).toBe('0');
    expect(n.prompt).toContain('w = −1.00, b = 0.50');
  });
});

describe('the page', () => {
  const html = renderToStaticMarkup(createElement(Experiment02));
  const text = html
    .replace(/<[^>]+>/g, '')
    .replace(/&lt;/g, '<')
    .replace(/&#x27;/g, "'");
  it('uses the approved introduction, objectives, primer and decision equation', () => {
    for (const t of [
      'A perceptron is a simple type of artificial neuron that makes a decision based on its inputs.',
      'You will also investigate why a single perceptron cannot correctly represent XOR.',
      'What you will learn',
      'By the end, you should understand',
      'In this experiment, the output is 1 when the weighted sum reaches or exceeds zero; otherwise, it is 0.',
      'z = (x₁ × w₁) + (x₂ × w₂) + b',
      'Output = 1 when z ≥ 0',
      'Output = 0 when z < 0',
      'The decision boundary is the line where the weighted sum reaches zero.',
      GATE_BEHAVIOUR.AND,
      'View execution details',
      'Live engine calculation',
    ])
      expect(text, t).toContain(t);
  });
  it('sliders span −5 to 5 in steps of 0.1', () => {
    const ranges = [...html.matchAll(/<input[^>]*type="range"[^>]*>/g)].map((m) => m[0]);
    expect(ranges).toHaveLength(3);
    for (const r of ranges) expect(r).toMatch(/min="-5"[^>]*max="5"[^>]*step="0.1"|step="0.1"[^>]*min="-5"/);
  });
  it('four guided activities with three hints and a reflection each; XOR never asks for 4 of 4', () => {
    const exp = level1ById('02')!;
    expect(exp.challenges.map((c) => c.title)).toEqual([
      'Build OR',
      'Build NOT',
      'Turn the line',
      'Fight XOR',
    ]);
    for (const c of exp.challenges) {
      expect(c.hints).toHaveLength(3);
      expect(c.reflection).toMatch(/\?$/);
      expect(c.doneOn).not.toBe(c.startedOn);
    }
    expect(exp.challenges[3].doneOn).toBe('xor-attempts');
    expect(exp.questions).toHaveLength(3);
    for (const q of exp.questions)
      for (const o of q.options.filter((x) => !x.correct)) expect(o.feedback).toMatch(/^Not quite\./);
  });
});
