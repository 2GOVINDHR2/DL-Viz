/**
 * Level 1, Experiment 03 refined (ADR-107), checked against the engine and by hand:
 *  - each Part 1 preset does what its description says, and the displayed equations are the engine's layout;
 *  - two affine layers equal the single equivalent layer (to rounding), for every pair of presets;
 *  - no linear classifier gets XOR 4 of 4; 3 of 4 is reachable;
 *  - Part 4's network, worked by hand: ReLU gives 4 of 4, no activation 3 of 4; ReLU sets negatives to 0 and keeps
 *    positives; the output neuron's rule; changing a hidden bias changes the computation and can break it;
 *  - the live prediction always offers the engine's count; the page's approved wording.
 */
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { EXP03_XOR_NET, level1ById } from '../../src/experiments/level1';
import { probe } from '../../src/learn/engine/probe';
import { perceptronRows } from '../../src/learn/level1/Experiment02';
import {
  equivalentLayer,
  Experiment03,
  layerEquations,
  OUTPUT_RULE,
  PRECISION,
  PRESETS,
  squashes,
  xorNetRun,
  xorQuestions,
} from '../../src/learn/level1/Experiment03';

const layer = (W: number[], b: number[], x: number[]) =>
  probe({
    model: { inputShape: [2], layers: [{ type: 'dense', units: 2, activation: 'linear' }] },
    params: { 'L1.W': W, 'L1.b': b },
    xs: [x],
  }).examples[0].layers.L1.a!;
const near = (a: number[], b: number[], tol = 1e-12) =>
  a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(tol));

describe('Part 1: one layer', () => {
  it('the engine computes x′ = (x₁ × W[0]) + (x₂ × W[2]) + b[0] and y′ = (x₁ × W[1]) + (x₂ × W[3]) + b[1]', () => {
    const W = [0.3, -1.2, 0.7, 1.9];
    const b = [0.4, -0.6];
    const [x1, x2] = [1.5, -0.8];
    near(layer(W, b, [x1, x2]), [x1 * W[0] + x2 * W[2] + b[0], x1 * W[1] + x2 * W[3] + b[1]]);
    expect(layerEquations(W, b)).toEqual([
      'x′ = (x₁ × 0.30) + (x₂ × 0.70) + 0.40',
      'y′ = (x₁ × −1.20) + (x₂ × 1.90) + (−0.60)',
    ]);
  });
  it('each preset does what its description says', () => {
    const p = [1, 2];
    const go = (id: string) => layer(PRESETS[id].W, PRESETS[id].b, p);
    near(go('identity'), [1, 2]);
    near(go('stretch'), [1.6, 1.2]); // ×1.6 horizontally, ×0.6 vertically
    near(go('shear'), [1 + 0.8 * 2, 2]); // sideways by 0.8 × height
    near(go('flip'), [-1, 2]); // across the vertical axis
    near(go('shift'), [1.8, 1.4]); // 0.8 right, 0.6 down
    // Turn: 30° anticlockwise, distances kept.
    const t = go('rotate');
    const c = Math.cos(Math.PI / 6);
    const s = Math.sin(Math.PI / 6);
    near(t, [c - 2 * s, s + 2 * c], 2e-3);
    expect(Math.abs(Math.hypot(t[0], t[1]) - Math.hypot(1, 2))).toBeLessThan(2e-3);
  });
  it('equal rows squash the plane onto a line', () => {
    expect(squashes([1, 1, 0.5, 0.5])).toBe(true);
    expect(squashes(PRESETS.shear.W)).toBe(false);
    const W = [0.7, 0.7, -0.4, -0.4];
    for (const x of [
      [1, 2],
      [-1, 0.5],
      [2, -2],
    ]) {
      const [a, b2] = layer(W, [0, 0], x);
      expect(Math.abs(a - b2)).toBeLessThan(1e-12); // every point on the line y′ = x′
    }
  });
});

describe('Part 2: two layers equal one', () => {
  it('for every pair of presets, the single equivalent layer reproduces the two-layer picture to rounding', () => {
    const ids = Object.keys(PRESETS);
    for (const a of ids)
      for (const b of ids) {
        const r = equivalentLayer(a, b);
        expect(r.maxDiff, `${a} then ${b}`).toBeLessThan(PRECISION);
      }
  });
  it('the equivalent weights are W₁W₂ and the biases b₁W₂ + b₂ (the formula shown)', () => {
    const r = equivalentLayer('shift', 'rotate');
    const [W1, b1, W2, b2] = [PRESETS.shift.W, PRESETS.shift.b, PRESETS.rotate.W, PRESETS.rotate.b];
    const mm = (A: number[], B: number[]) => [
      A[0] * B[0] + A[1] * B[2],
      A[0] * B[1] + A[1] * B[3],
      A[2] * B[0] + A[3] * B[2],
      A[2] * B[1] + A[3] * B[3],
    ];
    near(r.single['L1.W'], mm(W1, W2));
    near(r.single['L1.b'], [b1[0] * W2[0] + b1[1] * W2[2] + b2[0], b1[0] * W2[1] + b1[1] * W2[3] + b2[1]]);
  });
});

describe('Part 3: one straight line on XOR', () => {
  it('no setting in a sweep reaches 4 of 4; 3 of 4 is reached', () => {
    let best = 0;
    const vals = Array.from({ length: 21 }, (_, i) => -5 + i * 0.5);
    for (const a of vals)
      for (const c of vals)
        for (const b of vals)
          best = Math.max(
            best,
            perceptronRows({ gate: 'XOR', w: [a, c], b }).rows.filter((r) => r.output === r.target).length,
          );
    expect(best).toBe(3);
  });
});

describe('Part 4: the hidden layer', () => {
  it('by hand: hidden = (s + 0, s − 1) with s = x₁ + x₂; ReLU 4 of 4, no activation 3 of 4', () => {
    expect(EXP03_XOR_NET).toEqual({
      hidden: { W: [1, 1, 1, 1], b: [0, -1] },
      output: { W: [1, -2], b: [-0.5] },
    });
    const relu = xorNetRun({ activation: 'relu', hiddenBias: [0, -1] }).rows;
    expect(relu.map((r) => r.hiddenZ)).toEqual([
      [0, -1],
      [1, 0],
      [1, 0],
      [2, 1],
    ]);
    expect(relu.map((r) => r.hidden)).toEqual([
      [0, 0],
      [1, 0],
      [1, 0],
      [2, 1],
    ]);
    expect(relu.map((r) => r.z)).toEqual([-0.5, 0.5, 0.5, -0.5]);
    expect(relu.every((r) => r.output === r.target)).toBe(true);
    const lin = xorNetRun({ activation: 'linear', hiddenBias: [0, -1] }).rows;
    expect(lin.map((r) => r.hidden)).toEqual([
      [0, -1],
      [1, 0],
      [1, 0],
      [2, 1],
    ]);
    // Without ReLU the network is z = −(x₁ + x₂) + 1.5: (0,0) gives 1.5, so 3 of 4.
    lin.forEach((r) => expect(r.z).toBeCloseTo(-(r.x[0] + r.x[1]) + 1.5, 12));
    expect(lin.filter((r) => r.output === r.target)).toHaveLength(3);
  });
  it('ReLU sets every negative value to 0 and leaves positive values unchanged', () => {
    for (const b of [-1.7, -0.3, 0.4, 1.2]) {
      const rows = xorNetRun({ activation: 'relu', hiddenBias: [b, b - 1] }).rows;
      for (const r of rows) r.hiddenZ.forEach((z, j) => expect(r.hidden[j]).toBe(z < 0 ? 0 : z));
    }
  });
  it('the displayed products and the output rule are the engine’s', () => {
    expect(OUTPUT_RULE).toBe('z = (hidden 1 × 1) + (hidden 2 × −2) + (−0.5)');
    for (const r of xorNetRun({ activation: 'relu', hiddenBias: [0.3, -0.8] }).rows) {
      r.hiddenProducts.forEach((p) => near(p, r.x));
      near(r.outputProducts, [r.hidden[0], -2 * r.hidden[1]]);
      expect(r.z).toBeCloseTo(r.outputProducts[0] + r.outputProducts[1] - 0.5, 12);
    }
  });
  it('changing a hidden bias changes the computation and can break the solution', () => {
    const n = (b: number[]) =>
      xorNetRun({ activation: 'relu', hiddenBias: b }).rows.filter((r) => r.output === r.target).length;
    expect(n([0, -1])).toBe(4);
    expect(n([0, 0])).toBeLessThan(4);
  });
  it('the live prediction always offers the engine’s count, and says why', () => {
    for (const s of [
      { activation: 'relu' as const, hiddenBias: [0, -1] },
      { activation: 'linear' as const, hiddenBias: [0, -1] },
      { activation: 'relu' as const, hiddenBias: [0, 0] },
    ]) {
      const n = xorNetRun(s).rows.filter((r) => r.output === r.target).length;
      const [q] = xorQuestions(s);
      const right = q.options.filter((o) => o.correct);
      expect(right.map((o) => o.text)).toEqual([String(n)]);
      expect(q.prompt).toContain(s.activation === 'relu' ? 'ReLU' : 'none (linear)');
      for (const o of q.options) expect(o.feedback).toContain('(0, 0): z =');
    }
  });
});

describe('the page', () => {
  const text = renderToStaticMarkup(createElement(Experiment03))
    .replace(/<[^>]+>/g, '')
    .replace(/&#x27;/g, "'");
  it('uses the approved wording', () => {
    for (const t of [
      'A neural network layer can change the position and shape of the data it receives.',
      'What you will learn',
      'By the end, you should understand',
      'Straight lines remain straight, and parallel lines remain parallel.',
      'Layer 1 transforms the original points. Layer 2 then takes those transformed points and changes them again.',
      'See the mathematical explanation',
      'In Experiment 02, you saw that a single perceptron cannot correctly classify XOR.',
      'Can any single straight line correctly separate all four XOR combinations?',
      'The hidden layer receives the original inputs and creates two new values.',
      'These are the same four XOR examples, but shown using the values produced by the hidden layer.',
      'Show the calculation',
    ])
      expect(text, t).toContain(t);
    expect(text).not.toContain('Try once more');
  });
  it('four guided activities with three hints, a reflection and a meaningful completion signal', () => {
    const exp = level1ById('03')!;
    expect(exp.challenges.map((c) => c.doneOn)).toEqual([
      'plane-squashed',
      'layers-combined-different',
      'hidden-inspected',
      'xor-solution-broken',
    ]);
    for (const c of exp.challenges) {
      expect(c.hints).toHaveLength(3);
      expect(c.reflection).toMatch(/\?$/);
    }
    for (const q of exp.questions)
      for (const o of q.options.filter((x) => !x.correct)) expect(o.feedback).toMatch(/^Not quite\./);
  });
});
