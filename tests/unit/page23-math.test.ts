/**
 * Page 2.3 · From Inputs to Predictions (ADR-119): the mathematics the page relies on. Engine values against by-hand
 * calculations; outputs propagated between layers; the email network's predictions; decision regions as a slice of
 * the four-dimensional input space; bias shifting a fixed-weight boundary; linear layers collapsing to one line; the
 * activation functions' values and ranges.
 */
import { describe, expect, it } from 'vitest';
import {
  activationValues,
  composeLinear,
  correctCount,
  predict,
  runNet,
  scoreGrid,
  step,
} from '../../src/learn/page23/compute';
import {
  BIAS_DEFAULT,
  BIAS_POINTS,
  BIAS_W,
  EMAIL_NET,
  LINEAR_NEURON,
  LINEAR_POINTS,
  SLICE,
  THRESHOLD,
  XOR_POINTS,
  actNet,
  type DenseLayer,
} from '../../src/learn/page23/data';
import { EMAILS } from '../../src/learn/page21/data';

const sig = (z: number) => 1 / (1 + Math.exp(-z));
const f = {
  sigmoid: sig,
  tanh: Math.tanh,
  relu: (z: number) => Math.max(0, z),
  linear: (z: number) => z,
} as const;
/** The network by hand, layer by layer. */
function byHand(layers: DenseLayer[], x: number[]) {
  let a = x;
  const out: { z: number[]; a: number[] }[] = [];
  for (const l of layers) {
    const z = l.w.map((row, j) => row.reduce((s, w, i) => s + w * a[i], 0) + l.b[j]);
    a = z.map((v) => f[l.act as keyof typeof f](v));
    out.push({ z, a });
  }
  return out;
}

describe('Page 2.3 · the 4–2–2–1 forward pass', () => {
  it('every neuron: contributions, sum, bias, pre-activation and output match a by-hand calculation', () => {
    for (const e of EMAILS) {
      const run = runNet(EMAIL_NET, e.x);
      const hand = byHand(EMAIL_NET, e.x);
      run.layers.forEach((layer, k) =>
        layer.forEach((n, j) => {
          const input = k === 0 ? e.x : hand[k - 1].a;
          n.contributions.forEach((c, i) => expect(c).toBeCloseTo(EMAIL_NET[k].w[j][i] * input[i], 12));
          expect(n.sum).toBeCloseTo(hand[k].z[j] - EMAIL_NET[k].b[j], 12);
          expect(n.z).toBeCloseTo(hand[k].z[j], 12);
          expect(n.score).toBeCloseTo(hand[k].a[j], 12);
          expect(n.b).toBe(EMAIL_NET[k].b[j]);
        }),
      );
      expect(run.score).toBeCloseTo(hand[2].a[0], 12);
    }
  });

  it('each layer consumes the previous layer’s outputs of the same forward pass', () => {
    for (const e of EMAILS) {
      const run = runNet(EMAIL_NET, e.x);
      expect(run.layers[0][0].x).toEqual(e.x);
      for (let k = 1; k < run.layers.length; k++)
        for (const n of run.layers[k]) expect(n.x).toEqual(run.layers[k - 1].map((p) => p.score));
    }
  });

  it('classifies all eight emails of Page 2.1 correctly, with a margin, using the threshold', () => {
    expect(THRESHOLD).toBe(0.5);
    for (const e of EMAILS) {
      const s = runNet(EMAIL_NET, e.x).score;
      expect(predict(s)).toBe(e.actual === 'suspicious' ? 1 : 0);
      expect(Math.abs(s - THRESHOLD)).toBeGreaterThan(0.45);
    }
  });

  it('the plot is a slice: grid cells are the network on (fixed L, varying W, fixed S, varying F)', () => {
    expect([SLICE.x, SLICE.y, ...SLICE.fixed]).toEqual([1, 3, 0, 2]);
    for (const [L, S] of [
      [0, 0],
      [1, 1],
    ]) {
      const at = (u: number, v: number) => [L, u, S, v];
      const g = scoreGrid(EMAIL_NET, at, 10, -0.25, 1.25);
      // Row 0 is the top (F high); cell (r, c) is at W = lo + (c + ½)·step, F = hi − (r + ½)·step.
      expect(g[0][0]).toBeCloseTo(runNet(EMAIL_NET, [L, -0.175, S, 1.175]).score, 12);
      expect(g[9][4]).toBeCloseTo(runNet(EMAIL_NET, [L, 0.425, S, -0.175]).score, 12);
    }
    // With L = 0, S = 0 the four emails on the slice show the XOR pattern of wording and formatting; the slice's
    // regions are not one straight line (both classes appear along a diagonal).
    const g = scoreGrid(EMAIL_NET, (u, v) => [0, u, 0, v], 30, -0.25, 1.25);
    const diag = g.map((row, r) => predict(row[row.length - 1 - r])); // from (W, F) = (1, 1) down to (0, 0)
    expect(new Set(diag).size).toBe(2);
  });
});

describe('Page 2.3 · bias', () => {
  it('with weights fixed, the boundary z = 0 is the line x₁ + x₂ = −b: through the origin when b = 0', () => {
    expect(BIAS_W).toEqual([1, 1]);
    for (const b of [0, -1, -2.5, 1.2]) {
      const l: DenseLayer[] = [{ w: [[...BIAS_W]], b: [b], act: 'sigmoid' }];
      // On the line the score is exactly the threshold; either side, the prediction flips.
      for (const t of [-1, 0.3, 2]) {
        const on = [t, -b - t];
        expect(runNet(l, on).score).toBeCloseTo(THRESHOLD, 12);
        expect(predict(runNet(l, [on[0] + 0.01, on[1]]).score)).toBe(1);
        expect(predict(runNet(l, [on[0] - 0.01, on[1]]).score)).toBe(0);
      }
    }
    const without = correctCount([{ w: [[1, 1]], b: [0], act: 'sigmoid' }], BIAS_POINTS);
    const withBias = correctCount([{ w: [[1, 1]], b: [BIAS_DEFAULT], act: 'sigmoid' }], BIAS_POINTS);
    expect(without).toBe(4);
    expect(withBias).toBe(8);
  });

  it('bias shifts the boundary, it does not turn it: the direction (normal) stays (1, 1)', () => {
    // Two points on the boundary for each bias; the line's direction is always (1, −1).
    for (const b of [0, -2]) {
      const l: DenseLayer[] = [{ w: [[1, 1]], b: [b], act: 'sigmoid' }];
      const p = [0, -b];
      const q = [1, -b - 1];
      expect(runNet(l, p).layers[0][0].z).toBeCloseTo(0, 12);
      expect(runNet(l, q).layers[0][0].z).toBeCloseTo(0, 12);
    }
  });
});

describe('Page 2.3 · linear and nonlinear boundaries', () => {
  it('the separable dataset: one neuron gets all eight', () => {
    expect(correctCount([LINEAR_NEURON], LINEAR_POINTS)).toBe(8);
  });

  it('without hidden activations the network is one affine map: z = 60A + 60B − 4.5 (engine agrees everywhere)', () => {
    const lin = actNet('linear');
    const c = composeLinear(lin);
    expect(c.w).toEqual([60, 60]);
    expect(c.b).toBeCloseTo(-4.5, 12);
    let seed = 3;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31) * 3 - 1;
    for (let k = 0; k < 200; k++) {
      const x = [rnd(), rnd()];
      expect(runNet(lin, x).layers[1][0].z).toBeCloseTo(c.w[0] * x[0] + c.w[1] * x[1] + c.b, 9);
    }
    // So its regions are the two sides of one straight line: 3 of the 4 XOR points at best (here (1,1) is wrong).
    expect(correctCount(lin, XOR_POINTS)).toBe(3);
  });

  it('three stacked linear layers are still one affine map', () => {
    const net: DenseLayer[] = [
      {
        w: [
          [1, 2],
          [-3, 1],
          [0.5, 0.5],
        ],
        b: [1, -2, 0],
        act: 'linear',
      },
      {
        w: [
          [1, -1, 2],
          [0, 3, -1],
        ],
        b: [0.5, 1],
        act: 'linear',
      },
      { w: [[2, -1]], b: [-1], act: 'sigmoid' },
    ];
    const c = composeLinear(net);
    for (const x of [
      [0, 0],
      [1, -2],
      [0.3, 0.7],
    ])
      expect(runNet(net, x).layers[2][0].z).toBeCloseTo(c.w[0] * x[0] + c.w[1] * x[1] + c.b, 9);
  });

  it('with sigmoid hidden activations, the same weights compute XOR', () => {
    const non = actNet('sigmoid');
    expect(XOR_POINTS.map((p) => predict(runNet(non, [p.x, p.y]).score))).toEqual([0, 1, 1, 0]);
    expect(correctCount(non, XOR_POINTS)).toBe(4);
    for (const p of XOR_POINTS) {
      const hand = byHand(non, [p.x, p.y]);
      expect(runNet(non, [p.x, p.y]).score).toBeCloseTo(hand[1].a[0], 12);
    }
    // The two configurations differ only in the hidden activation.
    const lin = actNet('linear');
    expect(lin.map((l) => [l.w, l.b])).toEqual(non.map((l) => [l.w, l.b]));
  });

  it('the nonlinear regions are not a half-plane: both classes appear on both sides of every grid line', () => {
    const g = scoreGrid(actNet('sigmoid'), (u, v) => [u, v], 24, -0.5, 1.5);
    const classes = g.map((row) => new Set(row.map((s) => predict(s))).size);
    // A single straight boundary meets a row at most once; here some row crosses class 0 → 1 → 0.
    const crossings = g.map((row) => row.slice(1).filter((s, i) => predict(s) !== predict(row[i])).length);
    expect(Math.max(...crossings)).toBeGreaterThanOrEqual(2);
    expect(Math.max(...classes)).toBe(2);
  });
});

describe('Page 2.3 · activation functions', () => {
  const zs = Array.from({ length: 81 }, (_, i) => -8 + i * 0.2);
  it('sigmoid, tanh and ReLU are the engine’s and match their formulas', () => {
    const s = activationValues('sigmoid', zs);
    const t = activationValues('tanh', zs);
    const r = activationValues('relu', zs);
    zs.forEach((z, i) => {
      expect(s[i]).toBeCloseTo(sig(z), 12);
      expect(t[i]).toBeCloseTo(Math.tanh(z), 12);
      expect(r[i]).toBeCloseTo(Math.max(0, z), 12);
    });
  });
  it('ranges: step {0, 1}; ReLU [0, ∞); sigmoid (0, 1); tanh (−1, 1)', () => {
    const st = activationValues('step', zs);
    expect(new Set(st)).toEqual(new Set([0, 1]));
    expect(step(0)).toBe(1);
    expect(step(-1e-9)).toBe(0);
    expect(Math.min(...activationValues('relu', zs))).toBe(0);
    expect(activationValues('relu', [5])[0]).toBe(5);
    for (const v of activationValues('sigmoid', zs)) expect(v > 0 && v < 1).toBe(true);
    for (const v of activationValues('tanh', zs)) expect(v > -1 && v < 1).toBe(true);
    expect(activationValues('sigmoid', [0])[0]).toBe(0.5);
    expect(activationValues('tanh', [0])[0]).toBe(0);
  });
  it('the step function is the threshold rule: step(z) = 1 exactly when sigmoid(z) ≥ 0.5', () => {
    for (const z of zs) expect(step(z)).toBe(predict(sig(z)));
  });
});
