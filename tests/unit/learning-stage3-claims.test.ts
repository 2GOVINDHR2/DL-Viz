/**
 * Stage 3 (ADR-129): what the slides say about their runs holds for those runs. The settings here are the slides'
 * (Section 3: η 0.00002, 0.0002, 0.0004 for 200 iterations; the flat region at 0.002; Stage 1's neuron at 0.00005;
 * Section 5: η 0.0002) and the Training Lab's presets.
 */
import { describe, expect, it } from 'vitest';
import { HOUSES, START_NETS, type Layer } from '../../src/learn/learning/experiment';
import { DATASETS, PRESETS, startOf } from '../../src/learn/learning/lab';
import { Trainer, housesData, paramRefs, valueOf } from '../../src/learn/learning/train';

const net = START_NETS.n2221;
const data = housesData();
const losses = (t: Trainer) => [...t.history.map((h) => h.loss), t.history[t.history.length - 1].lossAfter];
const rises = (L: number[]) => L.filter((v, i) => i > 0 && v > L[i - 1]).length;

describe('Section 3: three learning rates, one start', () => {
  const [s, m, l] = [0.00002, 0.0002, 0.0004].map((lr) => {
    const t = new Trainer(net, data, lr);
    t.run(200);
    return t;
  });
  it('small and moderate fall at every iteration; moderate ends lowest', () => {
    expect(rises(losses(s))).toBe(0);
    expect(rises(losses(m))).toBe(0);
    expect(losses(m).at(-1)!).toBeLessThan(losses(s).at(-1)!);
  });
  it('large overshoots: the loss rises on some iterations and ends above its start', () => {
    expect(rises(losses(l))).toBeGreaterThan(0);
    expect(losses(l).at(-1)!).toBeGreaterThan(losses(l)[0]);
  });
});

describe('Section 3: what the three runs do not show', () => {
  it('η = 0.002: a flat region — gradient near zero, the same prediction (the mean target) for every house', () => {
    const t = new Trainer(net, data, 0.002);
    t.run(200);
    const last = t.history.at(-1)!;
    const norm = Math.sqrt(paramRefs().reduce((a, p) => a + valueOf(p, last.grads) ** 2, 0));
    expect(norm).toBeLessThan(0.01);
    const mean = data.ys.reduce((a, b) => a + b, 0) / 3;
    for (const v of t.predictions()) expect(Math.abs(v - mean)).toBeLessThan(0.1);
    expect(last.lossAfter).toBeGreaterThan(200);
  });
  it('Stage 1’s single neuron at η = 0.00005 diverges: the loss grows at every iteration', () => {
    const neuron: Layer[] = [{ w: [[0.4]], b: [0], act: 'linear' }];
    const t = new Trainer(neuron, { ...data, xs: HOUSES.map((h) => [h.area]) }, 0.00005);
    t.run(40);
    const L = losses(t);
    expect(rises(L)).toBeGreaterThan(35);
    expect(L.at(-1)!).toBeGreaterThan(1e9);
  });
});

describe('Section 5: the reference run', () => {
  const t = new Trainer(net, data, 0.0002);
  t.run(1000);
  const L = losses(t);
  it('falls at every one of the first 600 iterations', () => {
    expect(rises(L.slice(0, 601))).toBe(0);
    expect(L[600]).toBeLessThan(L[0] / 10);
  });
  it('continued, the same η later overshoots: the loss rises again before iteration 1000', () => {
    const first = L.findIndex((v, i) => i > 600 && v > L[i - 1]);
    expect(first).toBeGreaterThan(600);
    expect(first).toBeLessThan(1000);
  });
  it('the sum of the updates of a parameter is its total change', () => {
    for (const p of paramRefs()) {
      const sum = t.history.slice(0, 600).reduce((a, h) => a + valueOf(p, h.after) - valueOf(p, h.before), 0);
      expect(sum).toBeCloseTo(valueOf(p, t.history[600].before) - valueOf(p, net), 9);
    }
  });
  it('the predictions improve: every house is closer to its target at 600 than at 0', () => {
    const p0 = t.history[0].preds;
    const p6 = t.history[600].preds;
    HOUSES.forEach((h, i) => expect(Math.abs(p6[i] - h.actual)).toBeLessThan(Math.abs(p0[i] - h.actual)));
  });
});

describe('Training Lab presets train well within 1000 iterations', () => {
  for (const x of PRESETS)
    it(x.id, () => {
      const d = DATASETS[x.data]();
      const t = new Trainer(startOf(x.start), d, x.lr);
      t.run(1000);
      const L = losses(t);
      expect(Math.min(...L)).toBeLessThan(L[0] * (x.data === 'houses' ? 0.05 : 0.4));
      expect(t.diverged).toBe(false);
    });
});
