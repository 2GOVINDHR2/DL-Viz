/**
 * The final experiment, "Build and train your own neural network" (ADR-136): the datasets, the builder's limits,
 * the learner's network in the engine, and the stopping rule — all checked against real engine runs.
 */
import { describe, expect, it } from 'vitest';
import { moons } from '../../src/core/engine/datasets';
import {
  DATASET_IDS,
  Experiment,
  LIMITS,
  POINTS,
  STEP_SIZES,
  STOP,
  Stopper,
  canChange,
  paramCount,
  points,
  type DatasetId,
  type Outcome,
} from '../../src/learn/final/net';

function trainToStop(d: DatasetId, hidden: number[], seed = 1): { outcome: Outcome; e: Experiment } {
  const e = new Experiment(d, hidden, seed);
  const s = new Stopper();
  let outcome: Outcome | null = null;
  while (!outcome) outcome = s.next(e.update());
  return { outcome, e };
}

describe('datasets', () => {
  it.each(DATASET_IDS)('%s: two balanced groups of points, inside the drawn square', (id) => {
    const p = points(id);
    expect(p.xs).toHaveLength(POINTS);
    expect(new Set(p.ys)).toEqual(new Set([0, 1]));
    const ones = p.ys.filter((y) => y === 1).length;
    expect(Math.abs(ones - POINTS / 2)).toBeLessThanOrEqual(POINTS * 0.1);
    const [x0, x1, y0, y1] = p.bounds;
    expect(x1 - x0).toBeCloseTo(y1 - y0, 9);
    for (const [x, y] of p.xs) {
      expect(x).toBeGreaterThan(x0);
      expect(x).toBeLessThan(x1);
      expect(y).toBeGreaterThan(y0);
      expect(y).toBeLessThan(y1);
    }
  });

  it('the patterns are what their names say', () => {
    // Circles: one group nearer the centre than the other.
    const c = points('circles');
    const r = (i: number) => Math.hypot(...c.xs[i]);
    const mean = (g: number) => {
      const idx = c.ys.map((y, i) => (y === g ? i : -1)).filter((i) => i >= 0);
      return idx.reduce((s, i) => s + r(i), 0) / idx.length;
    };
    expect(Math.abs(mean(0) - mean(1))).toBeGreaterThan(0.3);
    // XOR: a point's group is the sign agreement of its two coordinates (relative to the centre).
    const x = points('xor');
    const cx = (x.bounds[0] + x.bounds[1]) / 2;
    const cy = (x.bounds[2] + x.bounds[3]) / 2;
    const agree = x.xs.map(([a, b]) => (a - cx) * (b - cy) > 0);
    const byGroup = (g: number) =>
      agree.filter((v, i) => x.ys[i] === g && v).length / x.ys.filter((y) => y === g).length;
    expect(Math.abs(byGroup(0) - byGroup(1))).toBeGreaterThan(0.8);
  });

  it('two moons is seeded: the same points every time, different for another seed', () => {
    expect(Array.from(moons(50, 3).xs.data)).toEqual(Array.from(moons(50, 3).xs.data));
    expect(Array.from(moons(50, 3).xs.data)).not.toEqual(Array.from(moons(50, 4).xs.data));
  });
});

describe('the builder', () => {
  it('counts weights and biases', () => {
    expect(paramCount([])).toBe(3);
    expect(paramCount([4])).toBe(2 * 4 + 4 + 4 + 1);
    expect(paramCount([8, 8])).toBe(105);
  });

  it('enforces the layer, neuron and size limits, with a plain reason', () => {
    const five = [4, 4, 4, 4, 4];
    expect(canChange(five, 'addLayer')).toMatchObject({ ok: false });
    expect(canChange(five, 'addLayer').why).toMatch(/5 layers/);
    expect(canChange([32], 'addNeuron', 0).why).toMatch(/32 neurons/);
    expect(canChange([1], 'removeNeuron', 0)).toMatchObject({ ok: false });
    expect(canChange([1], 'removeLayer', 0)).toMatchObject({ ok: true });
    expect(canChange([], 'addLayer')).toMatchObject({ ok: true });
    // The total-size safeguard: four full layers fit; adding one more neuron beyond the size limit is refused.
    const four = [32, 32, 32, 32];
    expect(paramCount(four)).toBeLessThanOrEqual(LIMITS.params);
    expect(canChange(four, 'addNeuron', 0).ok).toBe(false);
    expect(paramCount([...four, 4])).toBeGreaterThan(LIMITS.params);
    const v = canChange(four, 'addLayer');
    expect(v.ok).toBe(false);
    expect(v.why).toMatch(/as large as this experiment allows/);
  });
});

describe("the learner's network in the engine", () => {
  it('has exactly the architecture that was built', () => {
    const e = new Experiment('moons', [5, 3], 1);
    // The engine's predictions come from a network with these layer sizes: probe through the grid.
    const g = e.grid(10);
    expect(g.values).toHaveLength(100);
    for (const v of g.values) {
      expect(v).toBeGreaterThan(0);
      expect(v).toBeLessThan(1);
    }
    // Parameter shapes, read back from the engine session.
    const params = (
      e as unknown as { session: { parameters(): ReadonlyMap<string, { shape: number[] }> } }
    ).session.parameters();
    const shapes = Array.from(params.values(), (p) => p.shape.join('x')).sort();
    expect(shapes).toEqual(['1', '2x5', '3', '3x1', '5', '5x3']); // weights 2×5, 5×3, 3×1 and their biases
  });

  it('a new experiment (a new seed) starts from different random connections', () => {
    const a = new Experiment('xor', [4], 1).predictions();
    const b = new Experiment('xor', [4], 2).predictions();
    const a2 = new Experiment('xor', [4], 1).predictions();
    expect(a).toEqual(a2);
    expect(a).not.toEqual(b);
  });

  it('an update changes the predictions and lowers the loss', () => {
    const e = new Experiment('circles', [8], 3);
    const before = e.predictions();
    const l0 = e.status.loss;
    for (let i = 0; i < 20; i++) e.update();
    expect(e.predictions()).not.toEqual(before);
    expect(e.status.loss).toBeLessThan(l0);
    expect(e.status.updates).toBe(20);
  });

  it('the grid agrees with the predictions for the points', () => {
    const e = new Experiment('linear', [3], 1);
    const p = points('linear');
    const g = e.grid(40);
    // Each point's prediction should be close to that of the grid cell containing it (smooth network).
    const [x0, x1, y0, y1] = g.bounds;
    const preds = e.predictions();
    let close = 0;
    p.xs.forEach(([x, y], i) => {
      const c = Math.min(39, Math.floor(((x - x0) / (x1 - x0)) * 40));
      const r = Math.min(39, Math.floor(((y - y0) / (y1 - y0)) * 40));
      if (Math.abs(g.values[r * 40 + c] - preds[i]) < 0.05) close++;
    });
    expect(close / p.xs.length).toBeGreaterThan(0.95);
  });

  it('the adjustment size changes how training proceeds, and continues from the same network', () => {
    const run = (step: 'smaller' | 'larger') => {
      const e = new Experiment('moons', [4], 1, step);
      for (let i = 0; i < 30; i++) e.update();
      return e.status.loss;
    };
    expect(run('larger')).toBeLessThan(run('smaller'));
    expect(STEP_SIZES.smaller.lr).toBeLessThan(STEP_SIZES.balanced.lr);
    expect(STEP_SIZES.balanced.lr).toBeLessThan(STEP_SIZES.larger.lr);
    const e = new Experiment('moons', [4], 1);
    for (let i = 0; i < 10; i++) e.update();
    const before = e.predictions();
    e.setStep('smaller');
    expect(e.step).toBe('smaller');
    expect(e.predictions()).toEqual(before); // same parameters after the switch
    e.update();
    expect(e.status.updates).toBe(11);
  });
});

describe('training stops for real reasons', () => {
  it('a capable network learns every dataset', () => {
    for (const d of DATASET_IDS) {
      const { outcome, e } = trainToStop(d, [8, 8]);
      expect(outcome, d).toBe('learned');
      expect(e.status.wrong, d).toHaveLength(0);
    }
  });

  it('XOR: no hidden layer stops improving; a small hidden layer learns it', () => {
    const flat = trainToStop('xor', []);
    expect(flat.outcome).toBe('stuck');
    expect(flat.e.status.wrong.length).toBeGreaterThan(30);
    expect(trainToStop('xor', [4]).outcome).toBe('learned');
  });

  it('circles and moons: two neurons are not enough; four are', () => {
    for (const d of ['circles', 'moons'] as const) {
      const small = trainToStop(d, [2]);
      expect(small.outcome, d).toBe('stuck');
      expect(small.e.status.wrong.length, d).toBeGreaterThan(5);
      expect(trainToStop(d, [4]).outcome, d).toBe('learned');
    }
  });

  it('a straight line is enough for two separate groups', () => {
    expect(trainToStop('linear', []).outcome).toBe('learned');
  });

  it('the rule itself: settled, stalled, and the safety limit', () => {
    const allRight = { updates: 0, loss: 0.01, wrong: [] };
    const s1 = new Stopper();
    let o: Outcome | null = null;
    for (let i = 0; i < STOP.settle && !o; i++) o = s1.next(allRight);
    expect(o).toBe('learned');

    const s2 = new Stopper();
    o = null;
    let n = 0;
    while (!o) {
      o = s2.next({ updates: n, loss: 0.5, wrong: [1, 2] });
      n++;
    }
    expect(o).toBe('stuck');
    expect(n).toBe(STOP.patience + 1);

    // Steady progress never counts as stalled: only the safety limit stops it.
    const s3 = new Stopper();
    o = null;
    n = 0;
    while (!o) {
      o = s3.next({ updates: n, loss: Math.pow(0.98, n), wrong: [1] });
      n++;
    }
    expect(o).toBe('limit');
    expect(n).toBe(STOP.maxUpdates);
  });
});
