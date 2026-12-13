/**
 * The final experiment, "Build and train your own neural network" (ADR-136, redesigned in ADR-137, the workspace in
 * ADR-138): the data settings (split, noise, arrangements), per-layer activations, the learning rate, train and test
 * loss, epochs and sessions, snapshots and comparison, new examples and point predictions, the calculation traces
 * behind the inspector, and the feedback; exact earlier epochs and the execution-trace queries (ADR-139) — all checked
 * against real engine runs.
 */
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { Tensor } from '../../src/core/tensor/tensor';
import { Inspector, fmt } from '../../src/learn/final/Inspector';
import { highlightCount, mostChanged } from '../../src/learn/final/LiveNet';
import {
  afterTraining,
  compare,
  describeNet,
  jumpy,
  overfitting,
  type Evidence,
} from '../../src/learn/final/feedback';
import {
  ACTS,
  ACT_IDS,
  DATASETS,
  DATASET_IDS,
  DEFAULT_HIDDEN,
  DEFAULT_LR,
  Experiment,
  LEARNING_RATES,
  ModelState,
  LIMITS,
  MIN_TEST_PER_GROUP,
  NEW_EXAMPLES,
  NOISE,
  NOISE_IDS,
  POINTS,
  SPIRAL_POINTS,
  SPLIT,
  STOP,
  Snapshots,
  Stopper,
  activate,
  ambiguous,
  canChange,
  dataKey,
  defaultData,
  newExamples,
  paramCount,
  points,
  split,
  type Act,
  type DataConfig,
  type DatasetId,
  type LayerSpec,
  type LossPoint,
  type Outcome,
} from '../../src/learn/final/net';

const L = (units: number, act: Act = 'sigmoid'): LayerSpec => ({ units, act });
const cfg = (dataset: DatasetId, o: Partial<DataConfig> = {}): DataConfig => ({
  ...defaultData(dataset),
  ...o,
});
const key = (p: readonly number[]) => p.join(',');

function trainToStop(
  d: DatasetId | DataConfig,
  hidden: LayerSpec[],
  seed = 1,
  lr = DEFAULT_LR,
): { outcome: Outcome; e: Experiment } {
  const e = new Experiment(typeof d === 'string' ? cfg(d) : d, hidden, seed, lr);
  const s = new Stopper();
  let outcome: Outcome | null = null;
  while (!outcome) outcome = s.next(e.update());
  return { outcome, e };
}

const flatHistory = (n: number, train = 0.4, test = 0.45): LossPoint[] =>
  Array.from({ length: n }, (_, epoch) => ({ epoch, train, test }));

const evidence = (o: Partial<Evidence>): Evidence => ({
  dataset: 'circles',
  hidden: [L(6)],
  lr: DEFAULT_LR,
  outcome: 'stuck',
  wrong: 30,
  total: 120,
  ambiguous: 0,
  continued: false,
  startWrong: 60,
  startLoss: 0.7,
  loss: 0.3,
  history: flatHistory(500),
  inactive: 0,
  ...o,
});

/* ------------------------------------------------------------------ data */

describe('datasets', () => {
  it('exactly five patterns, Spiral last', () => {
    expect(DATASET_IDS).toEqual(['linear', 'xor', 'circles', 'moons', 'spiral']);
  });

  it.each(DATASET_IDS)('%s: two balanced groups, inside the drawn square', (id) => {
    const p = points(id);
    const n = id === 'spiral' ? SPIRAL_POINTS : POINTS;
    expect(p.xs).toHaveLength(n);
    expect(p.ys.filter((y) => y === 1)).toHaveLength(n / 2);
    const [x0, x1, y0, y1] = p.bounds;
    expect(x1 - x0).toBeCloseTo(y1 - y0, 9);
    for (const [x, y] of p.xs) {
      expect(x).toBeGreaterThan(x0);
      expect(x).toBeLessThan(x1);
      expect(y).toBeGreaterThan(y0);
      expect(y).toBeLessThan(y1);
    }
  });

  it('with no noise, the points are the generator’s own (seeded), the same every time', () => {
    for (const id of DATASET_IDS) {
      const d = DATASETS[id].make(DATASETS[id].seed, DATASETS[id].n);
      const p = points(id);
      expect(p.xs.flat()).toEqual(Array.from(d.xs.data));
      expect(p.ys).toEqual(Array.from(d.ys.data));
    }
  });

  it('the patterns are what their names say', () => {
    const c = points('circles');
    const mean = (g: number) => {
      const idx = c.ys.flatMap((y, i) => (y === g ? [i] : []));
      return idx.reduce((s, i) => s + Math.hypot(...c.xs[i]), 0) / idx.length;
    };
    expect(Math.abs(mean(0) - mean(1))).toBeGreaterThan(0.3);
    const x = points('xor');
    const cx = (x.bounds[0] + x.bounds[1]) / 2;
    const cy = (x.bounds[2] + x.bounds[3]) / 2;
    const agree = x.xs.map(([a, b]) => (a - cx) * (b - cy) > 0);
    const byGroup = (g: number) =>
      agree.filter((v, i) => x.ys[i] === g && v).length / x.ys.filter((y) => y === g).length;
    expect(Math.abs(byGroup(0) - byGroup(1))).toBeGreaterThan(0.8);
  });
});

describe('train/test split', () => {
  it('defaults to 80 % training, on a slider from 50 to 90 % in steps of 5', () => {
    expect(SPLIT).toEqual({ min: 50, max: 90, step: 5, default: 80 });
    expect(defaultData('xor').trainPct).toBe(80);
  });

  it.each(DATASET_IDS)(
    '%s: stratified — each group split in the chosen proportion; train and test disjoint',
    (id) => {
      for (let pct = SPLIT.min; pct <= SPLIT.max; pct += SPLIT.step) {
        const p = points(cfg(id, { trainPct: pct }));
        const all = new Set([...p.train, ...p.test]);
        expect(all.size).toBe(p.xs.length); // every point in exactly one of them
        expect(p.train.length + p.test.length).toBe(p.xs.length);
        for (const g of [0, 1]) {
          const n = p.ys.filter((y) => y === g).length;
          const nTest = p.test.filter((i) => p.ys[i] === g).length;
          expect(nTest).toBe(Math.max(MIN_TEST_PER_GROUP, Math.round((n * (100 - pct)) / 100)));
        }
      }
    },
  );

  it('the engine trains on the training points only; the test points are held out', () => {
    const p = points(cfg('moons', { trainPct: 70 }));
    expect(p.data.xs.shape).toEqual([p.train.length, 2]);
    expect(Array.from(p.data.xs.data)).toEqual(p.train.flatMap((i) => p.xs[i]));
    expect(Array.from(p.data.test!.xs.data)).toEqual(p.test.flatMap((i) => p.xs[i]));
    const trainSet = new Set(p.train.map((i) => key(p.xs[i])));
    for (const i of p.test) expect(trainSet.has(key(p.xs[i]))).toBe(false);
  });

  it('a small split keeps at least five test points per group', () => {
    const ys = [...Array(12).fill(0), ...Array(12).fill(1)];
    const s = split(ys, 90, 1);
    for (const g of [0, 1]) expect(s.test.filter((i) => ys[i] === g)).toHaveLength(MIN_TEST_PER_GROUP);
  });

  it('is seeded: the same configuration gives the same split; a different split is a different state', () => {
    const a = points(cfg('circles', { trainPct: 60 }));
    expect(points(cfg('circles', { trainPct: 60 })).test).toEqual(a.test);
    expect(points(cfg('circles', { trainPct: 70 })).test).not.toEqual(a.test);
    expect(dataKey(cfg('circles', { trainPct: 60 }))).not.toBe(dataKey(cfg('circles', { trainPct: 70 })));
  });
});

describe('noise', () => {
  it('four levels, None to High, growing', () => {
    expect(NOISE_IDS).toEqual(['none', 'low', 'moderate', 'high']);
    const f = NOISE_IDS.map((n) => NOISE[n].factor);
    expect(f[0]).toBe(0);
    for (let i = 1; i < f.length; i++) expect(f[i]).toBeGreaterThan(f[i - 1]);
  });

  it.each(DATASET_IDS)(
    '%s: moves the actual coordinates by seeded Gaussian noise; never changes a label',
    (id) => {
      const clean = points(id);
      let prevSpread = 0;
      for (const n of ['low', 'moderate', 'high'] as const) {
        const noisy = points(cfg(id, { noise: n }));
        expect(noisy.ys).toEqual(clean.ys); // no label flipping
        const d = noisy.xs.flatMap((p, i) => [p[0] - clean.xs[i][0], p[1] - clean.xs[i][1]]);
        const sd = Math.sqrt(d.reduce((s, v) => s + v * v, 0) / d.length);
        const want = NOISE[n].factor * DATASETS[id].gap;
        expect(sd).toBeGreaterThan(want * 0.8);
        expect(sd).toBeLessThan(want * 1.2);
        expect(sd).toBeGreaterThan(prevSpread);
        prevSpread = sd;
        expect(points(cfg(id, { noise: n })).xs).toEqual(noisy.xs); // seeded
      }
    },
  );

  it.each(DATASET_IDS)(
    '%s: one stable base sample; noise only moves it (same split, same frame at every level, ADR-141)',
    (id) => {
      const base = points(id);
      const levels = NOISE_IDS.map((n) => points(cfg(id, { noise: n })));
      for (const p of levels) {
        expect(p.xs.length).toBe(base.xs.length);
        expect(p.ys).toEqual(base.ys);
        expect(p.train).toEqual(base.train);
        expect(p.test).toEqual(base.test);
        // The chart's frame does not change with noise, so the moved points are seen moving, not rescaled.
        expect(p.bounds).toEqual(levels[0].bounds);
        for (const [x, y] of p.xs) {
          expect(x).toBeGreaterThanOrEqual(p.bounds[0]);
          expect(x).toBeLessThanOrEqual(p.bounds[1]);
          expect(y).toBeGreaterThanOrEqual(p.bounds[2]);
          expect(y).toBeLessThanOrEqual(p.bounds[3]);
        }
      }
      // The noise draws are the same scaled draws: each point moves in the same direction at every level.
      const dir = (p: (typeof levels)[number], i: number) =>
        Math.atan2(p.xs[i][1] - base.xs[i][1], p.xs[i][0] - base.xs[i][0]);
      for (let i = 0; i < base.xs.length; i++)
        expect(Math.abs(dir(levels[1], i) - dir(levels[3], i))).toBeLessThan(1e-6);
    },
  );

  it('more noise makes the groups overlap more (overlap measured on the actual points)', () => {
    const overlap = (n: 'none' | 'high') => {
      const p = points(cfg('moons', { noise: n }));
      return ambiguous(p, p.train).length;
    };
    expect(overlap('high')).toBeGreaterThan(overlap('none'));
  });
});

describe('arrangements', () => {
  it.each(DATASET_IDS)('%s: a new arrangement is genuinely new samples of the same pattern', (id) => {
    const a = points(cfg(id, { noise: 'low' }));
    const b = points(cfg(id, { noise: 'low', arrangement: 1 }));
    expect(b.xs).toHaveLength(a.xs.length);
    expect(b.ys.filter((y) => y === 1)).toHaveLength(a.ys.filter((y) => y === 1).length);
    const seen = new Set(a.xs.map(key));
    expect(b.xs.filter((p) => seen.has(key(p)))).toHaveLength(0);
    expect(b.test).toHaveLength(a.test.length); // same split proportions, its own split
    expect(dataKey(b.config)).not.toBe(dataKey(a.config));
  });
});

describe('new examples', () => {
  it.each(DATASET_IDS)('%s: from the pattern, balanced, never the training points, new each round', (id) => {
    const c = cfg(id, { noise: 'moderate' });
    const p = points(c);
    const all = new Set(p.xs.map(key));
    const a = newExamples(c, 0);
    expect(a.xs).toHaveLength(NEW_EXAMPLES);
    expect(a.ys.filter((y) => y === 1)).toHaveLength(NEW_EXAMPLES / 2);
    for (const q of a.xs) expect(all.has(key(q))).toBe(false);
    expect(newExamples(c, 1).xs).not.toEqual(a.xs);
    expect(newExamples(c, 0).xs).toEqual(a.xs);
    // The same noise as the data: a noisier setting spreads the examples further from the clean ones.
    const clean = newExamples(cfg(id), 0);
    const spread = (xs: [number, number][]) =>
      xs.reduce((s, q, i) => s + Math.hypot(q[0] - clean.xs[i][0], q[1] - clean.xs[i][1]), 0);
    expect(spread(a.xs)).toBeGreaterThan(0);
    expect(spread(newExamples(cfg(id, { noise: 'high' }), 0).xs)).toBeGreaterThan(spread(a.xs));
  });

  it('do not depend on any model (not chosen by confidence)', () => {
    const c = cfg('xor');
    const before = newExamples(c, 3);
    trainToStop(c, DEFAULT_HIDDEN);
    expect(newExamples(c, 3)).toEqual(before);
  });
});

/* ------------------------------------------------------------------ the network */

describe('the builder', () => {
  it('counts weights and biases', () => {
    expect(paramCount([])).toBe(3);
    expect(paramCount([L(4)])).toBe(17);
    expect(paramCount([8, 8])).toBe(105);
  });

  it('keeps the layer, neuron and size limits, with a plain reason', () => {
    expect(canChange([4, 4, 4, 4, 4], 'addLayer').why).toMatch(/5 layers/);
    expect(canChange([L(32)], 'addNeuron', 0).why).toMatch(/32 neurons/);
    expect(canChange([1], 'removeNeuron', 0)).toMatchObject({ ok: false });
    const four = [32, 32, 32, 32];
    expect(paramCount(four)).toBeLessThanOrEqual(LIMITS.params);
    expect(canChange(four, 'addLayer').why).toMatch(/as large as this experiment allows/);
  });
});

describe('activations', () => {
  it('Sigmoid (default), Tanh and ReLU, each with a short description', () => {
    expect(ACT_IDS).toEqual(['sigmoid', 'tanh', 'relu']);
    expect(DEFAULT_HIDDEN).toEqual([{ units: 4, act: 'sigmoid' }]);
    for (const a of ACT_IDS) expect(ACTS[a].describe.length).toBeLessThan(90);
    expect(activate('sigmoid', 0)).toBe(0.5);
    expect(activate('tanh', -1)).toBeCloseTo(-0.7616, 4);
    expect(activate('relu', -2)).toBe(0);
    expect(activate('relu', 2)).toBe(2);
  });

  it('each hidden layer uses its own activation in the engine; the output is always sigmoid', () => {
    const e = new Experiment(cfg('moons'), [L(5, 'tanh'), L(3, 'relu')], 1);
    const t = e.trace(points('moons').xs[0]);
    expect(t.layers.map((l) => l.a.length)).toEqual([5, 3, 1]);
    t.layers[0].z.forEach((z, j) => expect(t.layers[0].a[j]).toBeCloseTo(Math.tanh(z), 12));
    t.layers[1].z.forEach((z, j) => expect(t.layers[1].a[j]).toBeCloseTo(Math.max(0, z), 12));
    expect(t.layers[2].a[0]).toBeCloseTo(1 / (1 + Math.exp(-t.layers[2].z[0])), 12);
    // Parameter shapes: exactly the built architecture.
    expect(e.params().map((p) => [p.W.length, p.W[0].length, p.b.length])).toEqual([
      [2, 5, 5],
      [5, 3, 3],
      [3, 1, 1],
    ]);
  });

  it('a different activation is a different, untrained model', () => {
    const a = new Experiment(cfg('circles'), [L(4, 'sigmoid')], 3);
    const b = new Experiment(cfg('circles'), [L(4, 'tanh')], 3);
    expect(a.status.updates).toBe(0);
    expect(b.status.updates).toBe(0);
    expect(b.predictions()).not.toEqual(a.predictions());
  });

  it('inactive ReLU neurons are detected from the actual activations', () => {
    const e = new Experiment(cfg('xor'), [L(6, 'relu')], 2);
    const dead = e.inactive();
    for (const { layer, neuron } of dead)
      for (const i of e.pts.train) expect(e.trace(e.pts.xs[i]).layers[layer].a[neuron]).toBe(0);
    expect(new Experiment(cfg('xor'), [L(6, 'tanh')], 2).inactive()).toEqual([]);
  });
});

describe('learning rate', () => {
  it('a range chosen by experiment, default 0.03', () => {
    expect([...LEARNING_RATES]).toEqual([0.003, 0.01, 0.03, 0.1, 0.3]);
    expect(DEFAULT_LR).toBe(0.03);
  });

  it('the first update’s parameter change is scaled by the learning rate (Adam’s first step is ±lr)', () => {
    for (const lr of [0.003, 0.3]) {
      const e = new Experiment(cfg('xor'), DEFAULT_HIDDEN, 1, lr);
      const before = e.params();
      e.update();
      const u = e.lastUpdate!;
      const after = e.params();
      u[0].dW.forEach((row, i) =>
        row.forEach((d, j) => {
          expect(after[0].W[i][j] - before[0].W[i][j]).toBeCloseTo(d, 12);
          if (Math.abs(u[0].gradW[i][j]) > 1e-6) {
            expect(Math.abs(d)).toBeCloseTo(lr, 4);
            expect(Math.sign(d)).toBe(-Math.sign(u[0].gradW[i][j]));
          }
        }),
      );
    }
  });

  it('a very small rate learns slowly; the default learns XOR', () => {
    const slow = new Experiment(cfg('xor'), DEFAULT_HIDDEN, 1, 0.003);
    const mid = new Experiment(cfg('xor'), DEFAULT_HIDDEN, 1, 0.03);
    for (let i = 0; i < 100; i++) {
      slow.update();
      mid.update();
    }
    expect(mid.status.loss).toBeLessThan(slow.status.loss);
    expect(trainToStop('xor', DEFAULT_HIDDEN).outcome).toBe('learned');
  });
});

/* ------------------------------------------------------------------ training */

describe('train and test loss, epochs', () => {
  it('epoch 0 is the untrained network; each update is one epoch (one pass over every training point)', () => {
    const e = new Experiment(cfg('circles'), DEFAULT_HIDDEN, 1);
    expect(e.history).toEqual([{ epoch: 0, train: e.status.loss, test: e.status.testLoss }]);
    for (let i = 0; i < 7; i++) e.update();
    expect(e.status.updates).toBe(7);
    expect(e.history.map((h) => h.epoch)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
  });

  it('training loss is measured on the training points, test loss on the test points', () => {
    const e = new Experiment(cfg('moons', { noise: 'moderate', trainPct: 70 }), [L(6)], 2);
    for (let i = 0; i < 40; i++) e.update();
    const p = e.pts;
    const bce = (idx: number[]) => {
      const q = e.predictAt(idx.map((i) => p.xs[i]));
      return (
        -idx.reduce((s, i, k) => {
          const y = p.ys[i];
          const v = Math.min(1 - 1e-7, Math.max(1e-7, q[k]));
          return s + y * Math.log(v) + (1 - y) * Math.log(1 - v);
        }, 0) / idx.length
      );
    };
    expect(e.status.loss).toBeCloseTo(bce(p.train), 5);
    expect(e.status.testLoss).toBeCloseTo(bce(p.test), 5);
    expect(e.status.loss).not.toBeCloseTo(e.status.testLoss, 3);
  });

  it('the test points never influence training: changing their labels changes nothing in training', () => {
    const run = (flip: boolean) => {
      const e = new Experiment(cfg('circles'), DEFAULT_HIDDEN, 4);
      const t = e.pts.data.test!.ys.data as Float64Array;
      const orig = Array.from(t);
      if (flip) for (let i = 0; i < t.length; i++) t[i] = 1 - t[i];
      try {
        for (let i = 0; i < 20; i++) e.update();
        return e.history.map((h) => h.train);
      } finally {
        orig.forEach((v, i) => (t[i] = v));
      }
    };
    expect(run(true)).toEqual(run(false));
  });

  it('wrong points are counted separately for training and test points', () => {
    const { e } = trainToStop(cfg('moons', { noise: 'high' }), [L(4)]);
    const p = e.predictions();
    const off = (i: number) => p[i] >= 0.5 !== e.pts.ys[i] >= 0.5;
    expect(e.status.wrong).toEqual(e.pts.train.filter(off));
    expect(e.status.testWrong).toEqual(e.pts.test.filter(off));
  });
});

describe('stopping and sessions', () => {
  it('the default network learns linear, XOR and circles; moons needs more', () => {
    for (const d of ['linear', 'xor', 'circles'] as const)
      expect(trainToStop(d, DEFAULT_HIDDEN).outcome, d).toBe('learned');
    expect(trainToStop('moons', DEFAULT_HIDDEN).outcome).toBe('stuck');
    expect(trainToStop('moons', [L(8)]).outcome).toBe('learned');
    expect(trainToStop('moons', [L(4, 'tanh')]).outcome).toBe('learned');
  });

  it('Spiral: two layers of 16 learn it', () => {
    expect(trainToStop('spiral', [L(16), L(16)]).outcome).toBe('learned');
  });

  it('the rule itself: settled, stalled, the session limit; continuing after learning does not stop at once', () => {
    let o: Outcome | null = null;
    const s1 = new Stopper();
    for (let i = 0; i < STOP.settle && !o; i++) o = s1.next({ loss: 0.01, wrong: [] });
    expect(o).toBe('learned');

    const s2 = new Stopper();
    let n = 0;
    o = null;
    while (!o) {
      o = s2.next({ loss: 0.5, wrong: [1, 2] });
      n++;
    }
    expect(o).toBe('stuck');
    expect(n).toBe(STOP.patience + 1);

    const s3 = new Stopper();
    n = 0;
    o = null;
    while (!o) o = s3.next({ loss: Math.pow(0.98, n++), wrong: [1] });
    expect(o).toBe('limit');
    expect(n).toBe(STOP.maxUpdates);

    const s4 = new Stopper({ settles: false });
    n = 0;
    o = null;
    while (!o) {
      o = s4.next({ loss: n < 100 ? Math.pow(0.97, n) : 0.05, wrong: [] });
      n++;
    }
    expect(o).toBe('stuck');
    expect(n).toBeGreaterThan(STOP.settle);
  });

  it('continuing keeps the same model: epochs, history and parameters carry on from where they were', () => {
    const { e } = trainToStop('xor', DEFAULT_HIDDEN);
    const n = e.status.updates;
    const params = JSON.stringify(e.params());
    const s = new Stopper({ settles: false });
    let o: Outcome | null = null;
    while (!o) o = s.next(e.update());
    expect(e.history[n].epoch).toBe(n);
    expect(e.history).toHaveLength(e.status.updates + 1);
    expect(e.status.updates).toBeGreaterThan(n);
    expect(JSON.stringify(e.params())).not.toBe(params);
    expect(e.status.wrong).toHaveLength(0);
  });

  it('training is deterministic: the same seed and settings replay exactly (speed only changes presentation)', () => {
    const run = () => {
      const e = new Experiment(cfg('circles', { noise: 'low' }), [L(5, 'tanh')], 9, 0.1);
      for (let i = 0; i < 25; i++) e.update();
      return e.history;
    };
    expect(run()).toEqual(run());
  });
});

/* ------------------------------------------------------------------ predictions, traces and the inspector */

describe('predictions and calculation traces', () => {
  it('a point’s prediction agrees with the grid and with the trace; predicting changes nothing', () => {
    const e = new Experiment(cfg('circles'), [L(6, 'tanh'), L(3)], 2);
    for (let i = 0; i < 30; i++) e.update();
    const before = e.predictions();
    const xy: [number, number] = [0.31, -0.42];
    const [p] = e.predictAt([xy]);
    expect(e.trace(xy).layers.at(-1)!.a[0]).toBeCloseTo(p, 12);
    expect(e.predictions()).toEqual(before);
    expect(e.status.updates).toBe(30);
    expect(e.pts.train.length + e.pts.test.length).toBe(POINTS); // never added to the data
    const g = e.grid(4);
    const [x0, x1, y0, y1] = g.bounds;
    const cell: [number, number] = [x0 + (x1 - x0) * (1.5 / 4), y0 + (y1 - y0) * (2.5 / 4)];
    expect(g.values[2 * 4 + 1]).toBeCloseTo(e.predictAt([cell])[0], 12);
  });

  it('every neuron’s z is Σ w·a + b of the previous layer’s activations, exactly as the inspector writes it', () => {
    const e = new Experiment(cfg('moons'), [L(4, 'relu'), L(3, 'tanh')], 5);
    for (let i = 0; i < 10; i++) e.update();
    const xy = e.pts.xs[7];
    const t = e.trace(xy);
    const P = e.params();
    let prev: number[] = [...xy];
    t.layers.forEach((layer, c) => {
      layer.z.forEach((z, j) => {
        const sum = prev.reduce((s, a, i) => s + P[c].W[i][j] * a, 0) + P[c].b[j];
        expect(z).toBeCloseTo(sum, 10);
      });
      prev = layer.a;
    });
  });

  it('the last update’s gradients and changes are the engine’s record of that update', () => {
    const e = new Experiment(cfg('xor'), [L(3)], 1);
    expect(e.lastUpdate).toBeNull();
    e.update();
    const before = e.params();
    e.update();
    const after = e.params();
    e.lastUpdate!.forEach((u, c) => {
      u.dB.forEach((d, j) => expect(after[c].b[j] - before[c].b[j]).toBeCloseTo(d, 12));
      u.dW.forEach((row, i) =>
        row.forEach((d, j) => expect(after[c].W[i][j] - before[c].W[i][j]).toBeCloseTo(d, 12)),
      );
    });
  });

  it('the inspector shows the actual numbers, compactly: a few terms, z, a, and the last update', () => {
    const hidden = [L(6)];
    const e = new Experiment(cfg('circles'), hidden, 3);
    for (let i = 0; i < 5; i++) e.update();
    const xy = e.pts.xs[0];
    const t = e.trace(xy);
    const P = e.params();
    const props = {
      hidden,
      params: P,
      trace: t,
      update: e.lastUpdate,
      lr: e.lr,
      onSelect: () => {},
      onClose: () => {},
      following: 'For the followed point',
    };
    const out = renderToStaticMarkup(
      createElement(Inspector, { ...props, sel: { kind: 'neuron', col: 2, j: 0 } }),
    );
    expect(out).toContain(`data-value="fx-insp-z">${fmt(t.layers[1].z[0])}<`);
    expect(out).toContain(`data-value="fx-insp-a">${fmt(t.layers[1].a[0])}<`);
    expect(out).toContain('3 more terms'); // 6 inputs: three shown, the rest summed — never a table
    expect(out).not.toMatch(/<table/);
    expect(out).toContain(fmt(e.lastUpdate![1].gradB[0]));
    const edge = renderToStaticMarkup(
      createElement(Inspector, { ...props, sel: { kind: 'edge', col: 1, i: 1, j: 2 } }),
    );
    expect(edge).toContain(`data-value="fx-insp-w">${fmt(P[0].W[1][2])}<`);
    expect(edge).toContain(fmt(P[0].W[1][2] * xy[1]));
    expect(edge).toContain(fmt(e.lastUpdate![0].dW[1][2]));
  });

  it('numbers are written compactly: three decimals, tiny values in scientific notation', () => {
    expect(fmt(0)).toBe('0');
    expect(fmt(-1.23456)).toBe('−1.235');
    expect(fmt(6.2e-10)).toBe('6.2×10⁻¹⁰');
  });

  it('only a few connections are highlighted as changed most, more for larger networks (never all)', () => {
    expect(highlightCount(8)).toBe(3);
    expect(highlightCount(1000)).toBe(24);
    const e = new Experiment(cfg('xor'), [L(8), L(8)], 1);
    e.update();
    const m = mostChanged(e.lastUpdate);
    expect(m).toHaveLength(highlightCount(2 * 8 + 8 * 8 + 8));
    const all = e.lastUpdate!.flatMap((u) => u.dW.flat().map(Math.abs));
    const least = Math.min(...m.map((x) => Math.abs(x.d)));
    expect(all.filter((v) => v > least).length).toBeLessThan(m.length);
  });
});

/* ------------------------------------------------------------------ snapshots and comparison */

describe('snapshots and comparison', () => {
  const res = 8;

  it('an untrained model is never kept, so there is nothing to compare against', () => {
    const s = new Snapshots();
    const e = new Experiment(cfg('xor'), DEFAULT_HIDDEN, 1);
    expect(s.keep(e, res)).toBe(false);
    expect(s.keep(null, res)).toBe(false);
    expect(s.previous(new Experiment(cfg('xor'), [L(5)], 2))).toBeUndefined();
  });

  it('a trained model is kept and offered for the next model on the same data — never for itself', () => {
    const s = new Snapshots();
    const { e } = trainToStop('xor', DEFAULT_HIDDEN);
    expect(s.keep(e, res)).toBe(true);
    expect(s.previous(e)).toBeUndefined();
    const next = new Experiment(cfg('xor'), [L(5)], 2);
    expect(s.previous(next)!.exp).toBe(e);
    expect(s.previous(next)!.grid.values).toEqual(e.grid(res).values);
  });

  it('a model on different data (split, noise, arrangement) is never offered as an architecture comparison', () => {
    const s = new Snapshots();
    const { e } = trainToStop('xor', DEFAULT_HIDDEN);
    s.keep(e, res);
    for (const o of [{ trainPct: 70 }, { noise: 'low' as const }, { arrangement: 1 }])
      expect(s.previous(new Experiment(cfg('xor', o), DEFAULT_HIDDEN, 2))).toBeUndefined();
    expect(s.previous(new Experiment(cfg('circles'), DEFAULT_HIDDEN, 2))).toBeUndefined();
  });

  it('the kept model is a separate snapshot: training the new model does not change it', () => {
    const s = new Snapshots();
    const { e } = trainToStop('circles', DEFAULT_HIDDEN);
    s.keep(e, res);
    const p = e.predictions();
    const next = new Experiment(cfg('circles'), [L(6)], 2);
    for (let i = 0; i < 20; i++) next.update();
    expect(s.previous(next)!.exp.predictions()).toEqual(p);
  });

  it('keeps at most four arrangements, dropping the oldest', () => {
    const s = new Snapshots(4);
    for (let a = 0; a < 6; a++) {
      const e = new Experiment(cfg('linear', { arrangement: a }), DEFAULT_HIDDEN, 1);
      e.update();
      s.keep(e, res);
    }
    expect(s.size).toBe(4);
    expect(s.previous(new Experiment(cfg('linear', { arrangement: 0 }), DEFAULT_HIDDEN, 1))).toBeUndefined();
    expect(s.previous(new Experiment(cfg('linear', { arrangement: 5 }), DEFAULT_HIDDEN, 1))).toBeDefined();
  });

  it('the comparison reads the real results: points fixed and broken, and what changed', () => {
    const before = trainToStop('moons', DEFAULT_HIDDEN).e;
    const after = trainToStop('moons', [L(8)], 2).e;
    const c = compare(
      {
        hidden: before.hidden,
        lr: before.lr,
        wrong: before.status.wrong,
        testWrong: before.status.testWrong,
      },
      { hidden: after.hidden, lr: after.lr, wrong: after.status.wrong, testWrong: after.status.testWrong },
      'moons',
      POINTS,
    );
    expect(c.fixed).toEqual(before.status.wrong.filter((i) => !after.status.wrong.includes(i)));
    expect(c.verdict).toBe('better');
    expect(c.change).toBe('one layer of 4 neurons → one layer of 8 neurons');
    expect(c.feedback.text).toMatch(/Look at how the boundary has changed/);
  });

  it('describes activation and learning-rate changes, and says when nothing much changed', () => {
    const a = { hidden: [L(4)], lr: 0.03, wrong: [1, 2], testWrong: [] };
    const tanh = compare(a, { ...a, hidden: [L(4, 'tanh')] }, 'xor', POINTS);
    expect(tanh.change).toMatch(/Sigmoid → Tanh/);
    expect(tanh.verdict).toBe('similar');
    expect(tanh.feedback.text).toMatch(/didn't make much difference/);
    expect(compare(a, { ...a, lr: 0.1 }, 'xor', POINTS).change).toBe('learning rate 0.03 → 0.1');
    const perfect = { hidden: [L(4)], lr: 0.03, wrong: [], testWrong: [] };
    expect(compare(perfect, { ...perfect, hidden: [L(5)] }, 'xor', POINTS).feedback.tip).toMatch(
      /Both models classify every point correctly/,
    );
  });

  it('a worse result is said plainly, and a bigger network is not assumed better', () => {
    const c = compare(
      { hidden: [L(4)], lr: 0.03, wrong: [1], testWrong: [] },
      { hidden: [L(16), L(16)], lr: 0.03, wrong: [1, 2, 3, 4, 5, 6], testWrong: [7] },
      'moons',
      POINTS,
    );
    expect(c.verdict).toBe('worse');
    expect(c.broke).toEqual([2, 3, 4, 5, 6]);
    expect(c.feedback.tip).toMatch(/Bigger isn’t always better/);
  });
});

/* ------------------------------------------------------------------ feedback */

describe('feedback follows the evidence', () => {
  it('stopped by the learner', () => {
    const f = afterTraining(evidence({ outcome: 'stopped', wrong: 3 }));
    expect(f.text).toMatch(/You stopped training/);
    expect(f.tip).toMatch(/Continue training/);
  });

  it('learned', () => {
    const f = afterTraining(evidence({ outcome: 'learned', wrong: 0, dataset: 'xor' }));
    expect(f.tone).toBe('learned');
    expect(f.text).toMatch(/four-corner pattern/);
  });

  it('still improving at the session limit: offers to continue', () => {
    const f = afterTraining(evidence({ outcome: 'limit', wrong: 10, startWrong: 40 }));
    expect(f.tone).toBe('progress');
    expect(f.text).toMatch(/from 40 to 10 training points/);
    expect(f.text).not.toMatch(/test/i);
    expect(f.tip).toMatch(/Continue training/);
  });

  it('overlapping groups: blames the data, not the network, and suggests less noise', () => {
    const f = afterTraining(evidence({ wrong: 10, ambiguous: 8 }));
    expect(f.text).toMatch(/sit right among points of the other group/);
    expect(f.tip).toMatch(/less noise/);
    expect(f.tip).not.toMatch(/more neurons/);
  });

  it('overfitting: test loss rising while training loss falls', () => {
    const h: LossPoint[] = Array.from({ length: 400 }, (_, epoch) => ({
      epoch,
      train: 0.6 * Math.exp(-epoch / 60),
      test: epoch < 100 ? 0.6 - epoch * 0.002 : 0.4 + (epoch - 100) * 0.003,
    }));
    expect(overfitting(h)).toBe(true);
    expect(overfitting(flatHistory(400))).toBe(false);
    const f = afterTraining(evidence({ history: h, wrong: 12 }));
    expect(f.text).toMatch(/test loss has been rising/);
  });

  it('a large learning rate with a jumpy loss: suggests a smaller one', () => {
    const h: LossPoint[] = Array.from({ length: 300 }, (_, epoch) => ({
      epoch,
      train: 0.4 + (epoch % 2 ? 0.1 : 0),
      test: 0.45,
    }));
    expect(jumpy(h)).toBe(true);
    expect(jumpy(flatHistory(300))).toBe(false);
    const f = afterTraining(evidence({ lr: 0.3, history: h }));
    expect(f.tip).toMatch(/smaller learning rate/);
  });

  it('a very small learning rate on a plateau: suggests a larger one', () => {
    const f = afterTraining(evidence({ lr: 0.003, loss: 0.6 }));
    expect(f.tip).toMatch(/larger learning rate/);
  });

  it('inactive ReLU neurons: explains, and suggests a fresh start or another activation', () => {
    const f = afterTraining(evidence({ hidden: [L(6, 'relu')], inactive: 3 }));
    expect(f.text).toMatch(/3 of its ReLU neurons output 0/);
    expect(f.tip).toMatch(/tanh or sigmoid/);
  });

  it('no hidden layer on a curved pattern: explains the straight line', () => {
    const f = afterTraining(evidence({ hidden: [], dataset: 'xor' }));
    expect(f.text).toMatch(/straight line/);
    expect(f.tip).toMatch(/Add a layer/);
  });

  it('few neurons: suggests more; a large network that stalls is not told to grow', () => {
    expect(afterTraining(evidence({ hidden: [L(2)] })).tip).toMatch(/more neurons/);
    const big = afterTraining(evidence({ hidden: [L(16), L(16)] }));
    expect(big.tip).not.toMatch(/more neurons/);
    expect(big.tip).toMatch(/Start over/);
  });

  it('describes networks in words', () => {
    expect(describeNet([])).toBe('no hidden layer');
    expect(describeNet([L(4)])).toBe('one layer of 4 neurons');
  });
});

describe('comparison wording when several settings change', () => {
  it('names every change, and does not credit one of them alone', () => {
    const a = { hidden: [L(4)], lr: 0.03, wrong: [], testWrong: [3] };
    const c = compare(a, { ...a, hidden: [L(8, 'tanh')], testWrong: [] }, 'moons', POINTS);
    expect(c.change).toBe('one layer of 4 neurons → one layer of 8 neurons; Sigmoid → Tanh');
    expect(c.feedback.text).toMatch(/^Interesting! Changing several settings at once/);
    expect(c.feedback.tip).toMatch(/Both models put every training point on the correct side/);
  });
});

/* ------------------------------------------------------------------ ADR-139 */

describe('earlier epochs are restored exactly (ADR-139)', () => {
  const same = (a: ModelState, b: ModelState) =>
    [...a.weights].every(([k, w]) => {
      const v = b.weights.get(k)!;
      return w.data.length === v.data.length && w.data.every((x, i) => x === v.data[i]);
    });

  it('every epoch’s parameters, predictions and wrong points equal a fresh run stopped there', () => {
    const d = defaultData('moons');
    const e = new Experiment(d, [{ units: 5, act: 'tanh' }], 3, 0.1);
    for (let i = 0; i < 30; i++) e.update();
    for (const n of [0, 1, 7, 18, 29, 30]) {
      const ref = new Experiment(d, [{ units: 5, act: 'tanh' }], 3, 0.1);
      for (let i = 0; i < n; i++) ref.update();
      const at = e.at(n);
      expect(at.epoch).toBe(n);
      expect(same(at, ref.latest())).toBe(true);
      expect(at.judge()).toEqual({ wrong: ref.status.wrong, testWrong: ref.status.testWrong });
      expect(at.update).toEqual(ref.lastUpdate);
    }
  });

  it('viewing an earlier epoch never changes the model', () => {
    const e = new Experiment(defaultData('xor'), [{ units: 4, act: 'sigmoid' }], 1);
    for (let i = 0; i < 12; i++) e.update();
    const before = e.params();
    e.at(3).grid(20);
    e.at(9).predictions();
    expect(e.status.updates).toBe(12);
    expect(e.params()).toEqual(before);
    e.update();
    const ref = new Experiment(defaultData('xor'), [{ units: 4, act: 'sigmoid' }], 1);
    for (let i = 0; i < 13; i++) ref.update();
    expect(e.params()).toEqual(ref.params());
  });

  it('long runs keep a bounded number of checkpoints and still restore any epoch exactly', () => {
    const d = defaultData('circles');
    const h = [
      { units: 32, act: 'relu' as const },
      { units: 32, act: 'relu' as const },
    ];
    const e = new Experiment(d, h, 2);
    for (let i = 0; i < 160; i++) e.update();
    const info = e.historyInfo();
    expect(info.kept).toBeLessThanOrEqual(161);
    const ref = new Experiment(d, h, 2);
    for (let i = 0; i < 101; i++) ref.update();
    expect(same(e.at(101), ref.latest())).toBe(true);
  });
});

describe('execution trace queries (ADR-139)', () => {
  const record = async (epochs: number) => {
    const { TraceStore } = await import('../../src/core/npm/store');
    const { storeSource } = await import('../../src/core/npm/source');
    const e = new Experiment(defaultData('xor'), [{ units: 3, act: 'relu' }], 4);
    for (let i = 0; i < epochs; i++) e.update();
    const rows = e.pts.train;
    const { store } = TraceStore.generate(
      { ...e.config(), epochs },
      {
        name: 'xor',
        xs: Tensor.from(
          [rows.length, 2],
          rows.flatMap((i) => e.pts.xs[i]),
        ),
        ys: Tensor.from(
          [rows.length, 1],
          rows.map((i) => e.pts.ys[i]),
        ),
      },
    );
    return { e, src: storeSource(store) };
  };

  it('the recorded trace ends with exactly the page’s parameters, and every epoch start with that epoch’s', async () => {
    const { reconstructState } = await import('../../src/core/npm/state');
    const { e, src } = await record(6);
    for (const n of [1, 3, 6]) {
      const st = reconstructState(src, src.header.epochStarts[n] - 1);
      for (const [k, v] of Object.entries(st.params))
        expect(Array.from(v.value.data)).toEqual(Array.from(e.at(n).weights.get(k)!.data));
    }
  });

  it('queries by epoch, layer, stage, operation and text return the matching recorded instructions', async () => {
    const { runQuery } = await import('../../src/views/trace/scan');
    const { e, src } = await record(3);
    const n = e.pts.train.length;
    const acts = runQuery(src, { epoch: 1, layer: 'L1', kind: 'ACTIVATE' }, 0, 500);
    expect(acts.total).toBe(n);
    expect(acts.instructions.every((i) => i.path.epoch === 1 && i.path.layer === 'L1')).toBe(true);
    const back = runQuery(src, { epoch: 2, phase: 'backward' }, 0, 10);
    expect(back.instructions).toHaveLength(10);
    expect(back.total).toBeGreaterThan(n);
    expect(
      runQuery(src, { text: 'relu' }, 0, 5).instructions.every((i) => /relu/i.test(i.symbolic + i.kind)),
    ).toBe(true);
    expect(runQuery(src, { text: 'no such formula' }).total).toBe(0);
  });

  it('questions are answered from the trace, each instruction listed once', async () => {
    const { ask } = await import('../../src/views/trace/scan');
    const { src } = await record(4);
    const a = ask(src, 'largest-loss', 2);
    expect(a.text).toMatch(/In epoch 3, training example \d+ had the largest loss/);
    expect(new Set(a.ids).size).toBe(a.ids.length);
    expect(a.instructions.every((i) => i.path.epoch === 2)).toBe(true);
    const m = ask(src, 'most-changed', 3);
    expect(m.text).toMatch(/changed most/);
    expect(m.instructions.map((i) => i.kind)).toEqual(['GRAD_ACCUMULATE', 'COMPUTE_UPDATE', 'APPLY_UPDATE']);
  });

  it('positions read as epoch, example, stage and layer', async () => {
    const { position } = await import('../../src/learn/final/TracePanel');
    const { src } = await record(2);
    const ins = src
      .range(src.header.epochStarts[1], src.header.epochStarts[1] + 40)
      .find((i) => i.kind === 'ACTIVATE')!;
    expect(position(ins, 2, 120)).toBe('Epoch 2 · example 1 of 120 · forward pass · layer 1');
    expect(position(src.get(0), 2, 120)).toBe('Before training · starting values · layer 1');
  });
});

describe('testing wording (ADR-139)', () => {
  it('a point’s percentage is the predicted group’s estimated probability, never called accuracy', async () => {
    const { estimate, ESTIMATE_NOTE, GENERATE_HELP } = await import('../../src/learn/final/copy');
    expect(estimate(0.993)).toBe('Group B — estimated probability 99%');
    expect(estimate(0.2)).toBe('Group A — estimated probability 80%');
    expect(ESTIMATE_NOTE).toMatch(/not a guarantee/);
    expect(`${estimate(0.7)} ${ESTIMATE_NOTE}`).toMatch(/not its accuracy/);
    expect(GENERATE_HELP).toBe('Create fresh points with the same pattern and data settings.');
  });
});
