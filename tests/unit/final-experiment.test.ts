/**
 * The final experiment, "Build and train your own neural network" (ADR-136, redesigned in ADR-137): the datasets
 * (with Spiral), the builder's limits, the learner's network in the engine, test and new points, the stopping rule
 * in sessions, and the feedback — all checked against real engine runs.
 */
import { describe, expect, it } from 'vitest';
import { moons, twoSpirals } from '../../src/core/engine/datasets';
import {
  afterTraining,
  closeEnough,
  compare,
  describeNet,
  type Evidence,
} from '../../src/learn/final/feedback';
import {
  DATASETS,
  DATASET_IDS,
  Experiment,
  LIMITS,
  POINTS,
  SPIRAL_POINTS,
  STEP_SIZES,
  STOP,
  Stopper,
  UNSEEN_POINTS,
  ambiguous,
  canChange,
  paramCount,
  points,
  unseen,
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

const evidence = (o: Partial<Evidence>): Evidence => ({
  dataset: 'circles',
  hidden: [2],
  outcome: 'stuck',
  wrong: 16,
  total: 120,
  ambiguous: 0,
  continued: false,
  startWrong: 60,
  startLoss: 0.7,
  loss: 0.3,
  ...o,
});

describe('datasets', () => {
  it('five patterns, Spiral last', () => {
    expect(DATASET_IDS).toEqual(['linear', 'xor', 'circles', 'moons', 'spiral']);
  });

  it.each(DATASET_IDS)('%s: two balanced groups of points, inside the drawn square', (id) => {
    const p = points(id);
    const n = id === 'spiral' ? SPIRAL_POINTS : POINTS;
    expect(p.xs).toHaveLength(n);
    expect(new Set(p.ys)).toEqual(new Set([0, 1]));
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

  it('the training points are the generator’s own, with the fixed seed, the same every time', () => {
    for (const id of DATASET_IDS) {
      const d = DATASETS[id].make(DATASETS[id].seed);
      expect(Array.from(points(id).data.xs.data)).toEqual(Array.from(d.xs.data));
    }
  });

  it('the patterns are what their names say', () => {
    const c = points('circles');
    const mean = (g: number) => {
      const idx = c.ys.map((y, i) => (y === g ? i : -1)).filter((i) => i >= 0);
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

  it('Spiral: two arms winding 1.5 turns, scaled like the other sets, seeded', () => {
    const s = points('spiral');
    for (const [x, y] of s.xs) expect(Math.hypot(x, y)).toBeLessThan(1.4);
    // Along each arm the angle grows with the radius: unwrap the angles of one arm sorted by radius.
    for (const g of [0, 1]) {
      const arm = s.xs.filter((_, i) => s.ys[i] === g).sort((a, b) => Math.hypot(...a) - Math.hypot(...b));
      let turn = 0;
      for (let i = 1; i < arm.length; i++) {
        let d = Math.atan2(arm[i][1], arm[i][0]) - Math.atan2(arm[i - 1][1], arm[i - 1][0]);
        while (d > Math.PI) d -= 2 * Math.PI;
        while (d < -Math.PI) d += 2 * Math.PI;
        turn += d;
      }
      expect(turn / (2 * Math.PI)).toBeGreaterThan(1.1);
    }
    expect(Array.from(twoSpirals(40, 3).xs.data)).toEqual(Array.from(twoSpirals(40, 3).xs.data));
    expect(Array.from(twoSpirals(40, 3).xs.data)).not.toEqual(Array.from(twoSpirals(40, 4).xs.data));
    expect(Array.from(moons(50, 3).xs.data)).toEqual(Array.from(moons(50, 3).xs.data));
  });

  it('new points: the same pattern, never the training points, different each round', () => {
    for (const id of DATASET_IDS) {
      const train = new Set(points(id).xs.map((p) => p.join(',')));
      const a = unseen(id, 0);
      expect(a.xs).toHaveLength(UNSEEN_POINTS);
      expect(new Set(a.ys)).toEqual(new Set([0, 1]));
      for (const p of a.xs) expect(train.has(p.join(','))).toBe(false);
      expect(unseen(id, 1).xs).not.toEqual(a.xs);
      expect(unseen(id, 0).xs).toEqual(a.xs);
    }
  });

  it('overlapping points: a point surrounded by the other group counts; one among its own does not', () => {
    const p = points('linear');
    // A point in the middle of group B's cluster, labelled as group A.
    const bi = p.ys.findIndex((y) => y === 1);
    const fake = { ...p, xs: [...p.xs, p.xs[bi]], ys: [...p.ys, 0] };
    expect(ambiguous(fake, [fake.xs.length - 1])).toEqual([fake.xs.length - 1]);
    expect(ambiguous(p, [bi])).toEqual([]);
  });
});

describe('the builder', () => {
  it('counts weights and biases', () => {
    expect(paramCount([])).toBe(3);
    expect(paramCount([4])).toBe(17);
    expect(paramCount([8, 8])).toBe(105);
  });

  it('enforces the layer, neuron and size limits, with a plain reason', () => {
    const five = [4, 4, 4, 4, 4];
    expect(canChange(five, 'addLayer').why).toMatch(/5 layers/);
    expect(canChange([32], 'addNeuron', 0).why).toMatch(/32 neurons/);
    expect(canChange([1], 'removeNeuron', 0)).toMatchObject({ ok: false });
    expect(canChange([1], 'removeLayer', 0)).toMatchObject({ ok: true });
    const four = [32, 32, 32, 32];
    expect(paramCount(four)).toBeLessThanOrEqual(LIMITS.params);
    expect(paramCount([...four, 4])).toBeGreaterThan(LIMITS.params);
    expect(canChange(four, 'addLayer').why).toMatch(/as large as this experiment allows/);
  });
});

describe("the learner's network in the engine", () => {
  it('has exactly the architecture that was built', () => {
    const e = new Experiment('moons', [5, 3], 1);
    const params = (
      e as unknown as { session: { parameters(): ReadonlyMap<string, { shape: number[] }> } }
    ).session.parameters();
    expect(Array.from(params.values(), (p) => p.shape.join('x')).sort()).toEqual([
      '1',
      '2x5',
      '3',
      '3x1',
      '5',
      '5x3',
    ]);
  });

  it('a new network is untrained: its initial predictions, no update made', () => {
    const e = new Experiment('spiral', [8, 8], 4);
    expect(e.status.updates).toBe(0);
    const again = new Experiment('spiral', [8, 8], 4);
    expect(e.predictions()).toEqual(again.predictions()); // nothing but the seeded initial parameters
    expect(e.grid(20).values).toEqual(again.grid(20).values);
    expect(new Experiment('spiral', [8, 8], 5).predictions()).not.toEqual(e.predictions());
  });

  it('predictions at any point agree with the grid and the training predictions, and change nothing', () => {
    const e = new Experiment('circles', [6], 2);
    for (let i = 0; i < 30; i++) e.update();
    const p = points('circles');
    expect(e.predictAt(p.xs)).toEqual(e.predictions());
    const before = e.predictions();
    const probe = e.predictAt([
      [0, 0],
      [1, 1],
    ]);
    expect(probe).toHaveLength(2);
    expect(e.predictions()).toEqual(before);
    expect(e.status.updates).toBe(30);
    expect(points('circles').xs).toHaveLength(POINTS); // never added to the training points
  });

  it('an update changes the predictions and lowers the loss', () => {
    const e = new Experiment('circles', [8], 3);
    const before = e.predictions();
    const l0 = e.status.loss;
    for (let i = 0; i < 20; i++) e.update();
    expect(e.predictions()).not.toEqual(before);
    expect(e.status.loss).toBeLessThan(l0);
  });

  it('the adjustment size changes training, and continues the same network', () => {
    const run = (step: 'smaller' | 'larger') => {
      const e = new Experiment('moons', [4], 1, step);
      for (let i = 0; i < 30; i++) e.update();
      return e.status.loss;
    };
    expect(run('larger')).toBeLessThan(run('smaller'));
    expect(STEP_SIZES.smaller.lr).toBeLessThan(STEP_SIZES.balanced.lr);
    const e = new Experiment('moons', [4], 1);
    for (let i = 0; i < 10; i++) e.update();
    const before = e.predictions();
    e.setStep('smaller');
    expect(e.predictions()).toEqual(before);
  });
});

describe('training stops for real reasons', () => {
  it('a capable network learns every dataset, Spiral included', () => {
    for (const d of DATASET_IDS) {
      const { outcome, e } = trainToStop(d, d === 'spiral' ? [16, 16] : [8, 8]);
      expect(outcome, d).toBe('learned');
      expect(e.status.wrong, d).toHaveLength(0);
    }
  });

  it('too little flexibility stops improving: no hidden layer on XOR; two neurons on circles and moons; four on Spiral', () => {
    expect(trainToStop('xor', []).outcome).toBe('stuck');
    expect(trainToStop('xor', [4]).outcome).toBe('learned');
    for (const d of ['circles', 'moons'] as const) {
      expect(trainToStop(d, [2]).outcome, d).toBe('stuck');
      expect(trainToStop(d, [4]).outcome, d).toBe('learned');
    }
    const s = trainToStop('spiral', [4]);
    expect(s.outcome).toBe('stuck');
    expect(s.e.status.wrong.length).toBeGreaterThan(5);
    expect(trainToStop('spiral', [16]).outcome).toBe('learned');
  });

  it('Spiral with 8 neurons depends on the starting connections: one start learns, another gets stuck', () => {
    expect(trainToStop('spiral', [8], 1).outcome).toBe('learned');
    expect(trainToStop('spiral', [8], 2).outcome).toBe('stuck');
  });

  it('a trained network generalises to new points from the pattern', () => {
    const { e } = trainToStop('spiral', [16, 16]);
    const u = unseen('spiral', 0);
    const p = e.predictAt(u.xs);
    const wrong = p.filter((q, i) => q >= 0.5 !== u.ys[i] >= 0.5).length;
    expect(wrong).toBeLessThanOrEqual(2);
  });

  it('the rule itself: settled, stalled, the session limit; continuing after learning does not stop at once', () => {
    let o: Outcome | null = null;
    const s1 = new Stopper();
    for (let i = 0; i < STOP.settle && !o; i++) o = s1.next({ updates: i, loss: 0.01, wrong: [] });
    expect(o).toBe('learned');

    const s2 = new Stopper();
    let n = 0;
    o = null;
    while (!o) o = s2.next({ updates: n++, loss: 0.5, wrong: [1, 2] });
    expect(o).toBe('stuck');
    expect(n).toBe(STOP.patience + 1);

    // Steady progress is never "stalled": only the session limit stops it.
    const s3 = new Stopper();
    n = 0;
    o = null;
    while (!o) o = s3.next({ updates: n, loss: Math.pow(0.98, n++), wrong: [1] });
    expect(o).toBe('limit');
    expect(n).toBe(STOP.maxUpdates);

    // A session that starts with every point correct runs on until its loss stops improving.
    const s4 = new Stopper({ settles: false });
    n = 0;
    o = null;
    while (!o) {
      o = s4.next({ updates: n, loss: n < 100 ? Math.pow(0.97, n) : 0.05, wrong: [] });
      n++;
    }
    expect(o).toBe('stuck');
    expect(n).toBeGreaterThan(STOP.settle);
  });

  it('continuing keeps the same network: its updates and parameters carry on', () => {
    const { e } = trainToStop('moons', [4]);
    const n = e.status.updates;
    const before = e.predictions();
    const s = new Stopper({ settles: false });
    let o: Outcome | null = null;
    while (!o) o = s.next(e.update());
    expect(e.status.updates).toBeGreaterThan(n);
    expect(e.predictions()).not.toEqual(before);
    expect(e.status.wrong).toHaveLength(0);
  });
});

describe('feedback follows the evidence', () => {
  it('learned', () => {
    const f = afterTraining(evidence({ outcome: 'learned', wrong: 0, hidden: [4] }));
    expect(f.tone).toBe('learned');
    expect(f.text).toMatch(/learned the circular pattern/);
    expect(
      afterTraining(evidence({ outcome: 'learned', wrong: 0, hidden: [], dataset: 'linear' })).text,
    ).toMatch(/straight boundary/);
    const again = afterTraining(evidence({ outcome: 'stuck', wrong: 0, continued: true, startWrong: 0 }));
    expect(again.text).toMatch(/already on the right side/);
  });

  it('no hidden layer on a curved pattern: explains the straight line, suggests a layer', () => {
    const f = afterTraining(evidence({ hidden: [], wrong: 45 }));
    expect(f.tone).toBe('struggling');
    expect(f.text).toMatch(/straight line/);
    expect(f.tip).toMatch(/Add a layer/);
  });

  it('few neurons: suggests more neurons, with why', () => {
    const f = afterTraining(evidence({ hidden: [2], wrong: 16 }));
    expect(f.text).toMatch(/challenging/);
    expect(f.tip).toMatch(/more neurons/);
    expect(f.tip).toMatch(/Each neuron/);
  });

  it('close: a handful of points', () => {
    const f = afterTraining(evidence({ hidden: [8], wrong: 2 }));
    expect(f.tone).toBe('close');
    expect(f.text).toMatch(/getting close/);
    expect(closeEnough(120)).toBe(6);
  });

  it('overlapping points: says it is the data, and does not blame the architecture', () => {
    const f = afterTraining(evidence({ hidden: [8], wrong: 3, ambiguous: 3 }));
    expect(f.text).toMatch(/among points of the other group/);
    expect(f.tip).toMatch(/property of the data/);
    expect(`${f.text} ${f.tip}`).not.toMatch(/more neurons|another layer/);
  });

  it('a large network that stalls is not told to grow: another layer or a fresh start', () => {
    const f = afterTraining(evidence({ hidden: [16, 16], wrong: 20, dataset: 'spiral' }));
    expect(f.tone).toBe('stalled');
    expect(f.tip).toMatch(/Start over/);
  });

  it('safety limit while still improving: says so, and offers to continue', () => {
    const f = afterTraining(evidence({ outcome: 'limit', wrong: 5, startWrong: 30 }));
    expect(f.tone).toBe('progress');
    expect(f.text).toMatch(/still making progress/);
    expect(f.text).toMatch(/30 points to 5 points/);
    expect(f.tip).toMatch(/Continue training/);
  });

  it('comparing attempts: points fixed and broken, and the verdict', () => {
    const better = compare(
      { hidden: [2], wrong: [1, 2, 3, 4, 5, 6], trained: true },
      { hidden: [8], wrong: [6], trained: true },
      'circles',
      120,
    );
    expect(better.fixed).toEqual([1, 2, 3, 4, 5]);
    expect(better.broke).toEqual([]);
    expect(better.verdict).toBe('better');
    expect(better.feedback.text).toMatch(/Look at how the boundary has changed/);
    expect(better.change).toBe('one layer of 2 neurons → one layer of 8 neurons');

    const same = compare(
      { hidden: [8], wrong: [1, 2, 3], trained: true },
      { hidden: [16], wrong: [2, 3, 7], trained: true },
      'spiral',
      160,
    );
    expect(same.verdict).toBe('similar');
    expect(same.fixed).toEqual([1]);
    expect(same.broke).toEqual([7]);
    expect(same.feedback.tip).toMatch(/doesn’t always give a better result/);

    const worse = compare(
      { hidden: [8], wrong: [], trained: true },
      { hidden: [2], wrong: [1, 2, 3, 4], trained: true },
      'moons',
      120,
    );
    expect(worse.verdict).toBe('worse');
    expect(describeNet([])).toBe('no hidden layer');
    expect(describeNet([4, 6])).toBe('2 layers (4, 6 neurons)');
  });
});
