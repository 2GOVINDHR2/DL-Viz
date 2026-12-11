/**
 * The final curriculum experiment, "Build and train your own neural network" (ADR-136): the model behind the page.
 *
 * Everything here drives the engine's own training loop (`TrainingSession`): real per-example forward and backward
 * passes, and the engine's Adam update. Nothing is simulated.
 *   - The network: two inputs, the learner's hidden layers (tanh), one output neuron (sigmoid) giving the probability
 *     that a point belongs to the second group. Loss: binary cross-entropy.
 *   - One update = one pass over every point of the dataset (full batch), then every weight and bias is adjusted.
 *   - The decision boundary is the engine's prediction for every cell of a grid over the input square
 *     (`session.predict`), where it crosses ½.
 *   - A new experiment is a new engine session with a new seed: fresh random starting connections.
 *
 * The datasets come from the engine's seeded generators (`core/engine/datasets.ts`; "two moons" was added there for
 * this experiment). The size limits and the stopping rule were chosen from profiling and training runs of this
 * engine (see ADR-136 and tests/unit/final-experiment.test.ts).
 */
import { circles, gaussians, moons, twoSpirals, xorClusters } from '../../core/engine/datasets';
import type { Dataset } from '../../core/engine/data';
import { TrainingSession, type TrainConfig } from '../../core/engine/session';
import { Tensor } from '../../core/tensor/tensor';

/* ------------------------------------------------------------------ datasets */

export type DatasetId = 'linear' | 'xor' | 'circles' | 'moons' | 'spiral';
export const DATASET_IDS: DatasetId[] = ['linear', 'xor', 'circles', 'moons', 'spiral'];
/** Points per dataset: enough to show each pattern clearly, few enough to train quickly. */
export const POINTS = 120;
/** The spiral needs more points for its arms to read clearly. */
export const SPIRAL_POINTS = 160;
/** New points the trained network has never seen ("Try new points"). */
export const UNSEEN_POINTS = 40;

export interface DatasetInfo {
  id: DatasetId;
  name: string;
  /** One line: what the pattern is. */
  pattern: string;
  /** The seed of the training points: fixed, so every attempt on a pattern uses the same points. */
  seed: number;
  /** Points from this pattern: the training points with `seed`, new points with any other seed. */
  make: (seed: number, n?: number) => Dataset;
}

export const DATASETS: Record<DatasetId, DatasetInfo> = {
  linear: {
    id: 'linear',
    name: 'Two groups',
    pattern: 'Two separate clusters: a straight line can divide them.',
    seed: 7,
    make: (seed, n = POINTS) => gaussians(n, seed, 3),
  },
  xor: {
    id: 'xor',
    name: 'XOR',
    pattern: 'Opposite corners belong together: no single straight line divides them.',
    seed: 5,
    make: (seed, n = POINTS) => xorClusters(n, seed, 0.25),
  },
  circles: {
    id: 'circles',
    name: 'Circles',
    pattern: 'One group surrounds the other: the boundary has to go all the way round.',
    seed: 4,
    make: (seed, n = POINTS) => circles(n, seed),
  },
  moons: {
    id: 'moons',
    name: 'Two moons',
    pattern: 'Two curved, interlocking shapes: the boundary has to bend between them.',
    seed: 2,
    make: (seed, n = POINTS) => moons(n, seed, 0.1),
  },
  spiral: {
    id: 'spiral',
    name: 'Spiral',
    pattern: 'Two arms winding around each other: the boundary has to wind between them.',
    seed: 9,
    make: (seed, n = SPIRAL_POINTS) => twoSpirals(n, seed, 1.5, 0.03),
  },
};

export type XY = [number, number];

export interface Points {
  xs: XY[];
  /** 0 or 1: the group each point belongs to. */
  ys: number[];
  /** The square the boundary is drawn over: [x0, x1, y0, y1]. */
  bounds: [number, number, number, number];
  data: Dataset;
}

function unpack(data: Dataset): { xs: XY[]; ys: number[] } {
  const n = data.xs.shape[0];
  return {
    xs: Array.from({ length: n }, (_, i) => [data.xs.data[2 * i], data.xs.data[2 * i + 1]] as XY),
    ys: Array.from({ length: n }, (_, i) => data.ys.data[i]),
  };
}

const cache = new Map<DatasetId, Points>();
/** A dataset's training points (the same every time: the generators are seeded). */
export function points(id: DatasetId): Points {
  const hit = cache.get(id);
  if (hit) return hit;
  const data = DATASETS[id].make(DATASETS[id].seed);
  const { xs, ys } = unpack(data);
  // A square around the points, centred on them, with a margin so that the regions around the data show too.
  const ext = (k: 0 | 1) => [Math.min(...xs.map((p) => p[k])), Math.max(...xs.map((p) => p[k]))];
  const [ax, bx] = ext(0);
  const [ay, by] = ext(1);
  const half = (Math.max(bx - ax, by - ay) / 2) * 1.2;
  const cx = (ax + bx) / 2;
  const cy = (ay + by) / 2;
  const p: Points = { xs, ys, bounds: [cx - half, cx + half, cy - half, cy + half], data };
  cache.set(id, p);
  return p;
}

/**
 * New points from the same pattern, never used for training: the same generator with another seed. `round` gives a
 * different set each time the learner asks.
 */
export function unseen(id: DatasetId, round: number): { xs: XY[]; ys: number[] } {
  const d = DATASETS[id];
  const seed = d.seed + 1000 + round;
  return unpack(d.make(seed, UNSEEN_POINTS));
}

/**
 * Which of the given points sit among points of the other group: at least 4 of their 5 nearest neighbours belong to
 * the other group. No boundary that keeps those neighbours correct could put such a point on its own side — the
 * evidence for "overlapping examples" in the feedback.
 */
export function ambiguous(p: Points, which: number[]): number[] {
  return which.filter((i) => {
    const [x, y] = p.xs[i];
    const near = p.xs
      .map(([a, b], j) => ({ j, d: (a - x) ** 2 + (b - y) ** 2 }))
      .filter((o) => o.j !== i)
      .sort((a, b) => a.d - b.d)
      .slice(0, 5);
    return near.filter((o) => p.ys[o.j] !== p.ys[i]).length >= 4;
  });
}

/* ------------------------------------------------------------------ the network the learner builds */

/** Limits, chosen from profiling the engine (ADR-136): the largest network still trains at several updates per second. */
export const LIMITS = {
  /** Hidden layers. */
  layers: 5,
  /** Neurons in one hidden layer. */
  neurons: 32,
  /** Weights and biases in the whole network. */
  params: 3400,
};

/** Weights and biases of a network with these hidden layers (2 inputs, 1 output). */
export function paramCount(hidden: number[]): number {
  const sizes = [2, ...hidden, 1];
  let n = 0;
  for (let i = 1; i < sizes.length; i++) n += sizes[i - 1] * sizes[i] + sizes[i];
  return n;
}

export type Change = 'addLayer' | 'removeLayer' | 'addNeuron' | 'removeNeuron';
/** Whether a change is allowed, and if not, why — in plain words. */
export function canChange(hidden: number[], change: Change, layer = 0): { ok: boolean; why?: string } {
  const next =
    change === 'addLayer'
      ? [...hidden, Math.min(4, LIMITS.neurons)]
      : change === 'removeLayer'
        ? hidden.filter((_, i) => i !== layer)
        : hidden.map((u, i) => (i === layer ? u + (change === 'addNeuron' ? 1 : -1) : u));
  if (change === 'addLayer' && hidden.length >= LIMITS.layers)
    return {
      ok: false,
      why: `${LIMITS.layers} layers is the most this experiment allows, so training stays quick.`,
    };
  if (change === 'addNeuron' && hidden[layer] >= LIMITS.neurons)
    return { ok: false, why: `${LIMITS.neurons} neurons is the most one layer can have here.` };
  if (change === 'removeNeuron' && hidden[layer] <= 1)
    return { ok: false, why: 'A layer needs at least one neuron. Remove the layer instead.' };
  if (paramCount(next) > LIMITS.params)
    return {
      ok: false,
      why: 'The network is as large as this experiment allows: more connections would make training slow in your browser.',
    };
  return { ok: true };
}

/* ------------------------------------------------------------------ training */

/** How large each adjustment is (the engine's Adam step size). Chosen from training runs (ADR-136). */
export const STEP_SIZES = {
  smaller: { name: 'Smaller', lr: 0.01, note: 'Careful, small adjustments: steadier, but slower.' },
  balanced: { name: 'Balanced', lr: 0.03, note: 'The default.' },
  larger: {
    name: 'Larger',
    lr: 0.1,
    note: 'Bigger adjustments: faster at first, but the boundary can jump around.',
  },
} as const;
export type StepId = keyof typeof STEP_SIZES;

export interface Grid {
  resolution: number;
  bounds: [number, number, number, number];
  /** Row-major, bottom row first: the network's probability of the second group at each cell centre. */
  values: number[];
}

export interface Status {
  /** Updates so far. */
  updates: number;
  /** Mean binary cross-entropy over the points, after the last update. */
  loss: number;
  /** Indices of points on the wrong side of the boundary. */
  wrong: number[];
}

export class Experiment {
  readonly dataset: DatasetId;
  readonly hidden: number[];
  readonly seed: number;
  private session: TrainingSession;
  private pts: Points;
  private rate: StepId;
  status: Status;

  constructor(dataset: DatasetId, hidden: number[], seed: number, step: StepId = 'balanced') {
    this.dataset = dataset;
    this.hidden = [...hidden];
    this.seed = seed;
    this.rate = step;
    this.pts = points(dataset);
    this.session = new TrainingSession(this.config(step), this.pts.data);
    this.status = { updates: 0, ...this.judge() };
  }

  private config(step: StepId): TrainConfig {
    return {
      model: {
        inputShape: [2],
        layers: [
          ...this.hidden.map((units) => ({ type: 'dense' as const, units, activation: 'tanh' as const })),
          { type: 'dense', units: 1, activation: 'sigmoid' },
        ],
      },
      loss: 'bce',
      optimizer: { type: 'adam', lr: STEP_SIZES[step].lr, beta1: 0.9, beta2: 0.999, epsilon: 1e-8 },
      batchSize: this.pts.xs.length,
      epochs: Number.MAX_SAFE_INTEGER,
      seed: this.seed,
      shuffle: false,
    };
  }

  get step(): StepId {
    return this.rate;
  }

  /** Later updates use a different step size; the engine resumes from this run's own checkpoint. */
  setStep(step: StepId): void {
    if (step === this.rate) return;
    this.rate = step;
    this.session = new TrainingSession(this.config(step), this.pts.data, this.session.checkpoint());
  }

  /** The network's probability of the second group for every point, with the current parameters. */
  predictions(): number[] {
    return Array.from(this.session.predict(this.pts.data.xs).data);
  }

  private judge(): Omit<Status, 'updates'> {
    const p = this.predictions();
    const ys = this.pts.ys;
    let loss = 0;
    const wrong: number[] = [];
    p.forEach((q, i) => {
      const c = Math.min(1 - 1e-12, Math.max(1e-12, q));
      loss -= ys[i] * Math.log(c) + (1 - ys[i]) * Math.log(1 - c);
      if (q >= 0.5 !== ys[i] >= 0.5) wrong.push(i);
    });
    return { loss: loss / p.length, wrong };
  }

  /** One update: forward and backward passes over every point, then every weight and bias adjusted. */
  update(): Status {
    const rec = this.session.runEpoch();
    const judged = this.judge();
    this.status = { updates: this.status.updates + 1, loss: rec.eval.loss, wrong: judged.wrong };
    return this.status;
  }

  /** The network's probability of the second group at any points (test points, new points): a prediction only —
   * nothing is added to the training points and no parameter changes. */
  predictAt(xy: XY[]): number[] {
    if (xy.length === 0) return [];
    const flat = new Float64Array(xy.length * 2);
    xy.forEach(([x, y], i) => {
      flat[2 * i] = x;
      flat[2 * i + 1] = y;
    });
    return Array.from(this.session.predict(Tensor.adopt([xy.length, 2], flat)).data);
  }

  /** The network's prediction over a res × res grid covering the dataset's square. */
  grid(res: number): Grid {
    const b = this.pts.bounds;
    const pts = new Float64Array(res * res * 2);
    for (let r = 0; r < res; r++)
      for (let c = 0; c < res; c++) {
        const k = (r * res + c) * 2;
        pts[k] = b[0] + ((b[1] - b[0]) * (c + 0.5)) / res;
        pts[k + 1] = b[2] + ((b[3] - b[2]) * (r + 0.5)) / res;
      }
    const out = this.session.predict(Tensor.adopt([res * res, 2], pts));
    return { resolution: res, bounds: b, values: Array.from(out.data) };
  }
}

/* ------------------------------------------------------------------ when to stop */

export type Outcome = 'learned' | 'stuck' | 'limit';

/**
 * The stopping rule, read from actual training results (ADR-136, revised in ADR-137). Training runs in sessions: one
 * press of Train or Continue training is one session, which ends for one of three reasons.
 */
export const STOP = {
  /** Every point on the right side for this many updates in a row: learned (the boundary has settled). */
  settle: 30,
  /**
   * No meaningful progress (a lower loss by 1 %, or fewer wrong points) for this many updates: stopped improving.
   * Long enough for the spiral, whose loss can sit on a plateau for a few hundred updates before falling again.
   */
  patience: 400,
  /** Relative loss improvement that counts as progress. */
  minGain: 0.01,
  /** A safety limit on updates per session; the learner can always continue with another session. */
  maxUpdates: 3000,
};

export class Stopper {
  private allRight = 0;
  private bestLoss = Infinity;
  private bestWrong = Infinity;
  private since = 0;
  private count = 0;
  private readonly settles: boolean;

  /**
   * `settles: false` for a session that starts with every point already correct (continuing after learning): it does
   * not stop at once as "learned", but runs until its loss stops improving or the session limit.
   */
  constructor(opts: { settles?: boolean } = {}) {
    this.settles = opts.settles ?? true;
  }

  /** Feed each update's status; returns why training should stop, or null to go on. */
  next(s: Status): Outcome | null {
    this.count++;
    this.allRight = s.wrong.length === 0 ? this.allRight + 1 : 0;
    if (this.settles && this.allRight >= STOP.settle) return 'learned';
    const progress = s.loss < this.bestLoss * (1 - STOP.minGain) || s.wrong.length < this.bestWrong;
    if (progress) this.since = 0;
    else this.since++;
    this.bestLoss = Math.min(this.bestLoss, s.loss);
    this.bestWrong = Math.min(this.bestWrong, s.wrong.length);
    if (this.since >= STOP.patience) return 'stuck';
    if (this.count >= STOP.maxUpdates) return 'limit';
    return null;
  }
}
