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
import { circles, gaussians, moons, xorClusters } from '../../core/engine/datasets';
import type { Dataset } from '../../core/engine/data';
import { TrainingSession, type TrainConfig } from '../../core/engine/session';
import { Tensor } from '../../core/tensor/tensor';

/* ------------------------------------------------------------------ datasets */

export type DatasetId = 'linear' | 'xor' | 'circles' | 'moons';
export const DATASET_IDS: DatasetId[] = ['linear', 'xor', 'circles', 'moons'];
/** Points per dataset: enough to show each pattern clearly, few enough to train quickly. */
export const POINTS = 120;

export interface DatasetInfo {
  id: DatasetId;
  name: string;
  /** One line: what the pattern is. */
  pattern: string;
  make: () => Dataset;
}

export const DATASETS: Record<DatasetId, DatasetInfo> = {
  linear: {
    id: 'linear',
    name: 'Two groups',
    pattern: 'Two separate clusters: a straight line can divide them.',
    make: () => gaussians(POINTS, 7, 3),
  },
  xor: {
    id: 'xor',
    name: 'XOR',
    pattern: 'Opposite corners belong together: no single straight line divides them.',
    make: () => xorClusters(POINTS, 5, 0.25),
  },
  circles: {
    id: 'circles',
    name: 'Circles',
    pattern: 'One group surrounds the other: the boundary has to go all the way round.',
    make: () => circles(POINTS, 4),
  },
  moons: {
    id: 'moons',
    name: 'Two moons',
    pattern: 'Two curved, interlocking shapes: the boundary has to bend between them.',
    make: () => moons(POINTS, 2, 0.1),
  },
};

export interface Points {
  xs: [number, number][];
  /** 0 or 1: the group each point belongs to. */
  ys: number[];
  /** The square the boundary is drawn over: [x0, x1, y0, y1]. */
  bounds: [number, number, number, number];
  data: Dataset;
}

const cache = new Map<DatasetId, Points>();
/** A dataset's points (the same every time: the generators are seeded). */
export function points(id: DatasetId): Points {
  const hit = cache.get(id);
  if (hit) return hit;
  const data = DATASETS[id].make();
  const n = data.xs.shape[0];
  const xs = Array.from(
    { length: n },
    (_, i) => [data.xs.data[2 * i], data.xs.data[2 * i + 1]] as [number, number],
  );
  const ys = Array.from({ length: n }, (_, i) => data.ys.data[i]);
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

/** The stopping rule, read from actual training results (ADR-136). */
export const STOP = {
  /** Every point on the right side for this many updates in a row: learned (the boundary has settled). */
  settle: 30,
  /** No meaningful progress (a lower loss by 1 %, or fewer wrong points) for this many updates: stopped improving. */
  patience: 250,
  /** Relative loss improvement that counts as progress. */
  minGain: 0.01,
  /** A safety limit on updates per training run. */
  maxUpdates: 4000,
};

export class Stopper {
  private allRight = 0;
  private bestLoss = Infinity;
  private bestWrong = Infinity;
  private since = 0;
  private count = 0;

  /** Feed each update's status; returns why training should stop, or null to go on. */
  next(s: Status): Outcome | null {
    this.count++;
    this.allRight = s.wrong.length === 0 ? this.allRight + 1 : 0;
    if (this.allRight >= STOP.settle) return 'learned';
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
