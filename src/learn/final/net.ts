/**
 * The final curriculum experiment, "Build and train your own neural network" (ADR-136, ADR-137, ADR-138): the model
 * behind the page.
 *
 * Everything here drives the engine's own training loop (`TrainingSession`): real per-example forward and backward
 * passes, and the engine's Adam update. Nothing is simulated.
 *   - The data: one of five seeded pattern generators (`core/engine/datasets.ts`). The learner chooses how much noise
 *     is added to the points' coordinates, the share of points used for training, and can ask for a new arrangement
 *     (new samples of the same pattern). The points are split, class by class, into training points and test points;
 *     the engine trains on the first and only evaluates the second (`Dataset.test`).
 *   - The network: two inputs, the learner's hidden layers (each with its own activation: sigmoid, tanh or ReLU), one
 *     output neuron (sigmoid) giving the probability that a point belongs to the second group. Loss: binary
 *     cross-entropy. Optimiser: Adam, with the learner's learning rate.
 *   - One epoch = one pass over every training point (full batch: the batch is the whole training set), then every
 *     weight and bias is adjusted once. So in this experiment one epoch is exactly one update.
 *   - The decision boundary is the engine's prediction for every cell of a grid over the input square
 *     (`session.predict`), where it crosses ½.
 *   - A new attempt is a new engine session with a new seed: fresh random starting parameters.
 */
import { circles, gaussians, moons, twoSpirals, xorClusters } from '../../core/engine/datasets';
import type { Dataset } from '../../core/engine/data';
import {
  TrainingSession,
  type BatchRecord,
  type Checkpoint,
  type TrainConfig,
} from '../../core/engine/session';
import { forward } from '../../core/layers/model';
import { Tape, type Var } from '../../core/autodiff';
import { Rng } from '../../core/rng/rng';
import { Tensor } from '../../core/tensor/tensor';

/* ------------------------------------------------------------------ datasets */

export type DatasetId = 'linear' | 'xor' | 'circles' | 'moons' | 'spiral';
export const DATASET_IDS: DatasetId[] = ['linear', 'xor', 'circles', 'moons', 'spiral'];
/** Points generated per arrangement (training and test together). At the default 80 % split, 120 train. */
export const POINTS = 150;
/** The spiral needs more points for its arms to read clearly (160 training points at the default split). */
export const SPIRAL_POINTS = 200;
/** New examples generated at a time ("Generate new examples"). */
export const NEW_EXAMPLES = 40;

export interface DatasetInfo {
  id: DatasetId;
  name: string;
  /** One line: what the pattern is. */
  pattern: string;
  /** The seed of the first arrangement; later arrangements derive their seeds from it. */
  seed: number;
  /** How many points an arrangement has. */
  n: number;
  /**
   * The pattern's characteristic gap: roughly the distance between the two groups where they come closest. Noise is
   * scaled by it, so "moderate" noise blurs every pattern by a similar amount relative to its own shape.
   */
  gap: number;
  /** Points from this pattern with any seed (the generator's own built-in spread included). */
  make: (seed: number, n: number) => Dataset;
}

export const DATASETS: Record<DatasetId, DatasetInfo> = {
  linear: {
    id: 'linear',
    name: 'Two groups',
    pattern: 'Two separate clusters: a straight line can divide them.',
    seed: 7,
    n: POINTS,
    gap: 2.4,
    make: (seed, n) => gaussians(n, seed, 3),
  },
  xor: {
    id: 'xor',
    name: 'XOR',
    pattern: 'Opposite corners belong together: no single straight line divides them.',
    seed: 5,
    n: POINTS,
    gap: 1.1,
    make: (seed, n) => xorClusters(n, seed, 0.25),
  },
  circles: {
    id: 'circles',
    name: 'Circles',
    pattern: 'One group surrounds the other: the boundary has to go all the way round.',
    seed: 4,
    n: POINTS,
    gap: 0.7,
    make: (seed, n) => circles(n, seed),
  },
  moons: {
    id: 'moons',
    name: 'Two moons',
    pattern: 'Two curved, interlocking shapes: the boundary has to bend between them.',
    seed: 2,
    n: POINTS,
    gap: 0.5,
    make: (seed, n) => moons(n, seed, 0.1),
  },
  spiral: {
    id: 'spiral',
    name: 'Spiral',
    pattern: 'Two arms winding around each other: the boundary has to wind between them.',
    seed: 9,
    n: SPIRAL_POINTS,
    gap: 0.4,
    make: (seed, n) => twoSpirals(n, seed, 1.5, 0.03),
  },
};

/** Extra noise added to the points' coordinates: the standard deviation, as a share of the pattern's gap. */
export const NOISE = {
  none: { name: 'None', factor: 0 },
  low: { name: 'Low', factor: 0.15 },
  moderate: { name: 'Moderate', factor: 0.3 },
  high: { name: 'High', factor: 0.5 },
} as const;
export type Noise = keyof typeof NOISE;
export const NOISE_IDS = Object.keys(NOISE) as Noise[];

/** The training share of the points, in percent: a slider from 50 % to 90 % in steps of 5. */
export const SPLIT = { min: 50, max: 90, step: 5, default: 80 };
/** Each group keeps at least this many test points, so the test loss means something. */
export const MIN_TEST_PER_GROUP = 5;

export interface DataConfig {
  dataset: DatasetId;
  noise: Noise;
  /** Percentage of each group used for training; the rest are test points. */
  trainPct: number;
  /** Which arrangement of the pattern: 0 is the first; "New arrangement" counts up. */
  arrangement: number;
}

export const defaultData = (dataset: DatasetId): DataConfig => ({
  dataset,
  noise: 'none',
  trainPct: SPLIT.default,
  arrangement: 0,
});

/** Two configurations with the same key have exactly the same points, split the same way. */
export const dataKey = (c: DataConfig): string => `${c.dataset}|${c.noise}|${c.trainPct}|${c.arrangement}`;

/** Seeds: the pattern's samples, the added noise, and the split, each its own stream. New examples use another range
 * entirely (see `newExamples`), so they can never repeat an arrangement's samples. */
const sampleSeed = (c: DataConfig) => DATASETS[c.dataset].seed + 7919 * c.arrangement;
const noiseSeed = (c: DataConfig) => 300_000_000 + sampleSeed(c);
const splitSeed = (c: DataConfig) => 600_000_000 + sampleSeed(c);
const exampleSeed = (c: DataConfig, round: number) => 200_000_000 + 10_000 * (c.arrangement % 10_000) + round;

export type XY = [number, number];

export interface Points {
  config: DataConfig;
  /** Every point of the arrangement, in generation order. */
  xs: XY[];
  /** 0 or 1: the group each point belongs to. */
  ys: number[];
  /** Indices (into xs) of the training points and of the test points, ascending. */
  train: number[];
  test: number[];
  /** The square the boundary is drawn over: [x0, x1, y0, y1]. */
  bounds: [number, number, number, number];
  /** What the engine receives: the training points, with the test points held out. */
  data: Dataset;
}

function unpack(data: Dataset): { xs: XY[]; ys: number[] } {
  const n = data.xs.shape[0];
  return {
    xs: Array.from({ length: n }, (_, i) => [data.xs.data[2 * i], data.xs.data[2 * i + 1]] as XY),
    ys: Array.from({ length: n }, (_, i) => data.ys.data[i]),
  };
}

/** The pattern's points with the configured noise added to their coordinates (labels unchanged). */
function sample(c: DataConfig, seed: number, n: number): { xs: XY[]; ys: number[] } {
  const d = DATASETS[c.dataset];
  const { xs, ys } = unpack(d.make(seed, n));
  const sd = NOISE[c.noise].factor * d.gap;
  if (sd === 0) return { xs, ys };
  const rng = new Rng(seed === sampleSeed(c) ? noiseSeed(c) : seed + 300_000_000);
  return { xs: xs.map(([x, y]) => [x + rng.normal(0, sd), y + rng.normal(0, sd)] as XY), ys };
}

/** A stratified split: within each group, a seeded shuffle, then the first `trainPct` % train. */
export function split(ys: number[], trainPct: number, seed: number): { train: number[]; test: number[] } {
  const rng = new Rng(seed);
  const train: number[] = [];
  const test: number[] = [];
  for (const g of [0, 1]) {
    const idx = ys.flatMap((y, i) => (y === g ? [i] : []));
    const order = rng.permutation(idx.length).map((k) => idx[k]);
    const nTest = Math.max(MIN_TEST_PER_GROUP, Math.round((idx.length * (100 - trainPct)) / 100));
    const nTrain = Math.max(1, idx.length - nTest);
    train.push(...order.slice(0, nTrain));
    test.push(...order.slice(nTrain));
  }
  return { train: train.sort((a, b) => a - b), test: test.sort((a, b) => a - b) };
}

const rows = (xs: XY[], ys: number[], idx: number[]) => ({
  xs: Tensor.from(
    [idx.length, 2],
    idx.flatMap((i) => xs[i]),
  ),
  ys: Tensor.from(
    [idx.length, 1],
    idx.map((i) => ys[i]),
  ),
});

const cache = new Map<string, Points>();
/** An arrangement's points and their split (the same every time: everything is seeded). */
export function points(cfg: DataConfig | DatasetId): Points {
  const c = typeof cfg === 'string' ? defaultData(cfg) : cfg;
  const key = dataKey(c);
  const hit = cache.get(key);
  if (hit) return hit;
  const { xs, ys } = sample(c, sampleSeed(c), DATASETS[c.dataset].n);
  const { train, test } = split(ys, c.trainPct, splitSeed(c));
  // A square around the points, centred on them, with a margin so that the regions around the data show too. The
  // frame is the same at every noise level (ADR-141): it holds the points at the highest noise as well, which are the
  // same points moved furthest, so changing the noise moves the points within one unchanging frame.
  const frame = [
    ...xs,
    ...(c.noise === 'high' ? [] : sample({ ...c, noise: 'high' }, sampleSeed(c), DATASETS[c.dataset].n).xs),
  ];
  const ext = (k: 0 | 1) => [Math.min(...frame.map((p) => p[k])), Math.max(...frame.map((p) => p[k]))];
  const [ax, bx] = ext(0);
  const [ay, by] = ext(1);
  const half = (Math.max(bx - ax, by - ay) / 2) * 1.15;
  const cx = (ax + bx) / 2;
  const cy = (ay + by) / 2;
  const tr = rows(xs, ys, train);
  const data: Dataset = {
    name: DATASETS[c.dataset].name,
    xs: tr.xs,
    ys: tr.ys,
    test: rows(xs, ys, test),
  };
  const p: Points = {
    config: c,
    xs,
    ys,
    train,
    test,
    bounds: [cx - half, cx + half, cy - half, cy + half],
    data,
  };
  if (cache.size > 24) cache.delete(cache.keys().next().value as string);
  cache.set(key, p);
  return p;
}

/**
 * New examples from the same pattern and noise, never used for training: the same generator with a fresh seed, from
 * a seed range no arrangement uses. Points are not chosen by what any network predicts. `round` gives a different set
 * each time the learner asks. Groups alternate, so the two are equally represented.
 */
export function newExamples(c: DataConfig, round: number): { xs: XY[]; ys: number[] } {
  return sample(c, exampleSeed(c, round), NEW_EXAMPLES);
}

/**
 * Which of the given training points sit among points of the other group: at least 4 of their 5 nearest training
 * neighbours belong to the other group. No boundary that keeps those neighbours correct could put such a point on its
 * own side — the evidence for "overlapping examples" in the feedback.
 */
export function ambiguous(p: Points, which: number[]): number[] {
  return which.filter((i) => {
    const [x, y] = p.xs[i];
    const near = p.train
      .filter((j) => j !== i)
      .map((j) => ({ j, d: (p.xs[j][0] - x) ** 2 + (p.xs[j][1] - y) ** 2 }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 5);
    return near.filter((o) => p.ys[o.j] !== p.ys[i]).length >= 4;
  });
}

/* ------------------------------------------------------------------ the network the learner builds */

export type Act = 'sigmoid' | 'tanh' | 'relu';
export const ACT_IDS: Act[] = ['sigmoid', 'tanh', 'relu'];
export const ACTS: Record<Act, { name: string; symbol: string; describe: string }> = {
  sigmoid: {
    name: 'Sigmoid',
    symbol: 'σ',
    describe: 'Squashes any input into a value between 0 and 1: a smooth on/off switch.',
  },
  tanh: {
    name: 'Tanh',
    symbol: 'tanh',
    describe: 'Squashes any input into a value between −1 and 1, centred on 0.',
  },
  relu: {
    name: 'ReLU',
    symbol: 'ReLU',
    describe: 'Passes positive inputs through unchanged and turns negative ones into 0.',
  },
};
/** The activation a neuron applies to its input z. */
export function activate(act: Act | 'out', z: number): number {
  if (act === 'tanh') return Math.tanh(z);
  if (act === 'relu') return Math.max(0, z);
  return 1 / (1 + Math.exp(-z));
}

export interface LayerSpec {
  units: number;
  act: Act;
}
export const DEFAULT_ACT: Act = 'sigmoid';
export const DEFAULT_HIDDEN: LayerSpec[] = [{ units: 4, act: DEFAULT_ACT }];
export const units = (h: LayerSpec[]): number[] => h.map((l) => l.units);

/** Limits, chosen from profiling the engine (ADR-136): the largest network still trains at several epochs per second. */
export const LIMITS = {
  /** Hidden layers. */
  layers: 5,
  /** Neurons in one hidden layer. */
  neurons: 32,
  /** Weights and biases in the whole network. */
  params: 3400,
};

/** Weights and biases of a network with these hidden layer sizes (2 inputs, 1 output). */
export function paramCount(hidden: number[] | LayerSpec[]): number {
  const sizes = [2, ...hidden.map((h) => (typeof h === 'number' ? h : h.units)), 1];
  let n = 0;
  for (let i = 1; i < sizes.length; i++) n += sizes[i - 1] * sizes[i] + sizes[i];
  return n;
}

export type Change = 'addLayer' | 'removeLayer' | 'addNeuron' | 'removeNeuron';
/** Whether a change is allowed, and if not, why — in plain words. */
export function canChange(
  hidden: number[] | LayerSpec[],
  change: Change,
  layer = 0,
): { ok: boolean; why?: string } {
  const h = hidden.map((l) => (typeof l === 'number' ? l : l.units));
  const next =
    change === 'addLayer'
      ? [...h, Math.min(4, LIMITS.neurons)]
      : change === 'removeLayer'
        ? h.filter((_, i) => i !== layer)
        : h.map((u, i) => (i === layer ? u + (change === 'addNeuron' ? 1 : -1) : u));
  if (change === 'addLayer' && h.length >= LIMITS.layers)
    return {
      ok: false,
      why: `${LIMITS.layers} layers is the most this experiment allows, so training stays quick.`,
    };
  if (change === 'addNeuron' && h[layer] >= LIMITS.neurons)
    return { ok: false, why: `${LIMITS.neurons} neurons is the most one layer can have here.` };
  if (change === 'removeNeuron' && h[layer] <= 1)
    return { ok: false, why: 'A layer needs at least one neuron. Remove the layer instead.' };
  if (paramCount(next) > LIMITS.params)
    return {
      ok: false,
      why: 'The network is as large as this experiment allows: more connections would make training slow in your browser.',
    };
  return { ok: true };
}

/* ------------------------------------------------------------------ training */

/** The learning rates on the slider (Adam's step size), chosen from training runs on all five patterns (ADR-138). */
export const LEARNING_RATES = [0.003, 0.01, 0.03, 0.1, 0.3] as const;
export const DEFAULT_LR = 0.03;

/**
 * The learning rate is continuous over [min, max] (ADR-140). The slider is logarithmic — equal distances multiply the
 * rate by equal factors — with `steps` positions; LEARNING_RATES are reference marks on it. A chosen rate is rounded
 * to three significant figures, and that rounded value is exactly what the engine's optimiser uses.
 */
export const LR_RANGE = { min: 0.003, max: 0.3, steps: 1000 } as const;
const LR_SPAN = Math.log(LR_RANGE.max / LR_RANGE.min);
/** Three significant figures. */
export const roundLr = (x: number): number => Number(x.toPrecision(3));
/**
 * The rate at a slider position (0 … steps). The position nearest a reference mark gives the mark exactly (0.01
 * rather than 0.00998); every other position gives its own rate.
 */
export function lrAt(pos: number): number {
  const p = Math.min(LR_RANGE.steps, Math.max(0, pos));
  for (const r of LEARNING_RATES)
    if (Math.abs((Math.log(r / LR_RANGE.min) / LR_SPAN) * LR_RANGE.steps - p) <= 0.5) return r;
  return roundLr(LR_RANGE.min * Math.exp((p / LR_RANGE.steps) * LR_SPAN));
}
/** The slider position of a rate (nearest). */
export const lrPos = (lr: number): number =>
  Math.round((Math.log(clampLr(lr) / LR_RANGE.min) / LR_SPAN) * LR_RANGE.steps);
/** Where a rate sits along the slider, 0 … 1. */
export const lrFraction = (lr: number): number => Math.log(clampLr(lr) / LR_RANGE.min) / LR_SPAN;
/** A rate within the range, rounded to three significant figures. */
export const clampLr = (x: number): number => roundLr(Math.min(LR_RANGE.max, Math.max(LR_RANGE.min, x)));
/**
 * A typed rate: the value to use, and a note when it was not usable as typed. Accepts "0.05", "5e-2", ".05" and a
 * comma as the decimal sign.
 */
export function parseLr(text: string): { lr: number | null; note: string } {
  const t = text.trim().replace(',', '.');
  const x = t === '' ? NaN : Number(t);
  const range = `between ${LR_RANGE.min} and ${LR_RANGE.max}`;
  if (!Number.isFinite(x)) return { lr: null, note: `Enter a number ${range}.` };
  if (x < LR_RANGE.min)
    return { lr: LR_RANGE.min, note: `${t} is below the range, so ${LR_RANGE.min} is used.` };
  if (x > LR_RANGE.max)
    return { lr: LR_RANGE.max, note: `${t} is above the range, so ${LR_RANGE.max} is used.` };
  const r = roundLr(x);
  return { lr: r, note: r === x ? '' : `Rounded to ${r} (three significant figures).` };
}

export interface Grid {
  resolution: number;
  bounds: [number, number, number, number];
  /** Row-major, bottom row first: the network's probability of the second group at each cell centre. */
  values: number[];
}

export interface Status {
  /** Epochs so far (one epoch = one pass over all training points = one update here). */
  updates: number;
  /** Mean binary cross-entropy over the training points, with the current parameters. */
  loss: number;
  /** The same over the test points: evaluated only, never trained on. */
  testLoss: number;
  /** Indices (into `Points.xs`) of training points on the wrong side of the boundary. */
  wrong: number[];
  /** Indices (into `Points.xs`) of test points on the wrong side. */
  testWrong: number[];
}

/** One point of the loss graph. */
export interface LossPoint {
  epoch: number;
  train: number;
  test: number;
}

/** A layer's parameters as plain numbers: W[i][j] connects neuron i of the previous layer to neuron j of this one. */
export interface LayerParams {
  W: number[][];
  b: number[];
}

/** The last update of one layer: the gradient of the training loss and the change Adam made, for every parameter. */
export interface LayerUpdate {
  gradW: number[][];
  dW: number[][];
  gradB: number[];
  dB: number[];
}

/** A forward pass of one input through the network, read from the engine's own tape. */
export interface Trace {
  input: XY;
  /** Per layer after the inputs (hidden layers, then the output): the neurons' inputs z and activations a. */
  layers: { z: number[]; a: number[] }[];
}

const toMatrix = (t: Tensor): number[][] => {
  const [r, c] = t.shape;
  return Array.from({ length: r }, (_, i) => Array.from(t.data.subarray(i * c, (i + 1) * c)));
};

/** Parameter tensors by name ('L1.W', 'L1.b', …), as the engine holds them. */
export type ParamMap = ReadonlyMap<string, Tensor>;

/**
 * One state of the learner's network, read-only: its structure with one set of parameters — the latest, an earlier
 * epoch's (restored exactly from a checkpoint), or the parameters at a position in the execution trace. Everything the
 * page draws (network, calculations, boundary, wrong points) is computed from a ModelState by the engine's own forward
 * pass, so an earlier state is shown exactly as it was, and showing it never changes the model.
 */
export class ModelState {
  constructor(
    readonly exp: Experiment,
    readonly weights: ParamMap,
    /** Epochs (updates) completed when these parameters were current. */
    readonly epoch: number,
    /** The gradients and changes of the update that produced these parameters (null at epoch 0). */
    readonly update: LayerUpdate[] | null,
  ) {}

  private leaves(tape: Tape): Map<string, Var> {
    const pm = new Map<string, Var>();
    for (const [k, v] of this.weights) pm.set(k, tape.leaf(v, false));
    return pm;
  }

  /** The weights and biases, layer by layer (hidden layers, then the output). */
  params(): LayerParams[] {
    return this.exp.layerNames().map((name) => ({
      W: toMatrix(this.weights.get(`${name}.W`)!),
      b: Array.from(this.weights.get(`${name}.b`)!.data),
    }));
  }

  /**
   * One input's forward pass, read from the engine's tape: each layer's neuron inputs z (after the weighted sum and
   * bias) and activations a. Records nothing and changes nothing.
   */
  trace(xy: XY): Trace {
    const tape = new Tape();
    forward(this.exp.model, tape, tape.leaf(Tensor.from([1, 2], xy), false), this.leaves(tape), false);
    const layers = this.exp.layerNames().map((name) => {
      const mine = tape.entries.filter((e) => e.meta.layer === name);
      const z = mine.find((e) => e.op === 'addBias')!.output.value;
      const a = mine[mine.length - 1].output.value;
      return { z: Array.from(z.data), a: Array.from(a.data) };
    });
    return { input: [xy[0], xy[1]], layers };
  }

  /** The network's probability of the second group at any points: a prediction only, nothing is trained. */
  predictAt(xy: XY[]): number[] {
    if (xy.length === 0) return [];
    const flat = new Float64Array(xy.length * 2);
    xy.forEach(([x, y], i) => {
      flat[2 * i] = x;
      flat[2 * i + 1] = y;
    });
    const tape = new Tape();
    const out = forward(
      this.exp.model,
      tape,
      tape.leaf(Tensor.adopt([xy.length, 2], flat), false),
      this.leaves(tape),
      false,
    );
    return Array.from(out.output.value.data);
  }

  /** Every point's (training and test) probability of the second group. */
  predictions(): number[] {
    return this.predictAt(this.exp.pts.xs);
  }

  /** Training and test points on the wrong side of this state's boundary. */
  judge(): Pick<Status, 'wrong' | 'testWrong'> {
    const p = this.predictions();
    const ys = this.exp.pts.ys;
    const side = (i: number) => p[i] >= 0.5 !== ys[i] >= 0.5;
    return { wrong: this.exp.pts.train.filter(side), testWrong: this.exp.pts.test.filter(side) };
  }

  /** The prediction over a res × res grid covering the arrangement's square. */
  grid(res: number): Grid {
    const b = this.exp.pts.bounds;
    const xy: XY[] = [];
    for (let r = 0; r < res; r++)
      for (let c = 0; c < res; c++)
        xy.push([b[0] + ((b[1] - b[0]) * (c + 0.5)) / res, b[2] + ((b[3] - b[2]) * (r + 0.5)) / res]);
    return { resolution: res, bounds: b, values: this.predictAt(xy) };
  }

  /** Hidden ReLU neurons that output 0 for every training point ("inactive"): they cannot help the boundary. */
  inactive(): { layer: number; neuron: number }[] {
    const out: { layer: number; neuron: number }[] = [];
    const hidden = this.exp.hidden;
    if (!hidden.some((l) => l.act === 'relu')) return out;
    const traces = this.exp.pts.train.map((i) => this.trace(this.exp.pts.xs[i]));
    hidden.forEach((l, li) => {
      if (l.act !== 'relu') return;
      for (let j = 0; j < l.units; j++)
        if (traces.every((t) => t.layers[li].a[j] === 0)) out.push({ layer: li, neuron: j });
    });
    return out;
  }
}

/** Memory kept for earlier epochs' checkpoints; beyond it, every other one is dropped and replay fills the gaps. */
const HISTORY_BYTES = 48 * 1024 * 1024;

export class Experiment {
  readonly data: DataConfig;
  readonly hidden: LayerSpec[];
  readonly seed: number;
  readonly lr: number;
  readonly pts: Points;
  private session: TrainingSession;
  status: Status;
  /** Training and test loss at every epoch, starting with the untrained network at epoch 0. */
  readonly history: LossPoint[] = [];
  /** The gradients and parameter changes of the most recent update (null before the first). */
  lastUpdate: LayerUpdate[] | null = null;
  /**
   * Checkpoints (parameters, optimiser state, random state — references to the engine's immutable tensors) by epoch.
   * Every epoch is kept while they fit in HISTORY_BYTES; after that only every `stride`-th, and an earlier state is
   * restored by resuming from the nearest one and replaying the epochs between, which reproduces it exactly.
   */
  private kept = new Map<number, Checkpoint>();
  private stride = 1;
  private readonly cache = new Map<number, ModelState>();
  private latestState: ModelState | null = null;

  constructor(data: DataConfig, hidden: LayerSpec[], seed: number, lr: number = DEFAULT_LR) {
    this.data = { ...data };
    this.hidden = hidden.map((l) => ({ ...l }));
    this.seed = seed;
    this.lr = lr;
    this.pts = points(data);
    this.session = new TrainingSession(this.config(), this.pts.data);
    this.kept.set(0, this.session.checkpoint());
    const ev = this.session.evaluate();
    this.status = { updates: 0, loss: ev.loss, testLoss: ev.test!.loss, ...this.latest().judge() };
    this.history.push({ epoch: 0, train: ev.loss, test: ev.test!.loss });
  }

  get dataset(): DatasetId {
    return this.data.dataset;
  }

  get model() {
    return this.session.model;
  }

  /** The engine configuration of this network (the trace recorder uses the same one). */
  config(): TrainConfig {
    return {
      model: {
        inputShape: [2],
        layers: [
          ...this.hidden.map((l) => ({ type: 'dense' as const, units: l.units, activation: l.act })),
          { type: 'dense', units: 1, activation: 'sigmoid' },
        ],
      },
      loss: 'bce',
      optimizer: { type: 'adam', lr: this.lr, beta1: 0.9, beta2: 0.999, epsilon: 1e-8 },
      batchSize: this.pts.train.length,
      epochs: Number.MAX_SAFE_INTEGER,
      seed: this.seed,
      shuffle: false,
    };
  }

  layerNames(): string[] {
    return this.session.model.layers.map((l) => l.name);
  }

  /** The current (latest) state of the network. */
  latest(): ModelState {
    if (!this.latestState || this.latestState.epoch !== this.status?.updates)
      this.latestState = new ModelState(
        this,
        new Map(this.session.parameters()),
        this.status?.updates ?? 0,
        this.lastUpdate,
      );
    return this.latestState;
  }

  /** The network as it was after `epoch` updates, restored exactly (never changes the model). */
  at(epoch: number): ModelState {
    const n = this.status.updates;
    if (!Number.isInteger(epoch) || epoch < 0 || epoch > n) throw new Error(`no epoch ${epoch}: 0 to ${n}`);
    if (epoch === n) return this.latest();
    const hit = this.cache.get(epoch);
    if (hit) return hit;
    let state: ModelState;
    const direct = this.kept.get(epoch);
    if (epoch === 0) state = new ModelState(this, direct!.params, 0, null);
    else {
      // Resume from the nearest checkpoint before the update that produced this epoch, and replay up to it, keeping
      // that last update's record.
      let from = epoch - 1;
      while (!this.kept.has(from)) from--;
      const s = new TrainingSession(this.config(), this.pts.data, this.kept.get(from)!);
      let batch: BatchRecord | null = null;
      for (let k = from; k < epoch; k++) s.runEpoch({ onBatchEnd: (b) => (batch = b) });
      state = new ModelState(this, new Map(s.parameters()), epoch, batch ? this.readUpdate(batch) : null);
    }
    this.cache.set(epoch, state);
    if (this.cache.size > 12) this.cache.delete(this.cache.keys().next().value as number);
    return state;
  }

  /** How many earlier epochs are kept as checkpoints, and the spacing between them. */
  historyInfo(): { kept: number; stride: number } {
    return { kept: this.kept.size, stride: this.stride };
  }

  /** The network's probability of the second group for every point (training and test), current parameters. */
  predictions(): number[] {
    return this.latest().predictions();
  }

  /** One epoch: forward and backward passes over every training point, then every weight and bias adjusted once. */
  update(): Status {
    let batch: BatchRecord | null = null;
    const rec = this.session.runEpoch({ onBatchEnd: (b) => (batch = b) });
    this.lastUpdate = batch ? this.readUpdate(batch) : null;
    const updates = this.status.updates + 1;
    this.keep(updates);
    this.status = { ...this.status, updates };
    this.latestState = null;
    this.status = {
      updates,
      loss: rec.eval.loss,
      testLoss: rec.eval.test!.loss,
      ...this.latest().judge(),
    };
    this.history.push({ epoch: updates, train: rec.eval.loss, test: rec.eval.test!.loss });
    return this.status;
  }

  private keep(epoch: number): void {
    const per = Array.from(this.session.parameters().values()).reduce((a, t) => a + t.size, 0) * 3 * 8 + 256;
    const room = Math.max(64, Math.floor(HISTORY_BYTES / per));
    if (epoch % this.stride === 0) this.kept.set(epoch, this.session.checkpoint());
    if (this.kept.size > room) {
      this.stride *= 2;
      for (const e of [...this.kept.keys()]) if (e % this.stride !== 0) this.kept.delete(e);
    }
  }

  private readUpdate(b: BatchRecord): LayerUpdate[] {
    const by = new Map(b.updates.map((u) => [u.name, u]));
    return this.layerNames().map((name) => {
      const w = by.get(`${name}.W`)!;
      const bb = by.get(`${name}.b`)!;
      return {
        gradW: toMatrix(w.grad),
        dW: toMatrix(w.delta),
        gradB: Array.from(bb.grad.data),
        dB: Array.from(bb.delta.data),
      };
    });
  }

  /** The current weights and biases, layer by layer (hidden layers, then the output). */
  params(): LayerParams[] {
    return this.latest().params();
  }

  /** One input's forward pass through the current network (see ModelState.trace). */
  trace(xy: XY): Trace {
    return this.latest().trace(xy);
  }

  /** The current network's probability of the second group at any points (a prediction only). */
  predictAt(xy: XY[]): number[] {
    return this.latest().predictAt(xy);
  }

  /** The current network's prediction over a res × res grid covering the arrangement's square. */
  grid(res: number): Grid {
    return this.latest().grid(res);
  }

  /** Hidden ReLU neurons that output 0 for every training point. */
  inactive(): { layer: number; neuron: number }[] {
    return this.latest().inactive();
  }
}

/* ------------------------------------------------------------------ when to stop */

/** How a training session ended: by itself (learned / stopped improving / safety limit), or by the learner. */
export type Outcome = 'learned' | 'stuck' | 'limit' | 'stopped';

/**
 * The stopping rule, read from actual training results (ADR-136, revised in ADR-137 and ADR-138). Training runs in
 * sessions: one press of Train or Continue training is one session, which ends for one of three reasons. All three
 * read the training points only; the test points never influence training.
 */
export const STOP = {
  /** Every training point on the right side for this many epochs in a row: learned (the boundary has settled). */
  settle: 30,
  /**
   * No meaningful progress (a lower training loss by 1 %, or fewer wrong training points) for this many epochs:
   * stopped improving. Long enough for the spiral and for sigmoid networks, whose loss can sit on a plateau for a few
   * hundred epochs before falling again.
   */
  patience: 400,
  /** Relative loss improvement that counts as progress. */
  minGain: 0.01,
  /** A safety limit on epochs per session; the learner can always continue with another session. */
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

  /** Feed each epoch's status; returns why training should stop, or null to go on. */
  next(s: Pick<Status, 'loss' | 'wrong'>): Outcome | null {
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

/** A trained model kept for comparison: the model itself (never trained again) and its boundary. */
export interface Snapshot {
  key: string;
  exp: Experiment;
  grid: Grid;
}

/**
 * Trained models kept for comparison, one per data arrangement (the same points, split and noise), the oldest
 * dropped beyond `max`. An untrained model is never kept, and a model is never compared with itself or with a
 * model trained on different data.
 */
export class Snapshots {
  private readonly kept = new Map<string, Snapshot>();
  constructor(private readonly max = 4) {}

  /** Keep `e` if it has been trained; returns whether it was kept. */
  keep(e: Experiment | null, res: number): boolean {
    if (!e || e.status.updates === 0) return false;
    const key = dataKey(e.data);
    this.kept.delete(key);
    this.kept.set(key, { key, exp: e, grid: e.grid(res) });
    while (this.kept.size > this.max) this.kept.delete(this.kept.keys().next().value as string);
    return true;
  }

  /** The kept model trained on exactly `e`'s data, other than `e` itself. */
  previous(e: Experiment | null): Snapshot | undefined {
    if (!e) return undefined;
    const s = this.kept.get(dataKey(e.data));
    return s && s.exp !== e ? s : undefined;
  }

  get size(): number {
    return this.kept.size;
  }
}
