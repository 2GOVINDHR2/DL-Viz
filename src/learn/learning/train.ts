/**
 * Stage 3's training runs (ADR-129): gradient descent on the experiment's 2–2–2–1 network, executed by the engine's
 * own training loop (`TrainingSession`), never re-implemented here.
 *
 * One iteration is one engine batch over the whole dataset (full-batch gradient descent):
 *   1. forward pass of every example with the current parameters, and the loss L = mean of (ŷ − y)²;
 *   2. backward pass of every example; the gradient of L is the mean of the per-example gradients;
 *   3. every weight and every bias is updated: θ ← θ − η·∂L/∂θ (the engine's SGD, Δ = −η·g);
 *   4. the next iteration starts from the updated parameters, so its gradients are recalculated.
 * The engine records each parameter's value before, gradient, step and value after; this module only reads them.
 *
 * A `Trainer` owns one engine session, so runs never share or overwrite state. Changing the learning rate resumes
 * the engine from a checkpoint of the same session with the new rate, so it affects later updates only.
 */
import { resolveDataset } from '../../core/engine/host';
import type { DatasetSpec } from '../../core/engine/protocol';
import { TrainingSession, type TrainConfig } from '../../core/engine/session';
import type { Tensor } from '../../core/tensor/tensor';
import { HOUSES, NODES, features, type House, type Layer } from './experiment';

/** The gradient of the loss for one layer, shaped like the layer: w[j][i] for neuron j's weight on input i. */
export interface LayerGrad {
  w: number[][];
  b: number[];
}

/** One iteration of gradient descent, as the engine ran it. */
export interface Iter {
  /** 0 for the first update. */
  k: number;
  /** The learning rate this update used. */
  lr: number;
  /** The parameters this iteration's forward pass used. */
  before: Layer[];
  /** The prediction for every example with `before`. */
  preds: number[];
  /** L = mean of (ŷ − y)² with `before`. */
  loss: number;
  /** ∂L/∂θ at `before`, for every weight and bias. */
  grads: LayerGrad[];
  /** The parameters after the update: before − lr·grads. */
  after: Layer[];
  /** The loss with `after` (the engine's evaluation at the end of the iteration). */
  lossAfter: number;
}

export interface TrainData {
  id: string;
  name: string;
  xs: number[][];
  ys: number[];
  /** Names of the two inputs and of the target. */
  inputs: [string, string];
  target: string;
}

/** The experiment's houses as the 2–2–2–1 network sees them: A = area ÷ 100, R = rooms, target = price in lakh. */
export function housesData(houses: readonly House[] = HOUSES): TrainData {
  return {
    id: houses.length === 1 ? `house-${houses[0].id}` : 'houses',
    name: houses.length === 1 ? `The ${houses[0].area} m² house` : 'The three houses',
    xs: houses.map(features),
    ys: houses.map((h) => h.actual),
    inputs: ['A', 'R'],
    target: 'price (lakh)',
  };
}

/** Datasets from the engine's own generators (two inputs, target 0 or 1). */
export function engineData(spec: DatasetSpec, name: string): TrainData {
  const d = resolveDataset(spec);
  const n = d.xs.shape[0];
  if (d.xs.shape[1] !== 2 || d.ys.shape[1] !== 1)
    throw new Error(`${name}: the 2–2–2–1 network needs two inputs and one target`);
  return {
    id: spec.kind,
    name,
    xs: Array.from({ length: n }, (_, r) => [d.xs.data[2 * r], d.xs.data[2 * r + 1]]),
    ys: Array.from({ length: n }, (_, r) => d.ys.data[r]),
    inputs: ['x₁', 'x₂'],
    target: 'class (0 or 1)',
  };
}

/* ------------------------------------------------------------------ parameters ⇄ engine */

const modelOf = (layers: Layer[]): TrainConfig['model'] => ({
  inputShape: [layers[0].w[0].length],
  layers: layers.map((l) => ({ type: 'dense', units: l.b.length, activation: l.act })),
});

/** The engine's parameter record (weights input-major: W[i·units + j]). */
export function toEngine(layers: Layer[]): Record<string, number[]> {
  return Object.fromEntries(
    layers.flatMap((l, k) => [
      [`L${k + 1}.W`, Array.from({ length: l.w[0].length }, (_, i) => l.w.map((row) => row[i])).flat()],
      [`L${k + 1}.b`, [...l.b]],
    ]),
  );
}

const read = (t: Tensor) => Array.from(t.data);

/** Engine tensors (by name) back into layers shaped like `like`. */
function fromEngine(get: (name: string) => number[], like: Layer[]): LayerGrad[] {
  return like.map((l, k) => {
    const units = l.b.length;
    const W = get(`L${k + 1}.W`);
    return {
      w: Array.from({ length: units }, (_, j) =>
        Array.from({ length: l.w[0].length }, (_, i) => W[i * units + j]),
      ),
      b: get(`L${k + 1}.b`),
    };
  });
}
const asLayers = (g: LayerGrad[], like: Layer[]): Layer[] => g.map((x, k) => ({ ...x, act: like[k].act }));

/* ------------------------------------------------------------------ one training run */

export class Trainer {
  readonly data: TrainData;
  readonly start: Layer[];
  readonly history: Iter[] = [];
  private session: TrainingSession;
  private rate: number;
  private dataset;
  /** True once an update produced a value that is not a finite number. */
  diverged = false;

  constructor(start: Layer[], data: TrainData, lr: number) {
    this.data = data;
    this.start = start.map((l) => ({ w: l.w.map((r) => [...r]), b: [...l.b], act: l.act }));
    this.rate = lr;
    this.dataset = resolveDataset({
      kind: 'points',
      name: data.id,
      xs: data.xs,
      ys: data.ys.map((y) => [y]),
    });
    this.session = new TrainingSession(this.config(lr), this.dataset);
  }

  private config(lr: number): TrainConfig {
    return {
      model: modelOf(this.start),
      loss: 'mse',
      optimizer: { type: 'sgd', lr },
      batchSize: this.data.xs.length,
      epochs: Number.MAX_SAFE_INTEGER,
      seed: 0,
      shuffle: false,
      initialParams: toEngine(this.start),
    };
  }

  get lr(): number {
    return this.rate;
  }

  /** Later updates use `lr`; the engine resumes from this run's own checkpoint, so nothing done is changed. */
  setLr(lr: number): void {
    if (lr === this.rate) return;
    this.rate = lr;
    this.session = new TrainingSession(this.config(lr), this.dataset, this.session.checkpoint());
  }

  /** The current parameters (after the last update). */
  params(): Layer[] {
    const p = this.session.parameters();
    return asLayers(
      fromEngine((n) => read(p.get(n)!), this.start),
      this.start,
    );
  }

  /** One full-batch iteration: forward, loss, backward, update. Returns null once the run has diverged. */
  step(): Iter | null {
    if (this.diverged) return null;
    const s = this.session;
    s.beginEpoch();
    const rec = s.runBatch();
    const end = s.endEpoch();
    const byName = new Map(rec.updates.map((u) => [u.name, u]));
    const before = asLayers(
      fromEngine((n) => read(byName.get(n)!.before), this.start),
      this.start,
    );
    const after = asLayers(
      fromEngine((n) => read(byName.get(n)!.after), this.start),
      this.start,
    );
    const grads = fromEngine((n) => read(byName.get(n)!.grad), this.start);
    const preds = [...rec.samples].sort((a, b) => a.index - b.index).map((x) => x.output.value.data[0]);
    const it: Iter = {
      k: this.history.length,
      lr: this.rate,
      before,
      preds,
      loss: rec.loss,
      grads,
      after,
      lossAfter: end.eval.loss,
    };
    this.history.push(it);
    if (
      !Number.isFinite(it.lossAfter) ||
      after.some((l) => l.b.concat(l.w.flat()).some((v) => !Number.isFinite(v)))
    )
      this.diverged = true;
    return it;
  }

  /** Up to n iterations (fewer if the run diverges). */
  run(n: number): Iter[] {
    const out: Iter[] = [];
    for (let i = 0; i < n; i++) {
      const it = this.step();
      if (!it) break;
      out.push(it);
    }
    return out;
  }

  /** Predictions with the current parameters (the engine's forward pass, no update). */
  predictions(): number[] {
    return read(this.session.predict(this.dataset.xs));
  }
}

/* ------------------------------------------------------------------ naming the parameters */

export interface ParamRef {
  /** e.g. "w:A-H1" or "b:H1". */
  id: string;
  kind: 'w' | 'b';
  /** Layer index (0 = into the first hidden layer). */
  layer: number;
  j: number;
  i: number;
  from?: string;
  to: string;
}

/** Every trainable parameter of the 2–2–2–1 network: ten weights and five biases, layer by layer. */
export function paramRefs(): ParamRef[] {
  const L = NODES.n2221;
  const out: ParamRef[] = [];
  for (let l = 0; l < L.length - 1; l++) {
    L[l + 1].forEach((to, j) =>
      L[l].forEach((from, i) => out.push({ id: `w:${from}-${to}`, kind: 'w', layer: l, j, i, from, to })),
    );
    L[l + 1].forEach((to, j) => out.push({ id: `b:${to}`, kind: 'b', layer: l, j, i: 0, to }));
  }
  return out;
}

/** A parameter's value in a set of layers (or its gradient in a set of layer gradients). */
export const valueOf = (p: ParamRef, layers: LayerGrad[]): number =>
  p.kind === 'w' ? layers[p.layer].w[p.j][p.i] : layers[p.layer].b[p.j];

/** Layers with one weight replaced (for trying a value; the original is not changed). */
export function withParam(layers: Layer[], p: ParamRef, v: number): Layer[] {
  return layers.map((l, k) => ({
    act: l.act,
    b: k === p.layer && p.kind === 'b' ? l.b.map((x, j) => (j === p.j ? v : x)) : [...l.b],
    w: l.w.map((row, j) =>
      row.map((x, i) => (k === p.layer && p.kind === 'w' && j === p.j && i === p.i ? v : x)),
    ),
  }));
}

/** Runs of several learning rates from identical starting parameters, one after another, each with its own session. */
export function compareRates(start: Layer[], data: TrainData, rates: number[], n: number): Trainer[] {
  return rates.map((lr) => {
    const t = new Trainer(start, data, lr);
    t.run(n);
    return t;
  });
}

/**
 * Starting parameters from the engine's own initialiser for a seed (the values a training run with that seed and no
 * given parameters would start from), shaped like `like`.
 */
export function randomStart(like: Layer[], seed: number): Layer[] {
  const s = new TrainingSession(
    {
      model: modelOf(like),
      loss: 'mse',
      optimizer: { type: 'sgd', lr: 0 },
      batchSize: 1,
      epochs: 1,
      seed,
      shuffle: false,
    },
    resolveDataset({ kind: 'points', name: 'init', xs: [like[0].w[0].map(() => 0)], ys: [[0]] }),
  );
  const p = s.parameters();
  return asLayers(
    fromEngine((n) => read(p.get(n)!), like),
    like,
  );
}
