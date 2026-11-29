/**
 * Experiment 04's engine readings before and after training (ADR-108). Everything here is a real engine run through
 * `TraceStore.generate` (the same path as training) or an engine probe; nothing is computed by hand:
 *  - `initialParams`: the seeded starting weights and biases, read from the run's INIT_PARAM instructions;
 *  - `oneStep`: one genuine training step on one example (forward, cross-entropy loss, backward, SGD update at the
 *    learner's learning rate), read back from its recorded instructions, then the new prediction by a probe;
 *  - `neuronCalc`: one hidden neuron's calculation for one input, with each product from a single-input run;
 *  - `predictionsWith`: the four XOR predictions (and their cross-entropy) for given parameters.
 * Runs are tiny (one or four examples, one epoch) and cached, so they are synchronous.
 */
import { resolveDataset } from '../../../core/engine/host';
import type { TrainConfig } from '../../../core/engine/session';
import type { Instruction } from '../../../core/npm/ir';
import { storeSource } from '../../../core/npm/source';
import { TraceStore } from '../../../core/npm/store';
import { GATES } from '../../../experiments/level1';
import { probe } from '../../engine/probe';

const cache = new Map<string, unknown>();
function cached<T>(key: string, make: () => T): T {
  if (!cache.has(key)) {
    if (cache.size > 64) cache.delete(cache.keys().next().value as string);
    cache.set(key, make());
  }
  return cache.get(key) as T;
}

function record(config: TrainConfig, xs: number[][], ys: number[][]): Instruction[] {
  const data = resolveDataset({ kind: 'points', name: 'exp04', xs, ys });
  const { store } = TraceStore.generate(config, data, { embedDatasetLimit: 0 });
  const src = storeSource(store);
  return src.range(0, src.length);
}

/** The seeded starting value of every parameter of `config`'s model, as the engine initialises it. */
export function initialParams(config: TrainConfig): Record<string, number[]> {
  const key = `init|${JSON.stringify({ m: config.model, s: config.seed })}`;
  return cached(key, () => {
    const ins = record({ ...config, epochs: 1, batchSize: 1, shuffle: false }, [[0, 0]], [[0]]);
    const out: Record<string, number[]> = {};
    for (const i of ins)
      if (i.kind === 'INIT_PARAM') out[String(i.meta.param)] = Array.from(i.results.value.data);
    return out;
  });
}

export interface StepParam {
  name: string;
  before: number[];
  /** The batch-mean gradient (one example here, so the example's gradient). */
  grad: number[];
  delta: number[];
  after: number[];
}

export interface OneStep {
  x: number[];
  target: number;
  prediction: number;
  loss: number;
  lr: number;
  params: StepParam[];
  /** The prediction for the same example with the updated parameters (engine probe). */
  predictionAfter: number;
  lossAfter: number;
  /** Recorded steps of the run, in order (for "see the record"). */
  length: number;
}

/** One real training step of `config` on one example, from the given starting parameters. */
export function oneStep(
  config: TrainConfig,
  start: Record<string, number[]>,
  x: number[],
  target: number,
  lr: number,
): OneStep {
  const key = `step|${JSON.stringify({ m: config.model, start, x, target, lr })}`;
  return cached(key, () => {
    const cfg: TrainConfig = {
      ...config,
      epochs: 1,
      batchSize: 1,
      shuffle: false,
      boundaryGrid: 0,
      optimizer: { type: 'sgd', lr },
      initialParams: start,
    };
    const ins = record(cfg, [x], [[target]]);
    const last = cfg.model.layers.length;
    const prediction = ins.find((i) => i.kind === 'ACTIVATE' && i.path.layer === `L${last}`)!.results.out
      .data[0];
    const loss = ins.find((i) => i.kind === 'COMPUTE_LOSS')!.results.loss.data[0];
    const names = Object.keys(start);
    const params = names.map((name) => {
      const grad = ins.find((i) => i.kind === 'GRAD_ACCUMULATE' && i.meta.param === name)!.results.grad.data;
      const delta = ins.find((i) => i.kind === 'COMPUTE_UPDATE' && i.meta.param === name)!.results.delta.data;
      const after = ins.find((i) => i.kind === 'APPLY_UPDATE' && i.meta.param === name)!.results.value.data;
      return {
        name,
        before: start[name],
        grad: Array.from(grad),
        delta: Array.from(delta),
        after: Array.from(after),
      };
    });
    const updated = Object.fromEntries(params.map((p) => [p.name, p.after]));
    const again = probe({ model: cfg.model, params: updated, xs: [x], ys: [[target]], loss: 'bce' })
      .examples[0];
    return {
      x,
      target,
      prediction,
      loss,
      lr,
      params,
      predictionAfter: again.output[0],
      lossAfter: again.loss!,
      length: ins.length,
    };
  });
}

export interface NeuronCalc {
  x: number[];
  weights: number[];
  bias: number;
  /** xᵢ × wᵢ, each from an engine run with only that input. */
  products: number[];
  z: number;
  a: number;
  activation: string;
}

/** Hidden neuron `unit` of the first layer, for input `x`, with the given parameters (engine probe). */
export function neuronCalc(
  config: TrainConfig,
  params: Record<string, number[]>,
  x: number[],
  unit: number,
): NeuronCalc {
  const first = config.model.layers[0];
  if (first.type !== 'dense') throw new Error('the first layer must be dense');
  const units = first.units;
  const layer = { inputShape: [x.length], layers: [first] };
  const one = { 'L1.W': params['L1.W'], 'L1.b': params['L1.b'] };
  const r = probe({ model: layer, params: one, xs: [x] }).examples[0].layers.L1;
  const singles = probe({
    model: layer,
    params: one,
    xs: x.map((v, i) => x.map((_, k) => (k === i ? v : 0))),
  });
  return {
    x,
    weights: x.map((_, i) => params['L1.W'][i * units + unit]),
    bias: params['L1.b'][unit],
    products: singles.examples.map((e) => e.layers.L1.u![unit]),
    z: r.z![unit],
    a: r.a![unit],
    activation: first.activation,
  };
}

export interface Prediction {
  x: number[];
  target: number;
  prediction: number;
  answer: 0 | 1;
  loss: number;
}

/** The four XOR examples through the network with the given parameters, and their cross-entropy (engine probe). */
export function predictionsWith(config: TrainConfig, params: Record<string, number[]>): Prediction[] {
  const g = GATES.XOR;
  const r = probe({ model: config.model, params, xs: g.xs, ys: g.ys.map((y) => [y]), loss: 'bce' });
  return r.examples.map((e, i) => ({
    x: e.x,
    target: g.ys[i],
    prediction: e.output[0],
    answer: e.output[0] >= 0.5 ? 1 : 0,
    loss: e.loss!,
  }));
}

export interface BatchSteps {
  lr: number;
  /** The first update's step for each parameter (all four examples together, one batch). */
  firstStep: Record<string, number[]>;
  /** Average cross-entropy over the four examples before, after one step and after `steps` steps. */
  before: number;
  afterOne: number;
  afterMany: number;
  steps: number;
}

/**
 * Real full-batch training steps on the four XOR examples from `start` (no shuffling, one batch of 4 per step):
 * the first update's steps, and the average loss after one step and after `steps` steps (engine probes).
 */
export function batchSteps(
  config: TrainConfig,
  start: Record<string, number[]>,
  lr: number,
  steps = 20,
): BatchSteps {
  const key = `batch|${JSON.stringify({ m: config.model, start, lr, steps })}`;
  return cached(key, () => {
    const g = GATES.XOR;
    const run = (n: number) =>
      record(
        {
          ...config,
          epochs: n,
          batchSize: 4,
          shuffle: false,
          boundaryGrid: 0,
          optimizer: { type: 'sgd', lr },
          initialParams: start,
        },
        g.xs,
        g.ys.map((y) => [y]),
      );
    const finalOf = (ins: Instruction[]) => {
      const out: Record<string, number[]> = {};
      for (const i of ins)
        if (i.kind === 'APPLY_UPDATE') out[String(i.meta.param)] = Array.from(i.results.value.data);
      return out;
    };
    const one = run(1);
    const firstStep: Record<string, number[]> = {};
    for (const i of one)
      if (i.kind === 'COMPUTE_UPDATE') firstStep[String(i.meta.param)] = Array.from(i.results.delta.data);
    const mean = (p: Record<string, number[]>) => {
      const l = predictionsWith(config, p).map((q) => q.loss);
      return l.reduce((a, b) => a + b, 0) / l.length;
    };
    return {
      lr,
      firstStep,
      before: mean(start),
      afterOne: mean(finalOf(one)),
      afterMany: mean(finalOf(run(steps))),
      steps,
    };
  });
}
