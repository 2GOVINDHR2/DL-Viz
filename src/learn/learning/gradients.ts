/**
 * Stage 2's computations (ADR-121): the forward pass, the loss and the backward pass of the experiment's networks,
 * all read from one engine run (`probe`), which records every step of back-propagation. Nothing here differentiates
 * by hand: the gradients are the engine's. `chain.ts` writes the chain rule out term by term from the same run's
 * forward values, and the tests check that its products give exactly these gradients.
 *
 * Per house, the loss is that house's squared error ℓ = (ŷ − y)²; the engine's ∂ℓ/∂ŷ = 2(ŷ − y). The dataset loss is
 * the MSE, the mean of the three ℓ, so its gradient is the mean of the three per-house gradients. Stage 3 will use
 * `datasetGradients` to update the parameters.
 */
import type { ModelConfig } from '../../core/layers/model';
import { probe } from '../engine/probe';
import { HOUSES, MODEL, features, runNetwork, type House, type Layer, type Params } from './experiment';

export interface LayerForward {
  /** Pre-activation z = Σ w·input + b, per neuron. */
  z: number[];
  /** Output a = f(z), per neuron. */
  a: number[];
}
export interface LayerBackward {
  /** ∂ℓ/∂z per neuron. */
  dz: number[];
  /** ∂ℓ/∂w[j][i]: the gradient of neuron j's weight on input i. */
  dw: number[][];
  /** ∂ℓ/∂b per neuron. */
  db: number[];
  /** ∂ℓ/∂(this layer's inputs): what is passed back to the previous layer (empty for the first layer: the inputs
   *  are data, and the engine does not compute their gradient). */
  dIn: number[];
}
export interface Trace {
  x: number[];
  y: number;
  layers: LayerForward[];
  yhat: number;
  /** ℓ = (ŷ − y)². */
  loss: number;
  /** ∂ℓ/∂ŷ = 2(ŷ − y). */
  dyhat: number;
  back: LayerBackward[];
}

const model = (layers: Layer[]): ModelConfig => ({
  inputShape: [layers[0].w[0].length],
  layers: layers.map((l) => ({ type: 'dense', units: l.b.length, activation: l.act })),
});
const params = (layers: Layer[]) =>
  Object.fromEntries(
    layers.flatMap((l, k) => [
      [`L${k + 1}.W`, Array.from({ length: l.w[0].length }, (_, i) => l.w.map((row) => row[i])).flat()],
      [`L${k + 1}.b`, [...l.b]],
    ]),
  );

/** One engine run over the given examples: each example's forward values, loss and backward values. */
export function traceAll(layers: Layer[], xs: number[][], ys: number[]): Trace[] {
  const r = probe({ model: model(layers), params: params(layers), xs, ys: ys.map((y) => [y]), loss: 'mse' });
  return r.examples.map((e, n) => {
    const fwd = layers.map((_, k) => ({ z: e.layers[`L${k + 1}`].z!, a: e.layers[`L${k + 1}`].a! }));
    const grad = (kind: string, layer: string | null) => {
      const ins = e.backward.find((b) => b.kind === kind && b.path.layer === layer);
      return ins ? Array.from(ins.results.grad.data) : [];
    };
    const back = layers.map((l, k) => {
      const name = `L${k + 1}`;
      const units = l.b.length;
      const inputs = l.w[0].length;
      const W = grad('GRAD_MATMUL_W', name); // input-major: W[i·units + j]
      return {
        dz: grad('GRAD_ACTIVATE', name),
        db: grad('GRAD_BIAS', name),
        dw: Array.from({ length: units }, (_, j) =>
          Array.from({ length: inputs }, (_, i) => W[i * units + j]),
        ),
        dIn: grad('GRAD_MATMUL_X', name),
      };
    });
    return {
      x: [...xs[n]],
      y: ys[n],
      layers: fwd,
      yhat: e.output[0],
      loss: e.loss!,
      dyhat: grad('GRAD_INIT', null)[0],
      back,
    };
  });
}

/** One house through a hidden-layer network. */
export const traceHouse = (layers: Layer[], h: House): Trace =>
  traceAll(layers, [features(h)], [h.actual])[0];

export interface DatasetGradients {
  traces: Trace[];
  mse: number;
  /** ∂MSE/∂w and ∂MSE/∂b per layer: the mean of the houses' gradients. */
  dw: number[][][];
  db: number[][];
}

/** The MSE over the three houses and its gradient for every parameter (what Stage 3 will use). */
export function datasetGradients(layers: Layer[], houses: readonly House[] = HOUSES): DatasetGradients {
  const traces = traceAll(
    layers,
    houses.map(features),
    houses.map((h) => h.actual),
  );
  const n = traces.length;
  const mean = (f: (t: Trace) => number) => traces.reduce((s, t) => s + f(t), 0) / n;
  return {
    traces,
    mse: mean((t) => t.loss),
    dw: layers.map((l, k) => l.w.map((row, j) => row.map((_, i) => mean((t) => t.back[k].dw[j][i])))),
    db: layers.map((l, k) => l.b.map((_, j) => mean((t) => t.back[k].db[j]))),
  };
}

/** Stage 1's network (price = w·area + b): the MSE and its gradient with respect to w and b, from the engine. */
export function neuronGradients(p: Params, houses: readonly House[] = HOUSES) {
  const r = probe({
    model: MODEL,
    params: { 'L1.W': [p.w], 'L1.b': [p.b] },
    xs: houses.map((h) => [h.area]),
    ys: houses.map((h) => [h.actual]),
    loss: 'mse',
  });
  const n = r.examples.length;
  const g = (kind: string) =>
    r.examples.reduce((s, e) => s + e.backward.find((b) => b.kind === kind)!.results.grad.data[0], 0) / n;
  return {
    predictions: r.examples.map((e) => e.output[0]),
    mse: r.examples.reduce((s, e) => s + e.loss!, 0) / n,
    dw: g('GRAD_MATMUL_W'),
    db: g('GRAD_BIAS'),
  };
}

/* ------------------------------------------------------------------ Stage 2, Section 1 (ADR-123): Stage 1's neuron */

/** Stage 1's neuron, price = w · area + b, written as one linear layer so the same engine trace reads it. */
export const neuronLayers = (p: Params): Layer[] => [{ w: [[p.w]], b: [p.b], act: 'linear' }];

export interface NeuronHouse {
  house: House;
  /** The engine's forward and backward record for this house. */
  trace: Trace;
  /** ∂ℓ/∂w and ∂ℓ/∂b for this house, from the engine's backward pass. */
  dw: number;
  db: number;
}

/**
 * Stage 1's neuron on every house, in one engine run: each house's prediction, loss and gradient contributions, and
 * the MSE and its gradients (the mean of the houses'). The same numbers as `runNetwork` and `neuronGradients`, with
 * the per-house detail that Slide 2A shows.
 */
export function neuronDataset(p: Params, houses: readonly House[] = HOUSES) {
  const traces = traceAll(
    neuronLayers(p),
    houses.map((h) => [h.area]),
    houses.map((h) => h.actual),
  );
  const rows: NeuronHouse[] = traces.map((t, n) => ({
    house: houses[n],
    trace: t,
    dw: t.back[0].dw[0][0],
    db: t.back[0].db[0],
  }));
  const mean = (f: (r: NeuronHouse) => number) => rows.reduce((s, r) => s + f(r), 0) / rows.length;
  return { rows, mse: mean((r) => r.trace.loss), dw: mean((r) => r.dw), db: mean((r) => r.db) };
}

/**
 * The MSE as a function of the weight, with the bias held fixed: one engine run per sampled weight. For this linear
 * neuron it is a convex quadratic in w (the tests check that its second differences are constant and positive).
 */
export function lossCurve(b: number, lo: number, hi: number, n = 81): { w: number; mse: number }[] {
  return Array.from({ length: n }, (_, k) => {
    const w = lo + ((hi - lo) * k) / (n - 1);
    return { w, mse: runNetwork({ w, b }).mse };
  });
}

/**
 * Where the engine's ∂MSE/∂w is zero, with the bias held fixed: bisection on the sign of the engine's gradient.
 * (For this neuron the gradient grows steadily with w, so there is exactly one such point: the curve's minimum.)
 */
export function zeroGradientW(b: number, lo = -2, hi = 2): number {
  const g = (w: number) => neuronGradients({ w, b }).dw;
  let a = lo;
  let c = hi;
  for (let k = 0; k < 60; k++) {
    const m = (a + c) / 2;
    if (g(m) < 0) a = m;
    else c = m;
  }
  return (a + c) / 2;
}

export type Sign = 'negative' | 'zero' | 'positive';
/** |∂MSE/∂w| below this counts as "about zero": with steps of 0.001 from 0.400 the closest weight is 0.403. */
export const ZERO_TOL = 2;
export const signOf = (g: number): Sign =>
  Math.abs(g) < ZERO_TOL ? 'zero' : g < 0 ? 'negative' : 'positive';
