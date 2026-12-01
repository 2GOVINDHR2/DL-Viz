/**
 * Page 2.3's computations (ADR-119). Every network runs on DL-VizLab's engine (`probe`), as on Pages 2.1 and 2.2:
 * one forward pass gives each layer's weighted sum (u), pre-activation (z) and output (a); each neuron's per-input
 * contributions come from engine runs of that layer alone on its actual inputs, one input at a time. Decision regions
 * are the engine's scores over a grid. The page shows these values; it computes nothing itself.
 *
 * The step function is not one of the engine's activations, so it is defined here (`step`), and only drawn and
 * compared with the threshold rule; no network on the page uses it.
 */
import type { Activation, ModelConfig } from '../../core/layers/model';
import { probe } from '../engine/probe';
import type { NeuronTrace } from '../page21/compute';
import { THRESHOLD, type ActName, type DenseLayer } from './data';

export interface NeuronStep extends NeuronTrace {
  act: Activation;
}
export interface NetRun {
  x: number[];
  /** Each layer's neurons, in order; layer k's inputs are layer k − 1's outputs of this same forward pass. */
  layers: NeuronStep[][];
  /** The last neuron's output. */
  score: number;
}

const model = (inputs: number, layers: DenseLayer[]): ModelConfig => ({
  inputShape: [inputs],
  layers: layers.map((l) => ({ type: 'dense', units: l.b.length, activation: l.act })),
});
/** The engine's weight layout is input-major: W[i × units + j] connects input i to unit j. */
const params = (layers: DenseLayer[]) =>
  Object.fromEntries(
    layers.flatMap((l, k) => {
      const inputs = l.w[0].length;
      const W = Array.from({ length: inputs }, (_, i) => l.w.map((row) => row[i])).flat();
      return [
        [`L${k + 1}.W`, W],
        [`L${k + 1}.b`, [...l.b]],
      ];
    }),
  );
const oneAtATime = (x: readonly number[]) => x.map((v, i) => x.map((_, k) => (k === i ? v : 0)));

/** One forward pass of a dense network on one input. */
export function runNet(layers: DenseLayer[], x: readonly number[]): NetRun {
  const run = probe({ model: model(x.length, layers), params: params(layers), xs: [[...x]] }).examples[0]
    .layers;
  let input = [...x];
  const out: NeuronStep[][] = layers.map((l, k) => {
    const v = run[`L${k + 1}`];
    // Contributions: this layer alone, on its actual inputs, one input at a time.
    const single = probe({
      model: model(input.length, [l]),
      params: params([l]),
      xs: oneAtATime(input),
    }).examples;
    const neurons = l.b.map((b, j) => ({
      x: [...input],
      w: [...l.w[j]],
      b,
      contributions: single.map((e) => e.layers.L1.u![j]),
      sum: v.u![j],
      z: v.z![j],
      score: v.a![j],
      act: l.act,
    }));
    input = [...v.a!];
    return neurons;
  });
  return { x: [...x], layers: out, score: input[0] };
}

/** The predicted class: 1 when the score is at or above the threshold. */
export const predict = (score: number, threshold = THRESHOLD): 0 | 1 => (score >= threshold ? 1 : 0);

/**
 * The network's score over an n × n grid of a plane (rows top to bottom), one engine forward pass for all cells.
 * `at(u, v)` turns a point of the plane into the network's full input (Passage 1 fills in the fixed features).
 */
export function scoreGrid(
  layers: DenseLayer[],
  at: (u: number, v: number) => number[],
  n: number,
  lo: number,
  hi: number,
): number[][] {
  const step = (hi - lo) / n;
  const xs: number[][] = [];
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) xs.push(at(lo + (c + 0.5) * step, hi - (r + 0.5) * step));
  const run = probe({ model: model(xs[0].length, layers), params: params(layers), xs });
  const last = `L${layers.length}`;
  const s = run.examples.map((e) => e.layers[last].a![0]);
  return Array.from({ length: n }, (_, r) => s.slice(r * n, (r + 1) * n));
}

/**
 * The single affine map a network computes when every hidden layer is linear: the output's pre-activation as
 * z = w·x + b. Composed layer by layer (W ← Wₖ·W, b ← Wₖ·b + bₖ). Used to state the collapsed line; the unit tests
 * check it against the engine's z.
 */
export function composeLinear(layers: DenseLayer[]): { w: number[]; b: number } {
  if (layers.slice(0, -1).some((l) => l.act !== 'linear')) throw new Error('hidden layers are not linear');
  let W = layers[0].w.map((r) => [...r]);
  let B = [...layers[0].b];
  for (const l of layers.slice(1)) {
    W = l.w.map((row) => W[0].map((_, i) => row.reduce((s, v, k) => s + v * W[k][i], 0)));
    B = l.w.map((row, j) => row.reduce((s, v, k) => s + v * B[k], 0) + l.b[j]);
  }
  return { w: W[0], b: B[0] };
}

/** The step function: 1 when z ≥ 0, else 0. The engine has no step activation; this is its definition. */
export const step = (z: number): number => (z >= 0 ? 1 : 0);

/** An activation function's values at the given points: the engine's (one neuron, weight 1, bias 0), or `step`. */
export function activationValues(name: ActName, zs: number[]): number[] {
  if (name === 'step') return zs.map(step);
  const run = probe({
    model: { inputShape: [1], layers: [{ type: 'dense', units: 1, activation: name }] },
    params: { 'L1.W': [1], 'L1.b': [0] },
    xs: zs.map((z) => [z]),
  });
  return run.examples.map((e) => e.layers.L1.a![0]);
}

/** How many of the points a network puts on the side of their own class. */
export function correctCount(layers: DenseLayer[], pts: { x: number; y: number; c: 0 | 1 }[]): number {
  return pts.filter((p) => predict(runNet(layers, [p.x, p.y]).score) === p.c).length;
}
