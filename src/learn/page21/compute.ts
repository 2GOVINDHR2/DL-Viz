/**
 * Page 2.1's computations (ADR-116), all run by DL-VizLab's engine (`probe`): the single neuron and the 4–3–1
 * network. The page never computes a neuron itself; it shows what the engine returned.
 *
 * - A layer's weighted sum before the bias (u), after the bias (z) and its output (a) come from one engine run.
 * - Each input's contribution (xᵢ × wᵢ) is the weighted sum of an engine run with only that input non-zero.
 * - In the network, the output neuron's inputs are the hidden layer's outputs from the same forward pass.
 */
import type { ModelConfig } from '../../core/layers/model';
import { probe } from '../engine/probe';
import { NETWORK, THRESHOLD, type Label } from './data';

const dense = (inputs: number, units: number): ModelConfig => ({
  inputShape: [inputs],
  layers: [{ type: 'dense', units, activation: 'sigmoid' }],
});
const NET: ModelConfig = {
  inputShape: [4],
  layers: [
    { type: 'dense', units: 3, activation: 'sigmoid' },
    { type: 'dense', units: 1, activation: 'sigmoid' },
  ],
};

/** One input at a time: [x₁,0,0,0], [0,x₂,0,0], … */
const oneAtATime = (x: readonly number[]) => x.map((v, i) => x.map((_, k) => (k === i ? v : 0)));

export interface NeuronTrace {
  x: number[];
  w: number[];
  b: number;
  /** xᵢ × wᵢ for each input. */
  contributions: number[];
  /** The contributions added up (before the bias). */
  sum: number;
  /** sum + bias. */
  z: number;
  /** The sigmoid of z: the neuron's score, between 0 and 1. */
  score: number;
}

/** One neuron (sigmoid activation) on one email. Weight i connects input i to the neuron. */
export function neuronTrace(x: readonly number[], w: readonly number[], b: number): NeuronTrace {
  const model = dense(x.length, 1);
  const params = { 'L1.W': [...w], 'L1.b': [b] };
  const run = probe({ model, params, xs: [[...x]] }).examples[0].layers.L1;
  const parts = probe({ model, params, xs: oneAtATime(x) }).examples.map((e) => e.layers.L1.u![0]);
  return { x: [...x], w: [...w], b, contributions: parts, sum: run.u![0], z: run.z![0], score: run.a![0] };
}

export interface NetworkTrace {
  x: number[];
  hidden: NeuronTrace[];
  /** The output neuron: its inputs are exactly the hidden outputs of this forward pass. */
  output: NeuronTrace;
}

/** The engine's weight layout is input-major: W[i × units + j] connects input i to unit j. */
const W1 = [0, 1, 2, 3].flatMap((i) => NETWORK.hidden.map((h) => h.w[i]));
const B1 = NETWORK.hidden.map((h) => h.b);
const NET_PARAMS = {
  'L1.W': W1,
  'L1.b': B1,
  'L2.W': [...NETWORK.output.w],
  'L2.b': [NETWORK.output.b],
};

/** The 4–3–1 network on one email: one forward pass of the engine, plus each neuron's per-input contributions. */
export function networkTrace(x: readonly number[]): NetworkTrace {
  const run = probe({ model: NET, params: NET_PARAMS, xs: [[...x]] }).examples[0].layers;
  const single = probe({ model: NET, params: NET_PARAMS, xs: oneAtATime(x) }).examples;
  const hidden: NeuronTrace[] = NETWORK.hidden.map((h, j) => ({
    x: [...x],
    w: [...h.w],
    b: h.b,
    contributions: single.map((e) => e.layers.L1.u![j]),
    sum: run.L1.u![j],
    z: run.L1.z![j],
    score: run.L1.a![j],
  }));
  // The output neuron's inputs are the hidden outputs of this very forward pass.
  const h = run.L1.a!;
  const parts = probe({
    model: dense(3, 1),
    params: { 'L1.W': [...NETWORK.output.w], 'L1.b': [NETWORK.output.b] },
    xs: oneAtATime(h),
  }).examples.map((e) => e.layers.L1.u![0]);
  const output: NeuronTrace = {
    x: [...h],
    w: [...NETWORK.output.w],
    b: NETWORK.output.b,
    contributions: parts,
    sum: run.L2.u![0],
    z: run.L2.z![0],
    score: run.L2.a![0],
  };
  return { x: [...x], hidden, output };
}

/** The predicted classification: suspicious when the score is at or above the threshold. */
export const classify = (score: number, threshold = THRESHOLD): Label =>
  score >= threshold ? 'suspicious' : 'legitimate';
