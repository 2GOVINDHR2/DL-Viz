/**
 * The Learning phase's experiment, "How Neural Networks Learn" (ADR-120). One network, one dataset, one parameter
 * state, shared by every stage:
 *
 * - Stage 1 (built): loss and prediction error, on this network's predictions.
 * - Stage 2 (planned): gradients and backpropagation, on the same network, data and parameters.
 * - Stage 3 (planned): weight updates, changing these same parameters.
 *
 * The dataset is three houses (area in square metres → price in lakh). The network is a single neuron with no
 * activation: price = w · area + b. Its starting parameters, w = 0.4 lakh per m² and b = 0, predict 40, 56 and 84
 * for the three houses. Predictions and losses are run on DL-VizLab's engine (`probe`), whose MSE loss is the
 * mean of (ŷ − y)²; the engine's run also records the backward instructions Stage 2 will read.
 */
import { useSyncExternalStore } from 'react';
import type { ModelConfig } from '../../core/layers/model';
import { probe } from '../engine/probe';

export interface House {
  id: string;
  /** Area in square metres. */
  area: number;
  /** Actual price in lakh. */
  actual: number;
}

/** The three houses of the experiment. The first is the one Stage 1 starts with. */
export const HOUSES: readonly House[] = [
  { id: 'h1', area: 100, actual: 45 },
  { id: 'h2', area: 140, actual: 60 },
  { id: 'h3', area: 210, actual: 80 },
];

export interface Params {
  /** Lakh per square metre. */
  w: number;
  /** Lakh. */
  b: number;
}

/** The network's starting parameters. */
export const START: Readonly<Params> = { w: 0.4, b: 0 };

export const MODEL: ModelConfig = {
  inputShape: [1],
  layers: [{ type: 'dense', units: 1, activation: 'linear' }],
};

export interface Run {
  /** The network's prediction for each house, in lakh. */
  predictions: number[];
  /** The engine's loss for each house: (ŷ − y)². */
  losses: number[];
  /** The mean of those losses: the network's MSE on the dataset. */
  mse: number;
}

/** The network on every house, with the engine's loss. */
export function runNetwork(p: Params, houses: readonly House[] = HOUSES): Run {
  const r = probe({
    model: MODEL,
    params: { 'L1.W': [p.w], 'L1.b': [p.b] },
    xs: houses.map((h) => [h.area]),
    ys: houses.map((h) => [h.actual]),
    loss: 'mse',
  });
  const predictions = r.examples.map((e) => e.output[0]);
  const losses = r.examples.map((e) => e.loss ?? NaN);
  return { predictions, losses, mse: losses.reduce((s, v) => s + v, 0) / losses.length };
}

/* ------------------------------------------------------------------ the shared parameter state */

// One parameter state for the whole experiment, kept for the session, so every stage works on the same network.
// Stage 1 only reads it; the later stages will update it (`setParams`).
let current: Params = { ...START };
const listeners = new Set<() => void>();

export function getParams(): Params {
  return current;
}
export function setParams(p: Params): void {
  current = { ...p };
  listeners.forEach((f) => f());
}
export function resetParams(): void {
  setParams(START);
}
export function useParams(): Params {
  return useSyncExternalStore(
    (f) => {
      listeners.add(f);
      return () => listeners.delete(f);
    },
    getParams,
    getParams,
  );
}

/** The experiment's stages. Only Stage 1 is built; the others are named so the learner sees where this leads. */
export const STAGES = [
  { n: 1, title: 'Loss and Prediction Error', built: true },
  { n: 2, title: 'Gradients and Backpropagation', built: false },
  { n: 3, title: 'Weight Updates and Observing Learning', built: false },
] as const;
