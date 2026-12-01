/**
 * The Learning phase's experiment, "How Neural Networks Learn" (ADR-120). One network, one dataset, one parameter
 * state, shared by every stage:
 *
 * - Stage 1 (built): loss and prediction error, on this network's predictions.
 * - Stage 2 (built, ADR-121): gradients and backpropagation, on the same data and loss; it starts from this
 *   neuron and continues on networks with hidden layers (below), whose parameters it never changes.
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
  /** Bedrooms (the second input of Stage 2's hidden-layer networks). */
  rooms: number;
  /** Actual price in lakh. */
  actual: number;
}

/** The three houses of the experiment. The first is the one Stage 1 starts with. */
export const HOUSES: readonly House[] = [
  { id: 'h1', area: 100, rooms: 2, actual: 45 },
  { id: 'h2', area: 140, rooms: 3, actual: 60 },
  { id: 'h3', area: 210, rooms: 4, actual: 80 },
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

/** The experiment's stages. Stages 1 and 2 are built; Stage 3 is named so the learner sees where this leads. */
export const STAGES = [
  { n: 1, title: 'Loss and Prediction Error', built: true },
  { n: 2, title: 'Gradients and Backpropagation', built: true },
  { n: 3, title: 'Weight Updates and Observing Learning', built: false },
] as const;

/* ------------------------------------------------------------------ Stage 2: networks with hidden layers */

/**
 * Stage 2 continues with the same houses and the same loss (MSE), on networks with hidden layers. These take two
 * inputs: A, the area in hundreds of square metres (1.0, 1.4, 2.1), and R, the number of bedrooms (2, 3, 4). Hidden
 * neurons use the sigmoid; the output neuron has no activation (a price can be any number). Parameters are fixed and
 * set by hand; Stage 3 will change them, through `setNet`.
 */
export interface Layer {
  /** w[j][i]: neuron j's weight on input i. */
  w: number[][];
  b: number[];
  act: 'sigmoid' | 'linear';
}
export type NetId = 'n221' | 'n2221';

/** A house as the hidden-layer networks see it: [A, R]. */
export const features = (h: House): number[] => [h.area / 100, h.rooms];

/** Node names, layer by layer. */
export const NODES: Record<NetId, string[][]> = {
  n221: [['A', 'R'], ['H1', 'H2'], ['Out']],
  n2221: [['A', 'R'], ['H1', 'H2'], ['G1', 'G2'], ['Out']],
};

const FIRST: Layer = {
  w: [
    [1.4, -0.2],
    [-1.1, -0.3],
  ],
  b: [-1.1, 1.5],
  act: 'sigmoid',
};

/**
 * The starting parameters.
 * - 2–2–1: H1 = σ(1.4A − 0.2R − 1.1), H2 = σ(−1.1A − 0.3R + 1.5), ŷ = 55·H1 − 45·H2 + 40.
 * - 2–2–2–1: the same first layer; G1 = σ(4·H1 − 3·H2 − 0.5), G2 = σ(−3·H1 + 4·H2 + 0.5); ŷ = 90·G1 + 10·G2 − 5.
 */
export const START_NETS: Record<NetId, Layer[]> = {
  n221: [FIRST, { w: [[55, -45]], b: [40], act: 'linear' }],
  n2221: [
    FIRST,
    {
      w: [
        [4, -3],
        [-3, 4],
      ],
      b: [-0.5, 0.5],
      act: 'sigmoid',
    },
    { w: [[90, 10]], b: [-5], act: 'linear' },
  ],
};

const clone = (n: Layer[]): Layer[] => n.map((l) => ({ w: l.w.map((r) => [...r]), b: [...l.b], act: l.act }));
let nets: Record<NetId, Layer[]> = { n221: clone(START_NETS.n221), n2221: clone(START_NETS.n2221) };
const netListeners = new Set<() => void>();
export function getNet(id: NetId): Layer[] {
  return nets[id];
}
/** Stage 3 will call this with updated parameters. Stage 2 never does. */
export function setNet(id: NetId, layers: Layer[]): void {
  nets = { ...nets, [id]: clone(layers) };
  netListeners.forEach((f) => f());
}
export function resetNet(id: NetId): void {
  setNet(id, START_NETS[id]);
}
export function useNet(id: NetId): Layer[] {
  return useSyncExternalStore(
    (f) => {
      netListeners.add(f);
      return () => netListeners.delete(f);
    },
    () => nets[id],
    () => nets[id],
  );
}
