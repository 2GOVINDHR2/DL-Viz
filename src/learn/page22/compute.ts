/**
 * Page 2.2's computations (ADR-118). Neurons and networks run on DL-VizLab's engine (`probe`), exactly as in Page 2.1;
 * the line geometry of Passage 3 is plain analytic geometry. The page shows these results; it computes nothing itself.
 */
import type { ModelConfig } from '../../core/layers/model';
import { probe } from '../engine/probe';
import { neuronTrace, type NeuronTrace } from '../page21/compute';
import { SINGLE, THRESHOLD, XOR, XOR_NET, type Bit } from './data';

export type { NeuronTrace } from '../page21/compute';

/** The predicted output: 1 when the score is at or above the threshold. */
export const predict = (score: number, threshold = THRESHOLD): Bit => (score >= threshold ? 1 : 0);

/** The single illustrative neuron on (A, B). */
export const singleTrace = (a: number, b: number): NeuronTrace => neuronTrace([a, b], SINGLE.w, SINGLE.b);

export interface XorTrace {
  x: number[];
  hidden: NeuronTrace[];
  /** The output neuron; its inputs are exactly the hidden outputs of the same forward pass. */
  output: NeuronTrace;
}

const NET: ModelConfig = {
  inputShape: [2],
  layers: [
    { type: 'dense', units: 2, activation: 'sigmoid' },
    { type: 'dense', units: 1, activation: 'sigmoid' },
  ],
};
/** The engine's weight layout is input-major: W[i × units + j] connects input i to unit j. */
const PARAMS = {
  'L1.W': [0, 1].flatMap((i) => XOR_NET.hidden.map((h) => h.w[i])),
  'L1.b': XOR_NET.hidden.map((h) => h.b),
  'L2.W': [...XOR_NET.output.w],
  'L2.b': [XOR_NET.output.b],
};
const OUT: ModelConfig = { inputShape: [2], layers: [{ type: 'dense', units: 1, activation: 'sigmoid' }] };
const oneAtATime = (x: readonly number[]) => x.map((v, i) => x.map((_, k) => (k === i ? v : 0)));

/** One forward pass of the 2–2–1 network, with each neuron's per-input contributions. */
export function xorTrace(a: number, b: number): XorTrace {
  const x = [a, b];
  const run = probe({ model: NET, params: PARAMS, xs: [x] }).examples[0].layers;
  const single = probe({ model: NET, params: PARAMS, xs: oneAtATime(x) }).examples;
  const hidden = XOR_NET.hidden.map((h, j) => ({
    x: [...x],
    w: [...h.w],
    b: h.b,
    contributions: single.map((e) => e.layers.L1.u![j]),
    sum: run.L1.u![j],
    z: run.L1.z![j],
    score: run.L1.a![j],
  }));
  const h = run.L1.a!;
  const parts = probe({
    model: OUT,
    params: { 'L1.W': [...XOR_NET.output.w], 'L1.b': [XOR_NET.output.b] },
    xs: oneAtATime(h),
  }).examples.map((e) => e.layers.L1.u![0]);
  return {
    x,
    hidden,
    output: {
      x: [...h],
      w: [...XOR_NET.output.w],
      b: XOR_NET.output.b,
      contributions: parts,
      sum: run.L2.u![0],
      z: run.L2.z![0],
      score: run.L2.a![0],
    },
  };
}

/** Each XOR row through the network: hidden outputs, score, prediction, and whether it matches XOR. */
export const xorTable = () =>
  XOR.map((r) => {
    const t = xorTrace(r.a, r.b);
    const p = predict(t.output.score);
    return { ...r, t, predicted: p, ok: p === r.y };
  });

/** Each XOR row through the single neuron. */
export const singleTable = () =>
  XOR.map((r) => {
    const t = singleTrace(r.a, r.b);
    const p = predict(t.score);
    return { ...r, t, predicted: p, ok: p === r.y };
  });

/**
 * The network's (or the single neuron's) score over a grid of the input plane, for shading its decision regions.
 * Each cell is one engine forward pass at the cell's centre.
 */
export function scoreGrid(kind: 'single' | 'network', n: number, lo: number, hi: number): number[][] {
  const step = (hi - lo) / n;
  const pts: number[][] = [];
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) pts.push([lo + (c + 0.5) * step, hi - (r + 0.5) * step]);
  const scores =
    kind === 'network'
      ? probe({ model: NET, params: PARAMS, xs: pts }).examples.map((e) => e.layers.L2.a![0])
      : probe({ model: OUT, params: { 'L1.W': [...SINGLE.w], 'L1.b': [SINGLE.b] }, xs: pts }).examples.map(
          (e) => e.layers.L1.a![0],
        );
  return Array.from({ length: n }, (_, r) => scores.slice(r * n, (r + 1) * n));
}

/* ------------------------------------------------------------------ Passage 3: a straight line */

export interface Pt {
  x: number;
  y: number;
}

/** Which side of the line through p and q a point lies on: +1, −1, or 0 (on the line). */
export function side(p: Pt, q: Pt, s: Pt): -1 | 0 | 1 {
  const v = (q.x - p.x) * (s.y - p.y) - (q.y - p.y) * (s.x - p.x);
  return Math.abs(v) < 1e-12 ? 0 : v > 0 ? 1 : -1;
}

export interface LineResult {
  /** The side of each XOR point (in XOR order). */
  sides: (-1 | 0 | 1)[];
  /** The class given to the + side (the other side gets the other class): whichever labels more points correctly. */
  plusClass: Bit;
  /** For each XOR point, whether it lands on the side of its own class (a point on the line is not separated). */
  correct: boolean[];
  count: number;
}

/**
 * How a straight line separates the four XOR points. A line splits the plane into two sides; it does not say which
 * side is which class, so each side is given the class that separates more points correctly. A point on the line is
 * on neither side and counts as not separated.
 */
export function lineResult(p: Pt, q: Pt): LineResult {
  const sides = XOR.map((r) => side(p, q, { x: r.a, y: r.b }));
  const score = (plus: Bit) =>
    XOR.map((r, i) => sides[i] !== 0 && (sides[i] === 1 ? plus : ((1 - plus) as Bit)) === r.y);
  const one = score(1);
  const zero = score(0);
  const n1 = one.filter(Boolean).length;
  const n0 = zero.filter(Boolean).length;
  return n1 >= n0
    ? { sides, plusClass: 1, correct: one, count: n1 }
    : { sides, plusClass: 0, correct: zero, count: n0 };
}
