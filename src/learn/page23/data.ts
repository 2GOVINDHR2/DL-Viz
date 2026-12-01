/**
 * Page 2.3 · From Inputs to Predictions (ADR-119): the fixed networks and data the page runs. Parameters are set by
 * hand and checked by the unit tests; nothing on this page trains. Threshold: 0.5 on a sigmoid score (z ≥ 0).
 */
import type { Activation } from '../../core/layers/model';

export const THRESHOLD = 0.5;

/** One dense layer: `w[j][i]` is neuron j's weight on input i. */
export interface DenseLayer {
  w: number[][];
  b: number[];
  act: Activation;
}

/**
 * Passage 1's 4–2–2–1 network on Page 2.1's four email characteristics (L, W, S, F), sigmoid throughout:
 * - H1 = sigmoid(6L + 6W + 1S + 6F − 3): high when the email shows links, wording or formatting signs.
 * - H2 = sigmoid(6L − 6W + 0S − 6F + 9): high unless wording and formatting are both unusual without suspicious links.
 * - G1 = sigmoid(8·H1 + 8·H2 − 12): high when H1 and H2 are both high.
 * - G2 = sigmoid(−8·H1 − 8·H2 + 12): the opposite of G1.
 * - Out = sigmoid(5·G1 − 5·G2).
 * It classifies all eight emails of Page 2.1 correctly: suspicious when there are suspicious links, or exactly one of
 * unusual wording and unusual formatting.
 */
export const EMAIL_NET: DenseLayer[] = [
  {
    w: [
      [6, 6, 1, 6],
      [6, -6, 0, -6],
    ],
    b: [-3, 9],
    act: 'sigmoid',
  },
  {
    w: [
      [8, 8],
      [-8, -8],
    ],
    b: [-12, 12],
    act: 'sigmoid',
  },
  { w: [[5, -5]], b: [0], act: 'sigmoid' },
];
export const EMAIL_IDS = [['L', 'W', 'S', 'F'], ['H1', 'H2'], ['G1', 'G2'], ['Out']];

/**
 * Passage 1's plot: a two-dimensional slice of the four-dimensional input space. The axes are unusual wording (W)
 * and unusual formatting (F); suspicious links (L) and sender reputation (S) are held at fixed values (0 or 1).
 */
export const SLICE = { x: 1, y: 3, fixed: [0, 2] } as const;

/**
 * Passage 2 · bias: one neuron, sigmoid, weights fixed at (1, 1); z = x₁ + x₂ + b. Its boundary (z = 0) is the line
 * x₁ + x₂ = −b: through the origin without bias, shifted by the bias. With b = −2.5 it separates the eight points.
 */
export const BIAS_W = [1, 1] as const;
export const BIAS_DEFAULT = -2.5;
export const BIAS_POINTS: { x: number; y: number; c: 0 | 1 }[] = [
  { x: 0.2, y: 0.4, c: 0 },
  { x: 0.6, y: 0.1, c: 0 },
  { x: 0.5, y: 0.8, c: 0 },
  { x: 1.0, y: 0.3, c: 0 },
  { x: 1.6, y: 1.8, c: 1 },
  { x: 2.2, y: 1.2, c: 1 },
  { x: 1.4, y: 2.4, c: 1 },
  { x: 2.4, y: 2.2, c: 1 },
];

/** Passage 2 · linear and nonlinear: a dataset one straight line separates, and the neuron that does it. */
export const LINEAR_POINTS: { x: number; y: number; c: 0 | 1 }[] = [
  { x: 0.1, y: 0.2, c: 0 },
  { x: 0.4, y: 0.1, c: 0 },
  { x: 0.2, y: 0.7, c: 0 },
  { x: 0.7, y: 0.3, c: 0 },
  { x: 0.9, y: 1.1, c: 1 },
  { x: 1.3, y: 0.6, c: 1 },
  { x: 0.6, y: 1.3, c: 1 },
  { x: 1.2, y: 1.2, c: 1 },
];
export const LINEAR_NEURON: DenseLayer = { w: [[4, 4]], b: [-5.6], act: 'sigmoid' }; // boundary x + y = 1.4

/** The XOR points (recalled from Page 2.2). */
export const XOR_POINTS: { x: number; y: number; c: 0 | 1 }[] = [
  { x: 0, y: 0, c: 0 },
  { x: 0, y: 1, c: 1 },
  { x: 1, y: 0, c: 1 },
  { x: 1, y: 1, c: 0 },
];

/**
 * Passage 2 · activation functions: one 2–2–1 network, the same weights and biases in both configurations; only the
 * hidden layer's activation changes. The output neuron is sigmoid in both (a sigmoid is increasing, so it moves no
 * boundary: the prediction is 1 exactly when the output's z ≥ 0).
 * - Nonlinear (sigmoid hidden): H1 = σ(10A + 10B − 5), H2 = σ(−4A − 4B + 6), Out = σ(10·H1 + 10·H2 − 14.5): XOR.
 * - Linear (identity hidden): Out's z collapses to 10(10A + 10B − 5) + 10(−4A − 4B + 6) − 14.5 = 60A + 60B − 4.5,
 *   one straight line.
 */
export function actNet(hidden: 'linear' | 'sigmoid'): DenseLayer[] {
  return [
    {
      w: [
        [10, 10],
        [-4, -4],
      ],
      b: [-5, 6],
      act: hidden,
    },
    { w: [[10, 10]], b: [-14.5], act: 'sigmoid' },
  ];
}

/** The four activation functions of the last section, in the order the page shows them. */
export const ACTIVATIONS = ['step', 'relu', 'sigmoid', 'tanh'] as const;
export type ActName = (typeof ACTIVATIONS)[number];
