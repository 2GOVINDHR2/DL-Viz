/**
 * Page 2.2 · Understanding Network Architecture (ADR-118): the XOR problem and the fixed networks the page runs.
 *
 * Every network here uses the sigmoid activation (as in Page 2.1) and a decision threshold of 0.5: a score at or
 * above it is predicted 1, below it 0. Parameters are fixed and set by hand; nothing on this page trains.
 */

export type Bit = 0 | 1;

export interface XorRow {
  a: Bit;
  b: Bit;
  /** The XOR output: 1 when A and B differ. */
  y: Bit;
}

/** The XOR truth table, in the usual order. */
export const XOR: readonly XorRow[] = [
  { a: 0, b: 0, y: 0 },
  { a: 0, b: 1, y: 1 },
  { a: 1, b: 0, y: 1 },
  { a: 1, b: 1, y: 0 },
];

export const rowKey = (a: Bit, b: Bit) => `${a}${b}`;
export const xorOf = (a: Bit, b: Bit): Bit => (a === b ? 0 : 1);

/** The page's decision threshold. */
export const THRESHOLD = 0.5;

/**
 * Passage 2's illustrative single neuron (and Architecture A in Passage 7): score = sigmoid(A + B − 0.5). It is not
 * meant to solve XOR; it shows what one neuron with fixed parameters outputs. It predicts 1 whenever A or B is 1, so
 * it is wrong on (1, 1).
 */
export const SINGLE = { w: [1, 1], b: -0.5 } as const;

/**
 * The 2–2–1 XOR network (Passage 4 onwards), sigmoid everywhere:
 * - H1 = sigmoid(6A + 6B − 3): close to 1 when at least one input is 1 (an "OR"-like neuron).
 * - H2 = sigmoid(−6A − 6B + 9): close to 1 unless both inputs are 1 (a "NOT both"-like neuron).
 * - Out = sigmoid(8·H1 + 8·H2 − 12): close to 1 only when H1 and H2 are both high, i.e. when exactly one input is 1.
 * Scores: (0,0) ≈ 0.026, (0,1) = (1,0) ≈ 0.962, (1,1) ≈ 0.026, so with the 0.5 threshold it computes XOR.
 */
export const XOR_NET = {
  hidden: [
    { id: 'H1', w: [6, 6], b: -3 },
    { id: 'H2', w: [-6, -6], b: 9 },
  ],
  output: { w: [8, 8], b: -12 },
} as const;
