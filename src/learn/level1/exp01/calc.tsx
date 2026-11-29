/**
 * The written-out calculation for Experiment 01, built only from the engine probe's values (ADR-082, ADR-105).
 *
 * Nothing here computes the neuron: each product is the engine's weighted sum of a single-input run, z and a are
 * the engine's, and Step's a is the step rule applied to the engine's z (ADR-081). These helpers only format those
 * values as the lines a beginner reads: z = (x₁ × w₁) + (x₂ × w₂) + b, the numbers substituted, the products, z.
 */
import type { ReactNode } from 'react';
import { fmt } from '../../format';

export type Exp01Activation = 'step' | 'sigmoid';

export interface Exp01Values {
  x: number[];
  w: number[];
  b: number;
  /** x·w for each input, from the engine. */
  contributions: number[];
  /** The products added up, from the engine. */
  u: number;
  z: number;
  a: number;
  act: Exp01Activation;
  /** The activation's display name. */
  activation: string;
}

/**
 * The output a to three decimals, for beginners: a Sigmoid output too small to show (such as 1.7 × 10⁻²⁰ at
 * z = −45.5) reads 0.000 rather than in e-notation; `tiny` says it is not exactly 0.
 */
export function showA(a: number, act: Exp01Activation = 'sigmoid'): { text: string; tiny: boolean } {
  if (act === 'step') return { text: fmt(a, 0), tiny: false };
  const tiny = a !== 0 && Math.abs(a) < 5e-4;
  return { text: tiny ? '0.000' : fmt(a, 3), tiny };
}

/** Two decimals, unless a typed value needs more to be shown exactly (then up to four). */
export function digitsFor(values: number[]): number {
  return values.every((v) => Math.abs(v * 100 - Math.round(v * 100)) < 1e-9) ? 2 : 4;
}

/** "+ 0.10", or "+ (−0.70)" for a negative value added as it is (a bias, or a substituted weight). */
export const plus = (v: number, d = 2): string => (v < 0 ? `+ (${fmt(v, d)})` : `+ ${fmt(v, d)}`);

/** "+ 0.10" or "− 0.20": a term after the first in a written sum. */
const term = (v: number, d: number): string => `${v < 0 ? '−' : '+'} ${fmt(Math.abs(v), d)}`;

/** The three lines of the combine stage: the rule, the values substituted, the products added, the result. */
export function combineLines(v: Exp01Values): string[] {
  const d = digitsFor([...v.x, ...v.w, v.b, ...v.contributions]);
  const [c1, c2] = v.contributions;
  return [
    'z = (x₁ × w₁) + (x₂ × w₂) + b',
    `z = (${fmt(v.x[0], d)} × ${fmt(v.w[0], d)}) + (${fmt(v.x[1], d)} × ${fmt(v.w[1], d)}) ${plus(v.b, d)}`,
    `z = ${fmt(c1, d)} ${term(c2, d)} ${term(v.b, d)}`,
    `z = ${fmt(v.z, d)}`,
  ];
}

/** The selected function's rule, in beginner notation. */
export function activationEquation(act: Exp01Activation): ReactNode {
  return act === 'step' ? (
    <>f(z) = 1 when z ≥ 0, and f(z) = 0 when z &lt; 0</>
  ) : (
    <>
      f(z) = 1 / (1 + e<sup>−z</sup>)
    </>
  );
}

/** What the function does, in plain words. */
export const ACTIVATION_MEANING: Record<Exp01Activation, string> = {
  step: 'Step compares the weighted sum with a threshold of 0. When z reaches or exceeds 0, the output is 1 (the neuron is “on”); when z is below 0, the output is 0 (“off”). There is nothing in between.',
  sigmoid:
    'Sigmoid turns the weighted sum into a smooth value between 0 and 1. A large positive z gives an output close to 1, a large negative z an output close to 0, and z = 0 gives exactly 0.5. You can read the output as how strongly the neuron responds.',
};

/** The activate stage with the numbers in: the substitution, then the result and why. */
export function activateLines(v: Exp01Values): { line: ReactNode; why: string }[] {
  const d = digitsFor([...v.x, ...v.w, v.b, ...v.contributions]);
  const z = fmt(v.z, d);
  if (v.act === 'step')
    return [
      {
        line: <>Is z ≥ 0? z = {z}</>,
        why: 'Step only asks whether the weighted sum reaches the threshold 0.',
      },
      {
        line: <>a = {fmt(v.a, 0)}</>,
        why: v.z >= 0 ? `${z} is at least 0, so Step outputs 1.` : `${z} is below 0, so Step outputs 0.`,
      },
    ];
  return [
    {
      line: (
        <>
          a = 1 / (1 + e<sup>−({z})</sup>)
        </>
      ),
      why: 'Put the weighted sum z into the Sigmoid rule. (e is a fixed number, about 2.718.)',
    },
    {
      line: <>a ≈ {showA(v.a).text}</>,
      why:
        `The result is always between 0 and 1. Here it is ${v.a > 0.5 ? 'above' : v.a < 0.5 ? 'below' : 'exactly'} 0.5, because z is ${v.z > 0 ? 'positive' : v.z < 0 ? 'negative' : '0'}.` +
        (showA(v.a).tiny ? ' It is so close to 0 that it shows as 0.000, but it is never exactly 0.' : ''),
    },
  ];
}
