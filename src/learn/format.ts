/** Display formatting only: it never changes a value, it decides how many digits of an engine value to print. */
export function fmt(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined) return '—';
  if (Number.isNaN(v)) return 'NaN';
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞';
  const a = Math.abs(v);
  let s: string;
  if (a !== 0 && (a < 10 ** -digits || a >= 1e6)) s = v.toExponential(Math.max(1, digits - 1));
  else s = v.toFixed(digits);
  if (/^-0(\.0+)?$/.test(s)) s = s.slice(1);
  return s.replace(/^-/, '−');
}

/** A signed value, always with its sign. */
export const fmtSigned = (v: number, digits = 2): string => (v > 0 ? '+' : '') + fmt(v, digits);

export const pct = (v: number | null | undefined): string =>
  v === null || v === undefined ? '—' : `${Math.round(v * 100)} %`;

/**
 * Calculation formatting shared by the Level 1 experiments (moved here from level1/exp01/calc.tsx, which re-exports
 * them unchanged; ADR-109). `digitsFor` and `plus` keep their exact behaviour for Experiments 01 and 02.
 */

/** Two decimals, unless a typed value needs more to be shown exactly (then up to four). */
export function digitsFor(values: number[]): number {
  return values.every((v) => Math.abs(v * 100 - Math.round(v * 100)) < 1e-9) ? 2 : 4;
}

/** "+ 0.10", or "+ (−0.70)" for a negative value added as it is (a bias, or a substituted weight). */
export const plus = (v: number, d = 2): string => (v < 0 ? `+ (${fmt(v, d)})` : `+ ${fmt(v, d)}`);

/**
 * The fewest decimals (from `min` up to `max`) at which every value of a written calculation is exact, so that the
 * operands shown reproduce the result shown. `exact` is false when even `max` decimals cannot show every value
 * exactly (a value like 1/3); the caller then marks the result as rounded.
 */
export function precisionFor(values: number[], min = 2, max = 6): { d: number; exact: boolean } {
  for (let d = min; d <= max; d++) {
    const k = 10 ** d;
    if (values.every((v) => Math.abs(v * k - Math.round(v * k)) < 1e-6)) return { d, exact: true };
  }
  return { d: max, exact: false };
}

/**
 * A fixed number of decimals, never scientific notation: −0.001 stays "−0.001". A value too small to show at `d`
 * decimals prints as 0.00…; say what it is with `thresholdWords`.
 */
export function fixed(v: number, d: number): string {
  if (!Number.isFinite(v)) return fmt(v);
  let s = v.toFixed(d);
  if (/^-0(\.0+)?$/.test(s)) s = s.slice(1);
  return s.replace(/^-/, '−');
}

/** "+ 0.100", or "+ (−0.700)": a term added as it is, at `d` decimals, never in scientific notation. */
export const plusFixed = (v: number, d: number): string =>
  v < 0 ? `+ (${fixed(v, d)})` : `+ ${fixed(v, d)}`;

/**
 * Which side of the threshold 0 a value falls on, in words, for the rule "1 when z ≥ 0". Values near 0 are named
 * explicitly, so a learner checking by hand is never misled by rounding:
 *  - exactly 0: reaches the threshold;
 *  - smaller than the decimals shown: "a tiny amount below/above 0 (less than 0.000001)";
 *  - |z| < 0.01: "slightly below/above 0, by 0.001".
 */
export function thresholdWords(
  z: number,
  d: number,
): { side: 'below' | 'at' | 'above'; output: 0 | 1; text: string } {
  const output: 0 | 1 = z >= 0 ? 1 : 0;
  if (z === 0)
    return {
      side: 'at',
      output,
      text: 'z is exactly 0, which counts as reaching the threshold, so the output is 1',
    };
  const side = z < 0 ? 'below' : 'above';
  const a = Math.abs(z);
  if (a < 0.5 * 10 ** -d)
    return {
      side,
      output,
      text: `z is a tiny amount ${side} 0 (less than ${fixed(10 ** -Math.max(d, 6), Math.max(d, 6))} away, from rounding in the computer’s arithmetic), so the output is ${output}`,
    };
  if (a < 0.01)
    return {
      side,
      output,
      text: `z = ${fixed(z, d)} is slightly ${side} 0 (by ${fixed(a, d)}), so the output is ${output}`,
    };
  return {
    side,
    output,
    text: `z = ${fixed(z, d)} is ${z < 0 ? 'below 0' : 'at least 0'}, so the output is ${output}`,
  };
}
