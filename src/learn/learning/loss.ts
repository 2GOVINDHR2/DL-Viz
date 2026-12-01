/**
 * Stage 1's error and loss measures (ADR-120), for the predictions the learner sets. y is the actual value, ŷ the
 * prediction. (The network's own predictions and loss come from the engine: `experiment.ts`.)
 */

/** Signed error e = y − ŷ: positive when the prediction is too low, negative when too high. */
export const signedError = (y: number, yhat: number): number => y - yhat;

/** Absolute error |e| = |y − ŷ|. */
export const absoluteError = (y: number, yhat: number): number => Math.abs(y - yhat);

/** Squared error L = (y − ŷ)². */
export const squaredError = (y: number, yhat: number): number => (y - yhat) ** 2;

/** Mean squared error: (1/n) Σ (yᵢ − ŷᵢ)². */
export function mse(rows: readonly { y: number; yhat: number }[]): number {
  if (rows.length === 0) throw new Error('MSE needs at least one prediction');
  return rows.reduce((s, r) => s + squaredError(r.y, r.yhat), 0) / rows.length;
}

/** Sum of squared errors (shown to explain why MSE averages instead). */
export const sumSquared = (rows: readonly { y: number; yhat: number }[]): number =>
  rows.reduce((s, r) => s + squaredError(r.y, r.yhat), 0);
