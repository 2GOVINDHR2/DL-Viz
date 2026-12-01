/**
 * Learning phase, Stage 1 (ADR-120): the experiment's network and data, and the loss measures. The network's
 * predictions and losses are the engine's; the learner's what-if predictions use `loss.ts`, which must agree with
 * the engine's MSE wherever both apply.
 */
import { describe, expect, it } from 'vitest';
import {
  HOUSES,
  START,
  getParams,
  resetParams,
  runNetwork,
  setParams,
} from '../../src/learn/learning/experiment';
import { absoluteError, mse, signedError, squaredError, sumSquared } from '../../src/learn/learning/loss';

describe('the experiment', () => {
  it('three houses; the network w·area + b with w = 0.4, b = 0 predicts 40, 56, 84', () => {
    expect(HOUSES.map((h) => [h.area, h.actual])).toEqual([
      [100, 45],
      [140, 60],
      [210, 80],
    ]);
    const r = runNetwork(START);
    r.predictions.forEach((p, i) => expect(p).toBeCloseTo(START.w * HOUSES[i].area + START.b, 10));
    expect(r.predictions.map((p) => Math.round(p * 1e6) / 1e6)).toEqual([40, 56, 84]);
  });

  it('the engine’s loss per house is (ŷ − y)², and their mean is the MSE: 19', () => {
    const r = runNetwork(START);
    r.losses.forEach((l, i) => expect(l).toBeCloseTo(squaredError(HOUSES[i].actual, r.predictions[i]), 9));
    expect(r.losses.map((l) => Math.round(l))).toEqual([25, 16, 16]);
    expect(r.mse).toBeCloseTo(19, 9);
    expect(r.mse).toBeCloseTo(mse(HOUSES.map((h, i) => ({ y: h.actual, yhat: r.predictions[i] }))), 9);
  });

  it('other parameters: the engine and loss.ts still agree', () => {
    for (const p of [
      { w: 0.3, b: 10 },
      { w: 0.5, b: -5 },
      { w: 0.38, b: 7 },
    ]) {
      const r = runNetwork(p);
      expect(r.mse).toBeCloseTo(mse(HOUSES.map((h) => ({ y: h.actual, yhat: p.w * h.area + p.b }))), 9);
    }
  });

  it('one shared parameter state, starting at the network’s parameters, with a reset', () => {
    expect(getParams()).toEqual(START);
    setParams({ w: 1, b: 2 });
    expect(getParams()).toEqual({ w: 1, b: 2 });
    resetParams();
    expect(getParams()).toEqual(START);
  });
});

describe('error and loss measures', () => {
  it('signed and absolute error: 45 vs 40 → +5 and 5; 45 vs 50 → −5 and 5; exact → 0', () => {
    expect(signedError(45, 40)).toBe(5);
    expect(absoluteError(45, 40)).toBe(5);
    expect(signedError(45, 50)).toBe(-5);
    expect(absoluteError(45, 50)).toBe(5);
    expect(signedError(45, 45)).toBe(0);
    // Signed errors can cancel: +5 and −5 add to 0 although both predictions are wrong.
    expect(signedError(45, 40) + signedError(45, 50)).toBe(0);
  });

  it('squared error: (45 − 40)² = 25; never negative; symmetric; grows faster than the error', () => {
    expect(squaredError(45, 40)).toBe(25);
    expect(squaredError(45, 50)).toBe(25);
    expect(squaredError(45, 43)).toBe(4);
    expect(squaredError(45, 41)).toBe(16);
    for (let p = 0; p <= 90; p += 0.5) {
      expect(squaredError(45, p)).toBeGreaterThanOrEqual(0);
      expect(squaredError(45, 45 - (p - 45))).toBeCloseTo(squaredError(45, p), 9);
    }
    // Doubling the error multiplies the squared error by four.
    expect(squaredError(45, 41) / squaredError(45, 43)).toBe(4);
  });

  it('MSE of the three examples: (25 + 16 + 16) / 3 = 19; the sum depends on the number of examples', () => {
    const rows = HOUSES.map((h, i) => ({ y: h.actual, yhat: [40, 56, 84][i] }));
    expect(rows.map((r) => squaredError(r.y, r.yhat))).toEqual([25, 16, 16]);
    expect(sumSquared(rows)).toBe(57);
    expect(mse(rows)).toBe(19);
    // Repeating the same three examples doubles the sum but leaves the MSE unchanged.
    expect(sumSquared([...rows, ...rows])).toBe(114);
    expect(mse([...rows, ...rows])).toBe(19);
    // One large error raises the MSE a lot.
    expect(
      mse([
        { y: 45, yhat: 40 },
        { y: 60, yhat: 56 },
        { y: 80, yhat: 100 },
      ]),
    ).toBeCloseTo((25 + 16 + 400) / 3, 12);
    expect(() => mse([])).toThrow();
  });
});
