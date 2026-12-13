/** The Build section's controls (ADR-140): the continuous learning rate and the compact architecture editor. */
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_LR,
  Experiment,
  LEARNING_RATES,
  LR_RANGE,
  clampLr,
  defaultData,
  lrAt,
  lrFraction,
  lrPos,
  parseLr,
} from '../../src/learn/final/net';

describe('learning rate: continuous and logarithmic from 0.003 to 0.3', () => {
  it('ends at the range, with the default in the middle and every reference mark reachable exactly', () => {
    expect(lrAt(0)).toBe(0.003);
    expect(lrAt(LR_RANGE.steps)).toBe(0.3);
    expect(lrAt(LR_RANGE.steps / 2)).toBe(DEFAULT_LR);
    for (const r of LEARNING_RATES) expect(lrAt(lrPos(r))).toBe(r);
    expect(lrFraction(0.003)).toBe(0);
    expect(lrFraction(0.3)).toBe(1);
    expect(lrFraction(0.03)).toBeCloseTo(0.5, 12);
    expect(lrFraction(0.01)).toBeCloseTo(Math.log(10 / 3) / Math.log(100), 3); // logarithmic, not linear
  });

  it('fine-grained: hundreds of distinct values, increasing, never snapping to the five marks', () => {
    const vals = Array.from({ length: LR_RANGE.steps + 1 }, (_, i) => lrAt(i));
    for (let i = 1; i < vals.length; i++) expect(vals[i]).toBeGreaterThanOrEqual(vals[i - 1]);
    expect(new Set(vals).size).toBeGreaterThan(500);
    expect(vals.filter((v) => (LEARNING_RATES as readonly number[]).includes(v)).length).toBeLessThan(15);
    // Neighbouring positions differ by about 1 % at most (0.46 % per step, plus rounding to 3 figures).
    for (let i = 1; i < vals.length; i++) expect(vals[i] / vals[i - 1]).toBeLessThan(1.0111);
  });

  it('typed values are validated, clamped and rounded to three significant figures', () => {
    expect(parseLr('0.05')).toEqual({ lr: 0.05, note: '' });
    expect(parseLr('5e-2').lr).toBe(0.05);
    expect(parseLr('0,07').lr).toBe(0.07);
    expect(parseLr('0.012345')).toEqual({
      lr: 0.0123,
      note: 'Rounded to 0.0123 (three significant figures).',
    });
    expect(parseLr('1')).toMatchObject({ lr: 0.3, note: expect.stringMatching(/above the range/) });
    expect(parseLr('0.0001')).toMatchObject({ lr: 0.003, note: expect.stringMatching(/below the range/) });
    expect(parseLr('-2').lr).toBe(0.003);
    for (const bad of ['', 'abc', 'NaN', 'Infinity', '0.0.1'])
      expect(parseLr(bad)).toEqual({ lr: null, note: 'Enter a number between 0.003 and 0.3.' });
    expect(clampLr(0.123456)).toBe(0.123);
  });

  it('the engine trains with exactly the value chosen, and a different value gives a different run', () => {
    const lr = lrAt(613);
    expect(LEARNING_RATES as readonly number[]).not.toContain(lr);
    const a = new Experiment(defaultData('moons'), [{ units: 4, act: 'tanh' }], 3, lr);
    expect(a.config().optimizer.lr).toBe(lr);
    const b = new Experiment(defaultData('moons'), [{ units: 4, act: 'tanh' }], 3, lrAt(614));
    for (let i = 0; i < 20; i++) {
      a.update();
      b.update();
    }
    expect(a.status.loss).not.toBe(b.status.loss);
    // Same value, same seed: the same run exactly.
    const c = new Experiment(defaultData('moons'), [{ units: 4, act: 'tanh' }], 3, lr);
    for (let i = 0; i < 20; i++) c.update();
    expect(c.status.loss).toBe(a.status.loss);
  });
});
