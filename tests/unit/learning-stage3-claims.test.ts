/**
 * Stage 3 (ADR-131): what the six slides say holds for the engine's own runs. Every quantity below is computed through
 * `s3-runs.ts`, the module the slides read; nothing is a constant from the slides.
 */
import { describe, expect, it } from 'vitest';
import { START_NETS } from '../../src/learn/learning/experiment';
import { DATASETS, PRESETS, startOf } from '../../src/learn/learning/lab';
import {
  DATA,
  ITERS,
  NET,
  RATES,
  along,
  behaviour,
  comparison,
  directionCurve,
  evaluate,
  firstUpdate,
  lossHistory,
  param,
  paramCurve,
  paramsAt,
} from '../../src/learn/learning/s3-runs';
import { Trainer, paramRefs, valueOf, withParam } from '../../src/learn/learning/train';

const flat = (ls: { w: number[][]; b: number[] }[]) => ls.flatMap((l) => [...l.w.flat(), ...l.b]);

describe('Slide 1: parameters decide the predictions', () => {
  it('the starting predictions are off, and changing one weight changes every prediction and the loss', () => {
    const base = evaluate(NET);
    expect(base.mse).toBeGreaterThan(5);
    const p = param('w:G1-Out');
    const lower = [84, 88, 89, 91, 96].map((v) => evaluate(withParam(NET, p, v)).mse < base.mse);
    // Some of the offered values help and some hurt: the slide's message depends on both.
    expect(lower).toContain(true);
    expect(lower).toContain(false);
    const e = evaluate(withParam(NET, p, 88));
    e.preds.forEach((v, i) => expect(v).not.toBe(base.preds[i]));
  });
});

describe('Slide 2: one gradient-descent update', () => {
  it('w R→H1 moves by exactly −η·∂L/∂w, and the update of all fifteen parameters lowers L', () => {
    const it0 = firstUpdate(0.0002);
    const p = param('w:R-H1');
    expect(valueOf(p, it0.after)).toBe(valueOf(p, it0.before) + -0.0002 * valueOf(p, it0.grads));
    for (const q of paramRefs())
      expect(valueOf(q, it0.after)).toBe(valueOf(q, it0.before) + -0.0002 * valueOf(q, it0.grads));
    expect(it0.lossAfter).toBeLessThan(it0.loss);
    expect(evaluate(it0.after).mse).toBeCloseTo(it0.lossAfter, 9);
  });
  it('on its own loss curve, the update of w R→H1 lowers L (others held)', () => {
    const it0 = firstUpdate(0.0002);
    const p = param('w:R-H1');
    const w1 = valueOf(p, it0.after);
    expect(evaluate(withParam(NET, p, w1)).mse).toBeLessThan(evaluate(NET).mse);
    const c = paramCurve(p, -0.3, -0.1, 11);
    expect(c).toHaveLength(11);
  });
});

describe('Slide 3: one update at three rates', () => {
  it('the step along −∇θL at η is exactly the update at η; small falls a little, suitable more, large rises', () => {
    const L0 = evaluate(NET).mse;
    const [s, m, l] = RATES.map((x) => firstUpdate(x.lr));
    for (const [k, x] of RATES.entries())
      expect(flat(along(firstUpdate(RATES[1].lr), x.lr))).toEqual(flat([s, m, l][k].after));
    expect(s.lossAfter).toBeLessThan(L0);
    expect(m.lossAfter).toBeLessThan(s.lossAfter);
    expect(l.lossAfter).toBeGreaterThan(L0);
    // The curve's lowest point lies between the small and the large step.
    const c = directionCurve(RATES[2].lr * 1.15);
    const low = c.reduce((b, p) => (p.L < b.L ? p : b));
    expect(low.a).toBeGreaterThan(RATES[0].lr);
    expect(low.a).toBeLessThan(RATES[2].lr);
  });
});

describe('Slides 4–6: three trainings', () => {
  const runs = comparison();
  it('identical starts and data, independent runs; only η differs', () => {
    for (const x of RATES) {
      const t = runs[x.id];
      expect(t.lr).toBe(x.lr);
      expect(flat(t.start)).toEqual(flat(START_NETS.n2221));
      expect(t.data).toBe(DATA);
      expect(t.history).toHaveLength(ITERS);
    }
    expect(runs.small).not.toBe(runs.suitable);
  });
  it('small falls at every iteration but slowly; suitable falls at every iteration and furthest; large overshoots', () => {
    const f = Object.fromEntries(RATES.map((x) => [x.id, behaviour(runs[x.id])]));
    expect(f.small.rises).toBe(0);
    expect(f.suitable.rises).toBe(0);
    expect(f.suitable.end).toBeLessThan(f.small.end);
    expect(f.large.rises).toBeGreaterThan(0);
    expect(f.large.end).toBeGreaterThan(f.large.start);
    expect(f.large.reading).toContain('overshot');
  });
  it('the loss history equals an engine evaluation of each stored state', () => {
    const t = runs.suitable;
    const L = lossHistory(t);
    for (const k of [0, 1, 50, ITERS]) expect(evaluate(paramsAt(t, k)).mse).toBeCloseTo(L[k], 9);
  });
  it('a fresh run with the same rate reproduces the stored run (slide 5 trains the same thing)', () => {
    const t = new Trainer(NET, DATA, RATES[1].lr);
    t.run(ITERS);
    expect(lossHistory(t)).toEqual(lossHistory(runs.suitable));
  });
});

describe('Training Lab presets train well within 1000 iterations', () => {
  for (const x of PRESETS)
    it(x.id, () => {
      const t = new Trainer(startOf(x.start), DATASETS[x.data](), x.lr);
      t.run(1000);
      const L = [...t.history.map((h) => h.loss), t.history[t.history.length - 1].lossAfter];
      expect(Math.min(...L)).toBeLessThan(L[0] * (x.data === 'houses' ? 0.05 : 0.4));
      expect(t.diverged).toBe(false);
    });
});
