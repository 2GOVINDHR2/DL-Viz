/**
 * Stage 3 (ADR-132): what the five slides compute holds for the engine's own runs. Everything is computed through
 * `s3-runs.ts` (the module the slides read) and checked against independent engine calls or the textbook formula.
 */
import { describe, expect, it } from 'vitest';
import { backChains } from '../../src/learn/learning/chain';
import { START_NETS } from '../../src/learn/learning/experiment';
import { traceAll } from '../../src/learn/learning/gradients';
import { DATASETS, PRESETS, startOf } from '../../src/learn/learning/lab';
import { BEATS, PHASES, biasChain } from '../../src/learn/learning/s3-cycle';
import {
  DATA,
  ETA,
  ITERS,
  NET,
  S3_PARAM,
  S3_RANGE,
  S4_RANGE,
  behaviour,
  choicesFor,
  evaluate,
  firstUpdate,
  houseGrad,
  lossHistory,
  lrAt,
  param,
  posOf,
  singleUpdate,
  trainRun,
} from '../../src/learn/learning/s3-runs';
import { Trainer, paramRefs, valueOf, withParam } from '../../src/learn/learning/train';

const flat = (ls: { w: number[][]; b: number[] }[]) => ls.flatMap((l) => [...l.w.flat(), ...l.b]);

describe('Slide 1: changing a weight changes the predictions and the loss', () => {
  it('every weight offers four values; some lower L and some raise it; the original is untouched', () => {
    const base = evaluate(NET);
    const copy = JSON.stringify(NET);
    let lower = 0;
    let higher = 0;
    for (const p of paramRefs().filter((x) => x.kind === 'w')) {
      const opts = choicesFor(p);
      expect(opts).toHaveLength(4);
      expect(new Set(opts).size).toBe(4);
      for (const v of opts) {
        const e = evaluate(withParam(NET, p, v));
        e.preds.forEach((y, i) => expect(y).not.toBe(base.preds[i]));
        expect(e.mse).toBeCloseTo(e.losses.reduce((a, b) => a + b, 0) / 3, 12);
        if (e.mse < base.mse) lower++;
        else higher++;
      }
    }
    expect(lower).toBeGreaterThan(0);
    expect(higher).toBeGreaterThan(0);
    expect(JSON.stringify(NET)).toBe(copy);
    expect(choicesFor(param('w:G1-Out'))).toEqual([89, 89.5, 90.5, 91]);
  });
});

describe('Slide 2: the update of a weight and of a bias', () => {
  const it0 = firstUpdate(ETA);
  const base = evaluate(NET);
  for (const id of ['w:A-H1', 'b:H1'])
    it(`${id}: new = old − η·∂L/∂θ exactly; ∂L/∂θ is the mean of the three houses’ gradients`, () => {
      const p = param(id);
      const g = valueOf(p, it0.grads);
      expect(valueOf(p, it0.after)).toBe(valueOf(p, it0.before) - ETA * g);
      const houses = base.traces.map((t) => houseGrad(t, p));
      expect((houses[0] + houses[1] + houses[2]) / 3).toBeCloseTo(g, 9);
      // After the update: a fresh engine pass on the updated network.
      const e1 = evaluate(withParam(NET, p, valueOf(p, it0.after)));
      expect(e1.mse).toBeLessThan(base.mse);
    });
  it('the same rule on all fifteen parameters gives the engine’s new loss', () => {
    for (const p of paramRefs())
      expect(valueOf(p, it0.after)).toBe(valueOf(p, it0.before) - ETA * valueOf(p, it0.grads));
    expect(evaluate(it0.after).mse).toBeCloseTo(it0.lossAfter, 9);
  });
});

describe('Slide 3: one parameter, the learning rate on a slider', () => {
  const p = param(S3_PARAM);
  it('the gradient at the start does not depend on η; the step does, exactly', () => {
    const us = [0.00001, 0.0001, 0.0003, 0.001].map((lr) => ({ lr, u: singleUpdate(p, lr) }));
    for (const { lr, u } of us) {
      expect(u.g).toBe(us[0].u.g);
      expect(u.w1).toBe(u.w0 - lr * u.g);
      expect(valueOf(p, u.layers)).toBe(u.w1);
      // Only this parameter moved.
      for (const q of paramRefs()) if (q.id !== p.id) expect(valueOf(q, u.layers)).toBe(valueOf(q, NET));
    }
  });
  it('small: L falls a little; moderate: L falls more; large: L rises', () => {
    const L0 = evaluate(NET).mse;
    const L = (lr: number) => singleUpdate(p, lr).ev.mse;
    expect(L(0.00001)).toBeLessThan(L0);
    expect(L0 - L(0.00001)).toBeLessThan(0.5);
    expect(L(0.0002)).toBeLessThan(L(0.00001));
    expect(L(0.001)).toBeGreaterThan(L0);
  });
  it('the gradient at the new position is recalculated by the engine', () => {
    const u = singleUpdate(p, 0.001);
    const fresh = new Trainer(u.layers, DATA, 0.001).step()!;
    expect(u.gNew).toBeCloseTo(valueOf(p, fresh.grads), 9);
    expect(Math.sign(u.gNew)).not.toBe(Math.sign(u.g));
  });
  it('the log slider reaches both ends and round-trips', () => {
    for (const r of [S3_RANGE, S4_RANGE]) {
      expect(lrAt(0, r)).toBe(r[0]);
      expect(lrAt(200, r)).toBe(r[1]);
      for (const pos of [0, 37, 100, 163, 200])
        expect(Math.abs(posOf(lrAt(pos, r), r) - pos)).toBeLessThanOrEqual(1);
    }
  });
});

describe('Slide 4: independent runs from identical starting conditions', () => {
  it('only η differs; a run is reproducible; runs do not share state', () => {
    const a = trainRun(0.0001);
    const b = trainRun(0.001);
    const a2 = trainRun(0.0001);
    for (const t of [a, b]) {
      expect(flat(t.start)).toEqual(flat(START_NETS.n2221));
      expect(t.data.ys).toEqual(DATA.ys);
      expect(t.history).toHaveLength(ITERS);
    }
    expect(lossHistory(a2)).toEqual(lossHistory(a));
    expect(lossHistory(b)).not.toEqual(lossHistory(a));
    expect(a.history[0].before).not.toBe(b.history[0].before);
  });
  it('the readings come from the losses: steady at 0.0001, rising at 0.001; no divergence claimed', () => {
    const s = behaviour(trainRun(0.0001));
    const l = behaviour(trainRun(0.001));
    expect(s.rises).toBe(0);
    expect(s.reading).toContain('fell at every iteration');
    expect(l.rises).toBeGreaterThan(0);
    expect(l.reading).toContain('overshooting');
    expect(l.reading).not.toContain('diverged');
  });
});

describe('Slide 5: one complete learning iteration', () => {
  const it0 = firstUpdate(ETA);
  const ev0 = evaluate(it0.before);
  it('the timeline: four phases in order, each with its beats', () => {
    expect(PHASES.map((x) => x.id)).toEqual(['A', 'B', 'C', 'D']);
    const order = BEATS.map((b) => b.phase);
    expect(order).toEqual([...order].sort());
    expect(BEATS.filter((b) => b.kind === 'back').map((b) => b.stage)).toEqual([1, 2, 3, 4]);
    expect(BEATS.filter((b) => b.phase === 'D' && b.kind === 'neuron')).toHaveLength(5);
  });
  it('forward: z = Σ w·a + b and a = σ(z) for every neuron; L = the mean of the three squared errors', () => {
    for (const t of ev0.traces) {
      let ins = t.x;
      it0.before.forEach((l, k) => {
        l.b.forEach((b, j) => {
          const z = l.w[j].reduce((s, w, i) => s + w * ins[i], b);
          expect(t.layers[k].z[j]).toBeCloseTo(z, 9);
          const a = l.act === 'sigmoid' ? 1 / (1 + Math.exp(-z)) : z;
          expect(t.layers[k].a[j]).toBeCloseTo(a, 9);
        });
        ins = t.layers[k].a;
      });
    }
    const ys = DATA.ys;
    expect(ev0.mse).toBeCloseTo(ev0.preds.reduce((s, y, i) => s + (y - ys[i]) ** 2, 0) / 3, 9);
    expect(ev0.mse).toBeCloseTo(it0.loss, 9);
  });
  it('backward: every equation equals the engine; the bias chain is ∂L/∂z × 1; the mean is the update’s gradient', () => {
    ev0.traces.forEach((t) => {
      const steps = backChains('n2221', it0.before, t);
      for (const s of steps) expect(s.chain.total).toBeCloseTo(s.engine, 9);
      for (const n of ['H1', 'H2', 'G1', 'G2', 'Out']) {
        const c = biasChain(steps, n);
        expect(c.rows[0].terms[1].value).toBe(1);
        expect(c.total).toBeCloseTo(houseGrad(t, param(`b:${n}`)), 9);
      }
    });
    for (const p of paramRefs()) {
      const mean = ev0.traces.reduce((s, t) => s + houseGrad(t, p), 0) / 3;
      expect(mean).toBeCloseTo(valueOf(p, it0.grads), 9);
    }
  });
  it('update, then the second forward pass uses the updated parameters and gives the engine’s new loss', () => {
    for (const p of paramRefs())
      expect(valueOf(p, it0.after)).toBe(valueOf(p, it0.before) - ETA * valueOf(p, it0.grads));
    const ev1 = evaluate(it0.after);
    const direct = traceAll(it0.after, DATA.xs, DATA.ys);
    expect(ev1.preds).toEqual(direct.map((x) => x.yhat));
    expect(ev1.mse).toBeCloseTo(it0.lossAfter, 9);
    expect(ev1.preds).not.toEqual(ev0.preds);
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
