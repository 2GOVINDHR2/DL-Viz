/**
 * Stage 3 (ADR-132, refined in ADR-133): what the five slides compute holds for the engine's own runs. Everything is
 * computed through `s3-runs.ts` (the module the slides read) and checked against independent engine calls or the
 * textbook formula. Slide 4's illustrative landscape (`s3-landscape.ts`, not the engine) is checked against calculus.
 */
import { describe, expect, it } from 'vitest';
import { backChains } from '../../src/learn/learning/chain';
import { START_NETS } from '../../src/learn/learning/experiment';
import { traceAll } from '../../src/learn/learning/gradients';
import { DATASETS, PRESETS, startOf } from '../../src/learn/learning/lab';
import { BEATS, PHASES, biasChain } from '../../src/learn/learning/s3-cycle';
import * as LS from '../../src/learn/learning/s3-landscape';
import { paramChain } from '../../src/learn/learning/s3-gradtrace';
import { p3Reading, p3Runs } from '../../src/learn/learning/s3-lr';
import {
  DATA,
  ETA,
  ITERS,
  NET,
  P3_RATES,
  behaviour,
  choicesFor,
  evaluate,
  firstUpdate,
  houseGrad,
  lossHistory,
  lrAt,
  param,
  posOf,
  reachedAt,
  trainRun,
  updateSizes,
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

describe('Slide 3: three learning rates, chosen from the engine’s runs', () => {
  const runs = Object.fromEntries(P3_RATES.map((r) => [r.id, trainRun(r.lr)]));
  it('every run starts from the same parameters and data; only η differs', () => {
    for (const t of Object.values(runs)) {
      expect(flat(t.start)).toEqual(flat(START_NETS.n2221));
      expect(t.data.ys).toEqual(DATA.ys);
      expect(t.history).toHaveLength(ITERS);
      expect(t.diverged).toBe(false);
    }
  });
  it('small: falls at every iteration but ends highest of the steady runs; suitable: falls at every iteration, furthest', () => {
    const s = behaviour(runs.small);
    const m = behaviour(runs.suitable);
    expect(s.rises).toBe(0);
    expect(m.rises).toBe(0);
    expect(m.end).toBeLessThan(s.end);
    expect(s.end).toBeCloseTo(4.847, 3);
    expect(m.end).toBeCloseTo(1.927, 3);
    // The suitable run reaches the small run's final loss much earlier.
    expect(reachedAt(lossHistory(runs.suitable), s.end)!).toBeLessThan(ITERS / 4);
  });
  it('large: the loss rises on many iterations and ends above its start (overshooting), without diverging', () => {
    const b = behaviour(runs.large);
    expect(b.rises).toBeGreaterThan(50);
    expect(b.end).toBeGreaterThan(b.start);
    expect(b.max).toBeGreaterThan(100);
  });
  it('update sizes come from the engine’s parameter records and scale with η', () => {
    const first = (id: string) => updateSizes(runs[id])[0];
    expect(first('suitable') / first('small')).toBeCloseTo(0.0002 / 0.00001, 6);
    expect(first('large') / first('suitable')).toBeCloseTo(2, 6);
    const g = firstUpdate(0.0002).grads;
    const norm = Math.sqrt(flat(g).reduce((a, v) => a + v * v, 0));
    expect(first('suitable')).toBeCloseTo(0.0002 * norm, 9);
  });
  it('the page’s readings follow the runs: slow, effective, overshoot', () => {
    expect(p3Runs().map((r) => r.id)).toEqual(['small', 'suitable', 'large']);
    expect(p3Reading('small').kind).toBe('slow');
    expect(p3Reading('suitable').kind).toBe('effective');
    expect(p3Reading('large').kind).toBe('overshoot');
    expect(p3Reading('large').text).not.toContain('diverge');
  });
  it('the large run’s loss really alternates up and down (the reading says so only then)', () => {
    const L = lossHistory(runs.large);
    const d = L.slice(1).map((v, i) => v - L[i]);
    const flips = d.filter((v, i) => i > 0 && Math.sign(v) !== Math.sign(d[i - 1])).length;
    expect(flips).toBeGreaterThanOrEqual(ITERS * 0.75);
    expect(p3Reading('large').text).toContain('alternating');
    const r = p3Runs().find((x) => x.id === 'large')!;
    expect(r.L[r.peakAt]).toBe(behaviour(runs.large).max);
    for (const id of ['small', 'suitable'] as const) expect(p3Reading(id).text).not.toContain('alternating');
  });
  it('the log slider maps reach both ends and round-trip', () => {
    for (const r of [LS.LR_RANGE, [0.00001, 0.001] as const]) {
      expect(lrAt(0, r)).toBe(r[0]);
      expect(lrAt(200, r)).toBe(r[1]);
      for (const pos of [0, 37, 100, 163, 200])
        expect(Math.abs(posOf(lrAt(pos, r), r) - pos)).toBeLessThanOrEqual(1);
    }
  });
});

describe('Slide 4: the illustrative landscape L(w) = ¼w⁴ − w² + 0.3w + 2', () => {
  it('the derivative is the derivative (central differences)', () => {
    for (let w = -2.5; w <= 2.5; w += 0.125) {
      const h = 1e-5;
      expect(LS.dLoss(w)).toBeCloseTo((LS.loss(w + h) - LS.loss(w - h)) / (2 * h), 6);
      expect(LS.d2Loss(w)).toBeCloseTo((LS.dLoss(w + h) - LS.dLoss(w - h)) / (2 * h), 5);
    }
  });
  it('three critical points: global minimum, ridge, higher local minimum', () => {
    expect(LS.CRITICAL).toHaveLength(3);
    for (const c of LS.CRITICAL) expect(Math.abs(LS.dLoss(c.w))).toBeLessThan(1e-12);
    expect(LS.GLOBAL_MIN.kind).toBe('min');
    expect(LS.LOCAL_MIN.kind).toBe('min');
    expect(LS.RIDGE.kind).toBe('max');
    expect(LS.GLOBAL_MIN.w).toBeCloseTo(-1.484, 3);
    expect(LS.LOCAL_MIN.w).toBeCloseTo(1.3322, 3);
    expect(LS.GLOBAL_MIN.L).toBeLessThan(LS.LOCAL_MIN.L);
    // The global minimum is the lowest value on the plotted range (dense check).
    for (let w = LS.W_RANGE[0]; w <= LS.W_RANGE[1]; w += 0.001)
      expect(LS.loss(w)).toBeGreaterThanOrEqual(LS.GLOBAL_MIN.L - 1e-12);
  });
  it('every update is w − η L′(w), with the derivative recalculated at each new position', () => {
    const us = LS.descend(-2.2, 0.1);
    us.forEach((u, i) => {
      expect(u.g).toBe(LS.dLoss(u.w));
      expect(u.dw).toBe(-0.1 * u.g);
      expect(u.wNew).toBe(u.w + u.dw);
      expect(u.LNew).toBe(LS.loss(u.wNew));
      if (i) expect(u.w).toBe(us[i - 1].wNew);
    });
  });
  it('no trajectory leaves the plotted range for any slider η and any offered start (nothing diverges)', () => {
    for (let pos = 0; pos <= 200; pos++)
      for (const s of LS.STARTS)
        for (const u of LS.descend(s, lrAt(pos, LS.LR_RANGE))) {
          expect(Number.isFinite(u.wNew)).toBe(true);
          expect(Math.abs(u.wNew)).toBeLessThan(LS.W_RANGE[1]);
        }
  });
  it('the four behaviours, read from the trajectories', () => {
    const small = LS.describe(LS.descend(-2.2, 0.01));
    const ok = LS.describe(LS.descend(-2.2, 0.1));
    const big = LS.describe(LS.descend(-0.6, 0.45));
    const other = LS.describe(LS.descend(2.2, 0.1));
    // 1 small: tiny moves, not settled after the maximum number of updates.
    expect(small.state).toBe('moving');
    expect(small.updates).toBe(LS.MAX_STEPS);
    // 2 suitable: settles at the global minimum quickly, without crossing it.
    expect(ok.state).toBe('settled');
    expect(ok.updates).toBeLessThan(20);
    expect(ok.near).toBe('global');
    expect(ok.crossings).toBe(0);
    expect(ok.end).toBeCloseTo(LS.GLOBAL_MIN.w, 3);
    // 3 large: jumps back and forth across the minimum and does not settle.
    expect(big.state).toBe('oscillating');
    expect(big.crossings).toBeGreaterThan(50);
    // 4 another start: the same η ends in the local minimum.
    expect(other.state).toBe('settled');
    expect(other.near).toBe('local');
    expect(other.end).toBeCloseTo(LS.LOCAL_MIN.w, 3);
  });
  it('changing η changes the path, never the curve', () => {
    const a = LS.descend(-2.2, 0.01);
    const b = LS.descend(-2.2, 0.1);
    expect(a[0].w).toBe(b[0].w);
    expect(a[0].L).toBe(b[0].L);
    expect(a[0].wNew).not.toBe(b[0].wNew);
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

describe('Slide 2: the gradient traced house by house (ADR-135)', () => {
  const ev = evaluate(NET);
  const it0 = firstUpdate(ETA);
  it('every parameter’s chain rule, on every house, equals the engine’s back-propagated gradient', () => {
    for (const p of paramRefs())
      ev.traces.forEach((t) => {
        const c = paramChain(NET, t, p);
        expect(c.total).toBeCloseTo(houseGrad(t, p), 9);
        // Each path is the product of its factors.
        c.rows.forEach((r) =>
          expect(r.product).toBeCloseTo(
            r.terms.reduce((a, x) => a * x.value, 1),
            9,
          ),
        );
      });
  });
  it('the mean of the three houses is the gradient used in the update', () => {
    for (const p of paramRefs()) {
      const mean = ev.traces.reduce((a, t) => a + paramChain(NET, t, p).total, 0) / ev.traces.length;
      expect(mean).toBeCloseTo(valueOf(p, it0.grads), 9);
    }
  });
  it('a bias’s chain ends in ∂z/∂b = 1; a weight’s in the value it multiplies', () => {
    const t = ev.traces[1];
    const b = paramChain(NET, t, param('b:H1'));
    b.rows.forEach((r) => expect(r.terms[r.terms.length - 1]).toMatchObject({ kind: 'bias', value: 1 }));
    const w = paramChain(NET, t, param('w:A-H1'));
    w.rows.forEach((r) => expect(r.terms[r.terms.length - 1].kind).toBe('weight'));
    expect(w.rows.map((r) => r.label)).toEqual(['through G1', 'through G2']);
  });
});
