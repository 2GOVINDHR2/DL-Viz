/**
 * Stage 3 (ADR-129): the training runs are the engine's own gradient descent. Each iteration's loss, predictions and
 * gradients equal an independent engine probe of the parameters it started from; every parameter moves by exactly
 * −η·gradient; the next iteration starts from the updated parameters; a learning-rate change affects later updates
 * only; and runs never share state.
 */
import { describe, expect, it } from 'vitest';
import { HOUSES, START_NETS, type Layer } from '../../src/learn/learning/experiment';
import { traceAll } from '../../src/learn/learning/gradients';
import {
  Trainer,
  compareRates,
  engineData,
  housesData,
  paramRefs,
  valueOf,
  withParam,
} from '../../src/learn/learning/train';

const net = START_NETS.n2221;
const data = housesData();
const flat = (ls: { w: number[][]; b: number[] }[]) => ls.flatMap((l) => [...l.w.flat(), ...l.b]);

describe('Trainer: one engine iteration', () => {
  it('loss, predictions and gradients equal an engine probe of the starting parameters', () => {
    const t = new Trainer(net, data, 0.0002);
    const it0 = t.step()!;
    const probe = traceAll(net, data.xs, data.ys);
    expect(it0.preds).toEqual(probe.map((p) => p.yhat));
    const mse = probe.reduce((s, p) => s + p.loss, 0) / probe.length;
    expect(it0.loss).toBeCloseTo(mse, 12);
    const mean = (f: (p: (typeof probe)[0]) => number) => probe.reduce((s, p) => s + f(p), 0) / probe.length;
    net.forEach((l, k) => {
      l.w.forEach((row, j) =>
        row.forEach((_, i) =>
          expect(it0.grads[k].w[j][i]).toBeCloseTo(
            mean((p) => p.back[k].dw[j][i]),
            10,
          ),
        ),
      );
      l.b.forEach((_, j) =>
        expect(it0.grads[k].b[j]).toBeCloseTo(
          mean((p) => p.back[k].db[j]),
          10,
        ),
      );
    });
    expect(flat(it0.before)).toEqual(flat(net));
  });

  it('every weight and bias moves by exactly −η·gradient; fifteen parameters', () => {
    const t = new Trainer(net, data, 0.0002);
    const it0 = t.step()!;
    expect(paramRefs()).toHaveLength(15);
    for (const p of paramRefs())
      expect(valueOf(p, it0.after)).toBe(valueOf(p, it0.before) + -0.0002 * valueOf(p, it0.grads));
  });

  it('the next iteration starts from the updated parameters and recalculates its gradients', () => {
    const t = new Trainer(net, data, 0.0002);
    const [a, b] = t.run(2);
    expect(flat(b.before)).toEqual(flat(a.after));
    expect(b.loss).toBeCloseTo(a.lossAfter, 10);
    const probe = traceAll(a.after as Layer[], data.xs, data.ys);
    expect(b.grads[0].w[0][0]).toBeCloseTo(probe.reduce((s, p) => s + p.back[0].dw[0][0], 0) / 3, 10);
    expect(b.grads[0].w[0][0]).not.toBe(a.grads[0].w[0][0]);
    expect(flat(t.params())).toEqual(flat(b.after));
  });

  it('a learning-rate change affects later updates only', () => {
    const t = new Trainer(net, data, 0.0002);
    const done = t.run(5).map((x) => x.lossAfter);
    t.setLr(0.00002);
    const next = t.step()!;
    expect(t.history.slice(0, 5).map((x) => x.lossAfter)).toEqual(done);
    expect(next.lr).toBe(0.00002);
    expect(flat(next.before)).toEqual(flat(t.history[4].after));
    for (const p of paramRefs())
      expect(valueOf(p, next.after)).toBe(valueOf(p, next.before) + -0.00002 * valueOf(p, next.grads));
    // The same as a run that used 0.00002 from that point on.
    const u = new Trainer(t.history[4].after, data, 0.00002);
    expect(u.step()!.lossAfter).toBe(next.lossAfter);
  });

  it('runs are isolated and repeatable: same start and rate, same history; different rates, only the rate differs', () => {
    const [x, y] = compareRates(net, data, [0.0002, 0.0002], 20);
    expect(x.history.map((i) => i.loss)).toEqual(y.history.map((i) => i.loss));
    const [s, m, l] = compareRates(net, data, [0.00002, 0.0002, 0.0004], 30);
    for (const r of [s, m, l]) {
      expect(flat(r.history[0].before)).toEqual(flat(net));
      expect(r.history[0].loss).toBe(s.history[0].loss);
    }
    expect(flat(net)).toEqual(flat(START_NETS.n2221));
  });

  it('the starting network is never changed, and trying a weight uses a copy', () => {
    const p = paramRefs().find((r) => r.id === 'w:G1-Out')!;
    const tried = withParam(net, p, 87);
    expect(tried[2].w[0][0]).toBe(87);
    expect(net[2].w[0][0]).toBe(90);
  });

  it('one house: the slide 2 step at η = 0.0001 lowers the loss; at 0.0005 it overshoots', () => {
    const one = housesData([HOUSES[0]]);
    const good = new Trainer(net, one, 0.0001).step()!;
    const over = new Trainer(net, one, 0.0005).step()!;
    expect(good.lossAfter).toBeLessThan(good.loss);
    expect(over.lossAfter).toBeGreaterThan(over.loss);
  });

  it('engine datasets have two inputs and a 0/1 target', () => {
    const d = engineData({ kind: 'xor' }, 'XOR');
    expect(d.xs).toEqual([
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ]);
    expect(d.ys).toEqual([0, 1, 1, 0]);
  });
});
