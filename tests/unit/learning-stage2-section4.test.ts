/**
 * Stage 2, Section 4 (ADR-124): the terms the guided paths slide explains. Every term carries its kind and the
 * full-precision numbers it is built from; each kind's value follows from those numbers; each path's product and
 * the sum over paths match the engine's backward pass, with no rounding in between.
 */
import { describe, expect, it } from 'vitest';
import { allWeights, weightChain, weightInfo } from '../../src/learn/learning/chain';
import { HOUSES, START_NETS } from '../../src/learn/learning/experiment';
import { traceHouse } from '../../src/learn/learning/gradients';

const net = START_NETS.n2221;

describe('the paths of the 2–2–2–1 network', () => {
  it('H1 → G1 has one path of four terms; A → H1 two paths of six, through G1 and G2', () => {
    const t = traceHouse(net, HOUSES[0]);
    const one = weightChain('n2221', net, t, 'H1', 'G1');
    expect(one.rows.map((r) => r.terms.map((x) => x.kind))).toEqual([['loss', 'out', 'sigmoid', 'weight']]);
    const two = weightChain('n2221', net, t, 'A', 'H1');
    expect(two.rows.map((r) => r.label)).toEqual(['through G1', 'through G2']);
    for (const r of two.rows)
      expect(r.terms.map((x) => x.kind)).toEqual(['loss', 'out', 'sigmoid', 'between', 'sigmoid', 'weight']);
    expect(two.rows.map((r) => r.terms.map((x) => x.at))).toEqual([
      ['Out', 'G1', 'G1', 'G1', 'H1', 'H1'],
      ['Out', 'G2', 'G2', 'G2', 'H1', 'H1'],
    ]);
  });

  it('every term’s value follows from its own numbers, which are the engine’s forward values', () => {
    for (const h of HOUSES) {
      const t = traceHouse(net, h);
      for (const [f, to] of allWeights('n2221'))
        for (const r of weightChain('n2221', net, t, f, to).rows)
          for (const x of r.terms) {
            const n = x.nums!;
            if (x.kind === 'loss') {
              expect(n.yhat).toBe(t.yhat);
              expect(x.value).toBeCloseTo(2 * (n.yhat - n.y), 12);
            }
            if (x.kind === 'sigmoid') {
              expect(x.value).toBeCloseTo(n.a * (1 - n.a), 12);
              expect(n.a).toBeCloseTo(1 / (1 + Math.exp(-n.z)), 12);
            }
            if (x.kind === 'out' || x.kind === 'between') expect(x.value).toBe(n.w);
            if (x.kind === 'weight') {
              expect(x.value).toBe(n.x);
              expect(n.w).toBe(weightInfo('n2221', net, x.from!, x.at!).w);
            }
          }
    }
  });

  it('each path is the product of its terms; the gradient is the sum over paths; both match the engine', () => {
    for (const h of HOUSES) {
      const t = traceHouse(net, h);
      for (const [f, to] of allWeights('n2221')) {
        const c = weightChain('n2221', net, t, f, to);
        const wi = weightInfo('n2221', net, f, to);
        for (const r of c.rows) expect(r.product).toBe(r.terms.reduce((p, x) => p * x.value, 1));
        expect(c.total).toBe(c.rows.reduce((s, r) => s + r.product, 0));
        expect(c.total).toBeCloseTo(t.back[wi.layer].dw[wi.j][wi.i], 10);
      }
    }
  });

  it('rounding for display would not give the same total: the slide must use full precision', () => {
    const t = traceHouse(net, HOUSES[0]);
    const c = weightChain('n2221', net, t, 'A', 'H1');
    const rounded = c.rows.reduce(
      (s, r) => s + r.terms.reduce((p, x) => p * Number(x.value.toFixed(3)), 1),
      0,
    );
    expect(Math.abs(rounded - c.total)).toBeGreaterThan(1e-4);
    expect(c.total).toBeCloseTo(t.back[0].dw[0][0], 10);
  });
});
