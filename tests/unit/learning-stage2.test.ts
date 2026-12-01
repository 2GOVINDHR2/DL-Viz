/**
 * Learning phase, Stage 2 (ADR-121): gradients and backpropagation. The engine's back-propagated gradients are
 * checked against (1) a by-hand backward pass, (2) the chain rule written term by term (`chain.ts`), and (3) finite
 * differences of the engine's own loss. The intro chain x → a → L is checked numerically.
 */
import { describe, expect, it } from 'vitest';
import { allWeights, introChain, weightChain, weightInfo } from '../../src/learn/learning/chain';
import {
  HOUSES,
  NODES,
  START,
  START_NETS,
  features,
  getNet,
  type Layer,
  type NetId,
} from '../../src/learn/learning/experiment';
import { datasetGradients, neuronGradients, traceAll, traceHouse } from '../../src/learn/learning/gradients';

const sig = (z: number) => 1 / (1 + Math.exp(-z));
function forward(layers: Layer[], x: number[]) {
  let a = x;
  const out = layers.map((l) => {
    const z = l.w.map((row, j) => row.reduce((s, w, i) => s + w * a[i], 0) + l.b[j]);
    a = z.map((v) => (l.act === 'sigmoid' ? sig(v) : v));
    return { z, a, input: [] as number[] };
  });
  return out;
}
function byHandBackward(layers: Layer[], x: number[], y: number) {
  const f = forward(layers, x);
  const inputs = [x, ...f.map((l) => l.a)];
  const yhat = f[f.length - 1].a[0];
  let da = [2 * (yhat - y)];
  const res: { dz: number[]; dw: number[][]; db: number[] }[] = [];
  for (let k = layers.length - 1; k >= 0; k--) {
    const l = layers[k];
    const dz = da.map((g, j) => (l.act === 'sigmoid' ? g * f[k].a[j] * (1 - f[k].a[j]) : g));
    const dw = l.w.map((row, j) => row.map((_, i) => dz[j] * inputs[k][i]));
    res[k] = { dz, dw, db: dz };
    da = inputs[k].map((_, i) => l.w.reduce((s, row, j) => s + row[i] * dz[j], 0));
  }
  return { yhat, loss: (yhat - y) ** 2, res };
}
const loss = (layers: Layer[], houses = HOUSES) =>
  houses.reduce((s, h) => s + (forward(layers, features(h)).at(-1)!.a[0] - h.actual) ** 2, 0) / houses.length;
const nudge = (layers: Layer[], k: number, j: number, i: number, d: number): Layer[] =>
  layers.map((l, kk) => ({
    ...l,
    w: l.w.map((r, jj) => r.map((v, ii) => (kk === k && jj === j && ii === i ? v + d : v))),
  }));

describe('Section 1: Stage 1’s network', () => {
  it('the engine’s gradients of the MSE: ∂/∂w = (2/n)Σ(ŷ−y)·area = −146.67, ∂/∂b = (2/n)Σ(ŷ−y) = −3.33', () => {
    const g = neuronGradients(START);
    expect(g.mse).toBeCloseTo(19, 9);
    expect(g.dw).toBeCloseTo((2 / 3) * (-5 * 100 + -4 * 140 + 4 * 210), 9);
    expect(g.db).toBeCloseTo((2 / 3) * (-5 - 4 + 4), 9);
    // A small change approximates the gradient.
    const h = 1e-6;
    // Central differences (the loss curves strongly in w: a one-sided difference would be off by h·∂²/2).
    const mseAt = (p: typeof START) => neuronGradients(p).mse;
    expect((mseAt({ ...START, w: START.w + h }) - mseAt({ ...START, w: START.w - h })) / (2 * h)).toBeCloseTo(
      g.dw,
      3,
    );
    expect((mseAt({ ...START, b: START.b + h }) - mseAt({ ...START, b: START.b - h })) / (2 * h)).toBeCloseTo(
      g.db,
      3,
    );
  });
});

describe('Section 2: the chain x → a → L', () => {
  it('a = 2x = 6, L = a² = 36; ∂L/∂a = 2a = 12, ∂a/∂x = 2, ∂L/∂x = 24 (and a finite difference agrees)', () => {
    const c = introChain(3);
    expect([c.a, c.L]).toEqual([6, 36]);
    expect(c.chain.rows[0].terms.map((t) => t.value)).toEqual([12, 2]);
    expect(c.chain.total).toBe(24);
    const L = (x: number) => (2 * x) ** 2;
    expect((L(3 + 1e-6) - L(3 - 1e-6)) / 2e-6).toBeCloseTo(24, 6);
  });
});

for (const net of ['n221', 'n2221'] as NetId[]) {
  describe(`the ${net === 'n221' ? '2–2–1' : '2–2–2–1'} network`, () => {
    const layers = START_NETS[net];
    it('forward values, loss and every back-propagated gradient: engine = by hand', () => {
      for (const h of HOUSES) {
        const t = traceHouse(layers, h);
        const hand = byHandBackward(layers, features(h), h.actual);
        expect(t.yhat).toBeCloseTo(hand.yhat, 9);
        expect(t.loss).toBeCloseTo(hand.loss, 9);
        expect(t.dyhat).toBeCloseTo(2 * (t.yhat - h.actual), 9);
        layers.forEach((l, k) => {
          l.w.forEach((row, j) => {
            expect(t.back[k].dz[j]).toBeCloseTo(hand.res[k].dz[j], 9);
            expect(t.back[k].db[j]).toBeCloseTo(hand.res[k].db[j], 9);
            row.forEach((_, i) => expect(t.back[k].dw[j][i]).toBeCloseTo(hand.res[k].dw[j][i], 9));
          });
        });
      }
    });

    it('the chain rule written out (sum over paths of products) equals the engine’s gradient, for every weight', () => {
      for (const h of HOUSES) {
        const t = traceHouse(layers, h);
        for (const [from, to] of allWeights(net)) {
          const c = weightChain(net, layers, t, from, to);
          const w = weightInfo(net, layers, from, to);
          expect(c.total).toBeCloseTo(t.back[w.layer].dw[w.j][w.i], 9);
          c.rows.forEach((r) =>
            expect(r.product).toBeCloseTo(
              r.terms.reduce((p, x) => p * x.value, 1),
              12,
            ),
          );
        }
      }
    });

    it('paths: output weights 1 term pair; a weight into the last hidden layer one path; first layer of 2–2–2–1 two paths', () => {
      const t = traceHouse(layers, HOUSES[0]);
      const last = NODES[net][NODES[net].length - 2][0];
      expect(weightChain(net, layers, t, last, 'Out').rows[0].terms).toHaveLength(2);
      if (net === 'n2221') {
        expect(weightChain(net, layers, t, 'H1', 'G1').rows).toHaveLength(1);
        expect(weightChain(net, layers, t, 'A', 'H1').rows.map((r) => r.label)).toEqual([
          'through G1',
          'through G2',
        ]);
        expect(weightChain(net, layers, t, 'A', 'H1').rows[0].terms).toHaveLength(6);
      } else {
        expect(weightChain(net, layers, t, 'A', 'H1').rows).toHaveLength(1);
        expect(weightChain(net, layers, t, 'A', 'H1').rows[0].terms).toHaveLength(4);
      }
    });

    it('MSE gradients: the mean of the houses’ gradients, and a finite difference of the loss agrees', () => {
      const g = datasetGradients(layers);
      expect(g.mse).toBeCloseTo(loss(layers), 9);
      const h = 1e-6;
      layers.forEach((l, k) =>
        l.w.forEach((row, j) =>
          row.forEach((_, i) => {
            const fd = (loss(nudge(layers, k, j, i, h)) - loss(nudge(layers, k, j, i, -h))) / (2 * h);
            expect(g.dw[k][j][i]).toBeCloseTo(fd, 4);
          }),
        ),
      );
    });
  });
}

describe('the experiment state', () => {
  it('predictions near the actual prices, not exact; the parameter state starts at the documented values', () => {
    for (const net of ['n221', 'n2221'] as NetId[]) {
      const t = traceAll(
        START_NETS[net],
        HOUSES.map(features),
        HOUSES.map((h) => h.actual),
      );
      t.forEach((x, n) => expect(Math.abs(x.yhat - HOUSES[n].actual)).toBeLessThan(6));
      expect(t.some((x) => Math.abs(x.yhat - x.y) > 0.5)).toBe(true);
      expect(getNet(net)).toEqual(START_NETS[net]);
    }
    expect(HOUSES.map(features)).toEqual([
      [1, 2],
      [1.4, 3],
      [2.1, 4],
    ]);
  });
});
