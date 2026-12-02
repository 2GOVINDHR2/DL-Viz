/**
 * Stage 3's computations (ADR-131), kept apart from the slides so the tests can check them. Everything here is the
 * engine's: `Trainer` runs the engine's own training loop (forward pass, MSE, backward pass, SGD on all fifteen
 * weights and biases), and `traceAll` is an engine probe. Nothing is simulated.
 *
 * - The network: Stage 2's 2–2–2–1 network, from its starting parameters. The data: the three houses, loss MSE.
 * - Three learning rates, chosen from engine sweeps so that each shows its behaviour on this model and data:
 *   small (slow but steady), suitable (faster and steady), large (overshoots and oscillates).
 * - The comparison: three independent runs of the same length from identical starting parameters, computed once and
 *   kept; slides 4–6 all read them.
 */
import { START_NETS, type Layer } from './experiment';
import { traceAll } from './gradients';
import { Trainer, housesData, paramRefs, valueOf, withParam, type Iter, type ParamRef } from './train';

export const NET: Layer[] = START_NETS.n2221;
export const DATA = housesData();
export const RATES = [
  { id: 'small', name: 'Small', lr: 0.00002 },
  { id: 'suitable', name: 'Suitable', lr: 0.0002 },
  { id: 'large', name: 'Too large', lr: 0.0004 },
] as const;
export type RateId = (typeof RATES)[number]['id'];
export const rateOf = (id: RateId) => RATES.find((r) => r.id === id)!;
export const ITERS = 200;

export const param = (id: string): ParamRef => paramRefs().find((p) => p.id === id)!;

/** The network on the three houses: each prediction, each squared error, and their mean (the engine's MSE). */
export function evaluate(layers: Layer[]) {
  const t = traceAll(layers, DATA.xs, DATA.ys);
  return {
    traces: t,
    preds: t.map((x) => x.yhat),
    losses: t.map((x) => x.loss),
    mse: t.reduce((a, x) => a + x.loss, 0) / t.length,
  };
}

/** The first update from the starting parameters at a rate (cached; the engine's iteration record). */
const firsts = new Map<number, Iter>();
export function firstUpdate(lr: number): Iter {
  let it = firsts.get(lr);
  if (!it) {
    it = new Trainer(NET, DATA, lr).step()!;
    firsts.set(lr, it);
  }
  return it;
}

/** Parameters moved a step α along the update direction −∇θL (α = η gives exactly the update at that rate). */
export function along(it: Iter, a: number): Layer[] {
  return (it.before as Layer[]).map((l, k) => ({
    act: l.act,
    w: l.w.map((row, j) => row.map((v, i) => v - a * it.grads[k].w[j][i])),
    b: l.b.map((v, j) => v - a * it.grads[k].b[j]),
  }));
}

/** The loss along the update direction for step sizes 0 … max (engine probes). */
export function directionCurve(max: number, n = 46): { a: number; L: number }[] {
  const it = firstUpdate(RATES[1].lr);
  return Array.from({ length: n }, (_, i) => {
    const a = (max * i) / (n - 1);
    return { a, L: evaluate(along(it, a)).mse };
  });
}

/** The loss along one parameter with all the others held at their starting values (engine probes). */
export function paramCurve(p: ParamRef, lo: number, hi: number, n = 41): { v: number; L: number }[] {
  return Array.from({ length: n }, (_, i) => {
    const v = lo + ((hi - lo) * i) / (n - 1);
    return { v, L: evaluate(withParam(NET, p, v)).mse };
  });
}

/* ------------------------------------------------------------------ the controlled comparison */

let runs: Record<RateId, Trainer> | null = null;
/** The three runs (identical start, data, model and loss; only η differs), computed on first use and kept. */
export function comparison(): Record<RateId, Trainer> {
  if (!runs) {
    const r = {} as Record<RateId, Trainer>;
    for (const x of RATES) {
      const t = new Trainer(NET, DATA, x.lr);
      t.run(ITERS);
      r[x.id] = t;
    }
    runs = r;
  }
  return runs;
}

/** The loss before each update, then after the last. */
export const lossHistory = (t: Trainer): number[] =>
  t.history.length
    ? [...t.history.map((h) => h.loss), t.history[t.history.length - 1].lossAfter]
    : [evaluate(t.start).mse];

/** The parameters after k updates (k = 0: the start). */
export const paramsAt = (t: Trainer, k: number): Layer[] =>
  (k === 0 ? t.start : t.history[Math.min(k, t.history.length) - 1].after) as Layer[];

/** What a run did, read from its own numbers (no label comes from the size of η). */
export function behaviour(t: Trainer) {
  const L = lossHistory(t);
  const rises = L.filter((v, i) => i > 0 && v > L[i - 1]).length;
  const max = Math.max(...L);
  return {
    start: L[0],
    end: L[L.length - 1],
    rises,
    max,
    iterations: L.length - 1,
    reading:
      rises === 0
        ? 'fell at every iteration'
        : L[L.length - 1] > L[0]
          ? `overshot: rose on ${rises} iterations and ended above its start`
          : `oscillated: rose on ${rises} of ${L.length - 1} iterations`,
  };
}

export { valueOf };
