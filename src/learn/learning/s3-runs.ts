/**
 * Stage 3's computations (ADR-132), kept apart from the slides so the tests can check them. Everything here is the
 * engine's: `Trainer` runs the engine's own training loop (forward pass, MSE over the three houses, backward pass,
 * gradient descent on all fifteen weights and biases), and `traceAll` is an engine probe (one forward and backward
 * pass per house). Nothing is simulated.
 *
 * The network: Stage 2's 2–2–2–1 network from its starting parameters. The data: the three houses. The loss: MSE,
 * L = ⅓ Σₙ (ŷₙ − yₙ)², so every gradient of L is the mean of the three houses' gradients.
 */
import { START_NETS, type Layer } from './experiment';
import { traceAll, type Trace } from './gradients';
import { Trainer, housesData, paramRefs, valueOf, withParam, type Iter, type ParamRef } from './train';

export const NET: Layer[] = START_NETS.n2221;
export const DATA = housesData();
/** The learning rate of slide 2's and slide 5's update (chosen before the update). */
export const ETA = 0.0002;
/** Iterations of each slide-3 run. */
export const ITERS = 200;

export const param = (id: string): ParamRef => paramRefs().find((p) => p.id === id)!;
export const pName = (p: ParamRef) => (p.kind === 'w' ? `w ${p.from}→${p.to}` : `b ${p.to}`);

/** The network on the three houses: each house's trace, each prediction, each squared error, and their mean. */
export function evaluate(layers: Layer[]) {
  const t = traceAll(layers, DATA.xs, DATA.ys);
  return {
    traces: t,
    preds: t.map((x) => x.yhat),
    losses: t.map((x) => x.loss),
    mse: t.reduce((a, x) => a + x.loss, 0) / t.length,
  };
}

/** One house's gradient of its own loss (ŷ − y)² with respect to a parameter, from the engine's backward pass. */
export function houseGrad(t: Trace, p: ParamRef): number {
  const b = t.back[p.layer];
  return p.kind === 'w' ? b.dw[p.j][p.i!] : b.db[p.j];
}

/** The first update from the starting parameters at a rate (the engine's iteration record; cached). */
const firsts = new Map<number, Iter>();
export function firstUpdate(lr: number): Iter {
  let it = firsts.get(lr);
  if (!it) {
    it = new Trainer(NET, DATA, lr).step()!;
    firsts.set(lr, it);
  }
  return it;
}

/* ------------------------------------------------------------------ slide 1 */

/** A "nice" step (1, 2 or 5 × a power of ten) at or below x. */
const nice = (x: number) => {
  const e = Math.floor(Math.log10(x));
  const m = x / 10 ** e;
  return (m >= 5 ? 5 : m >= 2 ? 2 : 1) * 10 ** e;
};
/**
 * The predefined values a weight can be set to on slide 1: two steps either side of its starting value. The step is
 * sized from how sensitive the loss is to that weight (so every weight's choices visibly change the loss); the
 * gradient's sign is not used, so whether a value helps or hurts is found by evaluating it.
 */
export function choicesFor(p: ParamRef): number[] {
  const g = Math.abs(valueOf(p, firstUpdate(ETA).grads));
  const s = nice(Math.min(5, Math.max(0.01, 1.5 / Math.max(g, 1e-6))));
  const w0 = valueOf(p, NET);
  const r = (v: number) => Math.round(v / s) * s;
  return [-2, -1, 1, 2].map((k) => Number(r(w0 + k * s).toFixed(6)));
}

/* ------------------------------------------------------------------ slide 3: three learning rates */

/**
 * Slide 3's three learning rates, chosen from engine sweeps of 200-iteration runs from the starting parameters
 * (ADR-133). Their labels describe what the engine's runs do, which the tests check:
 * - 0.00001: the loss falls at every iteration, but slowly (11.174 → 4.847);
 * - 0.0002: the loss falls at every iteration and furthest (→ 1.927);
 * - 0.0004: the loss rises on about half the iterations and ends above its start (overshooting).
 */
export const P3_RATES = [
  { id: 'small', name: 'Small', lr: 0.00001 },
  { id: 'suitable', name: 'Suitable', lr: 0.0002 },
  { id: 'large', name: 'Large', lr: 0.0004 },
] as const;
export type P3Id = (typeof P3_RATES)[number]['id'];

/** The size of each update, ‖Δθ‖ over all fifteen parameters (from the engine's before/after records). */
export function updateSizes(t: Trainer): number[] {
  const flat = (ls: Layer[]) => ls.flatMap((l) => [...l.w.flat(), ...l.b]);
  return t.history.map((h) => {
    const a = flat(h.before);
    const b = flat(h.after);
    return Math.sqrt(a.reduce((s, v, i) => s + (b[i] - v) ** 2, 0));
  });
}

/** The first iteration at which a run's loss is at or below `L` (null if never). */
export function reachedAt(losses: number[], L: number): number | null {
  const i = losses.findIndex((v) => v <= L);
  return i < 0 ? null : i;
}

/** A training run of `ITERS` iterations at a rate, from the starting parameters. */
export function trainRun(lr: number, iters = ITERS): Trainer {
  const t = new Trainer(NET, DATA, lr);
  t.run(iters);
  return t;
}

/** The loss before each update, then after the last (finite values only). */
export const lossHistory = (t: Trainer): number[] =>
  (t.history.length
    ? [...t.history.map((h) => h.loss), t.history[t.history.length - 1].lossAfter]
    : [evaluate(t.start).mse]
  ).filter(Number.isFinite);

/** What a run did, read from its own losses (no label comes from the size of η). */
export function behaviour(t: Trainer) {
  const L = lossHistory(t);
  const rises = L.filter((v, i) => i > 0 && v > L[i - 1]).length;
  const start = L[0];
  const end = L[L.length - 1];
  const max = Math.max(...L);
  const reading = t.diverged
    ? `diverged: the loss stopped being a finite number after ${L.length - 1} iterations`
    : rises === 0
      ? end < start * 0.5
        ? 'fell at every iteration'
        : 'fell at every iteration, slowly'
      : end > start
        ? `rose on ${rises} iterations and ended above its start (overshooting)`
        : `fell overall, but rose on ${rises} iterations (fluctuating)`;
  return { start, end, rises, max, iterations: L.length - 1, reading };
}

/* ------------------------------------------------------------------ log sliders */

/** Slider position (0 … STEPS) ⇄ learning rate on a log scale, rounded to two significant figures. */
export const SLIDER_STEPS = 200;
export function lrAt(pos: number, [lo, hi]: readonly [number, number]): number {
  const v = Math.exp(Math.log(lo) + ((Math.log(hi) - Math.log(lo)) * pos) / SLIDER_STEPS);
  return Number(v.toPrecision(2));
}
export function posOf(lr: number, [lo, hi]: readonly [number, number]): number {
  return Math.round(((Math.log(lr) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))) * SLIDER_STEPS);
}

export { valueOf, withParam };
