/**
 * Stage 2, Section 1's trial parameters (ADR-123): a copy of Stage 1's neuron that the learner nudges on Slides 1, 2A
 * and 2B. Only this copy changes. The network's own parameters (`experiment.ts`) are read as the "original" values
 * and never written: Stage 2 does not train or update the network.
 *
 * Nudges are cumulative: each one adds the selected step to the current value of the selected parameter.
 */
import { useSyncExternalStore } from 'react';
import { getParams, type Params } from './experiment';

export type PName = keyof Params;

/** Step sizes the learner can choose, per parameter. */
export const STEPS: Record<PName, readonly number[]> = {
  w: [0.0001, 0.001, 0.01],
  b: [0.1, 0.5, 1],
};

export interface Trial {
  /** The trial parameters. */
  p: Params;
  /** The parameter the controls change. */
  param: PName;
  /** The step size chosen for each parameter. */
  step: Record<PName, number>;
  /** How many nudges have been applied since the last reset, per parameter (signed: up minus down). */
  count: Record<PName, number>;
}

const fresh = (): Trial => ({
  p: { ...getParams() },
  param: 'w',
  step: { w: 0.001, b: 0.5 },
  count: { w: 0, b: 0 },
});

let state: Trial | null = null;
const listeners = new Set<() => void>();
const get = (): Trial => (state ??= fresh());
const set = (t: Trial) => {
  state = t;
  listeners.forEach((f) => f());
};

/** Removes floating-point dust, so 0.4 + 3 × 0.001 reads 0.403. */
const clean = (v: number) => Math.round(v * 1e9) / 1e9;

export const trial = {
  get,
  select: (param: PName) => set({ ...get(), param }),
  setStep: (param: PName, step: number) => set({ ...get(), step: { ...get().step, [param]: step } }),
  /** Add one step (dir +1) or subtract one (dir −1) to the selected parameter. */
  nudge: (dir: 1 | -1) => {
    const t = get();
    const k = t.param;
    set({
      ...t,
      p: { ...t.p, [k]: clean(t.p[k] + dir * t.step[k]) },
      count: { ...t.count, [k]: t.count[k] + dir },
    });
  },
  /** Put one parameter back to the network's value. */
  reset: (k: PName) => {
    const t = get();
    set({ ...t, p: { ...t.p, [k]: getParams()[k] }, count: { ...t.count, [k]: 0 } });
  },
  /** Put both parameters back. */
  resetAll: () => {
    const t = get();
    set({ ...t, p: { ...getParams() }, count: { w: 0, b: 0 } });
  },
  /** Slide 2A's worked example: the original parameters with w nudged once by +0.001. */
  example: () => {
    const base = getParams();
    set({
      ...get(),
      param: 'w',
      step: { ...get().step, w: 0.001 },
      p: { w: clean(base.w + 0.001), b: base.b },
      count: { w: 1, b: 0 },
    });
  },
};

export function useTrial(): Trial {
  return useSyncExternalStore(
    (f) => {
      listeners.add(f);
      return () => listeners.delete(f);
    },
    get,
    get,
  );
}

/** A parameter value as the controls show it: w to the precision of its smallest step, b to two decimals. */
export const showParam = (k: PName, v: number) => {
  const s = v.toFixed(k === 'w' ? (Math.abs(clean(v * 1000) - Math.round(v * 1000)) > 1e-9 ? 4 : 3) : 2);
  return s.replace('-', '−');
};
