/**
 * Stage 3, slide 4 (ADR-133): an ILLUSTRATIVE one-dimensional loss landscape for exploring gradient descent. It is a
 * mathematical function chosen for teaching, not the DL-VizLab network's loss, and it never calls the engine.
 *
 *   L(w)   = ¼ w⁴ − w² + 0.3 w + 2
 *   L′(w)  = w³ − 2 w + 0.3
 *   L″(w)  = 3 w² − 2
 *
 * L′ has three real roots (found below by bisection and checked in the tests):
 *   w ≈ −1.4840  L ≈ 0.5650  L″ > 0  the global minimum (on this plotted range)
 *   w ≈  0.1517  L ≈ 2.0226  L″ < 0  a local maximum (the ridge between the two basins)
 *   w ≈  1.3322  L ≈ 1.4123  L″ > 0  a local minimum, higher than the global one
 *
 * Gradient descent: w_{k+1} = w_k − η L′(w_k), with the derivative recalculated at every new position. For the
 * slider's range of η (0.005 to 0.5) and every offered starting position, every trajectory stays inside the plotted
 * range [−2.5, 2.5] for MAX_STEPS updates (the tests check the whole grid), so nothing here diverges, and the page
 * never claims divergence.
 */

export const loss = (w: number) => 0.25 * w ** 4 - w ** 2 + 0.3 * w + 2;
export const dLoss = (w: number) => w ** 3 - 2 * w + 0.3;
export const d2Loss = (w: number) => 3 * w ** 2 - 2;

/** The plotted range of w. */
export const W_RANGE = [-2.5, 2.5] as const;
/** The learning-rate slider's range (log scale). */
export const LR_RANGE = [0.005, 0.5] as const;
/** Updates per run, at most. */
export const MAX_STEPS = 100;
/** A run has settled when an update moves w by less than this. */
export const SETTLE = 1e-4;

/** The offered starting positions. */
export const STARTS = [-2.2, -0.6, 0.6, 2.2] as const;
/** Quick choices for η; any value on the slider is allowed. */
export const PRESETS = [
  { id: 'small', name: 'Small', lr: 0.01 },
  { id: 'suitable', name: 'Suitable', lr: 0.1 },
  { id: 'large', name: 'Large', lr: 0.45 },
] as const;

/** A root of L′ in [a, b] (L′ changes sign there), by bisection. */
function root(a: number, b: number): number {
  let fa = dLoss(a);
  for (let i = 0; i < 200; i++) {
    const m = (a + b) / 2;
    const fm = dLoss(m);
    if (fa * fm <= 0) b = m;
    else {
      a = m;
      fa = fm;
    }
  }
  return (a + b) / 2;
}

/** The critical points of L: where L′(w) = 0. */
export const CRITICAL = [root(-2, -1), root(-0.5, 0.5), root(1, 2)].map((w) => ({
  w,
  L: loss(w),
  kind: d2Loss(w) > 0 ? ('min' as const) : ('max' as const),
}));
export const GLOBAL_MIN = CRITICAL[0];
export const LOCAL_MIN = CRITICAL[2];
export const RIDGE = CRITICAL[1];

export interface Update {
  /** 1-based update number. */
  k: number;
  w: number;
  L: number;
  /** L′(w) at the position before the update. */
  g: number;
  lr: number;
  /** −η L′(w). */
  dw: number;
  wNew: number;
  LNew: number;
}

/** Gradient descent from w0 at η: every update, recalculating the derivative at each new position. */
export function descend(w0: number, lr: number, max = MAX_STEPS): Update[] {
  const out: Update[] = [];
  let w = w0;
  for (let k = 1; k <= max; k++) {
    const g = dLoss(w);
    const dw = -lr * g;
    const wNew = w + dw;
    out.push({ k, w, L: loss(w), g, lr, dw, wNew, LNew: loss(wNew) });
    w = wNew;
    if (Math.abs(dw) < SETTLE) break;
  }
  return out;
}

/** What a trajectory did, read from its own positions. */
export function describe(us: Update[]) {
  const last = us[us.length - 1];
  const settled = Math.abs(last.dw) < SETTLE;
  const end = last.wNew;
  // The minimum it is nearest at the end, and whether it crossed that minimum back and forth.
  const near = Math.abs(end - GLOBAL_MIN.w) < Math.abs(end - LOCAL_MIN.w) ? GLOBAL_MIN : LOCAL_MIN;
  const crossings = us.filter((u) => (u.w - near.w) * (u.wNew - near.w) < 0).length;
  const tail = us.slice(-10);
  const alternating =
    tail.length >= 4 && tail.every((u, i) => i === 0 || Math.sign(u.dw) !== Math.sign(tail[i - 1].dw));
  const state: 'settled' | 'oscillating' | 'moving' = settled
    ? 'settled'
    : alternating
      ? 'oscillating'
      : 'moving';
  return {
    updates: us.length,
    end,
    Lend: last.LNew,
    settled,
    state,
    near: near === GLOBAL_MIN ? ('global' as const) : ('local' as const),
    crossings,
    /** The largest single move. */
    maxStep: Math.max(...us.map((u) => Math.abs(u.dw))),
  };
}
