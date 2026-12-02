/**
 * Stage 2, Sections 1–2 (ADR-123): the single neuron's per-house gradients, its loss curve and the flat point, the
 * shared trial parameters (cumulative nudges, resets), the photo editor's pixel operations and their order, and the
 * chain x → a → L.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import { introChain } from '../../src/learn/learning/chain';
import { HOUSES, START, getParams, runNetwork } from '../../src/learn/learning/experiment';
import {
  lossCurve,
  neuronDataset,
  neuronGradients,
  signOf,
  zeroGradientW,
} from '../../src/learn/learning/gradients';
import { showParam, trial } from '../../src/learn/learning/nudge';
import {
  brightness,
  contrast,
  contrastFactor,
  edit,
  makePhoto,
  PHOTO_H,
  PHOTO_W,
} from '../../src/learn/learning/photo';

describe('Slide 2A: the gradient as the mean of the engine’s per-house gradients', () => {
  it('per house, ∂ℓ/∂w = 2(ŷ − y)·area and ∂ℓ/∂b = 2(ŷ − y), from the engine', () => {
    const d = neuronDataset(START);
    expect(d.rows.map((r) => r.trace.yhat)).toEqual([40, 56, 84].map((v) => expect.closeTo(v, 9)));
    d.rows.forEach((r) => {
      expect(r.trace.dyhat).toBeCloseTo(2 * (r.trace.yhat - r.house.actual), 9);
      expect(r.dw).toBeCloseTo(r.trace.dyhat * r.house.area, 9);
      expect(r.db).toBeCloseTo(r.trace.dyhat, 9);
    });
    expect(d.rows.map((r) => r.dw)).toEqual([-1000, -1120, 1680].map((v) => expect.closeTo(v, 6)));
    expect(d.dw).toBeCloseTo(-146.6667, 3);
    expect(d.db).toBeCloseTo(-3.3333, 3);
    expect(d.mse).toBeCloseTo(19, 9);
  });

  it('agrees with neuronGradients and runNetwork at other parameters', () => {
    for (const p of [
      { w: 0.401, b: 0 },
      { w: 0.37, b: 2.5 },
      { w: 0.45, b: -4 },
    ]) {
      const d = neuronDataset(p);
      const g = neuronGradients(p);
      expect(d.dw).toBeCloseTo(g.dw, 9);
      expect(d.db).toBeCloseTo(g.db, 9);
      expect(d.mse).toBeCloseTo(runNetwork(p).mse, 9);
    }
  });

  it('the worked example: 19 → 18.8779, ΔMSE = −0.1221, ΔMSE/Δw = −122.1, against −146.667', () => {
    const a = runNetwork({ w: 0.4, b: 0 }).mse;
    const b = runNetwork({ w: 0.401, b: 0 }).mse;
    expect(b).toBeCloseTo(18.8779, 9);
    expect(b - a).toBeCloseTo(-0.1221, 9);
    expect((b - a) / 0.001).toBeCloseTo(-122.1, 6);
  });
});

describe('Slide 2B: the loss curve and its tangent', () => {
  it('MSE(w) with b fixed is a convex quadratic: constant, positive second differences', () => {
    for (const b of [0, 1.5, -3]) {
      const c = lossCurve(b, 0.38, 0.43, 41);
      const d2 = c.slice(2).map((p, k) => p.mse - 2 * c[k + 1].mse + c[k].mse);
      d2.forEach((x) => {
        expect(x).toBeGreaterThan(0);
        expect(x).toBeCloseTo(d2[0], 8);
      });
    }
  });

  it('the engine gradient is the slope of the curve (central differences)', () => {
    for (const w of [0.395, 0.4, 0.403, 0.41]) {
      const h = 1e-6;
      const fd = (runNetwork({ w: w + h, b: 0 }).mse - runNetwork({ w: w - h, b: 0 }).mse) / (2 * h);
      expect(neuronGradients({ w, b: 0 }).dw).toBeCloseTo(fd, 3);
    }
  });

  it('the flat point is the minimum: Σ area·(y − b) / Σ area²', () => {
    for (const b of [0, 0.5, -2]) {
      const exact =
        HOUSES.reduce((s, h) => s + h.area * (h.actual - b), 0) / HOUSES.reduce((s, h) => s + h.area ** 2, 0);
      const z = zeroGradientW(b);
      expect(z).toBeCloseTo(exact, 9);
      expect(Math.abs(neuronGradients({ w: z, b }).dw)).toBeLessThan(1e-6);
      expect(runNetwork({ w: z, b }).mse).toBeLessThan(runNetwork({ w: z + 0.001, b }).mse);
      expect(runNetwork({ w: z, b }).mse).toBeLessThan(runNetwork({ w: z - 0.001, b }).mse);
    }
  });

  it('the three signs along w = 0.400, 0.403, 0.404 (b = 0)', () => {
    expect(signOf(neuronGradients({ w: 0.4, b: 0 }).dw)).toBe('negative');
    expect(signOf(neuronGradients({ w: 0.403, b: 0 }).dw)).toBe('zero');
    expect(signOf(neuronGradients({ w: 0.404, b: 0 }).dw)).toBe('positive');
  });
});

describe('the trial parameters (Slides 1, 2A, 2B)', () => {
  beforeEach(() => trial.resetAll());

  it('nudges add up, steps change, resets restore one or both; the network is never written', () => {
    trial.select('w');
    trial.nudge(1);
    trial.nudge(1);
    trial.nudge(1);
    expect(trial.get().p).toEqual({ w: 0.403, b: 0 });
    expect(trial.get().count.w).toBe(3);
    trial.setStep('w', 0.01);
    trial.nudge(-1);
    expect(trial.get().p.w).toBe(0.393);
    trial.select('b');
    trial.nudge(1);
    trial.nudge(1);
    expect(trial.get().p).toEqual({ w: 0.393, b: 1 });
    trial.reset('b');
    expect(trial.get().p).toEqual({ w: 0.393, b: 0 });
    trial.resetAll();
    expect(trial.get().p).toEqual({ ...START });
    trial.example();
    expect(trial.get().p).toEqual({ w: 0.401, b: 0 });
    expect(getParams()).toEqual({ ...START });
  });

  it('shows w to three decimals (four for a 0.0001 step) and b to two', () => {
    expect(showParam('w', 0.4)).toBe('0.400');
    expect(showParam('w', 0.4031)).toBe('0.4031');
    expect(showParam('b', -0.5)).toBe('−0.50');
  });
});

describe('Slide 3A: the photo editor', () => {
  const img = makePhoto();

  it('is one fixed, slightly underexposed picture', () => {
    expect(img.length).toBe(PHOTO_W * PHOTO_H * 4);
    expect(makePhoto()).toBe(img);
    let s = 0;
    for (let i = 0; i < img.length; i += 4) s += img[i] + img[i + 1] + img[i + 2];
    const mean = s / ((img.length / 4) * 3);
    expect(mean).toBeGreaterThan(30);
    expect(mean).toBeLessThan(110);
  });

  it('brightness adds to every channel; contrast scales around 128; both clamp to 0–255; alpha kept', () => {
    const px = new Uint8ClampedArray([10, 128, 250, 255, 0, 200, 60, 255]);
    expect(Array.from(brightness(px, 20))).toEqual([30, 148, 255, 255, 20, 220, 80, 255]);
    expect(Array.from(brightness(px, -20))).toEqual([0, 108, 230, 255, 0, 180, 40, 255]);
    expect(contrastFactor(50)).toBe(1.5);
    expect(Array.from(contrast(px, 50))).toEqual([0, 128, 255, 255, 0, 236, 26, 255]);
    expect(Array.from(contrast(px, -100))).toEqual([128, 128, 128, 255, 128, 128, 128, 255]);
  });

  it('contrast acts on the brightness-adjusted image; the order matters', () => {
    const a = edit(img, 20, 30);
    expect(Array.from(a)).toEqual(Array.from(contrast(brightness(img, 20), 30)));
    expect(Array.from(a)).not.toEqual(Array.from(brightness(contrast(img, 30), 20)));
    expect(Array.from(a)).not.toEqual(Array.from(contrast(img, 30)));
    expect(Array.from(edit(img, 0, 0))).toEqual(Array.from(img));
  });
});

describe('Slide 3B: the chain x → a → L', () => {
  it('x = 3 → a = 6, L = 36; x = 3.01 → a = 6.02, L = 36.2404', () => {
    expect(introChain(3)).toMatchObject({ x: 3, a: 6, L: 36 });
    const c = introChain(3.01);
    expect(c.a).toBeCloseTo(6.02, 12);
    expect(c.L).toBeCloseTo(36.2404, 12);
    expect(c.a - 6).toBeCloseTo(0.02, 12);
    expect(c.L - 36).toBeCloseTo(0.2404, 12);
  });
});
