/**
 * Page 2.2 · Understanding Network Architecture (ADR-118): the mathematics the page relies on.
 *
 * - The truth table is XOR.
 * - The illustrative single neuron gives the engine's values and is wrong on (1, 1).
 * - No single neuron and no straight line separates XOR: a certificate, a seeded search, and the line counter.
 * - The 2–2–1 network computes XOR on all four rows, its output neuron consumes the hidden outputs of the same forward
 *   pass, every displayed quantity matches a by-hand calculation, and it is deterministic.
 */
import { describe, expect, it } from 'vitest';
import {
  lineResult,
  predict,
  side,
  scoreGrid,
  singleTable,
  singleTrace,
  xorTable,
  xorTrace,
} from '../../src/learn/page22/compute';
import { SINGLE, THRESHOLD, XOR, XOR_NET, xorOf } from '../../src/learn/page22/data';

const sig = (z: number) => 1 / (1 + Math.exp(-z));

describe('Page 2.2 · the XOR problem', () => {
  it('the table is XOR: 1 exactly when the inputs differ', () => {
    expect(XOR.map((r) => [r.a, r.b, r.y])).toEqual([
      [0, 0, 0],
      [0, 1, 1],
      [1, 0, 1],
      [1, 1, 0],
    ]);
    for (const r of XOR) expect(xorOf(r.a, r.b)).toBe(r.y);
    expect(THRESHOLD).toBe(0.5);
  });

  it('the illustrative single neuron: engine values equal sigmoid(A + B − 0.5); wrong only on (1, 1)', () => {
    for (const r of XOR) {
      const t = singleTrace(r.a, r.b);
      const z = SINGLE.w[0] * r.a + SINGLE.w[1] * r.b + SINGLE.b;
      expect(t.z).toBeCloseTo(z, 12);
      expect(t.score).toBeCloseTo(sig(z), 12);
      expect(t.contributions[0]).toBeCloseTo(SINGLE.w[0] * r.a, 12);
      expect(t.contributions[1]).toBeCloseTo(SINGLE.w[1] * r.b, 12);
    }
    expect(singleTable().map((r) => r.predicted)).toEqual([0, 1, 1, 1]);
    expect(singleTable().filter((r) => r.ok)).toHaveLength(3);
  });
});

describe('Page 2.2 · one neuron (one straight line) cannot separate XOR', () => {
  it('certificate: z(0,1) + z(1,0) = z(0,0) + z(1,1) for every w and b, so no threshold separates the classes', () => {
    // A neuron predicts 1 iff z = w₁A + w₂B + b ≥ t' (sigmoid is increasing). XOR needs z(0,1), z(1,0) ≥ t' and
    // z(0,0), z(1,1) < t'; adding gives z(0,1) + z(1,0) ≥ 2t' > z(0,0) + z(1,1). But both sides equal w₁ + w₂ + 2b.
    for (let k = 0; k < 1000; k++) {
      const w1 = Math.sin(k) * 9;
      const w2 = Math.cos(3 * k) * 9;
      const b = Math.sin(7 * k) * 9;
      const z = (a: number, c: number) => w1 * a + w2 * c + b;
      expect(z(0, 1) + z(1, 0)).toBeCloseTo(z(0, 0) + z(1, 1), 9);
    }
  });

  it('a seeded search of 200 000 neurons never gets more than 3 of 4 right; 3 is reached', () => {
    let seed = 12345;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31) * 2 - 1;
    let best = 0;
    for (let k = 0; k < 200_000; k++) {
      const w1 = rnd() * 10;
      const w2 = rnd() * 10;
      const b = rnd() * 10;
      const right = XOR.filter((r) => predict(sig(w1 * r.a + w2 * r.b + b)) === r.y).length;
      best = Math.max(best, right);
    }
    expect(best).toBe(3);
  });

  it('the line counter: never 4 of 4 over 50 000 random lines, often 3; points on the line are not separated', () => {
    let seed = 99;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31) * 2 - 0.5;
    const counts = new Set<number>();
    for (let k = 0; k < 50_000; k++) {
      const r = lineResult({ x: rnd(), y: rnd() }, { x: rnd(), y: rnd() });
      counts.add(r.count);
      expect(r.count).toBeLessThanOrEqual(3);
      expect(r.correct.filter(Boolean).length).toBe(r.count);
    }
    expect(counts.has(3)).toBe(true);
    // A line through (0,1) and (1,0): those two points are on it, (0,0) and (1,1) are on opposite sides.
    const d = lineResult({ x: 0, y: 1 }, { x: 1, y: 0 });
    expect(d.sides[1]).toBe(0);
    expect(d.sides[2]).toBe(0);
    expect(d.count).toBe(1);
    // The vertical line x = 0.5 puts (0,·) and (1,·) apart: 2 of 4.
    expect(lineResult({ x: 0.5, y: -1 }, { x: 0.5, y: 2 }).count).toBe(2);
    // A line cutting off (1,1) alone: 3 of 4.
    const c = lineResult({ x: 0.2, y: 1.5 }, { x: 1.5, y: 0.2 });
    expect(c.count).toBe(3);
    expect(c.correct).toEqual([false, true, true, true]); // (1,1) alone on the 0 side; (0,0) is with the 1s
    expect(side({ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 0.3, y: 1 })).toBe(1);
  });
});

describe('Page 2.2 · the 2–2–1 network computes XOR', () => {
  it('hidden neurons, by hand: H1 = sigmoid(6A + 6B − 3), H2 = sigmoid(−6A − 6B + 9)', () => {
    for (const r of XOR) {
      const t = xorTrace(r.a, r.b);
      XOR_NET.hidden.forEach((h, j) => {
        const z = h.w[0] * r.a + h.w[1] * r.b + h.b;
        expect(t.hidden[j].z).toBeCloseTo(z, 12);
        expect(t.hidden[j].sum).toBeCloseTo(z - h.b, 12);
        expect(t.hidden[j].score).toBeCloseTo(sig(z), 12);
        expect(t.hidden[j].contributions[0]).toBeCloseTo(h.w[0] * r.a, 12);
        expect(t.hidden[j].contributions[1]).toBeCloseTo(h.w[1] * r.b, 12);
      });
    }
  });

  it('the output neuron consumes the hidden outputs of the same forward pass: Out = sigmoid(8·H1 + 8·H2 − 12)', () => {
    for (const r of XOR) {
      const t = xorTrace(r.a, r.b);
      expect(t.output.x).toEqual(t.hidden.map((h) => h.score));
      const z =
        XOR_NET.output.w[0] * t.hidden[0].score + XOR_NET.output.w[1] * t.hidden[1].score + XOR_NET.output.b;
      expect(t.output.z).toBeCloseTo(z, 12);
      expect(t.output.score).toBeCloseTo(sig(z), 12);
      t.output.contributions.forEach((c, k) =>
        expect(c).toBeCloseTo(XOR_NET.output.w[k] * t.hidden[k].score, 12),
      );
    }
  });

  it('all four rows: the prediction equals XOR, with a clear margin; the scores are the documented ones', () => {
    const rows = xorTable();
    expect(rows.map((r) => r.predicted)).toEqual([0, 1, 1, 0]);
    expect(rows.every((r) => r.ok)).toBe(true);
    for (const r of rows) expect(Math.abs(r.t.output.score - THRESHOLD)).toBeGreaterThan(0.4);
    expect(rows.map((r) => +r.t.output.score.toFixed(3))).toEqual([0.026, 0.962, 0.962, 0.026]);
    expect(rows.map((r) => r.t.hidden.map((h) => +h.score.toFixed(3)))).toEqual([
      [0.047, 1],
      [0.953, 0.953],
      [0.953, 0.953],
      [1, 0.047],
    ]);
  });

  it('the hidden neurons compute different things on the same inputs', () => {
    const rows = xorTable();
    expect(rows.some((r) => Math.abs(r.t.hidden[0].score - r.t.hidden[1].score) > 0.5)).toBe(true);
  });

  it('is deterministic', () => {
    expect(JSON.stringify(xorTrace(1, 0))).toBe(JSON.stringify(xorTrace(1, 0)));
    expect(JSON.stringify(scoreGrid('network', 8, -0.25, 1.25))).toBe(
      JSON.stringify(scoreGrid('network', 8, -0.25, 1.25)),
    );
  });

  it('decision-region grids are the engine’s scores at each cell centre', () => {
    const g = scoreGrid('network', 4, 0, 1);
    // Row 0 is the top (B high); cell (row 0, col 0) is at A = 0.125, B = 0.875.
    expect(g[0][0]).toBeCloseTo(xorTrace(0.125, 0.875).output.score, 12);
    const s = scoreGrid('single', 4, 0, 1);
    expect(s[3][3]).toBeCloseTo(singleTrace(0.875, 0.125).score, 12);
  });
});
