/**
 * Page 2.1 (ADR-116): mathematical validation. The engine's values are checked against a by-hand calculation, the
 * single-neuron limitation is proved (no weights and bias classify every email), and the 4–3–1 network's forward
 * pass is checked from inputs to prediction.
 */
import { describe, expect, it } from 'vitest';
import { classify, networkTrace, neuronTrace } from '../../src/learn/page21/compute';
import { byId, EMAILS, FEATURES, NETWORK, NEURON, THRESHOLD } from '../../src/learn/page21/data';

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
const byHand = (x: readonly number[], w: readonly number[], b: number) => {
  const contributions = x.map((v, i) => v * w[i]);
  const sum = contributions.reduce((a, c) => a + c, 0);
  return { contributions, sum, z: sum + b, score: sigmoid(sum + b) };
};
const isSuspicious = (l: string) => (l === 'suspicious' ? 1 : 0);

describe('the email scenario', () => {
  it('four characteristics, binary inputs, distinct emails, labels never contradicting', () => {
    expect(FEATURES.map((f) => f.name)).toEqual([
      'Suspicious links',
      'Unusual wording',
      'Sender reputation',
      'Email formatting',
    ]);
    for (const e of EMAILS) {
      expect(e.x).toHaveLength(4);
      for (const v of e.x) expect([0, 1]).toContain(v);
    }
    expect(new Set(EMAILS.map((e) => e.x.join(''))).size).toBe(EMAILS.length);
    expect(EMAILS.length).toBe(8);
  });
});

describe('the single neuron', () => {
  it('matches the by-hand calculation on every email, at the fixed setting and at others', () => {
    const settings = [NEURON, { w: [0.5, 0.5, 0, -0.5], b: -0.5 }, { w: [-1.3, 2.7, 0.4, -3.9], b: 1.1 }];
    for (const s of settings)
      for (const e of EMAILS) {
        const t = neuronTrace(e.x, s.w, s.b);
        const h = byHand(e.x, s.w, s.b);
        t.contributions.forEach((c, i) => expect(c).toBeCloseTo(h.contributions[i], 12));
        expect(t.sum).toBeCloseTo(h.sum, 12);
        expect(t.z).toBeCloseTo(h.z, 12);
        expect(t.score).toBeCloseTo(h.score, 12);
        expect(t.score).toBeGreaterThan(0);
        expect(t.score).toBeLessThan(1);
      }
  });
  it('classifies by the configured threshold, at or above meaning suspicious', () => {
    expect(THRESHOLD).toBe(0.5);
    expect(classify(0.5)).toBe('suspicious');
    expect(classify(0.4999)).toBe('legitimate');
    expect(classify(0.7, 0.8)).toBe('legitimate');
    expect(classify(0.8, 0.8)).toBe('suspicious');
  });
  it('the main email: inputs (1, 1, 1, 0), score 0.924 at the fixed setting, predicted suspicious, actually suspicious', () => {
    const t = neuronTrace(byId('main').x, NEURON.w, NEURON.b);
    expect(t.contributions).toEqual([2, 1, 1.5, 0]);
    expect(t.z).toBeCloseTo(2.5, 12);
    expect(t.score).toBeCloseTo(0.924142, 6);
    expect(classify(t.score)).toBe('suspicious');
  });
});

describe('a single neuron cannot classify every email (Passage 11)', () => {
  // Two suspicious and two legitimate emails whose inputs, each with a 1 appended for the bias, add up to the same
  // vector. For any weights w and bias b, the two suspicious ones need w·x + b ≥ c and the two legitimate ones
  // w·x + b < c (c = the z at which the score reaches the threshold); adding each pair gives the same left side,
  // both ≥ 2c and < 2c: a contradiction. So no setting gets all four right.
  const susp = ['bank-pin', 'supplier'].map(byId);
  const legit = ['newsletter', 'meeting'].map(byId);
  it('the certificate: the two pairs add up to the same inputs', () => {
    expect(susp.every((e) => e.actual === 'suspicious')).toBe(true);
    expect(legit.every((e) => e.actual === 'legitimate')).toBe(true);
    const add = (es: typeof susp) => [0, 1, 2, 3].map((i) => es.reduce((a, e) => a + e.x[i], 0));
    expect(add(susp)).toEqual(add(legit));
    expect(susp.length).toBe(legit.length);
  });
  it('no setting found by a wide search classifies all eight; the best found is 7 of 8', () => {
    let seed = 20261130;
    const rand = () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296) * 12 - 6;
    let best = 0;
    for (let k = 0; k < 200_000; k++) {
      const w = [rand(), rand(), rand(), rand()];
      const b = rand();
      const right = EMAILS.filter(
        (e) => isSuspicious(classify(byHand(e.x, w, b).score)) === isSuspicious(e.actual),
      ).length;
      best = Math.max(best, right);
    }
    expect(best).toBe(7);
  });
  it('the engine agrees: a setting that reaches 7 of 8, and the fixed setting at 6 of 8', () => {
    const right = (w: number[], b: number) =>
      EMAILS.filter((e) => classify(neuronTrace(e.x, w, b).score) === e.actual).length;
    expect(right([0.5, 0.5, 0, -0.5], -0.5)).toBe(7);
    expect(right(NEURON.w, NEURON.b)).toBe(6);
  });
});

describe('the 4–3–1 network (Component 3)', () => {
  it('every hidden neuron receives the same four inputs and computes its own output', () => {
    for (const e of EMAILS) {
      const t = networkTrace(e.x);
      expect(t.hidden).toHaveLength(3);
      t.hidden.forEach((h, j) => {
        expect(h.x).toEqual(e.x);
        const p = NETWORK.hidden[j];
        expect(h.w).toEqual([...p.w]);
        const m = byHand(e.x, p.w, p.b);
        h.contributions.forEach((c, i) => expect(c).toBeCloseTo(m.contributions[i], 12));
        expect(h.z).toBeCloseTo(m.z, 12);
        expect(h.score).toBeCloseTo(m.score, 12);
      });
    }
  });
  it('the output neuron consumes exactly the hidden outputs, and its computation is correct', () => {
    for (const e of EMAILS) {
      const t = networkTrace(e.x);
      expect(t.output.x).toEqual(t.hidden.map((h) => h.score));
      const m = byHand(t.output.x, NETWORK.output.w, NETWORK.output.b);
      t.output.contributions.forEach((c, i) => expect(c).toBeCloseTo(m.contributions[i], 12));
      expect(t.output.z).toBeCloseTo(m.z, 12);
      expect(t.output.score).toBeCloseTo(m.score, 12);
      // A separate run of the output neuron alone, on those hidden outputs, gives the same score.
      expect(neuronTrace(t.output.x, NETWORK.output.w, NETWORK.output.b).score).toBeCloseTo(
        t.output.score,
        12,
      );
    }
  });
  it('the prediction follows the threshold, and the network classifies all eight emails correctly', () => {
    for (const e of EMAILS) {
      const s = networkTrace(e.x).output.score;
      expect(classify(s)).toBe(s >= THRESHOLD ? 'suspicious' : 'legitimate');
      expect(classify(s), e.id).toBe(e.actual);
    }
  });
  it('the three hidden neurons respond differently to the main email', () => {
    const h = networkTrace(byId('main').x).hidden.map((n) => n.score);
    expect(h[0]).toBeCloseTo(0.952574, 6);
    expect(h[1]).toBeCloseTo(0.880797, 6);
    expect(h[2]).toBeCloseTo(0.119203, 6);
    expect(Math.max(...h) - Math.min(...h)).toBeGreaterThan(0.5);
  });
  it('is deterministic: the same inputs give identical results', () => {
    for (const e of EMAILS) expect(networkTrace(e.x)).toEqual(networkTrace(e.x));
    expect(neuronTrace(byId('main').x, NEURON.w, NEURON.b)).toEqual(
      neuronTrace(byId('main').x, NEURON.w, NEURON.b),
    );
  });
});
