/**
 * Stage 2, Section 4 (ADR-127): the backward pass as a sequence of chain-rule equations. Every step's equation,
 * evaluated from its own factors, equals the engine's gradient; earlier gradients reused as factors carry the
 * engine's value; and the ten weight gradients come layer by layer, from the output back.
 */
import { describe, expect, it } from 'vitest';
import { allWeights, backChains } from '../../src/learn/learning/chain';
import { HOUSES, START_NETS } from '../../src/learn/learning/experiment';
import { traceHouse } from '../../src/learn/learning/gradients';

const net = START_NETS.n2221;

describe('backChains: the 2–2–2–1 backward pass', () => {
  it('runs loss → G → H → weights in four stages, ending with all ten weights', () => {
    const steps = backChains('n2221', net, traceHouse(net, HOUSES[0]));
    expect(steps.map((s) => s.id).slice(0, 9)).toEqual([
      'dyhat',
      'da-G1',
      'dz-G1',
      'da-G2',
      'dz-G2',
      'da-H1',
      'dz-H1',
      'da-H2',
      'dz-H2',
    ]);
    expect(steps.map((s) => s.stage)).toEqual([1, 2, 2, 2, 2, 3, 3, 3, 3, ...Array(10).fill(4)]);
    const w = steps.filter((s) => s.stage === 4);
    expect(w.map((s) => s.id).sort()).toEqual(
      allWeights('n2221')
        .map(([f, to]) => `w-${f}-${to}`)
        .sort(),
    );
    // Layer by layer: input → H weights first in the list order is fine, but groups never decrease.
    const g = w.map((s) => s.group!);
    expect([...g].sort((a, b) => a - b)).toEqual(g);
  });

  it('each equation evaluates to the engine’s gradient, for every house', () => {
    for (const h of HOUSES) {
      const t = traceHouse(net, h);
      const steps = backChains('n2221', net, t);
      for (const s of steps) {
        const sum = s.chain.rows.reduce((a, r) => a + r.terms.reduce((p, x) => p * x.value, 1), 0);
        expect(s.chain.total).toBeCloseTo(sum, 10);
        expect(s.chain.total).toBeCloseTo(s.engine, 9);
      }
      const byId = new Map(steps.map((s) => [s.id, s]));
      expect(byId.get('dyhat')!.engine).toBe(t.dyhat);
      // ∂L/∂a_H is a sum over the two G neurons.
      expect(byId.get('da-H1')!.chain.rows).toHaveLength(2);
      expect(byId.get('da-H2')!.chain.rows).toHaveLength(2);
    }
  });

  it('a gradient reused as a factor is the one calculated in an earlier step', () => {
    for (const h of HOUSES) {
      const steps = backChains('n2221', net, traceHouse(net, h));
      const seen = new Map<string, number>();
      for (const s of steps) {
        for (const r of s.chain.rows)
          for (const x of r.terms)
            if (x.kind === 'grad') {
              expect(seen.has(x.from!)).toBe(true);
              expect(x.value).toBe(seen.get(x.from!));
            }
        seen.set(s.id, s.chain.total);
      }
    }
  });
});
