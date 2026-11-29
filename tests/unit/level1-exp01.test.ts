/**
 * Level 1, Experiment 01 refined (ADR-105): the written calculation is the engine's numbers formatted, never a
 * second computation; the brief's example lines appear at the defaults; Step and Sigmoid only; the guided
 * exploration's data (three hints each, reflections, no activity depending on ReLU).
 */
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { EXP01_DEFAULTS, level1ById } from '../../src/experiments/level1';
import { stepRule } from '../../src/learn/engine/probe';
import { fmt } from '../../src/learn/format';
import { Experiment01, neuronProbe, neuronValues } from '../../src/learn/level1/Experiment01';
import { activateLines, combineLines, digitsFor, showA } from '../../src/learn/level1/exp01/calc';

type S = Parameters<typeof neuronProbe>[0];
const at = (s: Partial<S>) => {
  const full: S = {
    x: [...EXP01_DEFAULTS.x],
    w: [...EXP01_DEFAULTS.w],
    b: EXP01_DEFAULTS.b,
    activation: 'sigmoid',
    ...s,
  };
  return neuronValues(full, neuronProbe(full));
};
const plain = (h: string) =>
  h
    .replace(/<sup>/g, '^')
    .replace(/<[^>]+>/g, '')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&#x27;/g, "'")
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ');
const nodeText = (n: unknown) => plain(renderToStaticMarkup(createElement('p', null, n as never)));

describe('the written calculation is the engine’s numbers', () => {
  it('at the defaults, the brief’s example lines exactly', () => {
    const v = at({});
    expect(combineLines(v)).toEqual([
      'z = (x₁ × w₁) + (x₂ × w₂) + b',
      'z = (1.00 × 0.80) + (0.50 × −0.40) + 0.10',
      'z = 0.80 − 0.20 + 0.10',
      'z = 0.70',
    ]);
    const [sub, res] = activateLines(v);
    expect(nodeText(sub.line)).toBe('a = 1 / (1 + e^−(0.70))');
    expect(nodeText(res.line)).toBe('a ≈ 0.668');
  });

  it('every number shown is the engine’s: products, z and a (Sigmoid = 1 / (1 + e^−z) to 1e-15)', () => {
    for (const s of [
      { x: [3.7, -2.1], w: [-4.9, 0.3], b: 2.6 },
      { x: [-5, 5], w: [5, 5], b: -5 },
      { x: [0.1, 0.2], w: [0.3, -0.1], b: 0 },
    ]) {
      const v = at(s);
      expect(v.contributions[0]).toBeCloseTo(s.x[0] * s.w[0], 12);
      expect(v.contributions[1]).toBeCloseTo(s.x[1] * s.w[1], 12);
      expect(v.z).toBeCloseTo(v.contributions[0] + v.contributions[1] + s.b, 12);
      expect(Math.abs(v.a - 1 / (1 + Math.exp(-v.z)))).toBeLessThan(1e-15);
      const lines = combineLines(v);
      expect(lines[2]).toContain(fmt(Math.abs(v.contributions[1]), digitsFor([...s.x, ...s.w, s.b])));
      expect(lines[3]).toBe(`z = ${fmt(v.z, 2)}`);
    }
  });

  it('Step: the threshold comparison on the engine’s z, and a whole-number output', () => {
    for (const b of [-0.1, 0, 0.1]) {
      const v = at({ x: [0, 0], b, activation: 'step' });
      expect(v.a).toBe(stepRule(v.z));
      const [q, res] = activateLines(v);
      expect(nodeText(q.line)).toBe(`Is z ≥ 0? z = ${fmt(b, 2)}`);
      expect(nodeText(res.line)).toBe(`a = ${b >= 0 ? 1 : 0}`);
      expect(res.why).toContain(b >= 0 ? 'at least 0, so Step outputs 1' : 'below 0, so Step outputs 0');
      expect(showA(v.a, 'step').text).toBe(String(v.a));
    }
  });

  it('a typed value with more decimals is shown exactly; a tiny Sigmoid output reads 0.000, never e-notation', () => {
    expect(digitsFor([1, 0.8, -0.4])).toBe(2);
    expect(digitsFor([1.234, 0.8])).toBe(4);
    const v = at({ x: [1.234, 0.5] });
    expect(combineLines(v)[1]).toContain('1.2340 × 0.8000');
    const tiny = at({ x: [-4.5, 4.5], w: [4.5, -4.5], b: -5 });
    expect(tiny.z).toBe(-45.5);
    expect(showA(tiny.a)).toEqual({ text: '0.000', tiny: true });
    expect(plain(activateLines(tiny)[1].why)).toContain('never exactly 0');
  });
});

describe('the page at the defaults', () => {
  const html = renderToStaticMarkup(createElement(Experiment01));
  const text = plain(html);

  it('introduction, objectives and the two stages, in the brief’s words', () => {
    for (const t of [
      'How does a neuron work?',
      'A neuron receives numbers called inputs. Each input is multiplied by a weight, which determines how much it contributes to the calculation.',
      'Stage 1 · Combine',
      'Stage 2 · Activate',
      'a = f(z)',
      'What you will learn',
      'How activation functions such as Step and Sigmoid transform the calculated value into an output.',
      'By the end, you should understand',
      'Why a neuron uses a bias and how it affects the calculation.',
      'Weighted input = Input × Weight',
      '1.00 × 0.25 = 0.25',
      'z = (x₁ × w₁) + (x₂ × w₂)',
      'Without an activation function, a neuron simply produces the weighted sum of its inputs.',
    ])
      expect(text, t).toContain(t);
  });

  it('diagram, stage results and graph show the same engine values', () => {
    const v = at({});
    expect(text).toContain(`z = ${fmt(v.z)}`);
    expect(html).toMatch(new RegExp(`data-value="z"[^>]*>${fmt(v.z)}<`));
    expect(html).toMatch(new RegExp(`data-value="a"[^>]*>${fmt(v.a, 3)}<`));
    expect(text).toContain(`z = ${fmt(v.z)}, a = ${fmt(v.a, 3)}`);
    expect(text).toContain('Live engine calculation');
  });

  it('only Step and Sigmoid are offered, and no summation notation is used', () => {
    expect(html).toContain('data-control="activation:step"');
    expect(html).toContain('data-control="activation:sigmoid"');
    expect(html).not.toContain('data-control="activation:relu"');
    expect(html).not.toContain('data-control="activation:tanh"');
    expect(text).not.toMatch(/Σ\s*w|\\sum|wᵢ|xᵢ/);
  });

  it('every slider spans −5 to 5 in steps of 0.1', () => {
    const ranges = [...html.matchAll(/<input[^>]*type="range"[^>]*>/g)].map((m) => m[0]);
    expect(ranges).toHaveLength(7);
    for (const r of ranges) {
      expect(r).toContain('min="-5"');
      expect(r).toContain('max="5"');
      expect(r).toContain('step="0.1"');
    }
  });
});

describe('guided exploration', () => {
  const exp = level1ById('01')!;
  it('five activities, each with three hints, a start signal, a completion signal and a reflection', () => {
    expect(exp.challenges.map((c) => c.id)).toEqual(['raise', 'zero', 'flip', 'bias', 'compare']);
    for (const c of exp.challenges) {
      expect(c.hints).toHaveLength(3);
      expect(c.startedOn).toBeTruthy();
      expect(c.doneOn).toBeTruthy();
      expect(c.doneOn).not.toBe(c.startedOn);
      expect(c.reflection).toMatch(/\?$/);
    }
  });
  it('no activity, tour step or question depends on a control that is no longer offered', () => {
    const all = JSON.stringify([exp.challenges, exp.tour, exp.questions]);
    expect(all).not.toMatch(/relu|tanh/i);
    expect(exp.challenges[4].title).toBe('Step against Sigmoid');
  });
});
