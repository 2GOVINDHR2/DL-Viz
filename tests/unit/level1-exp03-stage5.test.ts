/**
 * Level 1, Experiment 03, Stage 5 (ADR-112): the Part 4 walk-through's three texts are derived from two engine runs
 * (no activation, ReLU) at the learner's hidden biases, and during the walk the hidden-space frame fits both.
 */
import { describe, expect, it } from 'vitest';
import { EXP03_XOR_NET } from '../../src/experiments/level1';
import { PRESETS, walkSteps, xorNetRun } from '../../src/learn/level1/Experiment03';
import { pt } from '../../src/learn/level1/exp03/notes';

const run = (activation: 'linear' | 'relu', hiddenBias: number[]) =>
  xorNetRun({ activation, hiddenBias }).rows;
const score = (rows: ReturnType<typeof run>) => rows.filter((r) => r.output === r.target).length;
const same = (a: number[], b: number[]) => a.every((v, i) => Math.abs(v - b[i]) < 1e-12);

describe('the walk-through at the default biases', () => {
  const b = [...EXP03_XOR_NET.hidden.b];
  const [s1, s2, s3] = walkSteps(b);
  it('step 1 places every example where the engine puts it, with the engine’s score', () => {
    for (const r of run('linear', b)) expect(s1.text).toContain(`${pt(r.x)} → ${pt(r.hidden)}`);
    expect(s1.text).toContain('with the two 1s between the two 0s');
    expect(s1.text).toContain(`gets ${score(run('linear', b))} of 4 right`);
  });
  it('step 2 names exactly the point ReLU moves: (0, 0), from (0, −1) to (0, 0)', () => {
    expect(s2.text).toContain('(0, 0) moves from (0, −1) to (0, 0); the other three stay where they were.');
    expect(s2.text).toContain('the positions in between are drawn only to show the movement');
  });
  it('step 3 puts each example on the side the engine’s output says: 4 of 4', () => {
    expect(s3.text).toContain('(0, 1) and (1, 0) on the output-1 (shaded) side');
    expect(s3.text).toContain('(0, 0) and (1, 1) on the output-0 side: 4 of 4 correct.');
    expect(s3.text).toContain('That is XOR');
  });
});

describe('the walk-through at other biases says what actually happens', () => {
  it('no negative hidden value: nothing moves, and step 2 says so', () => {
    const [, s2] = walkSteps([0.5, 0.5]);
    expect(s2.text).toBe(
      'ReLU turns every negative hidden value into 0 and leaves the others as they are. With these biases no hidden value is negative, so no point moves.',
    );
  });
  const settings: number[][] = [];
  for (const b0 of [-1.5, -0.5, 0, 0.7]) for (const b1 of [-2, -1, -0.3, 0.4]) settings.push([b0, b1]);
  for (const b of settings)
    it(`biases ${b.join(' / ')}: moves, sides and score match the engine`, () => {
      const [, s2, s3] = walkSteps(b);
      const lin = run('linear', b);
      const relu = run('relu', b);
      relu.forEach((r, i) => {
        const moved = !same(r.hidden, lin[i].hidden);
        expect(s2.text.includes(`${pt(r.x)} moves from ${pt(lin[i].hidden)} to ${pt(r.hidden)}`)).toBe(moved);
      });
      expect(s3.text).toContain(`${score(relu)} of 4 correct.`);
      const wrong = relu.filter((r) => r.output !== r.target);
      if (wrong.length) {
        expect(s3.text).toContain('on the wrong side');
        for (const r of wrong) expect(s3.text).toContain(pt(r.x));
      } else expect(s3.text).toContain('That is XOR');
    });
});

describe('during the walk, one frame fits both activations', () => {
  it('the hidden-space frame holds the no-activation and the ReLU points', () => {
    const b = [...EXP03_XOR_NET.hidden.b];
    const lin = run('linear', b).map((r) => r.hidden);
    const r = xorNetRun({ activation: 'relu', hiddenBias: b }, lin);
    const [x0, x1, y0, y1] = r.hiddenGrid.bounds;
    for (const p of [...lin, ...r.rows.map((q) => q.hidden)]) {
      expect(p[0]).toBeGreaterThan(x0);
      expect(p[0]).toBeLessThan(x1);
      expect(p[1]).toBeGreaterThan(y0);
      expect(p[1]).toBeLessThan(y1);
    }
    // Outside the walk the frame is Stage 2's (it is not widened for points that are not shown).
    expect(xorNetRun({ activation: 'relu', hiddenBias: b }).hiddenGrid.bounds[2]).toBeGreaterThan(y0);
  });
});

describe('the one affine sentence', () => {
  it('appears with the Shift preset, which is the preset whose biases are not 0', () => {
    expect(PRESETS.shift.text).toContain('affine transformation');
    for (const [k, p] of Object.entries(PRESETS))
      if (k !== 'shift') {
        expect(p.text).not.toContain('affine');
        expect(p.b.every((v) => v === 0)).toBe(true);
      }
  });
});
