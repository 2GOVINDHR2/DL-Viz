/**
 * Level 1, Experiment 03, Stage 4 (ADR-111): the "what changed?" notes and the written calculation of the followed
 * point, checked against the engine's own rows, never against hand-typed expectations of the network.
 */
import { describe, expect, it } from 'vitest';
import { perceptronRows } from '../../src/learn/level1/Experiment02';
import {
  equivalentLayer,
  EXP03_POINTS,
  layerPoints,
  pointCalc,
  PRESETS,
  xorNetRun,
  type XorNetSetting,
} from '../../src/learn/level1/Experiment03';
import { flipNote, followNote, moveNote, pt, pt2, xorChangeNote } from '../../src/learn/level1/exp03/notes';

const num = (t: string): number => Number(t.replace(/−/g, '-').replace(/[()]/g, ''));
const SHEAR = PRESETS.shear;

describe('Part 1: the move note compares two engine runs', () => {
  const before = layerPoints(SHEAR.W, SHEAR.b);
  it('a bias change is a shift: every point moved the same amount, in the right direction', () => {
    const after = layerPoints(SHEAR.W, [0.3, 0]);
    const note = moveNote(before, after, 4);
    expect(note).toContain('Every point moved by the same amount, 0.30 to the right');
    expect(note).toContain(
      `moved from ${pt2([before[4].x, before[4].y])} to ${pt2([after[4].x, after[4].y])}`,
    );
    const down = moveNote(before, layerPoints(SHEAR.W, [0, -0.5]), 0);
    expect(down).toContain('0.50 down');
    expect(down).not.toContain('right');
  });
  it('a weight in the x′ row moves points only sideways, by amounts read from the engine', () => {
    const W = [1, 0, 0.5, 1]; // x₂ → x′ from 0.8 to 0.5
    const after = layerPoints(W, SHEAR.b);
    const d = after.map((p, i) => Math.abs(p.x - before[i].x));
    const note = moveNote(before, after, 4);
    expect(note).toContain('Every point moved only sideways');
    expect(note).toContain(`between ${Math.min(...d).toFixed(2)} and ${Math.max(...d).toFixed(2)}`);
    for (let i = 0; i < 8; i++) expect(Math.abs(after[i].y - before[i].y)).toBeLessThan(1e-9);
  });
  it('a weight in the y′ row moves points only up or down; a new preset moves them both ways', () => {
    expect(moveNote(before, layerPoints([1, 0.4, 0.8, 1], SHEAR.b), 4)).toContain(
      'Every point moved only up or down',
    );
    expect(moveNote(before, layerPoints(PRESETS.rotate.W, PRESETS.rotate.b), 4)).toContain(
      'both sideways and up or down',
    );
  });
  it('no change: no point moved; the highlighted point is named where it stayed', () => {
    expect(moveNote(before, before, 4)).toBe('No point moved.');
    const after = layerPoints(SHEAR.W, [0, 0.4]);
    // A point on x₂ = 0 would not move sideways; the note uses the engine's positions for the chosen point.
    expect(moveNote(before, after, 2)).toContain(pt2([after[2].x, after[2].y]));
  });
});

describe('Part 1: the followed point’s calculation adds up and matches the engine', () => {
  for (const [name, p] of Object.entries(PRESETS))
    for (const i of [0, 4, 7]) {
      it(`${name}, point ${i + 1}`, () => {
        const x = [EXP03_POINTS[i].x, EXP03_POINTS[i].y];
        const lines = pointCalc(p.W, p.b, x);
        const engine = layerPoints(p.W, p.b)[i];
        lines.forEach((l, j) => {
          expect(l).not.toMatch(/e[-+]?\d/);
          const sides = l.split(/ = | ≈ /);
          const terms = sides[2].replace(/\+ \(/g, '+ ').replace(/\)/g, '').split(' + ').map(num);
          const result = num(sides[3]);
          const d = (sides[3].split('.')[1] ?? '').length;
          expect(terms.reduce((a, b) => a + b, 0)).toBeCloseTo(result, d);
          expect(result).toBeCloseTo(j === 0 ? engine.x : engine.y, d);
        });
      });
    }
});

describe('Part 2: the follow note traces the engine’s positions through both layers', () => {
  it('names the point at every stage, and how its end point changed with a new Layer 2', () => {
    const a = equivalentLayer('rotate', 'stretch');
    const b = equivalentLayer('rotate', 'flip');
    const path = (r: typeof a) => [EXP03_POINTS[4], r.t.at('L1').pts[4], r.t.at('L2').pts[4]];
    const note = followNote(path(b), path(a));
    expect(note).toContain(`→ Layer 1 → ${pt2([path(b)[1].x, path(b)[1].y])}`);
    expect(note).toContain(
      `now ends at ${pt2([path(b)[2].x, path(b)[2].y])} instead of ${pt2([path(a)[2].x, path(a)[2].y])}`,
    );
    expect(followNote(path(a), path(a))).toContain('Its final position did not change.');
    expect(followNote(path(a), null)).not.toContain('instead');
  });
});

describe('Part 3: the flip note names exactly the points that changed side', () => {
  const at = (w: number[], b: number) => perceptronRows({ gate: 'XOR', w, b }).rows;
  it('from the default line to a lower bias', () => {
    const before = at([1, 1], -0.5);
    const after = at([1, 1], -1.5);
    const note = flipNote(before, after);
    const flipped = after.filter((r, i) => r.output !== before[i].output);
    expect(flipped.length).toBeGreaterThan(0);
    for (const r of flipped) expect(note).toContain(`${pt(r.x)} is now on the output-${r.output} side`);
    for (const r of after.filter((r, i) => r.output === before[i].output))
      expect(note).not.toContain(pt(r.x));
    const score = (rows: typeof after) => rows.filter((r) => r.output === r.target).length;
    expect(note).toContain(`Score: ${score(before)} → ${score(after)} of 4.`);
  });
  it('a small move that changes no output says so', () => {
    const before = at([1, 1], -0.5);
    expect(flipNote(before, at([1, 1], -0.6))).toContain('No point changed side');
  });
});

describe('Part 4: the change note follows the engine’s hidden values and outputs', () => {
  const run = (s: XorNetSetting) => xorNetRun(s).rows;
  it('a hidden bias under no activation moves every point along hidden 1', () => {
    const before = run({ activation: 'linear', hiddenBias: [0, -1] });
    const after = run({ activation: 'linear', hiddenBias: [0.3, -1] });
    const note = xorChangeNote(before, after, 'b0', 'linear');
    expect(note.startsWith('Hidden bias 1 changed.')).toBe(true);
    after.forEach((r, i) =>
      expect(note).toContain(`${pt(r.x)} moved from ${pt(before[i].hidden)} to ${pt(r.hidden)}`),
    );
  });
  it('under ReLU a bias whose values all stay below 0 moves nothing, and the note explains why', () => {
    const before = run({ activation: 'relu', hiddenBias: [0, -2] });
    const after = run({ activation: 'relu', hiddenBias: [0, -2.5] });
    expect(after.map((r) => r.hidden)).toEqual(before.map((r) => r.hidden));
    expect(xorChangeNote(before, after, 'b1', 'relu')).toContain(
      'under ReLU, this neuron’s values below 0 all stay at 0',
    );
  });
  it('switching on ReLU at the default biases: (0, 0) moves, outputs and score follow the engine', () => {
    const before = run({ activation: 'linear', hiddenBias: [0, -1] });
    const after = run({ activation: 'relu', hiddenBias: [0, -1] });
    const note = xorChangeNote(before, after, 'act', 'relu');
    expect(note).toContain('(0, 0) moved from (0, −1) to (0, 0)');
    expect(note).not.toContain('(1, 1) moved');
    const score = (rows: typeof after) => rows.filter((r) => r.output === r.target).length;
    expect(note).toContain(`Score: ${score(before)} → ${score(after)} of 4.`);
    for (const r of after.filter((r, i) => r.output !== before[i].output))
      expect(note).toContain(`${pt(r.x)} now gets output ${r.output}`);
  });
});
