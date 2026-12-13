/**
 * Training and testing feedback in the Build section agree exactly with the network's own classifications (ADR-140).
 * Every case trains a real network with the engine; the counts are recomputed here from the network's predictions
 * (probability ≥ 0.5 = group B), never taken from the code under test.
 */
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { Chart, type Probe } from '../../src/learn/final/Chart';
import {
  ESTIMATE_NOTE,
  MANUAL_NOTE,
  estimate,
  examplesSummary,
  testSetSummary,
} from '../../src/learn/final/copy';
import { afterTraining } from '../../src/learn/final/feedback';
import {
  Experiment,
  Stopper,
  ambiguous,
  defaultData,
  newExamples,
  type DataConfig,
  type LayerSpec,
  type Outcome,
} from '../../src/learn/final/net';

/** Trains until the session stops by itself, as the page does. */
function session(data: DataConfig, hidden: LayerSpec[], seed: number, lr = 0.03) {
  const e = new Experiment(data, hidden, seed, lr);
  const start = { wrong: e.status.wrong.length, loss: e.status.loss };
  const st = new Stopper();
  let outcome: Outcome | null;
  do outcome = st.next(e.update());
  while (!outcome);
  return { e, outcome, start };
}

/** Wrong points, counted here from the network's predictions. */
function count(e: Experiment) {
  const p = e.predictAt(e.pts.xs);
  const off = (i: number) => (p[i] >= 0.5 ? 1 : 0) !== e.pts.ys[i];
  return { train: e.pts.train.filter(off), test: e.pts.test.filter(off) };
}

/** The message the page shows when the session ends (the same evidence BuildNetwork passes). */
const message = (r: ReturnType<typeof session>) =>
  afterTraining({
    dataset: r.e.dataset,
    hidden: r.e.hidden,
    lr: r.e.lr,
    outcome: r.outcome!,
    wrong: r.e.status.wrong.length,
    total: r.e.pts.train.length,
    ambiguous: ambiguous(r.e.pts, r.e.status.wrong).length,
    continued: false,
    startWrong: r.start.wrong,
    startLoss: r.start.loss,
    loss: r.e.status.loss,
    history: r.e.history,
    inactive: 0,
  });

const exWrong = (e: Experiment, round: number) => {
  const ex = newExamples(e.data, round);
  const p = e.predictAt(ex.xs);
  return {
    ex,
    probes: ex.xs.map((xy, i) => ({ xy, p: p[i], y: ex.ys[i] }) as Probe),
    wrong: p.filter((v, i) => (v >= 0.5 ? 1 : 0) !== ex.ys[i]).length,
  };
};

describe('the training message matches the boundary exactly (ADR-140)', () => {
  it('all training points correct: a success message about the training points only', () => {
    const r = session(defaultData('moons'), [{ units: 3, act: 'tanh' }], 1);
    const c = count(r.e);
    expect(c.train).toHaveLength(0);
    const f = message(r);
    expect(f.tone).toBe('learned');
    expect(f.text).toContain(
      `Your network has learned to classify the training examples of the curved, interlocking shapes. All ${r.e.pts.train.length} training points are on the correct side of its boundary.`,
    );
    expect(f.text).not.toMatch(/test/i);
  });

  it('exactly one misclassified training point: never a success message, and the count is exact', () => {
    const r = session({ ...defaultData('xor'), noise: 'low' }, [{ units: 3, act: 'tanh' }], 1);
    const c = count(r.e);
    expect(c.train).toHaveLength(1);
    expect(r.e.status.wrong).toEqual(c.train);
    const f = message(r);
    expect(f.tone).not.toBe('learned');
    expect(f.text).not.toMatch(/has learned|every training point|All \d+ training points/i);
    expect(f.text).toMatch(/\b1 training point\b/);
    expect(f.text).not.toMatch(/test/i);
  });

  it('several misclassified training points: the exact count, never a success message', () => {
    const r = session(defaultData('xor'), [], 1); // no hidden layer: a straight line cannot separate XOR
    const c = count(r.e);
    expect(c.train.length).toBeGreaterThan(1);
    expect(r.e.status.wrong).toEqual(c.train);
    const f = message(r);
    expect(f.tone).not.toBe('learned');
    expect(f.text).toContain(`${c.train.length} training points`);
  });

  it('the held-out test set is reported separately, from the network’s own predictions', () => {
    for (const r of [
      session(defaultData('moons'), [{ units: 3, act: 'tanh' }], 1),
      session({ ...defaultData('xor'), noise: 'low' }, [{ units: 3, act: 'tanh' }], 1),
    ]) {
      const c = count(r.e);
      expect(r.e.status.testWrong).toEqual(c.test);
      const t = r.e.pts.test.length;
      const s = testSetSummary('The network', c.test.length, t);
      expect(s).toMatch(
        new RegExp(`^The network classified ${t - c.test.length} of the ${t} test points correctly\\.`),
      );
    }
    // moons: every training point right, yet one test point wrong — said only in the test-set result.
    const m = session(defaultData('moons'), [{ units: 3, act: 'tanh' }], 1);
    expect(count(m.e).test).toHaveLength(1);
    expect(testSetSummary('The network', 1, 30)).toBe(
      'The network classified 29 of the 30 test points correctly. One was classified incorrectly (dashed rings).',
    );
    expect(testSetSummary('The network', 0, 30)).toBe(
      'The network classified 30 of the 30 test points correctly. None was classified incorrectly.',
    );
  });

  it('the chart rings wrong training points solid and wrong test points dashed, matching the counts', () => {
    for (const r of [
      session({ ...defaultData('xor'), noise: 'low' }, [{ units: 3, act: 'tanh' }], 1),
      session(defaultData('moons'), [{ units: 3, act: 'tanh' }], 1),
    ]) {
      const c = count(r.e);
      const { probes, wrong } = exWrong(r.e, 3);
      const html = renderToStaticMarkup(
        createElement(Chart, {
          pts: r.e.pts,
          grid: r.e.grid(24),
          wrong: r.e.status.wrong,
          testWrong: r.e.status.testWrong,
          examples: probes,
          tests: [{ xy: [0, 0], p: 0.9 }],
          label: 'chart',
        }),
      );
      expect(html.match(/class="fx-miss"/g)?.length ?? 0).toBe(c.train.length);
      expect(html.match(/class="fx-miss fx-miss-held"/g)?.length ?? 0).toBe(c.test.length + wrong);
      expect(html).toContain(`data-wrong="${c.train.length}"`);
      expect(html).toContain(`data-test-wrong="${c.test.length}"`);
    }
  });
});

describe('generated examples are new, evaluated by the current model, and reported exactly (ADR-140)', () => {
  const r = session(defaultData('moons'), [{ units: 3, act: 'tanh' }], 1);

  it('all generated examples correct', () => {
    const { wrong } = exWrong(r.e, 0);
    expect(wrong).toBe(0);
    expect(examplesSummary('The network', wrong, 40)).toBe(
      'The network classified 40 of the 40 new examples correctly. None was classified incorrectly.',
    );
  });

  it('generating examples never changes the training message', () => {
    const before = message(r);
    for (const k of [0, 3, 4]) exWrong(r.e, k);
    expect(message(r)).toEqual(before);
  });

  it('all training points right, one generated example wrong', () => {
    expect(count(r.e).train).toHaveLength(0);
    const { wrong } = exWrong(r.e, 4);
    expect(wrong).toBe(1);
    expect(examplesSummary('The network', 1, 40)).toBe(
      'The network classified 39 of the 40 new examples correctly. One was classified incorrectly (dashed rings).',
    );
  });

  it('several generated examples wrong', () => {
    const { wrong } = exWrong(r.e, 3);
    expect(wrong).toBe(2);
    expect(examplesSummary('The network', wrong, 40)).toBe(
      'The network classified 38 of the 40 new examples correctly. Two were classified incorrectly (dashed rings).',
    );
  });

  it('each round is a genuinely new set, and a later round can give a different result', () => {
    const rounds = [0, 1, 2, 3, 4].map((k) => exWrong(r.e, k));
    for (let a = 0; a < rounds.length; a++)
      for (let b = a + 1; b < rounds.length; b++) expect(rounds[a].ex.xs).not.toEqual(rounds[b].ex.xs);
    expect(new Set(rounds.map((x) => x.wrong)).size).toBeGreaterThan(1);
    expect(examplesSummary('The network', 0, 40)).toMatch(/40 of the 40 .* None was classified incorrectly/);
    // The same round always gives the same points (re-rendering never changes the result).
    expect(newExamples(r.e.data, 3)).toEqual(newExamples(r.e.data, 3));
  });

  it('an earlier epoch’s network is evaluated on the same examples with its own predictions', () => {
    const early = r.e.at(5);
    const ex = newExamples(r.e.data, 3);
    const p = early.predictAt(ex.xs);
    const w = p.filter((v, i) => (v >= 0.5 ? 1 : 0) !== ex.ys[i]).length;
    expect(w).toBeGreaterThan(2); // barely trained: worse than the final network's 2
  });
});

describe('points the learner places have no true group (ADR-140)', () => {
  it('a predicted group and the network’s probability, never right or wrong', () => {
    expect(estimate(0.991)).toBe('Group B — estimated probability 99%');
    expect(estimate(0.03)).toBe('Group A — estimated probability 97%');
    expect(ESTIMATE_NOTE).toMatch(/not its accuracy/);
    expect(MANUAL_NOTE).toMatch(/never marked right or wrong/);
    const e = new Experiment(defaultData('xor'), [{ units: 3, act: 'tanh' }], 2);
    const html = renderToStaticMarkup(
      createElement(Chart, {
        pts: e.pts,
        grid: e.grid(16),
        wrong: [],
        testWrong: [],
        tests: [
          { xy: [0.5, 0.5], p: 0.2 },
          { xy: [-0.5, 0.5], p: 0.8 },
        ],
        label: 'chart',
      }),
    );
    const own = html.slice(html.indexOf('data-value="fx-test-points"'));
    expect(own).not.toContain('fx-miss');
    expect(own).not.toContain('data-wrong');
    expect(own).toContain('A · 80%');
    expect(own).toContain('B · 80%');
  });
});
