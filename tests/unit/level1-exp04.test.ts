/**
 * Level 1, Experiment 04 redesign (ADR-108), against the engine:
 *  - the recommended settings learn XOR (4 of 4) for seeds 1–10, and the default run's numbers;
 *  - updates per epoch = 4 ÷ batch size, and the order is shuffled each epoch;
 *  - the record holds forward and backward passes and updates; training uses cross-entropy;
 *  - one real step: loss = −ln p, every Δ = −η·g, after = before + Δ, and the prediction moves towards the target;
 *  - one neuron's calculation adds up; parameter counts match the engine for every architecture offered;
 *  - full-batch steps: 0.1 barely moves, 1 improves, 10 overshoots;
 *  - the final predictions' mean cross-entropy equals the recorded final loss;
 *  - the linked network highlights the right part, and every recorded kind has an explanation.
 */
import { describe, expect, it } from 'vitest';
import { resolveDataset } from '../../src/core/engine/host';
import { buildModel } from '../../src/core/layers/model';
import { storeSource } from '../../src/core/npm/source';
import { epochSummaries } from '../../src/core/npm/state';
import { TraceStore } from '../../src/core/npm/store';
import { EXP04_DEFAULTS, EXP04_LIMITS, level1ById } from '../../src/experiments/level1';
import { experimentById } from '../../src/experiments/registry';
import { configFor, RECOMMENDED } from '../../src/learn/level1/exp04/build';
import {
  batchSteps,
  initialParams,
  neuronCalc,
  oneStep,
  predictionsWith,
} from '../../src/learn/level1/exp04/engineSteps';
import { highlightFor } from '../../src/learn/level1/exp04/inspect';
import { lossesOf } from '../../src/learn/level1/exp04/learn';
import { paramCount, toConfig } from '../../src/learn/level1/exp04/parts';
import { explainStep } from '../../src/learn/level1/exp04/traceWording';

const DS = resolveDataset(experimentById('xor-mlp').dataset);
const generate = (over: Partial<typeof EXP04_DEFAULTS> = {}) => {
  const { store } = TraceStore.generate({ ...EXP04_DEFAULTS, ...over }, DS, { embedDatasetLimit: 0 });
  const src = storeSource(store);
  return { src, all: src.range(0, src.length), epochs: epochSummaries(src) };
};

describe('the recommended training run', () => {
  it('is the default: 2 → 4 → 1 tanh, sigmoid output, cross-entropy, learning rate 1, batch 2, 150 epochs', () => {
    expect(EXP04_DEFAULTS.loss).toBe('bce');
    expect(EXP04_DEFAULTS.optimizer).toEqual({ type: 'sgd', lr: 1 });
    expect([EXP04_DEFAULTS.batchSize, EXP04_DEFAULTS.epochs, EXP04_DEFAULTS.seed]).toEqual([2, 150, 3]);
    expect(configFor(RECOMMENDED, { lr: 1, batchSize: 2, epochs: 150 })).toEqual(EXP04_DEFAULTS);
  });
  it('learns XOR: loss 0.680 → below 0.01 and 4 of 4, and so do seeds 1–10', () => {
    const { epochs } = generate();
    expect(epochs[0].evalLoss).toBeCloseTo(0.68, 2);
    expect(epochs.at(-1)!.evalLoss).toBeLessThan(0.01);
    expect(epochs.at(-1)!.evalAccuracy).toBe(1);
    for (let seed = 1; seed <= 10; seed++)
      expect(generate({ seed }).epochs.at(-1)!.evalAccuracy, `seed ${seed}`).toBe(1);
  });
  it('learning rate 10 saturates (two confident wrong answers: loss = −ln(10⁻⁷), 2 of 4)', () => {
    const last = generate({ optimizer: { type: 'sgd', lr: 10 } }).epochs.at(-1)!;
    expect(last.evalAccuracy).toBe(0.5);
    expect(last.evalLoss).toBeCloseTo(-Math.log(1e-7) / 2, 3);
  });
});

describe('epochs, batches and the record', () => {
  for (const B of EXP04_LIMITS.batchSizes)
    it(`batch size ${B}: ${4 / B} updates per epoch, each updating every parameter`, () => {
      const { all } = generate({ batchSize: B, epochs: 3 });
      for (let e = 0; e < 3; e++) {
        const ins = all.filter((i) => i.path.epoch === e);
        expect(ins.filter((i) => i.kind === 'BATCH_BEGIN')).toHaveLength(4 / B);
        expect(ins.filter((i) => i.kind === 'APPLY_UPDATE')).toHaveLength((4 / B) * 4);
      }
    });
  it('the examples are shuffled each epoch; the record holds forward, loss, backward and update steps', () => {
    const { all } = generate({ epochs: 5 });
    const orders = all
      .filter((i) => i.kind === 'EPOCH_BEGIN')
      .map((i) => Array.from(i.results.order.data).join());
    expect(new Set(orders).size).toBeGreaterThan(1);
    const kinds = new Set(all.map((i) => i.kind));
    for (const k of [
      'MATMUL',
      'ADD_BIAS',
      'ACTIVATE',
      'COMPUTE_LOSS',
      'GRAD_ACTIVATE',
      'GRAD_MATMUL_W',
      'GRAD_BIAS',
      'GRAD_MATMUL_X',
      'COMPUTE_UPDATE',
      'APPLY_UPDATE',
    ])
      expect(kinds.has(k), k).toBe(true);
    expect(all.find((i) => i.kind === 'COMPUTE_LOSS')!.meta.loss).toBe('bce');
  });
});

describe('Part 2: one real training step', () => {
  const start = initialParams(EXP04_DEFAULTS);
  it('the starting prediction for (0, 1), its cross-entropy, and the update rule on every parameter', () => {
    for (const lr of [0.1, 1, 10]) {
      const s = oneStep(EXP04_DEFAULTS, start, [0, 1], 1, lr);
      expect(s.prediction).toBeCloseTo(0.63, 2);
      expect(s.loss).toBeCloseTo(-Math.log(s.prediction), 12);
      for (const p of s.params)
        p.delta.forEach((d, i) => {
          expect(d).toBeCloseTo(-lr * p.grad[i], 12);
          expect(p.after[i]).toBeCloseTo(p.before[i] + d, 12);
        });
      expect(s.predictionAfter).toBeGreaterThan(s.prediction);
      expect(s.lossAfter).toBeLessThan(s.loss);
    }
  });
  it('one neuron: products add up, with the bias, to z, and tanh(z) is its output', () => {
    const n = neuronCalc(EXP04_DEFAULTS, start, [0, 1], 0);
    n.products.forEach((p, i) => expect(p).toBeCloseTo(n.x[i] * n.weights[i], 12));
    expect(n.z).toBeCloseTo(n.products[0] + n.products[1] + n.bias, 12);
    expect(n.a).toBeCloseTo(Math.tanh(n.z), 12);
  });
  it('squared error and cross-entropy are different numbers from the engine', () => {
    const l = lossesOf(0.6, 1);
    expect(l.squared).toBeCloseTo(0.16, 12);
    expect(l.crossEntropy).toBeCloseTo(-Math.log(0.6), 9);
  });
  it('full-batch steps: 0.1 barely moves, 1 improves, 10 overshoots; each first step is the learning rate × the same gradient', () => {
    const [small, mid, big] = [0.1, 1, 10].map((lr) => batchSteps(EXP04_DEFAULTS, start, lr));
    expect(small.before - small.afterMany).toBeLessThan(0.05);
    expect(mid.afterMany).toBeLessThan(mid.before - 0.05);
    expect(big.afterMany).toBeGreaterThan(big.before);
    expect(mid.firstStep['L2.W'][0]).toBeCloseTo(10 * small.firstStep['L2.W'][0], 12);
    expect(big.firstStep['L2.W'][0]).toBeCloseTo(10 * mid.firstStep['L2.W'][0], 12);
  });
});

describe('Part 1: parameters', () => {
  it('the count shown (neurons × (inputs + 1) per layer) equals the engine’s, for every architecture offered', () => {
    for (const layers of EXP04_LIMITS.hiddenLayers)
      for (const units of EXP04_LIMITS.units) {
        const hidden = Array.from({ length: layers }, () => units);
        const m = buildModel(
          toConfig(EXP04_DEFAULTS, { hidden, activation: 'tanh' }, { lr: 1, batchSize: 2, epochs: 1 }).model,
        );
        const byFormula = m.layers.reduce((s, l) => s + l.outShape[0] * (l.inShape[0] + 1), 0);
        expect(byFormula).toBe(paramCount(m));
      }
    expect(paramCount(buildModel(EXP04_DEFAULTS.model))).toBe(17);
  });
});

describe('Part 4: the trained network and the record', () => {
  it('the final predictions (probe with the record’s last parameters) give the recorded final loss', () => {
    const { all, epochs } = generate();
    const last: Record<string, number[]> = {};
    for (const i of all)
      if (i.kind === 'APPLY_UPDATE') last[String(i.meta.param)] = Array.from(i.results.value.data);
    const preds = predictionsWith(EXP04_DEFAULTS, last);
    const mean = preds.reduce((s, p) => s + p.loss, 0) / 4;
    expect(mean).toBeCloseTo(epochs.at(-1)!.evalLoss, 10);
    expect(preds.every((p) => p.answer === p.target)).toBe(true);
  });
  it('the linked network highlights the part each recorded step works on', () => {
    expect(highlightFor('LOAD_INPUT', null, 'forward')).toEqual({ column: 0, flow: 'forward' });
    expect(highlightFor('MATMUL', 'L1', 'forward')).toEqual({ column: 1, edges: true, flow: 'forward' });
    expect(highlightFor('ADD_BIAS', 'L2', 'forward')).toEqual({ column: 2, bias: true, flow: 'forward' });
    expect(highlightFor('GRAD_MATMUL_W', 'L2', 'backward')).toEqual({
      column: 2,
      edges: true,
      flow: 'backward',
    });
    expect(highlightFor('APPLY_UPDATE', 'L1', 'update', 'L1.W')).toEqual({ column: 1, edges: true });
    expect(highlightFor('APPLY_UPDATE', 'L2', 'update', 'L2.b')).toEqual({ column: 2, bias: true });
    expect(highlightFor('EPOCH_BEGIN', null, 'control')).toBeNull();
  });
  it('every kind in a real record has a plain explanation', () => {
    const { all } = generate({ epochs: 1 });
    for (const i of all) {
      const e = explainStep(i)!;
      expect(e.what.length, i.kind).toBeGreaterThan(10);
      expect(e.why.length).toBeGreaterThan(5);
    }
  });
});

describe('exploration and assessment', () => {
  const exp = level1ById('04')!;
  it('five guided activities: three hints, a start, an intended-result completion and a reflection each', () => {
    expect(exp.challenges.map((c) => c.title)).toEqual([
      'Too small a network',
      'Too large a step',
      'One example at a time',
      'Watch a weight change',
      'Down to the operations',
    ]);
    for (const c of exp.challenges) {
      expect(c.hints).toHaveLength(3);
      expect(c.startedOn).not.toBe(c.doneOn);
      expect(c.reflection).toMatch(/\?$/);
    }
  });
  it('questions cover epoch, learning rate, loss, the loss curve and the training loop, with explained distractors', () => {
    expect(exp.questions.map((q) => q.id)).toEqual(['m-epoch', 'm-lr', 'm-loss', 'm-curve', 'm-loop']);
    for (const q of exp.questions) {
      expect(q.options.filter((o) => o.correct)).toHaveLength(1);
      for (const o of q.options.filter((x) => !x.correct)) expect(o.feedback).toMatch(/^Not quite/);
    }
  });
});
