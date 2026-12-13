/**
 * The Build section's execution-trace queries and questions (ADR-140), checked against answers computed independently
 * of src/views/trace/scan.ts:
 *
 * - queries against a plain filter written here over every recorded instruction (each filter alone, every combination
 *   of them, pagination adding up to the exact total, and no filter = the whole trace);
 * - questions against the network itself (`Experiment.at`, the exact restored state of each epoch, and the losses the
 *   page plots), never against the trace scanner's own code, over several depths, activations, datasets, learning
 *   rates and run lengths — runs whose loss stops changing and runs whose loss is still falling.
 */
import { describe, expect, it } from 'vitest';
import { Tensor } from '../../src/core/tensor/tensor';
import type { Instruction } from '../../src/core/npm/ir';
import type { TraceSource } from '../../src/core/npm/source';
import type { TraceQuery } from '../../src/core/engine/protocol';
import { Experiment, defaultData, type DatasetId, type LayerSpec } from '../../src/learn/final/net';
import { RULES, ask, matchIds, pickIds, runQuery, sci, traceReply } from '../../src/views/trace/scan';

async function record(ds: DatasetId, hidden: LayerSpec[], lr: number, epochs: number, seed = 1) {
  const { TraceStore } = await import('../../src/core/npm/store');
  const { storeSource } = await import('../../src/core/npm/source');
  const e = new Experiment(defaultData(ds), hidden, seed, lr);
  for (let i = 0; i < epochs; i++) e.update();
  const rows = e.pts.train;
  const { store } = TraceStore.generate(
    { ...e.config(), epochs },
    {
      name: ds,
      xs: Tensor.from(
        [rows.length, 2],
        rows.flatMap((i) => e.pts.xs[i]),
      ),
      ys: Tensor.from(
        [rows.length, 1],
        rows.map((i) => e.pts.ys[i]),
      ),
    },
  );
  return { e, src: storeSource(store) };
}

/** Every instruction of the trace, read in order. */
function all(src: TraceSource): Instruction[] {
  const out: Instruction[] = [];
  for (let a = 0; a < src.length; a += 5000) out.push(...src.range(a, Math.min(src.length, a + 5000)));
  return out;
}

/** The filter, written independently: an instruction is listed only when it satisfies every filter given. */
const oracle = (ins: Instruction, q: TraceQuery) =>
  (q.epoch === undefined || ins.path.epoch === q.epoch) &&
  (q.layer === undefined || ins.path.layer === q.layer) &&
  (q.phase === undefined || ins.path.phase === q.phase) &&
  (q.kind === undefined || ins.kind === q.kind) &&
  (!q.text?.trim() || `${ins.kind}\n${ins.symbolic}`.toLowerCase().includes(q.text.trim().toLowerCase()));

/** Every page of a query, concatenated. */
function pages(src: TraceSource, q: TraceQuery, limit = 50) {
  const ids: number[] = [];
  let total = -1;
  for (let off = 0; total < 0 || off < total; off += limit) {
    const r = runQuery(src, q, off, limit);
    total = r.total;
    expect(r.offset).toBe(off);
    expect(r.instructions.length).toBe(Math.min(limit, total - off));
    ids.push(...r.instructions.map((i) => i.id));
    if (total === 0) break;
  }
  return { ids, total };
}

const bce = (p: number, y: number) => {
  const c = Math.min(1 - 1e-7, Math.max(1e-7, p));
  return -(y * Math.log(c) + (1 - y) * Math.log(1 - c));
};

describe('trace queries return every matching instruction (ADR-140)', () => {
  it('no filter: the complete trace, every page in order, total = run length', async () => {
    const { src } = await record('xor', [{ units: 3, act: 'relu' }], 0.03, 3);
    const { ids, total } = pages(src, {}, 997);
    expect(total).toBe(src.length);
    expect(ids).toEqual(Array.from({ length: src.length }, (_, i) => i));
  });

  it('each filter alone and every combination of them is the exact intersection', async () => {
    const { src } = await record(
      'moons',
      [
        { units: 3, act: 'tanh' },
        { units: 2, act: 'relu' },
      ],
      0.03,
      3,
    );
    const every = all(src);
    const options: { [K in keyof TraceQuery]-?: TraceQuery[K][] } = {
      epoch: [0, 2],
      layer: ['L1', 'L3'],
      phase: ['forward', 'backward', 'update'],
      kind: ['ACTIVATE', 'GRAD_ACCUMULATE', 'APPLY_UPDATE'],
      text: ['relu', 'W²', 'no such formula'],
    };
    const keys = Object.keys(options) as (keyof TraceQuery)[];
    let checked = 0;
    let nonEmpty = 0;
    for (let mask = 0; mask < 1 << keys.length; mask++) {
      // Every subset of filters, with each filter's first value, and again with its last value.
      for (const pick of [0, -1]) {
        const q: TraceQuery = {};
        keys.forEach((k, b) => {
          if (mask & (1 << b)) {
            const vs = options[k] as unknown[];
            (q as Record<string, unknown>)[k] = vs.at(pick);
          }
        });
        const want = every.filter((i) => oracle(i, q)).map((i) => i.id);
        const got = Array.from(matchIds(src, q));
        expect(got, JSON.stringify(q)).toEqual(want);
        const r = runQuery(src, q, 0, 50);
        expect(r.total).toBe(want.length);
        expect(r.instructions.map((i) => i.id)).toEqual(want.slice(0, 50));
        checked++;
        if (want.length) nonEmpty++;
      }
    }
    expect(checked).toBe(64);
    expect(nonEmpty).toBeGreaterThan(20);
  });

  it('pages add up to the total exactly, also for the last partial page and offsets past the end', async () => {
    const { src } = await record('circles', [{ units: 4, act: 'sigmoid' }], 0.1, 4);
    const every = all(src);
    for (const q of [
      { phase: 'backward' as const },
      { epoch: 1 },
      { layer: 'L2', text: 'σ' },
      { kind: 'MATMUL' },
    ]) {
      const want = every.filter((i) => oracle(i, q)).map((i) => i.id);
      const { ids, total } = pages(src, q, 50);
      expect(total).toBe(want.length);
      expect(ids).toEqual(want);
    }
    const past = runQuery(src, { kind: 'MATMUL' }, 10 ** 9, 50);
    expect(past.instructions).toHaveLength(0);
    expect(past.total).toBe(every.filter((i) => i.kind === 'MATMUL').length);
  });

  it('a new query never returns the previous query’s results', async () => {
    const { src } = await record('xor', [{ units: 2, act: 'relu' }], 0.03, 2);
    const a = runQuery(src, { kind: 'ACTIVATE' }, 0, 10);
    const b = runQuery(src, { kind: 'MATMUL' }, 0, 10);
    expect(a.instructions.every((i) => i.kind === 'ACTIVATE')).toBe(true);
    expect(b.instructions.every((i) => i.kind === 'MATMUL')).toBe(true);
    expect(runQuery(src, { kind: 'ACTIVATE' }, 0, 10).instructions).toEqual(a.instructions);
  });

  it('pick reads exactly the ids asked for, in order', async () => {
    const { src } = await record('xor', [{ units: 2, act: 'relu' }], 0.03, 2);
    const ids = [5, 6, 7, 40, 41, 900, src.length - 1];
    expect(pickIds(src, ids).map((i) => i.id)).toEqual(ids);
    const r = traceReply(src, { op: 'pick', ids });
    expect(r.op === 'pick' && r.instructions.map((i) => i.id)).toEqual(ids);
  });
});

/** Configurations the questions are checked on: depths, activations, learning rates, datasets and run lengths. */
const RUNS: [string, DatasetId, LayerSpec[], number, number, number][] = [
  ['one sigmoid layer, xor', 'xor', [{ units: 4, act: 'sigmoid' }], 0.03, 30, 1],
  [
    'two ReLU layers, high learning rate',
    'moons',
    [
      { units: 6, act: 'relu' },
      { units: 6, act: 'relu' },
    ],
    0.3,
    80,
    2,
  ],
  ['deep sigmoid, small learning rate', 'xor', Array(5).fill({ units: 6, act: 'sigmoid' }), 0.003, 60, 1],
  [
    'tanh then ReLU',
    'circles',
    [
      { units: 5, act: 'tanh' },
      { units: 3, act: 'relu' },
    ],
    0.01,
    40,
    3,
  ],
  ['too small for the spiral (loss stops falling)', 'spiral', [{ units: 1, act: 'tanh' }], 0.1, 260, 1],
  ['linear data, still improving', 'linear', [{ units: 2, act: 'relu' }], 0.003, 70, 5],
];

describe('questions agree with answers computed independently from the network (ADR-140)', () => {
  for (const [name, ds, hidden, lr, epochs, seed] of RUNS) {
    it(name, async () => {
      const { e, src } = await record(ds, hidden, lr, epochs, seed);
      const layers = hidden.length + 1;
      const xs = e.pts.train.map((i) => e.pts.xs[i]);
      const ys = e.pts.train.map((i) => e.pts.ys[i]);
      const lname = (n: number) => (n === layers ? 'the output layer' : `layer ${n}`);

      for (const ep of [0, Math.floor(epochs / 2), epochs - 1]) {
        // Largest loss: in epoch ep (0-based) the forward pass uses the parameters after ep updates.
        const p = e.at(ep).predictAt(xs);
        const losses = p.map((v, k) => bce(v, ys[k]));
        const k = losses.indexOf(Math.max(...losses));
        const a = ask(src, 'largest-loss', ep);
        expect(a.text).toContain(`In epoch ${ep + 1}, training example ${k + 1} had the largest loss`);
        const shown = Number(/loss: ([\d.]+)/.exec(a.text)![1]);
        expect(shown).toBeCloseTo(losses[k], 3);
        const linked = pickIds(src, a.ids);
        expect(linked.at(-1)!.kind).toBe('COMPUTE_LOSS');
        expect(linked.every((i) => i.path.epoch === ep && i.path.sample === linked.at(-1)!.path.sample)).toBe(
          true,
        );
        expect(linked.find((i) => i.kind === 'LOAD_INPUT')!.meta.datasetIndex).toBe(k);

        // Weight that changed most: largest |W after − W before| over the epoch's update, weights only.
        let best = { d: -1, n: 0, from: 0, to: 0, x: 0, y: 0 };
        for (let n = 1; n <= layers; n++) {
          const before = e.at(ep).weights.get(`L${n}.W`)!;
          const after = e.at(ep + 1).weights.get(`L${n}.W`)!;
          const fanOut = after.shape[1];
          for (let j = 0; j < after.data.length; j++) {
            const d = Math.abs(after.data[j] - before.data[j]);
            if (d > best.d)
              best = {
                d,
                n,
                from: Math.floor(j / fanOut) + 1,
                to: (j % fanOut) + 1,
                x: before.data[j],
                y: after.data[j],
              };
          }
        }
        const m = ask(src, 'most-changed', ep);
        const fromWord = best.n === 1 ? `input x${best.from}` : `neuron ${best.from} of layer ${best.n - 1}`;
        const toWord = best.n === layers ? 'the output neuron' : `neuron ${best.to} of layer ${best.n}`;
        expect(m.text).toContain(
          `connects ${fromWord} to ${toWord}: from ${best.x.toFixed(4)} to ${best.y.toFixed(4)}`,
        );
        const mi = pickIds(src, m.ids);
        expect(mi.map((i) => i.kind)).toEqual(['GRAD_ACCUMULATE', 'COMPUTE_UPDATE', 'APPLY_UPDATE']);
        expect(mi.every((i) => i.meta.param === `L${best.n}.W` && i.path.epoch === ep)).toBe(true);
        expect(
          mi[2].results.value.data[
            (best.from - 1) * e.at(ep + 1).weights.get(`L${best.n}.W`)!.shape[1] + best.to - 1
          ],
        ).toBe(best.y);
      }

      // Loss stopped decreasing: from the training losses the page plots (after each epoch), by the stated rule.
      const loss = e.history.slice(1).map((h) => h.train);
      expect(loss).toHaveLength(epochs);
      const pl = ask(src, 'plateau');
      if (epochs <= RULES.window) expect(pl.text).toMatch(/too few to tell/);
      else {
        let stop = -1;
        for (let k = 0; k + RULES.window < loss.length && stop < 0; k++)
          if (Math.min(...loss.slice(k + 1)) > loss[k] * (1 - RULES.gain)) stop = k;
        if (stop >= 0) {
          expect(pl.text).toMatch(
            new RegExp(`^After epoch ${stop + 1}\\. The training loss was ${loss[stop].toFixed(4)}`),
          );
          const ins = pickIds(src, pl.ids);
          expect(ins[0].kind).toBe('EVAL_END');
          expect(ins[0].path.epoch).toBe(stop);
          expect(ins[0].results.loss.data[0]).toBeCloseTo(loss[stop], 9);
        } else expect(pl.text).toMatch(/^It has not stopped/);
      }

      // Tiny gradient: each layer's batch-mean weight gradient of each update, read from the restored states.
      const tinyIn: number[][] = []; // per epoch, the layers whose weight gradient is tiny
      let least = { v: Infinity, ep: 0, n: 0 };
      for (let u = 1; u <= epochs; u++) {
        const upd = e.at(u).update!;
        tinyIn.push([]);
        for (let n = 1; n <= layers; n++) {
          const v = Math.max(...upd[n - 1].gradW.flat().map(Math.abs));
          if (v < least.v) least = { v, ep: u - 1, n };
          if (v < RULES.tiny) tinyIn[u - 1].push(n);
        }
      }
      const firstEp = tinyIn.findIndex((l) => l.length > 0);
      const va = ask(src, 'vanishing');
      if (firstEp >= 0) {
        const m = /^Yes, first in epoch (\d+): every element of (.+?)’s average/.exec(va.text);
        expect(m, va.text).not.toBeNull();
        expect(Number(m![1])).toBe(firstEp + 1);
        expect(tinyIn[firstEp].map(lname)).toContain(m![2]);
      } else {
        expect(va.text).toContain(`No. The smallest recorded was ${sci(least.v)}`);
        expect(va.text).toContain(`in ${lname(least.n)} in epoch ${least.ep + 1}`);
      }
      const vi = pickIds(src, va.ids)[0];
      expect(vi.kind).toBe('GRAD_ACCUMULATE');

      // ReLU neurons switched off: from the forward pass of every training example with each epoch's parameters.
      const dr = ask(src, 'dead-relu');
      const relu = hidden.map((l, i) => (l.act === 'relu' ? i : -1)).filter((i) => i >= 0);
      if (relu.length === 0) expect(dr.text).toMatch(/no ReLU neurons/);
      else {
        const alive: boolean[][][] = []; // [epoch][layer][unit]
        for (let ep = 0; ep < epochs; ep++) {
          const st = e.at(ep);
          alive.push(hidden.map((l) => Array(l.units).fill(false)));
          for (const x of xs) {
            const t = st.trace(x);
            for (const li of relu) t.layers[li].a.forEach((v, u) => (alive[ep][li][u] ||= v > 0));
          }
        }
        const dead: string[] = [];
        for (const li of relu)
          for (let u = 0; u < hidden[li].units; u++) {
            let f = epochs;
            while (f > 0 && !alive[f - 1][li][u]) f--;
            if (epochs - f >= 2) dead.push(`${lname(li + 1)} neuron ${u + 1} from epoch ${f + 1}`);
          }
        if (dead.length === 0) expect(dr.text).toMatch(/^No\./);
        else {
          expect(dr.text).toContain(`Yes: ${dead.length} ReLU neuron`);
          for (const d of dead) expect(dr.text).toContain(d);
        }
      }
    });
  }

  it('the runs above include a loss that stopped, one still falling, a tiny gradient, and a ReLU switched off', async () => {
    const texts = await Promise.all(
      RUNS.map(async ([, ds, h, lr, n, seed]) => {
        const { src } = await record(ds, h, lr, n, seed);
        return { p: ask(src, 'plateau').text, v: ask(src, 'vanishing').text, d: ask(src, 'dead-relu').text };
      }),
    );
    expect(texts.some((t) => t.p.startsWith('After epoch'))).toBe(true);
    expect(texts.some((t) => t.p.startsWith('It has not stopped'))).toBe(true);
    expect(texts.some((t) => t.p.includes('too few to tell'))).toBe(true);
    expect(texts.some((t) => t.v.startsWith('Yes'))).toBe(true);
    expect(texts.some((t) => t.v.startsWith('No'))).toBe(true);
    expect(texts.some((t) => t.d.startsWith('Yes'))).toBe(true);
  }, 120_000);

  it('an epoch beyond the recording is clamped to the last epoch, never invented', async () => {
    const { src } = await record('xor', [{ units: 2, act: 'relu' }], 0.03, 3);
    expect(ask(src, 'largest-loss', 99).text).toMatch(/^In epoch 3,/);
    expect(ask(src, 'most-changed', -4).text).toMatch(/^In epoch 1,/);
  });
});
