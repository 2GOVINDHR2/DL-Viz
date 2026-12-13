/**
 * Queries and diagnostic questions answered next to a trace that is too large to read into the page (ADR-139,
 * corrected in ADR-140).
 *
 * The expert trace view (TraceView) reads a run's whole trace and filters it in the page. A Build-and-Train run has
 * hundreds of thousands to millions of instructions, so here the same filter (src/views/trace/query.ts) runs in the
 * engine worker over the trace store, segment by segment (each regenerated exactly from its checkpoint), and only the
 * page of results asked for crosses to the page.
 *
 * Queries: every filter is optional and they combine by intersection (an instruction is listed only when it matches
 * all of them). The ids of every match are kept for the last query, so any page of them can be read, and the total
 * is exact. With no filter the result is the whole trace.
 *
 * Questions: each is answered from recorded instructions only, by a rule stated in its answer, and lists every
 * instruction the answer rests on (`ids`), which can be read a page at a time (`pickIds`). When the trace does not
 * hold what a question needs, the answer says so; nothing is estimated.
 */
import type { Instruction } from '../../core/npm/ir';
import type { TraceSource } from '../../core/npm/source';
import type { QuestionId, Reply, Request, TraceAnswer, TraceQuery } from '../../core/engine/protocol';
import { largestMagnitude, matches } from './query';

export type { QuestionId, TraceQuery };

export interface QueryResult {
  /** The matching instructions from `offset`, at most `limit` of them, in trace order. */
  instructions: Instruction[];
  /** How many instructions match in all. */
  total: number;
  offset: number;
}

export type Answer = TraceAnswer;

const CHUNK = 4000;
const lower = (s: string) => s.toLowerCase();

/** Ids [from, to) of the instructions in an epoch (or the whole trace). */
function span(src: TraceSource, epoch?: number): [number, number] {
  const starts = src.header.epochStarts;
  if (epoch === undefined) return [0, src.length];
  if (!(epoch >= 0 && epoch < starts.length - 1)) return [0, 0];
  return [starts[epoch], starts[epoch + 1]];
}

/** Visits instructions [from, to) a chunk at a time; stops when `visit` returns false. */
function scan(src: TraceSource, from: number, to: number, visit: (i: Instruction) => boolean | void): void {
  for (let a = from; a < to; a += CHUNK)
    for (const ins of src.range(a, Math.min(to, a + CHUNK))) if (visit(ins) === false) return;
}

/** Search text: found (ignoring case) in the instruction's operation name or its recorded formula. */
export function textMatches(ins: Instruction, text: string | undefined): boolean {
  const t = lower(text?.trim() ?? '');
  if (!t) return true;
  return lower(ins.kind).includes(t) || lower(ins.symbolic).includes(t);
}

/** Whether a query asks for more than an epoch (structural filters or text), i.e. needs a scan. */
const filtered = (q: TraceQuery) =>
  q.kind !== undefined || q.layer !== undefined || q.phase !== undefined || !!q.text?.trim();

/** The ids of the last scanned query, so further pages need no new scan. */
let last: { src: TraceSource; key: string; ids: Int32Array } | null = null;

/** Every id matching the query, in trace order. */
export function matchIds(src: TraceSource, q: TraceQuery): Int32Array {
  const key = JSON.stringify([q.kind, q.layer, q.phase, q.epoch, q.text?.trim() ?? '']);
  if (last && last.src === src && last.key === key) return last.ids;
  const [from, to] = span(src, q.epoch);
  let ids: Int32Array;
  if (!filtered(q)) {
    ids = new Int32Array(Math.max(0, to - from));
    for (let k = 0; k < ids.length; k++) ids[k] = from + k;
  } else {
    const out: number[] = [];
    scan(src, from, to, (ins) => {
      if (matches(ins, q) && textMatches(ins, q.text)) out.push(ins.id);
    });
    ids = Int32Array.from(out);
  }
  last = { src, key, ids };
  return ids;
}

/** A page of the instructions matching a query, and the exact total. */
export function runQuery(src: TraceSource, q: TraceQuery, offset = 0, limit = 50): QueryResult {
  const ids = matchIds(src, q);
  const a = Math.max(0, Math.min(offset, ids.length));
  return { instructions: pickIds(src, Array.from(ids.subarray(a, a + limit))), total: ids.length, offset: a };
}

/** The instructions with these ids (contiguous runs are read together). */
export function pickIds(src: TraceSource, ids: number[]): Instruction[] {
  const out: Instruction[] = [];
  let k = 0;
  while (k < ids.length) {
    let j = k;
    while (j + 1 < ids.length && ids[j + 1] === ids[j] + 1) j++;
    if (j > k) out.push(...src.range(ids[k], ids[j] + 1));
    else out.push(src.get(ids[k]));
    k = j + 1;
  }
  return out;
}

const lastEpoch = (src: TraceSource) => src.header.epochStarts.length - 2;
/** Instructions sent with an answer; the rest of its `ids` are read a page at a time. */
const FIRST = 50;
const answer = (src: TraceSource, text: string, ids: number[]): Answer => ({
  text,
  ids,
  instructions: pickIds(src, ids.slice(0, FIRST)),
});

/** The thresholds and windows the questions use, stated in their answers. */
export const RULES = {
  /** A layer's gradient is "tiny" when every element of its batch-mean weight gradient is below this. */
  tiny: 1e-4,
  /** Meaningful progress: the training loss falls by at least this fraction of its value. */
  gain: 0.01,
  /** The loss has stopped decreasing when this many epochs pass without meaningful progress. */
  window: 50,
};

const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹⁻';
/** 1.2×10⁻⁵ */
export function sci(v: number): string {
  if (v === 0) return '0';
  const [m, e] = v.toExponential(1).split('e');
  return `${m}×10${e.replace('+', '').replace(/[-\d]/g, (c) => SUP['0123456789-'.indexOf(c)])}`;
}
const layerWord = (layer: string, layers: number) =>
  Number(layer.slice(1)) === layers ? 'the output layer' : `layer ${layer.slice(1)}`;

/** One of the diagnostic questions, answered from the recorded instructions. */
export function ask(src: TraceSource, question: QuestionId, epochArg?: number): Answer {
  const end = lastEpoch(src);
  if (end < 0) return answer(src, 'Nothing has been recorded yet.', []);
  const epoch = Math.min(Math.max(0, epochArg ?? end), end);
  const layers = src.header.model.layers.length;
  switch (question) {
    case 'largest-loss': {
      // Every training example's loss in the epoch: one COMPUTE_LOSS each. The largest, then its forward pass.
      const [a, b] = span(src, epoch);
      let best: Instruction | null = null;
      scan(src, a, b, (ins) => {
        if (ins.kind !== 'COMPUTE_LOSS') return;
        if (!best || ins.results.loss.data[0] > best.results.loss.data[0]) best = ins;
      });
      const hit = best as Instruction | null;
      if (!hit) return answer(src, `No example’s loss was recorded in epoch ${epoch + 1}.`, []);
      const ids: number[] = [];
      let index = -1;
      scan(src, a, hit.id + 1, (ins) => {
        if (ins.path.sample !== hit.path.sample || ins.path.batch !== hit.path.batch) return;
        if (ins.path.phase !== 'forward' && ins.id !== hit.id) return;
        if (ins.kind === 'LOAD_INPUT') index = Number(ins.meta.datasetIndex);
        ids.push(ins.id);
      });
      return answer(
        src,
        `In epoch ${epoch + 1}, training example ${index + 1} had the largest loss: ${hit.results.loss.data[0].toFixed(4)} (binary cross-entropy). Below: its forward pass and the loss calculation.`,
        ids,
      );
    }
    case 'most-changed': {
      // The weights at the epoch's start (the last version produced before it) and at its end; the largest |change|.
      const before = new Map<string, Instruction>();
      const after = new Map<string, Instruction>();
      const [a, b] = span(src, epoch);
      scan(src, 0, b, (ins) => {
        if (ins.kind !== 'INIT_PARAM' && ins.kind !== 'APPLY_UPDATE') return;
        const p = String(ins.meta.param);
        if (!p.endsWith('.W')) return;
        if (ins.id < a) before.set(p, ins);
        after.set(p, ins);
      });
      let best: { param: string; k: number; x: number; y: number; at: Instruction } | null = null;
      for (const [p, y0] of after) {
        const x = before.get(p)!.results.value.data;
        const y = y0.results.value.data;
        for (let k = 0; k < y.length; k++)
          if (!best || Math.abs(y[k] - x[k]) > Math.abs(best.y - best.x))
            best = { param: p, k, x: x[k], y: y[k], at: y0 };
      }
      if (!best || best.at.id < a) return answer(src, `No weight changed in epoch ${epoch + 1}.`, []);
      const hit = best;
      const [layer] = hit.param.split('.');
      const n = Number(layer.slice(1));
      const fanOut = src.header.model.params.find((p) => p.name === hit.param)?.shape[1] ?? 1;
      const from = Math.floor(hit.k / fanOut) + 1;
      const to = (hit.k % fanOut) + 1;
      // The instructions that made the change: its gradient's average, Adam's step, and the update itself.
      const ids: number[] = [];
      scan(src, a, b, (ins) => {
        if (
          ins.meta.param === hit.param &&
          (ins.kind === 'GRAD_ACCUMULATE' || ins.kind === 'COMPUTE_UPDATE' || ins.kind === 'APPLY_UPDATE')
        )
          ids.push(ins.id);
      });
      const fromWord = n === 1 ? `input x${from}` : `neuron ${from} of layer ${n - 1}`;
      const toWord = n === layers ? 'the output neuron' : `neuron ${to} of layer ${n}`;
      return answer(
        src,
        `In epoch ${epoch + 1}, the weight that changed most connects ${fromWord} to ${toWord}: from ${hit.x.toFixed(4)} to ${hit.y.toFixed(4)}, a change of ${(hit.y - hit.x).toFixed(4)}. Below: its average gradient, the size of the step, and the update.`,
        ids,
      );
    }
    case 'plateau': {
      // The training loss after each epoch (EVAL_END closes every epoch).
      const evals: Instruction[] = [];
      for (let e = 0; e <= end; e++) {
        const [a, b] = span(src, e);
        evals.push(...src.range(Math.max(a, b - 64), b).filter((i) => i.kind === 'EVAL_END'));
      }
      const loss = evals.map((i) => i.results.loss.data[0]);
      const rule = `progress means the loss falls by at least ${RULES.gain * 100}%; it has stopped when ${RULES.window} or more epochs follow without that`;
      if (evals.length <= RULES.window)
        return answer(
          src,
          `This run has only ${evals.length} ${evals.length === 1 ? 'epoch' : 'epochs'}: too few to tell (${rule}).`,
          [],
        );
      // The first epoch k after which the loss never again falls 1 % below its value at k, with at least `window`
      // epochs after it.
      const tail = new Float64Array(loss.length + 1).fill(Infinity);
      for (let j = loss.length - 1; j >= 0; j--) tail[j] = Math.min(loss[j], tail[j + 1]);
      for (let k = 0; k + RULES.window < loss.length; k++)
        if (tail[k + 1] > loss[k] * (1 - RULES.gain))
          return answer(
            src,
            `After epoch ${k + 1}. The training loss was ${loss[k].toFixed(4)} then, and in the ${loss.length - 1 - k} epochs that followed it never fell more than ${RULES.gain * 100}% below that (lowest later: ${tail[k + 1].toFixed(4)}). Rule: ${rule}.`,
            [evals[k].id],
          );
      const w = loss.length - 1 - RULES.window;
      return answer(
        src,
        `It has not stopped: in the last ${RULES.window} epochs the training loss still fell from ${loss[w].toFixed(4)} to ${loss[loss.length - 1].toFixed(4)}. Rule: ${rule}.`,
        [evals[w].id, evals[evals.length - 1].id],
      );
    }
    case 'vanishing': {
      // Each layer's batch-mean weight gradient (GRAD_ACCUMULATE of a weight) in every epoch.
      let hit: Instruction | null = null;
      let least: { ins: Instruction; m: number } | null = null;
      scan(src, 0, src.length, (ins) => {
        if (ins.kind !== 'GRAD_ACCUMULATE' || !String(ins.meta.param).endsWith('.W')) return;
        const m = largestMagnitude(ins);
        if (!least || m < least.m) least = { ins, m };
        if (m < RULES.tiny) {
          hit = ins;
          return false;
        }
      });
      const h = hit as Instruction | null;
      const l = least as { ins: Instruction; m: number } | null;
      if (!l) return answer(src, 'No weight gradient was recorded.', []);
      const rule = `a gradient is tiny when every element of a layer’s average weight gradient is below ${sci(RULES.tiny)}`;
      if (!h)
        return answer(
          src,
          `No. The smallest recorded was ${sci(l.m)} (its largest element), in ${layerWord(String(l.ins.path.layer), layers)} in epoch ${Number(l.ins.path.epoch) + 1}. Rule: ${rule}.`,
          [l.ins.id],
        );
      return answer(
        src,
        `Yes, first in epoch ${Number(h.path.epoch) + 1}: every element of ${layerWord(String(h.path.layer), layers)}’s average weight gradient was below ${sci(RULES.tiny)} (largest ${sci(largestMagnitude(h))}). Such tiny gradients barely change the weights. Rule: ${rule}.`,
        [h.id],
      );
    }
    case 'dead-relu': {
      // Per ReLU neuron: the epochs in which it gave a positive output for some training example. Switched off =
      // from some epoch to the last, at least two epochs in a row, it never did.
      const anyPos = new Map<string, boolean[]>();
      const firstAct = new Map<string, number>();
      scan(src, 0, src.length, (ins) => {
        if (ins.kind !== 'ACTIVATE' || ins.path.phase !== 'forward' || ins.path.epoch === null) return;
        if (ins.meta.fn !== 'relu') return;
        const e = ins.path.epoch;
        const out = ins.results.out.data;
        const key = `${ins.path.layer}:${e}`;
        if (!firstAct.has(key)) firstAct.set(key, ins.id);
        for (let u = 0; u < out.length; u++) {
          const k = `${ins.path.layer}#${u}`;
          const arr = anyPos.get(k) ?? [];
          arr[e] = (arr[e] ?? false) || out[u] > 0;
          anyPos.set(k, arr);
        }
      });
      if (anyPos.size === 0)
        return answer(src, 'This network has no ReLU neurons, so none can switch off.', []);
      const dead: { layer: string; unit: number; from: number }[] = [];
      for (const [k, arr] of anyPos) {
        let f = end + 1;
        while (f > 0 && !arr[f - 1]) f--;
        if (end - f + 1 >= 2) {
          const [layer, unit] = k.split('#');
          dead.push({ layer, unit: Number(unit), from: f });
        }
      }
      if (dead.length === 0)
        return answer(
          src,
          'No. In the last two epochs every ReLU neuron gave a positive output for at least one training example.',
          [],
        );
      dead.sort((x, y) => x.from - y.from || x.layer.localeCompare(y.layer) || x.unit - y.unit);
      const ids = [...new Set(dead.map((d) => firstAct.get(`${d.layer}:${d.from}`)!))].sort((x, y) => x - y);
      return answer(
        src,
        `Yes: ${dead.length} ReLU neuron${dead.length === 1 ? '' : 's'} gave 0 for every training example from some epoch to the last (${dead.map((d) => `${layerWord(d.layer, layers)} neuron ${d.unit + 1} from epoch ${d.from + 1}`).join('; ')}). Such a neuron no longer shapes the boundary. Below: the first activation of that layer from then on.`,
        ids,
      );
    }
  }
}

/** The trace requests answered next to the trace (the app's worker, and the in-process engine in tests). */
export type TraceRequest = Extract<Request, { op: 'query' | 'ask' | 'pick' }>;
export const isTraceRequest = (r: Request): r is TraceRequest =>
  r.op === 'query' || r.op === 'ask' || r.op === 'pick';
export function traceReply(src: TraceSource, r: TraceRequest): Reply {
  if (r.op === 'query') return { op: 'query', ...runQuery(src, r.query, r.offset, r.limit) };
  if (r.op === 'ask') return { op: 'ask', answer: ask(src, r.question, r.epoch) };
  return { op: 'pick', instructions: pickIds(src, r.ids) };
}
