/**
 * Queries and diagnostic questions answered next to a trace that is too large to read into the page (ADR-139).
 *
 * The expert trace view (TraceView) reads a run's whole trace and filters it in the page. A Build-and-Train run has
 * hundreds of thousands to millions of instructions, so here the same filters (src/views/trace/query.ts) and the same
 * diagnostic questions (src/views/trace/diagnose.ts) run in the engine worker over the trace store, segment by
 * segment (each regenerated exactly from its checkpoint), and only the answer crosses to the page. Every answer names
 * the recorded instructions that justify it.
 *
 * `interpret` turns a typed question into one of these queries. It understands a small vocabulary (epochs, layers,
 * stages of an update, instruction kinds, and the diagnostic questions); anything else is searched for in the
 * instructions' recorded formulas. It never invents an answer: every result is read from the trace.
 */
import type { Instruction, Phase } from '../../core/npm/ir';
import type { TraceSource } from '../../core/npm/source';
import type { QuestionId, TraceAnswer, TraceQuery } from '../../core/engine/protocol';
import { largestLossExample, readersOfMostChanged } from './diagnose';
import { largestMagnitude, matches } from './query';

export type { QuestionId, TraceQuery };

export interface QueryResult {
  /** Matching instructions in trace order, at most `limit`. */
  instructions: Instruction[];
  /** How many instructions match in all. */
  total: number;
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

export function textMatches(ins: Instruction, text: string | undefined): boolean {
  if (!text) return true;
  const t = lower(text);
  return lower(ins.kind).includes(t) || lower(ins.symbolic).includes(t);
}

/** The instructions matching a query (structural filter and text), the first `limit` of them, and the total. */
export function runQuery(src: TraceSource, q: TraceQuery, limit = 200): QueryResult {
  const [from, to] = span(src, q.epoch);
  const out: Instruction[] = [];
  let total = 0;
  scan(src, from, to, (ins) => {
    if (!matches(ins, q) || !textMatches(ins, q.text)) return;
    total++;
    if (out.length < limit) out.push(ins);
  });
  return { instructions: out, total };
}

const pick = (src: TraceSource, ids: number[], n = 12) => ids.slice(0, n).map((id) => src.get(id));
const lastEpoch = (src: TraceSource) => src.header.epochStarts.length - 2;

/** One of the diagnostic questions, answered from the recorded instructions. */
export function ask(src: TraceSource, question: QuestionId, epochArg?: number): Answer {
  const last = lastEpoch(src);
  if (last < 0) return { text: 'Nothing has been recorded yet.', ids: [], instructions: [] };
  const epoch = Math.min(Math.max(0, epochArg ?? last), last);
  switch (question) {
    case 'largest-loss': {
      const [a, b] = span(src, epoch);
      const r = largestLossExample(src.range(a, b), epoch);
      if (!r)
        return { text: `No example’s loss was recorded in epoch ${epoch + 1}.`, ids: [], instructions: [] };
      // The loss instruction may already be among the forward pass's: each id once, in trace order.
      const ids = [...new Set([...r.forward, r.lossAt])].sort((x, y) => x - y);
      return {
        text: `In epoch ${epoch + 1}, training example ${r.datasetIndex + 1} had the largest loss: ${r.loss.toFixed(4)}. Its forward pass is below.`,
        ids,
        instructions: pick(src, ids),
      };
    }
    case 'most-changed': {
      // The weights current at the epoch's start come from the previous epoch's update (or the initialisation).
      const [p0, p1] = [0, src.header.epochStarts[0]];
      const prev = epoch > 0 ? span(src, epoch - 1) : ([0, 0] as [number, number]);
      const [a, b] = span(src, epoch);
      const ins = [...src.range(p0, p1), ...src.range(prev[0], prev[1]), ...src.range(a, b)];
      const r = readersOfMostChanged(ins, epoch);
      if (!r) return { text: `No weight changed in epoch ${epoch + 1}.`, ids: [], instructions: [] };
      const [layer] = r.param.split('.');
      const update = ins.find(
        (i) => i.kind === 'APPLY_UPDATE' && i.path.epoch === epoch && i.meta.param === r.param,
      );
      // The update first (it closes the epoch), then the readers in trace order.
      const ids = [...(update ? [update.id] : []), ...[...r.readers].sort((x, y) => x - y)];
      return {
        text: `In epoch ${epoch + 1}, the weight that changed most was element ${r.element + 1} of ${layer}’s weights: from ${r.before.toFixed(4)} to ${r.after.toFixed(4)}. Below: its update, and the ${r.readers.length} instructions that read this weight during the epoch.`,
        ids,
        instructions: pick(src, ids),
      };
    }
    case 'plateau': {
      let best: Instruction | null = null;
      let after = 0;
      const evals: Instruction[] = [];
      for (let e = 0; e <= last; e++) {
        const [a, b] = span(src, e);
        // EVAL_END closes each epoch: read the epoch's tail only.
        const tail = src.range(Math.max(a, b - 64), b).filter((i) => i.kind === 'EVAL_END');
        evals.push(...tail);
      }
      for (const ev of evals) {
        if (!best || ev.results.loss.data[0] < best.results.loss.data[0]) {
          best = ev;
          after = 0;
        } else after++;
      }
      if (!best) return { text: 'No evaluation was recorded.', ids: [], instructions: [] };
      const e = Number(best.path.epoch);
      return after === 0
        ? {
            text: `The training loss was still falling at the last recorded epoch (${(e + 1).toString()}): it never stopped decreasing.`,
            ids: [best.id],
            instructions: [best],
          }
        : {
            text: `The training loss was lowest after epoch ${e + 1} (${best.results.loss.data[0].toFixed(4)}); in the ${after} epochs after it, it never fell below that again.`,
            ids: [best.id],
            instructions: [best],
          };
    }
    case 'vanishing': {
      let hit: Instruction | null = null;
      scan(src, 0, src.length, (ins) => {
        if (ins.kind !== 'GRAD_ACCUMULATE' || !String(ins.meta.param).endsWith('.W')) return;
        if (largestMagnitude(ins) < 1e-4) {
          hit = ins;
          return false;
        }
      });
      const h = hit as Instruction | null;
      if (!h)
        return {
          text: 'No weight gradient fell below 10⁻⁴ in this run: every layer kept receiving a usable signal.',
          ids: [],
          instructions: [],
        };
      return {
        text: `The first time a layer’s whole weight gradient was below 10⁻⁴: ${String(h.meta.param).split('.')[0]}, in epoch ${Number(h.path.epoch) + 1}. Such tiny gradients barely change the weights.`,
        ids: [h.id],
        instructions: [h],
      };
    }
    case 'dead-relu': {
      // The same rule as deadRelus (diagnose.ts), read one chunk at a time.
      const seen = new Map<string, { last: number | null; from: number | null; fromEpoch: number | null }>();
      let lastEpochSeen = -1;
      scan(src, 0, src.length, (ins) => {
        if (ins.kind !== 'ACTIVATE' || ins.meta.fn !== 'relu' || ins.path.phase !== 'forward') return;
        lastEpochSeen = Number(ins.path.epoch);
        const out = ins.results.out.data;
        for (let u = 0; u < out.length; u++) {
          const k = `${ins.path.layer}#${u}`;
          const s = seen.get(k) ?? { last: null, from: null, fromEpoch: null };
          if (out[u] > 0) {
            s.last = ins.id;
            s.from = null;
            s.fromEpoch = null;
          } else if (s.from === null) {
            s.from = ins.id;
            s.fromEpoch = Number(ins.path.epoch);
          }
          seen.set(k, s);
        }
      });
      if (seen.size === 0)
        return {
          text: 'This network has no ReLU neurons, so none can switch off.',
          ids: [],
          instructions: [],
        };
      const dead = [...seen.entries()]
        .filter(([, s]) => s.from !== null && s.fromEpoch !== null && lastEpochSeen - s.fromEpoch >= 1)
        .map(([k, s]) => ({ k, from: s.from! }));
      if (dead.length === 0)
        return {
          text: 'No ReLU neuron switched off for good: every one still responds to some training example.',
          ids: [],
          instructions: [],
        };
      const ids = dead.map((d) => d.from).sort((x, y) => x - y);
      return {
        text: `${dead.length} ReLU neuron${dead.length === 1 ? '' : 's'} switched off and never responded again (${dead.map((d) => `${d.k.split('#')[0]} neuron ${Number(d.k.split('#')[1]) + 1}`).join(', ')}). Below: where each first gave 0 and stayed there.`,
        ids,
        instructions: pick(src, ids),
      };
    }
  }
}

/* ------------------------------------------------------------------ typed questions */

export type Interpreted =
  | { type: 'question'; question: QuestionId; epoch?: number; label: string }
  | { type: 'query'; query: TraceQuery; label: string };

const PHASE_WORDS: [RegExp, Phase][] = [
  [/\bforward\b/, 'forward'],
  [/\bbackward\b|\bbackprop|\bgradients?\b/, 'backward'],
  [/\bupdates?\b|\badjust/, 'update'],
  [/\bloss\b/, 'loss'],
  [/\beval/, 'eval'],
];

const KIND_WORDS: [RegExp, string, string][] = [
  [/\bactivat/, 'ACTIVATE', 'activations'],
  [/\bbias/, 'ADD_BIAS', 'adding the bias'],
  [/\bweighted sum|\bmatmul|\bmultipl/, 'MATMUL', 'weighted sums'],
  [/\bapply update|\bparameter update/, 'APPLY_UPDATE', 'applying the update'],
  [/\binputs?\b|\bload/, 'LOAD_INPUT', 'loading an example'],
];

/**
 * A typed question as a query or one of the diagnostic questions. Epochs are counted from 1 as on the page; layers
 * as "layer 2" or "output"; `layers` is the number of dense layers (hidden + output).
 */
export function interpret(raw: string, layers: number): Interpreted {
  const q = lower(raw.trim());
  const ep = /\bepoch\s*(\d+)/.exec(q);
  const epoch = ep ? Math.max(0, Number(ep[1]) - 1) : undefined;
  const inEpoch = epoch !== undefined ? ` in epoch ${epoch + 1}` : '';
  if (/largest loss|worst|hardest|biggest loss|highest loss/.test(q))
    return {
      type: 'question',
      question: 'largest-loss',
      epoch,
      label: `The example with the largest loss${inEpoch}`,
    };
  if (/changed most|most changed|biggest change|largest change/.test(q))
    return {
      type: 'question',
      question: 'most-changed',
      epoch,
      label: `The weight that changed most${inEpoch}`,
    };
  if (/stop(ped)? (improv|decreas|falling)|plateau|stall/.test(q))
    return { type: 'question', question: 'plateau', label: 'When the loss stopped decreasing' };
  if (/vanish|tiny gradient|small gradient/.test(q))
    return { type: 'question', question: 'vanishing', label: 'Where a gradient first became tiny' };
  if (/dead|inactive|switched off|never (fire|respond)/.test(q))
    return { type: 'question', question: 'dead-relu', label: 'ReLU neurons that switched off for good' };

  const query: TraceQuery = {};
  const words: string[] = [];
  if (epoch !== undefined) {
    query.epoch = epoch;
    words.push(`epoch ${epoch + 1}`);
  }
  const ly = /\blayer\s*(\d+)/.exec(q);
  if (ly && Number(ly[1]) >= 1 && Number(ly[1]) <= layers) {
    query.layer = `L${Number(ly[1])}`;
    words.push(`layer ${ly[1]}`);
  } else if (/\boutput\b/.test(q)) {
    query.layer = `L${layers}`;
    words.push('the output layer');
  }
  for (const [re, phase] of PHASE_WORDS)
    if (re.test(q)) {
      query.phase = phase;
      words.push(`the ${phase} stage`);
      break;
    }
  for (const [re, kind, name] of KIND_WORDS)
    if (re.test(q)) {
      query.kind = kind;
      words.push(name);
      break;
    }
  if (words.length === 0 && q) {
    query.text = raw.trim();
    words.push(`“${raw.trim()}”`);
  }
  return { type: 'query', query, label: `Instructions: ${words.join(', ') || 'all'}` };
}
