/**
 * The message protocol between the UI thread and the engine worker.
 *
 * All training, trace generation, recomputation and navigation run in the
 * worker (EngineHost); the UI only sends requests and renders replies, so the
 * main thread never blocks on computation. Tensors cross the boundary as
 * { __tensor, shape, data: Float64Array } and are rebuilt on arrival.
 */
import { Tensor } from '../tensor/tensor';
import type { Breakpoint, BreakHit } from '../npm/breakpoints';
import type { Granularity, TraceStatistics } from '../npm/stats';
import type { EpochSummary, ExecState } from '../npm/state';
import type { Instruction, Phase, TraceHeader } from '../npm/ir';
import type { TrainConfig } from './session';

/**
 * A held-out split for a synthetic dataset (Level 3, ADR-098): n more points drawn from the same generator with
 * another seed. The engine evaluates it after every epoch (EVAL_END's testLoss and testAccuracy) and never trains on it.
 */
export interface HeldOut {
  test?: { n: number; seed: number };
}

export type DatasetSpec =
  | { kind: 'xor' }
  | ({ kind: 'xorClusters'; n: number; seed: number; noise?: number } & HeldOut)
  | ({ kind: 'gaussians'; n: number; seed: number; separation?: number } & HeldOut)
  | ({ kind: 'circles'; n: number; seed: number } & HeldOut)
  | ({ kind: 'spiral'; n: number; classes: number; seed: number } & HeldOut)
  | ({ kind: 'line'; n: number; seed: number } & HeldOut)
  | { kind: 'bars'; n: number; size: number; seed: number }
  /**
   * Seeded sequences of T values in [−1, 1], one feature per step (Level 4, ADR-102), labelled 1 or 0:
   * 'sum': is the sum positive? (the whole sequence matters); 'first': is the first value positive? (a long-range
   * dependency: the answer is at the start, the prediction at the end).
   */
  | ({ kind: 'sequence'; task: 'sum' | 'first'; n: number; steps: number; seed: number } & HeldOut)
  /** The bars images flattened, with targets equal to the inputs: data for an autoencoder (Level 4). */
  | { kind: 'barsAutoencode'; n: number; size: number; seed: number }
  /** Given examples. `shape` (Level 4, ADR-100) gives each row's per-sample shape, e.g. [1, 5, 5] for an image. */
  | { kind: 'points'; xs: number[][]; ys: number[][]; name: string; shape?: number[] }
  /** A dataset the host was given in advance (large bundled assets, loaded lazily by the worker). */
  | { kind: 'asset'; name: string; trainPerClass?: number; testPerClass?: number };

export type Request =
  | { op: 'generate'; config: TrainConfig; dataset: DatasetSpec; budgetBytes?: number }
  | { op: 'range'; from: number; to: number }
  | { op: 'advance'; cursor: number; granularity: Granularity; direction: 1 | -1; breakpoints: Breakpoint[] }
  | { op: 'jump'; cursor: number }
  | { op: 'runToBreakpoint'; cursor: number; breakpoints: Breakpoint[] }
  | { op: 'epochSummaries' }
  /** Values of the given parameters after every update up to the cursor (for trajectories of small models). */
  | { op: 'paramHistory'; params: string[]; cursor: number }
  /** Trains each configuration on the dataset (no trace) and reports per-epoch evaluation loss. */
  | { op: 'compareRuns'; configs: TrainConfig[]; dataset: DatasetSpec }
  | { op: 'statistics' }
  /** The standard figure set at the cursor (built by the app's worker from src/export, outside the core). */
  | {
      op: 'figures';
      cursor: number;
      mode: 'colour' | 'greyscale' | 'highContrast';
      captions?: Record<string, string>;
    }
  /**
   * A page of the instructions matching a query, and how many match in all, scanned next to the trace (built by the
   * app's worker, src/views/trace/scan).
   */
  | { op: 'query'; query: TraceQuery; offset?: number; limit?: number }
  /** A diagnostic question answered from the trace (built by the app's worker, src/views/trace/scan). */
  | { op: 'ask'; question: QuestionId; epoch?: number }
  /** The instructions with these ids, e.g. a page of the evidence behind an answer. */
  | { op: 'pick'; ids: number[] };

/** A structural and text filter over a trace (src/views/trace/scan.ts). */
export interface TraceQuery {
  kind?: string;
  layer?: string;
  phase?: Phase;
  epoch?: number;
  /** Words to find in an instruction's kind or recorded formula (case-insensitive). */
  text?: string;
}
export type QuestionId = 'largest-loss' | 'most-changed' | 'plateau' | 'vanishing' | 'dead-relu';
export interface TraceAnswer {
  text: string;
  /** Recorded instructions that justify the answer, in trace order. */
  ids: number[];
  /** The first of them (up to 50); the rest are read with `pick`. */
  instructions: Instruction[];
}

export type { EpochSummary } from '../npm/state';

export type Reply =
  | { op: 'generate'; header: TraceHeader; length: number; generationMs: number }
  | { op: 'range'; instructions: Instruction[] }
  | {
      op: 'move';
      cursor: number;
      state: ExecState;
      hit: BreakHit | null;
      /** Values referenced by the current instruction, keyed "ref.slot", so explanations need no further round trip. */
      operands: Record<string, Tensor>;
    }
  | { op: 'epochSummaries'; summaries: EpochSummary[] }
  | { op: 'paramHistory'; points: { id: number; values: number[] }[] }
  | { op: 'compareRuns'; runs: ComparedRun[] }
  | { op: 'statistics'; statistics: TraceStatistics; generationMs: number }
  | { op: 'figures'; figures: { id: string; title: string; caption: string; svg: string; csv: string }[] }
  | { op: 'query'; instructions: Instruction[]; total: number; offset: number }
  | { op: 'ask'; answer: TraceAnswer }
  | { op: 'pick'; instructions: Instruction[] };

export interface ComparedRun {
  lr: number;
  /** Evaluation loss after each epoch. */
  losses: number[];
  /** First element of the first parameter after each epoch (shows overshooting). */
  weights: number[];
  diverged: boolean;
  /** Held-out loss after each epoch, when the dataset has a held-out split (ADR-098). */
  testLosses?: number[];
}

/**
 * Classifies a learning rate from its run, relative to the best run in the
 * comparison: divergent (loss grew or became non-finite), too large (the
 * weight overshoots back and forth), too small (final loss ≥ 10× the best
 * run's), or good.
 */
export function lrVerdict(
  run: ComparedRun,
  all: ComparedRun[],
): 'divergent' | 'too large' | 'too small' | 'good' {
  const l = run.losses;
  if (run.diverged || !Number.isFinite(l.at(-1)!) || l.at(-1)! > l[0]) return 'divergent';
  const d = run.weights.slice(1).map((w, k) => w - run.weights[k]);
  const flips = d.slice(1).filter((x, k) => Math.sign(x) !== Math.sign(d[k]) && x !== 0).length;
  if (d.length > 2 && flips / (d.length - 1) > 0.3) return 'too large';
  const best = Math.min(
    ...all.filter((r) => !r.diverged && Number.isFinite(r.losses.at(-1)!)).map((r) => r.losses.at(-1)!),
  );
  if (l.at(-1)! >= 10 * best) return 'too small';
  return 'good';
}

export interface Envelope<T> {
  id: number;
  body: T;
}
export interface ErrorReply {
  id: number;
  error: string;
}

/** Replaces every Tensor in a value with a cloneable record (structured clone drops class prototypes). */
export function toWire(v: unknown): unknown {
  if (v instanceof Tensor) return { __tensor: true, shape: [...v.shape], data: v.data };
  if (Array.isArray(v)) return v.map(toWire);
  if (v && typeof v === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(v)) out[k] = toWire(x);
    return out;
  }
  return v;
}

export function fromWire<T>(v: unknown): T {
  const walk = (x: unknown): unknown => {
    if (Array.isArray(x)) return x.map(walk);
    if (x && typeof x === 'object') {
      const o = x as Record<string, unknown>;
      if (o.__tensor) return Tensor.from(o.shape as number[], o.data as Float64Array);
      const out: Record<string, unknown> = {};
      for (const [k, y] of Object.entries(o)) out[k] = walk(y);
      return out;
    }
    return x;
  };
  return walk(v) as T;
}
