/**
 * The execution trace of the learner's own network, beneath the workspace (ADR-139).
 *
 * The trace is the engine's complete record of the run: every instruction of every epoch — each example's forward
 * pass, its loss, its backward pass, then the averaged gradients and Adam's update of every parameter. It is recorded
 * in the engine worker, on request, by training the same configuration on the same training points from the same
 * seed; before anything is shown, the recorded parameters at the end are checked against the network on the page, so
 * the trace and the network can never describe different runs.
 *
 * Nothing here is a summary: the list shows recorded instructions; queries, search and questions run over the whole
 * trace in the worker (src/views/trace/scan.ts) and return the instructions that answer them. Selecting one asks the
 * engine for the exact state at that instruction (`jump`), and the workspace shows that state: the network's
 * parameters at that moment, the followed example's values as far as it has been computed, the boundary, and where
 * in the epoch the instruction sits.
 */
import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import type { EngineClient } from '../../ui/engineClient';
import type { Instruction, Phase } from '../../core/npm/ir';
import type { ExecState } from '../../core/npm/state';
import type { QuestionId, TraceAnswer, TraceQuery } from '../../core/engine/protocol';
import { createEngine } from '../trace/engine';
import { fmt } from './Inspector';
import type { Experiment } from './net';

/** The instruction selected in the trace and the engine's exact state there. */
export interface TraceView {
  ins: Instruction;
  state: ExecState;
  /** Instructions in the whole trace. */
  total: number;
  /** First instruction of every epoch, plus the end. */
  epochStarts: number[];
  /** Training examples per epoch. */
  batch: number;
}

/** Instructions a recording may hold before it is refused as too long to keep in the browser. */
const MAX_INSTRUCTIONS = 6_000_000;
/** Instructions per page of results. */
export const PAGE = 50;

const PHASES: { id: Phase; name: string }[] = [
  { id: 'init', name: 'Starting values' },
  { id: 'forward', name: 'Forward pass' },
  { id: 'loss', name: 'Loss' },
  { id: 'backward', name: 'Backward pass' },
  { id: 'update', name: 'Update' },
  { id: 'eval', name: 'Evaluation' },
  { id: 'control', name: 'Epoch boundaries' },
];
const phaseName = (p: Phase) => PHASES.find((x) => x.id === p)?.name ?? p;

const KINDS: { id: string; name: string }[] = [
  { id: 'INIT_PARAM', name: 'Starting value' },
  { id: 'EPOCH_BEGIN', name: 'Epoch begins' },
  { id: 'LOAD_INPUT', name: 'Load an example' },
  { id: 'MATMUL', name: 'Weighted sum' },
  { id: 'ADD_BIAS', name: 'Add the bias' },
  { id: 'ACTIVATE', name: 'Activation' },
  { id: 'COMPUTE_LOSS', name: 'Loss of an example' },
  { id: 'GRAD_INIT', name: 'Start of the backward pass' },
  { id: 'GRAD_ACTIVATE', name: 'Gradient through the activation' },
  { id: 'GRAD_MATMUL_W', name: 'Gradient of the weights' },
  { id: 'GRAD_BIAS', name: 'Gradient of the biases' },
  { id: 'GRAD_MATMUL_X', name: 'Gradient to the previous layer' },
  { id: 'LOSS_REDUCE', name: 'Average loss' },
  { id: 'GRAD_ACCUMULATE', name: 'Average gradient' },
  { id: 'OPTIMIZER_STATE', name: 'Adam’s running averages' },
  { id: 'COMPUTE_UPDATE', name: 'Size of the change' },
  { id: 'APPLY_UPDATE', name: 'Apply the change' },
  { id: 'EVAL_END', name: 'Training loss of the epoch' },
];

/** What an instruction does, in plain words. */
const EXPLAIN: Record<string, string> = {
  INIT_PARAM: 'A starting value for these parameters, drawn at random before any training.',
  EPOCH_BEGIN: 'An epoch begins: every training example will now go through the network once.',
  BATCH_BEGIN: 'The examples of this pass are taken together; the parameters change once, at the end.',
  LOAD_INPUT: 'One training example enters the network: its two coordinates become the inputs.',
  MATMUL: 'Each neuron of this layer adds up its inputs, each multiplied by the weight of its connection.',
  ADD_BIAS: 'Each neuron adds its bias to that sum. The result is the neuron’s input z.',
  ACTIVATE: 'Each neuron applies its activation to z. The result a is what the neuron passes on.',
  FORWARD_LAYER_END: 'This layer’s outputs are ready for the next layer.',
  COMPUTE_LOSS: 'The loss measures how far the prediction is from the example’s true group.',
  GRAD_INIT: 'The backward pass starts: how the loss changes as the prediction changes.',
  GRAD_ACTIVATE: 'The gradient passes back through the activation, using its slope at z.',
  GRAD_BIAS: 'How the loss would change if each bias of this layer changed, for this example.',
  GRAD_MATMUL_W: 'How the loss would change if each weight of this layer changed, for this example.',
  GRAD_MATMUL_X: 'The gradient is passed back to the previous layer’s outputs.',
  BACKWARD_LAYER_END: 'The backward pass has finished this layer.',
  LOSS_REDUCE: 'The losses of all the training examples are averaged.',
  GRAD_ACCUMULATE: 'The gradients from all the training examples are averaged.',
  OPTIMIZER_STATE: 'The optimiser (Adam) updates its running averages of the gradient.',
  COMPUTE_UPDATE: 'Adam works out how much to change each parameter, scaled by the learning rate.',
  APPLY_UPDATE: 'The parameters change. This is the moment the network learns.',
  BATCH_END: 'The update for this pass is complete.',
  EVAL_BEGIN: 'The updated network is evaluated on all the training examples.',
  EVAL_END: 'The evaluation is complete: this is the training loss shown for the epoch.',
  EPOCH_END: 'The epoch is complete.',
};

const layerName = (l: string | null, layers: number) =>
  l === null ? null : Number(l.slice(1)) === layers ? 'output layer' : `layer ${l.slice(1)}`;

/** Where an instruction sits, in words: epoch, example, stage and layer. */
export function position(ins: Instruction, layers: number, batch: number): string {
  const p = ins.path;
  const parts: string[] = [];
  if (p.epoch === null) parts.push('Before training');
  else parts.push(`Epoch ${p.epoch + 1}`);
  if (p.sample !== null) parts.push(`example ${p.sample + 1} of ${batch}`);
  parts.push(phaseName(p.phase).toLowerCase());
  const ln = layerName(p.layer, layers);
  if (ln) parts.push(ln);
  return parts.join(' · ');
}

/** A recorded result, briefly: its values when there are a few, otherwise its size and largest value. */
function brief(t: { readonly shape: readonly number[]; readonly data: ArrayLike<number> }): string {
  const n = t.data.length;
  if (n === 0) return '—';
  if (n <= 6) {
    const v = Array.from(t.data, (x) => fmt(x));
    return n === 1 ? v[0] : `[${v.join(', ')}]`;
  }
  let m = 0;
  for (let i = 0; i < n; i++) if (Math.abs(t.data[i]) > Math.abs(m)) m = t.data[i];
  return `${t.shape.join(' × ')} values, largest ${fmt(m)}`;
}

type Status =
  | { s: 'idle' }
  | { s: 'recording' }
  | { s: 'ready'; key: string; total: number; epochStarts: number[]; epochs: number; ms: number }
  | { s: 'error'; why: string };

/** One page of results: of a query (every instruction matching the filters) or of an answer's evidence. */
interface ListState {
  title: string;
  /** The instructions on this page. */
  instructions: Instruction[];
  /** Matching instructions in all. */
  total: number;
  /** Index (among the matches) of the first instruction on this page. */
  offset: number;
  query?: TraceQuery;
  answer?: TraceAnswer;
}

export interface TracePanelProps {
  exp: Experiment;
  /** Epochs this network has trained. */
  updates: number;
  /** Training is running: recording and selecting wait. */
  busy: boolean;
  /** The instruction the workspace shows, if any. */
  view: TraceView | null;
  onOpen: (v: TraceView) => void;
  onLatest: () => void;
  /** Brings the workspace's view of the selected instruction into sight. */
  onShow: () => void;
}

export function TracePanel({ exp, updates, busy, view, onOpen, onLatest, onShow }: TracePanelProps) {
  const current = view?.ins.id ?? null;
  const engine = useRef<EngineClient | null>(null);
  const [status, setStatus] = useState<Status>({ s: 'idle' });
  const [list, setList] = useState<ListState | null>(null);
  const [epoch, setEpoch] = useState<string>('');
  const [layer, setLayer] = useState<string>('');
  const [phase, setPhase] = useState<string>('');
  const [kind, setKind] = useState<string>('');
  const [text, setText] = useState('');
  const [working, setWorking] = useState(false);
  /** Each request is numbered; a reply to an older one is dropped, so a slow reply never replaces newer results. */
  const seq = useRef(0);
  const layers = exp.hidden.length + 1;
  const batch = exp.pts.train.length;
  const key = `${exp.seed}:${exp.hidden.map((l) => `${l.units}${l.act}`).join('-')}:${exp.lr}`;
  const ready = status.s === 'ready' && status.key === key ? status : null;
  const stale = ready !== null && ready.epochs !== updates;

  useEffect(
    () => () => {
      engine.current?.dispose();
      engine.current = null;
    },
    [],
  );
  // A different network: what was recorded no longer describes it.
  useEffect(() => {
    seq.current++;
    setList(null);
  }, [key]);

  const client = () => (engine.current ??= createEngine());

  const record = async () => {
    const perEpoch = batch * (12 * layers + 4) + 8 * layers + 12;
    if (updates * perEpoch > MAX_INSTRUCTIONS) {
      setStatus({
        s: 'error',
        why: `This run is too long to record here: ${updates} epochs of this network would be about ${Math.round((updates * perEpoch) / 1e6)} million instructions. Record a shorter run (Start over, then train for fewer epochs) to explore its trace.`,
      });
      return;
    }
    setStatus({ s: 'recording' });
    seq.current++;
    setList(null);
    try {
      const c = client();
      const rows = exp.pts.train;
      const g = await c.request<'generate'>({
        op: 'generate',
        config: { ...exp.config(), epochs: updates },
        dataset: {
          kind: 'points',
          name: exp.pts.data.name,
          xs: rows.map((i) => [...exp.pts.xs[i]]),
          ys: rows.map((i) => [exp.pts.ys[i]]),
        },
      });
      // The recorded run must end exactly where the network on the page is.
      const end = await c.request<'move'>({ op: 'jump', cursor: g.length - 1 });
      const mine = exp.at(updates).weights;
      const same = Object.entries(end.state.params).every(([k, v]) => {
        const w = mine.get(k);
        return !!w && w.data.length === v.value.data.length && w.data.every((x, i) => x === v.value.data[i]);
      });
      if (!same) {
        setStatus({
          s: 'error',
          why: 'The recorded trace did not reproduce this network exactly, so it is not shown.',
        });
        return;
      }
      setStatus({
        s: 'ready',
        key,
        total: g.length,
        epochStarts: g.header.epochStarts,
        epochs: updates,
        ms: g.generationMs,
      });
      setEpoch('');
      setLayer('');
      setPhase('');
      setKind('');
      setText('');
    } catch (e) {
      setStatus({ s: 'error', why: e instanceof Error ? e.message : String(e) });
    }
  };

  const open = async (id: number) => {
    if (!ready || busy) return;
    const m = await client().request<'move'>({
      op: 'jump',
      cursor: Math.max(0, Math.min(ready.total - 1, id)),
    });
    if (!m.state.current) return;
    onOpen({
      ins: m.state.current,
      state: m.state,
      total: ready.total,
      epochStarts: ready.epochStarts,
      batch,
    });
  };

  /** Sends a request and applies its reply only if no newer request has been made meanwhile. */
  const fetchList = async (make: () => Promise<ListState>) => {
    if (!ready) return;
    const n = ++seq.current;
    setWorking(true);
    try {
      const l = await make();
      if (n === seq.current) setList(l);
    } finally {
      if (n === seq.current) setWorking(false);
    }
  };

  /** A page of the matches of `q` (all of them, a page at a time). */
  const showQuery = (q: TraceQuery, title: string, offset: number) =>
    fetchList(async () => {
      const r = await client().request<'query'>({ op: 'query', query: q, offset, limit: PAGE });
      return { title, instructions: r.instructions, total: r.total, offset: r.offset, query: q };
    });

  /** A page of the instructions an answer rests on. */
  const showEvidence = (answer: TraceAnswer, title: string, offset: number) =>
    fetchList(async () => {
      const ids = answer.ids.slice(offset, offset + PAGE);
      const instructions =
        offset === 0 && answer.instructions.length >= ids.length
          ? answer.instructions.slice(0, ids.length)
          : (await client().request<'pick'>({ op: 'pick', ids })).instructions;
      return { title, instructions, total: answer.ids.length, offset, answer };
    });

  const runQuestion = (qid: QuestionId, title: string, ep?: number) =>
    fetchList(async () => {
      const r = await client().request<'ask'>({ op: 'ask', question: qid, epoch: ep });
      const ids = r.answer.ids.slice(0, PAGE);
      return {
        title,
        instructions: r.answer.instructions.slice(0, ids.length),
        total: r.answer.ids.length,
        offset: 0,
        answer: r.answer,
      };
    });

  const goTo = (offset: number) => {
    if (!list) return;
    const o = Math.max(0, Math.min(offset, Math.max(0, list.total - 1)));
    const start = o - (o % PAGE);
    if (list.answer) void showEvidence(list.answer, list.title, start);
    else if (list.query) void showQuery(list.query, list.title, start);
  };

  const filters = (): TraceQuery => {
    const q: TraceQuery = {};
    if (epoch !== '') q.epoch = Number(epoch);
    if (layer !== '') q.layer = layer;
    if (phase !== '') q.phase = phase as Phase;
    if (kind !== '') q.kind = kind;
    if (text.trim()) q.text = text.trim();
    return q;
  };
  /** A filter changed: results for the old filters are no longer what the form describes, so they are cleared. */
  const change = (set: (v: string) => void) => (v: string) => {
    set(v);
    seq.current++;
    setWorking(false);
    setList(null);
  };
  const search = (ev: FormEvent) => {
    ev.preventDefault();
    const q = filters();
    const words = [
      q.epoch !== undefined ? `epoch ${q.epoch + 1}` : null,
      q.layer ? layerName(q.layer, layers) : null,
      q.phase ? phaseName(q.phase).toLowerCase() : null,
      q.kind ? (KINDS.find((k) => k.id === q.kind)?.name.toLowerCase() ?? q.kind) : null,
      q.text ? `containing “${q.text}”` : null,
    ].filter(Boolean);
    void showQuery(q, words.length ? `Instructions: ${words.join(' · ')}` : 'All instructions', 0);
  };

  const qEpoch = epoch === '' ? undefined : Number(epoch);
  const inEpoch = qEpoch === undefined ? ' (last epoch)' : ` in epoch ${qEpoch + 1}`;
  const questions = useMemo(() => {
    const qs: { id: QuestionId; label: string; epochal: boolean }[] = [
      { id: 'largest-loss', label: 'Which example had the largest loss?', epochal: true },
      { id: 'most-changed', label: 'Which weight changed most?', epochal: true },
      { id: 'plateau', label: 'When did the loss stop decreasing?', epochal: false },
      { id: 'vanishing', label: 'Did a gradient become tiny?', epochal: false },
    ];
    if (exp.hidden.some((l) => l.act === 'relu'))
      qs.push({ id: 'dead-relu', label: 'Did a ReLU neuron switch off?', epochal: false });
    return qs;
  }, [exp]);

  const epochs = ready?.epochs ?? 0;

  return (
    <section
      className="fx-trace"
      aria-labelledby="fx-trace-h"
      data-value="fx-trace"
      data-status={ready ? (stale ? 'stale' : 'ready') : status.s}
    >
      <div className="fx-trace-head">
        <div>
          <h2 id="fx-trace-h">Execution trace</h2>
          <p className="p21-hint">
            Every calculation your network made while training, in order: each example’s forward pass, its
            loss and backward pass, then the update of every weight and bias. Select an instruction to see the
            network exactly as it was at that moment.
          </p>
        </div>
        {current !== null && (
          <button type="button" className="lv-btn" data-control="fx-trace-latest" onClick={onLatest}>
            Return to latest
          </button>
        )}
      </div>

      {updates === 0 ? (
        <p className="fx-trace-empty" data-value="fx-trace-empty">
          Train the network first: the trace records what happens during training.
        </p>
      ) : !ready || stale ? (
        <div className="fx-trace-record">
          <button
            type="button"
            className="lv-btn lv-btn-primary"
            data-control="fx-trace-record"
            disabled={busy || status.s === 'recording'}
            onClick={() => void record()}
          >
            {status.s === 'recording'
              ? 'Recording…'
              : stale
                ? `Record again (${updates} epochs)`
                : `Record the trace of this run (${updates} ${updates === 1 ? 'epoch' : 'epochs'})`}
          </button>
          <p className="p21-hint" aria-live="polite" data-value="fx-trace-note">
            {status.s === 'recording'
              ? 'The engine is replaying your run instruction by instruction…'
              : stale
                ? `The recorded trace covers ${ready.epochs} ${ready.epochs === 1 ? 'epoch' : 'epochs'}; your network has now trained ${updates}.`
                : busy
                  ? 'Recording waits until training stops.'
                  : 'The engine replays your run from the same starting values, so the trace matches your network exactly.'}
          </p>
          {status.s === 'error' && (
            <p className="fx-limit" role="alert" data-value="fx-trace-error">
              {status.why}
            </p>
          )}
        </div>
      ) : null}

      {ready && !stale && (
        <>
          <p className="p21-hint" data-value="fx-trace-size" data-total={ready.total}>
            {ready.total.toLocaleString('en')} instructions over {ready.epochs}{' '}
            {ready.epochs === 1 ? 'epoch' : 'epochs'} — about{' '}
            {Math.round((ready.epochStarts[ready.epochs] - ready.epochStarts[ready.epochs - 1]) / 10) * 10}{' '}
            per epoch for {batch} training examples.
          </p>
          <form className="fx-trace-filters" onSubmit={search} data-value="fx-trace-filters">
            <label>
              <span>Epoch</span>
              <select
                value={epoch}
                onChange={(e) => change(setEpoch)(e.target.value)}
                data-control="fx-trace-epoch"
              >
                <option value="">All epochs</option>
                {Array.from({ length: epochs }, (_, i) => (
                  <option key={i} value={i}>
                    Epoch {i + 1}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Layer</span>
              <select
                value={layer}
                onChange={(e) => change(setLayer)(e.target.value)}
                data-control="fx-trace-layer"
              >
                <option value="">All layers</option>
                {Array.from({ length: layers }, (_, i) => (
                  <option key={i} value={`L${i + 1}`}>
                    {i + 1 === layers ? 'Output layer' : `Layer ${i + 1}`}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Stage</span>
              <select
                value={phase}
                onChange={(e) => change(setPhase)(e.target.value)}
                data-control="fx-trace-phase"
              >
                <option value="">All stages</option>
                {PHASES.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Operation</span>
              <select
                value={kind}
                onChange={(e) => change(setKind)(e.target.value)}
                data-control="fx-trace-kind"
              >
                <option value="">All operations</option>
                {KINDS.map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="fx-trace-search">
              <span>Search</span>
              <input
                type="search"
                value={text}
                placeholder="e.g. tanh, ∂ℓ, W²"
                onChange={(e) => change(setText)(e.target.value)}
                data-control="fx-trace-text"
              />
            </label>
            <button type="submit" className="lv-btn" data-control="fx-trace-show" disabled={working}>
              Show instructions
            </button>
          </form>

          <div className="fx-trace-questions" role="group" aria-label="Questions about this run">
            <span className="fx-data-label">
              Questions{qEpoch === undefined ? '' : ` (epoch ${qEpoch + 1})`}
            </span>
            {questions.map((q) => (
              <button
                key={q.id}
                type="button"
                className="lv-btn p22-btn-sm"
                data-control={`fx-trace-q:${q.id}`}
                disabled={working}
                onClick={() =>
                  void runQuestion(q.id, q.label + (q.epochal ? inEpoch : ''), q.epochal ? qEpoch : undefined)
                }
              >
                {q.label}
              </button>
            ))}
          </div>

          {view && (
            <TraceStep
              view={view}
              layers={layers}
              busy={busy}
              onStep={(id) => void open(id)}
              onShow={onShow}
            />
          )}

          {list && (
            <div
              className="fx-trace-results"
              data-value="fx-trace-results"
              data-total={list.total}
              data-offset={list.offset}
              aria-busy={working}
            >
              <h3>{list.title}</h3>
              {list.answer && (
                <p className="fx-trace-answer" data-value="fx-trace-answer">
                  {list.answer.text}
                </p>
              )}
              <p className="p21-hint" data-value="fx-trace-count" aria-live="polite">
                {countText(list, ready.total)}
              </p>
              {list.total > PAGE && <Pager list={list} working={working} goTo={goTo} />}
              {list.instructions.length > 0 && (
                <ol className="fx-trace-list" start={list.offset + 1}>
                  {list.instructions.map((ins) => (
                    <li key={ins.id}>
                      <button
                        type="button"
                        className="fx-trace-ins"
                        aria-current={current === ins.id ? 'true' : undefined}
                        disabled={busy}
                        data-control="fx-trace-ins"
                        data-id={ins.id}
                        onClick={() => void open(ins.id)}
                      >
                        <span className="fx-trace-pos">{position(ins, layers, batch)}</span>
                        <span className="fx-trace-sym">{ins.symbolic}</span>
                      </button>
                    </li>
                  ))}
                </ol>
              )}
            </div>
          )}
        </>
      )}
    </section>
  );
}

const n = (x: number) => x.toLocaleString('en');

/** What the list shows, against what matches and what the whole run holds. */
export function countText(
  l: Pick<ListState, 'total' | 'offset' | 'instructions' | 'answer'>,
  runTotal: number,
): string {
  const what = l.answer ? 'instructions behind this answer' : 'matching instructions';
  if (l.total === 0)
    return l.answer
      ? 'No instruction is linked to this answer.'
      : `No instruction matches these filters (the run has ${n(runTotal)}). Change or clear a filter.`;
  const shown = `Showing ${n(l.offset + 1)}–${n(l.offset + l.instructions.length)} of ${n(l.total)} ${what}`;
  return l.answer || l.total === runTotal ? `${shown}.` : `${shown} · ${n(runTotal)} in the whole run.`;
}

function Pager({
  list,
  working,
  goTo,
}: {
  list: ListState;
  working: boolean;
  goTo: (offset: number) => void;
}) {
  const pages = Math.ceil(list.total / PAGE);
  const page = Math.floor(list.offset / PAGE) + 1;
  const [draft, setDraft] = useState('');
  useEffect(() => setDraft(String(page)), [page]);
  const go = (ev: FormEvent) => {
    ev.preventDefault();
    const p = Math.round(Number(draft));
    if (Number.isFinite(p)) goTo((Math.max(1, Math.min(pages, p)) - 1) * PAGE);
  };
  return (
    <form className="fx-trace-pager" onSubmit={go} data-value="fx-trace-pager" aria-label="Pages of results">
      <button
        type="button"
        className="lv-btn p22-btn-sm"
        data-control="fx-trace-first-page"
        disabled={page === 1 || working}
        onClick={() => goTo(0)}
      >
        First
      </button>
      <button
        type="button"
        className="lv-btn p22-btn-sm"
        data-control="fx-trace-prev-page"
        disabled={page === 1 || working}
        onClick={() => goTo(list.offset - PAGE)}
      >
        Previous
      </button>
      <label className="fx-trace-page">
        Page{' '}
        <input
          type="number"
          min={1}
          max={pages}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          data-control="fx-trace-page"
          aria-label={`Page number, 1 to ${pages}`}
        />{' '}
        of {n(pages)}
      </label>
      <button type="submit" className="lv-btn p22-btn-sm" data-control="fx-trace-go" disabled={working}>
        Go
      </button>
      <button
        type="button"
        className="lv-btn p22-btn-sm"
        data-control="fx-trace-next-page"
        disabled={page === pages || working}
        onClick={() => goTo(list.offset + PAGE)}
      >
        Next
      </button>
      <button
        type="button"
        className="lv-btn p22-btn-sm"
        data-control="fx-trace-last-page"
        disabled={page === pages || working}
        onClick={() => goTo((pages - 1) * PAGE)}
      >
        Last
      </button>
    </form>
  );
}

/** The selected instruction: what it computes, its recorded results, and where it sits in the run. */
export function TraceStep({
  view,
  layers,
  onStep,
  onShow,
  busy,
}: {
  view: TraceView;
  layers: number;
  onStep: (id: number) => void;
  onShow: () => void;
  busy: boolean;
}) {
  const { ins, total, epochStarts, batch } = view;
  const e = ins.path.epoch;
  const inEpoch =
    e === null
      ? `instruction ${ins.id + 1} of ${epochStarts[0]} before training`
      : `step ${(ins.id - epochStarts[e] + 1).toLocaleString('en')} of ${(epochStarts[e + 1] - epochStarts[e]).toLocaleString('en')} in epoch ${e + 1}`;
  const results = Object.entries(ins.results);
  return (
    <div className="fx-step" data-value="fx-trace-step" data-id={ins.id} data-kind={ins.kind}>
      <p className="fx-step-pos" data-value="fx-trace-position">
        <b>{position(ins, layers, batch)}</b>
        <span className="fx-muted">
          {' '}
          · {inEpoch} · instruction {(ins.id + 1).toLocaleString('en')} of {total.toLocaleString('en')}
        </span>
      </p>
      <p className="fx-step-sym" data-value="fx-trace-symbolic">
        {ins.symbolic}
      </p>
      {EXPLAIN[ins.kind] && <p className="fx-step-why">{EXPLAIN[ins.kind]}</p>}
      {results.length > 0 && (
        <p className="fx-step-res" data-value="fx-trace-results-values">
          {results.map(([k, t], i) => (
            <span key={k}>
              {i > 0 && ' · '}
              {k} = <span className="fx-num">{brief(t)}</span>
            </span>
          ))}
        </p>
      )}
      <div className="fx-step-nav">
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          data-control="fx-trace-step-prev"
          disabled={busy || ins.id === 0}
          onClick={() => onStep(ins.id - 1)}
        >
          Previous instruction
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          data-control="fx-trace-step-next"
          disabled={busy || ins.id >= total - 1}
          onClick={() => onStep(ins.id + 1)}
        >
          Next instruction
        </button>
        <button type="button" className="fx-link" data-control="fx-trace-show-net" onClick={onShow}>
          See the network at this moment
        </button>
      </div>
    </div>
  );
}
