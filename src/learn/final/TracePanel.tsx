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
import { interpret } from '../../views/trace/scan';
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
/** Instructions per page when browsing the complete trace. */
const PAGE = 100;
/** Matches listed per query (the total is always counted). */
const LIMIT = 200;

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
  { id: 'LOAD_INPUT', name: 'Load an example' },
  { id: 'MATMUL', name: 'Weighted sum' },
  { id: 'ADD_BIAS', name: 'Add the bias' },
  { id: 'ACTIVATE', name: 'Activation' },
  { id: 'COMPUTE_LOSS', name: 'Loss of an example' },
  { id: 'GRAD_ACTIVATE', name: 'Gradient through the activation' },
  { id: 'GRAD_MATMUL_W', name: 'Gradient of the weights' },
  { id: 'GRAD_BIAS', name: 'Gradient of the biases' },
  { id: 'GRAD_ACCUMULATE', name: 'Average gradient' },
  { id: 'COMPUTE_UPDATE', name: 'Size of the change' },
  { id: 'APPLY_UPDATE', name: 'Apply the change' },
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

interface ListState {
  title: string;
  instructions: Instruction[];
  /** Matches in all (for a query), or the trace length (for browsing). */
  total: number;
  /** Browsing the complete trace: the first id shown. */
  from?: number;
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
  const [question, setQuestion] = useState('');
  const [note, setNote] = useState('');
  const [working, setWorking] = useState(false);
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
    setList(null);
    setNote('');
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
    setList(null);
    setNote('');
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

  const browse = async (from: number) => {
    if (!ready) return;
    const a = Math.max(0, Math.min(from, ready.total - 1));
    setWorking(true);
    const r = await client().request<'range'>({ op: 'range', from: a, to: Math.min(ready.total, a + PAGE) });
    setWorking(false);
    setList({ title: 'The complete trace', instructions: r.instructions, total: ready.total, from: a });
  };

  const runQuery = async (q: TraceQuery, title: string) => {
    if (!ready) return;
    setWorking(true);
    const r = await client().request<'query'>({ op: 'query', query: q, limit: LIMIT });
    setWorking(false);
    setList({ title, instructions: r.instructions, total: r.total });
  };

  const runQuestion = async (qid: QuestionId, title: string, ep?: number) => {
    if (!ready) return;
    setWorking(true);
    const r = await client().request<'ask'>({ op: 'ask', question: qid, epoch: ep });
    setWorking(false);
    setList({ title, instructions: r.answer.instructions, total: r.answer.ids.length, answer: r.answer });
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
  const search = (ev: FormEvent) => {
    ev.preventDefault();
    const q = filters();
    if (Object.keys(q).length === 0) return void browse(0);
    if (Object.keys(q).length === 1 && q.epoch !== undefined && ready)
      return void browse(ready.epochStarts[q.epoch]);
    const words = [
      q.epoch !== undefined ? `epoch ${q.epoch + 1}` : null,
      q.layer ? layerName(q.layer, layers) : null,
      q.phase ? phaseName(q.phase).toLowerCase() : null,
      q.kind ? (KINDS.find((k) => k.id === q.kind)?.name.toLowerCase() ?? q.kind) : null,
      q.text ? `“${q.text}”` : null,
    ].filter(Boolean);
    void runQuery(q, `Instructions: ${words.join(', ')}`);
  };
  const askFree = (ev: FormEvent) => {
    ev.preventDefault();
    if (!question.trim()) return;
    const r = interpret(question, layers);
    setNote(`Understood as: ${r.label}.`);
    if (r.type === 'question') void runQuestion(r.question, r.label, r.epoch);
    else void runQuery(r.query, r.label);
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
              <select value={epoch} onChange={(e) => setEpoch(e.target.value)} data-control="fx-trace-epoch">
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
              <select value={layer} onChange={(e) => setLayer(e.target.value)} data-control="fx-trace-layer">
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
              <select value={phase} onChange={(e) => setPhase(e.target.value)} data-control="fx-trace-phase">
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
              <select value={kind} onChange={(e) => setKind(e.target.value)} data-control="fx-trace-kind">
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
                onChange={(e) => setText(e.target.value)}
                data-control="fx-trace-text"
              />
            </label>
            <button type="submit" className="lv-btn" data-control="fx-trace-show" disabled={working}>
              Show instructions
            </button>
          </form>

          <div className="fx-trace-ask">
            <div className="fx-trace-questions" role="group" aria-label="Questions about this run">
              {questions.map((q) => (
                <button
                  key={q.id}
                  type="button"
                  className="lv-btn p22-btn-sm"
                  data-control={`fx-trace-q:${q.id}`}
                  disabled={working}
                  onClick={() => {
                    setNote('');
                    void runQuestion(
                      q.id,
                      q.label + (q.epochal ? inEpoch : ''),
                      q.epochal ? qEpoch : undefined,
                    );
                  }}
                >
                  {q.label}
                </button>
              ))}
            </div>
            <form className="fx-trace-free" onSubmit={askFree}>
              <label htmlFor="fx-trace-question" className="fx-data-label">
                Ask about the trace
              </label>
              <input
                id="fx-trace-question"
                type="text"
                value={question}
                placeholder="e.g. backward pass of layer 1 in epoch 3"
                onChange={(e) => setQuestion(e.target.value)}
                data-control="fx-trace-question"
              />
              <button
                type="submit"
                className="lv-btn p22-btn-sm"
                data-control="fx-trace-ask"
                disabled={working}
              >
                Ask
              </button>
            </form>
            <p className="p21-hint" aria-live="polite" data-value="fx-trace-understood">
              {note}
            </p>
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
            <div className="fx-trace-results" data-value="fx-trace-results" data-total={list.total}>
              <h3>{list.title}</h3>
              {list.answer && (
                <p className="fx-trace-answer" data-value="fx-trace-answer">
                  {list.answer.text}
                </p>
              )}
              <p className="p21-hint" data-value="fx-trace-count">
                {list.from !== undefined
                  ? `Instructions ${(list.from + 1).toLocaleString('en')}–${(list.from + list.instructions.length).toLocaleString('en')} of ${list.total.toLocaleString('en')}.`
                  : list.answer
                    ? list.total > list.instructions.length
                      ? `The first ${list.instructions.length} of the ${list.total} instructions behind this answer.`
                      : list.total > 0
                        ? `The ${plural(list.total, 'instruction')} behind this answer.`
                        : ''
                    : list.total === 0
                      ? 'No instruction matches.'
                      : list.total > list.instructions.length
                        ? `${list.total.toLocaleString('en')} instructions match; the first ${list.instructions.length} are listed. Narrow the search with an epoch or a layer.`
                        : `${plural(list.total, 'instruction')} match.`}
              </p>
              {list.from !== undefined && (
                <div className="fx-trace-pager">
                  <button
                    type="button"
                    className="lv-btn p22-btn-sm"
                    data-control="fx-trace-prev-page"
                    disabled={list.from === 0 || working}
                    onClick={() => void browse(list.from! - PAGE)}
                  >
                    Earlier instructions
                  </button>
                  <button
                    type="button"
                    className="lv-btn p22-btn-sm"
                    data-control="fx-trace-next-page"
                    disabled={list.from + PAGE >= list.total || working}
                    onClick={() => void browse(list.from! + PAGE)}
                  >
                    Later instructions
                  </button>
                </div>
              )}
              <ol className="fx-trace-list">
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
            </div>
          )}
        </>
      )}
    </section>
  );
}

const plural = (n: number, one: string) => `${n.toLocaleString('en')} ${n === 1 ? one : `${one}s`}`;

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
