/**
 * Experiment 04, Part 4 (ADR-108): reading a recorded training run.
 *  - `TraceNetwork`: the network of Part 1, highlighting the layer, neurons, connections or biases that the current
 *    recorded step works on, with the example's values from the reconstructed state.
 *  - `WeightFollower`: one weight's value at the cursor; "go to its next update" jumps to the recorded APPLY_UPDATE,
 *    where before, step and after are read from the record.
 *  - `FinalResult`: the trained network's four predictions (an engine probe with the parameters the record ends
 *    with) and the decision region (the engine's grid), next to the recorded final loss and accuracy.
 *  - `Reflection`: an optional, private reflection (nothing is stored or sent).
 */
import { useEffect, useMemo, useState } from 'react';
import type { TrainConfig } from '../../../core/engine/session';
import { EngineBadge } from '../../components/ui';
import { probeGrid } from '../../engine/probe';
import { fmt, pct } from '../../format';
import { signal } from '../../signals';
import { useRun } from '../../trace/store';
import { BoundaryLegend, DecisionBoundary } from '../../viz/DecisionBoundary';
import { predictionsWith, type Prediction } from './engineSteps';
import { columnName, Exp04Network, type EdgeRef, type NetHighlight } from './network';

const sizesOfConfig = (c: TrainConfig) => [
  c.model.inputShape[0],
  ...c.model.layers.map((l) => (l.type === 'dense' ? l.units : 0)),
];

/** Which part of the network a recorded step works on. */
export function highlightFor(
  kind: string,
  layer: string | null,
  phase: string,
  param?: string,
): NetHighlight | null {
  const col = layer && /^L\d+$/.test(layer) ? Number(layer.slice(1)) : null;
  const flow = phase === 'forward' ? 'forward' : phase === 'backward' ? 'backward' : undefined;
  switch (kind) {
    case 'LOAD_INPUT':
      return { column: 0, flow: 'forward' };
    case 'MATMUL':
    case 'GRAD_MATMUL_W':
    case 'GRAD_MATMUL_X':
      return col ? { column: col, edges: true, flow } : null;
    case 'ADD_BIAS':
    case 'GRAD_BIAS':
      return col ? { column: col, bias: true, flow } : null;
    case 'ACTIVATE':
    case 'GRAD_ACTIVATE':
    case 'FORWARD_LAYER_END':
    case 'BACKWARD_LAYER_END':
      return col ? { column: col, flow } : null;
    case 'INIT_PARAM':
    case 'GRAD_ACCUMULATE':
    case 'COMPUTE_UPDATE':
    case 'APPLY_UPDATE': {
      if (!param) return null;
      const c = Number(param.slice(1, param.indexOf('.')));
      return param.endsWith('.b') ? { column: c, bias: true } : { column: c, edges: true };
    }
    default:
      return null;
  }
}

export function TraceNetwork() {
  const exec = useRun((s) => s.exec);
  const config = useRun((s) => s.config);
  if (!exec || !config) return null;
  const sizes = sizesOfConfig(config);
  const cur = exec.current;
  const param = cur?.meta.param !== undefined ? String(cur.meta.param) : undefined;
  const hi = cur ? highlightFor(cur.kind, cur.path.layer, cur.path.phase, param) : null;
  const s = exec.sample;
  const values = s
    ? [
        Array.from(s.x.data),
        ...config.model.layers.map((_, i) =>
          s.layers[`L${i + 1}`]?.a ? Array.from(s.layers[`L${i + 1}`].a!.data) : null,
        ),
      ]
    : undefined;
  const where =
    hi?.column !== undefined
      ? `${hi.edges ? 'the connections (weights) into ' : hi.bias ? 'the biases of ' : ''}${columnName(hi.column, sizes.length).toLowerCase()}`
      : null;
  return (
    <section className="lv-panel" aria-label="Where this happens in your network" data-value="trace-network">
      <h4 style={{ marginTop: 0 }}>Where this happens in your network</h4>
      <Exp04Network sizes={sizes} highlight={hi} values={values} compact />
      <p className="lv-small" aria-live="polite" data-value="trace-network-where">
        {cur
          ? where
            ? `This step works on ${where}${param ? ` (${param})` : ''}.`
            : 'This step is bookkeeping: it does not touch a particular neuron.'
          : 'Nothing has run yet: press Next to start.'}
        {s ? ' The numbers in the neurons are this example’s values so far.' : ''}
      </p>
    </section>
  );
}

/** Follow one weight through its next recorded update. */
export function WeightFollower() {
  const exec = useRun((s) => s.exec);
  const config = useRun((s) => s.config);
  const cursor = useRun((s) => s.cursor);
  const length = useRun((s) => s.length);
  const read = useRun((s) => s.read);
  const jump = useRun((s) => s.jump);
  const sizes = config ? sizesOfConfig(config) : [2, 4, 1];
  const [edge, setEdge] = useState<EdgeRef>({ column: sizes.length - 1, from: 0, to: 0 });
  const [busy, setBusy] = useState(false);
  const [none, setNone] = useState(false);
  if (!exec || !config) return null;
  const name = `L${edge.column}.W`;
  const index = edge.from * sizes[edge.column] + edge.to;
  const now = exec.params[name]?.value.data[index];
  const atUpdate = exec.current?.kind === 'APPLY_UPDATE' && exec.current.meta.param === name;
  const u = exec.updates[name];
  const lr = config.optimizer.lr;
  const next = async (): Promise<void> => {
    setBusy(true);
    setNone(false);
    try {
      for (let from = cursor + 1; from < length; from += 2000) {
        const ins = await read(from, Math.min(length, from + 2000));
        const hit = ins.find((i) => i.kind === 'APPLY_UPDATE' && i.meta.param === name);
        if (hit) {
          await jump(hit.id);
          signal('weight-update-seen');
          return;
        }
      }
      setNone(true);
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="lv-panel lv-stack" aria-label="Follow one weight" data-value="weight-follower">
      <h4 style={{ margin: 0 }}>Follow one weight through an update</h4>
      <p className="lv-small" style={{ margin: 0 }}>
        Choose a connection, then jump to the next moment training updates its weight.
      </p>
      <Exp04Network
        sizes={sizes}
        picked={edge}
        highlight={{ column: edge.column, nodes: [edge.to] }}
        onPickEdge={(e) => {
          setEdge(e);
          setNone(false);
          signal('weight-followed');
        }}
        compact
        labels={false}
      />
      <p data-value="followed-weight">
        Weight from {columnName(edge.column - 1, sizes.length).toLowerCase()} neuron {edge.from + 1} to{' '}
        {columnName(edge.column, sizes.length).toLowerCase()} neuron {edge.to + 1} ({name}[{index}]): now{' '}
        <strong className="lv-mono lv-x4-amber-text">{fmt(now, 4)}</strong>
      </p>
      <div className="lv-row">
        <button
          type="button"
          className="lv-btn lv-btn-small lv-btn-primary"
          disabled={busy || cursor >= length - 1}
          onClick={() => void next()}
          data-control="follow:next"
        >
          {busy ? 'Looking…' : 'Go to its next update ▶'}
        </button>
      </div>
      {none && <p className="lv-small">This weight is not updated again after this point in the record.</p>}
      {atUpdate && u?.before && u.after && (
        <dl className="lv-kv lv-x4-update" data-value="followed-update">
          <dt>Before</dt>
          <dd className="lv-mono">{fmt(u.before.data[index], 4)}</dd>
          <dt>Average gradient over the batch</dt>
          <dd className="lv-mono">{u.grad ? fmt(u.grad.data[index], 4) : '—'}</dd>
          <dt>Step = − {lr} × gradient</dt>
          <dd className="lv-mono">{u.delta ? fmt(u.delta.data[index], 4) : '—'}</dd>
          <dt>After</dt>
          <dd className="lv-mono lv-x4-amber-text">{fmt(u.after.data[index], 4)}</dd>
          <dt>Why it changed</dt>
          <dd className="lv-small">
            Backpropagation found that {u.grad && u.grad.data[index] < 0 ? 'increasing' : 'decreasing'} this
            weight would lower the batch’s loss, so the update moved it that way, by the learning rate times
            the gradient.
          </dd>
        </dl>
      )}
    </section>
  );
}

/** The trained network's predictions and decision region, from the parameters the record ends with. */
export function FinalResult() {
  const config = useRun((s) => s.config);
  const length = useRun((s) => s.length);
  const read = useRun((s) => s.read);
  const epochs = useRun((s) => s.epochs);
  const run = useRun((s) => s.run);
  const [params, setParams] = useState<Record<string, number[]> | null>(null);
  useEffect(() => {
    if (!config || !length) return;
    let live = true;
    setParams(null);
    void (async () => {
      // Every batch ends by updating every parameter, so the last APPLY_UPDATE of each is its final value.
      const tail = await read(Math.max(0, length - 600), length);
      const out: Record<string, number[]> = {};
      for (const i of tail)
        if (i.kind === 'APPLY_UPDATE') out[String(i.meta.param)] = Array.from(i.results.value.data);
      if (live) setParams(out);
    })();
    return () => {
      live = false;
    };
  }, [config, length, read, run]);
  const result = useMemo(() => {
    if (!config || !params || Object.keys(params).length === 0) return null;
    try {
      const preds = predictionsWith(config, params);
      const grid = probeGrid(config.model, params, [-0.5, 1.5, -0.5, 1.5], 40);
      return { preds, grid };
    } catch {
      return null;
    }
  }, [config, params]);
  const last = epochs.at(-1);
  if (!config || !last) return null;
  return (
    <section className="lv-panel lv-stack" aria-label="The trained network" data-value="final-result">
      <div className="lv-viz-title">
        <h4 style={{ margin: 0 }}>What the trained network does</h4>
        <EngineBadge text="Live engine calculation" />
      </div>
      <p className="lv-small" style={{ margin: 0 }}>
        After epoch {epochs.length}: loss{' '}
        <strong className="lv-mono lv-x4-red-text">{fmt(last.evalLoss, 4)}</strong>,{' '}
        {last.evalAccuracy === null
          ? '—'
          : `${pct(last.evalAccuracy)} correct (${Math.round(last.evalAccuracy * 4)} of 4)`}
        .
      </p>
      {result ? (
        <div className="lv-grid-2">
          <div>
            <DecisionBoundary
              grid={result.grid}
              level={0.5}
              points={result.preds.map((p) => ({ x: p.x, target: p.target, predicted: p.answer }))}
              title="Shaded: the trained network answers 1 (prediction ≥ 0.5)."
              axes={['input x₁', 'input x₂']}
              annotate
              size={300}
            />
            <BoundaryLegend />
          </div>
          <PredictionTable preds={result.preds} />
        </div>
      ) : (
        <p className="lv-small lv-muted">Reading the final parameters from the record…</p>
      )}
      <p className="lv-small">
        Each point is one XOR example; its shape is its class (the correct answer), the shading is what the
        network answers, and the ring says whether that answer is right. Accuracy only counts right and wrong
        answers: the loss also shows how confident they are, so two networks with 4 of 4 correct can still
        differ.
      </p>
    </section>
  );
}

function PredictionTable({ preds }: { preds: Prediction[] }) {
  return (
    <div className="lv-table-wrap" tabIndex={0} role="region" aria-label="The trained network’s predictions">
      <table className="lv-table lv-small" data-value="final-predictions">
        <thead>
          <tr>
            <th scope="col">Input</th>
            <th scope="col">Correct answer</th>
            <th scope="col">Prediction</th>
            <th scope="col">Answer</th>
            <th scope="col">Loss</th>
          </tr>
        </thead>
        <tbody>
          {preds.map((p) => (
            <tr key={p.x.join()}>
              <td>({p.x.join(', ')})</td>
              <td className="num">{p.target}</td>
              <td className="num">{fmt(p.prediction, 3)}</td>
              <td>
                {p.answer === p.target ? (
                  <span className="lv-mark-ok">{p.answer}</span>
                ) : (
                  <span className="lv-mark-bad">{p.answer}</span>
                )}
              </td>
              <td className="num">{fmt(p.loss, 4)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** An optional, private reflection after the experiment: nothing is stored or sent. */
export function Reflection() {
  const [a, setA] = useState('');
  const [b, setB] = useState('');
  const [copied, setCopied] = useState(false);
  const text = `What part of training is still unclear to you?\n${a}\n\nWhich visualization helped you understand how a network learns?\n${b}\n`;
  return (
    <section className="lv-panel lv-stack" aria-labelledby="lv-x4-refl" data-value="reflection">
      <h4 id="lv-x4-refl" style={{ margin: 0 }}>
        Looking back (optional)
      </h4>
      <p className="lv-small lv-muted" style={{ margin: 0 }}>
        Your answers stay on this page: nothing is saved or sent, and no name is asked for. Copy them if your
        teacher or a study asks for them.
      </p>
      <label className="lv-x4-refl">
        What part of training is still unclear to you?
        <textarea rows={3} value={a} onChange={(e) => setA(e.target.value)} data-control="reflect:unclear" />
      </label>
      <label className="lv-x4-refl">
        Which visualization helped you understand how a network learns?
        <textarea rows={3} value={b} onChange={(e) => setB(e.target.value)} data-control="reflect:helped" />
      </label>
      <div className="lv-row">
        <button
          type="button"
          className="lv-btn lv-btn-small"
          disabled={!a && !b}
          onClick={() => {
            void navigator.clipboard?.writeText(text).then(() => setCopied(true));
          }}
          data-control="reflect:copy"
        >
          Copy my answers
        </button>
        {copied && <span className="lv-small">Copied.</span>}
      </div>
    </section>
  );
}
