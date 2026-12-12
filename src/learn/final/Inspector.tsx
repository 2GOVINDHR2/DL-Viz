/**
 * The calculation behind one selected neuron or connection, shown beside it in the network (ADR-138).
 *
 * Every number is the model's own: weights and biases from the engine's current parameters, the neuron inputs z and
 * activations a from the engine's forward pass of the followed point (`Experiment.trace`), and the gradient and change
 * of the last update from the engine's update record. Only what the selected element needs is shown — one equation and
 * its numbers, never a table of values.
 */
import type { ReactNode } from 'react';
import { ACTS, activate, type LayerParams, type LayerSpec, type LayerUpdate, type Trace } from './net';
import { NH, NW, geometry, type Sel } from './LiveNet';

/** A number for an equation: three decimals, or two significant figures when it is tiny. */
export function fmt(v: number): string {
  if (v === 0) return '0';
  const a = Math.abs(v);
  let s: string;
  if (a >= 0.001) s = a.toFixed(3);
  else {
    // Tiny values in scientific notation, written the way it is printed: 6.2×10⁻¹⁰.
    const [m, e] = a.toExponential(1).split('e');
    s = `${m}×10${e.replace(/^\+/, '').replace(/[-\d]/g, (c) => SUP[c] ?? c)}`;
  }
  return (v < 0 ? '−' : '') + s;
}
/** In brackets when negative, so "w · a" stays readable: (−0.512). */
const par = (v: number) => (v < 0 ? `(${fmt(v)})` : fmt(v));

const SUB = '₀₁₂₃₄₅₆₇₈₉';
const SUP: Record<string, string> = Object.fromEntries(
  [...'0123456789-'].map((c, i) => [c, '⁰¹²³⁴⁵⁶⁷⁸⁹⁻'[i]]),
);
const sub = (n: number) => String(n).replace(/\d/g, (d) => SUB[Number(d)]);

/** The name of a neuron: x₁, x₂ for inputs; h with layer and index for hidden neurons; ŷ for the output. */
export function neuronName(c: number, j: number, cols: number): ReactNode {
  if (c === 0) return <>x{sub(j + 1)}</>;
  if (c === cols - 1) return <>ŷ</>;
  return (
    <>
      h<sub>{`${c},${j + 1}`}</sub>
    </>
  );
}

export interface InspectorProps {
  hidden: LayerSpec[];
  params: LayerParams[];
  trace: Trace;
  update: LayerUpdate[] | null;
  lr: number;
  sel: NonNullable<Sel>;
  /** Selects another element (an equation term selects its connection). */
  onSelect: (s: Sel) => void;
  onClose: () => void;
  /** What the followed point is, in words. */
  following: string;
}

const TERMS = 3;

export function Inspector({
  hidden,
  params,
  trace,
  update,
  lr,
  sel,
  onSelect,
  onClose,
  following,
}: InspectorProps) {
  const g = geometry(hidden);
  const cols = g.sizes.length;
  const acts: number[][] = [[...trace.input], ...trace.layers.map((l) => l.a)];
  const actOf = (c: number) => (c === cols - 1 ? 'sigmoid' : hidden[c - 1].act);
  const N = (c: number, j: number) => neuronName(c, j, cols);

  // Where the card goes: beside the element, on whichever side has more room.
  const ax = sel.kind === 'neuron' ? g.x(sel.col) : (g.x(sel.col - 1) + g.x(sel.col)) / 2;
  const ay =
    sel.kind === 'neuron' ? g.y(sel.col, sel.j) : (g.y(sel.col - 1, sel.i) + g.y(sel.col, sel.j)) / 2;
  const right = ax < NW * 0.55;
  const style = {
    left: right ? `${((ax + 24) / NW) * 100}%` : undefined,
    right: right ? undefined : `${((NW - ax + 24) / NW) * 100}%`,
    top: `${Math.min(62, Math.max(2, (ay / NH) * 100 - 12))}%`,
  };

  let title: ReactNode;
  let body: ReactNode;

  if (sel.kind === 'neuron' && sel.col === 0) {
    title = <>Input {N(0, sel.j)}</>;
    body = (
      <>
        <p className="fx-insp-math" data-value="fx-insp-eq">
          {N(0, sel.j)} = {fmt(acts[0][sel.j])}
        </p>
        <p className="fx-insp-note">
          The followed point’s {sel.j === 0 ? 'horizontal' : 'vertical'} position. Inputs pass their value on
          unchanged.
        </p>
      </>
    );
  } else if (sel.kind === 'neuron') {
    const c = sel.col;
    const j = sel.j;
    const L = params[c - 1];
    const prev = acts[c - 1];
    const terms = prev.map((a, i) => ({ i, w: L.W[i][j], a, v: L.W[i][j] * a }));
    const shown = [...terms].sort((p, q) => Math.abs(q.v) - Math.abs(p.v)).slice(0, TERMS);
    shown.sort((p, q) => p.i - q.i);
    const rest = terms.filter((t) => !shown.includes(t));
    const restSum = rest.reduce((s, t) => s + t.v, 0);
    const z = trace.layers[c - 1].z[j];
    const a = trace.layers[c - 1].a[j];
    const act = actOf(c);
    const sym = ACTS[act].symbol;
    const u = update?.[c - 1];
    title = (
      <>
        {c === cols - 1 ? 'Output neuron' : `Layer ${c}, neuron ${j + 1}`} {N(c, j)} · {ACTS[act].name}
      </>
    );
    body = (
      <>
        <p className="fx-insp-note">{following}</p>
        <p className="fx-insp-math" data-value="fx-insp-eq">
          z ={' '}
          {shown.map((t, k) => (
            <span key={t.i}>
              {k > 0 && ' + '}
              <button
                type="button"
                className="fx-term"
                data-control={`fx-term:${t.i}`}
                title="See this connection"
                onClick={() => onSelect({ kind: 'edge', col: c, i: t.i, j })}
              >
                {par(t.w)}·{par(t.a)}
              </button>
            </span>
          ))}
          {rest.length > 0 && (
            <>
              {' '}
              + <span className="fx-insp-more">{`(${rest.length} more terms: ${fmt(restSum)})`}</span>
            </>
          )}{' '}
          + <span className="fx-insp-bias">{par(L.b[j])}</span> = <b data-value="fx-insp-z">{fmt(z)}</b>
        </p>
        <p className="fx-insp-math">
          a = {sym}({fmt(z)}) = <b data-value="fx-insp-a">{fmt(a)}</b>
          {c === cols - 1 && (
            <span className="fx-insp-note">
              {' '}
              — a {Math.round(a * 100)}% chance of group B, so it predicts {a >= 0.5 ? 'B' : 'A'}.
            </span>
          )}
        </p>
        <p className="fx-insp-note">
          Each term is an incoming connection’s weight × the activation it carries (click one to see it); the
          last term is this neuron’s bias. {ACTS[act].describe}
        </p>
        {u && (
          <p className="fx-insp-learn" data-value="fx-insp-learn">
            Last update: ∂L/∂b = {fmt(u.gradB[j])}, so the bias changed by Δb = {fmt(u.dB[j])}.
          </p>
        )}
      </>
    );
  } else {
    const { col: c, i, j } = sel;
    const w = params[c - 1].W[i][j];
    const a = acts[c - 1][i];
    const z = trace.layers[c - 1].z[j];
    const u = update?.[c - 1];
    title = (
      <>
        Connection {N(c - 1, i)} → {N(c, j)}
      </>
    );
    body = (
      <>
        <p className="fx-insp-math" data-value="fx-insp-eq">
          w = <b data-value="fx-insp-w">{fmt(w)}</b>
        </p>
        <p className="fx-insp-math">
          w · {N(c - 1, i)} = {par(w)} · {par(a)} = <b>{fmt(w * a)}</b>
        </p>
        <p className="fx-insp-note">
          For the followed point this connection adds {fmt(w * a)} to {N(c, j)}’s input z = {fmt(z)}, which
          then becomes {fmt(activate(actOf(c) as never, z))} after {ACTS[actOf(c)].name}.
        </p>
        {u && (
          <p className="fx-insp-learn" data-value="fx-insp-learn">
            Last update: ∂L/∂w = {fmt(u.gradW[i][j])}, so w changed by Δw = {fmt(u.dW[i][j])} (an Adam step
            with learning rate {lr}).
          </p>
        )}
      </>
    );
  }

  return (
    <div
      className="fx-insp"
      style={style}
      role="region"
      aria-label="Calculation"
      data-value="fx-inspector"
      data-kind={sel.kind}
    >
      <div className="fx-insp-head">
        <b>{title}</b>
        <button
          type="button"
          className="fx-insp-close"
          aria-label="Close the calculation"
          data-control="fx-insp-close"
          onClick={onClose}
        >
          ×
        </button>
      </div>
      {body}
    </div>
  );
}
