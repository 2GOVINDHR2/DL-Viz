/**
 * Page 2.1's own visual language (ADR-116). One look for inputs (a lettered tile per characteristic), one for neurons
 * (a circle with its identifier), one for connections (an arrow from source to destination), one for scores (a 0–1
 * scale with the threshold), and labels that keep "predicted" and "actual" apart. Meaning never rests on colour
 * alone: every state also has a word, a symbol or a line style. These components draw values; they compute nothing.
 */
import { useEffect, useState, type ReactNode } from 'react';
import { fixed } from '../format';
import type { NetworkTrace } from './compute';
import { FEATURES, NETWORK, type Email, type Label } from './data';

/** Numbers as the page writes them: inputs as 0/1, parameters to 1 decimal, sums to 2, scores to 3. */
export const num = {
  input: (v: number) => fixed(v, 0),
  param: (v: number) => fixed(v, 1),
  sum: (v: number) => fixed(v, 2),
  score: (v: number) => fixed(v, 3),
  /** The decision threshold, written the same way everywhere (slider, scale, sentences). */
  threshold: (v: number) => fixed(v, 2),
};

/** Whether the learner asked the system for less motion. */
export function useReducedMotion(): boolean {
  const q = '(prefers-reduced-motion: reduce)';
  const [r, setR] = useState(() => typeof window !== 'undefined' && !!window.matchMedia?.(q).matches);
  useEffect(() => {
    const m = window.matchMedia?.(q);
    if (!m) return;
    const f = () => setR(m.matches);
    m.addEventListener('change', f);
    return () => m.removeEventListener('change', f);
  }, []);
  return r;
}

/* ------------------------------------------------------------------ labels and chips */

export function LabelText({ label }: { label: Label }) {
  return (
    <span className={`p21-label p21-label-${label}`} data-label={label}>
      <span aria-hidden="true">{label === 'suspicious' ? '⚠' : '✓'}</span>{' '}
      {label === 'suspicious' ? 'Suspicious' : 'Legitimate'}
    </span>
  );
}

/** Predicted and actual, side by side and never merged; ✓ or ✕ says whether they agree. */
export function PredictionPair({ predicted, actual }: { predicted: Label; actual: Label }) {
  const ok = predicted === actual;
  return (
    <div className="p21-pair" data-value="prediction-pair" data-correct={ok}>
      <dl className="p21-pair-list">
        <div>
          <dt>Predicted classification</dt>
          <dd data-value="predicted">
            <LabelText label={predicted} />
          </dd>
        </div>
        <div>
          <dt>Actual classification</dt>
          <dd data-value="actual">
            <LabelText label={actual} />
          </dd>
        </div>
      </dl>
      <p className="p21-pair-verdict" aria-live="polite">
        {ok
          ? '✓ The prediction matches the actual label.'
          : '✕ The prediction does not match the actual label.'}
      </p>
    </div>
  );
}

/** One characteristic as a tile: its glyph, its name, and (optionally) its value. */
export function FeatureTile({
  i,
  value,
  state,
  onClick,
  compact,
}: {
  i: number;
  value?: number;
  state?: 'on' | 'off' | 'selected' | 'dim';
  onClick?: () => void;
  compact?: boolean;
}) {
  const f = FEATURES[i];
  const body = (
    <>
      <span className="p21-glyph" aria-hidden="true">
        {f.glyph}
      </span>
      <span className="p21-tile-name">{f.name}</span>
      {value !== undefined && (
        <span className="p21-tile-value" data-value={`input-${f.id}`}>
          {num.input(value)}
        </span>
      )}
    </>
  );
  const cls = `p21-tile${compact ? ' p21-tile-compact' : ''}${state ? ` p21-tile-${state}` : ''}`;
  return onClick ? (
    <button
      type="button"
      className={cls}
      onClick={onClick}
      aria-pressed={state === 'selected'}
      data-feature={f.id}
    >
      {body}
    </button>
  ) : (
    <span className={cls} data-feature={f.id}>
      {body}
    </span>
  );
}

/* ------------------------------------------------------------------ emails */

export type EmailPart = 'sender' | 'subject' | 'body' | 'link' | 'layout';

/** An opened email. Parts can be made clickable, and marked with a characteristic's glyph. */
export function EmailView({
  email,
  onPart,
  marks,
  active,
}: {
  email: Email;
  onPart?: (p: EmailPart) => void;
  /** Glyph markers next to parts (Passage 2). */
  marks?: Partial<Record<EmailPart, string>>;
  active?: EmailPart | null;
}) {
  const part = (p: EmailPart, children: ReactNode, cls = '') => {
    const mark = marks?.[p] ? (
      <span className="p21-mark" aria-hidden="true">
        {marks[p]}
      </span>
    ) : null;
    return onPart ? (
      <button
        type="button"
        className={`p21-part ${cls}`}
        data-part={p}
        aria-pressed={active === p}
        onClick={() => onPart(p)}
      >
        {mark}
        {children}
      </button>
    ) : (
      <div className={`p21-part ${cls}`} data-part={p}>
        {mark}
        {children}
      </div>
    );
  };
  return (
    <article className={`p21-email${active === 'layout' ? ' p21-email-active' : ''}`} data-email={email.id}>
      {part(
        'sender',
        <>
          <span className="p21-from">{email.from}</span>{' '}
          <span className="p21-address">&lt;{email.address}&gt;</span>
        </>,
      )}
      {part('subject', <strong>{email.subject}</strong>)}
      {part(
        'body',
        <>
          {email.body.map((t) => (
            <span key={t} className="p21-body-line">
              {t}
            </span>
          ))}
        </>,
      )}
      {email.link &&
        part(
          'link',
          <>
            <span className="p21-link-text">{email.link.text}</span>
            <span className="p21-link-real">really goes to: {email.link.href}</span>
          </>,
        )}
      {marks?.layout !== undefined || onPart
        ? part(
            'layout',
            <span className="p21-layout-note">The email’s layout as a whole</span>,
            'p21-part-layout',
          )
        : null}
    </article>
  );
}

/* ------------------------------------------------------------------ the score scale */

/** A 0–1 scale: the threshold, the score's position, and which side of the threshold it falls on. */
export function ScoreScale({ score, threshold }: { score: number; threshold: number }) {
  const W = 520;
  const pad = 20;
  const x = (v: number) => pad + v * (W - 2 * pad);
  const above = score >= threshold;
  // Labels are anchored at the ends of their zones and the threshold label is kept inside the figure, so nothing is
  // cut off at a threshold near 0 or 1.
  const thX = Math.min(Math.max(x(threshold), pad + 62), W - pad - 62);
  return (
    <figure className="p21-scale" data-value="score-scale" data-threshold={threshold} style={{ margin: 0 }}>
      <svg
        viewBox={`0 0 ${W} 100`}
        role="img"
        aria-label={`Score ${num.score(score)} on a scale from 0 to 1. Threshold ${num.threshold(threshold)}. The score is ${above ? 'at or above' : 'below'} the threshold.`}
      >
        <rect x={x(0)} y={44} width={x(threshold) - x(0)} height={14} className="p21-scale-legit" />
        <rect x={x(threshold)} y={44} width={x(1) - x(threshold)} height={14} className="p21-scale-susp" />
        <text x={x(0)} y={14} className="p21-scale-zone">
          ← below: Legitimate
        </text>
        <text x={x(1)} y={14} textAnchor="end" className="p21-scale-zone">
          at or above: Suspicious →
        </text>
        <line
          x1={x(threshold)}
          x2={x(threshold)}
          y1={40}
          y2={64}
          className="p21-scale-threshold"
          data-value="threshold-line"
        />
        <text x={thX} y={80} textAnchor="middle" className="p21-scale-tick" data-value="threshold-label">
          threshold {num.threshold(threshold)}
        </text>
        <text x={x(0)} y={96} className="p21-scale-tick">
          0
        </text>
        <text x={x(1)} y={96} textAnchor="end" className="p21-scale-tick">
          1
        </text>
        <g transform={`translate(${x(score)}, 51)`} data-value="score-marker">
          <path d="M0 -14 L7 -24 L-7 -24 Z" className="p21-scale-pointer" />
          <circle r={7} className="p21-scale-dot" />
        </g>
      </svg>
      <figcaption className="p21-scale-caption">
        Score <strong data-value="score">{num.score(score)}</strong> is{' '}
        <strong data-value="side">{above ? 'at or above' : 'below'}</strong> the threshold{' '}
        <strong data-value="threshold">{num.threshold(threshold)}</strong>.
      </figcaption>
    </figure>
  );
}

/* ------------------------------------------------------------------ layout */

/** Narrow screens get diagrams drawn top to bottom, at a readable size (no shrinking a wide figure). */
export function useNarrow(): boolean {
  const q = '(max-width: 640px)';
  const [n, setN] = useState(() => typeof window !== 'undefined' && !!window.matchMedia?.(q).matches);
  useEffect(() => {
    const m = window.matchMedia?.(q);
    if (!m) return;
    const f = () => setN(m.matches);
    m.addEventListener('change', f);
    return () => m.removeEventListener('change', f);
  }, []);
  return n;
}

interface Pt {
  x: number;
  y: number;
}
/** Where the four input tiles sit, and the point each connection leaves from. */
function inputLayout(narrow: boolean, wide: { x: number; ys: number[]; w: number; h: number }) {
  return FEATURES.map((_, i) =>
    narrow
      ? { box: { x: 6 + i * 88, y: 8, w: 82, h: 60 }, out: { x: 6 + i * 88 + 41, y: 68 } }
      : {
          box: { x: wide.x, y: wide.ys[i] - wide.h / 2, w: wide.w, h: wide.h },
          out: { x: wide.x + wide.w, y: wide.ys[i] },
        },
  );
}
/** The point on a circle of radius r around c, in the direction of p. */
const rim = (c: Pt, p: Pt, r: number): Pt => {
  const d = Math.hypot(p.x - c.x, p.y - c.y) || 1;
  return { x: c.x + ((p.x - c.x) / d) * r, y: c.y + ((p.y - c.y) / d) * r };
};

/** One characteristic as a tile inside a diagram: glyph, name and (when known) its value. */
function InputTile({
  i,
  box,
  narrow,
  value,
  className,
  attrs,
  valueId,
}: {
  i: number;
  box: { x: number; y: number; w: number; h: number };
  narrow: boolean;
  value?: number;
  className: string;
  attrs?: Record<string, unknown>;
  valueId: string;
}) {
  const f = FEATURES[i];
  const words = f.name.split(' ');
  return (
    <g transform={`translate(${box.x}, ${box.y})`} data-input={f.id} {...attrs}>
      <rect width={box.w} height={box.h} rx={8} className={className} />
      <text x={narrow ? 16 : 20} y={narrow ? 22 : box.h / 2 + 5} textAnchor="middle" className="p21-in-glyph">
        {f.glyph}
      </text>
      {narrow ? (
        <>
          <text x={6} y={40} className="p21-in-name">
            {words[0]}
          </text>
          <text x={6} y={53} className="p21-in-name">
            {words.slice(1).join(' ')}
          </text>
        </>
      ) : (
        <text x={38} y={box.h / 2 + 4} className="p21-in-name">
          {f.name}
        </text>
      )}
      {value !== undefined && (
        <text
          x={box.w - 8}
          y={narrow ? 23 : box.h / 2 + 6}
          textAnchor="end"
          className="p21-in-value"
          data-value={valueId}
        >
          {num.input(value)}
        </text>
      )}
    </g>
  );
}

/** A value travelling along a connection, from its real source to its real destination. */
function Packet({
  a,
  b,
  reduced,
  delay = 0,
  r = 6,
  label,
  duration,
}: {
  a: Pt;
  b: Pt;
  reduced: boolean;
  delay?: number;
  r?: number;
  label?: string;
  duration?: number;
}) {
  const style = (dy = 0) =>
    ({
      '--x1': `${a.x}px`,
      '--y1': `${a.y + dy}px`,
      '--x2': `${b.x}px`,
      '--y2': `${b.y + dy}px`,
      animationDelay: `${delay}ms`,
      animationDuration: duration ? `${duration}ms` : undefined,
      transform: reduced ? `translate(${b.x}px, ${b.y + dy}px)` : undefined,
    }) as React.CSSProperties;
  return (
    <g aria-hidden="true">
      <circle r={r} className={`p21-packet${reduced ? '' : ' p21-packet-move'}`} style={style()} />
      {label && (
        <text
          className={`p21-packet-text${reduced ? '' : ' p21-packet-move'}`}
          style={style(4)}
          textAnchor="middle"
        >
          {label}
        </text>
      )}
    </g>
  );
}

const pressable = (label: string, pressed: boolean, act: () => void) => ({
  role: 'button',
  tabIndex: 0,
  'aria-pressed': pressed,
  'aria-label': label,
  onClick: act,
  onKeyDown: (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      act();
    }
  },
});

/* ------------------------------------------------------------------ the single neuron */

export type NeuronStage = 0 | 1 | 2 | 3 | 4 | 5;

/**
 * Four inputs, one neuron, one output. Values appear only when given. `stage` highlights the part of the computation
 * in focus (1 inputs, 2 contributions, 3 sum and bias, 4 activation, 5 output). Each contribution is written next to
 * its own input, where it cannot collide with another.
 */
export function NeuronFigure({
  x,
  contributions,
  score,
  stage = 0,
  selectedInput = null,
  onInput,
  onNeuron,
  neuronActive,
  flow,
  label = 'N',
}: {
  x?: readonly number[];
  contributions?: readonly number[];
  score?: number;
  stage?: NeuronStage;
  selectedInput?: number | null;
  onInput?: (i: number) => void;
  onNeuron?: () => void;
  neuronActive?: boolean;
  /** Draw the inputs travelling to the neuron (Passage 6). */
  flow?: boolean;
  label?: string;
}) {
  const reduced = useReducedMotion();
  const narrow = useNarrow();
  const W = narrow ? 360 : 600;
  const H = narrow ? 410 : 300;
  const ins = inputLayout(narrow, { x: 10, ys: [45, 115, 185, 255], w: 165, h: 42 });
  const n: Pt = narrow ? { x: 180, y: 210 } : { x: 390, y: 150 };
  const R = 36;
  const outBox = narrow ? { x: 140, y: 318, w: 80, h: 50 } : { x: W - 92, y: n.y - 25, w: 84, h: 50 };
  const outIn: Pt = narrow ? { x: 180, y: outBox.y } : { x: outBox.x, y: n.y };
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="p21-neuron-fig"
      role="group"
      aria-label="Four inputs, one neuron, one output"
    >
      <defs>
        <marker
          id="p21-arrow"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="7"
          markerHeight="7"
          orient="auto-start-reverse"
        >
          <path d="M0 0 L10 5 L0 10 z" className="p21-arrowhead" />
        </marker>
      </defs>
      {FEATURES.map((f, i) => {
        const sel = selectedInput === i;
        const dim = selectedInput !== null && !sel;
        const hl = stage === 1 || stage === 2 || sel;
        const from = ins[i].out;
        const to = rim(n, from, R + 6);
        return (
          <g key={f.id} className={dim ? 'p21-dim' : ''}>
            <line
              x1={from.x}
              y1={from.y}
              x2={to.x}
              y2={to.y}
              className={`p21-edge${hl ? ' p21-edge-active' : ''}`}
              markerEnd="url(#p21-arrow)"
            />
            {contributions && stage >= 2 && (
              <text
                x={narrow ? from.x : from.x + 8}
                y={narrow ? from.y + 18 : from.y - 8}
                textAnchor={narrow ? 'middle' : 'start'}
                className="p21-edge-label"
                data-value={`contribution-${f.id}`}
              >
                {narrow ? '' : '× w → '}
                {num.sum(contributions[i])}
              </text>
            )}
            {flow && x && (
              <Packet a={from} b={to} reduced={reduced} delay={i * 120} r={11} label={num.input(x[i])} />
            )}
            <InputTile
              i={i}
              box={ins[i].box}
              narrow={narrow}
              value={x?.[i]}
              valueId={`x-${f.id}`}
              className={`p21-in-box${sel ? ' p21-selected' : ''}${stage === 1 ? ' p21-stage-on' : ''}`}
              attrs={
                onInput
                  ? {
                      ...pressable(`${f.name}${x ? `, input ${num.input(x[i])}` : ''}`, sel, () =>
                        onInput(i),
                      ),
                      className: 'p21-hit',
                    }
                  : undefined
              }
            />
          </g>
        );
      })}
      <g
        {...(onNeuron
          ? { ...pressable('The neuron: what does it do?', !!neuronActive, onNeuron), className: 'p21-hit' }
          : {})}
        data-neuron="N"
      >
        <circle
          cx={n.x}
          cy={n.y}
          r={R}
          className={`p21-neuron${neuronActive ? ' p21-selected' : ''}${stage === 3 || stage === 4 ? ' p21-stage-on' : ''}`}
        />
        <text x={n.x} y={n.y + 6} textAnchor="middle" className="p21-neuron-id">
          {label}
        </text>
      </g>
      {(() => {
        const a = rim(n, outIn, R + 2);
        return (
          <line
            x1={a.x}
            y1={a.y}
            x2={outIn.x - (narrow ? 0 : 4)}
            y2={outIn.y - (narrow ? 4 : 0)}
            className={`p21-edge${stage === 5 ? ' p21-edge-active' : ''}`}
            markerEnd="url(#p21-arrow)"
          />
        );
      })()}
      <g transform={`translate(${outBox.x}, ${outBox.y})`}>
        <rect
          width={outBox.w}
          height={outBox.h}
          rx={8}
          className={`p21-out-box${stage === 5 ? ' p21-stage-on' : ''}`}
        />
        <text x={outBox.w / 2} y={18} textAnchor="middle" className="p21-out-title">
          score
        </text>
        <text x={outBox.w / 2} y={39} textAnchor="middle" className="p21-out-value" data-value="neuron-score">
          {score !== undefined && stage >= 4 ? num.score(score) : '?'}
        </text>
      </g>
    </svg>
  );
}

/* ------------------------------------------------------------------ the 4–3–1 network */

export type NetSelection =
  | { kind: 'neuron'; id: 'H1' | 'H2' | 'H3' | 'Out' }
  | { kind: 'edge'; from: string; to: string }
  | { kind: 'layer'; id: 'input' | 'hidden' | 'output' }
  | null;

const HID = ['H1', 'H2', 'H3'] as const;

/**
 * The 4–3–1 network. Every value drawn comes from `trace`, one forward pass. `show` says which values are visible:
 * inputs, hidden outputs, the output score; a connection shows the value it carries only once its source has
 * computed it. `flow` draws values travelling along one layer's connections. On narrow screens the network is drawn
 * top to bottom.
 */
export function NetworkFigure({
  trace,
  selection,
  onSelect,
  show = { inputs: true, hidden: false, output: false },
  flow = null,
  layers = false,
  single = false,
  stageFocus = null,
  edgeLabel,
  edgeActive,
  flowLabels = false,
  flowMs,
  marks,
}: {
  trace: NetworkTrace;
  selection?: NetSelection;
  onSelect?: (s: NetSelection) => void;
  show?: { inputs?: boolean; hidden?: boolean; output?: boolean };
  /** Values in flight: 'in' (inputs → hidden) or 'out' (hidden → output). */
  flow?: 'in' | 'out' | null;
  /** Draw the three layers as labelled bands. */
  layers?: boolean;
  /** Only the single neuron of Component 2 (Passage 12's starting point). */
  single?: boolean;
  /** The part of the computation in focus, for highlighting. */
  stageFocus?: 'inputs' | 'hidden' | 'output' | null;
  /** A value written on a connection (e.g. "1 × 4.0"); null for none. The caller passes the trace's own numbers. */
  edgeLabel?: (from: string, to: string) => string | null;
  /** Connections drawn as active (carrying values now). */
  edgeActive?: (from: string, to: string) => boolean;
  /** Values in flight carry their own number. */
  flowLabels?: boolean;
  /** How long one value takes to travel, in ms. */
  flowMs?: number;
  /** Guided inspection: which hidden neuron is next, which are done. */
  marks?: Partial<Record<'H1' | 'H2' | 'H3', 'next' | 'done'>>;
}) {
  const reduced = useReducedMotion();
  const narrow = useNarrow();
  const W = narrow ? 360 : 700;
  const H = narrow ? 500 : 340;
  const R = 28;
  const ins = inputLayout(narrow, { x: 14, ys: [50, 130, 210, 290], w: 178, h: 38 });
  const hPos = (j: number): Pt =>
    narrow
      ? { x: single ? 180 : [70, 180, 290][j], y: 230 }
      : { x: 380, y: single ? 170 : [80, 170, 260][j] };
  const oPos: Pt = narrow ? { x: 180, y: 400 } : { x: 600, y: 170 };
  const sel = selection ?? null;
  const neuronSelected = (id: string) => sel?.kind === 'neuron' && sel.id === id;
  const edgeSelected = (from: string, to: string) =>
    sel?.kind === 'edge' && sel.from === from && sel.to === to;
  /** Whether a connection belongs to the current selection (a neuron's, itself, or its layer's). */
  const related = (from: string, to: string) =>
    !sel ||
    (sel.kind === 'neuron' && (sel.id === from || sel.id === to)) ||
    (sel.kind === 'edge' && sel.from === from && sel.to === to) ||
    (sel.kind === 'layer' &&
      ((sel.id === 'input' && from.startsWith('x')) ||
        (sel.id === 'hidden' && (from.startsWith('H') || to.startsWith('H'))) ||
        (sel.id === 'output' && to === 'Out')));
  const nodeRelated = (id: string) =>
    !sel ||
    (sel.kind === 'neuron' &&
      (sel.id === id ||
        (sel.id === 'Out' && id.startsWith('H')) ||
        (sel.id.startsWith('H') && (id.startsWith('x') || id === 'Out')))) ||
    (sel.kind === 'edge' && (sel.from === id || sel.to === id)) ||
    (sel.kind === 'layer' &&
      ((sel.id === 'input' && id.startsWith('x')) ||
        (sel.id === 'hidden' && id.startsWith('H')) ||
        (sel.id === 'output' && id === 'Out')));
  const act = (s: NetSelection) => () => onSelect?.(s);
  const edge = (
    from: string,
    to: string,
    a: Pt,
    b: Pt,
    value: number,
    weight: number,
    phase: 'in' | 'out',
  ) => {
    const on = edgeSelected(from, to);
    // A selected neuron's incoming connections are highlighted, as are the ones the caller marks active.
    const lit = on || !!edgeActive?.(from, to) || (sel?.kind === 'neuron' && sel.id === to);
    const custom = edgeLabel?.(from, to) ?? null;
    // Written labels sit at 40% along an input connection (where the four inputs' lines are still apart) and at the
    // middle of a connection into Out.
    const at = phase === 'in' ? 0.4 : 0.38;
    const known = phase === 'in' ? show.inputs !== false : !!show.hidden;
    const start = phase === 'in' ? a : rim(a, b, R + 2);
    const end = rim(b, a, R + 6);
    const toName = to === 'Out' ? 'the output neuron' : `hidden neuron ${to}`;
    const fromName = from.startsWith('x') ? FEATURES[Number(from.slice(1))].name : `hidden neuron ${from}`;
    const shown = from.startsWith('x') ? num.input(value) : num.score(value);
    return (
      <g key={`${from}-${to}`} className={related(from, to) ? '' : 'p21-dim'}>
        <line
          x1={start.x}
          y1={start.y}
          x2={end.x}
          y2={end.y}
          className={`p21-edge${lit ? ' p21-edge-active' : ''}`}
          markerEnd="url(#p21-arrow-n)"
        />
        {onSelect && (
          <line
            x1={start.x}
            y1={start.y}
            x2={end.x}
            y2={end.y}
            className="p21-edge-hit"
            data-edge={`${from}-${to}`}
            {...pressable(
              `Connection from ${fromName} to ${toName}, weight ${num.param(weight)}${known ? `: carries ${shown}` : ''}`,
              on,
              act({ kind: 'edge', from, to }),
            )}
          />
        )}
        {flow === phase && (
          <Packet
            a={start}
            b={end}
            reduced={reduced}
            r={flowLabels ? (phase === 'in' ? 11 : 21) : 6}
            label={flowLabels ? shown : undefined}
            delay={phase === 'in' ? Number(from.slice(1)) * 90 : 0}
            duration={flowMs}
          />
        )}
        {custom !== null && (
          <text
            x={start.x + (end.x - start.x) * at}
            y={start.y + (end.y - start.y) * at - 7}
            textAnchor="middle"
            className="p21-edge-label"
            data-value={`edge-label-${from}-${to}`}
          >
            {custom}
          </text>
        )}
        {custom === null && on && known && (
          <text
            x={(start.x + end.x) / 2}
            y={(start.y + end.y) / 2 - 8}
            textAnchor="middle"
            className="p21-edge-label"
            data-value="edge-value"
          >
            carries {shown}
          </text>
        )}
      </g>
    );
  };
  const bands: ['input' | 'hidden' | 'output', string, { x: number; y: number; w: number; h: number }][] =
    narrow
      ? [
          ['input', 'Input layer', { x: 2, y: 2, w: W - 4, h: 92 }],
          ['hidden', 'Hidden layer', { x: 2, y: 186, w: W - 4, h: 100 }],
          ['output', 'Output layer', { x: 2, y: 356, w: W - 4, h: 140 }],
        ]
      : [
          ['input', 'Input layer', { x: 4, y: 8, w: 198, h: H - 16 }],
          ['hidden', 'Hidden layer', { x: 320, y: 8, w: 120, h: H - 16 }],
          ['output', 'Output layer', { x: 540, y: 8, w: 120, h: H - 16 }],
        ];
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className={`p21-net${narrow ? ' p21-net-narrow' : ''}`}
      role="group"
      aria-label="A network: four inputs, three hidden neurons, one output neuron"
      data-figure="network"
    >
      <defs>
        <marker
          id="p21-arrow-n"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerUnits="userSpaceOnUse"
          markerWidth="11"
          markerHeight="11"
          orient="auto-start-reverse"
        >
          <path d="M0 0 L10 5 L0 10 z" className="p21-arrowhead" />
        </marker>
      </defs>
      {layers &&
        bands.map(([id, name, r]) => (
          <g
            key={id}
            className={`p21-band${sel?.kind === 'layer' && sel.id === id ? ' p21-band-on' : ''}`}
            data-layer={id}
            {...pressable(
              `${name}: select to see its role`,
              sel?.kind === 'layer' && sel.id === id,
              act({ kind: 'layer', id }),
            )}
          >
            <rect x={r.x} y={r.y} width={r.w} height={r.h} rx={14} />
            <text
              x={narrow ? r.x + 8 : r.x + r.w / 2}
              y={narrow ? r.y + r.h - 8 : r.y + r.h - 6}
              textAnchor={narrow ? 'start' : 'middle'}
              className="p21-band-name"
            >
              {name}
            </text>
          </g>
        ))}
      {HID.map((h, j) =>
        !single || j === 1
          ? FEATURES.map((_, i) =>
              edge(`x${i}`, h, ins[i].out, hPos(j), trace.x[i], NETWORK.hidden[j].w[i], 'in'),
            )
          : null,
      )}
      {!single &&
        HID.map((h, j) => edge(h, 'Out', hPos(j), oPos, trace.hidden[j].score, NETWORK.output.w[j], 'out'))}
      {FEATURES.map((f, i) => (
        <g key={f.id} className={nodeRelated(`x${i}`) ? '' : 'p21-dim'}>
          <InputTile
            i={i}
            box={ins[i].box}
            narrow={narrow}
            value={show.inputs ? trace.x[i] : undefined}
            valueId={`net-x-${f.id}`}
            className={`p21-in-box${stageFocus === 'inputs' ? ' p21-stage-on' : ''}`}
          />
        </g>
      ))}
      {HID.map((h, j) =>
        !single || j === 1 ? (
          <g
            key={h}
            className={`p21-node${nodeRelated(h) || marks?.[h] === 'next' ? '' : ' p21-dim'}${marks?.[h] ? ` p21-node-${marks[h]}` : ''}`}
            data-neuron={single ? 'N' : h}
            data-mark={marks?.[h]}
            {...(onSelect && !single
              ? pressable(
                  `Hidden neuron ${h}${show.hidden ? `, output ${num.score(trace.hidden[j].score)}` : ''}`,
                  neuronSelected(h),
                  act({ kind: 'neuron', id: h }),
                )
              : {})}
          >
            <circle
              cx={hPos(j).x}
              cy={hPos(j).y}
              r={R}
              className={`p21-neuron${neuronSelected(h) ? ' p21-selected' : ''}${stageFocus === 'hidden' ? ' p21-stage-on' : ''}`}
            />
            {marks?.[h] === 'next' && (
              <circle cx={hPos(j).x} cy={hPos(j).y} r={R + 7} className="p21-next-ring" aria-hidden="true" />
            )}
            <text x={hPos(j).x} y={hPos(j).y + 5} textAnchor="middle" className="p21-neuron-id">
              {single ? 'N' : h}
            </text>
            {marks?.[h] && !narrow && (
              <text
                x={hPos(j).x}
                y={hPos(j).y - R - 12}
                textAnchor="middle"
                className={`p21-mark-text p21-mark-${marks[h]}`}
                aria-hidden="true"
              >
                {marks[h] === 'done' ? '✓ inspected' : 'inspect next'}
              </text>
            )}
            {show.hidden && !single && (
              <text
                x={hPos(j).x}
                y={narrow ? hPos(j).y + 46 : hPos(j).y - R - 7}
                textAnchor="middle"
                className="p21-node-value"
                data-value={`hidden-${h}`}
              >
                {num.score(trace.hidden[j].score)}
              </text>
            )}
          </g>
        ) : null,
      )}
      {!single && (
        <g
          className={`p21-node${nodeRelated('Out') ? '' : ' p21-dim'}`}
          data-neuron="Out"
          {...(onSelect
            ? pressable(
                `Output neuron${show.output ? `, score ${num.score(trace.output.score)}` : ''}`,
                neuronSelected('Out'),
                act({ kind: 'neuron', id: 'Out' }),
              )
            : {})}
        >
          <circle
            cx={oPos.x}
            cy={oPos.y}
            r={30}
            className={`p21-neuron p21-neuron-out${neuronSelected('Out') ? ' p21-selected' : ''}${stageFocus === 'output' ? ' p21-stage-on' : ''}`}
          />
          <text x={oPos.x} y={oPos.y + 5} textAnchor="middle" className="p21-neuron-id">
            Out
          </text>
          {show.output && (
            <text
              x={oPos.x}
              y={oPos.y + 52}
              textAnchor="middle"
              className="p21-node-value"
              data-value="out-score"
            >
              score {num.score(trace.output.score)}
            </text>
          )}
        </g>
      )}
      {single &&
        (() => {
          const a = rim(hPos(1), oPos, R + 2);
          const b = narrow ? { x: 180, y: 340 } : { x: W - 90, y: 170 };
          return (
            <g>
              <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} className="p21-edge" markerEnd="url(#p21-arrow-n)" />
              <text
                x={narrow ? b.x : b.x + 8}
                y={narrow ? b.y + 20 : b.y + 5}
                textAnchor={narrow ? 'middle' : 'start'}
                className="p21-in-name"
              >
                score
              </text>
            </g>
          );
        })()}
    </svg>
  );
}

/** A labelled numeric line: "name = value", for computation panels. */
export function Line({ children, value }: { children: ReactNode; value?: string }) {
  return (
    <p className="p21-line" data-value={value}>
      {children}
    </p>
  );
}
