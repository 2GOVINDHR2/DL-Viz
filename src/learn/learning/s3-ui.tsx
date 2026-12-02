/**
 * Stage 3's shared pieces (ADR-132): predictions against targets, a loss curve with an update step drawn on it, the
 * interactive update equation θ_new = θ_old − η ∂L/∂θ (every factor selectable, explained below it), and a
 * learning-rate slider on a log scale. The network itself is `LiveNet` (s3viz.tsx); equations are `Tex` (KaTeX).
 */
import type { ReactNode } from 'react';
import { HOUSES } from './experiment';
import { SLIDER_STEPS, lrAt, posOf } from './s3-runs';
import { fx, lrText } from './s3common';
import { Tex, ad, tn, tp, texName } from './s3viz';
import type { ParamRef } from './train';

/** The three houses: each target (line) and prediction (bar); optionally a reference prediction (outlined bar). */
export function PredBars({
  preds,
  ref: refPreds,
  refLabel = 'before',
  name,
  hi,
}: {
  preds: number[];
  ref?: number[];
  refLabel?: string;
  name: string;
  /** The house shown on the network (emphasised). */
  hi?: number;
}) {
  const W = 360;
  const H = 170;
  const m = { l: 34, r: 8, t: 14, b: 30 };
  const ys = HOUSES.map((h) => h.actual);
  const top = Math.max(...preds, ...ys, ...(refPreds ?? [])) * 1.12;
  const bw = (W - m.l - m.r) / ys.length;
  const y = (v: number) => H - m.b - (Math.max(0, v) / top) * (H - m.t - m.b);
  return (
    <figure className="s3-plot s3-bars" data-value={name}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Predictions against targets: ${HOUSES.map((h, i) => `${h.area} m²: prediction ${fx(preds[i], 2)}, target ${h.actual}${refPreds ? `, ${refLabel} ${fx(refPreds[i], 2)}` : ''}`).join('; ')}`}
      >
        <line x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} className="lv-svg-grid" />
        {HOUSES.map((h, i) => {
          const x0 = m.l + i * bw;
          return (
            <g key={h.id} opacity={hi === undefined || hi === i ? 1 : 0.6}>
              {refPreds && (
                <rect
                  x={x0 + bw * 0.16}
                  y={y(refPreds[i])}
                  width={bw * 0.3}
                  height={y(0) - y(refPreds[i])}
                  className="s3-bar-ref"
                />
              )}
              <rect
                x={x0 + bw * (refPreds ? 0.5 : 0.25)}
                y={y(preds[i])}
                width={bw * (refPreds ? 0.3 : 0.5)}
                height={y(0) - y(preds[i])}
                className="s3-bar"
              />
              <line
                x1={x0 + bw * 0.08}
                x2={x0 + bw * 0.92}
                y1={y(h.actual)}
                y2={y(h.actual)}
                className="s3-target"
              />
              <text x={x0 + bw / 2} y={H - m.b + 15} textAnchor="middle" className="lv-svg-muted">
                {h.area} m²
              </text>
              <text x={x0 + bw / 2} y={H - 2} textAnchor="middle" className="s3-bar-err">
                {preds[i] - h.actual > 0 ? '+' : '−'}
                {fx(Math.abs(preds[i] - h.actual), 1)}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption className="s3-legend">
        <span className="s3-swatch s3-swatch-bar" /> prediction ŷ
        {refPreds && (
          <>
            <span className="s3-swatch s3-swatch-ref" /> {refLabel}
          </>
        )}
        <span className="s3-key s3-key-target" /> target y <span>· bottom row: error ŷ − y</span>
      </figcaption>
    </figure>
  );
}

export interface CurveStep {
  id: string;
  from: number;
  to: number;
  Lto: number;
  color: string;
  on: boolean;
  label: string;
}

/**
 * A loss curve L(x) with update steps drawn on it: the starting point, an arrow to where each step lands, and the
 * loss there. Points come from engine probes; nothing is interpolated except the line between computed points.
 */
export function StepCurve({
  pts,
  x0,
  L0,
  steps,
  xLabel,
  name,
  dec = 3,
  tangent,
}: {
  pts: { x: number; L: number }[];
  x0: number;
  L0: number;
  steps: CurveStep[];
  xLabel: string;
  name: string;
  dec?: number;
  /** Slope at x0, drawn as a dashed tangent. */
  tangent?: number;
}) {
  const W = 460;
  const H = 230;
  const m = { l: 46, r: 14, t: 18, b: 34 };
  const xs = pts.map((p) => p.x);
  const Ls = pts.map((p) => p.L);
  const xmin = Math.min(...xs);
  const xmax = Math.max(...xs);
  const lo = 0;
  const hi = Math.max(...Ls) * 1.08;
  const x = (v: number) => m.l + ((v - xmin) / (xmax - xmin || 1)) * (W - m.l - m.r);
  const y = (L: number) => H - m.b - ((Math.min(hi, Math.max(lo, L)) - lo) / (hi - lo)) * (H - m.t - m.b);
  const tw = (xmax - xmin) * 0.22;
  return (
    <figure className="s3-plot" data-value={name}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Loss L along ${xLabel}: from ${fx(L0)} at ${fx(x0, dec)}; ${steps.map((s) => `${s.label} lands at ${fx(s.to, dec)} with L ${fx(s.Lto)}`).join('; ')}`}
      >
        <defs>
          {steps.map((s) => (
            <marker
              key={s.id}
              id={`${name}-arrow-${s.id}`}
              viewBox="0 0 10 10"
              refX="9"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M0 0 L10 5 L0 10 z" fill={s.color} />
            </marker>
          ))}
        </defs>
        <line x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} className="lv-svg-grid" />
        {[0, hi / 2].map((v) => (
          <text key={v} x={m.l - 6} y={y(v) + 4} textAnchor="end" className="lv-svg-muted">
            {fx(v, 0)}
          </text>
        ))}
        <path
          d={pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.x)},${y(p.L)}`).join(' ')}
          fill="none"
          className="s3-curve"
        />
        {tangent !== undefined && (
          <line
            x1={x(x0 - tw)}
            y1={y(L0 - tangent * tw)}
            x2={x(x0 + tw)}
            y2={y(L0 + tangent * tw)}
            className="s3-tangent"
          />
        )}
        {steps.map((s, k) => {
          const yy = m.t + 4 + k * 12;
          return (
            <g key={s.id} opacity={s.on ? 1 : 0.3} data-step={s.id} data-on={s.on || undefined}>
              <line
                x1={x(s.from)}
                y1={yy}
                x2={x(s.to)}
                y2={yy}
                stroke={s.color}
                strokeWidth={s.on ? 3 : 2}
                markerEnd={`url(#${name}-arrow-${s.id})`}
              />
              <line x1={x(s.to)} x2={x(s.to)} y1={yy} y2={y(s.Lto)} stroke={s.color} strokeDasharray="2 3" />
              <circle
                cx={x(s.to)}
                cy={y(s.Lto)}
                r={s.on ? 6.5 : 5}
                fill={s.color}
                stroke="var(--lv-surface)"
                strokeWidth={2}
              />
            </g>
          );
        })}
        <circle cx={x(x0)} cy={y(L0)} r={6.5} className="s3-dot-orig" />
        <text x={x(x0)} y={H - m.b + 15} textAnchor="middle" className="lv-svg-muted">
          {fx(x0, dec)}
        </text>
        <text x={W - m.r} y={H - 4} textAnchor="end" className="lv-svg-muted">
          {xLabel} →
        </text>
        <text x={m.l} y={m.t - 6} className="lv-svg-muted">
          L
        </text>
      </svg>
    </figure>
  );
}

/* ------------------------------------------------------------------ the update equation */

export type UpdKey = 'new' | 'old' | 'eta' | 'grad' | 'step';
export const UPD_KEYS: UpdKey[] = ['new', 'old', 'eta', 'grad', 'step'];

/** Decimals that show a parameter's change (at least 4). */
const dd = (v: number) => Math.max(4, ad(v) + 1);

/**
 * θ_new = θ_old − η ∂L/∂θ for one parameter, written out; each factor is a button, with its value beneath it.
 * `after` is the engine's updated value (equal to the formula's, which the tests check).
 */
export function UpdateEquation({
  p,
  before,
  grad,
  lr,
  after,
  sel,
  onSel,
  name,
  showNew = true,
}: {
  p: ParamRef;
  before: number;
  grad: number;
  lr: number;
  after: number;
  sel: UpdKey | null;
  onSel: (k: UpdKey) => void;
  name: string;
  /** False until the update has been applied (the new value shows "?"). */
  showNew?: boolean;
}) {
  const n = texName(p);
  const d = -lr * grad;
  const F = (k: UpdKey, tex: string, value: string, label: string) => (
    <span className="s3-ueq-f">
      <button
        type="button"
        className="eq-sym s3-ueq-b"
        aria-pressed={sel === k}
        aria-label={label}
        onClick={() => onSel(k)}
        data-control={`${name}-f:${k}`}
      >
        <Tex tex={tex} />
      </button>
      <span className="eq-val" data-value={`${name}-v-${k}`}>
        {value}
      </span>
    </span>
  );
  return (
    <div className="eq s3-ueq" role="group" aria-label={`Update of ${p.id}`} data-equation={name}>
      <div className="eq-line">
        {F('new', `${n}^{\\text{new}}`, showNew ? fx(after, dd(d)) : '?', 'New value')}
        <span className="eq-op">=</span>
        {F('old', `${n}^{\\text{old}}`, fx(before, 4), 'Old value')}
        <span className="eq-op">−</span>
        {F('eta', '\\eta', lrText(lr), 'Learning rate')}
        <span className="eq-op">×</span>
        {F(
          'grad',
          `\\dfrac{\\partial L}{\\partial ${n}}`,
          fx(grad),
          'Gradient of the loss with respect to this parameter',
        )}
        <span className="eq-op s3-ueq-sep">⟹</span>
        {F('step', `\\Delta ${n}`, fx(d, dd(d)), 'The update amount')}
      </div>
    </div>
  );
}

/** What the selected factor of the update equation is, with its numbers. */
export function UpdateExplain({
  p,
  sel,
  before,
  grad,
  lr,
  after,
  houses,
  name,
}: {
  p: ParamRef;
  sel: UpdKey | null;
  before: number;
  grad: number;
  lr: number;
  after: number;
  /** Each house's gradient of its own loss, from the backward pass (their mean is `grad`). */
  houses: number[];
  name: string;
}) {
  const n = texName(p);
  const d = -lr * grad;
  const what = p.kind === 'w' ? 'weight' : 'bias';
  const rows: Record<UpdKey, { title: string; tex: string; note: ReactNode }> = {
    old: {
      title: `The current ${what}`,
      tex: `${n}^{\\text{old}} = ${tn(before, 4)}`,
      note: 'Its value before this update: here, the starting value.',
    },
    eta: {
      title: 'The learning rate η',
      tex: `\\eta = ${lr}`,
      note: 'Chosen before the update; the same for every weight and bias. Section 2 looks at its effect.',
    },
    grad: {
      title: 'The gradient, from backpropagation',
      tex: `\\frac{\\partial L}{\\partial ${n}} = \\tfrac13\\big(${houses
        .map((g) => tn(g))
        .join(' + ')
        .replace(/\+ -/g, '- ')}\\big) = ${tn(grad)}`,
      note: (
        <>
          L averages the three houses, so its gradient averages theirs. {grad > 0 ? '> 0' : '< 0'}: increasing
          the {what} {grad > 0 ? 'raises' : 'lowers'} L, so the update {grad > 0 ? 'decreases' : 'increases'}{' '}
          it.
        </>
      ),
    },
    step: {
      title: 'The update',
      tex: `\\Delta ${n} = -\\eta\\,\\frac{\\partial L}{\\partial ${n}} = -${lr}\\times ${tp(grad)} = ${tn(d, dd(d))}`,
      note: 'Opposite in sign to the gradient: a step towards lower loss.',
    },
    new: {
      title: `The new ${what}`,
      tex: `${n}^{\\text{new}} = ${tn(before, 4)} ${d < 0 ? '-' : '+'} ${tn(Math.abs(d), dd(d))} = ${tn(after, dd(d))}`,
      note: 'The value the network uses from now on.',
    },
  };
  if (!sel)
    return (
      <div className="eq-explain eq-explain-empty" data-value={`${name}-explain`}>
        Select any part of the equation.
      </div>
    );
  const r = rows[sel];
  return (
    <div className="eq-explain" aria-live="polite" data-value={`${name}-explain`} data-kind={sel}>
      <p className="eq-explain-title">{r.title}</p>
      <Tex block tex={r.tex} name={`${name}-explain-math`} />
      <p className="p21-hint">{r.note}</p>
    </div>
  );
}

/* ------------------------------------------------------------------ learning-rate slider */

export function LrSlider({
  value,
  set,
  range,
  name,
  label = 'Learning rate η',
}: {
  value: number;
  set: (v: number) => void;
  range: readonly [number, number];
  name: string;
  label?: string;
}) {
  const id = `${name}-slider`;
  return (
    <div className="s3-slider">
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        type="range"
        min={0}
        max={SLIDER_STEPS}
        step={1}
        value={posOf(value, range)}
        onChange={(e) => set(lrAt(Number(e.target.value), range))}
        aria-valuetext={`η = ${value}`}
        data-control={id}
      />
      <output htmlFor={id} data-value={`${name}-eta`}>
        η = {String(value)}
      </output>
    </div>
  );
}
