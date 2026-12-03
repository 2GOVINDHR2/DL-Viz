/**
 * Stage 3's shared pieces (ADR-132, ADR-133): the houses' prices as grouped bars (hover or focus to inspect), the
 * coloured loss-comparison box, a loss-per-iteration chart, the interactive update equation θ_new = θ_old − η ∂L/∂θ
 * (every factor selectable, explained below it), and a learning-rate slider on a log scale. The network itself is
 * `LiveNet` (s3viz.tsx); equations are `Tex` (KaTeX).
 */
import { useState, type ReactNode } from 'react';
import { HOUSES } from './experiment';
import { SLIDER_STEPS, lrAt, posOf } from './s3-runs';
import { fx, lrText } from './s3common';
import { Change, Tex, ad, tn, tp, texName } from './s3viz';
import type { ParamRef } from './train';

/* ------------------------------------------------------------------ the houses' prices as grouped bars */

export type BarKind = 'pred' | 'before' | 'actual';
export interface BarSeries {
  key: string;
  label: string;
  kind: BarKind;
  values: number[];
}
const houseName = (i: number) => `House ${i + 1}`;
const houseDesc = (i: number) => `${HOUSES[i].area} m², ${HOUSES[i].rooms} rooms`;
const lakh = (v: number) => `₹${fx(v, 2)} lakh`;

/**
 * Predicted and actual prices of the three houses, one group per house. Hovering (or focusing) a bar shows its value;
 * hovering (or focusing) a house shows its prediction, actual price and absolute error. Every value is passed in from
 * the engine, so the tooltips always show the latest computation.
 */
export function HouseBars({
  series,
  name,
  title = 'Predicted vs Actual House Prices',
}: {
  series: BarSeries[];
  name: string;
  title?: string;
}) {
  const [tip, setTip] = useState<{ i: number; key: string | null } | null>(null);
  const W = 640;
  const H = 300;
  const m = { l: 64, r: 12, t: 16, b: 52 };
  const max = Math.max(...series.flatMap((s) => s.values));
  const stepY = max > 120 ? 50 : 20;
  const top = Math.ceil((max * 1.08) / stepY) * stepY;
  const ticks = Array.from({ length: top / stepY + 1 }, (_, k) => k * stepY);
  const gw = (W - m.l - m.r) / HOUSES.length;
  const y = (v: number) => H - m.b - (Math.max(0, v) / top) * (H - m.t - m.b);
  const inner = gw * 0.72;
  const bw = inner / series.length;
  const pred = series.find((s) => s.kind === 'pred')!;
  const before = series.find((s) => s.kind === 'before');
  const actual = series.find((s) => s.kind === 'actual')!;
  const barX = (i: number, k: number) => m.l + i * gw + (gw - inner) / 2 + k * bw;
  const tipBox = () => {
    if (!tip) return null;
    const { i, key } = tip;
    const s = key ? series.find((x) => x.key === key) : undefined;
    const cx = s ? barX(i, series.indexOf(s)) + bw / 2 : m.l + i * gw + gw / 2;
    const top0 = s ? y(s.values[i]) : y(Math.max(...series.map((x) => x.values[i])));
    return (
      <div
        className="s3-tip"
        role="status"
        data-value={`${name}-tip`}
        style={{ left: `${(cx / W) * 100}%`, top: `${(top0 / H) * 100}%` }}
      >
        <strong>
          {houseName(i)} · {houseDesc(i)}
        </strong>
        {s ? (
          <span>
            {s.label}: {lakh(s.values[i])}
          </span>
        ) : (
          <>
            {before && (
              <span>
                {before.label}: {lakh(before.values[i])}
              </span>
            )}
            <span>
              {pred.label}: {lakh(pred.values[i])}
            </span>
            <span>Actual price: {lakh(actual.values[i])}</span>
            <span>Absolute error: {lakh(Math.abs(pred.values[i] - actual.values[i]))}</span>
          </>
        )}
      </div>
    );
  };
  return (
    <figure className="s3-plot s3-hbars" data-value={name}>
      <figcaption className="s3-plot-title">{title}</figcaption>
      <div className="s3-hbars-box" onMouseLeave={() => setTip(null)}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          role="group"
          aria-label={`${title}. Hover or focus a house or a bar to inspect it.`}
        >
          {ticks.map((t) => (
            <g key={t}>
              <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} className="lv-svg-grid" />
              <text x={m.l - 8} y={y(t) + 4} textAnchor="end" className="lv-svg-muted">
                {t}
              </text>
            </g>
          ))}
          <text
            transform={`translate(16 ${(H - m.b + m.t) / 2}) rotate(-90)`}
            textAnchor="middle"
            className="lv-svg-muted"
          >
            House price (₹ lakh)
          </text>
          {HOUSES.map((h, i) => {
            const on = tip?.i === i;
            return (
              <g
                key={h.id}
                role="group"
                tabIndex={0}
                aria-label={`${houseName(i)}, ${houseDesc(i)}: ${before ? `${before.label} ${lakh(before.values[i])}, ` : ''}${pred.label} ${lakh(pred.values[i])}, actual ${lakh(actual.values[i])}, absolute error ${lakh(Math.abs(pred.values[i] - actual.values[i]))}`}
                className="s3-hb-group"
                data-on={on || undefined}
                onFocus={(e) => e.target === e.currentTarget && setTip({ i, key: null })}
                onBlur={() => setTip(null)}
                data-value={`${name}-house-${i}`}
              >
                <rect
                  x={m.l + i * gw + 4}
                  y={m.t}
                  width={gw - 8}
                  height={H - m.b - m.t}
                  className="s3-hb-bg"
                  onMouseEnter={() => setTip({ i, key: null })}
                />
                {series.map((s, k) => (
                  <rect
                    key={s.key}
                    x={barX(i, k) + 2}
                    y={y(s.values[i])}
                    width={bw - 4}
                    height={y(0) - y(s.values[i])}
                    className={`s3-hb s3-hb-${s.kind}`}
                    data-on={(on && tip?.key === s.key) || undefined}
                    role="img"
                    tabIndex={0}
                    aria-label={`${houseName(i)}, ${s.label}: ${lakh(s.values[i])}`}
                    onMouseEnter={() => setTip({ i, key: s.key })}
                    onMouseLeave={() => setTip({ i, key: null })}
                    onFocus={() => setTip({ i, key: s.key })}
                    data-value={`${name}-bar-${s.key}-${i}`}
                    data-v={s.values[i]}
                  />
                ))}
                <text x={m.l + i * gw + gw / 2} y={H - m.b + 18} textAnchor="middle" className="s3-hb-name">
                  {houseName(i)}
                </text>
                <text x={m.l + i * gw + gw / 2} y={H - m.b + 36} textAnchor="middle" className="lv-svg-muted">
                  {h.area} m² · {h.rooms} rooms
                </text>
              </g>
            );
          })}
        </svg>
        {tipBox()}
      </div>
      <p className="s3-legend s3-hb-legend">
        {series.map((s) => (
          <span key={s.key}>
            <span className={`s3-swatch s3-hb-sw-${s.kind}`} /> {s.label}
          </span>
        ))}
      </p>
    </figure>
  );
}

/* ------------------------------------------------------------------ the loss comparison box */

/**
 * The loss before and after a change, coloured by what the engine's numbers did: green when it fell, red when it
 * rose, neutral when it is unchanged (or when nothing has changed yet).
 */
export function LossBox({
  a,
  b,
  changed,
  name,
  idle,
}: {
  a: number;
  b: number;
  /** False: nothing has changed yet (neutral, only the current loss). */
  changed: boolean;
  name: string;
  /** What the neutral box says before any change. */
  idle: ReactNode;
}) {
  const state = !changed || b === a ? 'same' : b < a ? 'down' : 'up';
  return (
    <div className="s3-lossbox" data-state={state} data-value={name} aria-live="polite">
      <p className="s3-lossbox-v">
        Loss L (MSE):{' '}
        {changed ? (
          <Change a={a} b={b} name={`${name}-L`} />
        ) : (
          <strong data-value={`${name}-L`}>{fx(a)}</strong>
        )}
      </p>
      <p className="s3-lossbox-read" data-value={`${name}-read`}>
        {!changed
          ? idle
          : state === 'down'
            ? 'Loss decreased — predictions improved overall.'
            : state === 'up'
              ? 'Loss increased — predictions became worse overall.'
              : 'Loss unchanged — overall, the predictions are as good as before.'}
      </p>
    </div>
  );
}

/* ------------------------------------------------------------------ loss per iteration */

export interface LossSeries {
  key: string;
  label: string;
  values: number[];
  color: string;
  dash?: string;
}

/**
 * Loss against iteration on a log axis, several runs; one can be emphasised. Values come from engine runs. With
 * `iters` and `range` the axes are fixed, so a run can be drawn while it trains without the axes moving.
 */
export function LossChart({
  series,
  emphasis,
  name,
  title,
  iters,
  range,
  start,
}: {
  series: LossSeries[];
  emphasis?: string;
  name: string;
  title: string;
  /** The last iteration on the x axis (default: the longest series). */
  iters?: number;
  /** The losses the y axis must cover (default: the series' own). */
  range?: [number, number];
  /** The starting loss, marked at iteration 0 (default: the first series' first value). */
  start?: number;
}) {
  const W = 900;
  const H = 330;
  const m = { l: 70, r: 20, t: 14, b: 52 };
  const n = iters ?? Math.max(...series.map((s) => s.values.length)) - 1;
  const all = [...series.flatMap((s) => s.values), ...(range ?? [])].filter(
    (v) => v > 0 && Number.isFinite(v),
  );
  const lo = Math.floor(Math.log10(Math.min(...all)));
  const hi = Math.ceil(Math.log10(Math.max(...all)));
  const L0 = start ?? series[0]?.values[0];
  const x = (i: number) => m.l + (i / n) * (W - m.l - m.r);
  const y = (v: number) => H - m.b - ((Math.log10(v) - lo) / (hi - lo || 1)) * (H - m.t - m.b);
  const decades = Array.from({ length: hi - lo + 1 }, (_, k) => lo + k);
  const xt = Array.from({ length: 5 }, (_, k) => Math.round((n * k) / 4));
  const order = [...series].sort((p, q) => (p.key === emphasis ? 1 : 0) - (q.key === emphasis ? 1 : 0));
  return (
    <figure className="s3-plot s3-losschart" data-value={name}>
      <figcaption className="s3-plot-title">{title}</figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${title}: ${series.length ? series.map((s) => `${s.label} from ${fx(s.values[0])} to ${fx(s.values[s.values.length - 1])}`).join('; ') : 'no run yet'}`}
      >
        {decades.map((e) => (
          <g key={e}>
            <line x1={m.l} x2={W - m.r} y1={y(10 ** e)} y2={y(10 ** e)} className="lv-svg-grid" />
            <text x={m.l - 8} y={y(10 ** e) + 4} textAnchor="end" className="lv-svg-muted">
              {10 ** e >= 1 ? String(10 ** e) : (10 ** e).toPrecision(1)}
            </text>
          </g>
        ))}
        {xt.map((i) => (
          <text key={i} x={x(i)} y={H - m.b + 18} textAnchor="middle" className="lv-svg-muted">
            {i}
          </text>
        ))}
        <text x={(m.l + W - m.r) / 2} y={H - 8} textAnchor="middle" className="lv-svg-muted">
          Iteration (one gradient-descent update of all 15 parameters each)
        </text>
        <text
          transform={`translate(18 ${(H - m.b + m.t) / 2}) rotate(-90)`}
          textAnchor="middle"
          className="lv-svg-muted"
        >
          Loss L (MSE, log scale)
        </text>
        {order.map((s) => {
          const on = !emphasis || s.key === emphasis;
          const vs = s.values;
          return (
            <g key={s.key} opacity={on ? 1 : 0.28} data-series={s.key} data-on={on || undefined}>
              <path
                d={vs
                  .map((v, i) => (v > 0 && Number.isFinite(v) ? `${i ? 'L' : 'M'}${x(i)},${y(v)}` : ''))
                  .join(' ')}
                fill="none"
                stroke={s.color}
                strokeWidth={on ? 2.6 : 1.6}
                strokeDasharray={s.dash}
                strokeLinejoin="round"
              />
              {on && <circle cx={x(vs.length - 1)} cy={y(vs[vs.length - 1])} r={5} fill={s.color} />}
            </g>
          );
        })}
        {L0 !== undefined && <circle cx={x(0)} cy={y(L0)} r={5} className="s3-dot-orig" />}
      </svg>
      <p className="s3-legend">
        {series.map((s) => (
          <span key={s.key}>
            <svg width="28" height="8" aria-hidden="true">
              <line x1="0" x2="28" y1="4" y2="4" stroke={s.color} strokeWidth="3" strokeDasharray={s.dash} />
            </svg>{' '}
            {s.label}
          </span>
        ))}
      </p>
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
  notes,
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
  /** Replacement titles and notes for some factors (slide 2's wording); slide 5 uses the defaults. */
  notes?: Partial<Record<UpdKey, { title: string; note: ReactNode }>>;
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
  const r = { ...rows[sel], ...notes?.[sel] };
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
