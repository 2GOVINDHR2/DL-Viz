/**
 * Stage 3, Section 1 — From Gradients to Weight Updates (ADR-129). On Stage 2's house (100 m²) and network:
 *
 * 1. Trying other values of one weight (w G1→Out): the original and the modified network side by side, every value
 *    from an engine run with that one weight changed on a copy.
 * 2. What the gradient says: the engine's ∂L/∂w for a weight with a positive gradient and one with a negative
 *    gradient; the loss along each weight (engine runs), the tangent, and ΔL ≈ ∂L/∂w·Δw against the actual change.
 * 3. The update rule, derived from that first-order relationship, with a worked example.
 */
import { useMemo, useState } from 'react';
import { HOUSES, START_NETS, type Layer } from './experiment';
import { traceHouse, type Trace } from './gradients';
import { forwardValues } from './netdraw';
import { Closing } from './Stage1';
import { Guide } from './guide';
import { Choices, PName, ParamNet, fx, paramById, px, sig, sx, pText } from './s3common';
import { valueOf, withParam, type LayerGrad, type ParamRef } from './train';

export const NET: Layer[] = START_NETS.n2221;
export const HOUSE = HOUSES[0];

/** The engine's gradients of one trace, shaped like the layers. */
export const traceGrads = (t: Trace): LayerGrad[] => t.back.map((b) => ({ w: b.dw, b: b.db }));

/** The network on the house with one parameter set to v (a copy; the network itself is not changed). */
export const tryValue = (p: ParamRef, v: number): Trace => traceHouse(withParam(NET, p, v), HOUSE);

const W_OUT = paramById('w:G1-Out');
const W_IN = paramById('w:A-H2');

/* ================================================================== slide 1 */

const ALTS = [84, 87, 89, 91, 93, 96] as const;

/** Loss against the weight's value: the original and every value tried (engine runs). */
function TriedPlot({
  points,
  w0,
  cur,
}: {
  points: { w: number; L: number }[];
  w0: number;
  cur: number | null;
}) {
  const W = 380;
  const H = 170;
  const m = { l: 44, r: 12, t: 10, b: 30 };
  const xs = [80, 100];
  const top = Math.max(...points.map((p) => p.L), 1) * 1.1;
  const x = (w: number) => m.l + ((w - xs[0]) / (xs[1] - xs[0])) * (W - m.l - m.r);
  const y = (L: number) => H - m.b - (L / top) * (H - m.t - m.b);
  return (
    <figure className="s3-plot" data-value="s31-plot">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Loss at each weight value tried: ${points.map((p) => `w ${p.w}, L ${fx(p.L)}`).join('; ')}`}
      >
        <line x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} className="lv-svg-grid" />
        {[0, top / 2].map((t) => (
          <text key={t} x={m.l - 6} y={y(t) + 4} textAnchor="end" className="lv-svg-muted">
            {fx(t, 0)}
          </text>
        ))}
        {[80, 85, 90, 95, 100].map((w) => (
          <text key={w} x={x(w)} y={H - m.b + 16} textAnchor="middle" className="lv-svg-muted">
            {w}
          </text>
        ))}
        <text x={W - m.r} y={H - 2} textAnchor="end" className="lv-svg-muted">
          w G1→Out →
        </text>
        <text x={m.l} y={m.t + 2} className="lv-svg-muted">
          L
        </text>
        {points.map((p) => (
          <circle
            key={p.w}
            cx={x(p.w)}
            cy={y(p.L)}
            r={p.w === w0 ? 6 : p.w === cur ? 6 : 4}
            className={p.w === w0 ? 's3-dot-orig' : p.w === cur ? 's3-dot-cur' : 's3-dot'}
          />
        ))}
      </svg>
      <figcaption className="p21-hint">Ringed: the original weight. Filled: the value selected.</figcaption>
    </figure>
  );
}

export function S1Try() {
  const p = W_OUT;
  const w0 = valueOf(p, NET);
  const t0 = useMemo(() => traceHouse(NET, HOUSE), []);
  const [alt, setAlt] = useState<number | null>(null);
  const [tried, setTried] = useState<number[]>([]);
  const t1 = useMemo(() => (alt === null ? null : tryValue(p, alt)), [p, alt]);
  const pick = (v: number) => {
    setAlt(v);
    if (!tried.includes(v)) setTried([...tried, v]);
  };
  const shown = t1 ?? t0;
  const lower = tried.some((v) => v < w0);
  const higher = tried.some((v) => v > w0);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Stage 2 found every gradient without changing a single weight. Now change one: <PName p={p} />, from
        G1 to the output, on the {HOUSE.area} m² house (target y = {HOUSE.actual}). Everything else stays
        fixed.
      </p>
      <div className="p21-two p21-two-wide">
        <div>
          <ParamNet
            layers={alt === null ? NET : withParam(NET, p, alt)}
            values={forwardValues('n2221', shown)}
            sel={p.id}
            highlight={['G1-Out', 'G1', 'Out', 'Out-L', 'L']}
            label={`2–2–2–1 network, ${alt === null ? 'original' : `with w G1→Out = ${alt}`}: prediction ${fx(shown.yhat)}, loss ${fx(shown.loss)}`}
          />
          <p className="p21-hint" data-value="s31-showing">
            The network shows{' '}
            {alt === null ? 'the original weights' : `the modified copy (w G1→Out = ${alt})`}.
          </p>
        </div>
        <div className="p21-side">
          <Choices label="Try w G1→Out =" options={ALTS} value={alt} set={pick} name="s31-w" />
          <table className="lv-table s3-pair" data-value="s31-pair">
            <thead>
              <tr>
                <th scope="col" />
                <th scope="col" className="num">
                  Original
                </th>
                <th scope="col" className="num">
                  Modified
                </th>
                <th scope="col" className="num">
                  Change
                </th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">
                  <PName p={p} />
                </th>
                <td className="num" data-value="s31-w0">
                  {fx(w0)}
                </td>
                <td className="num" data-value="s31-w1">
                  {alt === null ? '—' : fx(alt)}
                </td>
                <td className="num">{alt === null ? '—' : sx(alt - w0)}</td>
              </tr>
              <tr>
                <th scope="row">Prediction ŷ</th>
                <td className="num" data-value="s31-y0">
                  {fx(t0.yhat)}
                </td>
                <td className="num" data-value="s31-y1">
                  {t1 ? fx(t1.yhat) : '—'}
                </td>
                <td className="num" data-value="s31-dy">
                  {t1 ? sx(t1.yhat - t0.yhat) : '—'}
                </td>
              </tr>
              <tr>
                <th scope="row">Loss L = (ŷ − y)²</th>
                <td className="num" data-value="s31-L0">
                  {fx(t0.loss)}
                </td>
                <td className="num" data-value="s31-L1">
                  {t1 ? fx(t1.loss) : '—'}
                </td>
                <td className="num" data-value="s31-dL">
                  {t1 ? sx(t1.loss - t0.loss) : '—'}
                </td>
              </tr>
            </tbody>
          </table>
          {t1 && alt !== null && (
            <p className="lr-math" data-value="s31-why">
              ŷ = w·a<sub>G1</sub> + …: Δŷ = Δw × a<sub>G1</sub> = {px(alt - w0)} × {fx(t0.layers[1].a[0])} ={' '}
              {sx(t1.yhat - t0.yhat)}
            </p>
          )}
          <TriedPlot
            points={[{ w: w0, L: t0.loss }, ...tried.map((v) => ({ w: v, L: tryValue(p, v).loss }))]}
            w0={w0}
            cur={alt}
          />
          <Guide
            name="s31"
            steps={[
              { text: 'Try a value below 90.', done: lower },
              { text: 'Try a value above 90.', done: higher },
            ]}
          />
          {lower && higher && (
            <Closing>
              ŷ = {fx(t0.yhat)} is above the target {HOUSE.actual}. Lowering this weight lowers ŷ and the loss
              (until ŷ passes 45); raising it does the opposite. Which way should the weight move? The next
              slide asks the gradient.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== slide 2 */

const DELTAS: Record<string, readonly number[]> = {
  'w:G1-Out': [-6, -3, -1, 1, 3, 6],
  'w:A-H2': [-0.06, -0.03, -0.01, 0.01, 0.03, 0.06],
};

/** L along one weight (engine runs) with the tangent at the current value, slope = the engine's gradient. */
function SlopePlot({ p, g, d }: { p: ParamRef; g: number; d: number | null }) {
  const w0 = valueOf(p, NET);
  const span = Math.abs(DELTAS[p.id].at(-1)!) * 1.6;
  const pts = useMemo(
    () =>
      Array.from({ length: 33 }, (_, i) => {
        const w = w0 - span + (2 * span * i) / 32;
        return { w, L: tryValue(p, w).loss };
      }),
    [p, w0, span],
  );
  const L0 = tryValue(p, w0).loss;
  const W = 400;
  const H = 190;
  const m = { l: 44, r: 12, t: 10, b: 30 };
  const top = Math.max(...pts.map((q) => q.L)) * 1.08;
  const bot = Math.min(0, ...pts.map((q) => q.L));
  const x = (w: number) => m.l + ((w - (w0 - span)) / (2 * span)) * (W - m.l - m.r);
  const y = (L: number) =>
    H - m.b - ((Math.min(top, Math.max(bot, L)) - bot) / (top - bot)) * (H - m.t - m.b);
  const tan = (w: number) => L0 + g * (w - w0);
  const tw = span * 0.75;
  return (
    <figure className="s3-plot" data-value="s32-plot">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Loss along ${pText(p)}: a curve through the engine's loss at 33 values; the tangent at ${fx(w0)} has slope ${fx(g)}`}
      >
        <line x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} className="lv-svg-grid" />
        <path
          d={pts.map((q, i) => `${i ? 'L' : 'M'}${x(q.w)},${y(q.L)}`).join(' ')}
          fill="none"
          className="s3-curve"
        />
        <line
          x1={x(w0 - tw)}
          y1={y(tan(w0 - tw))}
          x2={x(w0 + tw)}
          y2={y(tan(w0 + tw))}
          className="s3-tangent"
        />
        <circle cx={x(w0)} cy={y(L0)} r={5} className="s3-dot-orig" />
        {d !== null && (
          <>
            <circle cx={x(w0 + d)} cy={y(tryValue(p, w0 + d).loss)} r={5} className="s3-dot-cur" />
            <circle cx={x(w0 + d)} cy={y(tan(w0 + d))} r={4} className="s3-dot-tan" />
          </>
        )}
        <text x={W - m.r} y={H - 2} textAnchor="end" className="lv-svg-muted">
          {pText(p)} →
        </text>
        <text x={m.l} y={m.t + 2} className="lv-svg-muted">
          L
        </text>
        <text x={x(w0)} y={H - m.b + 16} textAnchor="middle" className="lv-svg-muted">
          {fx(w0, 2)}
        </text>
      </svg>
      <figcaption className="p21-hint">
        Curve: the loss from engine runs. Straight line: the tangent, slope ∂L/∂w. Filled dot: the actual loss
        after the change; small dot: what the tangent predicts.
      </figcaption>
    </figure>
  );
}

export function S1Grad() {
  const t0 = useMemo(() => traceHouse(NET, HOUSE), []);
  const grads = traceGrads(t0);
  const [pid, setPid] = useState<'w:G1-Out' | 'w:A-H2'>('w:G1-Out');
  const [d, setD] = useState<number | null>(null);
  const [seen, setSeen] = useState<Set<string>>(new Set());
  const p = pid === 'w:G1-Out' ? W_OUT : W_IN;
  const g = valueOf(p, grads);
  const w0 = valueOf(p, NET);
  const dp = Math.max(0, -Math.floor(Math.log10(Math.abs(DELTAS[p.id][2]))));
  const choose = (v: number) => {
    setD(v);
    setSeen(new Set(seen).add(`${pid}:${v > 0 ? '+' : '-'}`));
  };
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The gradient from Stage 2 predicts the change: for a small change Δw,{' '}
        <strong>ΔL ≈ (∂L/∂w) · Δw</strong>. Its sign says which direction raises the loss.
      </p>
      <div className="p21-two p21-two-wide">
        <div>
          <Choices
            label="Weight:"
            options={['w:G1-Out', 'w:A-H2'] as const}
            value={pid}
            set={(v) => {
              setPid(v);
              setD(null);
            }}
            name="s32-p"
            text={(v) => (v === 'w:G1-Out' ? 'w G1→Out' : 'w A→H2')}
          />
          <ParamNet
            layers={NET}
            values={forwardValues('n2221', t0)}
            sel={p.id}
            label={`2–2–2–1 network; selected ${pText(p)}, gradient ${fx(g)}`}
          />
          <p className="lr-math" data-value="s32-grad">
            <PName p={p} /> = {fx(w0)} · ∂L/∂
            <PName p={p} /> = <strong>{fx(g)}</strong> (engine, Stage 2) {g > 0 ? '> 0' : '< 0'}
          </p>
        </div>
        <div className="p21-side">
          <SlopePlot p={p} g={g} d={d} />
          <Choices
            label="Change Δw ="
            options={DELTAS[p.id]}
            value={d}
            set={choose}
            name="s32-d"
            text={(v) => sx(v, dp)}
          />
          <table className="lv-table s3-pair" data-value="s32-table">
            <thead>
              <tr>
                <th scope="col">Δw</th>
                <th scope="col" className="num">
                  Predicted ΔL ≈ ∂L/∂w · Δw
                </th>
                <th scope="col" className="num">
                  Actual ΔL (engine)
                </th>
              </tr>
            </thead>
            <tbody>
              {DELTAS[p.id].map((v) => {
                const a = tryValue(p, w0 + v).loss - t0.loss;
                return (
                  <tr key={v} className={v === d ? 's3-row-on' : undefined}>
                    <td className="num">{sx(v, dp)}</td>
                    <td className="num" data-value={`s32-pred:${v}`}>
                      {fx(g)} × {px(v, dp)} = {sx(g * v)}
                    </td>
                    <td className="num" data-value={`s32-act:${v}`}>
                      {sx(a)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="lr-math" data-value="s32-rule">
            {g > 0 ? (
              <>∂L/∂w &gt; 0: raising w raises L · lowering w lowers L (locally)</>
            ) : (
              <>∂L/∂w &lt; 0: raising w lowers L · lowering w raises L (locally)</>
            )}
          </p>
          <Guide
            name="s32"
            steps={[
              {
                text: 'For w G1→Out, try a negative and a positive Δw.',
                done: seen.has('w:G1-Out:-') && seen.has('w:G1-Out:+'),
              },
              {
                text: 'Switch to w A→H2 (negative gradient) and do the same.',
                done: seen.has('w:A-H2:-') && seen.has('w:A-H2:+'),
              },
            ]}
          />
          {seen.size >= 4 && (
            <Closing>
              Either way, moving <em>against</em> the sign of the gradient lowers the loss. The prediction is
              close for small Δw and drifts for large ones: the gradient describes the loss only near the
              current value.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== slide 3 */

const ETA = 0.0001;

export function S1Rule() {
  const t0 = useMemo(() => traceHouse(NET, HOUSE), []);
  const grads = traceGrads(t0);
  const [line, setLine] = useState(1);
  const [pid, setPid] = useState<'w:G1-Out' | 'w:A-H2'>('w:G1-Out');
  const p = pid === 'w:G1-Out' ? W_OUT : W_IN;
  const g = valueOf(p, grads);
  const w0 = valueOf(p, NET);
  const w1 = w0 - ETA * g;
  const actual = tryValue(p, w1).loss - t0.loss;
  const lines = [
    <>
      w<sub>new</sub> = w<sub>old</sub> + Δw
    </>,
    <>
      ΔL ≈ (∂L/∂w) · Δw{' '}
      <span className="lr-dv-note">
        (first order: only near w<sub>old</sub>)
      </span>
    </>,
    <>choose Δw = −η · ∂L/∂w, η &gt; 0 ⇒ ΔL ≈ −η · (∂L/∂w)² ≤ 0</>,
    <>
      <span className="s3-boxed">
        w<sub>new</sub> = w<sub>old</sub> − η · ∂L/∂w
      </span>
    </>,
  ];
  return (
    <div className="p21-body">
      <p className="p21-lede">From the observed relationship to a rule for changing a weight.</p>
      <div className="p21-two">
        <div className="p21-side">
          <ol className="s3-derive" data-value="s33-lines">
            {lines.slice(0, line).map((l, i) => (
              <li key={i} className="lr-math" data-value={`s33-line-${i + 1}`}>
                {l}
              </li>
            ))}
          </ol>
          <div className="lv-row">
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              onClick={() => setLine(Math.min(4, line + 1))}
              disabled={line >= 4}
              data-control="s33-next"
            >
              Next line ({line} of 4)
            </button>
          </div>
          {line >= 3 && (
            <p className="p21-hint">
              Why opposite: (∂L/∂w)² is never negative, so a step against the gradient makes the predicted ΔL
              zero or negative. With the sign of the gradient, it would be positive.
            </p>
          )}
          <table className="lv-table lv-small" data-value="s33-symbols">
            <tbody>
              <tr>
                <th scope="row">w</th>
                <td>the weight</td>
              </tr>
              <tr>
                <th scope="row">Δw</th>
                <td>
                  its change: w<sub>new</sub> − w<sub>old</sub>
                </td>
              </tr>
              <tr>
                <th scope="row">L</th>
                <td>the loss, (ŷ − y)² for this house</td>
              </tr>
              <tr>
                <th scope="row">∂L/∂w</th>
                <td>
                  the gradient: how L changes per unit of w, at w<sub>old</sub>
                </td>
              </tr>
              <tr>
                <th scope="row">η</th>
                <td>the learning rate: a positive number that sets the step size</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div className="p21-side">
          <Choices
            label="Worked example:"
            options={['w:G1-Out', 'w:A-H2'] as const}
            value={pid}
            set={setPid}
            name="s33-p"
            text={(v) => (v === 'w:G1-Out' ? 'w G1→Out' : 'w A→H2')}
          />
          {line >= 4 ? (
            <div className="lr-dv" data-value="s33-example">
              <dl className="lr-dv-grid">
                <dt>Values</dt>
                <dd className="lr-dv-math">
                  w<sub>old</sub> = {fx(w0)}, ∂L/∂w = {fx(g)}, η = {ETA}
                </dd>
                <dt>Substitute</dt>
                <dd className="lr-dv-math" data-value="s33-sub">
                  w<sub>new</sub> = {fx(w0)} − {ETA} × {px(g)} = {fx(w1, 6)}
                </dd>
                <dt>Predicted ΔL</dt>
                <dd className="lr-dv-math" data-value="s33-pred">
                  −η · (∂L/∂w)² = −{ETA} × {px(g)}² = {fx(-ETA * g * g, sig(ETA * g * g))}
                </dd>
                <dt>Actual ΔL</dt>
                <dd className="lr-dv-math" data-value="s33-act">
                  engine, only this weight changed: {fx(actual, sig(actual))}
                </dd>
              </dl>
            </div>
          ) : (
            <p className="lr-dv lr-dv-empty">The worked example appears with the boxed rule.</p>
          )}
          {line >= 4 && (
            <Closing>
              The rule moves each weight against its gradient, by an amount proportional to the gradient. How
              large η should be is the subject of Section 3; first, Section 2 applies the rule to every
              parameter at once.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}
