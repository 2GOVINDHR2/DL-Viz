/**
 * Stage 3, Section 1 — From Gradients to Weight Updates (ADR-129, refined in ADR-130). On Stage 2's house (100 m²) and
 * network, with the network as the teaching surface:
 *
 * 1. Changing one weight (w G1→Out): choose a value; the change travels through the network, step by step
 *    (weight → the output's weighted input → prediction → loss), every value from an engine run on a copy.
 * 2. What the gradient says: the engine's ∂L/∂w for a weight with a positive gradient and one with a negative gradient;
 *    the loss along each weight (engine runs), the tangent, the step, the predicted and the actual change, and the gap.
 * 3. The update rule, derived from that first-order relationship, each line lit on a zoomed loss curve.
 */
import { useMemo, useState } from 'react';
import { Disclosure } from '../components/ui';
import { HOUSES, START_NETS, type Layer } from './experiment';
import { traceHouse, type Trace } from './gradients';
import { Closing } from './Stage1';
import { Guide } from './guide';
import { Choices, PName, fx, pText, paramById, px, sx, useTicker } from './s3common';
import { LiveNet, Tex, texName, tn, tp } from './s3viz';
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
/** The steps of the change through the network, and what each lights. */
const CHAIN = [
  { name: 'weight', marks: ['G1-Out', 'G1'] },
  { name: 'weighted input of Out', marks: ['G1-Out', 'G1', 'Out'] },
  { name: 'prediction', marks: ['G1-Out', 'G1', 'Out'] },
  { name: 'loss', marks: ['G1-Out', 'G1', 'Out', 'Out-L', 'L'] },
];
const CHAIN_MS = 900;

/** Loss against the weight's value: the original and every value tried (engine runs); a tried value can be selected. */
function TriedPlot({
  points,
  w0,
  cur,
  pick,
}: {
  points: { w: number; L: number }[];
  w0: number;
  cur: number | null;
  pick: (w: number) => void;
}) {
  const W = 380;
  const H = 160;
  const m = { l: 44, r: 12, t: 10, b: 30 };
  const xs = [80, 100];
  const top = Math.max(...points.map((p) => p.L), 1) * 1.1;
  const x = (w: number) => m.l + ((w - xs[0]) / (xs[1] - xs[0])) * (W - m.l - m.r);
  const y = (L: number) => H - m.b - (L / top) * (H - m.t - m.b);
  return (
    <figure className="s3-plot" data-value="s31-plot">
      <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label="Loss at each weight value tried">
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
            r={p.w === w0 || p.w === cur ? 7 : 5}
            className={`${p.w === w0 ? 's3-dot-orig' : p.w === cur ? 's3-dot-cur' : 's3-dot'}${p.w === w0 ? '' : ' s3-dot-pick'}`}
            {...(p.w === w0
              ? { 'aria-label': `original w ${p.w}: L ${fx(p.L)}`, role: 'img' }
              : {
                  role: 'button',
                  tabIndex: 0,
                  'aria-pressed': p.w === cur,
                  'aria-label': `w ${p.w}: L ${fx(p.L)}`,
                  onClick: () => pick(p.w),
                  onKeyDown: (e: React.KeyboardEvent) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      pick(p.w);
                    }
                  },
                  'data-control': `s31-dot:${p.w}`,
                })}
          />
        ))}
      </svg>
      <figcaption className="p21-hint">
        Ringed: the original weight. Each value tried is a point; select one to show it again.
      </figcaption>
    </figure>
  );
}

export function S1Try() {
  const p = W_OUT;
  const w0 = valueOf(p, NET);
  const t0 = useMemo(() => traceHouse(NET, HOUSE), []);
  const [alt, setAlt] = useState<number | null>(null);
  const [tried, setTried] = useState<number[]>([]);
  const [stage, setStage] = useState(CHAIN.length - 1);
  const [playing, setPlaying] = useState(false);
  const t1 = useMemo(() => (alt === null ? null : tryValue(p, alt)), [p, alt]);
  useTicker(
    playing,
    CHAIN_MS,
    () => {
      setStage((s) => Math.min(CHAIN.length - 1, s + 1));
      return stage + 1 < CHAIN.length - 1;
    },
    () => setPlaying(false),
  );
  const pick = (v: number) => {
    setAlt(v);
    if (!tried.includes(v)) setTried([...tried, v]);
    setStage(0);
    setPlaying(true);
  };
  const shown = t1 ?? t0;
  const lower = tried.some((v) => v < w0);
  const higher = tried.some((v) => v > w0);
  const aG1 = t0.layers[1].a[0];
  const dw = alt === null ? 0 : alt - w0;
  const notes: Record<string, string> = {};
  if (t1 && stage >= 1) notes.Out = `Δz ${sx(t1.layers[2].z[0] - t0.layers[2].z[0])}`;
  const chainTex = t1
    ? [
        `\\Delta w = ${alt} - ${tn(w0, 0)} = ${tn(dw, 0)}`,
        `\\Delta z_{\\text{Out}} = \\Delta w\\cdot a_{\\text{G1}} = ${tp(dw, 0)}\\times ${tn(aG1)} = ${tn(t1.layers[2].z[0] - t0.layers[2].z[0])}`,
        `\\Delta \\hat y = \\Delta z_{\\text{Out}}\\;(\\text{no activation}):\\; ${tn(t0.yhat)} \\to ${tn(t1.yhat)}`,
        `L = (\\hat y - ${HOUSE.actual})^2:\\; ${tn(t0.loss)} \\to ${tn(t1.loss)} \\quad (\\Delta L = ${tn(t1.loss - t0.loss)})`,
      ]
    : [];
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Stage 2 found every gradient without changing a single weight. Now change one: <PName p={p} />, from
        G1 to the output, on the {HOUSE.area} m² house (target y = {HOUSE.actual}). Everything else stays
        fixed.
      </p>
      <div className="s3-stage">
        <div>
          <Choices label="Try w G1→Out =" options={ALTS} value={alt} set={pick} name="s31-w" />
          <LiveNet
            name="s31-net"
            layers={alt === null ? NET : withParam(NET, p, alt)}
            trace={shown}
            sel={p.id}
            notes={notes}
            highlight={alt === null ? ['G1-Out', 'G1', 'Out', 'Out-L', 'L'] : CHAIN[stage].marks}
            label={`2–2–2–1 network, ${alt === null ? 'original' : `with w G1→Out = ${alt}`}: prediction ${fx(shown.yhat)}, loss ${fx(shown.loss)}`}
          />
          <p className="p21-hint" data-value="s31-showing">
            The network shows{' '}
            {alt === null ? 'the original weights' : `the modified copy (w G1→Out = ${alt})`}.
          </p>
        </div>
        <div className="s3-aside">
          {t1 && alt !== null ? (
            <div className="s3-phase" data-value="s31-why" data-stage={stage}>
              <p className="s3-phase-title">The change, step by step</p>
              {chainTex.map((tx, i) => (
                <div key={i} className={i <= stage ? '' : 's3-pending'} aria-hidden={i > stage || undefined}>
                  <Tex block tex={tx} name={`s31-chain-${i}`} />
                </div>
              ))}
            </div>
          ) : (
            <p className="lr-dv lr-dv-empty">Choose a value: the change travels through the network.</p>
          )}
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
          <TriedPlot
            points={[{ w: w0, L: t0.loss }, ...tried.map((v) => ({ w: v, L: tryValue(p, v).loss }))]}
            w0={w0}
            cur={alt}
            pick={pick}
          />
        </div>
      </div>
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
          (until ŷ passes 45); raising it does the opposite. Which way should the weight move? The next slide
          asks the gradient.
        </Closing>
      )}
    </div>
  );
}

/* ================================================================== slide 2 */

const DELTAS: Record<string, readonly number[]> = {
  'w:G1-Out': [-6, -3, -1, 1, 3, 6],
  'w:A-H2': [-0.06, -0.03, -0.01, 0.01, 0.03, 0.06],
};

/**
 * The loss along one weight (engine runs) with the tangent at the current value (slope = the engine's gradient), the
 * step Δw, the tangent's prediction, the actual loss, and the gap between them.
 */
function SlopePlot({
  p,
  g,
  d,
  span: spanIn,
  show = { tangent: true, step: true, after: true },
  name = 's32-plot',
}: {
  p: ParamRef;
  g: number;
  d: number | null;
  span?: number;
  show?: { tangent?: boolean; step?: boolean; after?: boolean; dir?: boolean };
  name?: string;
}) {
  const w0 = valueOf(p, NET);
  const span = spanIn ?? Math.abs(DELTAS[p.id].at(-1)!) * 1.6;
  const pts = useMemo(
    () =>
      Array.from({ length: 33 }, (_, i) => {
        const w = w0 - span + (2 * span * i) / 32;
        return { w, L: tryValue(p, w).loss };
      }),
    [p, w0, span],
  );
  const L0 = tryValue(p, w0).loss;
  const W = 420;
  const H = 210;
  const m = { l: 48, r: 14, t: 14, b: 32 };
  const Ls = pts.map((q) => q.L);
  const top = Math.max(...Ls);
  const bot = Math.min(...Ls);
  const pad = (top - bot) * 0.12 || 1;
  const lo = bot - pad;
  const hi = top + pad;
  const x = (w: number) => m.l + ((w - (w0 - span)) / (2 * span)) * (W - m.l - m.r);
  const y = (L: number) => H - m.b - ((Math.min(hi, Math.max(lo, L)) - lo) / (hi - lo)) * (H - m.t - m.b);
  const tan = (w: number) => L0 + g * (w - w0);
  const tw = span * 0.8;
  const La = d === null ? null : tryValue(p, w0 + d).loss;
  const dec = span < 0.01 ? 5 : span < 1 ? 3 : 2;
  return (
    <figure className="s3-plot" data-value={name}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Loss along ${pText(p)}: the engine's loss at 33 values; the tangent at ${fx(w0)} has slope ${fx(g)}${d !== null && La !== null ? `; a change of ${d} gives an actual loss ${fx(La)} and a predicted ${fx(tan(w0 + d))}` : ''}`}
      >
        <text x={m.l - 6} y={y(top) + 4} textAnchor="end" className="lv-svg-muted">
          {fx(top, 2)}
        </text>
        <text x={m.l - 6} y={y(bot) + 4} textAnchor="end" className="lv-svg-muted">
          {fx(bot, 2)}
        </text>
        <path
          d={pts.map((q, i) => `${i ? 'L' : 'M'}${x(q.w)},${y(q.L)}`).join(' ')}
          fill="none"
          className="s3-curve"
        />
        {show.tangent && (
          <line
            x1={x(w0 - tw)}
            y1={y(tan(w0 - tw))}
            x2={x(w0 + tw)}
            y2={y(tan(w0 + tw))}
            className="s3-tangent"
            data-value={`${name}-tangent`}
          />
        )}
        <circle cx={x(w0)} cy={y(L0)} r={6} className="s3-dot-orig" />
        {show.dir && (
          <g data-value={`${name}-dir`}>
            <line
              x1={x(w0)}
              y1={y(L0) + 18}
              x2={x(w0 - Math.sign(g) * span * 0.45)}
              y2={y(L0) + 18}
              className="s3-step"
              markerEnd="url(#s3-arrow)"
            />
            <text
              x={x(w0 - Math.sign(g) * span * 0.25)}
              y={y(L0) + 34}
              textAnchor="middle"
              className="s3-step-text"
            >
              −η ∂L/∂w
            </text>
          </g>
        )}
        {d !== null && La !== null && show.step && (
          <g data-value={`${name}-step`}>
            <line
              x1={x(w0)}
              y1={m.t + 8}
              x2={x(w0 + d)}
              y2={m.t + 8}
              className="s3-step"
              markerEnd="url(#s3-arrow)"
            />
            <line x1={x(w0)} x2={x(w0)} y1={m.t + 2} y2={y(L0)} className="s3-guide" />
            <line x1={x(w0 + d)} x2={x(w0 + d)} y1={m.t + 2} y2={y(lo)} className="s3-guide" />
            <text x={(x(w0) + x(w0 + d)) / 2} y={m.t + 24} textAnchor="middle" className="s3-step-text">
              Δw {d > 0 ? '+' : '−'}
              {fx(Math.abs(d), dec)}
            </text>
          </g>
        )}
        {d !== null && La !== null && show.after && (
          <g data-value={`${name}-after`}>
            {show.tangent && (
              <>
                <line x1={x(w0 + d)} x2={x(w0 + d)} y1={y(tan(w0 + d))} y2={y(La)} className="s3-gap" />
                <circle cx={x(w0 + d)} cy={y(tan(w0 + d))} r={5} className="s3-dot-tan" />
              </>
            )}
            <circle cx={x(w0 + d)} cy={y(La)} r={6} className="s3-dot-cur" />
          </g>
        )}
        <defs>
          <marker
            id="s3-arrow"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="8"
            markerHeight="8"
            orient="auto-start-reverse"
          >
            <path d="M0 0 L10 5 L0 10 z" className="s3-arrowhead" />
          </marker>
        </defs>
        <text x={W - m.r} y={H - 4} textAnchor="end" className="lv-svg-muted">
          {pText(p)} →
        </text>
        <text x={m.l} y={m.t} className="lv-svg-muted">
          L
        </text>
        <text x={x(w0)} y={H - m.b + 16} textAnchor="middle" className="lv-svg-muted">
          {fx(w0, 2)}
        </text>
      </svg>
      <figcaption className="s3-legend">
        <span className="s3-key" /> loss (engine) <span className="s3-key s3-key-tan" /> tangent, slope ∂L/∂w{' '}
        <span className="s3-dotkey s3-dotkey-act" /> actual <span className="s3-dotkey s3-dotkey-tan" />{' '}
        predicted <span className="s3-key s3-key-gap" /> gap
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
  const act = d === null ? null : tryValue(p, w0 + d).loss - t0.loss;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The gradient from Stage 2 predicts the change: for a small change Δw,{' '}
        <Tex tex={`\\Delta L \\approx \\frac{\\partial L}{\\partial w}\\,\\Delta w`} />. Its sign says which
        direction raises the loss.
      </p>
      <div className="s3-stage">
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
            text={(v) => (v === 'w:G1-Out' ? 'w G1→Out (∂L/∂w > 0)' : 'w A→H2 (∂L/∂w < 0)')}
          />
          <SlopePlot p={p} g={g} d={d} />
          <Choices
            label="Change Δw ="
            options={DELTAS[p.id]}
            value={d}
            set={choose}
            name="s32-d"
            text={(v) => sx(v, dp)}
          />
        </div>
        <div className="s3-aside">
          <LiveNet
            name="s32-net"
            layers={NET}
            trace={t0}
            sel={p.id}
            height={220}
            label={`2–2–2–1 network; selected ${p.id.slice(2)}, gradient ${fx(g)}`}
          />
          <div className="s3-phase">
            <p className="lr-math" data-value="s32-grad">
              <PName p={p} /> = {fx(w0)} · ∂L/∂
              <PName p={p} /> = <strong>{fx(g)}</strong> (engine, Stage 2) {g > 0 ? '> 0' : '< 0'}
            </p>
            {d !== null && act !== null ? (
              <Tex
                block
                name="s32-calc"
                tex={`\\begin{aligned}
\\Delta L_{\\text{predicted}} &= \\frac{\\partial L}{\\partial ${texName(p)}}\\,\\Delta w = ${tn(g)}\\times ${tp(d, dp)} = ${tn(g * d)}\\\\
\\Delta L_{\\text{actual}} &= ${tn(act)} \\qquad \\text{gap} = ${tn(act - g * d)}
\\end{aligned}`}
              />
            ) : (
              <p className="p21-hint">Choose a change Δw below the curve.</p>
            )}
            <p className="lr-math" data-value="s32-rule">
              {g > 0 ? (
                <>∂L/∂w &gt; 0: raising w raises L · lowering w lowers L (locally)</>
              ) : (
                <>∂L/∂w &lt; 0: raising w lowers L · lowering w raises L (locally)</>
              )}
            </p>
          </div>
        </div>
      </div>
      <Disclosure summary="Every change: predicted against actual" defaultOpen>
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
              <th scope="col" className="num">
                Gap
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
                  <td className="num">{sx(a - g * v)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Disclosure>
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
          Either way, moving <em>against</em> the sign of the gradient lowers the loss. The gap is small for
          small Δw and grows for large ones: the tangent describes the loss only near the current value.
        </Closing>
      )}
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
  const step = -ETA * g;
  const w1 = w0 + step;
  const actual = tryValue(p, w1).loss - t0.loss;
  const lines = [
    `w_{\\text{new}} = w_{\\text{old}} + \\Delta w`,
    `\\Delta L \\approx \\frac{\\partial L}{\\partial w}\\,\\Delta w \\qquad \\text{(first order: only near } w_{\\text{old}}\\text{)}`,
    `\\Delta w = -\\eta\\,\\frac{\\partial L}{\\partial w},\\;\\eta > 0 \\;\\Rightarrow\\; \\Delta L \\approx -\\eta\\Big(\\frac{\\partial L}{\\partial w}\\Big)^2 \\le 0`,
    `\\boxed{\\,w_{\\text{new}} = w_{\\text{old}} - \\eta\\,\\frac{\\partial L}{\\partial w}\\,}`,
  ];
  const lineText = [
    'wnew = wold + Δw',
    'ΔL ≈ ∂L/∂w · Δw',
    'Δw = −η · ∂L/∂w ⇒ ΔL ≈ −η (∂L/∂w)² ≤ 0',
    'wnew = wold − η · ∂L/∂w',
  ];
  // The zoomed curve: wide enough to see the step, ±4 steps around the current weight.
  const span = Math.abs(step) * 4;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        From the observed relationship to a rule for changing a weight. Each line lights its step on the
        curve.
      </p>
      <div className="s3-stage">
        <div className="s3-aside">
          <ol className="s3-derive" data-value="s33-lines">
            {lines.slice(0, line).map((l, i) => (
              <li key={i} data-value={`s33-line-${i + 1}`} aria-label={lineText[i]}>
                <Tex block tex={l} />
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
              zero or negative. With the sign of the gradient it would be positive. The prediction is
              first-order: for larger steps the actual loss can differ (Slide 2’s gap).
            </p>
          )}
          <Disclosure summary="Symbols">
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
          </Disclosure>
        </div>
        <div>
          <Choices
            label="On the curve of:"
            options={['w:G1-Out', 'w:A-H2'] as const}
            value={pid}
            set={setPid}
            name="s33-p"
            text={(v) => (v === 'w:G1-Out' ? 'w G1→Out' : 'w A→H2')}
          />
          <SlopePlot
            name="s33-plot"
            p={p}
            g={g}
            d={line >= 1 ? step : null}
            span={span}
            show={{ tangent: line >= 2, step: line >= 1, dir: line >= 3, after: line >= 4 }}
          />
          <p className="p21-hint">
            Zoomed in to ±{fx(span, 5)} around w = {fx(w0, 2)}, where the step at η = {ETA} is visible. At
            this scale the loss is almost straight: the first-order prediction holds.
          </p>
          {line >= 4 ? (
            <Tex
              block
              name="s33-example"
              tex={`\\begin{aligned}
${texName(p)}^{\\text{new}} &= ${tn(w0)} - ${ETA}\\times ${tp(g)} = ${tn(w1, 6)}\\\\
\\Delta L_{\\text{predicted}} &= -\\eta\\Big(\\frac{\\partial L}{\\partial w}\\Big)^2 = -${ETA}\\times ${tp(g)}^2 = ${tn(-ETA * g * g, 6)}\\\\
\\Delta L_{\\text{actual}} &= ${tn(actual, 6)}\\quad\\text{(engine, only this weight changed)}
\\end{aligned}`}
            />
          ) : (
            <p className="lr-dv lr-dv-empty">The worked example appears with the boxed rule.</p>
          )}
          <span className="lv-visually-hidden" data-value="s33-sub">
            {fx(w1, 6)}
          </span>
        </div>
      </div>
      {line >= 4 && (
        <Closing>
          The rule moves each weight against its gradient, by an amount proportional to the gradient. How
          large η should be is the subject of Section 3; first, Section 2 applies the rule to every parameter
          at once.
        </Closing>
      )}
    </div>
  );
}
