/**
 * Stage 3, Section 3 — Experimenting with Learning Rates (ADR-129). Training now uses all three houses (full-batch:
 * L = mean of the three squared errors; every gradient is the mean of the three houses' gradients).
 *
 * 8.  Three runs from identical parameters that differ only in η (small, moderate, large), run one after another,
 *     each in its own engine session; the loss curves together, and an expandable trajectory of one weight.
 * 9.  What the runs show, stated only from the runs' own numbers; and two further engine runs for what the three do
 *     not show: a flat region (this network at η = 0.002) and divergence (Stage 1's single neuron).
 * 10. Live: one run whose learning rate can be changed while it trains; later updates use the new rate.
 */
import { useMemo, useRef, useState } from 'react';
import { Disclosure } from '../components/ui';
import { RunsChart } from '../level3/common/RunsChart';
import { HOUSES, type Layer } from './experiment';
import { Guide } from './guide';
import { NET } from './s3-section1';
import {
  Choices,
  PARAMS,
  PName,
  ParamTable,
  fx,
  lossCurve,
  lrText,
  paramById,
  sx,
  trajectory,
  useTicker,
  pText,
} from './s3common';
import { Closing } from './Stage1';
import { traceAll, traceHouse } from './gradients';
import { LiveNet, ParamInspector, Tex, ad, texName, tn } from './s3viz';
import { Trainer, housesData, valueOf, type Iter } from './train';

export const HOUSES3 = housesData();
export const RATES = [0.00002, 0.0002, 0.0004] as const;
export const ITERS = 200;
const RATE_NAME = ['small', 'moderate', 'large'];

/* ------------------------------------------------------------------ the controlled comparison (run once, kept) */

let compared: Trainer[] | null = null;
/** The three runs, if they have been run (they are run once per session and kept). */
export const comparedRuns = () => compared;
/** Runs the three experiments one after another (`onEach` after each), unless they are already done. */
export function runComparison(onEach?: (k: number) => void): Promise<Trainer[]> {
  if (compared) return Promise.resolve(compared);
  return new Promise((resolve) => {
    const out: Trainer[] = [];
    const next = () => {
      const t = new Trainer(NET, HOUSES3, RATES[out.length]);
      t.run(ITERS);
      out.push(t);
      onEach?.(out.length);
      if (out.length < RATES.length) window.setTimeout(next, 0);
      else {
        compared = out;
        resolve(out);
      }
    };
    window.setTimeout(next, 0);
  });
}

/** Facts read from a run's history (nothing assumed from its learning rate). */
export function runFacts(t: Trainer) {
  const L = lossCurve(t.history);
  let ups = 0;
  for (let i = 1; i < L.length; i++) if (L[i] > L[i - 1]) ups++;
  const firstUp = L.findIndex((v, i) => i > 0 && v > L[i - 1]);
  const step = (it: Iter) =>
    Math.sqrt(
      PARAMS.reduce((s, p) => {
        const d = valueOf(p, it.after) - valueOf(p, it.before);
        return s + d * d;
      }, 0),
    );
  const steps = t.history.map(step);
  return {
    start: L[0],
    end: L[L.length - 1],
    max: Math.max(...L),
    ups,
    firstUp,
    n: t.history.length,
    meanStep: steps.reduce((a, b) => a + b, 0) / steps.length,
  };
}

const ITER_CHOICES = [0, 1, 5, 10, 50, 100, 200] as const;

/** Parameters as they were at iteration k (k = 0: the start; k = n: after the last update). */
export const paramsAt = (t: Trainer, k: number): Layer[] =>
  (k < t.history.length ? t.history[k].before : t.history[t.history.length - 1].after) as Layer[];

function Trajectory({
  runs,
  sel,
  setSel,
  marker,
  name,
}: {
  runs: { label: string; t: Trainer }[];
  sel: string;
  setSel: (id: string) => void;
  marker?: number;
  name: string;
}) {
  const p = paramById(sel);
  return (
    <div className="p21-two" data-value={`${name}-trajectory`}>
      <div>
        <LiveNet
          layers={runs[0].t.start}
          sel={sel}
          onSel={setSel}
          label={`Starting network; selected parameter ${sel}`}
          height={260}
        />
        <p className="p21-hint">Select a connection or a neuron (its bias) to follow that parameter.</p>
      </div>
      <div>
        <RunsChart
          fit
          title={`${pText(p)} during training`}
          xLabel="iteration"
          start0
          wide
          marker={marker}
          series={runs.map((r) => ({ label: r.label, values: trajectory(p, r.t.history) }))}
        />
        <table className="lv-table lv-small" data-value={`${name}-traj-table`}>
          <thead>
            <tr>
              <th scope="col">Run</th>
              <th scope="col" className="num">
                Start
              </th>
              {marker !== undefined && (
                <th scope="col" className="num">
                  Iteration {marker}
                </th>
              )}
              <th scope="col" className="num">
                Last
              </th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => {
              const v = trajectory(p, r.t.history);
              return (
                <tr key={r.label}>
                  <th scope="row">{r.label}</th>
                  <td className="num">{fx(v[0], 4)}</td>
                  {marker !== undefined && (
                    <td className="num">{fx(v[Math.min(marker, v.length - 1)], 4)}</td>
                  )}
                  <td className="num">{fx(v[v.length - 1], 4)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <p className="lr-math">
          <PName p={p} /> moves by −η·∂L/∂θ at each iteration.
        </p>
      </div>
    </div>
  );
}

/* ================================================================== slide 8 */

export function S3Compare() {
  const [runs, setRuns] = useState<Trainer[] | null>(comparedRuns());
  const [done, setDone] = useState(compared ? 3 : 0);
  const [busy, setBusy] = useState(false);
  const [k, setK] = useState<number>(ITERS);
  const [sel, setSel] = useState('w:G1-Out');
  const start = () => {
    setBusy(true);
    void runComparison((n) => setDone(n)).then((r) => {
      setRuns(r);
      setBusy(false);
    });
  };
  const labelled = runs?.map((t, i) => ({ label: `η = ${lrText(t.lr)} (${RATE_NAME[i]})`, t }));
  const [ri, setRi] = useState(1);
  const cur = labelled?.[ri] ?? null;
  const curLayers = cur ? paramsAt(cur.t, k) : null;
  const curTrace = useMemo(() => (curLayers ? traceHouse(curLayers, HOUSES[0]) : undefined), [curLayers]);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        From here on the network trains on all three houses. One iteration: forward and backward passes for
        the three, L = ⅓ Σ (ŷ − y)², each ∂L/∂θ = the mean of the three houses’ gradients, then one update of
        all 15 parameters.
      </p>
      <p className="lr-math" data-value="s38-setup">
        Three runs · same starting parameters (Stage 2’s), same houses, same loss, {ITERS} iterations · only η
        differs: {RATES.map(lrText).join(', ')}
      </p>
      {!runs ? (
        <div className="lv-row">
          <button
            type="button"
            className="lv-btn lv-btn-primary"
            onClick={start}
            disabled={busy}
            data-control="s38-run"
          >
            {busy ? `Running… ${done} of 3 done` : 'Run the three experiments'}
          </button>
          <span className="p21-hint" data-value="s38-progress">
            The runs go one after another; each keeps its own parameters and history.
          </span>
        </div>
      ) : (
        <>
          <Choices
            label="Run"
            options={[0, 1, 2]}
            value={ri}
            set={setRi}
            name="s38-sel"
            text={(v) => `η = ${lrText(RATES[v])} (${RATE_NAME[v]})`}
          />
          <div className="s3-stage s3-stage-even">
            <div data-value="s38-chart">
              <RunsChart
                title="Loss L during training, three learning rates"
                xLabel="iteration"
                log
                start0
                wide
                marker={k}
                emphasis={ri}
                onPick={setK}
                series={labelled!.map((r) => ({ label: r.label, values: lossCurve(r.t.history) }))}
              />
              <Choices
                label="Inspect iteration"
                options={ITER_CHOICES}
                value={ITER_CHOICES.includes(k as never) ? k : null}
                set={setK}
                name="s38-k"
              />
            </div>
            <div className="s3-aside" data-value="s38-state">
              <LiveNet
                name="s38-net"
                layers={paramsAt(cur!.t, k)}
                trace={curTrace}
                lossText={fx(lossCurve(cur!.t.history)[k])}
                sel={sel}
                onSel={setSel}
                height={250}
                label={`${cur!.label}, iteration ${k}: the network`}
              />
              {k < cur!.t.history.length ? (
                <ParamInspector
                  p={paramById(sel)}
                  before={valueOf(paramById(sel), cur!.t.history[k].before)}
                  grad={valueOf(paramById(sel), cur!.t.history[k].grads)}
                  lr={cur!.t.lr}
                  after={valueOf(paramById(sel), cur!.t.history[k].after)}
                  title={
                    <>
                      <Tex tex={texName(paramById(sel))} /> · {cur!.label} · iteration {k}
                    </>
                  }
                />
              ) : (
                <p className="s3-insp" data-value="insp-param">
                  <PName p={paramById(sel)} /> after {k} updates:{' '}
                  {fx(valueOf(paramById(sel), cur!.t.params()), 4)}
                </p>
              )}
            </div>
          </div>
          <table className="lv-table lv-small" data-value="s38-at">
            <thead>
              <tr>
                <th scope="col">Run</th>
                <th scope="col" className="num">
                  L at {k}
                </th>
                {HOUSES.map((h) => (
                  <th key={h.id} scope="col" className="num">
                    ŷ {h.area} m²
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {labelled!.map((r, i) => {
                const L = lossCurve(r.t.history);
                const preds = k < r.t.history.length ? r.t.history[k].preds : r.t.predictions();
                return (
                  <tr key={r.label} className={i === ri ? 's3-row-on' : undefined}>
                    <th scope="row">{r.label}</th>
                    <td className="num" data-value={`s38-L-${i}`}>
                      {fx(L[k])}
                    </td>
                    {preds.map((v, j) => (
                      <td key={j} className="num">
                        {fx(v, 2)}
                      </td>
                    ))}
                  </tr>
                );
              })}
              <tr>
                <th scope="row">Target y</th>
                <td />
                {HOUSES.map((h) => (
                  <td key={h.id} className="num">
                    {h.actual}
                  </td>
                ))}
              </tr>
            </tbody>
          </table>
          <Disclosure summary="Weight trajectory: how one parameter moves in each run">
            <Trajectory runs={labelled!} sel={sel} setSel={setSel} marker={k} name="s38" />
          </Disclosure>
        </>
      )}
    </div>
  );
}

/* ================================================================== slide 9 */

const NEURON: Layer[] = [{ w: [[0.4]], b: [0], act: 'linear' }];
const NEURON_DATA = {
  id: 'neuron',
  name: 'Stage 1: area → price',
  xs: HOUSES.map((h) => [h.area]),
  ys: HOUSES.map((h) => h.actual),
  inputs: ['area', 'area'] as [string, string],
  target: 'price (lakh)',
};
export const FLAT_LR = 0.002;
export const DIVERGE_LR = 0.00005;
let extra: { flat: Trainer; diverge: Trainer } | null = null;
export function extraRuns() {
  if (!extra) {
    const flat = new Trainer(NET, HOUSES3, FLAT_LR);
    flat.run(ITERS);
    const diverge = new Trainer(NEURON, NEURON_DATA, DIVERGE_LR);
    diverge.run(40);
    extra = { flat, diverge };
  }
  return extra;
}
const gradNorm = (it: Iter) => Math.sqrt(PARAMS.reduce((s, p) => s + valueOf(p, it.grads) ** 2, 0));

/** A notable update of a run: the one that took the loss from L_{k−1} to L_k. */
interface Point {
  id: string;
  label: string;
  t: Trainer;
  k: number;
  kind: 'rise' | 'peak' | 'smooth' | 'flat' | 'diverge';
}

/** What one update did: loss before and after, the first-order prediction, a parameter's step, the network. */
function PointInspector({ pt, sel, setSel }: { pt: Point; sel: string; setSel: (id: string) => void }) {
  const u = pt.t.history[pt.k - 1];
  const neuron = pt.t.start.length === 1;
  const g2 = neuron
    ? u.grads[0].w[0][0] ** 2 + u.grads[0].b[0] ** 2
    : PARAMS.reduce((a, q) => a + valueOf(q, u.grads) ** 2, 0);
  const pred = -u.lr * g2;
  const act = u.lossAfter - u.loss;
  const p = paramById(sel);
  const lastStep = (it: Iter) => Math.abs(it.after[0].w[0][0] - it.before[0].w[0][0]);
  return (
    <div className="s3-stage" data-value="s39-point" data-point={pt.id}>
      <div className="s3-aside">
        <Tex
          block
          name="s39-point-math"
          tex={`\\begin{aligned}
L_{${pt.k - 1}} &= ${tn(u.loss)} \\;\\to\\; L_{${pt.k}} = ${tn(u.lossAfter)} \\qquad \\eta = ${u.lr}\\\\
\\Delta L_{\\text{first order}} &\\approx -\\eta\\,\\lVert\\nabla_\\theta L\\rVert^2 = -${u.lr}\\times ${tn(g2, ad(g2))} = ${tn(pred, ad(pred))}\\\\
\\Delta L_{\\text{actual}} &= ${tn(act, ad(act))}
\\end{aligned}`}
        />
        <p className="p21-hint" data-value="s39-point-read">
          {pt.kind === 'rise' || pt.kind === 'peak'
            ? `The first-order prediction says the loss falls (${fx(pred, 4)}); it ${act > 0 ? `rose by ${fx(act, 4)}: the step overshot` : `fell by ${fx(-act, 4)}`}.`
            : pt.kind === 'flat'
              ? `‖∇θL‖² = ${fx(g2, 6)}: almost no gradient, so almost no step, although L = ${fx(u.lossAfter)} is far from the best seen. ŷ = ${pt.t.history[pt.k - 1].preds.map((v) => fx(v, 2)).join(', ')} (mean target ${fx(HOUSES3.ys.reduce((a, b) => a + b, 0) / 3, 2)}).`
              : pt.kind === 'diverge'
                ? `|Δw| at this update: ${fx(lastStep(u), 2)}; at the one before: ${fx(lastStep(pt.t.history[pt.k - 2]), 2)}. Each step lands further from the minimum than the last.`
                : `A small step: the first-order prediction and the actual change agree closely.`}
        </p>
        {neuron ? (
          <Tex
            block
            tex={`w: ${tn(u.before[0].w[0][0], 2)} \\to ${tn(u.after[0].w[0][0], 2)} \\qquad b: ${tn(u.before[0].b[0], 2)} \\to ${tn(u.after[0].b[0], 2)} \\qquad \\frac{\\partial L}{\\partial w} = ${tn(u.grads[0].w[0][0], 1)}`}
          />
        ) : (
          <ParamInspector
            p={p}
            before={valueOf(p, u.before)}
            grad={valueOf(p, u.grads)}
            lr={u.lr}
            after={valueOf(p, u.after)}
            title={
              <>
                <Tex tex={texName(p)} /> in this update (iteration {pt.k - 1} → {pt.k})
              </>
            }
          />
        )}
      </div>
      {!neuron && (
        <LiveNet
          name="s39-net"
          layers={u.after as Layer[]}
          trace={traceHouse(u.after as Layer[], HOUSES[0])}
          lossText={fx(u.lossAfter)}
          prev={u.before as Layer[]}
          mode="change"
          sel={sel}
          onSel={setSel}
          height={250}
          label={`${pt.label}: the network after the update, connections labelled with their change`}
        />
      )}
    </div>
  );
}

export function S3Behaviour() {
  const runs = comparedRuns();
  const [more, setMore] = useState(extra !== null);
  const [pid, setPid] = useState('large-rise');
  const [psel, setPsel] = useState('w:G1-Out');
  const facts = useMemo(() => runs?.map(runFacts), [runs]);
  if (!runs || !facts)
    return (
      <div className="p21-body">
        <p className="p21-lede">This slide reads the three runs of the previous slide.</p>
        <p className="lr-dv lr-dv-empty" data-value="s39-need">
          Run the three experiments on the previous slide first.
        </p>
      </div>
    );
  const x = more ? extraRuns() : null;
  const flatLast = x ? x.flat.history[x.flat.history.length - 1] : null;
  const argmax = (t: Trainer) => {
    const L = lossCurve(t.history);
    return L.reduce((b, v, i) => (v > L[b] ? i : b), 0);
  };
  const points: Point[] = [
    {
      id: 'large-rise',
      label: `η = ${lrText(RATES[2])}: first rise`,
      t: runs[2],
      k: facts[2].firstUp,
      kind: 'rise' as const,
    },
    {
      id: 'large-peak',
      label: `η = ${lrText(RATES[2])}: largest loss`,
      t: runs[2],
      k: argmax(runs[2]),
      kind: 'peak' as const,
    },
    {
      id: 'small-1',
      label: `η = ${lrText(RATES[0])}: first update`,
      t: runs[0],
      k: 1,
      kind: 'smooth' as const,
    },
    ...(x
      ? ([
          { id: 'flat-1', label: `η = ${FLAT_LR}: first update`, t: x.flat, k: 1, kind: 'rise' as const },
          { id: 'flat-end', label: `η = ${FLAT_LR}: iteration ${ITERS}`, t: x.flat, k: ITERS, kind: 'flat' },
          {
            id: 'div-end',
            label: `neuron, η = ${DIVERGE_LR}: last update`,
            t: x.diverge,
            k: x.diverge.history.length,
            kind: 'diverge',
          },
        ] as Point[])
      : []),
  ].filter((q) => q.k >= 1);
  const point = points.find((q) => q.id === pid) ?? points[0];
  const meanY = HOUSES3.ys.reduce((a, b) => a + b, 0) / HOUSES3.ys.length;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Each update is Δθ = −η∇θL: η scales every step. What the three runs did, read from their numbers:
      </p>
      <table className="lv-table" data-value="s39-facts">
        <thead>
          <tr>
            <th scope="col">Run</th>
            <th scope="col" className="num">
              Mean step size ‖Δθ‖
            </th>
            <th scope="col" className="num">
              L: start → after {ITERS}
            </th>
            <th scope="col" className="num">
              Iterations where L rose
            </th>
            <th scope="col" className="num">
              Largest L
            </th>
            <th scope="col">Reading</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((t, i) => {
            const f = facts[i];
            const reading =
              f.ups === 0
                ? f.end < facts.reduce((m, q) => Math.min(m, q.end), Infinity) + 1e-12
                  ? 'fell at every iteration, and furthest'
                  : 'fell at every iteration, but slowly'
                : f.end > f.start
                  ? `overshot: rose on ${f.ups} iterations and ended above its start`
                  : `overshot and oscillated: rose on ${f.ups} of ${f.n} iterations`;
            return (
              <tr key={t.lr}>
                <th scope="row">
                  η = {lrText(t.lr)} ({RATE_NAME[i]})
                </th>
                <td className="num">{fx(f.meanStep, 4)}</td>
                <td className="num" data-value={`s39-L-${i}`}>
                  {fx(f.start)} → {fx(f.end)}
                </td>
                <td className="num" data-value={`s39-ups-${i}`}>
                  {f.ups}
                  {f.firstUp > 0 ? ` (first: ${f.firstUp})` : ''}
                </td>
                <td className="num">{fx(f.max)}</td>
                <td data-value={`s39-reading-${i}`}>{reading}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <Choices
        label="Inspect an update"
        options={points.map((q) => q.id)}
        value={point.id}
        set={setPid}
        name="s39-pt"
        text={(id) => points.find((q) => q.id === id)!.label}
      />
      <PointInspector pt={point} sel={psel} setSel={setPsel} />
      <div className="p21-two">
        <div className="lr-dv" data-value="s39-why">
          <dl className="lr-dv-grid">
            <dt>Small learning rate</dt>
            <dd>small steps: each lowers L as the gradient predicts, but many are needed</dd>
            <dt>Large learning rate</dt>
            <dd className="lr-dv-math">
              ΔL ≈ ∇L·Δθ = −η‖∇L‖² holds only near θ; a long step can land past the low point (overshoot), and
              the next gradient points back (oscillation)
            </dd>
            <dt>Divergence</dt>
            <dd>each overshoot lands higher than the last: L grows without limit</dd>
            <dt>Zero gradient</dt>
            <dd className="lr-dv-math">
              updates stop. A local minimum (L rises in every direction), a saddle point (rises in some, falls
              in others) and a flat plateau all have ∇L ≈ 0: the gradient alone cannot tell them apart
            </dd>
          </dl>
        </div>
        <div>
          {!more ? (
            <button type="button" className="lv-btn" onClick={() => setMore(true)} data-control="s39-more">
              Run two more experiments: η = {FLAT_LR} on this network, and Stage 1’s neuron at η ={' '}
              {DIVERGE_LR}
            </button>
          ) : (
            x &&
            flatLast && (
              <>
                <RunsChart
                  title={`This network at η = ${FLAT_LR}`}
                  xLabel="iteration"
                  log
                  start0
                  wide
                  height={170}
                  series={[{ label: `η = ${FLAT_LR}`, values: lossCurve(x.flat.history) }]}
                />
                <p className="lr-math" data-value="s39-flat">
                  first update: L {fx(x.flat.history[0].loss)} → {fx(x.flat.history[0].lossAfter)}; after{' '}
                  {ITERS}: L = {fx(flatLast.lossAfter)}, ‖∇θL‖ = {fx(gradNorm(flatLast), 6)}; ŷ ={' '}
                  {x.flat
                    .predictions()
                    .map((v) => fx(v, 2))
                    .join(', ')}{' '}
                  (mean target {fx(meanY, 2)})
                </p>
                <p className="p21-hint">
                  One long step pushed the sigmoids into their flat ends. Now ∇L is nearly zero although L is
                  far from its best: the network predicts almost the same price for every house. A plateau,
                  not a minimum.
                </p>
                <RunsChart
                  title={`Stage 1’s single neuron (ŷ = w·area + b) at η = ${DIVERGE_LR}`}
                  xLabel="iteration"
                  log
                  start0
                  wide
                  height={170}
                  series={[{ label: `η = ${DIVERGE_LR}`, values: lossCurve(x.diverge.history) }]}
                />
                <p className="lr-math" data-value="s39-diverge">
                  L: {fx(x.diverge.history[0].loss, 2)} →{' '}
                  {fx(x.diverge.history[x.diverge.history.length - 1].lossAfter, 0)} after{' '}
                  {x.diverge.history.length} iterations; w: {fx(x.diverge.start[0].w[0][0], 2)} →{' '}
                  {fx(x.diverge.params()[0].w[0][0], 2)}
                </p>
                <p className="p21-hint">
                  Divergence: every update overshoots by more than the last, and the loss grows each time.
                </p>
              </>
            )
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== slide 10 */

/** The size of one update over all fifteen parameters, ‖Δθ‖. */
const stepNorm = (it: Iter) =>
  Math.sqrt(PARAMS.reduce((a, q) => a + (valueOf(q, it.after) - valueOf(q, it.before)) ** 2, 0));

/** The loss of the starting network on the three houses (an engine run). */
export const startLoss = () => {
  const r = traceAll(NET, HOUSES3.xs, HOUSES3.ys);
  return r.reduce((a, x) => a + x.loss, 0) / r.length;
};

const LIVE_RATES = [0.00002, 0.0001, 0.0002, 0.0004, 0.002] as const;
const LIVE_MAX = 600;
const TICK_MS = 120;

export function S3Live() {
  const run = useRef<Trainer>(new Trainer(NET, HOUSES3, 0.0002));
  const [, setV] = useState(0);
  const [on, setOn] = useState(false);
  const [lr, setLr] = useState<number>(0.0002);
  const [sel, setSel] = useState('w:G1-Out');
  const [changes, setChanges] = useState(0);
  const t = run.current;
  const bump = () => setV((x) => x + 1);
  const step = () => {
    if (t.history.length >= LIVE_MAX || t.diverged) return false;
    t.step();
    bump();
    return true;
  };
  useTicker(on, TICK_MS, step, () => setOn(false));
  const choose = (v: number) => {
    setLr(v);
    t.setLr(v);
    if (t.history.length) setChanges((c) => c + 1);
  };
  const reset = () => {
    setOn(false);
    run.current = new Trainer(NET, HOUSES3, lr);
    setChanges(0);
    bump();
  };
  const h = t.history;
  const marks = h.map((it, i) => (i > 0 && it.lr !== h[i - 1].lr ? i : -1)).filter((i) => i > 0);
  const last = h[h.length - 1];
  const cur = t.params();
  const lastMark = marks.length ? marks[marks.length - 1] : 0;
  const liveTrace = traceHouse(cur, HOUSES[0]);
  const p = paramById(sel);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        One run that you steer. Change η at any time: completed iterations stay as they were; the new rate
        applies from the next update.
      </p>
      <div className="lr-s6-bar lr-s4-bar">
        <button
          type="button"
          className="lv-btn lv-btn-primary p22-btn-sm"
          onClick={() => setOn(!on)}
          disabled={!on && (h.length >= LIVE_MAX || t.diverged)}
          aria-pressed={on}
          data-control="s310-play"
        >
          {on ? '❚❚ Pause' : h.length === 0 ? '▶ Start' : '▶ Resume'}
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            setOn(false);
            step();
          }}
          disabled={h.length >= LIVE_MAX || t.diverged}
          data-control="s310-step"
        >
          Step one iteration
        </button>
        <button type="button" className="lv-btn p22-btn-sm" onClick={reset} data-control="s310-reset">
          ↺ Reset
        </button>
        <span className="lr-s6-step" data-value="s310-status">
          iteration {h.length} · η = {lrText(t.lr)} · L = {fx(last ? last.lossAfter : startLoss())}
        </span>
      </div>
      <Choices
        label="Learning rate η ="
        options={LIVE_RATES}
        value={lr}
        set={choose}
        name="s310-lr"
        text={lrText}
      />
      <div className="p21-two p21-two-wide">
        <div data-value="s310-chart">
          {h.length > 0 ? (
            <RunsChart
              title="Loss L during this run"
              xLabel="iteration"
              log
              start0
              wide
              marks={marks}
              series={[{ label: 'this run', values: lossCurve(h) }]}
            />
          ) : (
            <p className="lr-dv lr-dv-empty">Start, or step one iteration, to train.</p>
          )}
          {marks.length > 0 && (
            <p className="p21-hint" data-value="s310-changes">
              Dotted lines: η changed at iteration{' '}
              {marks.map((m) => `${m} (${lrText(h[m - 1].lr)} → ${lrText(h[m].lr)})`).join(', ')}.
            </p>
          )}
        </div>
        <div className="s3-aside">
          <LiveNet
            name="s310-net"
            layers={cur}
            trace={liveTrace}
            lossText={fx(last ? last.lossAfter : startLoss())}
            sel={sel}
            onSel={setSel}
            label={`Current network after ${h.length} iterations; selected ${sel}`}
            height={250}
          />
          {last && (
            <p className="lr-math" data-value="s310-last">
              last update: <PName p={p} /> {fx(valueOf(p, last.before), 4)} − {lrText(last.lr)} ×{' '}
              {fx(valueOf(p, last.grads))} = {fx(valueOf(p, last.after), 4)}
            </p>
          )}
          {lastMark > 0 && (
            <Tex
              block
              name="s310-switch"
              tex={`\\begin{aligned}
&\\text{iteration } ${lastMark}:\\; \\eta\\; ${lrText(h[lastMark - 1].lr)} \\to ${lrText(h[lastMark].lr)}\\\\
&\\lVert\\Delta\\theta\\rVert:\\; ${tn(stepNorm(h[lastMark - 1]), 5)}\\;(\\text{before}) \\to ${tn(stepNorm(h[lastMark]), 5)}\\;(\\text{after})\\\\
&|\\Delta ${texName(p)}|:\\; ${tn(Math.abs(valueOf(p, h[lastMark - 1].after) - valueOf(p, h[lastMark - 1].before)), 6)} \\to ${tn(Math.abs(valueOf(p, h[lastMark].after) - valueOf(p, h[lastMark].before)), 6)}
\\end{aligned}`}
            />
          )}
        </div>
      </div>
      {h.length > 1 && (
        <RunsChart
          title={`Update size |Δ${pText(p)}| per iteration`}
          xLabel="iteration"
          log
          start0

          height={140}
          marks={marks}
          series={[
            {
              label: `|Δ ${pText(p)}|`,
              values: h.map((it) => Math.abs(valueOf(p, it.after) - valueOf(p, it.before))),
            },
          ]}
        />
      )}
      {h.length > 0 && (
        <Disclosure summary={`Weight trajectory: ${pText(p)} in this run`}>
          <RunsChart
            fit
            title={`${pText(p)} during this run`}
            xLabel="iteration"
            start0
            wide
            marks={marks}
            series={[{ label: pText(p), values: trajectory(p, h) }]}
          />
          <ParamTable
            name="s310"
            caption="Current parameters and their latest gradients"
            sel={sel}
            onSel={setSel}
            cols={[
              { head: 'Value', cell: (q) => fx(valueOf(q, cur), 4) },
              { head: 'Last ∂L/∂θ', cell: (q) => (last ? fx(valueOf(q, last.grads)) : '—') },
              {
                head: 'Last change',
                cell: (q) => (last ? sx(valueOf(q, last.after) - valueOf(q, last.before), 6) : '—'),
              },
            ]}
          />
        </Disclosure>
      )}
      <Guide
        name="s310"
        steps={[
          { text: 'Start training at η = 0.0002.', done: h.length > 0 },
          { text: 'Change η while it runs.', done: changes > 0 },
          { text: 'Try η = 0.002, then reset and compare.', done: h.some((it) => it.lr === 0.002) },
        ]}
      />
      {changes > 0 && (
        <Closing>
          Loss shows the effect of each η on the whole network; a trajectory shows how one parameter got
          there. Read them together: a flat loss can hide parameters still moving, and a rising loss shows
          which steps overshot.
        </Closing>
      )}
    </div>
  );
}
