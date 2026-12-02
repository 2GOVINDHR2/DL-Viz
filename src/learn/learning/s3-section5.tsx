/**
 * Stage 3, Section 5 — Observing Learning (ADR-129, refined in ADR-130). One engine run, read three ways: the three
 * houses, η = 0.0002, from Stage 2's parameters (computed once and kept). The slides show iterations 0–600; the run
 * continues to 1000 only for the loss slide's report of what followed.
 *
 * The three slides share one selection (`useObserve`): the iteration, the parameter and the house chosen on one slide
 * are still chosen on the next, so they read as one investigation of the same training history.
 *
 * 12. Loss reduction: the loss curve, clickable; the network and all three predictions at the chosen iteration, against
 *     a second one; how unevenly the loss fell, that it rises again later, and what a training loss does not show.
 * 13. Parameter evolution: the selected parameter on the network at the start, middle and end; its value, gradient and
 *     update at the chosen iteration, its trajectory, and the sum of its updates.
 * 14. Prediction improvement: the network at the start, middle and end; predictions against targets; the chain
 *     θ → ŷ → (ŷ − y)² → L for the selected house.
 */
import { useMemo, useSyncExternalStore } from 'react';
import { Disclosure } from '../components/ui';
import { RunsChart } from '../level3/common/RunsChart';
import { href } from '../router';
import { HOUSES, type Layer } from './experiment';
import { traceHouse } from './gradients';
import { HousePicker } from './netdraw';
import { NET } from './s3-section1';
import { HOUSES3 } from './s3-section3';
import { Choices, PARAMS, PName, fx, lossCurve, paramById, pText, sx, trajectory } from './s3common';
import { LiveNet, NeuronInspector, ParamInspector, Tex, tn, texName } from './s3viz';
import { Closing } from './Stage1';
import { Trainer, valueOf } from './train';

export const ETA5 = 0.0002;
export const N5 = 600;
/** The run continues to this many iterations; the slides show the first N5, and the loss slide reports what followed. */
export const N5_RUN = 1000;
let ref: Trainer | null = null;
/** The reference run (computed on first use, then kept). */
export function reference(): Trainer {
  if (!ref) {
    ref = new Trainer(NET, HOUSES3, ETA5);
    ref.run(N5_RUN);
  }
  return ref;
}
const CHECK = [0, 1, 10, 50, 100, 300, 600] as const;
/** Start, middle and end: the three states compared on slides 13 and 14. */
const STATES = [
  { k: 0, name: 'Initial' },
  { k: 100, name: 'Intermediate' },
  { k: 600, name: 'Final' },
] as const;
/** The first N5 iterations of the reference run. */
const shown = (t: Trainer) => t.history.slice(0, N5);
/** Parameters at iteration k (k = N5: after the last shown update). */
const at = (t: Trainer, k: number) => t.history[k].before as Layer[];
const predsAt = (t: Trainer, k: number) => t.history[k].preds;

/* ------------------------------------------------------------------ the shared selection */

interface Observe {
  k: number;
  cmp: number;
  sel: string;
  house: number;
}
let obs: Observe = { k: 100, cmp: 0, sel: 'w:G1-Out', house: 0 };
const subs = new Set<() => void>();
const setObs = (o: Partial<Observe>) => {
  obs = { ...obs, ...o };
  subs.forEach((f) => f());
};
function useObserve(): [Observe, (o: Partial<Observe>) => void] {
  const v = useSyncExternalStore(
    (f) => {
      subs.add(f);
      return () => subs.delete(f);
    },
    () => obs,
    () => obs,
  );
  return [v, setObs];
}

/** The network at an iteration, for one house: its parameters, forward values and the mean loss L. */
function NetAt({
  t,
  k,
  house,
  sel,
  onSel,
  name,
}: {
  t: Trainer;
  k: number;
  house: number;
  sel?: string;
  onSel?: (id: string) => void;
  name: string;
}) {
  const layers = at(t, k);
  const tr = useMemo(() => traceHouse(layers, HOUSES[house]), [layers, house]);
  return (
    <LiveNet
      name={name}
      layers={layers}
      trace={tr}
      lossText={fx(t.history[k].loss)}
      sel={sel}
      onSel={onSel}
      label={`Network at iteration ${k}; ${HOUSES[house].area} m² house: prediction ${fx(tr.yhat)}; L ${fx(t.history[k].loss)}`}
      height={270}
    />
  );
}

/* ================================================================== slide 12 */

export function S5Loss() {
  const t = reference();
  const [o, set] = useObserve();
  const L = lossCurve(shown(t));
  // Rises in the first N5 iterations, and over the whole run.
  const all = lossCurve(t.history);
  const upsAll = all.filter((v, i) => i > 0 && v > all[i - 1]).length;
  const firstUpAll = all.findIndex((v, i) => i > 0 && v > all[i - 1]);
  const upsShown = L.filter((v, i) => i > 0 && v > L[i - 1]).length;
  // The stretch of 50 iterations where L fell least, and where it fell most (from the run itself).
  const drops = Array.from({ length: L.length - 50 }, (_, i) => ({ i, d: L[i] - L[i + 50] }));
  const slow = drops.reduce((a, b) => (b.d < a.d ? b : a));
  const fast = drops.reduce((a, b) => (b.d > a.d ? b : a));
  const k = Math.min(o.k, N5);
  const pk = predsAt(t, k);
  const pc = predsAt(t, o.cmp);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        One run: three houses, η = {ETA5}, {N5} iterations. Select an iteration on the curve, or a checkpoint.
      </p>
      <div className="s3-stage s3-stage-even">
        <div data-value="s512-chart">
          <RunsChart
            title={`Loss L, ${N5} iterations`}
            xLabel="iteration"
            log
            start0
            wide
            marker={k}
            emphasis={0}
            onPick={(i) => set({ k: i })}
            series={[{ label: `η = ${ETA5}`, values: L }]}
          />
          <Choices
            label="Iteration"
            options={CHECK}
            value={CHECK.includes(k as never) ? k : null}
            set={(v) => set({ k: v })}
            name="s512-k"
          />
          <Choices
            label="Compare with"
            options={CHECK}
            value={o.cmp}
            set={(v) => set({ cmp: v })}
            name="s512-c"
          />
        </div>
        <div className="s3-aside">
          <NetAt t={t} k={k} house={o.house} name="s512-net" />
          <table className="lv-table lv-small" data-value="s512-compare">
            <thead>
              <tr>
                <th scope="col">House</th>
                <th scope="col" className="num">
                  y
                </th>
                <th scope="col" className="num">
                  ŷ at {o.cmp}
                </th>
                <th scope="col" className="num">
                  ŷ at {k}
                </th>
              </tr>
            </thead>
            <tbody>
              {HOUSES.map((h, i) => (
                <tr key={h.id}>
                  <th scope="row">{h.area} m²</th>
                  <td className="num">{h.actual}</td>
                  <td className="num">{fx(pc[i], 2)}</td>
                  <td className="num" data-value={`s512-y-${i}`}>
                    {fx(pk[i], 2)}
                  </td>
                </tr>
              ))}
              <tr>
                <th scope="row">L</th>
                <td />
                <td className="num">{fx(L[o.cmp])}</td>
                <td className="num" data-value="s512-Lk">
                  {fx(L[k])}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      <dl className="lr-dv-grid lr-dv" data-value="s512-read">
        <dt>Falling</dt>
        <dd>
          L fell on {N5 - upsShown} of {N5} iterations: the predictions moved closer to the targets.
        </dd>
        <dt>Unevenly</dt>
        <dd className="lr-dv-math">
          iterations {fast.i}–{fast.i + 50}: {sx(-fast.d)} · iterations {slow.i}–{slow.i + 50}: {sx(-slow.d)}
        </dd>
        <dt>Not always</dt>
        <dd data-value="s512-later">
          {firstUpAll > 0
            ? `the same run, continued to ${N5_RUN}: L rose on ${upsAll} iterations, the first at ${firstUpAll} (L ${fx(all[firstUpAll - 1])} → ${fx(all[firstUpAll])}). Near a good fit the loss curves more sharply, and the same η starts to overshoot.`
            : `the same run, continued to ${N5_RUN}, kept falling (L ${fx(all[all.length - 1])}).`}
        </dd>
        <dt>Only training</dt>
        <dd>
          <Tex tex={`L = \\tfrac13\\sum_{n=1}^{3}(\\hat y_n - y_n)^2`} /> covers these three houses only: a
          low L says the network fits them, not that it prices a new house well.
        </dd>
      </dl>
      {firstUpAll > 0 && (
        <Disclosure summary={`The same run continued: iterations ${N5}–${N5_RUN}`}>
          <RunsChart
            title={`Loss L, iterations ${N5}–${N5_RUN}`}
            xLabel="iteration"
            offset={N5}
            wide
            height={170}
            marker={firstUpAll - N5}
            emphasis={0}
            series={[{ label: `η = ${ETA5}`, values: all.slice(N5) }]}
          />
          <p className="p21-hint" data-value="s512-later-chart">
            Marked: iteration {firstUpAll}, the first rise. Computed in this browser; the run is on an
            unstable edge here, so a different JavaScript engine (whose exp differs in the last bit) can place
            the first rise a few iterations away.
          </p>
        </Disclosure>
      )}
      <Disclosure summary="Loss at the checkpoints">
        <table className="lv-table lv-small" data-value="s512-table">
          <thead>
            <tr>
              <th scope="col">Iteration</th>
              <th scope="col" className="num">
                L
              </th>
              <th scope="col" className="num">
                Change since previous row
              </th>
            </tr>
          </thead>
          <tbody>
            {CHECK.map((c, i) => (
              <tr key={c}>
                <th scope="row">{c}</th>
                <td className="num" data-value={`s512-L-${c}`}>
                  {fx(L[c])}
                </td>
                <td className="num">{i ? sx(L[c] - L[CHECK[i - 1]]) : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Disclosure>
    </div>
  );
}

/* ================================================================== slide 13 */

export function S5Params() {
  const t = reference();
  const [o, set] = useObserve();
  const k = Math.min(o.k, N5);
  const p = paramById(o.sel);
  const v0 = valueOf(p, NET);
  const vN = valueOf(p, at(t, N5));
  const g1 = valueOf(p, t.history[1].grads);
  const g300 = valueOf(p, t.history[300].grads);
  const sum = shown(t).reduce((s, it) => s + (valueOf(p, it.after) - valueOf(p, it.before)), 0);
  const movers = useMemo(
    () =>
      [...PARAMS]
        .map((q) => ({ q, d: valueOf(q, at(t, N5)) - valueOf(q, NET) }))
        .sort((a, b) => Math.abs(b.d) - Math.abs(a.d))
        .slice(0, 3),
    [t],
  );
  const it = t.history[k];
  const prev = k > 0 ? valueOf(p, t.history[k - 1].before) : null;
  const tr = useMemo(() => traceHouse(at(t, k), HOUSES[o.house]), [t, k, o.house]);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        What the loss does not show: every parameter moved, each by{' '}
        <Tex
          tex={`\\theta_{k+1} = \\theta_k - \\eta\\,\\frac{\\partial L}{\\partial \\theta}\\Big|_{\\theta_k}`}
        />
        . Select a connection or a neuron (its bias).
      </p>
      <div className="s3-row">
        <Choices
          label="Network state"
          options={STATES.map((s) => s.k)}
          value={STATES.some((s) => s.k === k) ? k : null}
          set={(v) => set({ k: v })}
          name="s513-state"
          text={(v) => `${STATES.find((s) => s.k === v)!.name} (${v})`}
        />
        <Choices
          label="Iteration"
          options={CHECK.slice(0, -1)}
          value={CHECK.includes(k as never) ? k : null}
          set={(v) => set({ k: v })}
          name="s513-k"
        />
      </div>
      <div className="s3-stage">
        <NetAt t={t} k={k} house={o.house} sel={o.sel} onSel={(id) => set({ sel: id })} name="s513-net" />
        <div className="s3-aside">
          {k < N5 ? (
            <ParamInspector
              p={p}
              before={valueOf(p, it.before)}
              grad={valueOf(p, it.grads)}
              lr={ETA5}
              after={valueOf(p, it.after)}
              title={
                <>
                  <Tex tex={texName(p)} /> at iteration {k}
                  {prev !== null && <> (previous: {fx(prev, 4)})</>}
                </>
              }
            />
          ) : (
            <p className="s3-insp" data-value="insp-param">
              <PName p={p} /> after {N5} updates: {fx(vN, 4)}
            </p>
          )}
          <RunsChart
            fit
            title={`${pText(p)} over ${N5} iterations`}
            xLabel="iteration"
            start0
            wide
            height={150}
            marker={k}
            emphasis={0}
            onPick={(i) => set({ k: i })}
            series={[{ label: pText(p), values: trajectory(p, shown(t)) }]}
          />
        </div>
      </div>
      <div className="s3-stage s3-stage-even">
        <div>
          <p className="lr-math" data-value="s513-sum">
            Σ of {N5} updates = {sx(sum, 4)} = {fx(vN, 4)} − {fx(v0, 4)}
          </p>
          <p className="p21-hint" data-value="s513-shrink">
            |∂L/∂θ| for this parameter: {fx(Math.abs(g1))} at iteration 1, {fx(Math.abs(g300))} at iteration
            300, so its updates became {Math.abs(g300) < Math.abs(g1) ? 'smaller' : 'larger'}
            {Math.sign(valueOf(p, t.history[0].grads)) !== Math.sign(g1)
              ? '; its gradient changed sign after the first update'
              : ''}
            .
          </p>
          <p className="lr-math" data-value="s513-movers">
            moved most: {movers.map(({ q, d }) => `${pText(q)} ${sx(d, 2)}`).join(' · ')}
          </p>
        </div>
        <div>
          <p className="p21-hint">
            How it enters the computation at iteration {k} ({HOUSES[o.house].area} m² house):
          </p>
          <NeuronInspector id={p.to} layers={at(t, k)} trace={tr} />
        </div>
      </div>
      <Disclosure summary={`${pText(p)} at the checkpoints: value, gradient, update`}>
        <table className="lv-table lv-small" data-value="s513-table">
          <thead>
            <tr>
              <th scope="col">Iteration</th>
              <th scope="col" className="num">
                <PName p={p} />
              </th>
              <th scope="col" className="num">
                ∂L/∂θ
              </th>
              <th scope="col" className="num">
                −η ∂L/∂θ
              </th>
            </tr>
          </thead>
          <tbody>
            {CHECK.slice(0, -1).map((c) => {
              const h = t.history[c];
              const g = valueOf(p, h.grads);
              return (
                <tr key={c} className={c === k ? 's3-row-on' : undefined}>
                  <th scope="row">{c}</th>
                  <td className="num" data-value={`s513-v-${c}`}>
                    {fx(valueOf(p, h.before), 4)}
                  </td>
                  <td className="num">{fx(g)}</td>
                  <td className="num">{sx(-ETA5 * g, 7)}</td>
                </tr>
              );
            })}
            <tr>
              <th scope="row">{N5}</th>
              <td className="num">{fx(vN, 4)}</td>
              <td />
              <td />
            </tr>
          </tbody>
        </table>
      </Disclosure>
    </div>
  );
}

/* ================================================================== slide 14 */

function Bars({ preds, ys, hi }: { preds: number[]; ys: number[]; hi: number }) {
  const W = 380;
  const H = 170;
  const m = { l: 40, r: 10, t: 10, b: 30 };
  const top = Math.max(...preds, ...ys) * 1.1;
  const bw = (W - m.l - m.r) / ys.length;
  const y = (v: number) => H - m.b - (Math.max(0, v) / top) * (H - m.t - m.b);
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Predictions against targets: ${ys.map((v, i) => `house ${i + 1}: ŷ ${fx(preds[i], 2)}, y ${v}`).join('; ')}`}
      className="s3-plot"
    >
      <line x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} className="lv-svg-grid" />
      {ys.map((v, i) => (
        <g key={i} opacity={i === hi ? 1 : 0.55}>
          <rect
            x={m.l + i * bw + bw * 0.2}
            y={y(preds[i])}
            width={bw * 0.6}
            height={y(0) - y(preds[i])}
            className="s3-bar"
          />
          <line
            x1={m.l + i * bw + bw * 0.1}
            x2={m.l + i * bw + bw * 0.9}
            y1={y(v)}
            y2={y(v)}
            className="s3-target"
          />
          <text x={m.l + i * bw + bw / 2} y={H - m.b + 16} textAnchor="middle" className="lv-svg-muted">
            {HOUSES[i].area} m²
          </text>
        </g>
      ))}
    </svg>
  );
}

export function S5Preds() {
  const t = reference();
  const [o, set] = useObserve();
  const k = Math.min(o.k, N5);
  const hi = o.house;
  const L = lossCurve(shown(t));
  const preds = predsAt(t, k);
  const p0 = predsAt(t, 0);
  const y = HOUSES[hi].actual;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Updated parameters → new predictions → new loss. The same run at three states, or any checkpoint.
      </p>
      <div className="s3-row">
        <Choices
          label="Network state"
          options={STATES.map((s) => s.k)}
          value={STATES.some((s) => s.k === k) ? k : null}
          set={(v) => set({ k: v })}
          name="s514-state"
          text={(v) => `${STATES.find((s) => s.k === v)!.name} (${v})`}
        />
        <Choices
          label="Iteration"
          options={CHECK}
          value={CHECK.includes(k as never) ? k : null}
          set={(v) => set({ k: v })}
          name="s514-k"
        />
      </div>
      <div className="s3-stage">
        <div>
          <HousePicker value={hi} set={(i) => set({ house: i })} name="s514" />
          <NetAt t={t} k={k} house={hi} name="s514-net" />
        </div>
        <div className="s3-aside">
          <Bars preds={preds} ys={HOUSES3.ys} hi={hi} />
          <p className="p21-hint">Bars: predictions ŷ at iteration {k}. Lines: targets y.</p>
          <Tex
            block
            name="s514-chain"
            tex={`\\begin{aligned}
&\\theta^{(0)} \\xrightarrow{\\;${k}\\text{ updates}\\;} \\theta^{(${k})}\\\\
&\\hat y_{${hi + 1}}:\\; ${tn(p0[hi])} \\to ${tn(preds[hi])} \\quad (y_{${hi + 1}} = ${y})\\\\
&(\\hat y_{${hi + 1}} - y_{${hi + 1}})^2:\\; ${tn((p0[hi] - y) ** 2)} \\to ${tn((preds[hi] - y) ** 2)}\\\\
&L = \\tfrac13\\textstyle\\sum_n (\\hat y_n - y_n)^2:\\; ${tn(L[0])} \\to ${tn(L[k])}
\\end{aligned}`}
          />
        </div>
      </div>
      <Disclosure summary={`Every house at iteration ${k}`} defaultOpen>
        <table className="lv-table lv-small" data-value="s514-table">
          <thead>
            <tr>
              <th scope="col">House</th>
              <th scope="col" className="num">
                y
              </th>
              <th scope="col" className="num">
                ŷ at 0
              </th>
              <th scope="col" className="num">
                ŷ at {k}
              </th>
              <th scope="col" className="num">
                (ŷ − y)² at {k}
              </th>
            </tr>
          </thead>
          <tbody>
            {HOUSES.map((h, i) => (
              <tr key={h.id} className={i === hi ? 's3-row-on' : undefined}>
                <th scope="row">
                  <button
                    type="button"
                    className="s3-rowbtn"
                    aria-pressed={i === hi}
                    onClick={() => set({ house: i })}
                    data-control={`s514-row:${i}`}
                  >
                    {h.area} m²
                  </button>
                </th>
                <td className="num">{h.actual}</td>
                <td className="num">{fx(p0[i], 2)}</td>
                <td className="num" data-value={`s514-y-${i}`}>
                  {fx(preds[i], 2)}
                </td>
                <td className="num">{fx((preds[i] - h.actual) ** 2)}</td>
              </tr>
            ))}
            <tr>
              <th scope="row" colSpan={4}>
                L = mean
              </th>
              <td className="num" data-value="s514-L">
                {fx(L[k])}
              </td>
            </tr>
          </tbody>
        </table>
        <ol className="s3-chain" data-value="s514-steps">
          <li>gradients set each update</li>
          <li>updates change the weights and biases</li>
          <li>changed parameters compute different ŷ</li>
          <li>different ŷ give a different loss</li>
          <li>repeated, the predictions on these houses improve</li>
        </ol>
      </Disclosure>
      {k === N5 && (
        <Closing
          transition={
            <>
              Stage 3 is complete. To train the network yourself on other data, open the{' '}
              <a href={href.trainingLab} data-control="s514-lab">
                Training Lab
              </a>
              .
            </>
          }
        >
          A network learns by repeating one cycle: forward, loss, gradients, update. Watch the loss to see
          whether it is learning, and the parameters and predictions to see what it learned, keeping in mind
          that it was judged only on these three houses.
        </Closing>
      )}
    </div>
  );
}
