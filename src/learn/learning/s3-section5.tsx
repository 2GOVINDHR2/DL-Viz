/**
 * Stage 3, Section 5 — Observing Learning (ADR-129). One engine run, read three ways: the three houses, η = 0.0002,
 * 600 iterations from Stage 2's parameters (computed once and kept).
 *
 * 12. Loss reduction: how L changed, how unevenly, and what a lower training loss does and does not show.
 * 13. Parameter evolution: selected parameters at chosen iterations, their gradients and updates; the sum of the
 *     updates is the total change.
 * 14. Prediction improvement: the predictions at chosen iterations against the targets, and the chain
 *     parameters → predictions → loss.
 */
import { useMemo, useState } from 'react';
import { RunsChart } from '../level3/common/RunsChart';
import { href } from '../router';
import { HOUSES, type Layer } from './experiment';
import { NET } from './s3-section1';
import { HOUSES3 } from './s3-section3';
import {
  Choices,
  PARAMS,
  PName,
  ParamNet,
  fx,
  lossCurve,
  paramById,
  px,
  sig,
  sx,
  trajectory,
  pText,
} from './s3common';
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
/** The first N5 iterations of the reference run. */
const shown = (t: Trainer) => t.history.slice(0, N5);
/** Parameters at iteration k (k = N5: after the last update). */
const at = (t: Trainer, k: number) =>
  (k < t.history.length ? t.history[k].before : t.history[k - 1].after) as Layer[];
const predsAt = (t: Trainer, k: number) => t.history[k].preds;

/* ================================================================== slide 12 */

export function S5Loss() {
  const t = reference();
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
  return (
    <div className="p21-body">
      <p className="p21-lede">
        One run: three houses, η = {ETA5}, {N5} iterations. The loss is the first thing to watch.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-value="s512-chart">
          <RunsChart
            title={`Loss L, ${N5} iterations`}
            xLabel="iteration"
            log
            start0
            wide
            series={[{ label: `η = ${ETA5}`, values: L }]}
          />
        </div>
        <div className="p21-side">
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
              {CHECK.map((k, i) => (
                <tr key={k}>
                  <th scope="row">{k}</th>
                  <td className="num" data-value={`s512-L-${k}`}>
                    {fx(L[k])}
                  </td>
                  <td className="num">{i ? sx(L[k] - L[CHECK[i - 1]]) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <dl className="lr-dv-grid lr-dv" data-value="s512-read">
            <dt>Falling</dt>
            <dd>
              L fell on {N5 - upsShown} of {N5} iterations: the predictions moved closer to the targets.
            </dd>
            <dt>Unevenly</dt>
            <dd className="lr-dv-math">
              iterations {fast.i}–{fast.i + 50}: {sx(-fast.d)} · iterations {slow.i}–{slow.i + 50}:{' '}
              {sx(-slow.d)}
            </dd>
            <dt>Not always</dt>
            <dd data-value="s512-later">
              {firstUpAll > 0
                ? `the same run, continued to ${N5_RUN}: L rose on ${upsAll} iterations, the first at ${firstUpAll} (L ${fx(all[firstUpAll - 1])} → ${fx(all[firstUpAll])}). Near a good fit the loss curves more sharply, and the same η starts to overshoot.`
                : `the same run, continued to ${N5_RUN}, kept falling (L ${fx(all[all.length - 1])}).`}
            </dd>
            <dt>Only training</dt>
            <dd className="lr-dv-math">
              L = ⅓ Σ over these three houses: a low L says the network fits them, not that it prices a new
              house well
            </dd>
          </dl>
        </div>
      </div>
    </div>
  );
}

/* ================================================================== slide 13 */

export function S5Params() {
  const t = reference();
  const [sel, setSel] = useState('w:G1-Out');
  const [k, setK] = useState<number>(10);
  const p = paramById(sel);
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
  return (
    <div className="p21-body">
      <p className="p21-lede">
        What the loss does not show: every parameter moved. Each move is θ<sub>k+1</sub> = θ<sub>k</sub> − η ·
        ∂L/∂θ at θ<sub>k</sub>.
      </p>
      <div className="p21-two">
        <div>
          <ParamNet
            layers={at(t, k)}
            sel={sel}
            onSel={setSel}
            label={`Network at iteration ${k}; selected ${sel}`}
            height={260}
          />
          <RunsChart
            fit
            title={`${pText(p)} over ${N5} iterations`}
            xLabel="iteration"
            start0
            wide
            height={170}
            marker={k}
            series={[{ label: pText(p), values: trajectory(p, shown(t)) }]}
          />
        </div>
        <div className="p21-side">
          <Choices label="Iteration" options={CHECK.slice(0, -1)} value={k} set={setK} name="s513-k" />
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
                const it = t.history[c];
                const g = valueOf(p, it.grads);
                return (
                  <tr key={c} className={c === k ? 's3-row-on' : undefined}>
                    <th scope="row">{c}</th>
                    <td className="num" data-value={`s513-v-${c}`}>
                      {fx(valueOf(p, it.before), 4)}
                    </td>
                    <td className="num">{fx(g)}</td>
                    <td className="num">{sx(-ETA5 * g, sig(ETA5 * g))}</td>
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
          <p className="lr-math" data-value="s513-sum">
            Σ of {N5} updates = {sx(sum, 4)} = {fx(vN, 4)} − {px(v0, 4)}
          </p>
          <p className="p21-hint" data-value="s513-shrink">
            |∂L/∂θ| for this parameter: {fx(Math.abs(g1))} at iteration 1, {fx(Math.abs(g300))} at iteration
            300, so its updates became {Math.abs(g300) < Math.abs(g1) ? 'smaller' : 'larger'}. A changed
            weight changes every weighted sum it feeds: the network computes something different.
          </p>
          <p className="lr-math" data-value="s513-movers">
            moved most: {movers.map(({ q, d }) => `${pText(q)} ${sx(d, 2)}`).join(' · ')}
          </p>
        </div>
      </div>
    </div>
  );
}

/* ================================================================== slide 14 */

function Bars({ preds, ys }: { preds: number[]; ys: number[] }) {
  const W = 380;
  const H = 180;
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
        <g key={i}>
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
  const [k, setK] = useState<number>(0);
  const [hi, setHi] = useState(0);
  const L = lossCurve(shown(t));
  const preds = predsAt(t, k);
  const p0 = predsAt(t, 0);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Updated parameters → new predictions → new loss. The same run, at chosen iterations.
      </p>
      <Choices label="Iteration" options={CHECK} value={k} set={setK} name="s514-k" />
      <div className="p21-two">
        <div>
          <Bars preds={preds} ys={HOUSES3.ys} />
          <p className="p21-hint">Bars: predictions ŷ. Lines: targets y.</p>
        </div>
        <div className="p21-side">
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
                      onClick={() => setHi(i)}
                      data-control={`s514-house:${i}`}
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
          <p className="lr-math" data-value="s514-chain">
            {HOUSES[hi].area} m²: θ changed by {k} updates → ŷ {fx(p0[hi], 2)} → {fx(preds[hi], 2)} (y ={' '}
            {HOUSES[hi].actual}) → (ŷ − y)² {fx((p0[hi] - HOUSES[hi].actual) ** 2)} →{' '}
            {fx((preds[hi] - HOUSES[hi].actual) ** 2)}
          </p>
          <ol className="s3-chain" data-value="s514-steps">
            <li>gradients set each update</li>
            <li>updates change the weights and biases</li>
            <li>changed parameters compute different ŷ</li>
            <li>different ŷ give a different loss</li>
            <li>repeated, the predictions on these houses improve</li>
          </ol>
        </div>
      </div>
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
