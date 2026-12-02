/**
 * Stage 3, Section 2 — Understanding Learning Rates (ADR-131).
 *
 * 3. The effect of learning rate: from the same starting network, one update at each of three rates. The loss along the
 *    update direction (engine probes of θ − α∇θL) shows the same direction and three step lengths: short, about right,
 *    and past the low point.
 * 4. Why choosing it matters: three independent runs of 200 iterations, identical except for η; their loss curves
 *    together, what each did (read from its own numbers), and the network a selected run ends with.
 */
import { useEffect, useMemo, useState } from 'react';
import { Disclosure } from '../components/ui';
import { RunsChart } from '../level3/common/RunsChart';
import { HOUSES } from './experiment';
import { HousePicker } from './netdraw';
import {
  ITERS,
  NET,
  RATES,
  behaviour,
  comparison,
  directionCurve,
  evaluate,
  firstUpdate,
  lossHistory,
  param,
  paramsAt,
  rateOf,
  valueOf,
  type RateId,
} from './s3-runs';
import { fx, lrText } from './s3common';
import { RATE_COLOR, RateChoice, StepCurve } from './s3-ui';
import { Change, LiveNet, Tex, tn } from './s3viz';
import type { Trainer } from './train';

const W_R = param('w:R-H1');

/* ================================================================== slide 3 */

export function S3Effect() {
  const [r, setR] = useState<RateId>('suitable');
  const [house, setHouse] = useState(0);
  const base = useMemo(() => firstUpdate(RATES[1].lr), []);
  const g = valueOf(W_R, base.grads);
  const w0 = valueOf(W_R, base.before);
  const max = RATES[2].lr * 1.15;
  // The loss along the update direction, plotted against the position of one weight on it (w = w0 − α·g).
  const pts = useMemo(() => directionCurve(max).map((p) => ({ x: w0 - p.a * g, L: p.L })), [max, w0, g]);
  const L0 = evaluate(NET).mse;
  const outcome = useMemo(
    () =>
      Object.fromEntries(
        RATES.map((x) => {
          const it = firstUpdate(x.lr);
          return [x.id, { it, L: it.lossAfter, w: valueOf(W_R, it.after) }];
        }),
      ) as Record<RateId, { it: ReturnType<typeof firstUpdate>; L: number; w: number }>,
    [],
  );
  const sel = outcome[r];
  const after = useMemo(() => evaluate(sel.it.after), [sel]);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        One update from the same starting network at three learning rates. The gradient sets the direction; η
        sets how far the parameters move along it.
      </p>
      <RateChoice value={r} set={setR} name="s33-r" />
      <div className="s3-stage">
        <div>
          <StepCurve
            name="s33-curve"
            pts={pts}
            x0={w0}
            L0={L0}
            dec={3}
            xLabel="position along −∇θL, shown as w R→H1"
            steps={RATES.map((x) => ({
              id: x.id,
              from: w0,
              to: outcome[x.id].w,
              Lto: outcome[x.id].L,
              color: RATE_COLOR[x.id],
              on: x.id === r,
              label: `${x.name} (η ${lrText(x.lr)})`,
            }))}
          />
          <p className="p21-hint">
            All fifteen parameters move together along −∇θL; the horizontal axis shows where that puts w R→H1.
            Each point is an engine run of the updated network.
          </p>
          <table className="lv-table lv-small" data-value="s33-table">
            <thead>
              <tr>
                <th scope="col">η</th>
                <th scope="col" className="num">
                  step of w R→H1
                </th>
                <th scope="col" className="num">
                  L after one update
                </th>
              </tr>
            </thead>
            <tbody>
              {RATES.map((x) => (
                <tr key={x.id} className={x.id === r ? 's3-row-on' : undefined}>
                  <th scope="row">
                    {x.name} ({lrText(x.lr)})
                  </th>
                  <td className="num">{fx(outcome[x.id].w - w0, 4)}</td>
                  <td className="num" data-value={`s33-L-${x.id}`}>
                    {fx(outcome[x.id].L)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="s3-aside">
          <Tex
            block
            name="s33-eq"
            tex={`\\Delta\\theta = -\\eta\\,\\nabla_\\theta L \\qquad \\eta = ${rateOf(r).lr}`}
          />
          <p className="lr-math" data-value="s33-result">
            L: <Change a={L0} b={sel.L} />
          </p>
          <p className="p21-hint" data-value="s33-read">
            {sel.L > L0
              ? 'The step went past the low point: the loss is now higher than before the update.'
              : sel.L < outcome.suitable.L - 1e-9 || r === 'suitable'
                ? 'A step of a useful size: most of the drop available along this direction.'
                : 'A short step: the loss fell, but only a little.'}
          </p>
          <LiveNet
            name="s33-net"
            layers={sel.it.after as typeof NET}
            prev={sel.it.before as typeof NET}
            mode="change"
            trace={after.traces[house]}
            lossText={fx(sel.L)}
            sel={W_R.id}
            height={240}
            label={`The network after one update at η ${rateOf(r).lr}, connections labelled with their change`}
          />
          <HousePicker value={house} set={setHouse} name="s33" />
        </div>
      </div>
    </div>
  );
}

/* ================================================================== slide 4 */

/** The three runs, computed after the first paint (they take a moment) and kept for the session. */
export function useComparison(): Record<RateId, Trainer> | null {
  const [runs, setRuns] = useState<Record<RateId, Trainer> | null>(null);
  useEffect(() => {
    const id = window.setTimeout(() => setRuns(comparison()), 0);
    return () => window.clearTimeout(id);
  }, []);
  return runs;
}

export function S4Matter() {
  const runs = useComparison();
  const [r, setR] = useState<RateId>('suitable');
  const [house, setHouse] = useState(0);
  if (!runs)
    return (
      <div className="p21-body">
        <p className="lr-dv lr-dv-empty" data-value="s34-wait">
          Running three trainings of {ITERS} iterations…
        </p>
      </div>
    );
  const facts = Object.fromEntries(RATES.map((x) => [x.id, behaviour(runs[x.id])])) as Record<
    RateId,
    ReturnType<typeof behaviour>
  >;
  const end = paramsAt(runs[r], ITERS);
  const ev = evaluate(end);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Three trainings, {ITERS} iterations each. Same start, same houses, same network, same loss: only η
        differs.
      </p>
      <div className="s3-stage">
        <div data-value="s34-chart">
          <RunsChart
            title="Loss L during training"
            xLabel="iteration"
            log
            start0
            wide
            emphasis={RATES.findIndex((x) => x.id === r)}
            colors={RATES.map((x) => RATE_COLOR[x.id])}
            series={RATES.map((x) => ({
              label: `${x.name} (η ${lrText(x.lr)})`,
              values: lossHistory(runs[x.id]),
            }))}
          />
          <p className="p21-hint">Logarithmic loss axis: each grid line is ten times the one below.</p>
        </div>
        <div className="s3-aside">
          <table className="lv-table lv-small" data-value="s34-facts">
            <thead>
              <tr>
                <th scope="col">Run</th>
                <th scope="col" className="num">
                  L: start → {ITERS}
                </th>
                <th scope="col" className="num">
                  rose
                </th>
              </tr>
            </thead>
            <tbody>
              {RATES.map((x) => (
                <tr key={x.id} className={x.id === r ? 's3-row-on' : undefined}>
                  <th scope="row">{x.name}</th>
                  <td className="num" data-value={`s34-L-${x.id}`}>
                    {fx(facts[x.id].start)} → {fx(facts[x.id].end)}
                  </td>
                  <td className="num" data-value={`s34-rises-${x.id}`}>
                    {facts[x.id].rises}×
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <ul className="s3-points" data-value="s34-read">
            {RATES.map((x) => (
              <li key={x.id} data-value={`s34-reading-${x.id}`}>
                <strong>{x.name}:</strong> {facts[x.id].reading}
                {x.id === 'small' && facts.small.end > facts.suitable.end ? ', but slowly' : ''}.
              </li>
            ))}
          </ul>
          <dl className="s3-kv s3-kv-wide" data-value="s34-terms">
            <dt>too slow</dt>
            <dd>tiny steps: many iterations for little progress</dd>
            <dt>overshooting</dt>
            <dd>a step passes the low region and lands higher</dd>
            <dt>oscillation</dt>
            <dd>steps keep crossing the region, so L goes up and down</dd>
            <dt>divergence</dt>
            <dd>each overshoot lands higher than the last, without limit (not reached in these runs)</dd>
          </dl>
        </div>
      </div>
      <Disclosure summary="The network each run ends with">
        <RateChoice value={r} set={setR} name="s34-r" label="Run" />
        <div className="s3-stage s3-stage-even">
          <LiveNet
            name="s34-net"
            layers={end}
            trace={ev.traces[house]}
            lossText={fx(ev.mse)}
            height={240}
            label={`The network after ${ITERS} iterations at η ${rateOf(r).lr}`}
          />
          <div>
            <HousePicker value={house} set={setHouse} name="s34" />
            <Tex
              block
              tex={`\\hat y_{${house + 1}} = ${tn(ev.preds[house], 2)} \\quad (y = ${HOUSES[house].actual}) \\qquad L = ${tn(ev.mse)}`}
            />
          </div>
        </div>
      </Disclosure>
    </div>
  );
}
