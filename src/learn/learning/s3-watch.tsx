/**
 * Stage 3, Section 3 — Watching a Network Learn (ADR-131).
 *
 * 5. Watch the network learn: pick a learning rate and start; the engine trains (forward pass, loss, backward pass,
 *    update of all fifteen parameters) and the network shows each new state — its connections, its activations, its
 *    predictions — with a compact loss curve. Each rate has its own independent run; Start, Pause, Resume, Reset.
 *    Selecting a connection or neuron shows its value and its latest update.
 * 6. Compare learning outcomes: the three runs' loss curves; a selected run's final network, its predictions before
 *    and after, the target, the loss and the number of iterations; three takeaways and the way to the Training Lab.
 */
import { useRef, useState } from 'react';
import { RunsChart } from '../level3/common/RunsChart';
import { href } from '../router';
import { HOUSES } from './experiment';
import { HousePicker } from './netdraw';
import { useComparison } from './s3-rates';
import {
  DATA,
  ITERS,
  NET,
  RATES,
  behaviour,
  evaluate,
  lossHistory,
  paramsAt,
  rateOf,
  type RateId,
} from './s3-runs';
import { fx, lrText, paramById, useTicker } from './s3common';
import { PredBars, RATE_COLOR, RateChoice } from './s3-ui';
import { LiveNet, ParamInspector } from './s3viz';
import { Closing } from './Stage1';
import { Trainer, valueOf } from './train';

const TICK_MS = 90;

/* ================================================================== slide 5 */

export function S5Watch() {
  // One independent run per learning rate: switching rates never touches another run's state.
  const runs = useRef<Record<RateId, Trainer> | null>(null);
  if (!runs.current)
    runs.current = Object.fromEntries(RATES.map((x) => [x.id, new Trainer(NET, DATA, x.lr)])) as Record<
      RateId,
      Trainer
    >;
  const [, setV] = useState(0);
  const [r, setR] = useState<RateId>('suitable');
  const [on, setOn] = useState(false);
  const [house, setHouse] = useState(0);
  const [sel, setSel] = useState<string | null>(null);
  const t = runs.current[r];
  const h = t.history;
  const done = h.length >= ITERS;
  useTicker(
    on,
    TICK_MS,
    () => {
      if (t.history.length >= ITERS) return false;
      t.step();
      setV((x) => x + 1);
      return t.history.length < ITERS;
    },
    () => setOn(false),
  );
  const layers = paramsAt(t, h.length);
  const ev = evaluate(layers);
  const start = evaluate(NET);
  const last = h[h.length - 1];
  const p = sel ? paramById(sel) : null;
  const reset = () => {
    setOn(false);
    runs.current![r] = new Trainer(NET, DATA, rateOf(r).lr);
    setV((x) => x + 1);
  };
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Choose a learning rate and start. Each iteration the engine runs the three houses forward, measures
        the loss, finds every gradient and updates all fifteen parameters — and the network below changes.
      </p>
      <div className="lr-s6-bar lr-s4-bar">
        <RateChoice
          value={r}
          set={(x) => {
            setOn(false);
            setR(x);
          }}
          name="s35-r"
        />
        <button
          type="button"
          className="lv-btn lv-btn-primary p22-btn-sm"
          onClick={() => setOn(!on)}
          disabled={!on && done}
          aria-pressed={on}
          data-control="s35-play"
        >
          {on ? '❚❚ Pause' : h.length === 0 ? '▶ Start' : done ? 'Finished' : '▶ Resume'}
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={reset}
          disabled={h.length === 0}
          data-control="s35-reset"
        >
          ↺ Reset
        </button>
        <span className="lr-s6-step" data-value="s35-status">
          iteration {h.length} of {ITERS} · L = {fx(ev.mse)}
        </span>
      </div>
      <div className="s3-stage">
        <div>
          <LiveNet
            name="s35-net"
            layers={layers}
            trace={ev.traces[house]}
            lossText={fx(ev.mse)}
            sel={sel}
            onSel={setSel}
            label={`The network after ${h.length} iterations at η ${rateOf(r).lr}; ${HOUSES[house].area} m² house: prediction ${fx(ev.preds[house])}`}
          />
          <HousePicker value={house} set={setHouse} name="s35" />
        </div>
        <div className="s3-aside">
          <PredBars name="s35-bars" preds={ev.preds} ref={start.preds} refLabel="at the start" hi={house} />
          <RunsChart
            title="Loss L so far"
            xLabel="iteration"
            log
            start0
            wide
            height={140}
            colors={[RATE_COLOR[r]]}
            series={[{ label: `η ${lrText(rateOf(r).lr)}`, values: lossHistory(t) }]}
          />
          {p ? (
            last ? (
              <ParamInspector
                p={p}
                before={valueOf(p, last.before)}
                grad={valueOf(p, last.grads)}
                lr={last.lr}
                after={valueOf(p, last.after)}
                title={
                  <>
                    Latest update of {p.kind === 'w' ? `w ${p.from}→${p.to}` : `b ${p.to}`} (iteration{' '}
                    {h.length})
                  </>
                }
              />
            ) : (
              <p className="p21-hint" data-value="insp-param">
                {p.kind === 'w' ? `w ${p.from}→${p.to}` : `b ${p.to}`} = {fx(valueOf(p, layers), 4)}. Start
                training to see it update.
              </p>
            )
          ) : (
            <p className="p21-hint">
              Optional: select a connection or a neuron to see its value and latest update.
            </p>
          )}
        </div>
      </div>
      {done && (
        <Closing>
          {rateOf(r).name} learning rate: L {fx(start.mse)} → {fx(ev.mse)} in {ITERS} iterations. Try the
          other rates, then compare all three on the next slide.
        </Closing>
      )}
    </div>
  );
}

/* ================================================================== slide 6 */

export function S6Compare() {
  const runs = useComparison();
  const [r, setR] = useState<RateId>('suitable');
  const [house, setHouse] = useState(0);
  if (!runs)
    return (
      <div className="p21-body">
        <p className="lr-dv lr-dv-empty">Running three trainings of {ITERS} iterations…</p>
      </div>
    );
  const t = runs[r];
  const start = evaluate(NET);
  const end = evaluate(paramsAt(t, ITERS));
  const facts = Object.fromEntries(RATES.map((x) => [x.id, behaviour(runs[x.id])])) as Record<
    RateId,
    ReturnType<typeof behaviour>
  >;
  const best = RATES.reduce((b, x) => (facts[x.id].end < facts[b].end ? x.id : b), RATES[0].id as RateId);
  return (
    <div className="p21-body">
      <p className="p21-lede">The same three trainings. Select one to see the network it produced.</p>
      <RateChoice value={r} set={setR} name="s36-r" label="Run" />
      <div className="s3-stage">
        <div>
          <LiveNet
            name="s36-net"
            layers={paramsAt(t, ITERS)}
            trace={end.traces[house]}
            lossText={fx(end.mse)}
            label={`The network after ${ITERS} iterations at η ${rateOf(r).lr}`}
          />
          <HousePicker value={house} set={setHouse} name="s36" />
        </div>
        <div className="s3-aside">
          <RunsChart
            title="Loss L during training"
            xLabel="iteration"
            log
            start0
            wide
            height={170}
            emphasis={RATES.findIndex((x) => x.id === r)}
            colors={RATES.map((x) => RATE_COLOR[x.id])}
            series={RATES.map((x) => ({
              label: `${x.name} (η ${lrText(x.lr)})`,
              values: lossHistory(runs[x.id]),
            }))}
          />
          <table className="lv-table lv-small" data-value="s36-table">
            <thead>
              <tr>
                <th scope="col">House</th>
                <th scope="col" className="num">
                  target y
                </th>
                <th scope="col" className="num">
                  ŷ start
                </th>
                <th scope="col" className="num">
                  ŷ after {ITERS}
                </th>
              </tr>
            </thead>
            <tbody>
              {HOUSES.map((hh, i) => (
                <tr key={hh.id} className={i === house ? 's3-row-on' : undefined}>
                  <th scope="row">{hh.area} m²</th>
                  <td className="num">{hh.actual}</td>
                  <td className="num">{fx(start.preds[i], 2)}</td>
                  <td className="num" data-value={`s36-y-${i}`}>
                    {fx(end.preds[i], 2)}
                  </td>
                </tr>
              ))}
              <tr>
                <th scope="row">L</th>
                <td />
                <td className="num">{fx(start.mse)}</td>
                <td className="num" data-value="s36-L">
                  {fx(end.mse)}
                </td>
              </tr>
            </tbody>
          </table>
          <p className="p21-hint" data-value="s36-read">
            {rateOf(r).name}: {facts[r].reading}, {facts[r].iterations} iterations.
          </p>
        </div>
      </div>
      <p className="p21-hint" data-value="s36-depends">
        Of these three, η = {lrText(rateOf(best).lr)} ({rateOf(best).name.toLowerCase()}) ended with the
        lowest loss. That is a property of this network, these houses and this starting point: a different
        model, data set or initialisation can need a different rate.
      </p>
      <div className="s3-phase" data-value="s36-takeaways">
        <p className="s3-phase-title">Takeaways</p>
        <ol className="s3-takeaways">
          <li>Parameters must be updated to improve the network’s predictions.</li>
          <li>Gradient descent uses the loss gradients to decide each update: θ ← θ − η∇θL.</li>
          <li>
            The learning rate sets the size of the updates, and can decide whether training is slow, efficient
            or unstable.
          </li>
        </ol>
      </div>
      <Closing
        transition={
          <>
            To train networks yourself on other data, open the{' '}
            <a href={href.trainingLab} data-control="s36-lab">
              Training Lab
            </a>
            .
          </>
        }
      >
        Stage 3 is complete: you have watched gradient descent improve a network, and seen how much the
        learning rate matters.
      </Closing>
    </div>
  );
}
