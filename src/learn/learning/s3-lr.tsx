/**
 * Stage 3, Section 2 — Understanding learning rates (ADR-132).
 *
 * 3. How does the learning rate affect a parameter update? One weight, one update from the starting network, with the
 *    learning rate on a slider. The gradient at the starting point is fixed; η scales the step. The loss curve along
 *    the weight (engine probes, the others held) shows where the step lands; the network, the predictions and the
 *    loss follow it, and the gradient at the new position is recalculated.
 * 4. Experimenting with learning rates: up to three runs, each with its own learning rate and its own training
 *    state, from identical starting parameters; their loss curves together, and a compact summary.
 *
 * Every number is the engine's (`s3-runs.ts`).
 */
import { useMemo, useState } from 'react';
import { RunsChart } from '../level3/common/RunsChart';
import { HOUSES } from './experiment';
import { HousePicker } from './netdraw';
import {
  ITERS,
  NET,
  S3_PARAM,
  S3_RANGE,
  S4_RANGE,
  behaviour,
  evaluate,
  lossHistory,
  pName,
  param,
  paramCurve,
  singleUpdate,
  trainRun,
} from './s3-runs';
import { fx, paramMarks } from './s3common';
import { LrSlider, PredBars, StepCurve } from './s3-ui';
import { Change, LiveNet, Tex, tn, tp, texName } from './s3viz';
import type { Trainer } from './train';

/* ================================================================== slide 3 */

export function S3Rate() {
  const p = param(S3_PARAM);
  const [lr, setLr] = useState(0.0001);
  const [house, setHouse] = useState(0);
  const base = useMemo(() => evaluate(NET), []);
  const u = useMemo(() => singleUpdate(p, lr), [p, lr]);
  // The loss along the weight, covering every step the slider allows.
  const curve = useMemo(() => {
    const far = u.w0 - S3_RANGE[1] * u.g;
    const lo = Math.min(u.w0, far);
    const hi = Math.max(u.w0, far);
    const m = (hi - lo) * 0.12;
    return paramCurve(p, lo - m, hi + m, 121);
  }, [p, u.w0, u.g]);
  const low = curve.reduce((b, x) => (x.L < b.L ? x : b));
  const L0 = base.mse;
  const L1 = u.ev.mse;
  const past = Math.sign(u.w1 - low.x) !== Math.sign(u.w0 - low.x);
  const reading =
    L1 > L0
      ? 'Too far: the step passed the low point, and the loss is now higher than before.'
      : past
        ? 'Past the lowest point, but the loss still fell.'
        : L0 - L1 < 0.25 * (L0 - low.L)
          ? 'A short step: the loss fell only a little.'
          : 'A useful step towards lower loss.';
  const n = texName(p);
  const d = u.w1 - u.w0;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        One update of {pName(p)}, from the starting network. The gradient sets the direction; the learning
        rate sets how far to move.
      </p>
      <div className="s3-lr-bar">
        <LrSlider value={lr} set={setLr} range={S3_RANGE} name="s33" />
        <span className="p21-hint">Try a very small value, a moderate one and a large one.</span>
      </div>
      <div className="s3-stage s3-stage-even">
        <div>
          <StepCurve
            name="s33-curve"
            pts={curve}
            x0={u.w0}
            L0={L0}
            dec={3}
            tangent={u.g}
            xLabel={`${pName(p)} (other parameters held)`}
            steps={[
              {
                id: 'step',
                from: u.w0,
                to: u.w1,
                Lto: L1,
                color: L1 > L0 ? 'var(--lv-incorrect)' : 'var(--lv-weight)',
                on: true,
                label: `the update at η ${String(lr)}`,
              },
            ]}
          />
          <Tex
            block
            name="s33-eq"
            tex={`${n}^{\\text{new}} = ${tn(u.w0, 4)} - \\underbrace{${lr}}_{\\eta}\\times \\underbrace{${tp(u.g)}}_{\\partial L/\\partial w} = ${tn(u.w1, 4)}`}
          />
          <dl className="s3-kv s3-kv-wide" data-value="s33-facts">
            <dt>gradient at w_old</dt>
            <dd data-value="s33-g">
              {fx(u.g)} <span className="s3-fixed">fixed: it belongs to the starting point, not to η</span>
            </dd>
            <dt>step Δw = −η ∂L/∂w</dt>
            <dd data-value="s33-step">{fx(d, 4)}</dd>
            <dt>gradient at w_new</dt>
            <dd data-value="s33-gnew">
              {fx(u.gNew)} <span className="s3-fixed">recalculated after the update</span>
            </dd>
          </dl>
        </div>
        <div className="s3-aside">
          <p className="lr-math" data-value="s33-result">
            L: <Change a={L0} b={L1} />
          </p>
          <p className="p21-hint" data-value="s33-read">
            {reading}
          </p>
          <LiveNet
            name="s33-net"
            layers={u.layers}
            trace={u.ev.traces[house]}
            lossText={fx(L1)}
            sel={p.id}
            highlight={paramMarks(p)}
            height={250}
            label={`The network after updating ${pName(p)} to ${fx(u.w1, 4)} at η ${String(lr)}`}
          />
          <HousePicker value={house} set={setHouse} name="s33" />
          <PredBars name="s33-bars" preds={u.ev.preds} ref={base.preds} refLabel="before" hi={house} />
        </div>
      </div>
    </div>
  );
}

/* ================================================================== slide 4 */

const SLOTS = ['A', 'B', 'C'] as const;
type SlotId = (typeof SLOTS)[number];
const SLOT_COLOR: Record<SlotId, string> = {
  A: 'var(--lv-input)',
  B: 'var(--lv-weight)',
  C: 'var(--lv-bias)',
};
interface Slot {
  id: SlotId;
  lr: number;
  run: Trainer | null;
}

export function S4Experiment() {
  const [slots, setSlots] = useState<Slot[]>([{ id: 'A', lr: 0.0001, run: null }]);
  const set = (id: SlotId, f: (s: Slot) => Slot) => setSlots((xs) => xs.map((s) => (s.id === id ? f(s) : s)));
  const add = () => {
    const free = SLOTS.find((x) => !slots.some((s) => s.id === x));
    if (free) setSlots((xs) => [...xs, { id: free, lr: 0.0001, run: null }]);
  };
  const remove = (id: SlotId) =>
    setSlots((xs) => {
      const rest = xs.filter((s) => s.id !== id);
      return rest.length ? rest : [{ id: 'A', lr: 0.0001, run: null }];
    });
  const done = slots.filter((s) => s.run);
  const facts = useMemo(
    () => Object.fromEntries(done.map((s) => [s.id, behaviour(s.run!)])),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [done.map((s) => s.id + s.lr).join()],
  ) as Record<SlotId, ReturnType<typeof behaviour>>;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Set a learning rate and train: {ITERS} iterations from the same starting network, on the same houses.
        Keep up to three runs and compare their loss curves.
      </p>
      <div className="s3-runs" data-value="s34-slots">
        {slots.map((s) => (
          <div
            key={s.id}
            className="s3-run"
            data-value={`s34-slot-${s.id}`}
            data-locked={!!s.run || undefined}
          >
            <p className="s3-run-head">
              <span className="s3-run-dot" style={{ background: SLOT_COLOR[s.id] }} /> Run {s.id}
              {s.run && <span className="s3-run-lock"> · η = {String(s.lr)} · kept</span>}
            </p>
            {s.run ? (
              <button
                type="button"
                className="lv-btn p22-btn-sm"
                onClick={() => remove(s.id)}
                data-control={`s34-remove:${s.id}`}
              >
                Remove
              </button>
            ) : (
              <>
                <LrSlider
                  value={s.lr}
                  set={(v) => set(s.id, (x) => ({ ...x, lr: v }))}
                  range={S4_RANGE}
                  name={`s34-${s.id}`}
                />
                <div className="s3-row">
                  <button
                    type="button"
                    className="lv-btn lv-btn-primary p22-btn-sm"
                    onClick={() => set(s.id, (x) => ({ ...x, run: trainRun(x.lr) }))}
                    data-control={`s34-run:${s.id}`}
                  >
                    ▶ Train {ITERS} iterations
                  </button>
                  {slots.length > 1 && (
                    <button
                      type="button"
                      className="lv-btn p22-btn-sm"
                      onClick={() => remove(s.id)}
                      data-control={`s34-remove:${s.id}`}
                    >
                      Remove
                    </button>
                  )}
                </div>
              </>
            )}
          </div>
        ))}
        {slots.length < 3 && (
          <button
            type="button"
            className="lv-btn s3-run-add"
            onClick={add}
            disabled={!slots.every((s) => s.run)}
            data-control="s34-add"
          >
            + Add a run to compare
          </button>
        )}
      </div>
      <div data-value="s34-chart">
        {done.length ? (
          <RunsChart
            title="Loss L during training"
            xLabel="iteration"
            log
            start0
            wide
            height={190}
            colors={done.map((s) => SLOT_COLOR[s.id])}
            series={done.map((s) => ({
              label: `Run ${s.id} (η ${String(s.lr)})`,
              values: lossHistory(s.run!),
            }))}
          />
        ) : (
          <p className="lr-dv lr-dv-empty s3-chart-empty">The loss curves appear here.</p>
        )}
      </div>
      {done.length > 0 && (
        <table className="lv-table lv-small s3-summary" data-value="s34-summary">
          <thead>
            <tr>
              <th scope="col">Run</th>
              <th scope="col" className="num">
                η
              </th>
              <th scope="col" className="num">
                initial L
              </th>
              <th scope="col" className="num">
                L after {ITERS}
              </th>
              <th scope="col">what the curve did</th>
            </tr>
          </thead>
          <tbody>
            {done.map((s) => (
              <tr key={s.id}>
                <th scope="row">
                  <span className="s3-run-dot" style={{ background: SLOT_COLOR[s.id] }} /> {s.id}
                </th>
                <td className="num">{String(s.lr)}</td>
                <td className="num">{fx(facts[s.id].start)}</td>
                <td className="num" data-value={`s34-end-${s.id}`}>
                  {fx(facts[s.id].end)}
                </td>
                <td data-value={`s34-read-${s.id}`}>{facts[s.id].reading}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p className="p21-hint">
        Try a very small, a moderate and a large learning rate. Every run starts from the same parameters as
        the {HOUSES.length} houses’ network on slide 1.
      </p>
    </div>
  );
}
