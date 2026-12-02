/**
 * The Training Lab (ADR-129): open-ended training of the 2–2–2–1 network, outside the stages. No guided sequence:
 * choose the data, the starting parameters and the learning rate, train, pause, step, change the rate, reset, and
 * keep runs to compare.
 *
 * Every run is an engine run (`Trainer`, the engine's own training loop), with its own parameters and history; the
 * datasets are the experiment's houses and the engine's own generators (two inputs, one target).
 */
import { useMemo, useRef, useState } from 'react';
import { RunsChart } from '../level3/common/RunsChart';
import {
  Choices,
  PName,
  ParamNet,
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
import { StageBar } from './StageBar';
import { DATASETS, DATA_NAMES, PRESETS, STARTS, START_NAMES, startOf, type Start } from './lab';
import { Trainer, valueOf, type TrainData } from './train';
import './learning.css';
import '../page22/page22.css';
import '../page21/page21.css';

const RATES = [0.00002, 0.0001, 0.0002, 0.0004, 0.001, 0.01, 0.05, 0.1, 0.5] as const;
const SPEEDS = [1, 5, 20] as const;
export const LAB_MAX = 1000;
const TICK_MS = 90;

interface Kept {
  label: string;
  values: number[];
}

export function TrainingLab() {
  const [data, setData] = useState('houses');
  const [start, setStart] = useState<Start>('stage2');
  const [lr, setLr] = useState<number>(0.0002);
  const [speed, setSpeed] = useState<number>(5);
  const [on, setOn] = useState(false);
  const [sel, setSel] = useState('w:G1-Out');
  const [kept, setKept] = useState<Kept[]>([]);
  const [, setV] = useState(0);
  const ds = useMemo(() => DATASETS[data](), [data]);
  const make = (d: TrainData, s: Start, r: number) => new Trainer(startOf(s), d, r);
  const run = useRef<Trainer | null>(null);
  if (!run.current) run.current = make(ds, start, lr);
  const t = run.current;
  const bump = () => setV((x) => x + 1);
  const reset = (d = ds, s = start, r = lr) => {
    setOn(false);
    run.current = make(d, s, r);
    bump();
  };
  const step = (n: number) => {
    for (let i = 0; i < n; i++) if (t.history.length >= LAB_MAX || !t.step()) break;
    bump();
    return t.history.length < LAB_MAX && !t.diverged;
  };
  useTicker(
    on,
    TICK_MS,
    () => step(speed),
    () => setOn(false),
  );

  const h = t.history;
  const last = h[h.length - 1];
  const cur = t.params();
  const p = paramById(sel);
  const marks = h.map((it, i) => (i > 0 && it.lr !== h[i - 1].lr ? i : -1)).filter((i) => i > 0);
  const preds = t.predictions();
  const label = `${DATA_NAMES[data]} · ${START_NAMES[start]} · η ${h.length ? [...new Set(h.map((x) => lrText(x.lr)))].join('→') : lrText(lr)} · ${h.length} it.`;
  const full = h.length >= LAB_MAX;

  return (
    <div className="lr" data-page="training-lab">
      <StageBar current={0} />
      <h1>Training Lab</h1>
      <p className="p21-lede">
        Train the 2–2–2–1 network yourself. Every iteration is the engine’s own: forward and backward passes
        over the whole dataset, L = mean of (ŷ − y)², then θ ← θ − η∇θL for all 15 parameters.
      </p>
      <div className="s3-lab-setup" data-value="lab-setup">
        <Choices
          label="Settings that train well"
          options={PRESETS.map((x) => x.id)}
          value={PRESETS.find((x) => x.data === data && x.start === start && x.lr === lr)?.id ?? null}
          set={(id) => {
            const x = PRESETS.find((q) => q.id === id)!;
            setData(x.data);
            setStart(x.start);
            setLr(x.lr);
            reset(DATASETS[x.data](), x.start, x.lr);
          }}
          name="lab-preset"
          text={(id) => {
            const x = PRESETS.find((q) => q.id === id)!;
            return `${DATA_NAMES[x.data]} · ${START_NAMES[x.start].replace('Random ', '')} · η ${lrText(x.lr)}`;
          }}
        />
        <Choices
          label="Data"
          options={Object.keys(DATASETS)}
          value={data}
          set={(d) => {
            setData(d);
            reset(DATASETS[d](), start, lr);
          }}
          name="lab-data"
          text={(d) => DATA_NAMES[d]}
        />
        <Choices
          label="Start from"
          options={STARTS}
          value={start}
          set={(s) => {
            setStart(s);
            reset(ds, s, lr);
          }}
          name="lab-start"
          text={(s) => START_NAMES[s]}
        />
        <Choices
          label="Learning rate η"
          options={RATES}
          value={lr}
          set={(r) => {
            setLr(r);
            t.setLr(r);
            bump();
          }}
          name="lab-lr"
          text={lrText}
        />
      </div>
      <div className="lr-s6-bar lr-s4-bar">
        <button
          type="button"
          className="lv-btn lv-btn-primary p22-btn-sm"
          onClick={() => setOn(!on)}
          disabled={!on && (full || t.diverged)}
          aria-pressed={on}
          data-control="lab-play"
        >
          {on ? '❚❚ Pause' : h.length === 0 ? '▶ Train' : '▶ Resume'}
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            setOn(false);
            step(1);
          }}
          disabled={full || t.diverged}
          data-control="lab-step"
        >
          Step
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            setOn(false);
            step(100);
          }}
          disabled={full || t.diverged}
          data-control="lab-100"
        >
          +100 iterations
        </button>
        <button type="button" className="lv-btn p22-btn-sm" onClick={() => reset()} data-control="lab-reset">
          ↺ Reset
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => setKept([...kept.slice(-3), { label, values: lossCurve(h) }])}
          disabled={h.length === 0}
          data-control="lab-keep"
        >
          Keep this run
        </button>
        {kept.length > 0 && (
          <button
            type="button"
            className="lv-btn p22-btn-sm"
            onClick={() => setKept([])}
            data-control="lab-clear"
          >
            Clear kept runs
          </button>
        )}
        <Choices
          label="Speed"
          options={SPEEDS}
          value={speed}
          set={setSpeed}
          name="lab-speed"
          text={(s) => `${s}/tick`}
        />
        <span className="lr-s6-step" data-value="lab-status">
          iteration {h.length} · η = {lrText(t.lr)} · L ={' '}
          {fx(
            last ? last.lossAfter : preds.reduce((s, v, i) => s + (v - ds.ys[i]) ** 2, 0) / ds.ys.length,
            4,
          )}
          {t.diverged
            ? ' · stopped: the values are no longer finite numbers'
            : full
              ? ` · limit of ${LAB_MAX} reached`
              : ''}
        </span>
      </div>
      <div className="p21-two p21-two-wide">
        <div data-value="lab-chart">
          {h.length > 0 || kept.length > 0 ? (
            <RunsChart
              title="Loss L"
              xLabel="iteration"
              log
              start0
              wide
              marks={marks}
              series={[...kept, ...(h.length ? [{ label: `now: ${label}`, values: lossCurve(h) }] : [])]}
            />
          ) : (
            <p className="lr-dv lr-dv-empty">Train or step to see the loss.</p>
          )}
          {h.length > 0 && (
            <RunsChart
              fit
              title={`${pText(p)} during this run`}
              xLabel="iteration"
              start0
              wide
              height={150}
              marks={marks}
              series={[{ label: pText(p), values: trajectory(p, h) }]}
            />
          )}
        </div>
        <div className="p21-side">
          <ParamNet
            layers={cur}
            sel={sel}
            onSel={setSel}
            label={`Current network; selected ${sel}`}
            height={250}
          />
          {last && (
            <p className="lr-math" data-value="lab-last">
              last update: <PName p={p} /> {fx(valueOf(p, last.before), 4)} − {lrText(last.lr)} ×{' '}
              {fx(valueOf(p, last.grads), 4)} = {fx(valueOf(p, last.after), 4)}
            </p>
          )}
        </div>
      </div>
      <div className="p21-two">
        <ParamTable
          name="lab"
          caption="Parameters, latest gradients and changes"
          sel={sel}
          onSel={setSel}
          cols={[
            { head: 'Value', cell: (q) => fx(valueOf(q, cur), 4), name: 'lab-v' },
            { head: 'Last ∂L/∂θ', cell: (q) => (last ? fx(valueOf(q, last.grads), 4) : '—'), name: 'lab-g' },
            {
              head: 'Last change',
              cell: (q) => (last ? sx(valueOf(q, last.after) - valueOf(q, last.before), 6) : '—'),
            },
          ]}
        />
        <div className="lv-table-wrap" role="region" aria-label="Predictions" tabIndex={0}>
          <table className="lv-table lv-small" data-value="lab-preds">
            <caption>
              {ds.name}: predictions now{ds.xs.length > 10 ? ' (first 10 examples)' : ''}
            </caption>
            <thead>
              <tr>
                <th scope="col">{ds.inputs[0]}</th>
                <th scope="col">{ds.inputs[1]}</th>
                <th scope="col" className="num">
                  y
                </th>
                <th scope="col" className="num">
                  ŷ
                </th>
              </tr>
            </thead>
            <tbody>
              {ds.xs.slice(0, 10).map((x, i) => (
                <tr key={i}>
                  <td>{fx(x[0], 2)}</td>
                  <td>{fx(x[1], 2)}</td>
                  <td className="num">{fx(ds.ys[i], 2)}</td>
                  <td className="num" data-value={`lab-yhat-${i}`}>
                    {fx(preds[i], 3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
