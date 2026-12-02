/**
 * Stage 3, Section 4 — Training the Complete Network (ADR-129). One engine run on the three houses (η = 0.0002),
 * iteration after iteration, each in five phases: forward pass, loss, backpropagation, parameter updates, next
 * iteration. The run is paced, can be paused, stepped phase by phase or iteration by iteration, and any completed
 * iteration can be inspected again without losing the run.
 *
 * Every value is the engine's: the iteration record (`Trainer`) holds the loss, the predictions, the mean gradients
 * and the update; the per-house forward and backward values come from an engine probe of the same parameters.
 */
import { useMemo, useRef, useState } from 'react';
import { RunsChart } from '../level3/common/RunsChart';
import { HOUSES, NODES, type Layer } from './experiment';
import { traceHouse } from './gradients';
import { Guide } from './guide';
import { forwardValues, HousePicker } from './netdraw';
import { HOUSES3 } from './s3-section3';
import { NET, traceGrads } from './s3-section1';
import { PName, ParamNet, ParamTable, fx, lossCurve, paramById, px, sx, useTicker } from './s3common';
import { forwardMath } from './section4';
import { Closing } from './Stage1';
import { Trainer, valueOf } from './train';

export const ETA4 = 0.0002;
const PHASES = [
  'Forward propagation',
  'Loss',
  'Backpropagation',
  'Parameter updates',
  'Next iteration',
] as const;
const PHASE_MS = 1600;
const MAX = 400;

export function S4Train() {
  const run = useRef<Trainer | null>(null);
  if (!run.current) {
    run.current = new Trainer(NET, HOUSES3, ETA4);
    run.current.step();
  }
  const [, setV] = useState(0);
  const [k, setK] = useState(0);
  const [ph, setPh] = useState(0);
  const [on, setOn] = useState(false);
  const [house, setHouse] = useState(0);
  const [sel, setSel] = useState('w:G1-Out');
  const t = run.current;
  const h = t.history;
  const it = h[k];
  const latest = h.length - 1;

  /** Moves to the next phase; past the last phase, the next iteration (running it if it has not run yet). */
  const advance = (): boolean => {
    if (ph < PHASES.length - 1) {
      setPh(ph + 1);
      return true;
    }
    if (k + 1 >= MAX) return false;
    if (k + 1 > latest) t.step();
    setK(k + 1);
    setPh(0);
    setV((x) => x + 1);
    return true;
  };
  useTicker(on, PHASE_MS, advance, () => setOn(false));
  const runMore = (n: number) => {
    setOn(false);
    const target = Math.min(MAX - 1, latest + n);
    while (t.history.length - 1 < target) t.step();
    setK(target);
    setPh(PHASES.length - 1);
    setV((x) => x + 1);
  };

  const before = it.before as Layer[];
  const after = it.after as Layer[];
  const tr = useMemo(() => HOUSES.map((hh) => traceHouse(before, hh)), [before]);
  const p = paramById(sel);
  const perHouse = tr.map((x) => valueOf(p, traceGrads(x)));
  const showAfter = ph >= 3;
  const trAfter = useMemo(() => traceHouse(after, HOUSES[house]), [after, house]);
  // The drawing shows the forward pass of the parameters it draws, for the selected house, and the loss L over all
  // three houses (the number the iteration minimises).
  const values = {
    ...forwardValues('n2221', showAfter ? trAfter : tr[house]),
    L: ph === 0 ? '' : fx(showAfter ? it.lossAfter : it.loss),
  };
  const notes: Record<string, string> = {};
  if (ph === 2)
    NODES.n2221
      .slice(1, 3)
      .forEach((ids, l) => ids.forEach((n, j) => (notes[n] = `∂ℓ/∂z ${fx(tr[house].back[l].dz[j])}`)));

  const body = (() => {
    switch (ph) {
      case 0:
        return (
          <>
            <HousePicker value={house} set={setHouse} name="s411" />
            {[0, 1, 2, 3].map((j) => (
              <div key={j}>{forwardMath(j, tr[house], before, HOUSES[house].actual)}</div>
            ))}
            <p className="p21-hint">The same forward pass runs for each of the three houses.</p>
          </>
        );
      case 1:
        return (
          <>
            {HOUSES.map((hh, n) => (
              <p key={hh.id} className="lr-math" data-value={`s411-l-${n}`}>
                ℓ<sub>{n + 1}</sub> = ({fx(it.preds[n])} − {hh.actual})² = {fx(tr[n].loss)}
              </p>
            ))}
            <p className="lr-math lr-math-key" data-value="s411-L">
              L = ⅓ (ℓ<sub>1</sub> + ℓ<sub>2</sub> + ℓ<sub>3</sub>) = <strong>{fx(it.loss)}</strong>
            </p>
          </>
        );
      case 2:
        return (
          <>
            <p className="lr-math">
              per house: ∂ℓ/∂ŷ = 2(ŷ − y) = {tr.map((x) => fx(x.dyhat)).join(' · ')}; then backward through G
              and H exactly as in Stage 2
            </p>
            <p className="lr-math" data-value="s411-mean">
              ∂L/∂
              <PName p={p} /> = ⅓ ({perHouse.map((v) => px(v)).join(' + ')}) ={' '}
              <strong>{fx(valueOf(p, it.grads))}</strong>
            </p>
            <p className="p21-hint">
              Select any parameter (network or table) to see its gradient built from the three houses.
            </p>
          </>
        );
      case 3:
        return (
          <p className="lr-math" data-value="s411-upd">
            θ ← θ − {ETA4} · ∂L/∂θ for all 15 · e.g. <PName p={p} />: {fx(valueOf(p, it.before), 4)} − {ETA4}{' '}
            × {px(valueOf(p, it.grads))} = <strong>{fx(valueOf(p, it.after), 5)}</strong>
          </p>
        );
      default:
        return (
          <p className="lr-math lr-math-key" data-value="s411-next">
            iteration {k + 1}: L {fx(it.loss)} → {fx(it.lossAfter)} ({sx(it.lossAfter - it.loss, 4)}).
            Iteration {k + 2} starts from these parameters: a new forward pass, new loss, new gradients.
          </p>
        );
    }
  })();

  return (
    <div className="p21-body">
      <p className="p21-lede">
        The whole cycle, repeated: forward → loss → backpropagation → update → next iteration. Three houses, η
        = {ETA4}.
      </p>
      <div className="lr-s4">
        <div className="lr-s4-net">
          <ParamNet
            layers={showAfter ? after : before}
            values={values}
            notes={notes}
            sel={sel}
            onSel={setSel}
            label={`Iteration ${k + 1}, phase ${PHASES[ph]}; ${showAfter ? 'updated' : 'current'} parameters`}
          />
        </div>
        <div className="p21-side">
          <Guide name="s411" steps={PHASES.map((text, i) => ({ text, done: ph > i }))} />
          <RunsChart
            title="Loss L so far"
            xLabel="iteration"
            log
            start0
            wide
            height={160}
            marker={k}
            series={[{ label: `η = ${ETA4}`, values: lossCurve(h) }]}
          />
        </div>
      </div>
      <div className="lr-s6-bar lr-s4-bar">
        <span className="lr-s6-step" data-value="s411-where">
          Iteration {k + 1} · {PHASES[ph]}
        </span>
        <button
          type="button"
          className="lv-btn lv-btn-primary p22-btn-sm"
          onClick={() => setOn(!on)}
          aria-pressed={on}
          data-control="s411-play"
        >
          {on ? '❚❚ Pause' : k === 0 && ph === 0 ? '▶ Start training' : '▶ Resume'}
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            setOn(false);
            advance();
          }}
          data-control="s411-phase"
        >
          Next phase →
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            setOn(false);
            if (ph < PHASES.length - 1) setPh(PHASES.length - 1);
            else advance();
          }}
          data-control="s411-iter"
        >
          {ph < PHASES.length - 1 ? 'Finish this iteration' : 'Next iteration →'}
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => runMore(10)}
          data-control="s411-ten"
        >
          Run 10 more
        </button>
        <span className="lr-steps-label">Inspect:</span>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            setOn(false);
            setK(Math.max(0, k - 1));
          }}
          disabled={k === 0}
          data-control="s411-prev"
        >
          ‹ Previous iteration
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            setOn(false);
            setK(Math.min(latest, k + 1));
          }}
          disabled={k >= latest}
          data-control="s411-later"
        >
          Later iteration ›
        </button>
        <span className="p21-hint" data-value="s411-count">
          {latest + 1} iteration{latest ? 's' : ''} run
        </span>
      </div>
      <div className="p21-two">
        <div className="lr-dv" data-value="s411-body" data-phase={ph} data-iter={k}>
          {body}
        </div>
        {ph >= 2 && (
          <ParamTable
            name="s411"
            caption={`Iteration ${k + 1}: gradients and updates`}
            sel={sel}
            onSel={setSel}
            cols={[
              { head: 'θ', cell: (q) => fx(valueOf(q, it.before), 4) },
              { head: '∂L/∂θ', cell: (q) => fx(valueOf(q, it.grads)), name: 's411-g' },
              ...(ph >= 3
                ? [{ head: 'θ new', cell: (q: typeof p) => fx(valueOf(q, it.after), 5), name: 's411-new' }]
                : []),
            ]}
          />
        )}
      </div>
      {latest >= 9 && (
        <Closing>
          After {latest + 1} iterations L is {fx(h[latest].lossAfter)} (it started at {fx(h[0].loss)}).
          Nothing new happened in any single iteration: the same five phases, each time from the parameters
          the last one left.
        </Closing>
      )}
    </div>
  );
}
