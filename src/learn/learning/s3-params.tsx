/**
 * Stage 3, Section 1 — Updating network parameters (ADR-132).
 *
 * 1. Why do parameters need updating? Select a connection on the network and set its weight to one of a few values:
 *    the network recomputes; the houses' predicted and actual prices (grouped bars, inspectable by hover or focus)
 *    and the loss change, beside the original outcome. The loss box is green when L fell, red when it rose.
 * 2. How does gradient descent update parameters? Why the gradient is subtracted; the update rule for a weight and for
 *    a bias, written as an equation whose every factor can be selected (the network highlights what it refers to, the
 *    panel beside it gives its meaning and numbers); then the update applied and animated on a large network, with
 *    the predictions before and after it and the loss, shown automatically (ADR-133).
 *
 * Every number is the engine's (`s3-runs.ts`).
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { HOUSES } from './experiment';
import { chainMarks } from './chain';
import { selectionMarks, type EqSel } from './equation';
import { HousePicker } from './netdraw';
import {
  ETA,
  NET,
  choicesFor,
  evaluate,
  firstUpdate,
  houseGrad,
  pName,
  param,
  valueOf,
  withParam,
} from './s3-runs';
import { Choices, fx, paramMarks } from './s3common';
import { HouseBars, LossBox, UpdateEquation, UpdateExplain, type UpdKey } from './s3-ui';
import { GradTrace, paramChain } from './s3-gradtrace';
import { Change, LiveNet, Tex, tn, tp, texName } from './s3viz';
import type { ParamRef } from './train';

/** The elements downstream of a parameter: everything its change passes through on the way to the loss. */
export function downstream(p: ParamRef): string[] {
  const out = [...paramMarks(p)];
  const L = [['A', 'R'], ['H1', 'H2'], ['G1', 'G2'], ['Out']];
  let cur = [p.to];
  for (let l = L.findIndex((x) => x.includes(p.to)); l < L.length - 1; l++) {
    const nxt = L[l + 1];
    cur.forEach((a) => nxt.forEach((b) => out.push(`${a}-${b}`)));
    out.push(...nxt);
    cur = nxt;
  }
  out.push('Out-L', 'L');
  return [...new Set(out)];
}

/** The houses' actual prices (the targets). */
const ACTUAL = HOUSES.map((h) => h.actual);

/* ================================================================== slide 1 */

export function S1Why() {
  const [pid, setPid] = useState('w:G1-Out');
  const [val, setVal] = useState<number | null>(null);
  const [house, setHouse] = useState(0);
  const p = param(pid);
  const w0 = valueOf(p, NET);
  const opts = useMemo(() => choicesFor(p), [p]);
  const base = useMemo(() => evaluate(NET), []);
  const layers = useMemo(() => (val === null ? NET : withParam(NET, p, val)), [p, val]);
  const now = useMemo(() => (val === null ? base : evaluate(layers)), [val, base, layers]);
  const changed = val !== null;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The weights and biases decide how the inputs become predictions. Select a connection on the network,
        then give its weight another value.
      </p>
      <div className="s3-stage s3-stage-net">
        <div>
          <div className="s3-row">
            <Choices
              label={`${pName(p)}: ${fx(w0, 2)} →`}
              options={opts}
              value={val}
              set={setVal}
              name="s31-w"
            />
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              onClick={() => setVal(null)}
              disabled={!changed}
              data-control="s31-reset"
            >
              Original
            </button>
          </div>
          <LiveNet
            name="s31-net"
            layers={layers}
            trace={now.traces[house]}
            lossText={fx(now.mse)}
            sel={pid}
            onSel={(id) => {
              if (!id.startsWith('w:')) return;
              setPid(id);
              setVal(null);
            }}
            highlight={changed ? downstream(p) : paramMarks(p)}
            height={340}
            label={`The network with ${pName(p)} = ${fx(val ?? w0, 2)}; ${HOUSES[house].area} m² house: prediction ${fx(now.preds[house])}; loss ${fx(now.mse)}`}
          />
          <HousePicker value={house} set={setHouse} name="s31" />
        </div>
        <div className="s3-aside">
          <HouseBars
            name="s31-bars"
            series={[
              ...(changed
                ? [
                    {
                      key: 'orig',
                      label: 'Prediction with the original weight',
                      kind: 'before' as const,
                      values: base.preds,
                    },
                  ]
                : []),
              {
                key: 'pred',
                label: changed ? 'Prediction now' : 'Predicted price',
                kind: 'pred',
                values: now.preds,
              },
              { key: 'actual', label: 'Actual price', kind: 'actual', values: ACTUAL },
            ]}
          />
          <p className="p21-hint s3-bars-help">
            Each group represents one house. Compare the network’s predicted price with the actual price: the
            difference between them is the prediction error. The loss (MSE) combines all three houses, so one
            prediction can improve while another gets worse.
          </p>
          <div className="s3-phase" data-value="s31-loss">
            <Tex block tex={`L = \\tfrac13\\sum_{n=1}^{3}(\\hat y_n - y_n)^2`} />
            <LossBox
              a={base.mse}
              b={now.mse}
              changed={changed}
              name="s31-box"
              idle="The original weights. Change a weight to compare."
            />
          </div>
          <ol className="s3-flow" data-value="s31-flow" data-on={changed || undefined}>
            <li>parameter changes</li>
            <li>network computes differently</li>
            <li>predictions change</li>
            <li>loss changes</li>
          </ol>
        </div>
      </div>
      <p className="s3-key-line" data-value="s31-key">
        A network learns by finding parameter values that produce predictions with lower loss.
      </p>
    </div>
  );
}

/* ================================================================== slide 2 */

const S2_PARAMS = ['w:A-H1', 'b:H1'] as const;
/** How long the applied update takes to animate on the network (ms); instant with reduced motion. */
const TWEEN_MS = 900;

/** Slide 2's wording for each factor of the update equation (slide 5 keeps its own). */
function s2Notes(p: ParamRef, grad: number): Partial<Record<UpdKey, { title: string; note: ReactNode }>> {
  const what = p.kind === 'w' ? 'weight' : 'bias';
  return {
    old: { title: `θ_old: the starting ${what}`, note: `The value the network uses now, before the update.` },
    eta: {
      title: 'η: controls the update size',
      note: 'A small positive number chosen before training. The same η scales every weight’s and bias’s update.',
    },
    grad: {
      title: '∂L/∂θ: how the loss changes with this parameter',
      note: (
        <>
          Backpropagation calculates it for each house; L averages the three houses, so the gradient averages
          theirs — traced house by house below. It is {grad > 0 ? 'positive' : 'negative'}: increasing this{' '}
          {what} would locally {grad > 0 ? 'increase' : 'decrease'} the loss.
        </>
      ),
    },
    step: {
      title: 'η · ∂L/∂θ: the amount of change',
      note: (
        <>
          Subtracting it moves the {what} against the gradient:{' '}
          {grad > 0
            ? 'the gradient is positive, so the ' + what + ' decreases'
            : 'the gradient is negative, so the ' + what + ' increases'}
          .
        </>
      ),
    },
    new: {
      title: `θ_new: the resulting ${what}`,
      note: 'The value the network uses from now on; its predictions and loss are recalculated with it.',
    },
  };
}

export function S2Update() {
  const [pid, setPid] = useState<string>(S2_PARAMS[0]);
  const [sel, setSel] = useState<UpdKey | null>('grad');
  const [applied, setApplied] = useState(false);
  /** The animation's progress, 0 … 1 (1 = the update fully applied). */
  const [t, setT] = useState(0);
  /** The house whose chain rule is traced under the ∂L/∂θ explanation, and the selected part of it. */
  const [gh, setGh] = useState(0);
  const [gsel, setGsel] = useState<EqSel>('lhs');
  const p = param(pid);
  const it = firstUpdate(ETA);
  const before = valueOf(p, it.before);
  const g = valueOf(p, it.grads);
  const after = valueOf(p, it.after);
  const base = useMemo(() => evaluate(NET), []);
  const houses = base.traces.map((tr) => houseGrad(tr, p));
  const upd = useMemo(() => withParam(NET, p, after), [p, after]);
  const ev1 = useMemo(() => evaluate(upd), [upd]);
  const all = useMemo(() => evaluate(it.after), [it]);
  const done = applied && t >= 1;
  // The network during the animation: the parameter on its way from its old value to the engine's new value.
  const shown = useMemo(
    () => (!applied ? NET : t >= 1 ? upd : withParam(NET, p, before + (after - before) * t)),
    [applied, t, upd, p, before, after],
  );
  useEffect(() => {
    if (!applied || t >= 1) return;
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      setT(1);
      return;
    }
    const t0 = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const k = Math.min(1, (now - t0) / TWEEN_MS);
      setT(k);
      if (k < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [applied]);
  const n = texName(p);
  const choose = (id: string) => {
    setPid(id);
    setApplied(false);
    setT(0);
    setSel('grad');
    setGsel('lhs');
  };
  const tracing = sel === 'grad';
  const gchain = useMemo(() => paramChain(NET, base.traces[gh], p), [base, gh, p]);
  const marks = tracing
    ? [...new Set([...paramMarks(p), ...(selectionMarks(gchain, gsel) ?? chainMarks(gchain)), 'L', 'Out-L'])]
    : paramMarks(p);
  const notes = useMemo(() => s2Notes(p, g), [p, g]);
  return (
    <div className="p21-body">
      <div className="s3-intro" data-value="s32-intro">
        <ol className="s3-intro-steps">
          <li>The network uses its weights and biases to calculate predictions.</li>
          <li>The loss measures how far the predictions are from the actual prices.</li>
          <li>A gradient ∂L/∂θ says how the loss changes when a parameter θ changes.</li>
          <li>Gradient descent uses the gradients to adjust the parameters.</li>
        </ol>
        <p className="s3-key-line s3-roles" data-value="s32-roles">
          Backpropagation calculates gradients. Gradient descent uses those gradients to update weights and
          biases.
        </p>
      </div>
      <div className="s3-why">
        <div>
          <Tex
            block
            name="s32-rules"
            tex={`w_{\\text{new}} = w_{\\text{old}} - \\eta\\,\\frac{\\partial L}{\\partial w} \\qquad\\qquad b_{\\text{new}} = b_{\\text{old}} - \\eta\\,\\frac{\\partial L}{\\partial b}`}
          />
          <p className="p21-hint">
            Biases also affect the network’s computation — every neuron adds its bias — so they are updated by
            the same rule.
          </p>
        </div>
        <div data-value="s32-why">
          <p className="s3-why-title">Why subtract the gradient?</p>
          <p className="p21-hint">
            A positive gradient means increasing the parameter locally increases the loss; a negative gradient
            means increasing it decreases the loss. Gradient descent moves in the opposite direction.
          </p>
          <table className="lv-table lv-small s3-why-table">
            <thead>
              <tr>
                <th scope="col">Gradient</th>
                <th scope="col">Parameter update direction</th>
              </tr>
            </thead>
            <tbody>
              <tr data-on={g > 0 || undefined}>
                <td>Positive</td>
                <td>Decrease the parameter</td>
              </tr>
              <tr data-on={g < 0 || undefined}>
                <td>Negative</td>
                <td>Increase the parameter</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      <div className="lv-row s3-choices" role="group" aria-label="Parameter">
        <span className="lr-pick-label">Update</span>
        {S2_PARAMS.map((id) => (
          <button
            key={id}
            type="button"
            className="lv-btn p22-btn-sm"
            aria-pressed={pid === id}
            onClick={() => choose(id)}
            data-control={`s32-p:${id}`}
          >
            {id.startsWith('w') ? 'a weight' : 'a bias'}: {pName(param(id))}
          </button>
        ))}
        <span className="s3-sep" aria-hidden="true" />
        <button
          type="button"
          className="lv-btn lv-btn-primary p22-btn-sm"
          aria-pressed={applied}
          disabled={applied}
          onClick={() => {
            setApplied(true);
            setT(0);
            setSel('new');
          }}
          data-control="s32-apply"
        >
          Apply the update
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          disabled={!applied}
          onClick={() => {
            setApplied(false);
            setT(0);
          }}
          data-control="s32-before"
        >
          ↺ Before the update
        </button>
      </div>
      <div className="s3-stage s3-stage-even s3-eqrow">
        <div>
          <UpdateEquation
            p={p}
            before={before}
            grad={g}
            lr={ETA}
            after={after}
            sel={sel}
            onSel={setSel}
            name="s32"
            showNew={applied}
          />
          <Tex
            block
            name="s32-sub"
            tex={`${n}^{\\text{new}} = ${tn(before, 4)} - ${ETA}\\times ${tp(g)} = ${applied ? tn(after, 6) : '\\;?'}`}
          />
        </div>
        <UpdateExplain
          p={p}
          sel={sel}
          before={before}
          grad={g}
          lr={ETA}
          after={after}
          houses={houses}
          name="s32"
          notes={notes}
        />
      </div>
      {tracing && (
        <GradTrace
          p={p}
          layers={NET}
          traces={base.traces}
          grad={g}
          house={gh}
          setHouse={setGh}
          sel={gsel}
          setSel={setGsel}
          name="s32-gt"
        />
      )}
      <LiveNet
        name="s32-net"
        layers={shown}
        prev={NET}
        mode="weight"
        trace={tracing && !applied ? base.traces[gh] : undefined}
        lossText={fx(done ? ev1.mse : base.mse)}
        sel={pid}
        onSel={choose}
        highlight={marks}
        height={420}
        big
        label={`The network ${done ? `after updating ${pName(p)} to ${fx(after, 4)}` : 'before the update'}: weights on the connections, biases under the neurons`}
      />
      <div className="s3-stage s3-stage-even s3-after" data-value="s32-after" data-on={done || undefined}>
        <HouseBars
          name="s32-bars"
          title="Predicted vs Actual House Prices, before and after the update"
          series={[
            {
              key: 'before',
              label: done ? 'Prediction before the update' : 'Predicted price',
              kind: done ? 'before' : 'pred',
              values: base.preds,
            },
            ...(done
              ? [
                  {
                    key: 'after',
                    label: 'Prediction after the update',
                    kind: 'pred' as const,
                    values: ev1.preds,
                  },
                ]
              : []),
            { key: 'actual', label: 'Actual price', kind: 'actual', values: ACTUAL },
          ]}
        />
        <div className="s3-aside">
          <LossBox
            a={base.mse}
            b={ev1.mse}
            changed={done}
            name="s32-box"
            idle="Apply the update: the network recalculates all three predictions and the loss."
          />
          {done && (
            <p className="p21-hint" data-value="s32-all">
              Only {pName(p)} changed here. One full gradient-descent step updates all fifteen weights and
              biases at once with the same rule: L <Change a={base.mse} b={all.mse} />
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
