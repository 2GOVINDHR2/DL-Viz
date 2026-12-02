/**
 * Stage 3, Section 1 — Updating network parameters (ADR-132).
 *
 * 1. Why do parameters need updating? Select a connection on the network and set its weight to one of a few values:
 *    the network recomputes, the three predictions and the loss change, beside the original outcome.
 * 2. How does gradient descent update parameters? The update rule for a weight and for a bias, written as an
 *    equation whose every factor can be selected (the network highlights what it refers to, the panel below gives its
 *    meaning and numbers); then the update applied, and the network's predictions and loss after it.
 *
 * Every number is the engine's (`s3-runs.ts`).
 */
import { useMemo, useState } from 'react';
import { HOUSES } from './experiment';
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
import { PredBars, UpdateEquation, UpdateExplain, type UpdKey } from './s3-ui';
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
  const better = changed && now.mse < base.mse;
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
          <PredBars
            name="s31-bars"
            preds={now.preds}
            ref={changed ? base.preds : undefined}
            refLabel="original"
            hi={house}
          />
          <div className="s3-phase" data-value="s31-loss">
            <Tex block tex={`L = \\tfrac13\\sum_{n=1}^{3}(\\hat y_n - y_n)^2`} />
            <p className="lr-math">
              L:{' '}
              {changed ? (
                <Change a={base.mse} b={now.mse} name="s31-L" />
              ) : (
                <strong data-value="s31-L">{fx(base.mse)}</strong>
              )}
            </p>
            {changed && (
              <p className="p21-hint" data-value="s31-read">
                {pName(p)} = {fx(val, 2)}: the predictions move and the loss{' '}
                {better ? 'falls — better predictions' : 'rises — worse predictions'}.
              </p>
            )}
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

export function S2Update() {
  const [pid, setPid] = useState<string>(S2_PARAMS[0]);
  const [sel, setSel] = useState<UpdKey | null>('grad');
  const [applied, setApplied] = useState(false);
  const [house, setHouse] = useState(0);
  const p = param(pid);
  const it = firstUpdate(ETA);
  const before = valueOf(p, it.before);
  const g = valueOf(p, it.grads);
  const after = valueOf(p, it.after);
  const base = useMemo(() => evaluate(NET), []);
  const houses = base.traces.map((t) => houseGrad(t, p));
  const upd = useMemo(() => withParam(NET, p, after), [p, after]);
  const ev1 = useMemo(() => evaluate(upd), [upd]);
  const all = useMemo(() => evaluate(it.after), [it]);
  const shown = applied ? ev1 : base;
  const n = texName(p);
  const choose = (id: string) => {
    setPid(id);
    setApplied(false);
    setSel('grad');
  };
  const marks = [...paramMarks(p), ...(sel === 'grad' ? ['L', 'Out-L'] : [])];
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Backpropagation (Stage 2) calculates every gradient ∂L/∂θ. Gradient descent then uses each one to
        update its weight or bias:
      </p>
      <Tex
        block
        name="s32-rules"
        tex={`w_{\\text{new}} = w_{\\text{old}} - \\eta\\,\\frac{\\partial L}{\\partial w} \\qquad\\qquad b_{\\text{new}} = b_{\\text{old}} - \\eta\\,\\frac{\\partial L}{\\partial b}`}
      />
      <div className="s3-stage s3-stage-eq">
        <div>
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
          </div>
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
          <UpdateExplain
            p={p}
            sel={sel}
            before={before}
            grad={g}
            lr={ETA}
            after={after}
            houses={houses}
            name="s32"
          />
          <Tex
            block
            name="s32-sub"
            tex={`${n}^{\\text{new}} = ${tn(before, 4)} - ${ETA}\\times ${tp(g)} = ${applied ? tn(after, 6) : '\\;?'}`}
          />
          <p className="s3-roles" data-value="s32-roles">
            <span>
              <strong>Backpropagation</strong> calculates ∂L/∂θ
            </span>
            <span aria-hidden="true">→</span>
            <span>
              <strong>gradient descent</strong> uses it to change θ
            </span>
          </p>
        </div>
        <div className="s3-aside">
          <div className="s3-row">
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              aria-pressed={!applied}
              onClick={() => setApplied(false)}
              data-control="s32-before"
            >
              Before
            </button>
            <button
              type="button"
              className="lv-btn lv-btn-primary p22-btn-sm"
              aria-pressed={applied}
              onClick={() => {
                setApplied(true);
                setSel('new');
              }}
              data-control="s32-apply"
            >
              Apply the update
            </button>
          </div>
          <LiveNet
            name="s32-net"
            layers={applied ? upd : NET}
            prev={NET}
            mode="weight"
            trace={shown.traces[house]}
            lossText={fx(shown.mse)}
            sel={pid}
            onSel={choose}
            highlight={marks}
            height={280}
            label={`The network ${applied ? `after updating ${pName(p)} to ${fx(after, 4)}` : 'before the update'}`}
          />
          <HousePicker value={house} set={setHouse} name="s32" />
          <table className="lv-table lv-small" data-value="s32-table">
            <thead>
              <tr>
                <th scope="col" />
                {HOUSES.map((h) => (
                  <th key={h.id} scope="col" className="num">
                    ŷ {h.area} m²
                  </th>
                ))}
                <th scope="col" className="num">
                  L
                </th>
              </tr>
            </thead>
            <tbody>
              <tr className={applied ? undefined : 's3-row-on'}>
                <th scope="row">before</th>
                {base.preds.map((v, i) => (
                  <td key={i} className="num">
                    {fx(v, 2)}
                  </td>
                ))}
                <td className="num">{fx(base.mse)}</td>
              </tr>
              <tr className={applied ? 's3-row-on' : undefined}>
                <th scope="row">after</th>
                {ev1.preds.map((v, i) => (
                  <td key={i} className="num" data-value={`s32-y1-${i}`}>
                    {applied ? fx(v, 2) : '?'}
                  </td>
                ))}
                <td className="num" data-value="s32-L1">
                  {applied ? fx(ev1.mse) : '?'}
                </td>
              </tr>
            </tbody>
          </table>
          {applied && (
            <p className="p21-hint" data-value="s32-all">
              The same rule updates all fifteen weights and biases at once — one gradient-descent step: L{' '}
              <Change a={base.mse} b={all.mse} />
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
