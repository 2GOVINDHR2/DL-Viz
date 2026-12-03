/**
 * Stage 3, slide 3 (ADR-134): the PREVIOUS version of slide 2, "How does gradient descent update parameters?"
 * (ADR-132), kept beside the refined slide 2 (ADR-133) for comparison. It is the earlier component unchanged except
 * for its names (`s32p-…`, so they never collide with slide 2's on the page) and a note saying what it is.
 *
 * Every number is the engine's (`s3-runs.ts`).
 */
import { useMemo, useState } from 'react';
import { HOUSES } from './experiment';
import { HousePicker } from './netdraw';
import { ETA, NET, evaluate, firstUpdate, houseGrad, pName, param, valueOf, withParam } from './s3-runs';
import { fx, paramMarks } from './s3common';
import { UpdateEquation, UpdateExplain, type UpdKey } from './s3-ui';
import { Change, LiveNet, Tex, tn, tp, texName } from './s3viz';

const S2_PARAMS = ['w:A-H1', 'b:H1'] as const;

export function S2UpdatePrev() {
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
      <p className="lv-callout" data-value="s32p-note">
        <strong>Previous version, for comparison.</strong> This is how the previous passage looked before its
        refinement: the same update, the same engine values, with a house selector and a before/after table in
        place of the introduction, the larger network and the automatic before/after chart.
      </p>
      <p className="p21-lede">
        Backpropagation (Stage 2) calculates every gradient ∂L/∂θ. Gradient descent then uses each one to
        update its weight or bias:
      </p>
      <Tex
        block
        name="s32p-rules"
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
                data-control={`s32p-p:${id}`}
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
            name="s32p"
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
            name="s32p"
          />
          <Tex
            block
            name="s32p-sub"
            tex={`${n}^{\\text{new}} = ${tn(before, 4)} - ${ETA}\\times ${tp(g)} = ${applied ? tn(after, 6) : '\\;?'}`}
          />
          <p className="s3-roles" data-value="s32p-roles">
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
              data-control="s32p-before"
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
              data-control="s32p-apply"
            >
              Apply the update
            </button>
          </div>
          <LiveNet
            name="s32p-net"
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
          <HousePicker value={house} set={setHouse} name="s32p" />
          <table className="lv-table lv-small" data-value="s32p-table">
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
                  <td key={i} className="num" data-value={`s32p-y1-${i}`}>
                    {applied ? fx(v, 2) : '?'}
                  </td>
                ))}
                <td className="num" data-value="s32p-L1">
                  {applied ? fx(ev1.mse) : '?'}
                </td>
              </tr>
            </tbody>
          </table>
          {applied && (
            <p className="p21-hint" data-value="s32p-all">
              The same rule updates all fifteen weights and biases at once — one gradient-descent step: L{' '}
              <Change a={base.mse} b={all.mse} />
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
