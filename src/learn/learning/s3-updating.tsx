/**
 * Stage 3, Section 1 — Updating Network Parameters (ADR-131).
 *
 * 1. Why do parameters need updating? The starting network's predictions for the three houses are off; changing one
 *    weight (predefined values) changes every prediction and the loss — some changes help, some hurt.
 * 2. How does gradient descent update parameters? w_new = w_old − η ∂L/∂w for one weight, on its loss curve, with the
 *    engine's numbers; then the same rule applied to all fifteen parameters changes the network, its predictions and
 *    its loss.
 */
import { useMemo, useState } from 'react';
import { HOUSES } from './experiment';
import { HousePicker } from './netdraw';
import { DATA, NET, evaluate, firstUpdate, param, paramCurve, valueOf } from './s3-runs';
import { Choices, fx, sx } from './s3common';
import { PredBars, StepCurve } from './s3-ui';
import { Change, LiveNet, Tex, tn, tp } from './s3viz';
import { Closing } from './Stage1';
import { withParam } from './train';

const W_OUT = param('w:G1-Out');
const ALTS = [84, 88, 89, 91, 96] as const;

/* ================================================================== slide 1 */

export function S1Why() {
  const [alt, setAlt] = useState<number | null>(null);
  const [house, setHouse] = useState(0);
  const base = useMemo(() => evaluate(NET), []);
  const layers = alt === null ? NET : withParam(NET, W_OUT, alt);
  const now = useMemo(() => (alt === null ? base : evaluate(layers)), [alt, base, layers]);
  const better = alt !== null && now.mse < base.mse;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The network’s weights and biases decide how inputs become predictions. With its starting values, its
        predictions for the three houses are off.
      </p>
      <div className="s3-stage">
        <div>
          <div className="s3-row">
            <Choices
              label="Change w G1→Out from 90 to"
              options={ALTS}
              value={alt}
              set={setAlt}
              name="s31-w"
            />
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              onClick={() => setAlt(null)}
              disabled={alt === null}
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
            sel={W_OUT.id}
            highlight={alt === null ? undefined : ['G1-Out', 'G1', 'Out', 'Out-L', 'L']}
            label={`The network ${alt === null ? 'with its starting parameters' : `with w G1→Out = ${alt}`}; ${HOUSES[house].area} m² house: prediction ${fx(now.preds[house])}; loss ${fx(now.mse)}`}
          />
          <HousePicker value={house} set={setHouse} name="s31" />
        </div>
        <div className="s3-aside">
          <PredBars
            name="s31-bars"
            preds={now.preds}
            ref={alt === null ? undefined : base.preds}
            refLabel="original"
            hi={house}
          />
          <div className="s3-phase" data-value="s31-loss">
            <Tex block tex={`L = \\tfrac13\\sum_{n=1}^{3}(\\hat y_n - y_n)^2`} />
            <p className="lr-math">
              L:{' '}
              {alt === null ? (
                <strong data-value="s31-L">{fx(base.mse)}</strong>
              ) : (
                <Change a={base.mse} b={now.mse} name="s31-L" />
              )}
            </p>
            {alt !== null && (
              <p className="p21-hint" data-value="s31-read">
                w G1→Out = {alt}: every prediction moves, and the loss{' '}
                {better ? 'falls — a better network' : 'rises — a worse network'}.
              </p>
            )}
          </div>
        </div>
      </div>
      <ul className="s3-points" data-value="s31-points">
        <li>Parameters decide the predictions.</li>
        <li>The starting parameters predict badly: L = {fx(base.mse)}.</li>
        <li>Changing a parameter changes the predictions — for better or worse.</li>
        <li>Learning means finding changes that lower L. Which way, and how far? Next slide.</li>
      </ul>
    </div>
  );
}

/* ================================================================== slide 2 */

const W_R = param('w:R-H1');
const ETA = 0.0002;

export function S2Rule() {
  const it = firstUpdate(ETA);
  const [after, setAfter] = useState(false);
  const [house, setHouse] = useState(0);
  const w0 = valueOf(W_R, it.before);
  const g = valueOf(W_R, it.grads);
  const w1 = w0 - ETA * g;
  const span = Math.abs(ETA * g) * 4;
  const curve = useMemo(
    () => paramCurve(W_R, w0 - span, w0 + span).map((p) => ({ x: p.v, L: p.L })),
    [w0, span],
  );
  const L0 = evaluate(NET).mse;
  const L1one = evaluate(withParam(NET, W_R, w1)).mse;
  const all0 = useMemo(() => evaluate(it.before), [it]);
  const all1 = useMemo(() => evaluate(it.after), [it]);
  const shown = after ? all1 : all0;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Stage 2 found every gradient. Gradient descent uses them: each parameter moves a little against its
        gradient.
      </p>
      <div className="s3-stage s3-stage-even">
        <div>
          <Tex
            block
            name="s32-rule"
            tex={`\\boxed{\\;w_{\\text{new}} = w_{\\text{old}} - \\underbrace{\\eta}_{\\text{learning rate}}\\;\\underbrace{\\frac{\\partial L}{\\partial w}}_{\\text{gradient}}\\;}`}
          />
          <dl className="s3-kv s3-kv-wide" data-value="s32-parts">
            <dt>gradient ∂L/∂w</dt>
            <dd>the direction in which L rises; the update goes the other way</dd>
            <dt>learning rate η</dt>
            <dd>a small positive number: how big the step is</dd>
            <dt>update −η ∂L/∂w</dt>
            <dd>the change to the weight, towards lower loss</dd>
          </dl>
          <StepCurve
            name="s32-curve"
            pts={curve}
            x0={w0}
            L0={L0}
            dec={3}
            tangent={g}
            xLabel="w R→H1 (other parameters held)"
            steps={[
              {
                id: 'one',
                from: w0,
                to: w1,
                Lto: L1one,
                color: 'var(--lv-weight)',
                on: true,
                label: 'the update',
              },
            ]}
          />
          <Tex
            block
            name="s32-sub"
            tex={`w_{\\text{R}\\to\\text{H1}}^{\\text{new}} = ${tn(w0, 4)} - ${ETA}\\times ${tp(g)} = ${tn(w1, 4)}`}
          />
          <p className="p21-hint">
            ∂L/∂w = {fx(g)}{' '}
            {g > 0
              ? '> 0: raising this weight raises L, so the update lowers it'
              : '< 0: raising this weight lowers L, so the update raises it'}
            . On its own, this one change takes L from {fx(L0)} to {fx(L1one)}.
          </p>
        </div>
        <div className="s3-aside">
          <div className="s3-row">
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              aria-pressed={!after}
              onClick={() => setAfter(false)}
              data-control="s32-before"
            >
              Before the update
            </button>
            <button
              type="button"
              className="lv-btn lv-btn-primary p22-btn-sm"
              aria-pressed={after}
              onClick={() => setAfter(true)}
              data-control="s32-after"
            >
              Apply the update to all 15 parameters
            </button>
          </div>
          <LiveNet
            name="s32-net"
            layers={(after ? it.after : it.before) as typeof NET}
            prev={it.before as typeof NET}
            mode={after ? 'change' : 'weight'}
            trace={shown.traces[house]}
            lossText={fx(shown.mse)}
            sel={W_R.id}
            label={`The network ${after ? 'after one update of all fifteen parameters (connections labelled with their change)' : 'before the update'}`}
            height={260}
          />
          <HousePicker value={house} set={setHouse} name="s32" />
          <p className="s3-chain-line" data-value="s32-chain">
            parameters change → the network computes differently → predictions change → loss changes
          </p>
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
              <tr>
                <th scope="row">before</th>
                {all0.preds.map((v, i) => (
                  <td key={i} className="num">
                    {fx(v, 2)}
                  </td>
                ))}
                <td className="num">{fx(all0.mse)}</td>
              </tr>
              <tr className={after ? 's3-row-on' : undefined}>
                <th scope="row">after</th>
                {all1.preds.map((v, i) => (
                  <td key={i} className="num">
                    {fx(v, 2)}
                  </td>
                ))}
                <td className="num" data-value="s32-L1">
                  {fx(all1.mse)}
                </td>
              </tr>
              <tr>
                <th scope="row">target</th>
                {DATA.ys.map((v, i) => (
                  <td key={i} className="num">
                    {v}
                  </td>
                ))}
                <td />
              </tr>
            </tbody>
          </table>
          <p className="p21-hint">
            The same rule moves every weight and bias at once, each by its own −η ∂L/∂θ (η = {ETA}): L{' '}
            {fx(all0.mse)} → {fx(all1.mse)} ({sx(all1.mse - all0.mse)}).
          </p>
        </div>
      </div>
      <Closing>
        The gradient gives the direction; the learning rate gives the size. Section 2 asks how large η should
        be.
      </Closing>
    </div>
  );
}
