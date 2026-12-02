/**
 * Stage 2, Section 1 — Gradients on a single neuron (ADR-123). Three slides on Stage 1's neuron, ŷ = w · area + b:
 *
 * - Slide 1, Nudging one parameter: repeated, cumulative nudges of w or b, with a before/after comparison that
 *   updates after every nudge.
 * - Slide 2A, From parameter changes to rate of change: Δ, ΔMSE, Δw, ΔMSE/Δw, then ∂MSE/∂w and how the engine's
 *   backward pass gives it (the mean of the three houses' gradients).
 * - Slide 2B, Understanding the gradient visually: the MSE against w (bias held fixed), the current point, and the
 *   tangent whose slope is the engine's gradient.
 *
 * All three share one trial copy of the parameters (`nudge.ts`); the network's own parameters are only read, as the
 * "original" values. Every prediction, loss and gradient comes from the engine (`runNetwork`, `neuronDataset`,
 * `neuronGradients`, `lossCurve`).
 */
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { HOUSES, runNetwork, useParams, type Params } from './experiment';
import { f3, lakh } from './format';
import { lossCurve, neuronDataset, neuronGradients, signOf, zeroGradientW, type Sign } from './gradients';
import { Guide } from './guide';
import { Frac, MathLine } from './math';
import { Nudger } from './Nudger';
import { STEPS, showParam, trial, useTrial, type PName } from './nudge';
import { Closing } from './Stage1';

/** Three decimals always (gradients like −146.667 keep their precision). */
const g3 = (v: number) => (v.toFixed(3) === '-0.000' ? '0.000' : v.toFixed(3)).replace('-', '−');
const n4 = (v: number) => (v.toFixed(4) === '-0.0000' ? '0.0000' : v.toFixed(4)).replace('-', '−');
const signed = (v: number, f: (x: number) => string) => (v > 0 ? `+${f(v)}` : f(v));
const PNAME: Record<PName, string> = { w: 'Weight w', b: 'Bias b' };

/* ================================================================== the parameter controls (Slides 1, 2A, 2B) */

export type ControlEvent = 'select' | 'nudge' | 'reset';

/** Choose w or b, nudge it (repeatedly, by a chosen step), reset it or reset both. */
export function ParamControls({
  name,
  only,
  onEvent,
}: {
  name: string;
  /** Show only this parameter (Slide 2A varies w alone). */
  only?: PName;
  onEvent?: (e: ControlEvent) => void;
}) {
  const base = useParams();
  const t = useTrial();
  const k: PName = only ?? t.param;
  const other: PName = k === 'w' ? 'b' : 'w';
  const anyChanged = t.p.w !== base.w || t.p.b !== base.b;
  return (
    <div className="lr-params" data-no-swipe>
      {!only && (
        <div className="lv-row lr-param-pick" role="group" aria-label="Parameter to change">
          {(['w', 'b'] as PName[]).map((p) => (
            <button
              key={p}
              type="button"
              className="lv-btn"
              aria-pressed={t.param === p}
              onClick={() => {
                trial.select(p);
                onEvent?.('select');
              }}
              data-control={`${name}-param:${p}`}
            >
              {PNAME[p]}
            </button>
          ))}
        </div>
      )}
      <Nudger
        name={`${name}-${k}`}
        label={
          <>
            Changing <strong>{PNAME[k]}</strong>
          </>
        }
        original={base[k]}
        current={t.p[k]}
        steps={STEPS[k]}
        step={t.step[k]}
        setStep={(s) => trial.setStep(k, s)}
        onNudge={(d) => {
          if (only) trial.select(only);
          trial.nudge(d);
          onEvent?.('nudge');
        }}
        onReset={() => {
          trial.reset(k);
          onEvent?.('reset');
        }}
        format={(v) => showParam(k, v)}
      />
      <p className="lr-held" data-value={`${name}-held`}>
        Held fixed: {other} = {showParam(other, t.p[other])}
        {t.p[other] !== base[other] ? ` (original ${showParam(other, base[other])})` : ''}
      </p>
      {!only && (
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            trial.resetAll();
            onEvent?.('reset');
          }}
          disabled={!anyChanged}
          data-control={`${name}-reset-all`}
        >
          ↺ Reset all (w = {showParam('w', base.w)}, b = {showParam('b', base.b)})
        </button>
      )}
    </div>
  );
}

/** A value that briefly highlights whenever it changes (a restrained cue, not an animation of the number). */
function Live({ v, children, changed }: { v: string; children?: ReactNode; changed?: boolean }) {
  return (
    <span key={v} className={`lr-live${changed ? ' lr-live-changed' : ''}`}>
      {children ?? v}
    </span>
  );
}

/** What the last state of the trial did, in words, from the actual predictions and errors. */
function explainChange(base: Params, now: Params, before: number[], after: number[]): string {
  const moved = (['w', 'b'] as PName[]).filter((k) => now[k] !== base[k]);
  if (!moved.length) return 'Nudge a parameter to see what it does to the predictions and the loss.';
  const what = moved
    .map((k) => `${k} from ${showParam(k, base[k])} to ${showParam(k, now[k])}`)
    .join(' and ');
  const d = after.map((a, i) => a - before[i]);
  const dir = d.every((x) => x > 1e-12)
    ? 'raised every prediction'
    : d.every((x) => x < -1e-12)
      ? 'lowered every prediction'
      : 'moved the predictions in different directions';
  const closer: string[] = [];
  const farther: string[] = [];
  HOUSES.forEach((h, i) => {
    const e0 = Math.abs(h.actual - before[i]);
    const e1 = Math.abs(h.actual - after[i]);
    if (e1 < e0 - 1e-12) closer.push(`${h.area} m²`);
    else if (e1 > e0 + 1e-12) farther.push(`${h.area} m²`);
  });
  const list = (xs: string[]) =>
    xs.length > 1 ? `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}` : xs[0];
  const parts = [
    closer.length
      ? `the ${list(closer)} house${closer.length > 1 ? 's' : ''} moved closer to the actual price`
      : '',
    farther.length ? `the ${list(farther)} house${farther.length > 1 ? 's' : ''} moved farther away` : '',
  ].filter(Boolean);
  return `Changing ${what} ${dir}${moved.length === 1 && moved[0] === 'w' ? ' (each by the change × the area)' : moved.length === 1 ? ' by the same amount' : ''}: ${parts.join('; ')}.`;
}

function verdict(d: number) {
  if (Math.abs(d) < 5e-7) return { cls: 'lr-same', mark: '=', text: 'No change in the loss' };
  return d < 0
    ? { cls: 'lr-down', mark: '▼', text: 'Loss decreased' }
    : { cls: 'lr-up', mark: '▲', text: 'Loss increased' };
}

/* ================================================================== Slide 1 */

export function S1Nudge() {
  const base = useParams();
  const t = useTrial();
  const before = useMemo(() => runNetwork(base), [base]);
  const after = useMemo(() => runNetwork(t.p), [t.p]);
  const [flags, setFlags] = useState({ chose: false, nudged: false, again: false, restored: false });
  const d = after.mse - before.mse;
  const v = verdict(d);
  const onEvent = (e: ControlEvent) => {
    const now = trial.get();
    setFlags((f) => ({
      chose: f.chose || e === 'select' || e === 'nudge',
      nudged: f.nudged || e === 'nudge',
      again: f.again || (e === 'nudge' && Math.abs(now.count[now.param]) >= 2),
      restored: f.restored || (e === 'reset' && f.nudged),
    }));
  };
  const changedParam = (k: PName) => t.p[k] !== base[k];
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Stage 1’s network predicts a price as <span className="lr-math-inline">ŷ = w × area + b</span>. Change
        one of its parameters a little and watch what happens to the predictions and to the loss.
      </p>
      <div className="p21-two lr-s1">
        <div className="p21-side">
          <Guide
            name="s1"
            steps={[
              { text: 'Choose a parameter: the weight w or the bias b.', done: flags.chose },
              {
                text: 'Nudge it once. Watch which predictions change, and whether the loss goes up or down.',
                done: flags.nudged,
              },
              { text: 'Nudge it again in the same direction: the changes add up.', done: flags.again },
              { text: 'Restore it with Reset (or Reset all).', done: flags.restored },
            ]}
          />
          <ParamControls name="s1" onEvent={onEvent} />
          <p className="p21-hint">
            Only a copy of the parameters changes here. The network itself keeps w = {showParam('w', base.w)},
            b = {showParam('b', base.b)}.
          </p>
        </div>
        <div className="lr-result" data-value="s1-result" aria-live="polite">
          <div className="lr-ba-params">
            <div>
              <span className="lr-ba-tag">Before</span>w = {showParam('w', base.w)}, b ={' '}
              {showParam('b', base.b)}
            </div>
            <div data-value="s1-after-params">
              <span className="lr-ba-tag lr-ba-tag-after">After</span>
              <span className={changedParam('w') ? 'lr-hl' : ''}>w = {showParam('w', t.p.w)}</span>,{' '}
              <span className={changedParam('b') ? 'lr-hl' : ''}>b = {showParam('b', t.p.b)}</span>
            </div>
          </div>
          <div className={`lr-mse-card ${v.cls}`} data-value="s1-mse-card">
            <p className="lr-mse-title">Loss (MSE, lakh²)</p>
            <p className="lr-mse-flow">
              <span className="lr-mse-old" data-value="s1-mse-before">
                {f3(before.mse)}
              </span>
              <span className="lr-mse-arrow" aria-hidden="true">
                →
              </span>
              <span className="lr-mse-new" data-value="s1-mse-after">
                <Live v={f3(after.mse)} />
              </span>
            </p>
            <p className="lr-mse-delta">
              <span className="lr-verdict" data-value="s1-verdict">
                <span aria-hidden="true">{v.mark}</span> {v.text}
              </span>
              <span data-value="s1-mse-change">
                change {signed(d, f3)} (by {f3(Math.abs(d))})
              </span>
            </p>
          </div>
          <table className="p21-table lr-houses lr-pred-table" data-value="s1-table">
            <thead>
              <tr>
                <th scope="col">House</th>
                <th scope="col">Actual</th>
                <th scope="col">Before</th>
                <th scope="col">After</th>
                <th scope="col">Change</th>
              </tr>
            </thead>
            <tbody>
              {HOUSES.map((h, i) => {
                const dd = after.predictions[i] - before.predictions[i];
                const ch = Math.abs(dd) > 1e-12;
                return (
                  <tr key={h.id} className={ch ? 'lr-row-changed' : ''} data-changed={ch}>
                    <th scope="row">{h.area} m²</th>
                    <td>{lakh(h.actual)}</td>
                    <td data-value={`s1-before-${i}`}>{lakh(before.predictions[i])}</td>
                    <td data-value={`s1-pred-${i}`}>
                      <Live v={lakh(after.predictions[i])} changed={ch} />
                    </td>
                    <td data-value={`s1-change-${i}`}>{ch ? signed(dd, lakh) : '—'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="p21-note" data-value="s1-explain">
            {explainChange(base, t.p, before.predictions, after.predictions)}{' '}
            {Math.abs(d) >= 5e-7 &&
              `Overall the squared errors ${d < 0 ? 'fell' : 'rose'}, so the loss ${d < 0 ? 'decreased' : 'increased'} by ${f3(Math.abs(d))}.`}
          </p>
          {flags.again && (
            <Closing>
              Each parameter affects the loss in its own way: a change can bring it down or push it up, and by
              different amounts. How sensitive is the loss to each parameter? The next slide measures it.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== Slide 2A */

const STAGES_2A = ['Change the weight', 'Observe the loss change', 'Rate of change', 'The gradient'];

export function S2Rate() {
  const base = useParams();
  const t = useTrial();
  const [stage, setStage] = useState(0);
  const col = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (stage > 0)
      col.current
        ?.querySelector(`[data-value="s2a-step-${stage + 1}"]`)
        ?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [stage]);
  const b = t.p.b;
  const wOld = base.w;
  const wNew = t.p.w;
  const dw = Math.round((wNew - wOld) * 1e9) / 1e9;
  const old = useMemo(() => runNetwork({ w: wOld, b }), [wOld, b]);
  const now = useMemo(() => runNetwork({ w: wNew, b }), [wNew, b]);
  const dM = now.mse - old.mse;
  const exact = useMemo(() => neuronDataset({ w: wOld, b }), [wOld, b]);
  const ok = dw !== 0;
  const rate = ok ? dM / dw : NaN;
  const fw = (v: number) => showParam('w', v);
  const next = (label: string) => (
    <button
      type="button"
      className="lv-btn lv-btn-primary p22-btn-sm"
      onClick={() => setStage(stage + 1)}
      disabled={!ok}
      data-control="s2a-next"
    >
      {label} →
    </button>
  );
  const card = (k: number, body: ReactNode, summary: ReactNode) =>
    stage >= k && (
      <section
        className={`lr-step-card${stage === k ? ' lr-step-card-now' : ''}`}
        data-value={`s2a-step-${k + 1}`}
        aria-label={`Step ${k + 1}: ${STAGES_2A[k]}`}
      >
        <p className="lr-step-kicker">
          Step {k + 1} · {STAGES_2A[k]}
        </p>
        {stage === k || k === 3 ? body : <div className="lr-step-summary">{summary}</div>}
      </section>
    );
  return (
    <div className="p21-body">
      <div className="p21-two lr-s2a">
        <div className="p21-side">
          <p className="p21-lede">
            Slide 1 showed that the loss responds to a parameter. Now we measure <em>how strongly</em>, with
            the weight w as the example (the bias stays fixed at b = {showParam('b', b)}).
          </p>
          <Guide
            name="s2a"
            steps={[
              {
                text: 'Change the weight a little (or use the example: one nudge of +0.001).',
                done: ok && stage >= 1,
              },
              { text: 'See how much the loss changed: ΔMSE.', done: stage >= 2 },
              { text: 'Divide by how much the weight changed: ΔMSE / Δw.', done: stage >= 3 },
              { text: 'Compare with the exact gradient ∂MSE/∂w from the backward pass.', done: stage >= 3 },
            ]}
          />
          <ParamControls name="s2a" only="w" />
          <button
            type="button"
            className="lv-btn p22-btn-sm"
            onClick={() => trial.example()}
            data-control="s2a-example"
            disabled={wNew === Math.round((wOld + 0.001) * 1e9) / 1e9 && b === base.b}
          >
            Use the example: w = {fw(wOld + 0.001)}, b = {showParam('b', base.b)}
          </button>
        </div>
        <div className="lr-steps-col" aria-live="polite" ref={col}>
          {card(
            0,
            <>
              <MathLine value="s2a-w">
                w<sub>old</sub> = {fw(wOld)} <span className="lr-math-arrow">→</span> w<sub>new</sub> ={' '}
                <span className="lr-key-w">{fw(wNew)}</span>
              </MathLine>
              <p>
                We want to know how changing the weight affects the network’s loss. By making a small change
                and observing the result, we can begin to measure how sensitive the loss is to the weight.
              </p>
              {ok ? next('Observe the loss') : <p className="p21-hint">Nudge w first (left).</p>}
            </>,
            <MathLine>
              w: {fw(wOld)} → <span className="lr-key-w">{fw(wNew)}</span>
            </MathLine>,
          )}
          {card(
            1,
            <>
              <MathLine>
                MSE<sub>old</sub> = {n4(old.mse)} · MSE<sub>new</sub> = {n4(now.mse)}
              </MathLine>
              <p>
                The symbol <strong>Δ</strong> (delta) means <em>change in</em> a quantity, so ΔMSE is the
                change in the mean squared error:
              </p>
              <MathLine value="s2a-dmse" tone="key">
                ΔMSE = MSE<sub>new</sub> − MSE<sub>old</sub> = {n4(now.mse)} − {n4(old.mse)} ={' '}
                <span className="lr-key-l">{n4(dM)}</span>
              </MathLine>
              <p data-value="s2a-dmse-meaning">
                {dM < 0
                  ? `Negative: the loss decreased, by ${n4(-dM)}.`
                  : dM > 0
                    ? `Positive: the loss increased, by ${n4(dM)}.`
                    : 'Zero: the loss did not change.'}
              </p>
              {next('Calculate the rate')}
            </>,
            <MathLine>
              ΔMSE = <span className="lr-key-l">{n4(dM)}</span>
            </MathLine>,
          )}
          {card(
            2,
            <>
              <MathLine value="s2a-dw">
                Δw = w<sub>new</sub> − w<sub>old</sub> = {fw(wNew)} − {fw(wOld)} ={' '}
                <span className="lr-key-w">{fw(dw)}</span>
              </MathLine>
              <p>
                We now know two things: how much the weight changed, and how much the loss changed as a
                result. Dividing one by the other gives the loss change <em>per unit of weight</em>:
              </p>
              <MathLine value="s2a-rate" tone="key">
                <Frac num="ΔMSE" den="Δw" label="delta MSE over delta w" /> ={' '}
                <Frac
                  num={<span className="lr-key-l">{n4(dM)}</span>}
                  den={<span className="lr-key-w">{fw(dw)}</span>}
                />{' '}
                = <strong>{ok ? rate.toFixed(1).replace('-', '−') : '—'}</strong>
              </MathLine>
              <p data-value="s2a-rate-meaning">
                Over this small interval, the estimated rate of change is{' '}
                {ok ? rate.toFixed(1).replace('-', '−') : '—'} lakh² per unit of weight.{' '}
                {rate < 0
                  ? 'The negative sign means the loss decreased as the weight increased.'
                  : rate > 0
                    ? 'The positive sign means the loss increased as the weight increased.'
                    : ''}{' '}
                It is an <strong>estimate over a finite interval</strong>, not yet the exact gradient.
              </p>
              {next('The exact gradient')}
            </>,
            <MathLine>
              <Frac num="ΔMSE" den="Δw" /> = <span className="lr-key-l">{n4(dM)}</span> /{' '}
              <span className="lr-key-w">{fw(dw)}</span> ={' '}
              <strong data-value="s2a-rate-summary">{ok ? rate.toFixed(1).replace('-', '−') : '—'}</strong>
            </MathLine>,
          )}
          {card(
            3,
            <div className="lr-grad-grid">
              <div>
                <MathLine tone="key">
                  <Frac num="∂MSE" den="∂w" label="partial derivative of MSE with respect to w" />
                </MathLine>
                <ul className="lr-notation">
                  <li>
                    <strong>MSE</strong>: the loss being measured.
                  </li>
                  <li>
                    <strong>w</strong>: the parameter being examined.
                  </li>
                  <li>
                    <strong>∂</strong>: a <em>partial</em> derivative: how MSE changes with w while the other
                    parameter (b) is held fixed.
                  </li>
                  <li>
                    Together: the <strong>instantaneous</strong> rate of change of MSE with respect to w, at w
                    = {fw(wOld)}.
                  </li>
                </ul>
                <p className="p21-hint">
                  ΔMSE/Δw is the average rate over an interval. ∂MSE/∂w is the rate at one point.
                </p>
              </div>
              <div>
                <p>
                  The engine runs each house forward, then its <strong>backward pass</strong> gives that
                  house’s gradient: ∂ℓ/∂w = 2(ŷ − y) × area.
                </p>
                <table className="p21-table lr-houses lr-contrib" data-value="s2a-contrib">
                  <thead>
                    <tr>
                      <th scope="col">House</th>
                      <th scope="col">ŷ</th>
                      <th scope="col">y</th>
                      <th scope="col">2(ŷ − y)</th>
                      <th scope="col">× area</th>
                      <th scope="col">∂ℓ/∂w</th>
                    </tr>
                  </thead>
                  <tbody>
                    {exact.rows.map((r, i) => (
                      <tr key={r.house.id}>
                        <th scope="row">{i + 1}</th>
                        <td>{lakh(r.trace.yhat)}</td>
                        <td>{r.house.actual}</td>
                        <td>{lakh(r.trace.dyhat)}</td>
                        <td>{r.house.area}</td>
                        <td data-value={`s2a-dl-${i}`}>{g3(r.dw)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <MathLine value="s2a-mean" tone="key">
                  <Frac num="∂MSE" den="∂w" /> ={' '}
                  <Frac
                    num={
                      <>
                        ∂ℓ<sub>1</sub>/∂w + ∂ℓ<sub>2</sub>/∂w + ∂ℓ<sub>3</sub>/∂w
                      </>
                    }
                    den="3"
                  />{' '}
                  = <Frac num={exact.rows.map((r) => `(${g3(r.dw)})`).join(' + ')} den="3" /> ={' '}
                  <strong className="lr-key-g" data-value="s2a-grad">
                    {g3(exact.dw)}
                  </strong>
                </MathLine>
              </div>
              <div className="lr-grad-why">
                <p data-value="s2a-compare">
                  <strong>Estimate vs gradient.</strong> {ok ? rate.toFixed(1).replace('-', '−') : '—'}{' '}
                  averages the slope from {fw(wOld)} to {fw(wNew)}; {g3(exact.dw)} is the slope at {fw(wOld)}{' '}
                  itself. The slope changes along the loss curve, so they differ.
                </p>
                <p data-value="s2a-sign">
                  <strong>Sign and size.</strong>{' '}
                  {exact.dw < 0
                    ? 'Negative: increasing w slightly would locally decrease the loss.'
                    : exact.dw > 0
                      ? 'Positive: increasing w slightly would locally increase the loss.'
                      : 'Zero: a slight change in w leaves the loss unchanged.'}{' '}
                  The size, {g3(Math.abs(exact.dw))}, says how sensitive the loss is to w.
                </p>
                <p data-value="s2a-bias">
                  <strong>The bias too.</strong> The same idea for b, holding w fixed:{' '}
                  <span className="lr-math-inline">
                    ∂MSE/∂b = ({exact.rows.map((r) => g3(r.db)).join(' + ')}) / 3 ={' '}
                    <strong data-value="s2a-grad-b">{g3(exact.db)}</strong>
                  </span>
                </p>
              </div>
            </div>,
            null,
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== Slide 2B */

const SIGN_TEXT: Record<Sign, string> = {
  negative:
    'Negative gradient: the tangent slopes downward from left to right. Increasing the weight locally decreases the loss.',
  zero: 'Gradient about zero: the tangent is flat. Here the instantaneous rate of change is (close to) zero. A zero gradient is not always a minimum in general, but for this neuron the loss curve is a single bowl (a convex quadratic), so the flat point is its minimum.',
  positive:
    'Positive gradient: the tangent slopes upward from left to right. Increasing the weight locally increases the loss; decreasing it would locally reduce the loss.',
};

/** The plotted weight range: around the curve's minimum, widened to keep the current weight in view. */
function domain(wStar: number, w: number): [number, number] {
  const half = 0.008;
  return [Math.min(wStar - half, w - 0.002), Math.max(wStar + half, w + 0.002)];
}

export function LossGraph({ w, b, highlight }: { w: number; b: number; highlight: boolean }) {
  const wStar = useMemo(() => zeroGradientW(b), [b]);
  const [lo, hi] = domain(wStar, w);
  const curve = useMemo(() => lossCurve(b, lo, hi), [b, lo, hi]);
  const mse = runNetwork({ w, b }).mse;
  const g = neuronGradients({ w, b }).dw;
  const W = 760;
  const H = 430;
  const m = { l: 74, r: 24, t: 20, b: 58 };
  const ys = curve.map((c) => c.mse);
  const yLo = Math.min(...ys);
  const yHi = Math.max(...ys);
  const pad = (yHi - yLo) * 0.08 || 1;
  const [y0, y1] = [yLo - pad, yHi + pad];
  const X = (v: number) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
  const Y = (v: number) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const path = curve.map((c, i) => `${i ? 'L' : 'M'}${X(c.w).toFixed(1)} ${Y(c.mse).toFixed(1)}`).join(' ');
  const half = (hi - lo) * 0.2;
  const t1 = { w: w - half, m: mse - g * half };
  const t2 = { w: w + half, m: mse + g * half };
  const xt = Array.from({ length: 5 }, (_, k) => lo + ((hi - lo) * k) / 4);
  const yt = Array.from({ length: 5 }, (_, k) => y0 + ((y1 - y0) * k) / 4);
  const sign = signOf(g);
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className={`lr-lossgraph${highlight ? ' lr-lossgraph-hl' : ''}`}
      role="img"
      aria-label={`MSE against the weight w, with b held at ${showParam('b', b)}. Current point w = ${showParam('w', w)}, MSE = ${f3(mse)}; tangent slope ${g3(g)}.`}
      data-figure="loss-graph"
      data-w={w}
      data-b={b}
      data-mse={mse}
      data-grad={g}
      data-sign={sign}
      data-lo={lo}
      data-hi={hi}
    >
      <defs>
        <clipPath id="lr-plot-clip">
          <rect x={m.l} y={m.t} width={W - m.l - m.r} height={H - m.t - m.b} />
        </clipPath>
      </defs>
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.l} x2={W - m.r} y1={Y(v)} y2={Y(v)} className="lr-grid" />
          <text x={m.l - 8} y={Y(v) + 4} textAnchor="end" className="lr-tick">
            {v.toFixed(2)}
          </text>
        </g>
      ))}
      {xt.map((v) => (
        <text key={`x${v}`} x={X(v)} y={H - m.b + 20} textAnchor="middle" className="lr-tick">
          {v.toFixed(3)}
        </text>
      ))}
      <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} className="lr-axis" />
      <line x1={m.l} x2={m.l} y1={m.t} y2={H - m.b} className="lr-axis" />
      <text x={(m.l + W - m.r) / 2} y={H - 10} textAnchor="middle" className="lr-axis-title">
        weight w (b held at {showParam('b', b)})
      </text>
      <text
        x={18}
        y={(m.t + H - m.b) / 2}
        textAnchor="middle"
        className="lr-axis-title"
        transform={`rotate(-90 18 ${(m.t + H - m.b) / 2})`}
      >
        MSE (lakh²)
      </text>
      <g clipPath="url(#lr-plot-clip)">
        <path d={path} className="lr-curve-line" data-value="loss-curve" />
        <line
          x1={X(t1.w)}
          y1={Y(t1.m)}
          x2={X(t2.w)}
          y2={Y(t2.m)}
          className={`lr-tangent lr-tangent-${sign}`}
          data-value="tangent"
          data-w1={t1.w}
          data-m1={t1.m}
          data-w2={t2.w}
          data-m2={t2.m}
        />
      </g>
      <line x1={X(w)} x2={X(w)} y1={Y(mse)} y2={H - m.b} className="lr-guide" />
      <circle cx={X(w)} cy={Y(mse)} r={8} className="lr-point" data-value="point" />
      <text
        x={X(w) + (X(w) > W * 0.65 ? -12 : 12)}
        y={Y(mse) - 14}
        textAnchor={X(w) > W * 0.65 ? 'end' : 'start'}
        className="lr-point-label"
      >
        w = {showParam('w', w)}, MSE = {f3(mse)}
      </text>
    </svg>
  );
}

export function S2Graph() {
  const t = useTrial();
  const g = useMemo(() => neuronGradients(t.p).dw, [t.p]);
  const wStar = useMemo(() => zeroGradientW(t.p.b), [t.p.b]);
  const sign = signOf(g);
  const [hl, setHl] = useState(false);
  const [focus, setFocus] = useState(false);
  const [seen, setSeen] = useState<{ select: boolean; zero: boolean; positive: boolean; negative: boolean }>({
    select: false,
    zero: false,
    positive: false,
    negative: false,
  });
  useEffect(() => {
    setSeen((s) => ({
      ...s,
      [sign]: true,
      // Positive counts once the flat point has been reached on the way.
      positive: s.positive || (sign === 'positive' && s.zero),
    }));
  }, [sign]);
  const fg = (v: number) => (sign === 'zero' ? `≈ 0 (${g3(v)})` : g3(v));
  return (
    <div className="p21-body">
      <div className="lr-s2b">
        <div className="p21-side">
          <p className="p21-lede">
            The gradient has a picture: it is the <strong>slope of the loss curve</strong> at the current
            weight.
          </p>
          <Guide
            name="s2b"
            steps={[
              {
                text: 'Select ∂MSE/∂w (under the graph) to highlight its tangent. At w = 0.400 it slopes downward: a negative gradient.',
                done: seen.select,
              },
              {
                text: 'Nudge w up (step 0.001) until the tangent is flat: a gradient of about zero.',
                done: seen.zero,
              },
              {
                text: 'Keep going until the tangent slopes upward: a positive gradient.',
                done: seen.positive,
              },
            ]}
          />
          <ParamControls name="s2b" />
          <p className="p21-hint" data-value="s2b-varying">
            {t.param === 'w'
              ? `Varying w; b is held at ${showParam('b', t.p.b)}, so the curve stays put and the point moves along it.`
              : `Varying b; the curve of MSE against w is redrawn for b = ${showParam('b', t.p.b)}, and w stays at ${showParam('w', t.p.w)}.`}
          </p>
        </div>
        <div className="lr-graph-col">
          <LossGraph w={t.p.w} b={t.p.b} highlight={hl || focus} />
          <div className="lr-graph-read">
            <button
              type="button"
              className="lr-deriv-btn"
              aria-pressed={hl}
              onClick={() => {
                setHl(!hl);
                setSeen((s) => ({ ...s, select: true }));
              }}
              onFocus={() => setFocus(true)}
              onBlur={() => setFocus(false)}
              onMouseEnter={() => setFocus(true)}
              onMouseLeave={() => setFocus(false)}
              data-control="s2b-deriv"
            >
              <Frac num="∂MSE" den="∂w" /> = <strong data-value="s2b-grad">{fg(g)}</strong>
              <span className="lr-deriv-note">slope of the tangent</span>
            </button>
            <dl className="lr-graph-facts">
              <div>
                <dt>w</dt>
                <dd data-value="s2b-w">{showParam('w', t.p.w)}</dd>
              </div>
              <div>
                <dt>MSE</dt>
                <dd data-value="s2b-mse">{f3(runNetwork(t.p).mse)}</dd>
              </div>
              <div>
                <dt>Signs seen</dt>
                <dd className="lr-signs">
                  {(['negative', 'zero', 'positive'] as Sign[]).map((s) => (
                    <span key={s} className={`lr-sign${seen[s] ? ' lr-sign-seen' : ''}`} data-sign-seen={s}>
                      {seen[s] ? '✓ ' : ''}
                      {s}
                    </span>
                  ))}
                </dd>
              </div>
            </dl>
          </div>
          <p className={`lr-sign-text lr-sign-${sign}`} data-value="s2b-sign" aria-live="polite">
            {SIGN_TEXT[sign]}
          </p>
          {seen.zero && (
            <p className="p21-hint" data-value="s2b-minimum">
              Searching where the engine’s gradient changes sign puts the exact zero at w ≈ {wStar.toFixed(5)}{' '}
              (with b = {showParam('b', t.p.b)}).
            </p>
          )}
          {seen.zero && seen.positive && (
            <Closing
              transition={
                <>
                  For one neuron, w reaches the loss in one step. In a network, a weight’s effect passes
                  through other values first: a chain of effects. That is the next section.
                </>
              }
            >
              The gradient is the slope of the loss curve at the current parameter value: its sign says which
              way the loss tilts, its size how steeply. ΔMSE/Δw from Slide 2A approximates this slope over an
              interval.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}
