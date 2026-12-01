/**
 * Learning phase · How Neural Networks Learn · Stage 1: Loss and Prediction Error (ADR-120). Five slides in the
 * shared passage shell, under a stage bar that shows where Stage 1 sits in the experiment.
 *
 * Every slide uses the experiment's network and houses (`experiment.ts`): the network's own predictions come from
 * the engine, read from the shared parameter state; the predictions the learner tries are scored with `loss.ts`.
 */
import { useMemo, useState, type ReactNode } from 'react';
import { ValueSlider } from '../components/ui';
import { PassagePage, type Passage } from '../passages/PassagePage';
import '../page22/page22.css';
import { LayeredNet } from '../page22/viz';
import { href, LEARNING_STAGE1_PASSAGES } from '../router';
import { HOUSES, STAGES, runNetwork, useParams } from './experiment';
import { lakh, signed, sq } from './format';
import { absoluteError, mse, signedError, squaredError, sumSquared } from './loss';
import { LossCurve, PriceLine, SquaredBars } from './viz';
import './learning.css';

const H1 = HOUSES[0];
const LO = 20;
const HI = 70;

/** The network's predictions for the houses, from the engine, with the shared parameters. */
function useNetwork() {
  const p = useParams();
  return useMemo(() => ({ params: p, run: runNetwork(p) }), [p]);
}

function Closing({ children, transition }: { children: ReactNode; transition?: ReactNode }) {
  return (
    <div className="p22-closing" data-value="closing">
      <p className="p21-takeaway">{children}</p>
      {transition && <p className="p22-transition">{transition}</p>}
    </div>
  );
}

function Formula({ children, label }: { children: ReactNode; label: string }) {
  return (
    <p className="lr-formula" aria-label={label} data-value="formula">
      {children}
    </p>
  );
}

/** The prediction slider for one house, with a way back to the network's own prediction. */
function PredictionControl({
  value,
  set,
  network,
  control,
  label = 'Predicted price (₹ lakh)',
  min = LO,
  max = HI,
}: {
  value: number;
  set: (v: number) => void;
  network: number;
  control: string;
  label?: string;
  min?: number;
  max?: number;
}) {
  return (
    <div className="lv-sliders-lg lv-sliders-fill p21-sliders lr-slider" data-no-swipe>
      <ValueSlider
        label={label}
        role="weight"
        value={value}
        min={min}
        max={max}
        step={0.5}
        onChange={set}
        control={control}
        digits={1}
      />
      <button
        type="button"
        className="lv-btn p22-btn-sm"
        onClick={() => set(Math.round(network * 2) / 2)}
        disabled={value === Math.round(network * 2) / 2}
        data-control={`${control}-reset`}
      >
        ↺ The network’s prediction ({lakh(network)})
      </button>
    </div>
  );
}

/* ================================================================== slides */

/** Slide 1: a prediction that is close, but not exact. */
function S1() {
  const { params, run } = useNetwork();
  const pred = run.predictions[0];
  const [ans, setAns] = useState<number | null>(null);
  const options = [
    {
      t: 'Exactly right',
      fb: `Not quite: it predicted ₹${lakh(pred)} lakh, and the house sold for ₹${lakh(H1.actual)} lakh.`,
    },
    {
      t: 'Close, but not exact',
      fb: `Yes: it was ₹${lakh(Math.abs(H1.actual - pred))} lakh away from the actual price.`,
    },
    {
      t: 'Completely wrong',
      fb: `It was off, but not by much: ₹${lakh(pred)} lakh against ₹${lakh(H1.actual)} lakh.`,
    },
  ];
  return (
    <div className="p21-body">
      <p className="p21-lede">
        A network has learned to predict house prices from their area. Here is one house it has not seen
        before.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe className="lr-small-net">
          <LayeredNet
            label={`The network: area ${H1.area} square metres in, a price out`}
            layers={[
              { name: 'Input', ids: ['Area'] },
              { name: 'Output', ids: ['Price'] },
            ]}
            values={{ Area: String(H1.area), Price: lakh(pred) }}
            output="₹ lakh"
            height={180}
          />
          <dl className="lr-facts" data-value="s1-facts">
            <div>
              <dt>House area</dt>
              <dd data-value="s1-area">{H1.area} m²</dd>
            </div>
            <div>
              <dt>Network prediction</dt>
              <dd data-value="s1-prediction">₹{lakh(pred)} lakh</dd>
            </div>
            <div>
              <dt>Actual price</dt>
              <dd data-value="s1-actual">₹{lakh(H1.actual)} lakh</dd>
            </div>
          </dl>
          <p className="p21-hint">
            This network multiplies the area by {params.w} (lakh per m²) and adds {params.b}: it is the one
            you will follow through all three stages.
          </p>
        </div>
        <div className="p21-side">
          <fieldset className="p23-q" data-question="s1">
            <legend>
              <strong>How well did the network perform?</strong>
            </legend>
            {options.map((o, i) => (
              <button
                key={o.t}
                type="button"
                className="lv-btn p23-opt"
                aria-pressed={ans === i}
                onClick={() => setAns(i)}
                data-control={`s1-answer:${i}`}
              >
                {o.t}
              </button>
            ))}
            {ans !== null && (
              <p
                className={ans === 1 ? 'p23-right' : 'p23-wrong'}
                aria-live="polite"
                data-value="s1-feedback"
              >
                {ans === 1 ? '✓ ' : '✕ '}
                {options[ans].fb}
              </p>
            )}
          </fieldset>
          {ans !== null && (
            <Closing>
              To understand how well a network performs, we need a way to measure how far its predictions are
              from the actual values.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}

/** Slide 2: signed and absolute error on a number line. */
function S2() {
  const { run } = useNetwork();
  const [p, setP] = useState(Math.round(run.predictions[0] * 2) / 2);
  const e = signedError(H1.actual, p);
  const a = absoluteError(H1.actual, p);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The actual price stays at ₹{H1.actual} lakh. Move the prediction and watch how far it is from the
        actual price.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <PriceLine
            actual={H1.actual}
            prediction={p}
            lo={LO}
            hi={HI}
            label={`Prediction ${lakh(p)}, actual ${H1.actual}`}
          />
          <PredictionControl value={p} set={setP} network={run.predictions[0]} control="s2-pred" />
          <div className="lv-row" data-no-swipe>
            {[40, 45, 50].map((v) => (
              <button
                key={v}
                type="button"
                className="lv-btn p22-btn-sm"
                onClick={() => setP(v)}
                data-control={`s2-try:${v}`}
              >
                Try {v}
              </button>
            ))}
          </div>
        </div>
        <div className="p21-side">
          <Formula label="signed error e equals y minus y-hat">
            signed error e = y − ŷ · absolute error |e| = |y − ŷ|
          </Formula>
          <dl className="lr-values" data-value="s2-values">
            <div>
              <dt>Actual y</dt>
              <dd data-value="s2-actual">{lakh(H1.actual)}</dd>
            </div>
            <div>
              <dt>Prediction ŷ</dt>
              <dd data-value="s2-prediction">{lakh(p)}</dd>
            </div>
            <div>
              <dt>Signed error</dt>
              <dd data-value="s2-signed">
                {lakh(H1.actual)} − {lakh(p)} = {signed(e)}
              </dd>
            </div>
            <div>
              <dt>Absolute error</dt>
              <dd data-value="s2-absolute">{lakh(a)}</dd>
            </div>
          </dl>
          <p className="p21-note" aria-live="polite" data-value="s2-direction">
            {e > 0
              ? `The prediction is too low: the network underestimates by ₹${lakh(a)} lakh, so the signed error is positive.`
              : e < 0
                ? `The prediction is too high: the network overestimates by ₹${lakh(a)} lakh, so the signed error is negative.`
                : 'The prediction is exact: both errors are 0.'}
          </p>
          <p className="p21-hint">
            A prediction of 40 and a prediction of 50 are both 5 away: signed errors +5 and −5, absolute error
            5 for both.
          </p>
          <Closing>
            Prediction error tells us how far the network’s prediction is from the actual target.
          </Closing>
        </div>
      </div>
    </div>
  );
}

/** Slide 3: why signed error is not enough; squared error. */
function S3() {
  const { run } = useNetwork();
  const [p, setP] = useState(Math.round(run.predictions[0] * 2) / 2);
  const a = absoluteError(H1.actual, p);
  const L = squaredError(H1.actual, p);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Predictions of 40 and 50 are equally far from 45, but their signed errors, +5 and −5, add up to 0, as
        if both were perfect. We need a measure of how wrong a prediction is that never lets positive and
        negative errors cancel.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <LossCurve
            actual={H1.actual}
            prediction={p}
            lo={LO}
            hi={HI}
            label={`Squared error against the prediction; now ${sq(L)}`}
          />
          <PredictionControl value={p} set={setP} network={run.predictions[0]} control="s3-pred" />
        </div>
        <div className="p21-side">
          <Formula label="L equals y minus y-hat, squared">Squared error: L = (y − ŷ)²</Formula>
          <p className="p21-hint">
            y: the actual value · ŷ: the predicted value · L: the squared error of one prediction.
          </p>
          <dl className="lr-values" data-value="s3-values">
            <div>
              <dt>Prediction ŷ</dt>
              <dd data-value="s3-prediction">{lakh(p)}</dd>
            </div>
            <div>
              <dt>Actual y</dt>
              <dd data-value="s3-actual">{lakh(H1.actual)}</dd>
            </div>
            <div>
              <dt>Absolute error</dt>
              <dd data-value="s3-absolute">{lakh(a)}</dd>
            </div>
            <div>
              <dt>Squared error</dt>
              <dd data-value="s3-squared">
                ({lakh(H1.actual)} − {lakh(p)})² = {sq(L)}
              </dd>
            </div>
          </dl>
          <table className="p21-table p22-results lr-growth" data-value="s3-growth">
            <caption>Larger errors are penalised much more</caption>
            <thead>
              <tr>
                <th scope="col">Error</th>
                {[1, 2, 3, 4, 5].map((k) => (
                  <th key={k} scope="col">
                    {k}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Squared</th>
                {[1, 2, 3, 4, 5].map((k) => (
                  <td key={k} data-value={`s3-growth-${k}`}>
                    {squaredError(k, 0)}
                  </td>
                ))}
              </tr>
            </tbody>
          </table>
          <ul className="lr-notes">
            <li>Squared error is never negative.</li>
            <li>Too high and too low by the same amount give the same squared error.</li>
            <li>Doubling the error, from 2 to 4, multiplies the squared error by four: 4 to 16.</li>
          </ul>
          <Closing>
            Squaring is one way of turning a prediction error into a number that says how wrong the prediction
            is.
          </Closing>
        </div>
      </div>
    </div>
  );
}

/** Slide 4: three houses, squared errors and their mean. */
function S4() {
  const { run } = useNetwork();
  const start = run.predictions.map((v) => Math.round(v * 2) / 2);
  const [preds, setPreds] = useState<number[]>(start);
  const rows = HOUSES.map((h, i) => ({ y: h.actual, yhat: preds[i] }));
  const sqs = rows.map((r) => squaredError(r.y, r.yhat));
  const m = mse(rows);
  const changed = preds.some((v, i) => v !== start[i]);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The network makes a prediction for every house, and each prediction has its own squared error. Adding
        them up gives a total that grows with the number of houses, so instead we take their average: the{' '}
        <strong>mean squared error</strong>.
      </p>
      <div className="p21-two">
        <div className="p21-side">
          <Formula label="MSE equals one over n times the sum of y i minus y-hat i, squared">
            MSE = (1/n) × Σ (yᵢ − ŷᵢ)²
          </Formula>
          <table className="p21-table lr-houses" data-value="s4-table">
            <thead>
              <tr>
                <th scope="col">House</th>
                <th scope="col">Actual (₹ lakh)</th>
                <th scope="col">Predicted (₹ lakh)</th>
                <th scope="col">Squared error (lakh²)</th>
              </tr>
            </thead>
            <tbody>
              {HOUSES.map((h, i) => (
                <tr key={h.id} data-house={h.id}>
                  <th scope="row">{h.area} m²</th>
                  <td>{lakh(h.actual)}</td>
                  <td data-value={`s4-pred-${i}`}>{lakh(preds[i])}</td>
                  <td data-value={`s4-sq-${i}`}>
                    ({lakh(h.actual)} − {lakh(preds[i])})² = <strong>{sq(sqs[i])}</strong>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="lr-mse" aria-live="polite" data-value="s4-mse">
            MSE = ({sqs.map(sq).join(' + ')}) / {rows.length} = <strong>{sq(m)} lakh²</strong>
          </p>
          <p className="p21-hint" data-value="s4-sum">
            The sum alone, {sq(sumSquared(rows))}, would double if there were twice as many houses with the
            same errors; the average would not.
          </p>
          <div className="lv-sliders-lg lv-sliders-fill p21-sliders lr-sliders" data-no-swipe>
            {HOUSES.map((h, i) => (
              <ValueSlider
                key={h.id}
                label={`Predicted price, ${h.area} m² house`}
                role="weight"
                value={preds[i]}
                min={h.actual - 20}
                max={h.actual + 20}
                step={0.5}
                onChange={(v) => setPreds(preds.map((q, k) => (k === i ? v : q)))}
                control={`s4-pred:${i}`}
                digits={1}
              />
            ))}
          </div>
          <button
            type="button"
            className="lv-btn"
            onClick={() => setPreds(start)}
            disabled={!changed}
            data-control="s4-reset"
          >
            ↺ The network’s predictions ({start.map(lakh).join(', ')})
          </button>
        </div>
        <div className="p21-side" data-no-swipe>
          <SquaredBars
            values={sqs}
            names={HOUSES.map((h) => `${h.area} m²`)}
            mean={m}
            label={`Squared errors ${sqs.map(sq).join(', ')} and their mean ${sq(m)}`}
          />
          <ul className="lr-notes">
            <li>Lower MSE: smaller squared errors on average. Higher MSE: larger ones.</li>
            <li>A few large errors can raise the MSE a lot, because each error is squared.</li>
            <li>MSE is in squared units: prices are in lakh, so the MSE is in lakh² (not in lakh).</li>
          </ul>
          <p className="p21-hint" data-value="s4-network">
            With the network’s own predictions, the engine computes this same loss: MSE = {sq(run.mse)} lakh².
          </p>
        </div>
      </div>
    </div>
  );
}

/** Slide 5: other loss functions; the end of Stage 1. */
function S5() {
  return (
    <div className="p21-body">
      <div className="p21-two">
        <div className="p21-side">
          <p className="p21-lede">
            Mean squared error suits predictions of a number, like a price. Other tasks use other loss
            functions; the choice depends on what the network predicts.
          </p>
          <table className="p21-table p22-results lr-losses" data-value="s5-losses">
            <thead>
              <tr>
                <th scope="col">Loss function</th>
                <th scope="col">Typical application</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Mean Squared Error</th>
                <td>Regression: predicting a number (as here)</td>
              </tr>
              <tr>
                <th scope="row">Binary Cross-Entropy</th>
                <td>Binary classification: one of two classes</td>
              </tr>
              <tr>
                <th scope="row">Categorical Cross-Entropy</th>
                <td>Multiclass classification: one of several classes</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div className="p21-side">
          <Closing
            transition={
              <>
                We now have a way to measure how wrong a network’s predictions are. But measuring the error
                alone does not tell the network how to improve. How can it determine which weights need to
                change, and by how much?
              </>
            }
          >
            Stage 1 complete: you can measure a prediction’s error, and a network’s loss over many
            predictions.
          </Closing>
          <div className="lr-next" data-value="s5-next">
            <p className="lr-next-kicker">Next in this experiment</p>
            <p className="lr-next-title">Stage 2 · Gradients and Backpropagation</p>
            <p className="p21-hint">
              It will continue with this same network, these houses and these predictions. It is not available
              yet.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

export const SECTIONS = [
  'A prediction is not always correct',
  'Measuring prediction error',
  'From prediction error to loss',
  'Mean squared error',
  'Loss functions, and what comes next',
];

export const PASSAGES: Passage[] = [
  { title: 'A prediction is not always correct', group: 1, Body: S1 },
  { title: 'Measuring prediction error', group: 2, Body: S2 },
  { title: 'From prediction error to loss', group: 3, Body: S3 },
  { title: 'Mean squared error', group: 4, Body: S4 },
  { title: 'Loss functions, and what comes next', group: 5, Body: S5 },
];

/** Where Stage 1 sits in the experiment: the current stage, then the stages still to come (not links). */
function StageBar() {
  return (
    <nav className="lr-stages" aria-label="How Neural Networks Learn: stages" data-value="stage-bar">
      <p className="lr-phase">Learning · How Neural Networks Learn</p>
      <ol>
        {STAGES.map((s) => (
          <li
            key={s.n}
            className={s.n === 1 ? 'lr-stage-on' : 'lr-stage-later'}
            aria-current={s.n === 1 ? 'step' : undefined}
            data-stage={s.n}
          >
            <span className="lr-stage-n">Stage {s.n}</span> {s.title}
            {!s.built && <span className="lr-stage-soon"> · not yet available</span>}
          </li>
        ))}
      </ol>
    </nav>
  );
}

export function LearningStage1({ passage }: { passage: number }) {
  if (PASSAGES.length !== LEARNING_STAGE1_PASSAGES) throw new Error('Stage 1 must have 5 passages');
  return (
    <div className="lr" data-page="learning-stage-1">
      <StageBar />
      <PassagePage
        passage={passage}
        name="Learning · How Neural Networks Learn · Stage 1: Loss and Prediction Error"
        pageId="learning-stage-1-passages"
        groupWord="Stage 1 · Section"
        groups={SECTIONS}
        passages={PASSAGES}
        hrefFor={href.learning}
      />
    </div>
  );
}
