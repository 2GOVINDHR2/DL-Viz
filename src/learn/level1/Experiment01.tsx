/**
 * Experiment 01 — Inside a Neuron (refined for beginners: ADR-105).
 *
 * One neuron with two inputs. Every value comes from an engine probe (ADR-082). The probe runs three examples:
 * the learner's inputs (x₁, x₂), and (x₁, 0) and (0, x₂), whose weighted sums are each input's contribution, so even
 * the written calculation's per-input products are engine results. The probe re-runs whenever a setting changes;
 * the diagram, the two stage results, the graph, the calculation and the explore explanations all read the same run.
 *
 * Only Step and Sigmoid are offered here. Step is not an engine activation: the engine computes z and the step rule
 * (1 when z ≥ 0, else 0) is applied to it (ADR-081), which the page says wherever Step's output is shown.
 */
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { EXP01_DEFAULTS, level1ById } from '../../experiments/level1';
import { ExperimentLayout } from '../components/ExperimentLayout';
import type { LiveQuestion } from '../components/KnowledgeCheck';
import { Disclosure, EngineBadge, ErrorNote, RecordList, Segmented, ValueSlider } from '../components/ui';
import { probe, stepRule, tryProbe, type ProbeResult } from '../engine/probe';
import { fmt } from '../format';
import { signal } from '../signals';
import { ACTIVATION_NAMES, ActivationGraph } from '../viz/ActivationGraph';
import {
  ACTIVATION_MEANING,
  activateLines,
  activationEquation,
  combineLines,
  showA,
  type Exp01Activation,
  type Exp01Values,
} from './exp01/calc';
import { NeuronExplainer } from './exp01/NeuronExplainer';

const EXP = level1ById('01')!;
const ACTS: Exp01Activation[] = ['step', 'sigmoid'];
/** Inputs, weights and bias range over −5 to 5 in steps of 0.1; the number fields accept any value in range. */
const RANGE = { min: -5, max: 5, step: 0.1 };

interface Settings {
  x: number[];
  w: number[];
  b: number;
  activation: Exp01Activation;
}

const defaults = (): Settings => ({
  x: [...EXP01_DEFAULTS.x],
  w: [...EXP01_DEFAULTS.w],
  b: EXP01_DEFAULTS.b,
  activation: EXP01_DEFAULTS.activation as Exp01Activation,
});

/** The engine run behind the screen for a given setting. */
export function neuronProbe(s: Settings): ProbeResult {
  return probe({
    model: {
      inputShape: [2],
      layers: [{ type: 'dense', units: 1, activation: s.activation === 'step' ? 'linear' : s.activation }],
    },
    params: { 'L1.W': s.w, 'L1.b': [s.b] },
    xs: [s.x, [s.x[0], 0], [0, s.x[1]]],
  });
}

/** What the screen shows, read from the probe. Step applies the step rule to the engine's z (ADR-081). */
export function neuronValues(s: Settings, r: ProbeResult): Exp01Values {
  const main = r.examples[0].layers.L1;
  const z = main.z![0];
  return {
    x: s.x,
    w: s.w,
    b: s.b,
    contributions: [r.examples[1].layers.L1.u![0], r.examples[2].layers.L1.u![0]],
    u: main.u![0],
    z,
    a: s.activation === 'step' ? stepRule(z) : main.a![0],
    act: s.activation,
    activation: ACTIVATION_NAMES[s.activation],
  };
}

/** The live "predict" questions, built from engine results at the current settings. */
export function neuronQuestions(s: Settings): LiveQuestion[] {
  const r = neuronProbe(s);
  const z = r.examples[0].layers.L1.z![0];
  const sig = neuronProbe({ ...s, activation: 'sigmoid' }).examples[0].layers.L1.a![0];
  const where = sig > 0.5 ? 'above' : sig < 0.5 ? 'below' : 'exactly';
  const step = stepRule(z);
  return [
    {
      id: 'n-live-sigmoid',
      live: true,
      kind: 'predict',
      prompt: `With the settings on screen, the weighted sum is z = ${fmt(z)}. With Sigmoid, is the neuron’s output above, below or exactly 0.5?`,
      options: (['above', 'exactly', 'below'] as const).map((t) => ({
        text: t === 'exactly' ? 'Exactly 0.5' : `${t[0].toUpperCase()}${t.slice(1)} 0.5`,
        correct: t === where,
        feedback: `Sigmoid gives exactly 0.5 when z = 0, more than 0.5 when z is positive and less when it is negative. Here z = ${fmt(z)}, and the engine’s Sigmoid gives ${fmt(sig, 3)}.`,
      })),
    },
    {
      id: 'n-live-step',
      live: true,
      kind: 'predict',
      prompt: `Keep these settings (z = ${fmt(z)}) and choose Step. What does the neuron output?`,
      options: ['0', '1'].map((t) => ({
        text: t,
        correct: Number(t) === step,
        feedback: `Step outputs 1 when z is at least 0. Here z = ${fmt(z)} is ${z >= 0 ? 'at least 0, so the output is 1' : 'below 0, so the output is 0'}.`,
      })),
    },
  ];
}

/** Section A: how a neuron works, in two stages. */
function HowItWorks() {
  return (
    <section className="lv-n1-intro" aria-labelledby="lv-n1-how">
      <h2 id="lv-n1-how">How does a neuron work?</h2>
      <p>
        A neuron receives numbers called <strong>inputs</strong>. Each input is multiplied by a{' '}
        <strong>weight</strong>, which determines how much it contributes to the calculation. These results
        are added together, along with a <strong>bias</strong>, to produce a single value.
      </p>
      <p>
        The neuron then passes this value through an <strong>activation function</strong>, which determines
        its final output.
      </p>
      <ol className="lv-n1-two">
        <li>
          <p className="lv-n1-kicker">Stage 1 · Combine</p>
          <p>Multiply each input by its weight, add the results, and include the bias.</p>
          <p className="lv-n1-eq">z = (x₁ × w₁) + (x₂ × w₂) + b</p>
        </li>
        <li>
          <p className="lv-n1-kicker">Stage 2 · Activate</p>
          <p>Pass the calculated value through an activation function to obtain the neuron’s output.</p>
          <p className="lv-n1-eq">a = f(z)</p>
        </li>
      </ol>
    </section>
  );
}

/** Section B's demonstration: one input, one weight, then the step up to two inputs and the bias. */
function PrimerDemo() {
  const [x, setX] = useState(1);
  const [w, setW] = useState(0.25);
  const r = tryProbe({
    model: { inputShape: [1], layers: [{ type: 'dense', units: 1, activation: 'linear' }] },
    params: { 'L1.W': [w], 'L1.b': [0] },
    xs: [[x]],
  });
  const u = r.result?.examples[0].layers.L1.u?.[0];
  return (
    <div className="lv-panel lv-sliders-lg" style={{ marginTop: 'var(--lv-s3)' }}>
      <div className="lv-viz-title">
        <h3>Try it: one input, one weight</h3>
        <EngineBadge text="Live engine calculation" />
      </div>
      <div className="lv-grid-2">
        <div>
          <ValueSlider label="Input x" role="input" value={x} {...RANGE} onChange={setX} control="primer:x" />
          <ValueSlider
            label="Weight w"
            role="weight"
            value={w}
            {...RANGE}
            onChange={setW}
            control="primer:w"
          />
        </div>
        <div aria-live="polite">
          <p className="lv-n1-eq" style={{ marginTop: 0 }}>
            Weighted input = Input × Weight
          </p>
          <p className="lv-bigvalue" data-value="primer-product">
            <span className="lv-n1-input">{fmt(x)}</span> × <span className="lv-n1-weight">{fmt(w)}</span> ={' '}
            <span>{fmt(u)}</span>
          </p>
          <dl className="lv-n1-legend">
            <div>
              <dt className="lv-n1-input">x</dt>
              <dd>input</dd>
            </div>
            <div>
              <dt className="lv-n1-weight">w</dt>
              <dd>weight</dd>
            </div>
            <div>
              <dt>z</dt>
              <dd>weighted input</dd>
            </div>
          </dl>
          <p className="lv-small lv-muted">
            A larger weight makes the input count for more. A negative weight makes it count against.
          </p>
        </div>
      </div>
      <div className="lv-n1-preview">
        <p>
          <strong>This is a simplified example with a single input.</strong> Real neurons usually receive
          several inputs, each with its own weight. The products are added together:
        </p>
        <p className="lv-n1-eq">z = (x₁ × w₁) + (x₂ × w₂)</p>
        <p>Then the bias is added:</p>
        <p className="lv-n1-eq">z = (x₁ × w₁) + (x₂ × w₂) + b</p>
        <p className="lv-small lv-muted">The neuron below has exactly these two inputs and a bias.</p>
      </div>
    </div>
  );
}

/** The engine's record count, and that it belongs to the settings on screen. */
function LiveBadge({ r }: { r: ProbeResult }) {
  return <EngineBadge text="Live engine calculation" instructions={r.length} />;
}

/** "Show the calculation": both stages written out with the current engine values, and the engine's record. */
function Calculation({ v, r }: { v: Exp01Values; r: ProbeResult }) {
  const lines = combineLines(v);
  return (
    <div className="lv-n1-calc">
      <h4>Stage 1 · Calculate the weighted sum</h4>
      <ol className="lv-n1-steps">
        <li>
          <p className="lv-n1-eq">{lines[0]}</p>
          <p className="lv-small">
            The rule: multiply each input by its weight, add the products, add the bias.
          </p>
        </li>
        <li>
          <p className="lv-n1-eq">{lines[1]}</p>
          <p className="lv-small">Put in your current values.</p>
        </li>
        <li>
          <p className="lv-n1-eq">{lines[2]}</p>
          <p className="lv-small">
            Work out each multiplication: x₁ × w₁ = {fmt(v.contributions[0])} and x₂ × w₂ ={' '}
            {fmt(v.contributions[1])}. The bias is added as it is.
          </p>
        </li>
        <li>
          <p className="lv-n1-eq">{lines[3]}</p>
          <p className="lv-small">Add everything up. This is the weighted sum, before activation.</p>
        </li>
      </ol>
      <h4>Stage 2 · Apply the activation function ({v.activation})</h4>
      <ol className="lv-n1-steps" start={5}>
        <li>
          <p className="lv-n1-eq">{activationEquation(v.act)}</p>
          <p className="lv-small">The rule for {v.activation}.</p>
        </li>
        {activateLines(v).map((l, i) => (
          <li key={i}>
            <p className="lv-n1-eq" data-eq={`a${i}`}>
              {l.line}
            </p>
            <p className="lv-small">{l.why}</p>
          </li>
        ))}
      </ol>
      <p className="lv-small lv-muted">
        Every number above is the engine’s: each product is the weighted sum of an engine run with the other
        input set to 0, and z and a are the engine’s results for your settings.
        {v.act === 'step' &&
          ' The engine has no Step activation, because Step cannot be trained with the methods real networks use. The engine computes z, and the step rule (1 when z ≥ 0, else 0) is applied to that value.'}
      </p>
      <div style={{ marginTop: 'var(--lv-s3)' }}>
        <Disclosure summary="See the engine’s record of this calculation">
          <p className="lv-small lv-muted">
            These are the steps the engine recorded while computing your neuron’s output. The whole record (
            {r.length} steps) also covers the two single-input runs used for the products above, and the
            engine’s own bookkeeping.
          </p>
          <RecordList instructions={r.examples[0].instructions} />
        </Disclosure>
      </div>
    </div>
  );
}

/** A guided challenge's explanation, with the learner's current engine values. */
function explainChallenge(id: string, v: Exp01Values): ReactNode {
  const lines = combineLines(v);
  const eq = (t: ReactNode) => <p className="lv-n1-eq">{t}</p>;
  switch (id) {
    case 'raise':
      return (
        <>
          <p>
            Input x₂ adds x₂ × w₂ to the weighted sum. Right now that is {fmt(v.x[1])} × {fmt(v.w[1])} ={' '}
            {fmt(v.contributions[1])}.
            {v.w[1] < 0
              ? ' Because w₂ is negative, a larger x₂ makes this product more negative, so z goes down.'
              : ' Set w₂ below 0 to see a larger x₂ pull z down.'}
          </p>
          {eq(lines[2])}
          {eq(lines[3])}
        </>
      );
    case 'zero':
      return (
        <>
          <p>
            Each input is multiplied by its weight. Any number times 0 is 0, so an input whose weight is 0
            adds nothing to z, whatever its value. Right now: x₁ × w₁ = {fmt(v.contributions[0])} and x₂ × w₂
            = {fmt(v.contributions[1])}.
          </p>
          {eq(lines[1])}
          {eq(lines[2])}
        </>
      );
    case 'flip':
      return (
        <>
          <p>
            The same input times a positive weight and times a negative weight gives products of opposite
            sign. Right now: x₁ × w₁ = {fmt(v.contributions[0])} and x₂ × w₂ = {fmt(v.contributions[1])}. A
            negative product pulls z down; a positive one pushes it up.
          </p>
          {eq(lines[2])}
        </>
      );
    case 'bias':
      return (
        <>
          <p>
            The bias is added after the products, so changing it moves z by exactly the same amount. Step
            outputs 1 once z reaches 0. Right now b = {fmt(v.b)}, z = {fmt(v.z)}, and Step gives{' '}
            {fmt(stepRule(v.z), 0)}.
          </p>
          {eq(lines[2])}
          {eq(lines[3])}
        </>
      );
    case 'compare':
      return (
        <>
          <p>
            Both functions receive the same z = {fmt(v.z)}. Step gives {fmt(stepRule(v.z), 0)}, because it
            only asks whether z ≥ 0.
            {v.act === 'sigmoid'
              ? ` Sigmoid gives ${showA(v.a, v.act).text}: ${v.z < 0 ? 'more than 0 but less than 0.5, because z is negative' : 'a value between 0 and 1'}.`
              : ' Switch to Sigmoid to see the smooth value it gives for the same z.'}
          </p>
          {eq(<>a = f(z), with z = {fmt(v.z)}</>)}
        </>
      );
    default:
      return null;
  }
}

export function Experiment01() {
  const [s, setS] = useState<Settings>(defaults);
  const r = useMemo(() => {
    try {
      return { result: neuronProbe(s), error: null };
    } catch (e) {
      return { result: null, error: e instanceof Error ? e.message : String(e) };
    }
  }, [s]);
  const v = r.result ? neuronValues(s, r.result) : null;
  const live = useMemo(() => (r.result ? neuronQuestions(s) : []), [s, r.result]);
  /** The last non-zero sign of each weight, so dragging through 0 still counts as a flip from + to −. */
  const lastSign = useRef(s.w.map(Math.sign));

  // Exploration: the weighted sum has become negative (the start of the Step-against-Sigmoid comparison).
  const negative = v !== null && v.z < 0;
  useEffect(() => {
    if (negative) signal('z-negative');
  }, [negative]);

  const setInput = (i: number, val: number): void => {
    const before = s.x[i];
    setS((p) => ({ ...p, x: p.x.map((q, k) => (k === i ? val : q)) }));
    signal('input-changed');
    if (i === 1) {
      signal('x2-changed');
      if (val > before && s.w[1] < 0) signal('x2-raised-negative-weight');
    }
    if (s.w[i] === 0 && val !== before) signal('zero-weight-input-moved');
  };
  const setWeight = (i: number, val: number): void => {
    setS((p) => ({ ...p, w: p.w.map((q, k) => (k === i ? val : q)) }));
    if (val === 0) signal('weight-zero');
    if (lastSign.current[i] > 0 && val < 0) signal('weight-flipped');
    if (val !== 0) lastSign.current[i] = Math.sign(val);
    signal('weight-changed');
  };
  const setBias = (val: number): void => {
    const next = { ...s, b: val };
    setS(next);
    signal('bias-changed');
    // Probes are synchronous and cached, so the new output can be compared with the current one directly.
    if (s.activation === 'step' && v) {
      signal('step-bias-changed');
      try {
        if (v.a === 0 && neuronValues(next, neuronProbe(next)).a === 1) signal('step-bias-0-to-1');
      } catch {
        // An invalid setting is reported by the main render.
      }
    }
  };
  const setAct = (a: Exp01Activation): void => {
    const was = s.activation;
    setS((p) => ({ ...p, activation: a }));
    signal(`activation:${a}`);
    if (v && v.z < 0 && was !== a) signal('activation:compare');
  };
  const reset = (): void => {
    const d = defaults();
    lastSign.current = d.w.map(Math.sign);
    setS(d);
  };

  return (
    <ExperimentLayout
      exp={EXP}
      intro={<HowItWorks />}
      primerDemo={<PrimerDemo />}
      liveQuestions={live}
      explain={(id) => (v ? explainChallenge(id, v) : null)}
      wide
    >
      <div className="lv-viz-title">
        <div>
          <h3>Your neuron</h3>
          <p className="lv-muted lv-n1-howto">
            Change any value on the right. The engine recomputes the neuron straight away, and every part of
            the page shows the new calculation.
          </p>
        </div>
        <div className="lv-row">
          {r.result && <LiveBadge r={r.result} />}
          <button type="button" className="lv-btn lv-btn-small" onClick={reset} data-control="reset">
            Reset to starting values
          </button>
        </div>
      </div>
      {r.error && <ErrorNote title="The engine could not run this setting.">{r.error}</ErrorNote>}
      {v && r.result && (
        <div className="lv-n1-main">
          <div className="lv-viz lv-n1-a-diagram" data-tour="neuron-diagram">
            <NeuronExplainer v={v} />
          </div>
          <div className="lv-viz lv-n1-a-graph">
            <ActivationGraph act={s.activation} z={v.z} a={v.a} />
          </div>
          <section className="lv-panel lv-sliders-lg lv-n1-a-controls" aria-label="Neuron controls">
            <h3>Inputs</h3>
            <ValueSlider
              label="Input x₁"
              role="input"
              value={s.x[0]}
              {...RANGE}
              onChange={(q) => setInput(0, q)}
              tour="control-x1"
              control="x1"
            />
            <ValueSlider
              label="Input x₂"
              role="input"
              value={s.x[1]}
              {...RANGE}
              onChange={(q) => setInput(1, q)}
              control="x2"
            />
            <h3 style={{ marginTop: 'var(--lv-s4)' }}>Weights and bias</h3>
            <ValueSlider
              label="Weight w₁"
              role="weight"
              value={s.w[0]}
              {...RANGE}
              onChange={(q) => setWeight(0, q)}
              tour="control-w1"
              control="w1"
            />
            <ValueSlider
              label="Weight w₂"
              role="weight"
              value={s.w[1]}
              {...RANGE}
              onChange={(q) => setWeight(1, q)}
              control="w2"
            />
            <ValueSlider
              label="Bias b"
              role="bias"
              value={s.b}
              {...RANGE}
              onChange={setBias}
              tour="control-b"
              control="b"
            />
          </section>
          <section className="lv-panel lv-n1-a-activation" aria-label="Activation function">
            <Segmented
              legend="Activation function"
              options={ACTS.map((a) => ({ value: a, label: ACTIVATION_NAMES[a] }))}
              value={s.activation}
              onChange={setAct}
              tour="activation-picker"
              control="activation"
            />
            <p className="lv-n1-eq" data-value="activation-equation">
              {activationEquation(s.activation)}
            </p>
            <p className="lv-small" data-value="activation-meaning">
              {ACTIVATION_MEANING[s.activation]}
            </p>
            <Disclosure summary="Why does a neuron need an activation function?">
              <p className="lv-small">
                Without an activation function, a neuron simply produces the weighted sum of its inputs.
                Activation functions introduce nonlinear behaviour, allowing neural networks to learn
                relationships that cannot be represented using only linear transformations.
              </p>
              <p className="lv-small lv-muted">
                Other activation functions, such as ReLU and Tanh, exist too. You will meet ReLU in Experiment
                03, once it is clear why different shapes are useful.
              </p>
            </Disclosure>
          </section>
        </div>
      )}
      {v && r.result && (
        <div style={{ marginTop: 'var(--lv-s5)' }}>
          <Disclosure summary="Show the calculation" tour="breakdown" onOpen={() => signal('breakdown-open')}>
            <Calculation v={v} r={r.result} />
          </Disclosure>
        </div>
      )}
    </ExperimentLayout>
  );
}
