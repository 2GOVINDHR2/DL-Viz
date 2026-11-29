/**
 * Experiment 04, Part 2 (ADR-108): how a network learns, shown on one real example before any term is defined.
 *
 * `LearningLoop` steps through one genuine training step of the learner's network on (0, 1): the engine's
 * prediction, cross-entropy loss, the backward pass's gradients and the SGD update at the chosen learning rate, all
 * read from the recorded run (`oneStep`). The loss, learning-rate, epoch and batch sections follow in that order,
 * each from a concrete picture first.
 */
import { useEffect, useState } from 'react';
import { GATES } from '../../../experiments/level1';
import { Disclosure, EngineBadge, Segmented, ValueSlider } from '../../components/ui';
import { probe } from '../../engine/probe';
import { fmt } from '../../format';
import { signal } from '../../signals';
import { configFor, EXAMPLE, sizesOf } from './build';
import { batchSteps, initialParams, oneStep, type BatchSteps, type OneStep } from './engineSteps';
import { Exp04Network, type NetHighlight } from './network';
import type { Architecture, Training } from './parts';

const signed = (v: number, d = 3) => (v > 0 ? '+' : '') + fmt(v, d);

function useStep(arch: Architecture, training: Training, lr = training.lr) {
  const config = configFor(arch, training);
  const start = initialParams(config);
  return { config, start, step: oneStep(config, start, EXAMPLE.x, EXAMPLE.target, lr) };
}

/** The output weight followed through the step: from hidden neuron 1 to the output. */
const outputWeight = (s: OneStep, arch: Architecture) => {
  const name = `L${arch.hidden.length + 1}.W`;
  const p = s.params.find((q) => q.name === name)!;
  return { name, before: p.before[0], grad: p.grad[0], delta: p.delta[0], after: p.after[0] };
};

export function LearningLoop({ arch, training }: { arch: Architecture; training: Training }) {
  const [k, setK] = useState(0);
  const [answer, setAnswer] = useState<null | 'yes' | 'no'>(null);
  const { step: s, start } = useStep(arch, training);
  const sizes = sizesOf(arch);
  const last = sizes.length - 1;
  const w = outputWeight(s, arch);
  const count = s.params.reduce((n, p) => n + p.before.length, 0);
  const answerOf = s.prediction >= 0.5 ? 1 : 0;
  const STEPS: { title: string; hi: NetHighlight }[] = [
    { title: 'An example enters the network', hi: { column: 0, flow: 'forward' } },
    { title: 'The network makes a prediction', hi: { column: last, flow: 'forward' } },
    { title: 'The prediction is compared with the correct answer', hi: { column: last } },
    { title: 'The error is measured: the loss', hi: { column: last } },
    { title: 'Work out how each parameter contributed', hi: { column: last, edges: true, flow: 'backward' } },
    { title: 'Adjust the parameters', hi: { column: last, edges: true } },
    { title: 'Try the same example again', hi: { column: last, flow: 'forward' } },
  ];
  const next = (): void => {
    const n = (k + 1) % STEPS.length;
    setK(n);
    signal('loop-step');
    if (n === STEPS.length - 1) signal('loop-complete');
  };
  return (
    <div className="lv-viz" data-tour="learning-loop">
      <div className="lv-viz-title">
        <h4 style={{ margin: 0 }}>One learning step, for real</h4>
        <EngineBadge text="A real training step, recorded by the engine" instructions={s.length} />
      </div>
      <div className="lv-x4-loop">
        <Exp04Network
          sizes={sizes}
          highlight={STEPS[k].hi}
          values={[EXAMPLE.x, null, k >= 1 ? [k === 6 ? s.predictionAfter : s.prediction] : null]}
          compact
        />
        <ol className="lv-x4-loopsteps">
          {STEPS.map((q, i) => (
            <li
              key={q.title}
              aria-current={i === k ? 'step' : undefined}
              data-done={i < k ? 'true' : undefined}
            >
              <button type="button" onClick={() => setK(i)} data-control={`loop:${i}`}>
                {q.title}
              </button>
            </li>
          ))}
        </ol>
      </div>
      <div className="lv-x4-loopbody" aria-live="polite" data-loop-step={k}>
        {k === 0 && (
          <p>
            The input is <strong className="lv-mono">(0, 1)</strong>, one of the four XOR examples. Its
            correct answer (the <strong>target</strong>) is <strong className="lv-mono">1</strong>. The
            network has not been trained yet: its weights and biases are still their starting values.
          </p>
        )}
        {k === 1 && (
          <>
            <p>
              The inputs flow through the hidden layer to the output. The network’s{' '}
              <strong>prediction</strong> is{' '}
              <strong className="lv-mono lv-x4-out-text">{fmt(s.prediction, 3)}</strong>.
            </p>
            <p>
              <strong>Did the network predict the correct answer?</strong>{' '}
              <button
                type="button"
                className="lv-btn lv-btn-small"
                onClick={() => setAnswer('yes')}
                data-control="loop:yes"
              >
                Yes
              </button>{' '}
              <button
                type="button"
                className="lv-btn lv-btn-small"
                onClick={() => setAnswer('no')}
                data-control="loop:no"
              >
                No
              </button>
            </p>
            {answer && (
              <p className="lv-small" data-value="loop-answer">
                {answerOf === 1
                  ? `Read as a yes-or-no answer (1 when the prediction is at least 0.5), it says ${answerOf}, which matches. But ${fmt(s.prediction, 2)} is still far from 1: the network is unsure. Training should push it closer.`
                  : `No: read as a yes-or-no answer (1 when the prediction is at least 0.5), it says 0, but the correct answer is 1.`}
              </p>
            )}
          </>
        )}
        {k === 2 && (
          <p>
            Prediction <strong className="lv-mono">{fmt(s.prediction, 3)}</strong>, correct answer{' '}
            <strong className="lv-mono">1</strong>: the prediction is{' '}
            <strong className="lv-mono lv-x4-red-text">{fmt(1 - s.prediction, 3)}</strong> too low. The
            network needs to adjust its parameters so that this gap shrinks.
          </p>
        )}
        {k === 3 && (
          <>
            <p>
              <strong>Loss</strong> is a number that measures how far the network’s prediction is from the
              correct answer. A smaller loss generally means the prediction is closer to the expected result.
            </p>
            <p>
              Here the loss is <strong className="lv-mono lv-x4-red-text">{fmt(s.loss, 3)}</strong>. Training
              measures it with <em>cross-entropy</em>, which for a correct answer of 1 is −ln(prediction).
            </p>
          </>
        )}
        {k === 4 && (
          <>
            <p>
              Training calculates how the network’s parameters contributed to the prediction error. It then
              uses that information to decide how each parameter should change.
            </p>
            <p>
              It works backwards from the loss, through the output layer and then the hidden layer: this
              backward calculation is called <strong>backpropagation</strong>. For each parameter, the result
              is its <strong>gradient</strong>: how much, and in which direction, the loss would change if
              that parameter increased a little.
            </p>
            <p className="lv-small">
              For example, the weight from hidden neuron 1 to the output has gradient{' '}
              <span className="lv-mono lv-x4-amber-text">{signed(w.grad, 4)}</span>. It is negative, so
              increasing this weight would lower the loss.
            </p>
          </>
        )}
        {k === 5 && (
          <>
            <p>
              Each parameter moves a small step against its gradient:{' '}
              <strong>step = − learning rate × gradient</strong>. With your learning rate of{' '}
              <strong className="lv-mono">{s.lr}</strong>:
            </p>
            <dl className="lv-kv lv-x4-update" data-value="loop-update">
              <dt>Weight, hidden 1 → output, before</dt>
              <dd className="lv-mono">{fmt(w.before, 4)}</dd>
              <dt>Step</dt>
              <dd className="lv-mono">
                −{s.lr} × ({signed(w.grad, 4)}) = {signed(w.delta, 4)}
              </dd>
              <dt>After</dt>
              <dd className="lv-mono lv-x4-amber-text">{fmt(w.after, 4)}</dd>
            </dl>
            <p className="lv-small">
              All {count} parameters are adjusted this way at once, each by its own gradient. Repeating this,
              step by step, is called <strong>gradient descent</strong>.
            </p>
          </>
        )}
        {k === 6 && (
          <p>
            With the adjusted parameters, the same example now gives{' '}
            <strong className="lv-mono lv-x4-out-text">{fmt(s.predictionAfter, 3)}</strong> (before:{' '}
            {fmt(s.prediction, 3)}), and the loss is{' '}
            <strong className="lv-mono lv-x4-red-text">{fmt(s.lossAfter, 3)}</strong> (before:{' '}
            {fmt(s.loss, 3)}).
            {s.lossAfter < s.loss
              ? ' The prediction moved closer to 1. Training repeats this loop for every example, many times.'
              : ' This time the loss did not go down: the step was too large. See the learning rate below.'}
          </p>
        )}
      </div>
      <div className="lv-row">
        <button
          type="button"
          className="lv-btn lv-btn-primary lv-btn-small"
          onClick={next}
          data-control="loop:next"
        >
          {k === STEPS.length - 1 ? '↻ Start again' : 'Next step →'}
        </button>
        <span className="lv-small lv-muted">
          Step {k + 1} of {STEPS.length}
        </span>
      </div>
      <Disclosure summary="Show the mathematics">
        <ul className="lv-small">
          <li>
            Prediction: the network’s output for (0, 1), computed layer by layer as in Experiments 01–03 (Tanh
            in the hidden layer, Sigmoid at the output).
          </li>
          <li>
            Loss (binary cross-entropy): −ln(prediction) when the target is 1, −ln(1 − prediction) when it is
            0. Here −ln({fmt(s.prediction, 4)}) = {fmt(s.loss, 4)}.
          </li>
          <li>
            Gradient of a parameter: the change in loss per small change in that parameter, found step by step
            from the output back towards the inputs (backpropagation). Experiments in Level 2 work it out by
            hand.
          </li>
          <li>
            Update (stochastic gradient descent): new value = old value − learning rate × gradient. Here{' '}
            {fmt(w.before, 4)} − {s.lr} × ({signed(w.grad, 4)}) = {fmt(w.after, 4)}.
          </li>
          <li>
            The starting parameters come from the engine’s seeded initialisation:{' '}
            {Object.keys(start).join(', ')}.
          </li>
        </ul>
      </Disclosure>
    </div>
  );
}

/**
 * The loss of one prediction against one target, for both loss functions, computed by the engine. Squared error uses a
 * linear output whose bias is the prediction; cross-entropy needs a sigmoid output (the engine refuses it otherwise),
 * so its bias is ln(p / (1 − p)), which the sigmoid turns back into p.
 */
export function lossesOf(prediction: number, target: number): { squared: number; crossEntropy: number } {
  const one = (activation: 'linear' | 'sigmoid', bias: number, loss: 'mse' | 'bce') =>
    probe({
      model: { inputShape: [1], layers: [{ type: 'dense', units: 1, activation }] },
      params: { 'L1.W': [0], 'L1.b': [bias] },
      xs: [[0]],
      ys: [[target]],
      loss,
    }).examples[0].loss!;
  return {
    squared: one('linear', prediction, 'mse'),
    crossEntropy: one('sigmoid', Math.log(prediction / (1 - prediction)), 'bce'),
  };
}

export function LossDemo() {
  const [p, setP] = useState(0.6);
  const [t, setT] = useState(1);
  const l = lossesOf(Math.min(0.99, Math.max(0.01, p)), t);
  return (
    <div className="lv-viz" data-tour="loss-demo">
      <div className="lv-viz-title">
        <h4 style={{ margin: 0 }}>Try it: how far off is a prediction?</h4>
        <EngineBadge text="Losses computed by the engine" />
      </div>
      <p>
        The network produces a <strong>prediction</strong>. The <strong>target</strong> is the correct answer
        provided in the training data. The difference between them helps us measure how well the network is
        performing.
      </p>
      <div className="lv-grid-2 lv-sliders-lg">
        <div>
          <ValueSlider
            label="Prediction"
            value={p}
            min={0.01}
            max={0.99}
            step={0.01}
            onChange={(v) => {
              setP(v);
              signal('loss-moved');
            }}
            control="loss:prediction"
          />
          <Segmented
            legend="Target (correct answer)"
            options={[
              { value: 0, label: '0' },
              { value: 1, label: '1' },
            ]}
            value={t}
            onChange={(v) => {
              setT(v);
              signal('loss-moved');
            }}
            control="loss:target"
          />
        </div>
        <div aria-live="polite">
          <div
            className="lv-x4-gap"
            role="img"
            aria-label={`Prediction ${fmt(p)} and target ${t}; the gap is ${fmt(Math.abs(p - t))}.`}
          >
            <span
              className="lv-x4-gap-bar"
              style={{
                left: `calc(8px + ${Math.min(p, t)} * (100% - 16px))`,
                width: `calc(${Math.abs(p - t)} * (100% - 16px))`,
              }}
            />
            <span
              className="lv-x4-gap-pred"
              style={{ left: `calc(8px + ${p} * (100% - 16px))` }}
              title="prediction"
            />
            <span
              className="lv-x4-gap-target"
              style={{ left: `calc(8px + ${t} * (100% - 16px))` }}
              title="target"
            />
          </div>
          <p className="lv-small lv-muted" style={{ margin: 0 }}>
            ● prediction · ■ target · red: the gap
          </p>
          <dl className="lv-kv" data-value="losses">
            <dt>Squared error, (prediction − target)²</dt>
            <dd className="lv-mono" data-value="loss-squared">
              {fmt(l.squared, 3)}
            </dd>
            <dt>Cross-entropy (used in training)</dt>
            <dd className="lv-mono lv-x4-red-text" data-value="loss-ce">
              {fmt(l.crossEntropy, 3)}
            </dd>
          </dl>
        </div>
      </div>
      <p className="lv-small">
        Both are 0 when the prediction is exactly right and grow as it moves away, but they are{' '}
        <strong>different loss functions</strong> and give different numbers. Squared error is the easiest to
        picture. The training runs in this experiment use <strong>cross-entropy</strong>, which punishes a
        confident wrong prediction much more strongly: move the prediction towards the wrong end and compare.
      </p>
    </div>
  );
}

/** The learning rate: real full-batch steps from the same start, at three learning rates. */
export function LearningRateSteps({ arch, training }: { arch: Architecture; training: Training }) {
  const config = configFor(arch, training);
  const start = initialParams(config);
  const out = `L${arch.hidden.length + 1}.W`;
  const rows = [0.1, 1, 10].map((lr) => batchSteps(config, start, lr));
  const step = (r: BatchSteps) => r.firstStep[out][0];
  const maxStep = Math.max(...rows.map((r) => Math.abs(step(r))));
  const WORDS: Record<number, string> = {
    0.1: 'Small learning rate: small adjustments.',
    1: 'Suitable learning rate: adjustments that make useful progress.',
    10: 'Excessively large learning rate: adjustments may overshoot and make training unstable.',
  };
  const verdict = (r: BatchSteps) =>
    r.afterMany > r.before
      ? 'worse: overshooting'
      : r.before - r.afterMany < 0.05
        ? 'barely moved'
        : 'better';
  return (
    <div className="lv-viz" data-value="lr-steps">
      <div className="lv-viz-title">
        <h4 style={{ margin: 0 }}>Small, suitable and large steps</h4>
        <EngineBadge text="Real training steps" />
      </div>
      <p>
        The <strong>learning rate</strong> controls how large each parameter adjustment is during training.
        Picture walking towards a target: small steps get there slowly, sensible steps make progress, and huge
        steps jump past it.
      </p>
      <p className="lv-small">
        Here the untrained network takes real training steps on all four examples together, from the same
        starting values, with three learning rates. The average loss starts at{' '}
        <span className="lv-mono">{fmt(rows[0].before, 3)}</span>.
      </p>
      <div className="lv-table-wrap">
        <table className="lv-table lv-small">
          <thead>
            <tr>
              <th scope="col">Learning rate</th>
              <th scope="col">First step for the weight hidden 1 → output</th>
              <th scope="col">Average loss after 1 step</th>
              <th scope="col">After {rows[0].steps} steps</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.lr} data-lr={r.lr}>
                <th scope="row">{r.lr}</th>
                <td>
                  <span
                    className="lv-x4-stepbar"
                    style={{ width: `${(70 * Math.abs(step(r))) / (maxStep || 1)}%` }}
                  />{' '}
                  <span className="lv-mono">{signed(step(r), 3)}</span>
                </td>
                <td className="num">{fmt(r.afterOne, 3)}</td>
                <td className="num">
                  {fmt(r.afterMany, 3)} <span className="lv-muted">({verdict(r)})</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ul className="lv-small">
        {rows.map((r) => (
          <li key={r.lr}>{WORDS[r.lr]}</li>
        ))}
      </ul>
      <p className="lv-small">
        Every step is ten times larger than the one above it, because the learning rate multiplies the same
        gradient. A larger learning rate is therefore not automatically better: past a point the steps
        overshoot. Part 3 shows the full loss curves.
      </p>
    </div>
  );
}

const XOR = GATES.XOR.xs.map((x, i) => ({ x, y: GATES.XOR.ys[i] }));

/** An epoch: the four examples, one after another, then "epoch complete". */
export function EpochIntro() {
  const [at, setAt] = useState<number | null>(null);
  useEffect(() => {
    if (at === null || at >= 4) return;
    const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    const t = window.setTimeout(() => setAt(at + 1), reduce ? 50 : 650);
    return () => window.clearTimeout(t);
  }, [at]);
  return (
    <div className="lv-viz" data-value="epoch-intro">
      <h4>Epochs: one pass through all the examples</h4>
      <p>The training data are the four XOR examples. Watch the network process each of them once:</p>
      <ol className="lv-x4-examples" aria-live="polite">
        {XOR.map((e, i) => (
          <li key={i} data-state={at === null ? 'wait' : i < at ? 'done' : i === at ? 'now' : 'wait'}>
            ({e.x.join(', ')}) → {e.y}
          </li>
        ))}
      </ol>
      <div className="lv-row">
        <button
          type="button"
          className="lv-btn lv-btn-small"
          onClick={() => {
            setAt(0);
            signal('epoch-played');
          }}
          data-control="epoch:play"
        >
          {at === null ? '▶ Process the four examples' : '↻ Again'}
        </button>
        {at !== null && at >= 4 && (
          <span className="lv-small" data-value="epoch-complete">
            ✓ All four done: <strong>one epoch</strong> complete.
          </span>
        )}
      </div>
      <p className="lv-small">
        <strong>One epoch means the network has processed the entire training dataset once.</strong> Training
        repeats many epochs; the run in Part 4 uses {150} by default.
      </p>
    </div>
  );
}

/** Batches: how the four examples are grouped, and how many updates an epoch then holds. */
export function BatchIntro({ batchSize }: { batchSize: number }) {
  const [b, setB] = useState(batchSize);
  const groups = Array.from({ length: Math.ceil(4 / b) }, (_, k) => XOR.slice(k * b, k * b + b));
  return (
    <div className="lv-viz" data-value="batch-intro">
      <h4>Batches: examples processed together</h4>
      <p>
        <strong>
          A batch is a group of training examples processed together before the network updates its
          parameters.
        </strong>
      </p>
      <Segmented
        legend="Batch size"
        options={[4, 2, 1].map((v) => ({ value: v, label: String(v) }))}
        value={b}
        onChange={(v) => {
          setB(v);
          signal('batch-intro');
        }}
        control="batchintro"
      />
      <div className="lv-x4-flow" aria-label={`One epoch with batch size ${b}`}>
        {groups.map((g, k) => (
          <div key={k} className="lv-x4-flowitem">
            <div className="lv-batch-group">
              <span className="lv-small">Batch {k + 1}</span>
              {g.map((e) => (
                <span key={e.x.join()} className="lv-card-ex">
                  ({e.x.join(', ')}) → {e.y}
                </span>
              ))}
            </div>
            <span className="lv-x4-update-mark">→ update</span>
          </div>
        ))}
        <span className="lv-small">
          <strong>Epoch complete</strong>
        </span>
      </div>
      <table className="lv-table lv-small" style={{ marginTop: 'var(--lv-s3)' }}>
        <caption>For the four XOR examples</caption>
        <thead>
          <tr>
            <th scope="col">Batch size</th>
            <th scope="col">Batches per epoch</th>
            <th scope="col">Parameter updates per epoch</th>
          </tr>
        </thead>
        <tbody>
          {[4, 2, 1].map((v) => (
            <tr key={v} aria-current={v === b ? 'true' : undefined} data-batch={v}>
              <td className="num">{v}</td>
              <td className="num">{4 / v}</td>
              <td className="num">{4 / v}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="lv-small">
        The engine also shuffles the four examples at the start of every epoch, so the order (and which
        examples share a batch) can change from one epoch to the next.
      </p>
    </div>
  );
}
