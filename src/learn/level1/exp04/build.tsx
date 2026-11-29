/**
 * Experiment 04, Key Ideas and Part 1 (ADR-108): the network the learner will train, introduced before any control.
 *
 * The network is built by the engine's model builder from the learner's choices (`toConfig`), and every number
 * shown is an engine reading: the starting weights and biases from the seeded initialisation (`initialParams`), a
 * neuron's calculation and the network's predictions from probes. The recommended network (2 → 4 → 1, tanh hidden,
 * sigmoid output) is the default; other shapes are offered under "Change the network".
 */
import { useState } from 'react';
import type { TrainConfig } from '../../../core/engine/session';
import { buildModel, type Model } from '../../../core/layers/model';
import { EXP04_DEFAULTS, EXP04_LIMITS } from '../../../experiments/level1';
import { Disclosure, EngineBadge, ErrorNote, Segmented } from '../../components/ui';
import { fmt } from '../../format';
import { signal } from '../../signals';
import { initialParams, neuronCalc, predictionsWith } from './engineSteps';
import { ColourKey, columnName, Exp04Network, type EdgeRef, type NetHighlight } from './network';
import { paramCount, toConfig, type Architecture, type Training } from './parts';

export const RECOMMENDED: Architecture = { hidden: [4], activation: 'tanh' };
const isRecommended = (a: Architecture) =>
  a.hidden.length === 1 && a.hidden[0] === 4 && a.activation === 'tanh';
export const sizesOf = (a: Architecture) => [2, ...a.hidden, 1];

/** The example used throughout Parts 1–2: one XOR example. */
export const EXAMPLE = { x: [0, 1], target: 1 };

export const ACTIVATION_WORDS: Record<Architecture['activation'], { name: string; text: string }> = {
  relu: { name: 'ReLU', text: 'Negative values become zero. Positive values stay unchanged.' },
  sigmoid: {
    name: 'Sigmoid',
    text: 'Converts a value into a number between 0 and 1. This is useful when the network needs to produce a probability-like output.',
  },
  tanh: { name: 'Tanh', text: 'Converts a value into a number between −1 and 1.' },
};

export function configFor(a: Architecture, t: Training): TrainConfig {
  return toConfig(EXP04_DEFAULTS, a, t);
}

function model(a: Architecture): { model: Model | null; error: string | null } {
  try {
    return { model: buildModel(configFor(a, { lr: 1, batchSize: 2, epochs: 1 }).model), error: null };
  } catch (e) {
    return { model: null, error: e instanceof Error ? e.message : String(e) };
  }
}

/** Key Ideas: the network, with a flow you can step through, and one real prediction before training. */
export function KeyIdeasIllustration() {
  const [stage, setStage] = useState(0);
  const config = configFor(RECOMMENDED, { lr: 1, batchSize: 2, epochs: 1 });
  const params = initialParams(config);
  const pred = predictionsWith(config, params).find((p) => p.x.join() === EXAMPLE.x.join())!;
  const STAGES: { title: string; hi: NetHighlight | null; text: string }[] = [
    {
      title: 'Input values',
      hi: { column: 0 },
      text: 'Two numbers enter the network: one XOR example, here (0, 1).',
    },
    {
      title: 'Hidden layer',
      hi: { column: 1, edges: true },
      text: 'Each hidden neuron combines the two inputs, using the amber connections’ weights and its bias, and passes on one new value.',
    },
    {
      title: 'Output',
      hi: { column: 2, edges: true },
      text: 'The output neuron combines the hidden values into one number between 0 and 1.',
    },
    {
      title: 'Prediction',
      hi: { column: 2 },
      text: `That number is the network’s prediction: ${fmt(pred.prediction, 2)} for the input (0, 1).`,
    },
  ];
  const s = STAGES[stage];
  return (
    <div className="lv-panel lv-stack" style={{ marginTop: 'var(--lv-s3)' }} data-tour="key-network">
      <div className="lv-viz-title">
        <h3 style={{ margin: 0 }}>A small network: input → hidden layer → output → prediction</h3>
        <EngineBadge text="Live engine calculation" />
      </div>
      <Exp04Network
        sizes={sizesOf(RECOMMENDED)}
        highlight={{ ...s.hi, flow: 'forward' }}
        values={[EXAMPLE.x, null, stage >= 2 ? [pred.prediction] : null]}
      />
      <ColourKey />
      <ol className="lv-x4-flowsteps" aria-label="Follow the information">
        {STAGES.map((q, i) => (
          <li key={q.title} aria-current={i === stage ? 'step' : undefined}>
            <button
              type="button"
              className="lv-btn lv-btn-small"
              onClick={() => setStage(i)}
              data-control={`key:stage:${i}`}
            >
              {i + 1}. {q.title}
            </button>
          </li>
        ))}
      </ol>
      <p aria-live="polite" data-value="key-stage">
        {s.text}
      </p>
      <div className="lv-x4-example" data-value="key-prediction">
        <p>
          <strong>A prediction, for real.</strong> This network has not been trained yet. For one example:
        </p>
        <dl className="lv-kv">
          <dt>Input</dt>
          <dd className="lv-mono">(0, 1)</dd>
          <dt>Correct answer</dt>
          <dd className="lv-mono">1</dd>
          <dt>Network prediction</dt>
          <dd className="lv-mono">{fmt(pred.prediction, 2)}</dd>
        </dl>
        <p className="lv-small">
          The prediction is not yet close enough to the correct answer, 1. Training will change the network’s
          weights and biases so that it gets closer.
        </p>
      </div>
    </div>
  );
}

/** Part 1: the recommended network explained, then optional changes. */
export function ArchitectureBuilder({
  arch,
  setArch,
}: {
  arch: Architecture;
  setArch: (a: Architecture) => void;
}) {
  const { model: m, error } = model(arch);
  const config = configFor(arch, { lr: 1, batchSize: 2, epochs: 1 });
  const params = m ? initialParams(config) : null;
  const [edge, setEdge] = useState<EdgeRef | null>(null);
  const [focus, setFocus] = useState<'input' | 'hidden' | 'output'>('hidden');
  const sizes = sizesOf(arch);
  const last = sizes.length - 1;
  const change = (a: Architecture): void => {
    setArch(a);
    setEdge(null);
    signal('arch-changed');
    if (a.hidden.includes(1)) signal('arch:units-1');
  };
  const edgeWeight = (e: EdgeRef): number | null => {
    if (!params) return null;
    const W = params[`L${e.column}.W`];
    return W ? W[e.from * sizes[e.column] + e.to] : null;
  };
  const calc = m && params ? neuronCalc(config, params, EXAMPLE.x, 0) : null;
  const hi: NetHighlight =
    focus === 'input'
      ? { column: 0 }
      : focus === 'hidden'
        ? { column: 1, edges: true }
        : { column: last, edges: true };
  const LAYERS = {
    input:
      'Receives the information given to the network. In this experiment, the inputs are the two values of an XOR example.',
    hidden: 'Processes the input and creates intermediate values that help the network make its decision.',
    output: 'Produces the network’s final prediction.',
  };
  return (
    <div className="lv-stack" data-tour="architecture">
      <div className="lv-grid-main">
        <div className="lv-viz">
          {m && (
            <Exp04Network
              sizes={sizes}
              highlight={hi}
              onPickEdge={(e) => {
                setEdge(e);
                signal('edge-picked');
              }}
              picked={edge}
              caption="Choose a layer below, or choose any connection to see its weight."
            />
          )}
          {error && <ErrorNote title="This network cannot be built.">{error}</ErrorNote>}
          <div className="lv-x4-layers" role="group" aria-label="The three kinds of layer">
            {(['input', 'hidden', 'output'] as const).map((k) => (
              <button
                key={k}
                type="button"
                className={`lv-x4-layerbtn lv-x4-layerbtn-${k}`}
                aria-pressed={focus === k}
                onClick={() => setFocus(k)}
                data-control={`layer:${k}`}
              >
                {k === 'input' ? 'Input layer' : k === 'hidden' ? 'Hidden layer' : 'Output layer'}
              </button>
            ))}
          </div>
          <p aria-live="polite" data-value="layer-explanation">
            <strong>
              {focus === 'input' ? 'Input layer' : focus === 'hidden' ? 'Hidden layer' : 'Output layer'}:
            </strong>{' '}
            {LAYERS[focus]}
          </p>
          <p className="lv-small">
            Each connection carries information from one neuron to another. Every connection has a weight that
            controls how strongly that information influences the next neuron.
          </p>
          {edge && (
            <p className="lv-x4-amberbox" aria-live="polite" data-value="edge-weight">
              Connection from {columnName(edge.column - 1, sizes.length).toLowerCase()} neuron {edge.from + 1}{' '}
              to {columnName(edge.column, sizes.length).toLowerCase()} neuron {edge.to + 1}: starting weight{' '}
              <strong className="lv-mono">{fmt(edgeWeight(edge), 3)}</strong>. Training will change it.
            </p>
          )}
        </div>
        <div className="lv-stack">
          {calc && (
            <section className="lv-panel" aria-label="One neuron’s calculation" data-value="neuron-calc">
              <div className="lv-viz-title">
                <h4 style={{ margin: 0 }}>Inside one hidden neuron</h4>
                <EngineBadge text="Live engine calculation" />
              </div>
              <p className="lv-small">
                For the example (0, 1), hidden neuron 1 works exactly like the neurons of Experiment 01:
              </p>
              <ol className="lv-x4-calc">
                <li>
                  <strong>Multiply each input by its weight:</strong>{' '}
                  <span className="lv-mono">
                    0 × {fmt(calc.weights[0], 2)} = {fmt(calc.products[0], 2)}; 1 × {fmt(calc.weights[1], 2)}{' '}
                    = {fmt(calc.products[1], 2)}
                  </span>
                </li>
                <li>
                  <strong>Add them, and add the bias</strong> ({fmt(calc.bias, 2)}):{' '}
                  <span className="lv-mono">z = {fmt(calc.z, 2)}</span>
                </li>
                <li>
                  <strong>Apply the activation</strong> ({ACTIVATION_WORDS[arch.activation].name}):{' '}
                  <span className="lv-mono">{fmt(calc.a, 2)}</span>, the value passed to the next layer
                </li>
              </ol>
              <dl className="lv-kv lv-small">
                <dt>Weight</dt>
                <dd>controls the influence of an input.</dd>
                <dt>Bias</dt>
                <dd>shifts the neuron’s calculated value.</dd>
                <dt>Activation</dt>
                <dd>transforms the calculated value before it is passed forward.</dd>
              </dl>
              <p className="lv-small lv-muted">
                The starting weights are random numbers from a fixed seed, and the starting biases are 0.
              </p>
            </section>
          )}
          {m && <ParameterCount m={m} />}
        </div>
      </div>
      <Disclosure summary="Change the network (optional)">
        <ArchitectureControls arch={arch} change={change} />
      </Disclosure>
    </div>
  );
}

function ParameterCount({ m }: { m: Model }) {
  const neurons = m.layers.reduce((s, l) => s + l.outShape[0], 0) + m.config.inputShape[0];
  const connections = m.layers.reduce((s, l) => s + l.inShape[0] * l.outShape[0], 0);
  return (
    <section className="lv-panel" aria-label="Parameters" data-value="param-count">
      <h4 style={{ marginTop: 0 }}>How many numbers will training adjust?</h4>
      <p className="lv-small">
        The <strong className="lv-x4-amber-text">parameters</strong> are every weight and every bias. Each
        neuron after the inputs has one weight per incoming connection, plus one bias.
      </p>
      <ul className="lv-x4-params">
        {m.layers.map((l, i) => (
          <li key={l.name}>
            <strong>
              {i === m.layers.length - 1
                ? 'Output layer'
                : m.layers.length > 2
                  ? `Hidden layer ${i + 1}`
                  : 'Hidden layer'}
            </strong>
            : {l.outShape[0]} neuron{l.outShape[0] === 1 ? '' : 's'} × ({l.inShape[0]} weight
            {l.inShape[0] === 1 ? '' : 's'} + 1 bias) ={' '}
            <span className="lv-mono">{l.outShape[0] * (l.inShape[0] + 1)}</span>
          </li>
        ))}
      </ul>
      <p className="lv-bigvalue" style={{ fontSize: '1.2rem' }} data-value="param-total">
        {paramCount(m)} parameters
      </p>
      <p className="lv-small lv-muted" style={{ marginBottom: 0 }}>
        Not the same as neurons ({neurons}, inputs included) or connections ({connections}): the parameters
        are the {connections} connection weights plus {paramCount(m) - connections} biases.
      </p>
    </section>
  );
}

function ArchitectureControls({ arch, change }: { arch: Architecture; change: (a: Architecture) => void }) {
  return (
    <div className="lv-stack">
      <p className="lv-small">
        <strong>Recommended for a first run:</strong> one hidden layer of 4 neurons with Tanh (17 parameters).
        It learns XOR reliably with the recommended training settings.{' '}
        {!isRecommended(arch) && (
          <button
            type="button"
            className="lv-btn lv-btn-small"
            onClick={() => change(RECOMMENDED)}
            data-control="arch:recommended"
          >
            Back to the recommended network
          </button>
        )}
      </p>
      <Segmented
        legend="Hidden layers"
        options={EXP04_LIMITS.hiddenLayers.map((n) => ({ value: n, label: String(n) }))}
        value={arch.hidden.length}
        onChange={(n) =>
          change({ ...arch, hidden: Array.from({ length: n }, (_, k) => arch.hidden[k] ?? arch.hidden[0]) })
        }
        control="arch:layers"
      />
      <p className="lv-small lv-muted">
        More hidden layers let the network build values from values, but add parameters and can make training
        slower or less reliable.
      </p>
      {arch.hidden.map((u, k) => (
        <Segmented
          key={k}
          legend={`Neurons in hidden layer ${k + 1}`}
          options={EXP04_LIMITS.units.map((n) => ({ value: n, label: String(n) }))}
          value={u}
          onChange={(n) => change({ ...arch, hidden: arch.hidden.map((q, j) => (j === k ? n : q)) })}
          control={`arch:units:${k}`}
        />
      ))}
      <p className="lv-small lv-muted">
        More neurons give the network more ways to combine its inputs (more capacity) and more parameters.
        Very few neurons may not be enough for a pattern like XOR; train and see.
      </p>
      <Segmented
        legend="Activation in the hidden layers"
        options={EXP04_LIMITS.activations.map((a) => ({
          value: a as Architecture['activation'],
          label: ACTIVATION_WORDS[a as Architecture['activation']].name,
        }))}
        value={arch.activation}
        onChange={(a) => change({ ...arch, activation: a })}
        control="arch:activation"
      />
      <ul className="lv-small lv-x4-acts" data-value="activations">
        {(Object.keys(ACTIVATION_WORDS) as Architecture['activation'][]).map((k) => (
          <li key={k} aria-current={k === arch.activation ? 'true' : undefined}>
            <strong>{ACTIVATION_WORDS[k].name}</strong>: {ACTIVATION_WORDS[k].text}
          </li>
        ))}
      </ul>
      <p className="lv-small" data-value="activation-layers">
        The hidden layers use <strong>{ACTIVATION_WORDS[arch.activation].name}</strong>. The output layer
        always uses <strong>Sigmoid</strong>, so the prediction is a number between 0 and 1. The two do not
        have to be the same.
      </p>
    </div>
  );
}
