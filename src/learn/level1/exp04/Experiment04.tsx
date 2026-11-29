/**
 * Experiment 04 — Multilayer Perceptron: From Architecture to Training Trace (beginner-first redesign: ADR-108).
 *
 * The page follows the learner, not the engine: a concrete picture first, then the idea in plain words, then the
 * term, then the real calculation, then experimenting. Key Ideas and Part 1 show and explain the network (build.tsx);
 * Part 2 walks one real training step and introduces loss, learning rate, epoch and batch in that order
 * (learn.tsx); Part 3 compares real runs and sets up training (parts.tsx); Part 4 trains through the engine in the
 * worker, producing a real NPM trace, and reads it from epochs down to individual calculations (inspect.tsx, the
 * shared trace explorer with Experiment 04's wording).
 *
 * Recommended settings (2 → 4 → 1 tanh, learning rate 1, batch size 2, 150 epochs, seed 3) were checked on the
 * engine: loss 0.680 → 0.0094, 4 of 4 correct, and all of seeds 1–10 reach 4 of 4 (tests/unit/level1-exp04.test.ts).
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { EXP04_DEFAULTS, EXP04_LIMITS, level1ById } from '../../../experiments/level1';
import { ExperimentLayout } from '../../components/ExperimentLayout';
import type { LiveQuestion } from '../../components/KnowledgeCheck';
import { ErrorNote, Segmented } from '../../components/ui';
import { fmt, pct } from '../../format';
import { signal, useSignals } from '../../signals';
import { useRun } from '../../trace/store';
import { TraceExplorer } from '../../trace/TraceExplorer';
import { TrainingOverview } from '../../trace/TrainingOverview';
import { TraceWordingProvider } from '../../trace/wording';
import { ArchitectureBuilder, KeyIdeasIllustration, RECOMMENDED } from './build';
import { FinalResult, Reflection, TraceNetwork, WeightFollower } from './inspect';
import { BatchIntro, EpochIntro, LearningLoop, LearningRateSteps, LossDemo } from './learn';
import { EpochsAndBatches, LearningRateCompare, toConfig, type Architecture, type Training } from './parts';
import { EXP04_WORDING } from './traceWording';

const EXP = level1ById('04')!;

const defaultArch = (): Architecture => {
  const hidden = EXP04_DEFAULTS.model.layers.slice(0, -1);
  return {
    hidden: hidden.map((l) => (l.type === 'dense' ? l.units : 4)),
    activation: (hidden[0]?.type === 'dense' ? hidden[0].activation : 'tanh') as Architecture['activation'],
  };
};
const defaultTraining = (): Training => ({
  lr: EXP04_DEFAULTS.optimizer.lr,
  batchSize: EXP04_DEFAULTS.batchSize,
  epochs: EXP04_DEFAULTS.epochs,
});

export const describeArch = (a: Architecture): string => `2 → ${a.hidden.join(' → ')} → 1, ${a.activation}`;

const SETTING_WORDS = {
  lr: {
    0.1: 'small: slow, steady progress',
    1: 'recommended: learns XOR reliably',
    10: 'too large: training becomes unstable',
  } as Record<number, string>,
  batch: {
    1: '4 updates per epoch',
    2: 'recommended: 2 updates per epoch',
    4: '1 update per epoch',
  } as Record<number, string>,
  epochs: { 50: 'short', 150: 'recommended', 300: 'long' } as Record<number, string>,
};

function RunsSoFar() {
  const runs = useRun((s) => s.runs);
  if (runs.length < 1) return null;
  return (
    <div className="lv-table-wrap">
      <table className="lv-table">
        <caption>Runs so far: compare their outcomes</caption>
        <thead>
          <tr>
            <th scope="col">Run</th>
            <th scope="col">Network</th>
            <th scope="col">Learning rate</th>
            <th scope="col">Batch size</th>
            <th scope="col">Epochs</th>
            <th scope="col">Final loss</th>
            <th scope="col">Correct at the end</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.run}>
              <td className="num">{r.run}</td>
              <td>{r.label}</td>
              <td className="num">{r.config.optimizer.lr}</td>
              <td className="num">{r.config.batchSize}</td>
              <td className="num">{r.config.epochs}</td>
              <td className="num">{fmt(r.finalLoss, 4)}</td>
              <td className="num">
                {r.finalAccuracy === null
                  ? '—'
                  : `${pct(r.finalAccuracy)} (${Math.round(r.finalAccuracy * 4)} of 4)`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const sameArch = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);

export function Experiment04() {
  const [arch, setArch] = useState<Architecture>(defaultArch);
  const [training, setTraining] = useState<Training>(defaultTraining);
  const config = useMemo(() => toConfig(EXP04_DEFAULTS, arch, training), [arch, training]);
  const status = useRun((s) => s.status);
  const error = useRun((s) => s.error);
  const trained = useRun((s) => s.config);
  const run = useRun((s) => s.run);
  const runs = useRun((s) => s.runs);
  const epochs = useRun((s) => s.epochs);
  const epochView = useRun((s) => s.epochView);
  const exec = useRun((s) => s.exec);
  const train = useRun((s) => s.train);
  const dispose = useRun((s) => s.dispose);
  useEffect(() => () => dispose(), [dispose]);
  const stale = !!trained && JSON.stringify(trained) !== JSON.stringify(config);

  // Exploration: a 1-neuron network and the recommended one have both been trained.
  useEffect(() => {
    const hidden = (r: (typeof runs)[number]) =>
      r.config.model.layers.slice(0, -1).map((l) => (l.type === 'dense' ? l.units : 0));
    const small = runs.some((r) => hidden(r).includes(1));
    const rec = runs.some((r) => sameArch(hidden(r), RECOMMENDED.hidden));
    if (small && rec) signal('small-compared');
  }, [runs]);
  // Exploration: with a batch-size-1 run, an epoch was opened; at the calculation level, one was inspected.
  const opsMode = useRef(false);
  useSignals((name) => {
    if (name === 'epoch-selected' && trained?.batchSize === 1) signal('batch1-epoch-opened');
    if (name.startsWith('detail:')) opsMode.current = name === 'detail:operation';
  });
  const curKind = exec?.current?.kind;
  useEffect(() => {
    if (
      opsMode.current &&
      curKind &&
      /^(MATMUL|ADD_BIAS|ACTIVATE|COMPUTE_LOSS|GRAD_[A-Z_]+|COMPUTE_UPDATE|APPLY_UPDATE)$/.test(curKind)
    )
      signal('op-inspected');
  }, [curKind, exec?.cursor]);

  // The first epoch's real order, kept per run once the explorer has read epoch 1.
  const order = useRef<{ run: number; epoch: number[]; batches: number[][] } | null>(null);
  if (epochView?.epoch === 0 && order.current?.run !== run) {
    const begin = epochView.instructions.find((i) => i.kind === 'EPOCH_BEGIN');
    const batches = epochView.instructions
      .filter((i) => i.kind === 'BATCH_BEGIN')
      .map((i) => Array.from(i.results.indices.data));
    if (begin) order.current = { run, epoch: Array.from(begin.results.order.data), batches };
  }
  const shownOrder =
    order.current && order.current.run === run && trained && trained.batchSize === training.batchSize
      ? order.current
      : null;

  const live = useMemo<LiveQuestion[]>(() => {
    const B = training.batchSize;
    const n = Math.ceil(4 / B);
    const recorded = shownOrder ? shownOrder.batches.length : null;
    const qs: LiveQuestion[] = [
      {
        id: 'm-live-batches',
        live: true,
        kind: 'predict',
        prompt: `Your settings use batch size ${B}. With the 4 XOR examples, how many parameter updates does one epoch contain?`,
        options: [...new Set([1, 2, 4, n])]
          .sort((a, b) => a - b)
          .map((k) => ({
            text: String(k),
            correct: k === n,
            feedback:
              `${k === n ? 'Right.' : 'Not quite.'} 4 examples in groups of ${B} make ${n} batch${n === 1 ? '' : 'es'}, and the parameters are updated once per batch, so ${n} update${n === 1 ? '' : 's'} per epoch.` +
              (recorded !== null
                ? ` Your recorded run ${run} confirms it: its first epoch has ${recorded} batches.`
                : ''),
          })),
      },
    ];
    if (epochs.length && trained) {
      const first = epochs[0].evalLoss;
      const last = epochs[epochs.length - 1].evalLoss;
      const verdict = !Number.isFinite(last)
        ? 'higher'
        : Math.abs(last - first) <= 0.01 * Math.abs(first)
          ? 'same'
          : last < first
            ? 'lower'
            : 'higher';
      qs.push({
        id: 'm-live-run',
        live: true,
        kind: 'scenario',
        prompt: `Look at the loss chart of your run ${run}. Compared with after epoch 1, the loss at the end of the run is…`,
        options: [
          ['lower', 'lower'],
          ['about the same (within 1 %)', 'same'],
          ['higher', 'higher'],
        ].map(([text, v]) => ({
          text,
          correct: v === verdict,
          feedback: `${v === verdict ? 'Right.' : 'Not quite.'} In run ${run} the loss after epoch 1 was ${fmt(first, 4)} and at the end ${fmt(last, 4)}. ${verdict === 'lower' ? 'Training made the predictions better.' : 'This run did not improve its predictions. Try the recommended settings and compare.'}`,
        })),
      });
    } else {
      qs.push({
        id: 'm-live-run',
        live: true,
        kind: 'scenario',
        prompt: 'Compared with after epoch 1, is the loss at the end of your run lower, the same or higher?',
        options: [
          { text: 'lower', feedback: '' },
          { text: 'about the same', feedback: '' },
          { text: 'higher', feedback: '' },
        ],
        unavailable: 'Train the network in Part 4 first. This question is about your own run.',
      });
    }
    return qs;
  }, [training.batchSize, epochs, trained, run, shownOrder]);

  const explain = (id: string) => {
    const lastRuns = runs.slice(-4);
    switch (id) {
      case 'tiny':
      case 'lr':
        return lastRuns.length ? (
          <ul className="lv-p2-summary">
            {lastRuns.map((r) => (
              <li key={r.run}>
                Run {r.run} ({r.label}, learning rate {r.config.optimizer.lr}): final loss{' '}
                {fmt(r.finalLoss, 4)},{' '}
                {r.finalAccuracy === null ? '—' : `${Math.round(r.finalAccuracy * 4)} of 4 correct`}
              </li>
            ))}
          </ul>
        ) : null;
      case 'batch':
        return trained ? (
          <p>
            Your run {run} uses batch size {trained.batchSize}: {Math.ceil(4 / trained.batchSize)} batches, so{' '}
            {Math.ceil(4 / trained.batchSize)} updates, in every epoch.
          </p>
        ) : null;
      default:
        return null;
    }
  };

  return (
    <TraceWordingProvider value={EXP04_WORDING}>
      <ExperimentLayout
        exp={EXP}
        intro={
          <div className="lv-n1-intro">
            <p className="lv-lede">
              A neural network learns by looking at examples and adjusting the numbers inside it. In this
              experiment, you’ll build a small network, see how it makes predictions, and watch how training
              improves those predictions. Finally, you’ll explore the actual record of its calculations, one
              step at a time.
            </p>
          </div>
        }
        primerDemo={<KeyIdeasIllustration />}
        liveQuestions={live}
        explain={explain}
      >
        <section className="lv-part" aria-labelledby="lv-m1">
          <p className="lv-part-kicker">Part 1</p>
          <h3 id="lv-m1">Build a network</h3>
          <p className="lv-muted">
            Start with the recommended network: two inputs, one hidden layer of four neurons, and one output.
            Every neuron in one layer is connected to every neuron in the next.
          </p>
          <ArchitectureBuilder arch={arch} setArch={setArch} />
        </section>

        <section className="lv-part" aria-labelledby="lv-m2">
          <p className="lv-part-kicker">Part 2</p>
          <h3 id="lv-m2">How a network learns</h3>
          <p className="lv-muted">
            A new network starts with random weights, so its predictions are poor. Watch it learn from one
            example first; the words for what happens come afterwards.
          </p>
          <div className="lv-stack">
            <LearningLoop arch={arch} training={training} />
            <LossDemo />
            <LearningRateSteps arch={arch} training={training} />
            <EpochIntro />
            <BatchIntro batchSize={training.batchSize} />
          </div>
        </section>

        <section className="lv-part" aria-labelledby="lv-m3">
          <p className="lv-part-kicker">Part 3</p>
          <h3 id="lv-m3">Understanding training behaviour</h3>
          <div className="lv-stack">
            <LearningRateCompare base={EXP04_DEFAULTS} arch={arch} training={training} />
            <section className="lv-panel" aria-label="Your training settings" data-tour="settings">
              <h4>Your training settings</h4>
              <p className="lv-small">
                The recommended settings learn XOR reliably: they were checked on the engine with ten
                different starting seeds. Change them to explore.
              </p>
              <div
                className="lv-grid-2"
                style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))' }}
              >
                <div>
                  <Segmented
                    legend="Learning rate"
                    options={EXP04_LIMITS.learningRates.map((v) => ({ value: v, label: String(v) }))}
                    value={training.lr}
                    onChange={(lr) => {
                      setTraining({ ...training, lr });
                      signal(`train:lr-${lr}`);
                    }}
                    control="train:lr"
                  />
                  <p className="lv-small lv-muted">
                    How large each update is. {training.lr}: {SETTING_WORDS.lr[training.lr]}.
                  </p>
                </div>
                <div>
                  <Segmented
                    legend="Batch size"
                    options={EXP04_LIMITS.batchSizes.map((v) => ({ value: v, label: String(v) }))}
                    value={training.batchSize}
                    onChange={(batchSize) => setTraining({ ...training, batchSize })}
                    control="train:batch"
                  />
                  <p className="lv-small lv-muted">
                    Examples per update. {training.batchSize}: {SETTING_WORDS.batch[training.batchSize]}.
                  </p>
                </div>
                <div>
                  <Segmented
                    legend="Epochs"
                    options={EXP04_LIMITS.epochs.map((v) => ({ value: v, label: String(v) }))}
                    value={training.epochs}
                    onChange={(e) => setTraining({ ...training, epochs: e })}
                    control="train:epochs"
                  />
                  <p className="lv-small lv-muted">
                    Passes through the four examples. {training.epochs}:{' '}
                    {SETTING_WORDS.epochs[training.epochs]}.
                  </p>
                </div>
              </div>
              <p className="lv-small lv-muted" style={{ marginBottom: 0 }}>
                The starting values come from a fixed seed ({EXP04_DEFAULTS.seed}), so the same settings
                always give exactly the same run.
              </p>
            </section>
            <EpochsAndBatches batchSize={training.batchSize} order={shownOrder} />
          </div>
        </section>

        <section className="lv-part" aria-labelledby="lv-m4">
          <p className="lv-part-kicker">Part 4</p>
          <h3 id="lv-m4">Train it, then inspect what happened</h3>
          <p>
            The network will train using the settings you selected. Every time it processes an example or
            batch, it performs calculations and may adjust its parameters. DL-VizLab records these operations
            so you can inspect what happened later.
          </p>
          <div className="lv-row" style={{ margin: 'var(--lv-s4) 0' }}>
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              onClick={() => void train(config, describeArch(arch))}
              disabled={status === 'training'}
              data-tour="train-button"
              data-control="train"
            >
              {status === 'training'
                ? 'Training…'
                : run
                  ? 'Train again with these settings'
                  : 'Train the network'}
            </button>
            <span className="lv-small lv-muted" aria-live="polite">
              {status === 'training'
                ? `Training ${describeArch(arch)} for ${training.epochs} epochs…`
                : status === 'ready'
                  ? `Run ${run} recorded.`
                  : `Network ${describeArch(arch)} · learning rate ${training.lr} · batch size ${training.batchSize} · ${training.epochs} epochs`}
            </span>
          </div>
          {status === 'error' && (
            <ErrorNote title="Training did not complete.">
              <p>{error}</p>
              <button
                type="button"
                className="lv-btn lv-btn-small"
                onClick={() => void train(config, describeArch(arch))}
              >
                Try again
              </button>
            </ErrorNote>
          )}
          {status !== 'error' && trained && (
            <div className="lv-stack">
              <h4 style={{ marginBottom: 0 }}>1 · The overall progress</h4>
              <p className="lv-small" style={{ marginTop: 0 }}>
                The chart shows the loss after each epoch. The solid part is what has happened up to your
                current position in the record (the orange dot is the current epoch); the dashed grey part is
                the rest of the run. A falling curve means the predictions are getting closer to the correct
                answers.
              </p>
              <TrainingOverview />
              <FinalResult />
              <h4 style={{ marginBottom: 0 }}>2 · The record of the run</h4>
              <p className="lv-small" style={{ marginTop: 0 }}>
                A training trace is a recorded sequence of the calculations performed during a training run.
                It lets us inspect what happened, in what order, and with which values. Read it at three
                levels:
              </p>
              <ol className="lv-x4-levels">
                <li>
                  <strong>Epoch</strong>: what happened during one complete pass through the training dataset?
                  Choose a bar below.
                </li>
                <li>
                  <strong>Batch and example</strong>: which examples were processed together, and when were
                  the parameters updated? Open an epoch in the tree, or step by batch or example.
                </li>
                <li>
                  <strong>Individual calculations</strong>: what multiplication, addition, activation,
                  gradient calculation or parameter update actually took place? Choose “Individual
                  calculations”.
                </li>
              </ol>
              <p className="lv-small">
                <strong>Forward pass</strong>: information moves from the inputs through the hidden layers to
                produce a prediction. <strong>Backward pass</strong>: the network uses the prediction error to
                calculate how its parameters contributed to that error; these calculations help determine how
                the parameters should change. The record holds both, for every example of every epoch.
              </p>
              <p className="lv-small lv-muted">
                The controls: <strong>Start</strong> and <strong>End</strong> jump to either end of the
                record; <strong>Previous</strong> and <strong>Next</strong> move one step of the chosen size;{' '}
                <strong>Watch</strong> steps forward on its own; the slider moves anywhere in the training
                record.
              </p>
              <TraceExplorer stale={stale} aside={<TraceNetwork />} />
              <WeightFollower />
              <RunsSoFar />
            </div>
          )}
          <div style={{ marginTop: 'var(--lv-s5)' }}>
            <Reflection />
          </div>
        </section>
      </ExperimentLayout>
    </TraceWordingProvider>
  );
}
