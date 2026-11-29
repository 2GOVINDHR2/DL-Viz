/**
 * Experiment 04 helpers and Part 3 (ADR-108): the training configuration from the learner's choices, the parameter
 * count, the learning-rate comparison (three real runs from the same seed) and the epoch-and-batch flow (the real
 * order once a run is recorded). Key Ideas and Part 1 are in build.tsx, Part 2 in learn.tsx.
 */
import { scaleLinear } from 'd3-scale';
import { line } from 'd3-shape';
import { useState } from 'react';
import type { ComparedRun } from '../../../core/engine/protocol';
import type { TrainConfig } from '../../../core/engine/session';
import type { Model } from '../../../core/layers/model';
import { EXP04_LIMITS } from '../../../experiments/level1';
import { DemoBadge, EngineBadge, ErrorNote } from '../../components/ui';
import { probe } from '../../engine/probe';
import { fmt } from '../../format';
import { signal } from '../../signals';
import { createEngine } from '../../trace/engine';
import { DATASET } from '../../trace/store';

export interface Architecture {
  hidden: number[];
  activation: 'tanh' | 'relu' | 'sigmoid';
}

export interface Training {
  lr: number;
  batchSize: number;
  epochs: number;
}

/** The real training configuration for an architecture and training settings (seed and loss fixed, ADR-084). */
export function toConfig(base: TrainConfig, a: Architecture, t: Training): TrainConfig {
  return {
    ...base,
    batchSize: t.batchSize,
    epochs: t.epochs,
    optimizer: { type: 'sgd', lr: t.lr },
    model: {
      inputShape: [2],
      layers: [
        ...a.hidden.map((units) => ({ type: 'dense' as const, units, activation: a.activation })),
        { type: 'dense' as const, units: 1, activation: 'sigmoid' as const },
      ],
    },
  };
}

export function paramCount(m: Model): number {
  return m.params.reduce((s, p) => s + p.shape.reduce((a, b) => a * b, 1), 0);
}

/** The loss of one prediction against one target, computed by the engine's squared-error loss. */
export function lossOf(prediction: number, target: number): number {
  const r = probe({
    model: { inputShape: [1], layers: [{ type: 'dense', units: 1, activation: 'linear' }] },
    params: { 'L1.W': [0], 'L1.b': [prediction] },
    xs: [[0]],
    ys: [[target]],
    loss: 'mse',
  });
  return r.examples[0].loss!;
}

function Sparkline({ run, max }: { run: ComparedRun; max: number }) {
  const W = 220;
  const H = 90;
  const sx = scaleLinear()
    .domain([0, Math.max(1, run.losses.length - 1)])
    .range([6, W - 6]);
  const sy = scaleLinear()
    .domain([0, max])
    .range([H - 6, 6])
    .clamp(true);
  const d = line<number>()
    .x((_, i) => sx(i))
    .y((v) => sy(Number.isFinite(v) ? v : max))(run.losses);
  const ups = run.losses.slice(1).filter((v, i) => v > run.losses[i]).length;
  return (
    <figure style={{ margin: 0 }} className="lv-panel">
      <figcaption style={{ fontWeight: 600 }}>
        Learning rate {run.lr}
        <span className="lv-small lv-muted">
          {' '}
          · {run.lr < 1 ? 'small' : run.lr === 1 ? 'suitable (recommended)' : 'large'}
        </span>
      </figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Loss per epoch with learning rate ${run.lr}: starts at ${fmt(run.losses[0], 3)}, ends at ${fmt(run.losses.at(-1), 3)}; it went up in ${ups} of ${run.losses.length - 1} epochs.`}
      >
        <rect x={0} y={0} width={W} height={H} fill="var(--lv-surface-2)" rx={6} />
        <path d={d ?? ''} className="lv-curve" />
      </svg>
      <p className="lv-small" style={{ margin: '6px 0 0' }}>
        ends at <span className="lv-mono">{fmt(run.losses.at(-1), 3)}</span> · went up in{' '}
        <span className="lv-mono">{ups}</span> of {run.losses.length - 1} epochs
        {run.diverged ? ' · stopped: the values blew up' : ''}
      </p>
    </figure>
  );
}

export function LearningRateCompare({
  base,
  arch,
  training,
}: {
  base: TrainConfig;
  arch: Architecture;
  training: Training;
}) {
  const [runs, setRuns] = useState<ComparedRun[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const compare = async (): Promise<void> => {
    setBusy(true);
    setError(null);
    const eng = createEngine();
    try {
      const configs = EXP04_LIMITS.learningRates.map((lr) =>
        toConfig(base, arch, { ...training, lr, epochs: 100 }),
      );
      const r = await eng.request<'compareRuns'>({ op: 'compareRuns', configs, dataset: DATASET });
      setRuns(r.runs);
      signal('lr-compared');
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      eng.dispose();
      setBusy(false);
    }
  };
  const max = runs ? Math.max(...runs.flatMap((r) => r.losses.filter(Number.isFinite))) * 1.05 || 1 : 1;
  return (
    <div className="lv-viz">
      <div className="lv-viz-title">
        <h4 style={{ margin: 0 }}>Small, moderate and large steps</h4>
        {runs && <EngineBadge text="Three real training runs" />}
      </div>
      <p>
        The learning rate determines the size of each parameter update. A learning rate that is too small may
        make learning slow. A rate that is too large may cause the network to overshoot and behave unstably.
      </p>
      <p className="lv-small lv-muted">
        Train your network three times, for 100 epochs each, with learning rates 0.1, 1 and 10. All three runs
        use the same four examples, the same starting values (seed {base.seed}), the same loss (cross-entropy)
        and the same batch size ({training.batchSize}); only the learning rate differs.
      </p>
      <button
        type="button"
        className="lv-btn"
        onClick={() => void compare()}
        disabled={busy}
        data-control="lr:compare"
      >
        {busy
          ? 'Training three networks…'
          : runs
            ? 'Compare again with the current network'
            : 'Compare three learning rates'}
      </button>
      {error && <ErrorNote title="The comparison failed.">{error}</ErrorNote>}
      {runs && (
        <>
          <div
            className="lv-grid-2"
            style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', marginTop: 'var(--lv-s4)' }}
          >
            {runs.map((r) => (
              <Sparkline key={r.lr} run={r} max={max} />
            ))}
          </div>
          <p className="lv-small" style={{ marginTop: 'var(--lv-s3)' }} data-value="lr-why">
            Each curve is the recorded loss after every epoch, on the same vertical scale.{' '}
            {(() => {
              const [small, mid, big] = runs;
              const end = (r: ComparedRun) => r.losses.at(-1)!;
              return (
                <>
                  With 0.1 the loss ends at {fmt(end(small), 3)}: each step is tiny, so after 100 epochs the
                  network has only begun to learn. With 1 it ends at {fmt(end(mid), 3)}. With 10 it ends at{' '}
                  {fmt(end(big), 3)}
                  {end(big) > end(mid)
                    ? ': the steps were so large that the network overshot and got stuck giving confident wrong answers, where the loss stops changing.'
                    : '.'}
                </>
              );
            })()}
          </p>
        </>
      )}
    </div>
  );
}

export function EpochsAndBatches({
  batchSize,
  order,
}: {
  batchSize: number;
  order: { epoch: number[]; batches: number[][] } | null;
}) {
  const examples = [
    [0, 0, 0],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
  ];
  const groups: number[][] =
    order?.batches ??
    Array.from({ length: Math.ceil(4 / batchSize) }, (_, b) =>
      [0, 1, 2, 3].slice(b * batchSize, b * batchSize + batchSize),
    );
  return (
    <div className="lv-viz">
      <div className="lv-viz-title">
        <h4 style={{ margin: 0 }}>Epochs and batches</h4>
        {order ? (
          <EngineBadge text="Order read from the recorded run" />
        ) : (
          <DemoBadge text="Before training: the grouping only" />
        )}
      </div>
      <p>
        With your batch size of <strong>{batchSize}</strong>, one epoch goes like this: the dataset is split
        into batches, the network processes a batch, updates its parameters once, then moves on to the next
        batch.
      </p>
      <div
        className="lv-x4-flow"
        aria-label={`One epoch: ${groups.length} batch${groups.length === 1 ? '' : 'es'} of up to ${batchSize}, ${groups.length} update${groups.length === 1 ? '' : 's'}`}
        data-value="epoch-flow"
      >
        <span className="lv-small">Dataset (4 examples) →</span>
        {groups.map((g, b) => (
          <div key={b} className="lv-x4-flowitem">
            <div className="lv-batch-group">
              <span className="lv-small">Batch {b + 1}</span>
              {g.map((i) => (
                <span key={i} className="lv-card-ex">
                  ({examples[i][0]}, {examples[i][1]}) → {examples[i][2]}
                </span>
              ))}
            </div>
            <span className="lv-x4-update-mark">→ update {b + 1}</span>
          </div>
        ))}
        <span className="lv-small">
          <strong>→ epoch complete</strong>
        </span>
      </div>
      <p data-value="updates-per-epoch">
        <strong>
          {groups.length} batch{groups.length === 1 ? '' : 'es'}, so {groups.length} parameter update
          {groups.length === 1 ? '' : 's'} per epoch.
        </strong>
      </p>
      <p className="lv-small lv-muted" style={{ marginTop: 'var(--lv-s3)', marginBottom: 0 }}>
        {order
          ? `In the first epoch of your run the engine shuffled the examples into this order. Each epoch has ${groups.length} batch${groups.length === 1 ? '' : 'es'}, so ${groups.length} update${groups.length === 1 ? '' : 's'}.`
          : `With batch size ${batchSize}, one epoch has ${groups.length} batch${groups.length === 1 ? '' : 'es'}. The engine also shuffles the order every epoch. After training, this shows the order it actually used.`}
      </p>
    </div>
  );
}
