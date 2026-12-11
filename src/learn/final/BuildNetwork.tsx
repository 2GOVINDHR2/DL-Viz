/**
 * The final curriculum experiment: build and train your own neural network (ADR-136, redesigned in ADR-137).
 *
 * Two slides of one open experiment: choose a pattern (`Patterns`), then build a network and watch what it predicts.
 * Everything shown comes from the learner's own network in the engine (`net.ts`):
 *   - a new or changed architecture is a fresh engine session with fresh random parameters, and the chart shows that
 *     network's actual initial predictions — nothing is trained until the learner presses Train;
 *   - training runs the engine's real updates a few per animation frame, within a time budget, so the page stays
 *     responsive; one press is one bounded session, and the learner can always continue the same network;
 *   - when an attempt is replaced by a new one, it is kept (its predictions and boundary) for a side-by-side
 *     comparison on the same points;
 *   - test points and new points are predictions of the current network only: never added to the training points.
 * What the page says after training comes from `feedback.ts`, read from evidence about the actual run.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Chart, Legend, groupOf, sureness, type Probe } from './Chart';
import { NetDiagram } from './NetDiagram';
import { Patterns, Preview } from './Patterns';
import { afterTraining, compare, describeNet, type Comparison, type Feedback } from './feedback';
import {
  DATASETS,
  Experiment,
  STEP_SIZES,
  Stopper,
  ambiguous,
  canChange,
  paramCount,
  points,
  unseen,
  type Change,
  type DatasetId,
  type Grid,
  type Outcome,
  type StepId,
  type XY,
} from './net';
import '../learning/learning.css';
import '../page22/page22.css';
import '../page21/page21.css';
import './final.css';

/** Grid cells per side for the predicted regions and the boundary: a little coarser for large networks, whose
 * predictions over the grid cost more (the regions are drawn smoothed either way). */
export const resFor = (hidden: number[]): number => (paramCount(hidden) > 1200 ? 32 : 44);
/** Milliseconds of training per animation frame. */
const BUDGET = 12;
/** Test points the learner can place at once. */
const MAX_TESTS = 12;
const DEFAULT_HIDDEN = [4];

type Phase = 'ready' | 'training' | 'paused' | Outcome;

/** A finished attempt, kept for comparison: its network, predictions and boundary. */
interface Snapshot {
  dataset: DatasetId;
  hidden: number[];
  grid: Grid;
  wrong: number[];
  updates: number;
}

/** Hints shown once, the first time a control is used (ADR-137 "explain at the point of use"). */
const HINTS = {
  neurons:
    'Neurons give the network flexibility: each one adds a simple piece the boundary can be built from. More neurons, more pieces.',
  layers: 'Layers stack: a new layer combines the shapes made by the layer before it into more complex ones.',
  continue: 'Continue training keeps this same network learning from where it stopped — nothing is reset.',
  restart:
    'Start over keeps your network’s structure but gives it new random starting connections. Your last result is kept for comparison.',
  test: 'Click anywhere on the chart (or focus it and use the arrow keys and Enter) to place a point. Your trained network predicts its group. Your points are never added to the training points.',
  unseen:
    'These new points come from the same pattern, but your network has never seen them: they show whether it learned the pattern or just these particular points.',
  compare: 'Your previous attempt and this one, on exactly the same points and scale.',
} as const;
type HintId = keyof typeof HINTS;

/** A first-use hint, shown next to the control it explains. */
function HintLine({ hint, where }: { hint: HintId | null; where: HintId[] }) {
  const on = hint !== null && where.includes(hint);
  return (
    <p
      className="fx-hint"
      aria-live="polite"
      data-value="fx-hint"
      data-hint={on ? hint : undefined}
      hidden={!on}
    >
      {on ? HINTS[hint] : ''}
    </p>
  );
}

function useWide(query: string): boolean {
  const get = () =>
    typeof window !== 'undefined' && window.matchMedia ? window.matchMedia(query).matches : true;
  const [wide, setWide] = useState(get);
  useEffect(() => {
    const mq = window.matchMedia?.(query);
    if (!mq) return;
    const on = () => setWide(mq.matches);
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, [query]);
  return wide;
}

export function BuildNetwork() {
  const [slide, setSlide] = useState<'choose' | 'build'>('choose');
  const [dataset, setDataset] = useState<DatasetId | null>(null);
  const [hidden, setHidden] = useState<number[]>(DEFAULT_HIDDEN);
  const [step, setStep] = useState<StepId>('balanced');
  const seedRef = useRef(0);
  const expRef = useRef<Experiment | null>(null);
  const stopperRef = useRef(new Stopper());
  const sessionRef = useRef({ startWrong: 0, startLoss: 0, continued: false });
  const [phase, setPhase] = useState<Phase>('ready');
  const [grid, setGrid] = useState<Grid | null>(null);
  const [wrong, setWrong] = useState<number[]>([]);
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const [comparison, setComparison] = useState<Comparison | null>(null);
  /** Whether the message leads with the comparison (a new attempt) or the session's own result (continued). */
  const [lead, setLead] = useState<'compare' | 'result'>('result');
  const [previous, setPrevious] = useState<Snapshot | null>(null);
  const [comparing, setComparing] = useState(false);
  const [showing, setShowing] = useState<'previous' | 'current'>('current');
  const [testing, setTesting] = useState(false);
  const [tests, setTests] = useState<XY[]>([]);
  const [unseenRound, setUnseenRound] = useState<number | null>(null);
  const [limitNote, setLimitNote] = useState('');
  const [hint, setHint] = useState<HintId | null>(null);
  const seen = useRef(new Set<HintId>());
  const frame = useRef<number | null>(null);
  const wide = useWide('(min-width: 1200px)');

  const showHint = (h: HintId) => {
    if (seen.current.has(h)) return;
    seen.current.add(h);
    setHint(h);
  };

  const halt = useCallback(() => {
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    frame.current = null;
  }, []);
  useEffect(() => halt, [halt]);

  /** Keep the current attempt for comparison, if it was trained. */
  const keep = () => {
    const e = expRef.current;
    if (e && e.status.updates > 0 && grid)
      setPrevious({
        dataset: e.dataset,
        hidden: e.hidden,
        grid,
        wrong: e.status.wrong,
        updates: e.status.updates,
      });
  };

  /** A fresh network (new random starting connections) for this dataset and architecture: its initial predictions. */
  const fresh = (d: DatasetId, h: number[], s: StepId) => {
    halt();
    seedRef.current += 1;
    const e = new Experiment(d, h, seedRef.current, s);
    expRef.current = e;
    stopperRef.current = new Stopper();
    setGrid(e.grid(resFor(h)));
    setWrong(e.status.wrong);
    setPhase('ready');
    setFeedback(null);
    setComparison(null);
    setComparing(false);
    setShowing('current');
  };

  const choose = (d: DatasetId) => {
    if (d !== dataset || !expRef.current) {
      // A different pattern: different points, so earlier attempts and probes no longer apply.
      setDataset(d);
      setPrevious(null);
      setTests([]);
      setTesting(false);
      setUnseenRound(null);
      setLimitNote('');
      fresh(d, hidden, step);
    }
    setSlide('build');
  };

  const run = useCallback(() => {
    const e = expRef.current;
    if (!e) return;
    let lastGrid = 0;
    let gridCost = 0;
    const redraw = () => {
      const g0 = performance.now();
      setGrid(e.grid(resFor(e.hidden)));
      gridCost = performance.now() - g0;
      lastGrid = performance.now();
    };
    const tick = () => {
      const t0 = performance.now();
      // Redraw the regions every frame for small networks; less often when predicting the grid is costly. A costly
      // redraw gets a frame of its own, so no single frame holds up the page for long.
      if (t0 - lastGrid > gridCost * 4 && gridCost > BUDGET / 2) {
        redraw();
        frame.current = requestAnimationFrame(tick);
        return;
      }
      let outcome: Outcome | null;
      // Early on, a few updates per frame so the boundary can be watched taking shape; later, as many as the
      // frame's time budget allows, so a long run does not drag.
      const most = e.status.updates < 150 ? 1 : e.status.updates < 600 ? 3 : Infinity;
      let n = 0;
      do outcome = stopperRef.current.next(e.update());
      while (!outcome && ++n < most && performance.now() - t0 < BUDGET);
      if (outcome || (gridCost <= BUDGET / 2 && performance.now() - lastGrid > gridCost * 4)) redraw();
      setWrong(e.status.wrong);
      if (outcome) {
        frame.current = null;
        setPhase(outcome);
        finish(e, outcome);
        return;
      }
      frame.current = requestAnimationFrame(tick);
    };
    setPhase('training');
    setFeedback(null);
    frame.current = requestAnimationFrame(tick);
    // `finish` reads only refs, stable setters and the experiment passed to it.
  }, []);

  const previousRef = useRef<Snapshot | null>(null);
  previousRef.current = previous;

  /** Read what happened in the session that just ended, and say so. */
  const finish = (e: Experiment, outcome: Outcome) => {
    const p = points(e.dataset);
    const s = sessionRef.current;
    setFeedback(
      afterTraining({
        dataset: e.dataset,
        hidden: e.hidden,
        outcome,
        wrong: e.status.wrong.length,
        total: p.xs.length,
        ambiguous: ambiguous(p, e.status.wrong).length,
        continued: s.continued,
        startWrong: s.startWrong,
        startLoss: s.startLoss,
        loss: e.status.loss,
      }),
    );
    const prev = previousRef.current;
    if (prev && prev.dataset === e.dataset) {
      const c = compare(
        { hidden: prev.hidden, wrong: prev.wrong, trained: true },
        { hidden: e.hidden, wrong: e.status.wrong, trained: true },
        e.dataset,
        p.xs.length,
      );
      setComparison(c);
      setLead(s.continued ? 'result' : 'compare');
      if (!s.continued) {
        setComparing(true); // show the two boundaries side by side, so the difference can be seen
        setShowing('current');
      }
    }
  };

  const start = (continued: boolean) => {
    const e = expRef.current;
    if (!e) return;
    sessionRef.current = { startWrong: e.status.wrong.length, startLoss: e.status.loss, continued };
    // A session that starts with every point already correct runs until it stops improving (or its limit).
    stopperRef.current = new Stopper({ settles: e.status.wrong.length > 0 });
    if (continued) showHint('continue');
    run();
  };
  const pause = () => {
    halt();
    setPhase('paused');
  };

  const change = (c: Change, layer = 0) => {
    if (!dataset) return;
    const v = canChange(hidden, c, layer);
    if (!v.ok) {
      setLimitNote(v.why ?? '');
      return;
    }
    const next =
      c === 'addLayer'
        ? [...hidden, 4]
        : c === 'removeLayer'
          ? hidden.filter((_, i) => i !== layer)
          : hidden.map((u, i) => (i === layer ? u + (c === 'addNeuron' ? 1 : -1) : u));
    setLimitNote('');
    showHint(c === 'addNeuron' || c === 'removeNeuron' ? 'neurons' : 'layers');
    keep();
    setHidden(next);
    fresh(dataset, next, step);
  };

  const restart = () => {
    if (!dataset) return;
    showHint('restart');
    keep();
    fresh(dataset, hidden, step);
  };

  const chooseStep = (s: StepId) => {
    setStep(s);
    expRef.current?.setStep(s);
  };

  const exp = expRef.current;
  // Test points and new points: predictions of the current network, recomputed whenever it changes.
  const probes = useMemo(() => {
    if (!exp || !grid) return { tests: [] as Probe[], unseen: undefined as Probe[] | undefined };
    const t = exp.predictAt(tests).map((p, i) => ({ xy: tests[i], p }));
    let u: Probe[] | undefined;
    if (unseenRound !== null) {
      const fresh = unseen(exp.dataset, unseenRound);
      u = exp.predictAt(fresh.xs).map((p, i) => ({ xy: fresh.xs[i], p, y: fresh.ys[i] }));
    }
    return { tests: t, unseen: u };
  }, [exp, grid, tests, unseenRound]);

  if (slide === 'choose' || !dataset || !exp || !grid)
    return (
      <div className="lr fx" data-page="build-network">
        <Patterns current={dataset} onChoose={choose} />
      </div>
    );

  const p = points(dataset);
  const updates = exp.status.updates;
  const trained = updates > 0;
  const running = phase === 'training';
  const ended = phase === 'learned' || phase === 'stuck' || phase === 'limit';
  const canCompare = previous !== null && previous.dataset === dataset;
  const unseenWrong = probes.unseen?.filter((u) => (u.p >= 0.5 ? 1 : 0) !== u.y).length ?? 0;
  const lastTest = probes.tests.at(-1);

  const status = (): Feedback => {
    if (phase === 'ready')
      return {
        tone: 'info',
        text: canCompare
          ? 'A new network with fresh random connections. The boundary shows its initial predictions — it hasn’t learned anything yet. Your previous attempt is kept for comparison.'
          : 'This network hasn’t been trained yet: the boundary shows its initial predictions from random starting connections. Press Train to watch it learn.',
      };
    if (phase === 'training')
      return {
        tone: 'info',
        text: `Training — the boundary moves as the network adjusts its connections. ${wrong.length === 0 ? 'Every point is on the correct side.' : `${wrong.length} ${wrong.length === 1 ? 'point is' : 'points are'} still on the wrong side.`}`,
      };
    if (phase === 'paused')
      return {
        tone: 'info',
        text: `Paused. ${wrong.length === 0 ? 'Every point is on the correct side so far.' : `${wrong.length} ${wrong.length === 1 ? 'point is' : 'points are'} on the wrong side.`} Resume when you're ready.`,
      };
    return feedback ?? { tone: 'info', text: '' };
  };
  const leadsWithCompare = comparison !== null && ended && lead === 'compare';
  const say = leadsWithCompare ? comparison.feedback : status();
  const badge =
    phase === 'ready' ? 'Before training' : running ? 'Training…' : phase === 'paused' ? 'Paused' : 'Trained';

  const label = (which: 'current' | 'previous') => {
    const w = which === 'current' ? wrong.length : (previous?.wrong.length ?? 0);
    const h = which === 'current' ? hidden : (previous?.hidden ?? []);
    return `${which === 'current' ? 'This attempt' : 'Previous attempt'} (${describeNet(h)}): ${p.xs.length - w} of ${p.xs.length} points on the correct side.`;
  };

  const pick = testing
    ? (xy: XY) => {
        setTests((t) => [...t, xy].slice(-MAX_TESTS));
      }
    : undefined;

  const current = (
    <Chart
      dataset={dataset}
      grid={grid}
      wrong={wrong}
      fixed={comparing && comparison ? comparison.fixed : undefined}
      tests={probes.tests}
      unseen={probes.unseen}
      onPick={pick}
      label={label('current')}
      which="current"
    />
  );

  return (
    <div className="lr fx" data-page="build-network">
      <div className="fx-slide fx-slide-build" data-value="fx-slide" data-slide="build">
        <h1 className="fx-h1">Build and Train Your Own Neural Network</h1>
        <header className="fx-top">
          <div className="fx-id" data-value="fx-pattern-id">
            <span className="fx-id-preview">
              <Preview id={dataset} />
            </span>
            <span>
              <span className="fx-id-kicker">Pattern</span>
              <b className="fx-id-name">{DATASETS[dataset].name}</b>
              <span className="fx-id-text" data-value="fx-pattern">
                {DATASETS[dataset].pattern}
              </span>
            </span>
          </div>
          <button
            type="button"
            className="lv-btn p22-btn-sm"
            data-control="fx-change-pattern"
            onClick={() => {
              pause();
              setSlide('choose');
            }}
          >
            Change pattern
          </button>
        </header>

        <div className="fx-layout">
          <section className="fx-main" aria-label="What your network predicts">
            {comparing && canCompare && previous ? (
              <div className="fx-compare" data-value="fx-compare-view">
                <div className="fx-compare-head">
                  <span>
                    <b>Comparing attempts</b> <span className="fx-muted">{HINTS.compare}</span>
                  </span>
                  <button
                    type="button"
                    className="lv-btn p22-btn-sm"
                    data-control="fx-compare-close"
                    onClick={() => setComparing(false)}
                  >
                    Back to one chart
                  </button>
                </div>
                {!wide && (
                  <div className="s3-choices fx-choices" role="group" aria-label="Which attempt to show">
                    {(['previous', 'current'] as const).map((w) => (
                      <button
                        key={w}
                        type="button"
                        className="lv-btn p22-btn-sm"
                        aria-pressed={showing === w}
                        data-control={`fx-show:${w}`}
                        onClick={() => setShowing(w)}
                      >
                        {w === 'previous' ? 'Previous attempt' : 'This attempt'}
                      </button>
                    ))}
                  </div>
                )}
                <div className={`fx-compare-grid${wide ? '' : ' fx-compare-one'}`}>
                  {(wide || showing === 'previous') && (
                    <figure className="fx-fig" data-value="fx-previous">
                      <figcaption>
                        <b>Previous attempt</b> · {describeNet(previous.hidden)} ·{' '}
                        <span data-value="fx-previous-wrong">{previous.wrong.length}</span> wrong
                      </figcaption>
                      <Chart
                        dataset={dataset}
                        grid={previous.grid}
                        wrong={previous.wrong}
                        label={label('previous')}
                        which="previous"
                      />
                    </figure>
                  )}
                  {(wide || showing === 'current') && (
                    <figure className="fx-fig">
                      <figcaption>
                        <b>This attempt</b> · {describeNet(hidden)} · {wrong.length} wrong
                        {phase === 'ready' && ' · not trained yet'}
                      </figcaption>
                      {current}
                    </figure>
                  )}
                </div>
                {comparison && ended && (
                  <p
                    className="fx-compare-sum"
                    data-value="fx-compare-summary"
                    data-verdict={comparison.verdict}
                  >
                    {comparison.change.charAt(0).toUpperCase() + comparison.change.slice(1)}:{' '}
                    {comparison.fixed.length} {comparison.fixed.length === 1 ? 'point' : 'points'} now correct
                    {comparison.broke.length > 0 && `, ${comparison.broke.length} newly on the wrong side`}.
                  </p>
                )}
              </div>
            ) : (
              <div className="fx-chart-wrap">
                <span className="fx-badge" data-value="fx-badge" data-phase={phase}>
                  {badge}
                </span>
                {current}
              </div>
            )}
            <Legend
              extras={[
                ...(comparing && comparison ? (['fixed'] as const) : []),
                ...(probes.unseen ? (['unseen'] as const) : []),
                ...(probes.tests.length ? (['tests'] as const) : []),
              ]}
            />

            <div className="fx-train-row" data-value="fx-train-row">
              {running ? (
                <button
                  type="button"
                  className="lv-btn lv-btn-primary"
                  data-control="fx-train"
                  onClick={pause}
                >
                  Pause
                </button>
              ) : phase === 'paused' ? (
                <button type="button" className="lv-btn lv-btn-primary" data-control="fx-train" onClick={run}>
                  Resume training
                </button>
              ) : ended ? (
                <button
                  type="button"
                  className="lv-btn lv-btn-primary"
                  data-control="fx-train"
                  title="Keep training this same network from where it stopped"
                  onClick={() => start(true)}
                >
                  Continue training
                </button>
              ) : (
                <button
                  type="button"
                  className="lv-btn lv-btn-primary"
                  data-control="fx-train"
                  title="Start training this network on the pattern"
                  onClick={() => start(false)}
                >
                  Train
                </button>
              )}
              <button
                type="button"
                className="lv-btn"
                data-control="fx-new"
                disabled={!trained && phase === 'ready'}
                title="Same network structure, new random starting connections"
                onClick={restart}
              >
                Start over
              </button>
              <span className="fx-train-help p21-hint" data-value="fx-train-help">
                {phase === 'ready'
                  ? 'Training adjusts the connections step by step, and stops by itself when the network has learned or stops improving.'
                  : ended
                    ? 'Continue training: the same network keeps learning. Start over: the same structure from new random connections.'
                    : running
                      ? 'You can pause at any time.'
                      : 'Resume carries on exactly where it paused.'}
              </span>
            </div>

            <HintLine hint={hint} where={['continue', 'restart']} />
            <div
              className="fx-say"
              role="status"
              aria-live="polite"
              data-value="fx-message"
              data-phase={phase}
              data-updates={updates}
              data-tone={say.tone}
            >
              <p data-value="fx-feedback">{say.text}</p>
              {say.tip && (
                <p className="fx-tip" data-value="fx-feedback-tip">
                  {say.tip}
                </p>
              )}
              {leadsWithCompare && feedback && feedback.tone !== 'learned' && (
                <p className="fx-tip fx-muted" data-value="fx-feedback-result">
                  {feedback.text}
                </p>
              )}
            </div>

            {(trained || canCompare) && (
              <section className="fx-tools" aria-labelledby="fx-tools-h" data-value="fx-tools">
                <h2 id="fx-tools-h">Explore your network</h2>
                <div className="fx-tool-row">
                  {canCompare && !comparing && (
                    <button
                      type="button"
                      className="lv-btn p22-btn-sm"
                      data-control="fx-compare"
                      onClick={() => setComparing(true)}
                    >
                      Compare with previous attempt
                    </button>
                  )}
                  {trained && (
                    <>
                      <button
                        type="button"
                        className="lv-btn p22-btn-sm"
                        aria-pressed={testing}
                        data-control="fx-test-toggle"
                        onClick={() => {
                          setTesting((t) => !t);
                          showHint('test');
                        }}
                      >
                        {testing ? 'Stop placing points' : 'Test with your own points'}
                      </button>
                      <button
                        type="button"
                        className="lv-btn p22-btn-sm"
                        data-control="fx-unseen"
                        onClick={() => {
                          setUnseenRound((r) => (r === null ? 0 : r + 1));
                          showHint('unseen');
                        }}
                      >
                        {unseenRound === null ? 'Try new points' : 'Try different new points'}
                      </button>
                    </>
                  )}
                  {(tests.length > 0 || unseenRound !== null) && (
                    <button
                      type="button"
                      className="lv-btn p22-btn-sm"
                      data-control="fx-clear-tests"
                      onClick={() => {
                        setTests([]);
                        setUnseenRound(null);
                      }}
                    >
                      Clear extra points
                    </button>
                  )}
                </div>
                <HintLine hint={hint} where={['test', 'unseen']} />
                {testing && (
                  <p className="p21-hint" data-value="fx-test-note" aria-live="polite">
                    {lastTest
                      ? `Your network says group ${groupOf(lastTest.p)} — ${sureness(lastTest.p)} (${Math.round(Math.max(lastTest.p, 1 - lastTest.p) * 100)}%).`
                      : 'Click on the chart to place a point and see what your network predicts there.'}
                  </p>
                )}
                {probes.unseen && (
                  <p className="p21-hint" data-value="fx-unseen-result" data-wrong={unseenWrong}>
                    Let’s see how your network handles {probes.unseen.length} new points it hasn’t seen
                    before: {probes.unseen.length - unseenWrong} of {probes.unseen.length} on the correct
                    side.
                    {unseenWrong === 0
                      ? ' It has learned the pattern, not just the training points.'
                      : unseenWrong <= 3
                        ? ' Nearly all — the few misses lie close to the boundary.'
                        : ' Its boundary doesn’t follow the pattern everywhere yet.'}
                  </p>
                )}
              </section>
            )}

            <details className="fx-more" data-value="fx-options">
              <summary>More training options</summary>
              <p className="p21-hint">How big each adjustment to the connections is during training.</p>
              <div className="s3-choices fx-choices" role="group" aria-label="Adjustment size">
                {(Object.keys(STEP_SIZES) as StepId[]).map((s) => (
                  <button
                    key={s}
                    type="button"
                    className="lv-btn p22-btn-sm"
                    aria-pressed={s === step}
                    data-control={`fx-step:${s}`}
                    onClick={() => chooseStep(s)}
                  >
                    {STEP_SIZES[s].name}
                  </button>
                ))}
              </div>
              <p className="p21-hint" data-value="fx-step-note">
                {STEP_SIZES[step].note} It applies from the next adjustment, to this network and new ones.
              </p>
            </details>
          </section>

          <section className="fx-side" aria-labelledby="fx-build-h">
            <h2 id="fx-build-h">Your network</h2>
            <p className="p21-hint">
              A point’s position goes in at the inputs; the output gives its predicted group. You choose the
              hidden layers in between.
            </p>
            <NetDiagram hidden={hidden} />
            <ol className="fx-layers" data-value="fx-layers">
              {hidden.map((u, i) => (
                <li key={i} className="fx-layer" data-layer={i}>
                  <span className="fx-layer-name">
                    Layer {i + 1}: <b data-value={`fx-units:${i}`}>{u}</b> {u === 1 ? 'neuron' : 'neurons'}
                  </span>
                  <span className="fx-layer-btns">
                    <button
                      type="button"
                      className="lv-btn p22-btn-sm"
                      aria-label={`Fewer neurons in layer ${i + 1}`}
                      title="Fewer neurons"
                      data-control={`fx-less:${i}`}
                      aria-disabled={!canChange(hidden, 'removeNeuron', i).ok}
                      onClick={() => change('removeNeuron', i)}
                    >
                      −
                    </button>
                    <button
                      type="button"
                      className="lv-btn p22-btn-sm"
                      aria-label={`More neurons in layer ${i + 1}`}
                      title="More neurons"
                      data-control={`fx-more:${i}`}
                      aria-disabled={!canChange(hidden, 'addNeuron', i).ok}
                      onClick={() => change('addNeuron', i)}
                    >
                      +
                    </button>
                    <button
                      type="button"
                      className="lv-btn p22-btn-sm"
                      aria-label={`Remove layer ${i + 1}`}
                      data-control={`fx-remove:${i}`}
                      onClick={() => change('removeLayer', i)}
                    >
                      Remove
                    </button>
                  </span>
                </li>
              ))}
            </ol>
            {hidden.length === 0 && (
              <p className="p21-hint" data-value="fx-no-hidden">
                No hidden layers: the inputs connect straight to the output, so the boundary can only be a
                straight line.
              </p>
            )}
            <div className="lv-row fx-build-row">
              <button
                type="button"
                className="lv-btn p22-btn-sm"
                data-control="fx-add-layer"
                aria-disabled={!canChange(hidden, 'addLayer').ok}
                onClick={() => change('addLayer')}
              >
                Add a layer
              </button>
              <span className="p21-hint" data-value="fx-size">
                {paramCount(hidden)} connections and biases
              </span>
            </div>
            <p className="fx-build-note p21-hint">Changing the network starts a fresh, untrained one.</p>
            <p className="fx-limit" aria-live="polite" data-value="fx-limit">
              {limitNote}
            </p>
            <HintLine hint={hint} where={['neurons', 'layers']} />
          </section>
        </div>
      </div>
    </div>
  );
}
