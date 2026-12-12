/**
 * The final curriculum experiment: build and train your own neural network (ADR-136, ADR-137; workspace refined in
 * ADR-138).
 *
 * Two slides of one open experiment: choose a pattern (`Patterns`), then the workspace. Everything shown comes from
 * the learner's own network in the engine (`net.ts`):
 *   - the data: the pattern's points with the learner's noise, split into training and test points; a new
 *     arrangement is new samples of the same pattern;
 *   - the network (the main visual, `LiveNet`): its actual weights, its actual activations for one followed point, and
 *     the connections the last update changed most; any neuron or connection can be selected to see its calculation
 *     (`Inspector`) with the model's own numbers;
 *   - the decision boundary and the training/test loss per epoch, beside the network;
 *   - any change to the data, the structure, an activation or the learning rate builds a fresh network with fresh
 *     parameters and shows its actual initial predictions — nothing trains until the learner presses Train. A trained
 *     model that is replaced is kept, per data arrangement, and can be compared with the next trained one;
 *   - training runs the engine's real epochs inside animation frames, paced by the chosen speed; the speed changes
 *     only how often the page draws, never the computation; one press is one bounded session;
 *   - the learner's own points and generated examples are predictions only: never added to the training points.
 * What the page says after training comes from `feedback.ts`, read from evidence about the actual run.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Chart, Legend, groupOf, sureness, type Probe } from './Chart';
import { Inspector, fmt } from './Inspector';
import { LiveNet, type Sel, geometry, NW } from './LiveNet';
import { LossChart } from './LossChart';
import { Patterns, Preview } from './Patterns';
import { afterTraining, compare, describeModel, type Comparison, type Feedback } from './feedback';
import {
  ACTS,
  ACT_IDS,
  DATASETS,
  DEFAULT_HIDDEN,
  DEFAULT_LR,
  Experiment,
  LEARNING_RATES,
  NOISE,
  NOISE_IDS,
  SPLIT,
  Snapshots,
  Stopper,
  ambiguous,
  canChange,
  defaultData,
  newExamples,
  paramCount,
  points,
  type Act,
  type Change,
  type DataConfig,
  type DatasetId,
  type Grid,
  type LayerSpec,
  type Noise,
  type Outcome,
  type XY,
} from './net';
import '../learning/learning.css';
import '../page22/page22.css';
import '../page21/page21.css';
import './final.css';

/** Grid cells per side for the predicted regions and the boundary: a little coarser for large networks, whose
 * predictions over the grid cost more (the regions are drawn smoothed either way). */
export const resFor = (hidden: LayerSpec[] | number[]): number => (paramCount(hidden) > 1200 ? 32 : 44);
/** Milliseconds of training per animation frame. */
const BUDGET = 12;
/** Points of their own the learner can place at once. */
const MAX_TESTS = 12;

/** How fast training is shown. The computation is the same at every speed: one epoch is one epoch. */
export const SPEEDS = {
  slow: { name: 'Slow', ms: 700 },
  normal: { name: 'Normal', ms: 0 },
  fast: { name: 'Fast', ms: 0 },
} as const;
type Speed = keyof typeof SPEEDS;

type Phase = 'ready' | 'training' | 'paused' | Outcome;

/** The point the network diagram follows: a data point, or one of the learner's own. */
type Follow = { kind: 'data'; i: number } | { kind: 'own'; xy: XY };

/** Hints shown once, the first time a control is used ("explain at the point of use"). */
const HINTS = {
  neurons:
    'Neurons give the network flexibility: each one adds a simple piece the boundary can be built from. More neurons, more pieces.',
  layers: 'Layers stack: a new layer combines the shapes made by the layer before it into more complex ones.',
  activation:
    'The activation is what a neuron does with its input z. Each one bends the boundary differently — the network starts afresh so you can see how this one learns.',
  lr: 'A new network starts with this learning rate. Try training it and watch how quickly — and how smoothly — the loss falls.',
  data: 'New data means a fresh, untrained network. A trained model is kept, so you can compare again whenever you return to the same data.',
  continue: 'Continue training keeps this same network learning from where it stopped — nothing is reset.',
  restart:
    'Start over keeps your settings but gives the network new random starting values. Your last trained model is kept for comparison.',
  speed:
    'Speed only changes how fast you watch. Every epoch is computed exactly the same way, so the network learns the same thing at any speed.',
  step: 'One epoch: every training point goes forward through the network, then each weight and bias is adjusted once. Watch the sweep in the network.',
  inspect:
    'These are your network’s actual numbers for the followed point. During training they update as the weights change.',
  test: 'Click anywhere on the chart (or focus it and use the arrow keys and Enter) to place a point. Your network predicts its group. Your points are never added to the training points.',
  examples:
    'These come from the same pattern and noise, freshly generated — your network has never seen them, and they weren’t chosen by what it predicts.',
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

const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export function BuildNetwork() {
  const [slide, setSlide] = useState<'choose' | 'build'>('choose');
  const [data, setData] = useState<DataConfig | null>(null);
  const [hidden, setHidden] = useState<LayerSpec[]>(DEFAULT_HIDDEN);
  const [lr, setLr] = useState<number>(DEFAULT_LR);
  const [speed, setSpeed] = useState<Speed>('normal');
  const speedRef = useRef<Speed>('normal');
  speedRef.current = speed;
  const seedRef = useRef(0);
  const expRef = useRef<Experiment | null>(null);
  const stopperRef = useRef(new Stopper());
  const sessionRef = useRef({ startWrong: 0, startLoss: 0, continued: false });
  const snaps = useRef(new Snapshots());
  const [phase, setPhase] = useState<Phase>('ready');
  const [grid, setGrid] = useState<Grid | null>(null);
  const [tick, setTick] = useState(0);
  const [pulse, setPulse] = useState(0);
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [comparing, setComparing] = useState(false);
  const [showing, setShowing] = useState<'previous' | 'current'>('current');
  const [placing, setPlacing] = useState(false);
  const [tests, setTests] = useState<XY[]>([]);
  const [coord, setCoord] = useState<[string, string]>(['0', '0']);
  const [round, setRound] = useState<number | null>(null);
  const [follow, setFollow] = useState<Follow | null>(null);
  const [sel, setSel] = useState<Sel>(null);
  const [dataOpen, setDataOpen] = useState(false);
  const [limitNote, setLimitNote] = useState('');
  const [hint, setHint] = useState<HintId | null>(null);
  const seen = useRef(new Set<HintId>());
  const frame = useRef<number | null>(null);
  const wide = useWide('(min-width: 720px)');

  const showHint = (h: HintId) => {
    if (seen.current.has(h)) return;
    seen.current.add(h);
    setHint(h);
  };
  /** When the last redraw was asked for, and how long redraws take (render, network canvas, effects). */
  const bumpAt = useRef(0);
  const viewCost = useRef(0);
  const bump = useCallback(() => {
    bumpAt.current = performance.now();
    setTick((t) => t + 1);
  }, []);
  useEffect(() => {
    if (bumpAt.current)
      viewCost.current = 0.7 * viewCost.current + 0.3 * (performance.now() - bumpAt.current);
  }, [tick]);

  const halt = useCallback(() => {
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    frame.current = null;
  }, []);
  useEffect(() => halt, [halt]);

  /** Keep the current model for comparison, if it was trained: one per data arrangement. */
  const keep = () => {
    const e = expRef.current;
    if (e) snaps.current.keep(e, resFor(e.hidden));
  };

  /** A fresh network (new random starting parameters) for these settings: its actual initial predictions. */
  const fresh = (d: DataConfig, h: LayerSpec[], rate: number) => {
    halt();
    seedRef.current += 1;
    const e = new Experiment(d, h, seedRef.current, rate);
    expRef.current = e;
    stopperRef.current = new Stopper();
    setGrid(e.grid(resFor(h)));
    setPhase('ready');
    setFeedback(null);
    setComparison(null);
    setComparing(false);
    setShowing('current');
    setSel(null);
    bump();
  };

  /** New data: the trained model is kept, the learner's points no longer apply, and the network starts afresh. */
  const changeData = (next: DataConfig) => {
    keep();
    setData(next);
    setTests([]);
    setRound(null);
    setPlacing(false);
    setFollow({ kind: 'data', i: points(next).train[0] });
    setLimitNote('');
    if (!dataOpen) showHint('data'); // the open settings panel already says so
    fresh(next, hidden, lr);
  };

  const choose = (d: DatasetId) => {
    if (!data || d !== data.dataset || !expRef.current) {
      // The learner's noise and split choices carry over; the arrangement starts from the first.
      const next: DataConfig = data ? { ...data, dataset: d, arrangement: 0 } : defaultData(d);
      keep();
      setData(next);
      setTests([]);
      setRound(null);
      setPlacing(false);
      setFollow({ kind: 'data', i: points(next).train[0] });
      setLimitNote('');
      fresh(next, hidden, lr);
    }
    setSlide('build');
  };

  /** Read what happened in the session that just ended, and say so. */
  const finish = useCallback((e: Experiment, outcome: Outcome) => {
    const p = e.pts;
    const s = sessionRef.current;
    setFeedback(
      afterTraining({
        dataset: e.dataset,
        hidden: e.hidden,
        lr: e.lr,
        outcome,
        wrong: e.status.wrong.length,
        total: p.train.length,
        ambiguous: ambiguous(p, e.status.wrong).length,
        continued: s.continued,
        startWrong: s.startWrong,
        startLoss: s.startLoss,
        loss: e.status.loss,
        history: e.history,
        inactive: outcome === 'stuck' ? e.inactive().length : 0,
      }),
    );
    const prev = snaps.current.previous(e);
    if (prev) {
      const pe = prev.exp;
      setComparison(
        compare(
          { hidden: pe.hidden, lr: pe.lr, wrong: pe.status.wrong, testWrong: pe.status.testWrong },
          { hidden: e.hidden, lr: e.lr, wrong: e.status.wrong, testWrong: e.status.testWrong },
          e.dataset,
          p.xs.length,
        ),
      );
    }
  }, []);

  const run = useCallback(() => {
    const e = expRef.current;
    if (!e) return;
    let lastGrid = 0;
    let gridCost = 0;
    let lastView = 0;
    let lastEpoch = 0;
    const redraw = () => {
      const g0 = performance.now();
      setGrid(e.grid(resFor(e.hidden)));
      gridCost = performance.now() - g0;
      lastGrid = performance.now();
    };
    const end = (outcome: Outcome) => {
      frame.current = null;
      redraw();
      bump();
      setPhase(outcome);
      finish(e, outcome);
    };
    const tick = (now: number) => {
      const sp = speedRef.current;
      if (sp === 'slow') {
        // One epoch at a time, each replayed as a sweep through the network.
        if (now - lastEpoch >= SPEEDS.slow.ms) {
          lastEpoch = now;
          const outcome = stopperRef.current.next(e.update());
          redraw();
          setPulse((p) => p + 1);
          bump();
          if (outcome) return end(outcome);
        }
        frame.current = requestAnimationFrame(tick);
        return;
      }
      const t0 = performance.now();
      // Redraw the regions often for small networks; less often when predicting the grid is costly (or when fast).
      // A costly redraw gets a frame of its own, so no single frame holds up the page for long.
      const gap = Math.max(gridCost * 4, sp === 'fast' ? 200 : 0);
      if (t0 - lastGrid > gap && gridCost > BUDGET / 2) {
        redraw();
        frame.current = requestAnimationFrame(tick);
        return;
      }
      let outcome: Outcome | null;
      // Normal: early on, a few epochs per frame so the boundary can be watched taking shape; later, as many as the
      // frame's time budget allows. Fast: as many as the budget allows from the start.
      const most =
        sp === 'fast' ? Infinity : e.status.updates < 150 ? 1 : e.status.updates < 600 ? 3 : Infinity;
      let n = 0;
      do outcome = stopperRef.current.next(e.update());
      while (!outcome && ++n < most && performance.now() - t0 < BUDGET);
      if (outcome) return end(outcome);
      if (gridCost <= BUDGET / 2 && performance.now() - lastGrid > gap) redraw();
      // Redraw the network and charts often, but a costly redraw (a large network) proportionally less often, so
      // training and the page stay responsive.
      if (now - lastView > Math.max(sp === 'fast' ? 120 : 50, viewCost.current * 6)) {
        lastView = now;
        bump();
      }
      frame.current = requestAnimationFrame(tick);
    };
    setPhase('training');
    setFeedback(null);
    frame.current = requestAnimationFrame(tick);
  }, [bump, finish]);

  /** Begin a training session: Train (a new model) or Continue training (the same model, after a session ended). */
  const begin = (continued: boolean) => {
    const e = expRef.current;
    if (!e) return;
    sessionRef.current = { startWrong: e.status.wrong.length, startLoss: e.status.loss, continued };
    // A session that starts with every point already correct runs until it stops improving (or its limit).
    stopperRef.current = new Stopper({ settles: e.status.wrong.length > 0 });
    if (continued) showHint('continue');
  };
  const start = (continued: boolean) => {
    begin(continued);
    run();
  };
  const pause = () => {
    halt();
    setPhase('paused');
  };
  const stop = () => {
    const e = expRef.current;
    if (!e) return;
    halt();
    setPhase('stopped');
    finish(e, 'stopped');
  };
  /** Exactly one epoch, then pause: the same computation as any other epoch, replayed as a sweep. */
  const stepOnce = () => {
    const e = expRef.current;
    if (!e || phase === 'training') return;
    if (phase === 'ready') begin(false);
    else if (phase !== 'paused') begin(true);
    showHint('step');
    const outcome = stopperRef.current.next(e.update());
    setGrid(e.grid(resFor(e.hidden)));
    setPulse((p) => p + 1);
    bump();
    if (outcome) {
      setPhase(outcome);
      finish(e, outcome);
    } else setPhase('paused');
  };

  const change = (c: Change, layer = 0) => {
    if (!data) return;
    const v = canChange(hidden, c, layer);
    if (!v.ok) {
      setLimitNote(v.why ?? '');
      return;
    }
    const act = hidden[hidden.length - 1]?.act ?? 'sigmoid';
    const next =
      c === 'addLayer'
        ? [...hidden, { units: 4, act }]
        : c === 'removeLayer'
          ? hidden.filter((_, i) => i !== layer)
          : hidden.map((l, i) => (i === layer ? { ...l, units: l.units + (c === 'addNeuron' ? 1 : -1) } : l));
    setLimitNote('');
    showHint(c === 'addNeuron' || c === 'removeNeuron' ? 'neurons' : 'layers');
    keep();
    setHidden(next);
    fresh(data, next, lr);
  };
  const setAct = (layer: number, act: Act) => {
    if (!data || hidden[layer].act === act) return;
    const next = hidden.map((l, i) => (i === layer ? { ...l, act } : l));
    showHint('activation');
    keep();
    setHidden(next);
    fresh(data, next, lr);
  };
  const chooseLr = (rate: number) => {
    if (!data || rate === lr) return;
    showHint('lr');
    keep();
    setLr(rate);
    fresh(data, hidden, rate);
  };
  const restart = () => {
    if (!data) return;
    showHint('restart');
    keep();
    fresh(data, hidden, lr);
  };

  const exp = expRef.current;
  const pts = exp?.pts ?? null;
  const followXY: XY | null =
    !pts || !follow ? null : follow.kind === 'own' ? follow.xy : (pts.xs[follow.i] ?? null);
  // What the network diagram shows, read from the model whenever the page redraws (throttled while training).
  const view = useMemo(() => {
    if (!exp || !followXY) return null;
    return { params: exp.params(), trace: exp.trace(followXY), update: exp.lastUpdate };
    // `tick` marks a redraw: the model changed in place.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [exp, followXY?.[0], followXY?.[1], tick]);

  const previous = snaps.current.previous(exp);
  // The learner's points and generated examples: predictions of the current model (and, when comparing, of the
  // previous one too), recomputed whenever the model changes.
  const probes = useMemo(() => {
    if (!exp) return null;
    const ex = round !== null ? newExamples(exp.data, round) : null;
    const of = (m: Experiment) => ({
      tests: m.predictAt(tests).map((p, i) => ({ xy: tests[i], p }) as Probe),
      examples: ex
        ? m.predictAt(ex.xs).map((p, i) => ({ xy: ex.xs[i], p, y: ex.ys[i] }) as Probe)
        : undefined,
    });
    const cur = of(exp);
    const old = comparing && previous ? of(previous.exp) : null;
    if (old) {
      const mark = (a: Probe[], b: Probe[]) =>
        a.forEach((q, i) => (q.disagree = groupOf(q.p) !== groupOf(b[i].p)));
      mark(cur.tests, old.tests);
      mark(old.tests, cur.tests);
      if (cur.examples && old.examples) {
        mark(cur.examples, old.examples);
        mark(old.examples, cur.examples);
      }
    }
    return { cur, old };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [exp, tests, round, comparing, previous, grid]);

  if (slide === 'choose' || !data || !exp || !grid || !pts || !view || !probes)
    return (
      <div className="lr fx" data-page="build-network">
        <Patterns current={data?.dataset ?? null} onChoose={choose} />
      </div>
    );

  const st = exp.status;
  const updates = st.updates;
  const trained = updates > 0;
  const running = phase === 'training';
  const ended = phase === 'learned' || phase === 'stuck' || phase === 'limit' || phase === 'stopped';
  const canCompare = previous !== undefined && trained && ended;
  const exWrong = probes.cur.examples?.filter((u) => (u.p >= 0.5 ? 1 : 0) !== u.y).length ?? 0;
  const lastTest = probes.cur.tests.at(-1);
  const g = geometry(hidden);
  const cols = g.sizes.length;

  const status = (): Feedback => {
    if (phase === 'ready')
      return {
        tone: 'info',
        text: `This network hasn’t been trained yet: the boundary shows its initial predictions from random starting values.${previous ? ' Your previous trained model is kept for comparison.' : ''}`,
        tip: 'Press Train to watch it learn, or Step to go one epoch at a time.',
      };
    if (phase === 'training')
      return {
        tone: 'info',
        text: `Training — epoch ${updates}. ${st.wrong.length === 0 ? 'Every training point is on the correct side.' : `${plural(st.wrong.length, 'training point')} still on the wrong side.`}`,
      };
    if (phase === 'paused')
      return {
        tone: 'info',
        text: `Paused after epoch ${updates}. ${st.wrong.length === 0 ? 'Every training point is on the correct side so far.' : `${plural(st.wrong.length, 'training point')} on the wrong side.`} Resume carries on exactly from here, or Step one epoch at a time.`,
      };
    return feedback ?? { tone: 'info', text: '' };
  };
  const say = status();
  const badge =
    phase === 'ready'
      ? 'Before training'
      : running
        ? 'Training…'
        : phase === 'paused'
          ? 'Paused'
          : phase === 'stopped'
            ? 'Stopped'
            : 'Trained';

  const followText = (() => {
    if (!follow || !followXY) return '';
    const where = `(${fmt(followXY[0])}, ${fmt(followXY[1])})`;
    if (follow.kind === 'own') return `your own point at ${where}`;
    const test = pts.test.includes(follow.i);
    return `a ${test ? 'test' : 'training'} point of group ${pts.ys[follow.i] ? 'B' : 'A'} at ${where}`;
  })();
  const nextFollow = () => {
    const cur = follow?.kind === 'data' ? pts.train.indexOf(follow.i) : -1;
    setFollow({ kind: 'data', i: pts.train[(cur + 7) % pts.train.length] });
  };

  const pick = placing
    ? (xy: XY) => {
        setTests((t) => [...t, xy].slice(-MAX_TESTS));
        setFollow({ kind: 'own', xy });
      }
    : undefined;

  const chartLabel = (m: Experiment, which: string) =>
    `${which} (${describeModel(m.hidden, m.lr)}): ${m.pts.train.length - m.status.wrong.length} of ${m.pts.train.length} training points and ${m.pts.test.length - m.status.testWrong.length} of ${m.pts.test.length} test points on the correct side.`;

  const testTools = (
    <>
      <button
        type="button"
        className="lv-btn p22-btn-sm"
        aria-pressed={placing}
        data-control="fx-test-toggle"
        title="Click on the chart to place points; the network predicts each one"
        onClick={() => {
          setPlacing((t) => !t);
          showHint('test');
        }}
      >
        {placing ? 'Stop placing points' : 'Place your own points'}
      </button>
      <button
        type="button"
        className="lv-btn p22-btn-sm"
        data-control="fx-examples"
        title="Fresh examples from the same pattern and noise, never trained on"
        onClick={() => {
          setRound((r) => (r === null ? 0 : r + 1));
          showHint('examples');
        }}
      >
        {round === null ? 'Generate new examples' : 'Generate different examples'}
      </button>
      {(tests.length > 0 || round !== null) && (
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          data-control="fx-clear-tests"
          onClick={() => {
            setTests([]);
            setRound(null);
            if (follow?.kind === 'own') setFollow({ kind: 'data', i: pts.train[0] });
          }}
        >
          Clear
        </button>
      )}
    </>
  );
  const testNotes = (
    <>
      <HintLine hint={hint} where={['test', 'examples']} />
      {placing && (
        <form
          className="fx-coords"
          data-value="fx-coords"
          onSubmit={(ev) => {
            ev.preventDefault();
            const x = Number(coord[0]);
            const y = Number(coord[1]);
            if (
              coord[0].trim() === '' ||
              coord[1].trim() === '' ||
              !Number.isFinite(x) ||
              !Number.isFinite(y)
            )
              return;
            const [x0, x1, y0, y1] = pts.bounds;
            pick!([Math.min(x1, Math.max(x0, x)), Math.min(y1, Math.max(y0, y))]);
          }}
        >
          <label>
            x{' '}
            <input
              type="number"
              step="0.01"
              inputMode="decimal"
              value={coord[0]}
              data-control="fx-x"
              onChange={(ev) => setCoord([ev.target.value, coord[1]])}
            />
          </label>
          <label>
            y{' '}
            <input
              type="number"
              step="0.01"
              inputMode="decimal"
              value={coord[1]}
              data-control="fx-y"
              onChange={(ev) => setCoord([coord[0], ev.target.value])}
            />
          </label>
          <button type="submit" className="lv-btn p22-btn-sm" data-control="fx-add-point">
            Add point
          </button>
          <span className="fx-muted">
            or click on the chart (x {fmt(pts.bounds[0])} to {fmt(pts.bounds[1])}, y {fmt(pts.bounds[2])} to{' '}
            {fmt(pts.bounds[3])})
          </span>
        </form>
      )}
      {placing && (
        <p className="p21-hint" data-value="fx-test-note" aria-live="polite">
          {lastTest
            ? `Your network says group ${groupOf(lastTest.p)} — ${sureness(lastTest.p)} (${Math.round(Math.max(lastTest.p, 1 - lastTest.p) * 100)}%). It is a prediction only: there is no right answer for a point you chose.`
            : 'Click on the chart to place a point and see what your network predicts there.'}
        </p>
      )}
      {probes.cur.examples && (
        <p className="p21-hint" data-value="fx-examples-result" data-wrong={exWrong}>
          Let’s see how your network handles {probes.cur.examples.length} new points it hasn’t seen before:{' '}
          {probes.cur.examples.length - exWrong} of {probes.cur.examples.length} on the correct side.
          {exWrong === 0
            ? ' It has learned the pattern, not just the training points.'
            : exWrong <= 3
              ? ' Nearly all — the few misses lie close to the boundary.'
              : ' Its boundary doesn’t follow the pattern everywhere.'}
        </p>
      )}
    </>
  );

  /* ---------------------------------------------------------------- comparison view */
  if (comparing && previous && comparison) {
    const pe = previous.exp;
    const dis = [...(probes.cur.tests ?? []), ...(probes.cur.examples ?? [])].filter(
      (q) => q.disagree,
    ).length;
    const probeCount = probes.cur.tests.length + (probes.cur.examples?.length ?? 0);
    const fig = (which: 'previous' | 'current') => {
      const m = which === 'current' ? exp : pe;
      const pr = which === 'current' ? probes.cur : (probes.old ?? probes.cur);
      return (
        <figure className="fx-fig" data-value={which === 'previous' ? 'fx-previous' : 'fx-current'}>
          <figcaption>
            <b>{which === 'previous' ? 'Previous model' : 'This model'}</b> · {describeModel(m.hidden, m.lr)}{' '}
            · <span data-value={`fx-${which}-wrong`}>{m.status.wrong.length}</span> wrong in training,{' '}
            <span data-value={`fx-${which}-test-wrong`}>{m.status.testWrong.length}</span> in testing
          </figcaption>
          <Chart
            pts={m.pts}
            grid={which === 'current' ? grid : previous.grid}
            wrong={m.status.wrong}
            testWrong={m.status.testWrong}
            fixed={which === 'current' ? comparison.fixed : undefined}
            tests={pr.tests}
            examples={pr.examples}
            onPick={pick}
            label={chartLabel(m, which === 'current' ? 'This model' : 'Previous model')}
            which={which}
          />
        </figure>
      );
    };
    return (
      <div className="lr fx" data-page="build-network">
        <div className="fx-slide fx-slide-build" data-value="fx-slide" data-slide="build">
          <h1 className="fx-h1">Build and Train Your Own Neural Network</h1>
          <section className="fx-compare" data-value="fx-compare-view" aria-labelledby="fx-compare-h">
            <div className="fx-compare-head">
              <div>
                <h2 id="fx-compare-h">Comparing with your previous model</h2>
                <p className="p21-hint">
                  Both were trained on exactly the same points ({DATASETS[data.dataset].name},{' '}
                  {data.noise === 'none' ? 'no' : NOISE[data.noise].name.toLowerCase()} noise, {data.trainPct}
                  % training), drawn on the same scale. Every point you add appears on both, predicted by each
                  model separately.
                </p>
              </div>
              <button
                type="button"
                className="lv-btn"
                data-control="fx-compare-close"
                onClick={() => setComparing(false)}
              >
                Back to the workspace
              </button>
            </div>
            {!wide && (
              <div className="s3-choices fx-choices" role="group" aria-label="Which model to show">
                {(['previous', 'current'] as const).map((w) => (
                  <button
                    key={w}
                    type="button"
                    className="lv-btn p22-btn-sm"
                    aria-pressed={showing === w}
                    data-control={`fx-show:${w}`}
                    onClick={() => setShowing(w)}
                  >
                    {w === 'previous' ? 'Previous model' : 'This model'}
                  </button>
                ))}
              </div>
            )}
            <div className={`fx-compare-grid${wide ? '' : ' fx-compare-one'}`}>
              {(wide || showing === 'previous') && fig('previous')}
              {(wide || showing === 'current') && fig('current')}
            </div>
            <p className="fx-compare-sum" data-value="fx-compare-summary" data-verdict={comparison.verdict}>
              {comparison.change.charAt(0).toUpperCase() + comparison.change.slice(1)}:{' '}
              {comparison.fixed.length === 0 && comparison.broke.length === 0
                ? 'no training point changed between correct and wrong'
                : `${plural(comparison.fixed.length, 'training point')} now correct${
                    comparison.broke.length > 0 ? `, ${comparison.broke.length} newly on the wrong side` : ''
                  }`}
              .
              {probeCount > 0 && (
                <span data-value="fx-disagree" data-count={dis}>
                  {' '}
                  On your extra points the models{' '}
                  {dis === 0 ? 'agree everywhere' : `disagree on ${plural(dis, 'point')}`}.
                </span>
              )}
            </p>
            <div
              className="fx-say"
              data-value="fx-message"
              data-tone={comparison.feedback.tone}
              role="status"
            >
              <p data-value="fx-feedback">{comparison.feedback.text}</p>
              {comparison.feedback.tip && <p className="fx-tip">{comparison.feedback.tip}</p>}
            </div>
            <div className="fx-tool-row">{testTools}</div>
            {testNotes}
            <Legend
              extras={[
                'fixed',
                ...(probes.cur.examples ? (['examples'] as const) : []),
                ...(probes.cur.tests.length ? (['tests'] as const) : []),
                ...(probeCount ? (['disagree'] as const) : []),
              ]}
            />
          </section>
        </div>
      </div>
    );
  }

  /* ---------------------------------------------------------------- the workspace */
  const smallTest = pts.test.length < 20;
  return (
    <div className="lr fx" data-page="build-network">
      <div className="fx-slide fx-slide-build" data-value="fx-slide" data-slide="build">
        <h1 className="fx-h1">Build and Train Your Own Neural Network</h1>
        <header className="fx-top">
          <div className="fx-id" data-value="fx-pattern-id">
            <span className="fx-id-preview">
              <Preview id={data.dataset} />
            </span>
            <span>
              <span className="fx-id-kicker">Pattern</span>
              <b className="fx-id-name">{DATASETS[data.dataset].name}</b>
              <span className="fx-id-text" data-value="fx-data-summary">
                {pts.train.length} training · {pts.test.length} test points ·{' '}
                {NOISE[data.noise].name.toLowerCase()} noise
                {data.arrangement > 0 ? ` · arrangement ${data.arrangement + 1}` : ''}
              </span>
            </span>
          </div>
          <div className="fx-top-btns">
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              data-control="fx-new-data"
              title="New samples of the same pattern, with the same noise and split. Starts a fresh network."
              onClick={() => changeData({ ...data, arrangement: data.arrangement + 1 })}
            >
              New arrangement
            </button>
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              aria-expanded={dataOpen}
              aria-controls="fx-data-panel"
              data-control="fx-data-settings"
              onClick={() => setDataOpen((o) => !o)}
            >
              Data settings
            </button>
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
          </div>
        </header>

        {dataOpen && (
          <section
            id="fx-data-panel"
            className="fx-data"
            aria-label="Data settings"
            data-value="fx-data-panel"
          >
            <div className="fx-data-item">
              <label htmlFor="fx-split" className="fx-data-label">
                Training / test split:{' '}
                <b data-value="fx-split-value">
                  {data.trainPct}% training · {100 - data.trainPct}% test
                </b>
              </label>
              <input
                id="fx-split"
                type="range"
                min={SPLIT.min}
                max={SPLIT.max}
                step={SPLIT.step}
                value={data.trainPct}
                aria-valuetext={`${data.trainPct} percent training, ${100 - data.trainPct} percent test`}
                data-control="fx-split"
                onChange={(e) => changeData({ ...data, trainPct: Number(e.target.value) })}
              />
              <p className="p21-hint">
                Test points are held back: the network never trains on them, so they show how it does on
                points it hasn’t seen.
                {smallTest &&
                  ` With only ${pts.test.length} test points, the test loss will jump around more — each one counts for a lot.`}
              </p>
            </div>
            <div className="fx-data-item">
              <span className="fx-data-label" id="fx-noise-l">
                Noise
              </span>
              <div className="s3-choices fx-choices" role="group" aria-labelledby="fx-noise-l">
                {NOISE_IDS.map((n: Noise) => (
                  <button
                    key={n}
                    type="button"
                    className="lv-btn p22-btn-sm"
                    aria-pressed={data.noise === n}
                    data-control={`fx-noise:${n}`}
                    onClick={() => data.noise !== n && changeData({ ...data, noise: n })}
                  >
                    {NOISE[n].name}
                  </button>
                ))}
              </div>
              <p className="p21-hint">
                Moves every point a random distance from where the pattern puts it. The groups stay the same,
                but their edges blur and can overlap.
              </p>
            </div>
            <p className="p21-hint fx-data-note">
              Changing the data (or a new arrangement) starts a fresh, untrained network. A trained model is
              kept for comparison on the same data.
            </p>
          </section>
        )}
        <HintLine hint={hint} where={['data']} />

        <div className="fx-trainbar" data-value="fx-train-row">
          <div className="fx-train-btns">
            {running ? (
              <button type="button" className="lv-btn lv-btn-primary" data-control="fx-train" onClick={pause}>
                Pause
              </button>
            ) : phase === 'paused' ? (
              <button type="button" className="lv-btn lv-btn-primary" data-control="fx-train" onClick={run}>
                Resume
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
                title="Train this network on the training points"
                onClick={() => start(false)}
              >
                Train
              </button>
            )}
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              data-control="fx-step"
              disabled={running}
              title="Run exactly one epoch, then pause"
              onClick={stepOnce}
            >
              Step
            </button>
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              data-control="fx-stop"
              disabled={!(running || phase === 'paused')}
              title="End this training session now; you can continue later"
              onClick={stop}
            >
              Stop
            </button>
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              data-control="fx-new"
              disabled={!trained}
              title="Same settings, new random starting values"
              onClick={restart}
            >
              Start over
            </button>
          </div>
          <p className="fx-epoch" data-value="fx-epoch" data-epoch={updates} data-phase={phase}>
            <span className="fx-badge-inline" data-value="fx-badge" data-phase={phase}>
              {badge}
            </span>
            Epoch <b>{updates}</b>
          </p>
          <div className="fx-speed">
            <span className="fx-data-label" id="fx-speed-l">
              Speed
            </span>
            <div className="s3-choices fx-choices" role="group" aria-labelledby="fx-speed-l">
              {(Object.keys(SPEEDS) as Speed[]).map((s) => (
                <button
                  key={s}
                  type="button"
                  className="lv-btn p22-btn-sm"
                  aria-pressed={speed === s}
                  data-control={`fx-speed:${s}`}
                  title="Changes only how fast you watch; every epoch is computed the same way"
                  onClick={() => {
                    setSpeed(s);
                    showHint('speed');
                  }}
                >
                  {SPEEDS[s].name}
                </button>
              ))}
            </div>
          </div>
        </div>
        <HintLine hint={hint} where={['continue', 'restart', 'step', 'lr', 'speed']} />

        <div className="fx-work">
          <section className="fx-netpanel" aria-labelledby="fx-net-h">
            <div className="fx-panel-head">
              <h2 id="fx-net-h">Your network</h2>
              <p className="p21-hint">Select a neuron or connection to see its calculation.</p>
            </div>
            <div className="fx-net-stage">
              <LiveNet
                hidden={hidden}
                params={view.params}
                trace={view.trace}
                update={view.update}
                sel={sel}
                onSelect={(s) => {
                  setSel(s);
                  if (s) showHint('inspect');
                }}
                pulse={pulse}
                sweepMs={Math.min(600, SPEEDS.slow.ms - 100)}
                label={`Your network: 2 inputs, ${hidden.map((l, i) => `layer ${i + 1} with ${plural(l.units, 'neuron')} (${ACTS[l.act].name})`).join(', ')}${hidden.length ? ', ' : ''}and one sigmoid output. Use the arrow keys to move between neurons and Enter to see a neuron’s calculation.`}
              />
              {sel && (
                <Inspector
                  hidden={hidden}
                  params={view.params}
                  trace={view.trace}
                  update={view.update}
                  lr={exp.lr}
                  sel={sel}
                  onSelect={setSel}
                  onClose={() => setSel(null)}
                  following={`For the followed point, ${followText}:`}
                />
              )}
            </div>
            <div className="fx-builder" data-value="fx-layers">
              <div className="fx-col-ctl" style={{ ['--x' as string]: `${(g.x(0) / NW) * 100}%` }}>
                <span className="fx-col-name">2 inputs</span>
              </div>
              {hidden.map((l, i) => (
                <div
                  key={i}
                  className="fx-col-ctl fx-layer"
                  data-layer={i}
                  style={{ ['--x' as string]: `${(g.x(i + 1) / NW) * 100}%` }}
                >
                  <span className="fx-col-name">
                    <b data-value={`fx-units:${i}`}>{l.units}</b> {l.units === 1 ? 'neuron' : 'neurons'}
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
                      title="Remove this layer"
                      data-control={`fx-remove:${i}`}
                      onClick={() => change('removeLayer', i)}
                    >
                      ×
                    </button>
                  </span>
                  <select
                    className="fx-act"
                    aria-label={`Activation of layer ${i + 1}`}
                    title={ACTS[l.act].describe}
                    data-control={`fx-act:${i}`}
                    value={l.act}
                    onChange={(e) => setAct(i, e.target.value as Act)}
                  >
                    {ACT_IDS.map((a) => (
                      <option key={a} value={a}>
                        {ACTS[a].name}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
              <div className="fx-col-ctl" style={{ ['--x' as string]: `${(g.x(cols - 1) / NW) * 100}%` }}>
                <span className="fx-col-name">1 output</span>
                <span className="fx-col-sub" title="The output is always sigmoid: a probability of group B">
                  Sigmoid
                </span>
              </div>
            </div>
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
                {paramCount(hidden)} weights and biases
              </span>
              <span className="p21-hint fx-build-note">
                Changing the structure, an activation or the learning rate starts a fresh, untrained network.
              </span>
            </div>
            <div className="fx-lr" data-value="fx-lr-row">
              <label htmlFor="fx-lr" className="fx-data-label">
                Learning rate <b data-value="fx-lr-value">{lr}</b>
              </label>
              <input
                id="fx-lr"
                type="range"
                min={0}
                max={LEARNING_RATES.length - 1}
                step={1}
                value={LEARNING_RATES.indexOf(lr as (typeof LEARNING_RATES)[number])}
                aria-valuetext={`${lr}`}
                data-control="fx-lr"
                onChange={(e) => chooseLr(LEARNING_RATES[Number(e.target.value)])}
              />
              <p className="fx-lr-note" data-value="fx-train-help">
                The learning rate controls how large each parameter adjustment is during learning.
              </p>
            </div>
            {hidden.length === 0 && (
              <p className="p21-hint" data-value="fx-no-hidden">
                No hidden layers: the inputs connect straight to the output, so the boundary can only be a
                straight line.
              </p>
            )}
            <p className="fx-act-note p21-hint" data-value="fx-act-note">
              {[...new Set(hidden.map((l) => l.act))]
                .map((a) => `${ACTS[a].name}: ${ACTS[a].describe}`)
                .join(' ')}
            </p>
            <p className="fx-limit" aria-live="polite" data-value="fx-limit">
              {limitNote}
            </p>
            <HintLine hint={hint} where={['neurons', 'layers', 'activation', 'inspect']} />
            <div className="fx-net-foot">
              <p className="p21-hint fx-following" data-value="fx-following">
                Following {followText}.{' '}
                <button type="button" className="fx-link" data-control="fx-follow-next" onClick={nextFollow}>
                  Follow another point
                </button>
              </p>
              <ul className="fx-net-key" aria-label="How to read the network">
                <li>
                  <span className="fx-key-line fx-key-pos" aria-hidden="true" /> positive weight
                </li>
                <li>
                  <span className="fx-key-line fx-key-neg" aria-hidden="true" /> negative weight
                </li>
                <li>
                  <span className="fx-key-line fx-key-upd" aria-hidden="true" /> changed most in the last
                  update
                </li>
                <li>
                  <span className="fx-key-dot" aria-hidden="true" /> fill = the neuron’s activation for the
                  followed point
                </li>
              </ul>
            </div>
            <div
              className="fx-say"
              role="status"
              aria-live="polite"
              data-value="fx-message"
              data-phase={phase}
              data-updates={updates}
              data-seed={exp.seed}
              data-lr={exp.lr}
              data-tone={say.tone}
            >
              <p data-value="fx-feedback">{say.text}</p>
              {say.tip && (
                <p className="fx-tip" data-value="fx-feedback-tip">
                  {say.tip}
                </p>
              )}
              {canCompare && (
                <p className="fx-tip" data-value="fx-compare-offer">
                  <button
                    type="button"
                    className="lv-btn p22-btn-sm"
                    data-control="fx-compare"
                    onClick={() => setComparing(true)}
                  >
                    Compare with previous model
                  </button>{' '}
                  <span className="fx-muted">
                    Side by side on the same points — {describeModel(previous.exp.hidden, previous.exp.lr)}{' '}
                    before.
                  </span>
                </p>
              )}
            </div>
          </section>

          <section className="fx-results" aria-label="What your network predicts">
            <div className="fx-panel-head">
              <h2>Decision boundary</h2>
            </div>
            <div className="fx-chart-wrap">
              <Chart
                pts={pts}
                grid={grid}
                wrong={st.wrong}
                testWrong={st.testWrong}
                tests={probes.cur.tests}
                examples={probes.cur.examples}
                onPick={pick}
                onFollow={(i) => setFollow({ kind: 'data', i })}
                follow={followXY}
                label={chartLabel(exp, 'This model')}
                which="current"
              />
            </div>
            {trained ? (
              <div className="fx-tool-row" data-value="fx-tools">
                {testTools}
              </div>
            ) : (
              <p className="p21-hint fx-tools-later">
                Click a point to follow it through the network. After training you can test the network on
                points of your own and on new examples.
              </p>
            )}
            {trained && testNotes}
            <Legend
              extras={[
                'follow',
                ...(probes.cur.examples ? (['examples'] as const) : []),
                ...(probes.cur.tests.length ? (['tests'] as const) : []),
              ]}
            />
            <LossChart history={exp.history} epochs={exp.history.length} />
            <p className="fx-epoch-cap p21-hint">
              An epoch is one complete pass through all the training examples. Each epoch gives the network
              another opportunity to improve its predictions.
            </p>
          </section>
        </div>
      </div>
    </div>
  );
}
