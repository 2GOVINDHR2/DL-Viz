/**
 * The final curriculum experiment: build and train your own neural network (ADR-136, ADR-137; workspace refined in
 * ADR-138 and ADR-139).
 *
 * Two slides of one open experiment: choose a pattern (`Patterns`), then the workspace. Everything shown comes from
 * the learner's own network in the engine (`net.ts`):
 *   - the data: the pattern's points with the learner's noise, split into training and test points; "Generate new
 *     data" draws fresh samples of the same pattern with the same settings;
 *   - the network (the main visual, `LiveNet`): its actual weights, its actual activations for one followed point, and
 *     the connections the last update changed most; any neuron or connection can be selected to see its calculation
 *     (`Inspector`) with the model's own numbers;
 *   - the decision boundary above the training/test loss per epoch, beside the network;
 *   - any change to the data, the structure, an activation or the learning rate builds a fresh network with fresh
 *     parameters and shows its actual initial predictions — nothing trains until the learner presses Train. A trained
 *     model that is replaced is kept, per data set, and can be compared with the next trained one, inline;
 *   - training runs the engine's real epochs inside animation frames, paced by the chosen speed; the speed changes
 *     only how often the page draws, never the computation; one press is one bounded session;
 *   - any earlier epoch can be viewed: its exact parameters are restored from the engine's checkpoints (`Experiment.at`)
 *     and everything — network, calculations, boundary, wrong points, the marker on the loss graph — is that state;
 *     viewing never changes the model and nothing trains from an earlier state;
 *   - the execution trace beneath the workspace (`TracePanel`) records the run instruction by instruction; selecting an
 *     instruction shows the engine's exact state there in the workspace;
 *   - the learner's own points and generated examples are predictions only: never added to the training points. What
 *     testing says is kept apart from what training says.
 * What the page says after training comes from `feedback.ts`, read from evidence about the actual run.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Chart, Legend, groupOf, type Probe } from './Chart';
import { Inspector, fmt } from './Inspector';
import { LiveNet, type Sel } from './LiveNet';
import { LossChart } from './LossChart';
import { Patterns, Preview } from './Patterns';
import { TracePanel, position, type TraceView } from './TracePanel';
import { afterTraining, compare, describeModel, type Comparison, type Feedback } from './feedback';
import {
  ACTS,
  ACT_IDS,
  DATASETS,
  DEFAULT_HIDDEN,
  DEFAULT_LR,
  Experiment,
  LEARNING_RATES,
  ModelState,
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
  type Trace,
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

/** Which state of the network the workspace shows: the latest, an earlier epoch, or a position in the trace. */
type Viewing = { kind: 'latest' } | { kind: 'epoch'; epoch: number } | { kind: 'trace'; view: TraceView };

export const GENERATE_HELP = 'Create a fresh set of points with the same pattern and data settings.';
export const PLACE_HELP = 'Click anywhere on the chart to see how your network classifies a new point.';
export const ESTIMATE_NOTE =
  'This is the network’s estimate for the selected group, not a guarantee that the prediction is correct.';

/** Hints shown once, the first time a control is used ("explain at the point of use"). */
const HINTS = {
  neurons:
    'Neurons give the network flexibility: each one adds a simple piece the boundary can be built from. More neurons, more pieces.',
  layers: 'Layers stack: a new layer combines the shapes made by the layer before it into more complex ones.',
  activation:
    'The activation is what a neuron does with its input z. Each one bends the boundary differently, so a new, untrained network starts with this choice.',
  lr: 'A new network starts with this learning rate. Train it and watch how quickly — and how smoothly — the loss falls.',
  data: 'New data means a new, untrained network. Your trained model is kept, so you can compare again on the same data.',
  continue: 'Continue training keeps this same network learning from where it stopped. Nothing is reset.',
  restart:
    'Start over keeps your settings but gives the network new random starting values. Your last trained model is kept for comparison.',
  speed:
    'Speed only changes how fast you watch. Every epoch is computed in exactly the same way at any speed.',
  step: 'One epoch: every training point goes forward through the network, then each weight and bias is adjusted once.',
  inspect:
    'These are your network’s actual numbers for the followed point. During training they update as the weights change.',
  history:
    'You are looking at your network exactly as it was after that epoch. Viewing it changes nothing; Return to latest to carry on training.',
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

const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const pct = (p: number) => Math.round(Math.max(p, 1 - p) * 100);
/** "Group B — estimated probability 99%": the predicted group and the network's probability for it. */
export const estimate = (p: number) => `Group ${groupOf(p)} — estimated probability ${pct(p)}%`;

/** A segmented control: one choice of a few, each a button that shows whether it is chosen. */
function Segmented<T extends string>({
  label,
  id,
  options,
  value,
  onChange,
  control,
  disabled,
  titles,
}: {
  label: string;
  id: string;
  options: readonly { id: T; name: string }[];
  value: T;
  onChange: (v: T) => void;
  control: (v: T) => string;
  disabled?: boolean;
  titles?: (v: T) => string;
}) {
  return (
    <div className="fx-seg" role="group" aria-labelledby={id}>
      <span className="fx-sr" id={id}>
        {label}
      </span>
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          className="fx-seg-btn"
          aria-pressed={value === o.id}
          data-control={control(o.id)}
          disabled={disabled}
          title={titles?.(o.id)}
          onClick={() => value !== o.id && onChange(o.id)}
        >
          {o.name}
        </button>
      ))}
    </div>
  );
}

/** The followed example's values in the trace, as far as the instruction has computed them. */
function sampleTrace(
  view: TraceView,
  names: string[],
  sizes: number[],
): { trace: Trace; reached: number } | null {
  const s = view.state.sample;
  if (!s) return null;
  let reached = 0;
  const layers = names.map((name, k) => {
    const l = s.layers[name];
    if (l?.a) reached = k + 1;
    const arr = (t: { data: ArrayLike<number> } | undefined) =>
      t ? Array.from(t.data) : Array.from({ length: sizes[k] }, () => 0);
    return { z: arr(l?.z), a: arr(l?.a) };
  });
  return { trace: { input: [s.x.data[0], s.x.data[1]], layers }, reached };
}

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
  /** What training says: set when a session ends, never by testing. */
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [comparing, setComparing] = useState(false);
  /** Testing: the learner's own points and the round of generated examples (predictions only). */
  const [placing, setPlacing] = useState(false);
  const [tests, setTests] = useState<XY[]>([]);
  const [round, setRound] = useState<number | null>(null);
  const [follow, setFollow] = useState<Follow | null>(null);
  const [sel, setSel] = useState<Sel>(null);
  const [viewing, setViewing] = useState<Viewing>({ kind: 'latest' });
  const [dataOpen, setDataOpen] = useState(false);
  const [limitNote, setLimitNote] = useState('');
  const [hint, setHint] = useState<HintId | null>(null);
  const seen = useRef(new Set<HintId>());
  const frame = useRef<number | null>(null);
  const bannerRef = useRef<HTMLDivElement>(null);
  const compareRef = useRef<HTMLElement>(null);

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

  // Opening the comparison brings it into view below the sticky site header (scroll-margin in final.css).
  useEffect(() => {
    if (comparing) compareRef.current?.scrollIntoView?.({ block: 'start' });
  }, [comparing]);

  /** Keep the current model for comparison, if it was trained: one per data set. */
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
    setViewing({ kind: 'latest' });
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
      // The learner's noise and split choices carry over; the data set starts from the first.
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
    setViewing({ kind: 'latest' });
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
    if (!e || phase === 'training' || viewing.kind !== 'latest') return;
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

  /** The earlier state being viewed (null: the latest, which changes in place while training). */
  const past = useMemo((): ModelState | null => {
    if (!exp) return null;
    if (viewing.kind === 'epoch') return exp.at(viewing.epoch);
    if (viewing.kind === 'trace') {
      // Parameters at this instruction, exactly as the engine held them (before initialisation finishes, the rest
      // are their starting values).
      const start = exp.at(0).weights;
      const w = new Map(start);
      for (const [k, v] of Object.entries(viewing.view.state.params)) w.set(k, v.value);
      return new ModelState(exp, w, viewing.view.state.completedEpochs, null);
    }
    return null;
  }, [exp, viewing]);
  const shown = past ?? exp?.latest() ?? null;
  const traceView = viewing.kind === 'trace' ? viewing.view : null;
  const sizes = useMemo(() => [...hidden.map((l) => l.units), 1], [hidden]);
  const traced = useMemo(
    () => (traceView && exp ? sampleTrace(traceView, exp.layerNames(), sizes) : null),
    [traceView, exp, sizes],
  );

  // In the trace, the network follows the example the instruction works on.
  const followXY: XY | null = !pts
    ? null
    : traced && traceView?.state.sample
      ? (pts.xs[pts.train[traceView.state.sample.datasetIndex]] ?? null)
      : !follow
        ? null
        : follow.kind === 'own'
          ? follow.xy
          : (pts.xs[follow.i] ?? null);

  // What the network diagram shows, read from the shown state whenever the page redraws (throttled while training).
  const view = useMemo(() => {
    if (!shown || !followXY) return null;
    return {
      params: shown.params(),
      trace: traced ? traced.trace : shown.trace(followXY),
      update: shown.update,
    };
    // `tick` marks a redraw: the latest model changed in place.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shown, traced, followXY?.[0], followXY?.[1], tick]);

  const res = resFor(hidden);
  const pastGrid = useMemo(() => past?.grid(res) ?? null, [past, res]);
  const pastJudge = useMemo(() => past?.judge() ?? null, [past]);

  const mark = useMemo(() => {
    if (!traceView) return null;
    const ins = traceView.ins;
    if (ins.kind === 'LOAD_INPUT') return { col: 0, edges: false };
    if (ins.kind === 'COMPUTE_LOSS' || ins.kind === 'GRAD_INIT')
      return { col: hidden.length + 1, edges: false };
    if (!ins.path.layer) return null;
    const param = typeof ins.meta.param === 'string' ? ins.meta.param : '';
    return {
      col: Number(ins.path.layer.slice(1)),
      edges: ['MATMUL', 'GRAD_MATMUL_W', 'GRAD_MATMUL_X'].includes(ins.kind) || param.endsWith('.W'),
    };
  }, [traceView, hidden.length]);

  const previous = snaps.current.previous(exp);
  // The learner's points and generated examples: predictions of the shown state (and, when comparing, of the
  // previous model too), recomputed whenever either changes.
  const probes = useMemo(() => {
    if (!exp || !shown) return null;
    const ex = round !== null ? newExamples(exp.data, round) : null;
    const of = (m: { predictAt: (xy: XY[]) => number[] }) => ({
      tests: m.predictAt(tests).map((p, i) => ({ xy: tests[i], p }) as Probe),
      examples: ex
        ? m.predictAt(ex.xs).map((p, i) => ({ xy: ex.xs[i], p, y: ex.ys[i] }) as Probe)
        : undefined,
    });
    const cur = of(shown);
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
  }, [exp, shown, tests, round, comparing, previous, grid]);

  if (slide === 'choose' || !data || !exp || !grid || !pts || !view || !probes || !shown)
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
  const latest = viewing.kind === 'latest';
  const canCompare = previous !== undefined && trained && ended && latest;
  const wrong = pastJudge?.wrong ?? st.wrong;
  const testWrong = pastJudge?.testWrong ?? st.testWrong;
  const shownGrid = pastGrid ?? grid;
  const shownEpoch =
    viewing.kind === 'epoch' ? viewing.epoch : viewing.kind === 'trace' ? past!.epoch : updates;
  const exWrong = probes.cur.examples?.filter((u) => (u.p >= 0.5 ? 1 : 0) !== u.y).length ?? 0;
  const lastTest = probes.cur.tests.at(-1);
  const lastOld = probes.old?.tests.at(-1);
  const layers = hidden.length + 1;
  const historyOk = trained && !running && !comparing;
  const noTrain = !latest || comparing;
  const noTrainWhy = comparing ? 'Go back to the workspace to train' : 'Return to the latest state to train';

  const goEpoch = (n: number) => {
    const e = Math.max(0, Math.min(updates, n));
    setViewing(e === updates ? { kind: 'latest' } : { kind: 'epoch', epoch: e });
    if (e !== updates) showHint('history');
  };
  const toLatest = () => setViewing({ kind: 'latest' });

  const status = (): Feedback => {
    if (viewing.kind === 'epoch') {
      const h = exp.history[viewing.epoch];
      return {
        tone: 'info',
        text:
          viewing.epoch === 0
            ? `Before training: the network’s random starting values. ${pts.train.length - wrong.length} of ${pts.train.length} training points happen to be on the correct side.`
            : `After epoch ${viewing.epoch}: ${pts.train.length - wrong.length} of ${pts.train.length} training points on the correct side; training loss ${h.train.toFixed(3)}, test loss ${h.test.toFixed(3)}.`,
        tip: `Your network has trained ${plural(updates, 'epoch')} in all.`,
      };
    }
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
    if (!followXY) return '';
    const where = `(${fmt(followXY[0])}, ${fmt(followXY[1])})`;
    if (traceView?.state.sample) {
      const i = pts.train[traceView.state.sample.datasetIndex];
      return `training example ${traceView.state.sample.datasetIndex + 1} (group ${pts.ys[i] ? 'B' : 'A'}) at ${where}`;
    }
    if (!follow) return '';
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

  const chartLabel = (w: number, tw: number, which: string, m: Experiment) =>
    `${which} (${describeModel(m.hidden, m.lr)}): ${m.pts.train.length - w} of ${m.pts.train.length} training points and ${m.pts.test.length - tw} of ${m.pts.test.length} test points on the correct side.`;

  /* ------------------------------------------------------------ testing: tools and what they found */
  const testTools = (
    <div className="fx-tool-row" data-value="fx-tools">
      <button
        type="button"
        className="lv-btn"
        aria-pressed={placing}
        data-control="fx-test-toggle"
        onClick={() => setPlacing((t) => !t)}
      >
        {placing ? 'Stop placing' : 'Place test points'}
      </button>
      <button
        type="button"
        className="lv-btn"
        data-control="fx-examples"
        title="Fresh examples from the same pattern and noise, never trained on"
        onClick={() => setRound((r) => (r === null ? 0 : r + 1))}
      >
        {round === null ? 'Generate new examples' : 'Generate different examples'}
      </button>
      {(tests.length > 0 || round !== null) && (
        <button
          type="button"
          className="lv-btn"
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
    </div>
  );
  const examplesLine = probes.cur.examples ? (
    <p className="fx-test-result" data-value="fx-examples-result" data-wrong={exWrong}>
      {viewing.kind === 'epoch'
        ? `After epoch ${viewing.epoch}, the network`
        : probes.old
          ? 'The current model'
          : 'The network'}{' '}
      classified{' '}
      <b>
        {probes.cur.examples.length - exWrong} of the {probes.cur.examples.length}
      </b>{' '}
      new examples correctly (
      {Math.round(((probes.cur.examples.length - exWrong) / probes.cur.examples.length) * 100)}% accuracy).
      {exWrong === 0
        ? ' It has learned the pattern, not just the training points.'
        : exWrong <= 3
          ? ' The few it got wrong lie close to the boundary.'
          : ' Its boundary doesn’t follow the pattern everywhere.'}{' '}
      {probes.old?.examples && (
        <span data-value="fx-examples-previous">
          {' '}
          The previous model classified{' '}
          <b>
            {probes.old.examples.length -
              probes.old.examples.filter((u) => (u.p >= 0.5 ? 1 : 0) !== u.y).length}{' '}
            of the {probes.old.examples.length}
          </b>{' '}
          correctly.
        </span>
      )}{' '}
      <span className="fx-muted">
        These points come from the same pattern and noise;{' '}
        {probes.old ? 'neither network has' : 'the network has never'} trained on them.
      </span>
    </p>
  ) : null;
  const testNotes = (
    <div className="fx-testing" data-value="fx-testing">
      {placing && (
        <p className="fx-placing" data-value="fx-placing" role="status">
          <span className="fx-placing-dot" aria-hidden="true" />
          <span>
            <b>Placing test points.</b> {PLACE_HELP}{' '}
            <span className="fx-muted">You can also focus the chart and use the arrow keys and Enter.</span>
          </span>
        </p>
      )}
      {lastTest && (
        <div className="fx-test-result" data-value="fx-test-note" aria-live="polite">
          {lastOld ? (
            <p>
              Current model: <b>{estimate(lastTest.p)}</b>. Previous model: <b>{estimate(lastOld.p)}</b>.{' '}
              {groupOf(lastTest.p) === groupOf(lastOld.p)
                ? 'The two models agree on this point.'
                : 'The two models disagree on this point.'}
            </p>
          ) : (
            <p>
              Predicted: <b>{estimate(lastTest.p)}</b>
            </p>
          )}
          <p className="fx-muted">
            {ESTIMATE_NOTE} A point you place has no correct answer, so it is never marked right or wrong.
          </p>
        </div>
      )}
      {examplesLine}
    </div>
  );

  /* ------------------------------------------------------------ comparison, inline in the workspace */
  const comparisonView = (() => {
    if (!comparing || !previous || !comparison) return null;
    const pe = previous.exp;
    const dis = [...probes.cur.tests, ...(probes.cur.examples ?? [])].filter((q) => q.disagree).length;
    const probeCount = probes.cur.tests.length + (probes.cur.examples?.length ?? 0);
    const fig = (which: 'previous' | 'current') => {
      const m = which === 'current' ? exp : pe;
      const pr = which === 'current' ? probes.cur : (probes.old ?? probes.cur);
      const name = which === 'previous' ? 'Previous model' : 'Current model';
      return (
        <figure className="fx-fig" data-value={which === 'previous' ? 'fx-previous' : 'fx-current'}>
          <figcaption>
            <b>{name}</b>
            <span className="fx-fig-id" data-value={`fx-${which}-id`}>
              {describeModel(m.hidden, m.lr)} · {plural(m.status.updates, 'epoch')}
            </span>
            <span>
              <span data-value={`fx-${which}-wrong`}>{m.status.wrong.length}</span> wrong in training ·{' '}
              <span data-value={`fx-${which}-test-wrong`}>{m.status.testWrong.length}</span> wrong in testing
            </span>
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
            label={chartLabel(m.status.wrong.length, m.status.testWrong.length, name, m)}
            which={which}
          />
        </figure>
      );
    };
    return (
      <section
        className="fx-compare"
        data-value="fx-compare-view"
        aria-labelledby="fx-compare-h"
        ref={compareRef}
      >
        <div className="fx-compare-head">
          <div>
            <h2 id="fx-compare-h">Comparing with your previous model</h2>
            <p className="p21-hint">
              Both were trained on exactly the same points ({DATASETS[data.dataset].name},{' '}
              {data.noise === 'none' ? 'no' : NOISE[data.noise].name.toLowerCase()} noise, {data.trainPct}%
              training) and are drawn on the same scale. Points you place or generate appear on both,
              predicted by each model separately.
            </p>
          </div>
          <button
            type="button"
            className="lv-btn"
            data-control="fx-compare-close"
            onClick={() => setComparing(false)}
          >
            Back to workspace
          </button>
        </div>
        <div className="fx-compare-grid">
          {fig('previous')}
          {fig('current')}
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
              On your test points the models{' '}
              {dis === 0 ? 'agree everywhere' : `disagree on ${plural(dis, 'point')}`}.
            </span>
          )}
        </p>
        <div className="fx-say" data-value="fx-message" data-tone={comparison.feedback.tone} role="status">
          <p data-value="fx-feedback">{comparison.feedback.text}</p>
          {comparison.feedback.tip && <p className="fx-tip">{comparison.feedback.tip}</p>}
        </div>
        {testTools}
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
    );
  })();

  /* ------------------------------------------------------------ the workspace */
  const smallTest = pts.test.length < 20;
  const lrIndex = LEARNING_RATES.indexOf(exp.lr as (typeof LEARNING_RATES)[number]);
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
                {data.noise === 'none' ? 'no' : NOISE[data.noise].name.toLowerCase()} noise
                {data.arrangement > 0 ? ` · data set ${data.arrangement + 1}` : ''}
              </span>
            </span>
          </div>
          <div className="fx-top-btns">
            <button
              type="button"
              className="lv-btn"
              data-control="fx-new-data"
              title={GENERATE_HELP}
              aria-describedby="fx-new-data-help"
              disabled={running}
              onClick={() => changeData({ ...data, arrangement: data.arrangement + 1 })}
            >
              Generate new data
            </button>
            <span id="fx-new-data-help" className="fx-sr">
              {GENERATE_HELP} A new, untrained network starts.
            </span>
            <button
              type="button"
              className="lv-btn"
              aria-expanded={dataOpen}
              aria-controls="fx-data-panel"
              data-control="fx-data-settings"
              onClick={() => setDataOpen((o) => !o)}
            >
              Data settings
            </button>
            <button
              type="button"
              className="lv-btn"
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
              <label htmlFor="fx-split" className="fx-ctl-label">
                Training / test split
              </label>
              <p className="fx-split-value" data-value="fx-split-value">
                <span>
                  <b>{data.trainPct}%</b> training
                </span>
                <span>
                  <b>{100 - data.trainPct}%</b> test
                </span>
              </p>
              <div
                className="fx-range"
                style={{
                  ['--fill' as string]: `${((data.trainPct - SPLIT.min) / (SPLIT.max - SPLIT.min)) * 100}%`,
                }}
              >
                <input
                  id="fx-split"
                  type="range"
                  min={SPLIT.min}
                  max={SPLIT.max}
                  step={SPLIT.step}
                  value={data.trainPct}
                  disabled={running}
                  aria-valuetext={`${data.trainPct} percent training, ${100 - data.trainPct} percent test`}
                  data-control="fx-split"
                  onChange={(e) => changeData({ ...data, trainPct: Number(e.target.value) })}
                />
                <div className="fx-ticks" aria-hidden="true">
                  {[50, 60, 70, 80, 90].map((v) => (
                    <span key={v}>{v}%</span>
                  ))}
                </div>
              </div>
              <p className="p21-hint">
                Test points are held back: the network never trains on them, so they show how it does on
                points it hasn’t seen.
                {smallTest &&
                  ` With only ${pts.test.length} test points, the test loss will jump around more — each one counts for a lot.`}
              </p>
            </div>
            <div className="fx-data-item">
              <span className="fx-ctl-label" id="fx-noise-l">
                Noise
              </span>
              <Segmented
                label="Noise"
                id="fx-noise-sr"
                options={NOISE_IDS.map((n: Noise) => ({ id: n, name: NOISE[n].name }))}
                value={data.noise}
                onChange={(n) => changeData({ ...data, noise: n })}
                control={(n) => `fx-noise:${n}`}
                disabled={running}
              />
              <p className="p21-hint">
                Moves every point a random distance from where the pattern puts it. The groups stay the same,
                but their edges blur and can overlap.
              </p>
            </div>
            <p className="p21-hint fx-data-note">
              {GENERATE_HELP} Any change to the data starts a new, untrained network; your trained model is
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
              <button
                type="button"
                className="lv-btn lv-btn-primary"
                data-control="fx-train"
                disabled={noTrain}
                title={noTrain ? noTrainWhy : 'Carry on exactly from here'}
                onClick={run}
              >
                Resume
              </button>
            ) : ended ? (
              <button
                type="button"
                className="lv-btn lv-btn-primary"
                data-control="fx-train"
                disabled={noTrain}
                title={noTrain ? noTrainWhy : 'Keep training this same network from where it stopped'}
                onClick={() => start(true)}
              >
                Continue training
              </button>
            ) : (
              <button
                type="button"
                className="lv-btn lv-btn-primary"
                data-control="fx-train"
                disabled={noTrain}
                title={noTrain ? noTrainWhy : 'Train this network on the training points'}
                onClick={() => start(false)}
              >
                Train
              </button>
            )}
            <button
              type="button"
              className="lv-btn"
              data-control="fx-step"
              disabled={running || noTrain}
              title={noTrain ? noTrainWhy : 'Run exactly one epoch, then pause'}
              onClick={stepOnce}
            >
              Step
            </button>
            <button
              type="button"
              className="lv-btn"
              data-control="fx-stop"
              disabled={!(running || phase === 'paused')}
              title="End this training session now; you can continue later"
              onClick={stop}
            >
              Stop
            </button>
            <button
              type="button"
              className="lv-btn"
              data-control="fx-new"
              disabled={!trained || running}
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
            <span className="fx-ctl-label" id="fx-speed-l">
              Speed
            </span>
            <Segmented
              label="Training speed"
              id="fx-speed-sr"
              options={(Object.keys(SPEEDS) as Speed[]).map((s) => ({ id: s, name: SPEEDS[s].name }))}
              value={speed}
              onChange={(s) => {
                setSpeed(s);
                showHint('speed');
              }}
              control={(s) => `fx-speed:${s}`}
              titles={() => 'Changes only how fast you watch; every epoch is computed the same way'}
            />
          </div>
          {trained && (
            <div className="fx-histnav" role="group" aria-label="Training history" data-value="fx-history">
              <span className="fx-ctl-label">History</span>
              <button
                type="button"
                className="lv-btn"
                data-control="fx-epoch-prev"
                disabled={!historyOk || shownEpoch === 0}
                onClick={() => goEpoch(shownEpoch - 1)}
              >
                <span aria-hidden="true">‹ </span>Previous epoch
              </button>
              <span
                className="fx-histnav-at"
                data-value="fx-history-epoch"
                data-epoch={shownEpoch}
                aria-live="polite"
              >
                Epoch <b>{shownEpoch}</b> of {updates}
              </span>
              <button
                type="button"
                className="lv-btn"
                data-control="fx-epoch-next"
                disabled={!historyOk || shownEpoch >= updates}
                onClick={() => goEpoch(shownEpoch + 1)}
              >
                Next epoch<span aria-hidden="true"> ›</span>
              </button>
              <button
                type="button"
                className="lv-btn"
                data-control="fx-epoch-latest"
                disabled={latest || running}
                onClick={toLatest}
              >
                Return to latest
              </button>
            </div>
          )}
        </div>
        <HintLine hint={hint} where={['continue', 'restart', 'step', 'lr', 'speed', 'history']} />

        {!latest && !comparing && (
          <div
            className="fx-banner"
            ref={bannerRef}
            data-value="fx-banner"
            data-kind={viewing.kind}
            role="status"
          >
            <p>
              {viewing.kind === 'epoch' ? (
                <>
                  <b>Viewing an earlier training state — Epoch {viewing.epoch}</b>
                  <span>
                    The network, its calculations, the boundary and the loss graph show it exactly as it was.
                    Your network itself is unchanged.
                  </span>
                </>
              ) : (
                <>
                  <b>Viewing the execution trace — {position(traceView!.ins, layers, pts.train.length)}</b>
                  <span>
                    The network shows the parameters at this instruction
                    {traced ? ' and this example’s values as far as they have been computed' : ''}.
                  </span>
                </>
              )}
            </p>
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              data-control="fx-latest"
              onClick={toLatest}
            >
              Return to latest
            </button>
          </div>
        )}

        {comparisonView ?? (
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
                  reached={traced?.reached}
                  mark={mark}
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
                    following={
                      traced && traced.reached < layers
                        ? `For ${followText}, at this instruction (later layers not yet computed: shown as 0):`
                        : `For the followed point, ${followText}:`
                    }
                  />
                )}
              </div>
              <div className="fx-net-foot">
                <p className="p21-hint fx-following" data-value="fx-following">
                  Following {followText}.{' '}
                  {!traced && (
                    <button
                      type="button"
                      className="fx-link"
                      data-control="fx-follow-next"
                      onClick={nextFollow}
                    >
                      Follow another point
                    </button>
                  )}
                </p>
                <ul className="fx-net-key" aria-label="How to read the network">
                  <li>
                    <span className="fx-key-line fx-key-pos" aria-hidden="true" /> positive weight
                  </li>
                  <li>
                    <span className="fx-key-line fx-key-neg" aria-hidden="true" /> negative weight
                  </li>
                  {!traceView && (
                    <li>
                      <span className="fx-key-line fx-key-upd" aria-hidden="true" /> changed most in{' '}
                      {latest ? 'the last update' : `epoch ${shownEpoch}`}
                    </li>
                  )}
                  {traceView && (
                    <li>
                      <span className="fx-key-line fx-key-sel" aria-hidden="true" /> used by this instruction
                    </li>
                  )}
                  <li>
                    <span className="fx-key-dot" aria-hidden="true" /> fill = the neuron’s output for the
                    followed point
                  </li>
                </ul>
              </div>

              <div className="fx-layers" data-value="fx-layers">
                <div className="fx-lcard fx-lcard-fixed">
                  <span className="fx-lcard-title">Inputs</span>
                  <span className="fx-lcard-sub">2 values: x₁ and x₂</span>
                </div>
                {hidden.map((l, i) => {
                  const less = canChange(hidden, 'removeNeuron', i);
                  const more = canChange(hidden, 'addNeuron', i);
                  return (
                    <div
                      key={i}
                      className="fx-lcard"
                      data-layer={i}
                      role="group"
                      aria-label={`Layer ${i + 1}`}
                    >
                      <div className="fx-lcard-head">
                        <span className="fx-lcard-title">Layer {i + 1}</span>
                        <button
                          type="button"
                          className="fx-icon-btn"
                          aria-label={`Remove layer ${i + 1}`}
                          title="Remove this layer"
                          data-control={`fx-remove:${i}`}
                          disabled={running}
                          onClick={() => change('removeLayer', i)}
                        >
                          ×
                        </button>
                      </div>
                      <div className="fx-stepper">
                        <button
                          type="button"
                          className="fx-step-btn"
                          aria-label={`Fewer neurons in layer ${i + 1}`}
                          title={less.ok ? 'One neuron fewer' : less.why}
                          data-control={`fx-less:${i}`}
                          aria-disabled={!less.ok}
                          disabled={running}
                          onClick={() => change('removeNeuron', i)}
                        >
                          −
                        </button>
                        <span className="fx-stepper-val" aria-live="polite">
                          <b data-value={`fx-units:${i}`}>{l.units}</b> {l.units === 1 ? 'neuron' : 'neurons'}
                        </span>
                        <button
                          type="button"
                          className="fx-step-btn"
                          aria-label={`More neurons in layer ${i + 1}`}
                          title={more.ok ? 'One neuron more' : more.why}
                          data-control={`fx-more:${i}`}
                          aria-disabled={!more.ok}
                          disabled={running}
                          onClick={() => change('addNeuron', i)}
                        >
                          +
                        </button>
                      </div>
                      <Segmented
                        label={`Activation of layer ${i + 1}`}
                        id={`fx-act-l${i}`}
                        options={ACT_IDS.map((a) => ({ id: a, name: ACTS[a].name }))}
                        value={l.act}
                        onChange={(a) => setAct(i, a)}
                        control={(a) => `fx-act:${i}:${a}`}
                        disabled={running}
                        titles={(a) => `${ACTS[a].describe} Choosing it starts a new, untrained network.`}
                      />
                    </div>
                  );
                })}
                <div className="fx-lcard fx-lcard-fixed">
                  <span className="fx-lcard-title">Output</span>
                  <span className="fx-lcard-sub">1 neuron · Sigmoid (always)</span>
                  <span className="fx-lcard-sub fx-muted">Its value is the probability of group B.</span>
                </div>
                <button
                  type="button"
                  className="fx-lcard fx-lcard-add"
                  data-control="fx-add-layer"
                  aria-disabled={!canChange(hidden, 'addLayer').ok}
                  disabled={running}
                  onClick={() => change('addLayer')}
                >
                  <span aria-hidden="true">+</span> Add a layer
                </button>
              </div>
              <p className="fx-build-note" data-value="fx-build-note">
                <span data-value="fx-size">{paramCount(hidden)} weights and biases.</span> Changing the
                structure, an activation or the learning rate starts a new, untrained network; your trained
                one is kept for comparison.
              </p>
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

              <div className="fx-lr" data-value="fx-lr-row">
                <div className="fx-lr-head">
                  <label htmlFor="fx-lr" className="fx-ctl-label">
                    Learning rate
                  </label>
                  <b className="fx-lr-value" data-value="fx-lr-value" data-lr={exp.lr}>
                    {exp.lr}
                  </b>
                </div>
                <div
                  className="fx-range"
                  style={{ ['--fill' as string]: `${(lrIndex / (LEARNING_RATES.length - 1)) * 100}%` }}
                >
                  <input
                    id="fx-lr"
                    type="range"
                    min={0}
                    max={LEARNING_RATES.length - 1}
                    step={1}
                    value={lrIndex}
                    disabled={running}
                    aria-valuetext={`${exp.lr}`}
                    aria-describedby="fx-lr-help"
                    data-control="fx-lr"
                    onChange={(e) => chooseLr(LEARNING_RATES[Number(e.target.value)])}
                  />
                  <div className="fx-ticks" aria-hidden="true">
                    {LEARNING_RATES.map((r) => (
                      <span key={r} data-on={r === exp.lr ? 'true' : undefined}>
                        {r}
                      </span>
                    ))}
                  </div>
                </div>
                <div className="fx-lr-ends" aria-hidden="true">
                  <span>Smaller, steadier steps</span>
                  <span>Larger, faster steps</span>
                </div>
                <p className="fx-lr-note" id="fx-lr-help" data-value="fx-train-help">
                  The learning rate controls how large each parameter adjustment is during learning. Each mark
                  is about three times the one before. Too small and learning is slow; too large and the loss
                  can jump around instead of falling.
                </p>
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
                data-viewing={viewing.kind}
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
                      className="lv-btn"
                      data-control="fx-compare"
                      onClick={() => {
                        setSel(null);
                        setComparing(true);
                      }}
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
                {!latest && (
                  <span className="fx-at-chip" data-value="fx-at-chip">
                    {traceView && traceView.ins.path.epoch !== null
                      ? `During epoch ${traceView.ins.path.epoch + 1}`
                      : traceView
                        ? 'Before training'
                        : `Epoch ${shownEpoch}`}
                  </span>
                )}
              </div>
              <div className="fx-chart-wrap">
                <Chart
                  pts={pts}
                  grid={shownGrid}
                  wrong={wrong}
                  testWrong={testWrong}
                  tests={probes.cur.tests}
                  examples={probes.cur.examples}
                  onPick={pick}
                  onFollow={traced ? undefined : (i) => setFollow({ kind: 'data', i })}
                  follow={followXY}
                  label={chartLabel(
                    wrong.length,
                    testWrong.length,
                    latest ? 'This model' : `Epoch ${shownEpoch}`,
                    exp,
                  )}
                  which="current"
                />
              </div>
              {trained ? (
                testTools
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
              <LossChart
                history={exp.history}
                epochs={exp.history.length}
                marker={latest ? null : shownEpoch}
              />
              <p className="fx-epoch-cap p21-hint">
                An epoch is one complete pass through all the training examples. Each epoch gives the network
                another opportunity to improve its predictions.
              </p>
            </section>
          </div>
        )}

        <TracePanel
          exp={exp}
          updates={updates}
          busy={running}
          view={traceView}
          onOpen={(v) => {
            setComparing(false);
            setViewing({ kind: 'trace', view: v });
            setHint(null);
          }}
          onLatest={toLatest}
          onShow={() => bannerRef.current?.scrollIntoView?.({ block: 'start' })}
        />
      </div>
    </div>
  );
}
