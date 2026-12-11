/**
 * The final curriculum experiment: build and train your own neural network (ADR-136).
 *
 * Choose a dataset → build a network → train it → watch its decision boundary develop → experiment again.
 * Everything shown comes from the learner's own network in the engine (`net.ts`): the regions and the boundary are the
 * network's predictions over the input square, recomputed while it trains. Training runs a few updates per animation
 * frame, within a time budget, so the page stays responsive even for the largest network allowed.
 */
import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { contourSegments } from '../viz/contour';
import {
  DATASETS,
  DATASET_IDS,
  Experiment,
  STEP_SIZES,
  Stopper,
  canChange,
  paramCount,
  points,
  type Change,
  type DatasetId,
  type Grid,
  type Outcome,
  type StepId,
} from './net';
import '../learning/learning.css';
import '../page22/page22.css';
import '../page21/page21.css';
import './final.css';

/** The chart is drawn in a square of this many units. */
const S = 480;
/** Grid cells per side for the predicted regions and the boundary: a little coarser for large networks, whose
 * predictions over the grid cost more (the regions are drawn smoothed either way). */
const resFor = (hidden: number[]): number => (paramCount(hidden) > 1200 ? 32 : 44);
/** Milliseconds of training per animation frame. */
const BUDGET = 12;

type Phase = 'ready' | 'training' | 'paused' | Outcome;

const DEFAULT_HIDDEN = [4];

export function BuildNetwork() {
  const [dataset, setDataset] = useState<DatasetId>('linear');
  const [hidden, setHidden] = useState<number[]>(DEFAULT_HIDDEN);
  const [step, setStep] = useState<StepId>('balanced');
  const seedRef = useRef(1);
  const expRef = useRef<Experiment>(new Experiment('linear', DEFAULT_HIDDEN, 1, 'balanced'));
  const stopperRef = useRef(new Stopper());
  const [phase, setPhase] = useState<Phase>('ready');
  const [grid, setGrid] = useState<Grid>(() => expRef.current.grid(resFor(DEFAULT_HIDDEN)));
  const [wrong, setWrong] = useState<number[]>(() => expRef.current.status.wrong);
  const [limitNote, setLimitNote] = useState('');
  const frame = useRef<number | null>(null);

  const halt = useCallback(() => {
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    frame.current = null;
  }, []);
  useEffect(() => halt, [halt]);

  /** A new experiment: a fresh network (new random starting connections) for this dataset and architecture. */
  const fresh = useCallback(
    (d: DatasetId, h: number[], s: StepId) => {
      halt();
      seedRef.current += 1;
      const e = new Experiment(d, h, seedRef.current, s);
      expRef.current = e;
      stopperRef.current = new Stopper();
      setGrid(e.grid(resFor(e.hidden)));
      setWrong(e.status.wrong);
      setPhase('ready');
    },
    [halt],
  );

  const run = useCallback(() => {
    const e = expRef.current;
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
        return;
      }
      frame.current = requestAnimationFrame(tick);
    };
    setPhase('training');
    frame.current = requestAnimationFrame(tick);
  }, []);

  const train = () => run();
  const stop = () => {
    halt();
    setPhase('paused');
  };
  const carryOn = () => {
    stopperRef.current = new Stopper();
    run();
  };

  const chooseDataset = (d: DatasetId) => {
    if (d === dataset) return;
    setDataset(d);
    setLimitNote('');
    fresh(d, hidden, step);
  };

  const change = (c: Change, layer = 0) => {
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
    setHidden(next);
    fresh(dataset, next, step);
  };

  const chooseStep = (s: StepId) => {
    setStep(s);
    expRef.current.setStep(s);
  };

  const exp = expRef.current;
  const updates = exp.status.updates;
  const running = phase === 'training';

  return (
    <div className="lr fx" data-page="build-network">
      <h1>Build and Train Your Own Neural Network</h1>
      <p className="p21-lede">
        Pick a pattern, build a network, and train it. The coloured regions show what your network predicts
        everywhere; the line between them is its decision boundary.
      </p>
      <div className="fx-layout">
        <section className="fx-main" aria-label="Decision boundary">
          <Boundary dataset={dataset} grid={grid} wrong={wrong} />
          <Legend />
          <p
            className="fx-say"
            role="status"
            aria-live="polite"
            data-value="fx-message"
            data-phase={phase}
            data-updates={updates}
          >
            {message(phase, wrong.length, hidden, updates)}
          </p>
        </section>
        <div className="fx-side">
          <section className="fx-panel" aria-labelledby="fx-data-h">
            <h2 id="fx-data-h">1 · Choose a pattern</h2>
            <div className="s3-choices fx-choices" role="group" aria-label="Dataset">
              {DATASET_IDS.map((d) => (
                <button
                  key={d}
                  type="button"
                  className="lv-btn p22-btn-sm"
                  aria-pressed={d === dataset}
                  data-control={`fx-data:${d}`}
                  onClick={() => chooseDataset(d)}
                >
                  {DATASETS[d].name}
                </button>
              ))}
            </div>
            <p className="p21-hint" data-value="fx-pattern">
              {DATASETS[dataset].pattern}
            </p>
          </section>

          <section className="fx-panel" aria-labelledby="fx-build-h">
            <h2 id="fx-build-h">2 · Build the network</h2>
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
                      data-control={`fx-less:${i}`}
                      aria-disabled={!canChange(hidden, 'removeNeuron', i).ok}
                      onClick={() => change('removeNeuron', i)}
                    >
                      −
                    </button>
                    <button
                      type="button"
                      className="lv-btn p22-btn-sm"
                      aria-label={`Add neurons to layer ${i + 1}`}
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
                No hidden layers: the inputs connect straight to the output.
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
            <p className="fx-limit" aria-live="polite" data-value="fx-limit">
              {limitNote}
            </p>
          </section>

          <section className="fx-panel" aria-labelledby="fx-train-h">
            <h2 id="fx-train-h">3 · Train it</h2>
            <div className="lv-row fx-train-row">
              {running ? (
                <button type="button" className="lv-btn lv-btn-primary" data-control="fx-stop" onClick={stop}>
                  Stop
                </button>
              ) : phase === 'paused' ? (
                <button type="button" className="lv-btn lv-btn-primary" data-control="fx-train" onClick={run}>
                  Continue
                </button>
              ) : (
                <button
                  type="button"
                  className="lv-btn lv-btn-primary"
                  data-control="fx-train"
                  disabled={phase !== 'ready'}
                  onClick={train}
                >
                  Train
                </button>
              )}
              <button
                type="button"
                className="lv-btn"
                data-control="fx-new"
                onClick={() => fresh(dataset, hidden, step)}
              >
                Start a new experiment
              </button>
            </div>
            <details className="fx-more" data-value="fx-options">
              <summary>More training options</summary>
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
                How big each adjustment to the connections is. {STEP_SIZES[step].note}
              </p>
              <button
                type="button"
                className="lv-btn p22-btn-sm"
                data-control="fx-continue"
                disabled={phase !== 'stuck' && phase !== 'limit'}
                onClick={carryOn}
              >
                Continue training
              </button>
              <p className="p21-hint">Keeps training this network from where it stopped.</p>
            </details>
          </section>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ what the learner reads */

function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`;
}

function message(phase: Phase, wrong: number, hidden: number[], updates: number): string {
  const off = `${plural(wrong, 'point is', 'points are')} on the wrong side.`;
  switch (phase) {
    case 'ready':
      return 'A new network with random starting connections: its first boundary is only a guess. Press Train to watch it learn.';
    case 'training':
      return `Training: the boundary moves as the network adjusts its connections. ${off}`;
    case 'paused':
      return `Paused. ${wrong === 0 ? 'Every point is on the right side so far.' : off} Press Continue to keep going.`;
    case 'learned':
      return hidden.length === 0
        ? 'The network has learned to separate these groups. A straight boundary was enough for this pattern.'
        : 'The network has learned to separate these groups. Its hidden neurons let the boundary take the shape the pattern needs.';
    case 'stuck': {
      const head =
        wrong <= 3
          ? `The network has stopped improving. It is still struggling with ${plural(wrong, 'point', 'points')}.`
          : `The network has stopped improving. ${off}`;
      const hint =
        hidden.length === 0
          ? 'With no hidden layer, it can only draw a straight boundary. Try adding a layer.'
          : 'Its boundary cannot bend enough. Try more neurons or another layer.';
      return `${head} ${hint}`;
    }
    case 'limit':
      return `The network is still struggling to separate some of the points, though it was still improving when training reached its limit (${updates} adjustments). You can continue training under More training options.`;
  }
}

/* ------------------------------------------------------------------ the decision boundary */

function useThemeKey(): number {
  // The region image is painted with the theme's colours; repaint when the theme changes.
  const [k, setK] = useState(0);
  useEffect(() => {
    const bump = () => setK((v) => v + 1);
    const mo = new MutationObserver(bump);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    const mq = window.matchMedia?.('(prefers-color-scheme: dark)');
    mq?.addEventListener?.('change', bump);
    return () => {
      mo.disconnect();
      mq?.removeEventListener?.('change', bump);
    };
  }, []);
  return k;
}

function rgb(color: string): [number, number, number] {
  const m = /^#([0-9a-f]{6})$/i.exec(color.trim());
  if (m) {
    const n = parseInt(m[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const p = color.match(/\d+(\.\d+)?/g)?.map(Number) ?? [128, 128, 128];
  return [p[0], p[1], p[2]];
}

function regionImage(grid: Grid, a: [number, number, number], b: [number, number, number]): string {
  const n = grid.resolution;
  const canvas = document.createElement('canvas');
  canvas.width = n;
  canvas.height = n;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  const img = ctx.createImageData(n, n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      const p = grid.values[r * n + c];
      const col = p >= 0.5 ? b : a;
      // Stronger colour where the network is more certain.
      const alpha = 0.1 + 0.32 * Math.min(1, Math.abs(p - 0.5) * 2);
      const k = ((n - 1 - r) * n + c) * 4; // rows run from the low end of the second input: flip for the image
      img.data[k] = col[0];
      img.data[k + 1] = col[1];
      img.data[k + 2] = col[2];
      img.data[k + 3] = Math.round(alpha * 255);
    }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL();
}

function Boundary({ dataset, grid, wrong }: { dataset: DatasetId; grid: Grid; wrong: number[] }) {
  const pts = points(dataset);
  const [x0, x1, y0, y1] = grid.bounds;
  const X = (x: number) => ((x - x0) / (x1 - x0)) * S;
  const Y = (y: number) => S - ((y - y0) / (y1 - y0)) * S;
  const ref = useRef<SVGSVGElement>(null);
  const theme = useThemeKey();
  const [colors, setColors] = useState<[[number, number, number], [number, number, number]] | null>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const cs = getComputedStyle(el);
    setColors([
      rgb(cs.getPropertyValue('--fx-a') || '#2563c9'),
      rgb(cs.getPropertyValue('--fx-b') || '#c2620c'),
    ]);
  }, [theme]);
  const image = useMemo(() => (colors ? regionImage(grid, colors[0], colors[1]) : ''), [grid, colors]);
  const segs = useMemo(() => contourSegments(grid, 0.5), [grid]);
  const path = segs.map(
    (s) => `M${X(s[0]).toFixed(1)} ${Y(s[1]).toFixed(1)}L${X(s[2]).toFixed(1)} ${Y(s[3]).toFixed(1)}`,
  );
  const bad = new Set(wrong);
  const right = pts.xs.length - wrong.length;
  return (
    <svg
      ref={ref}
      className="fx-chart"
      viewBox={`0 0 ${S} ${S}`}
      role="img"
      aria-label={`${DATASETS[dataset].name}: ${right} of ${pts.xs.length} points are on the correct side of the network's boundary.`}
      data-value="fx-boundary"
      data-wrong={wrong.length}
    >
      <rect className="fx-chart-bg" x={0} y={0} width={S} height={S} />
      {image && (
        <image
          href={image}
          x={0}
          y={0}
          width={S}
          height={S}
          preserveAspectRatio="none"
          data-value="fx-regions"
        />
      )}
      <path className="fx-line" d={path.join('')} data-value="fx-line" data-segments={segs.length} />
      <g data-value="fx-points">
        {pts.xs.map(([x, y], i) => {
          const cx = X(x);
          const cy = Y(y);
          const g = pts.ys[i] >= 0.5 ? 'b' : 'a';
          const off = bad.has(i);
          return (
            <g key={i} data-group={g} data-wrong={off ? 'true' : undefined}>
              {off && <circle className="fx-miss" cx={cx} cy={cy} r={9} />}
              {g === 'a' ? (
                <circle className="fx-pt fx-pt-a" cx={cx} cy={cy} r={4.6} />
              ) : (
                <rect className="fx-pt fx-pt-b" x={cx - 4.2} y={cy - 4.2} width={8.4} height={8.4} />
              )}
            </g>
          );
        })}
      </g>
      <rect className="fx-chart-frame" x={0.5} y={0.5} width={S - 1} height={S - 1} />
    </svg>
  );
}

function Legend() {
  return (
    <ul className="fx-legend" aria-label="Legend">
      <li>
        <svg viewBox="0 0 14 14" aria-hidden="true">
          <circle className="fx-pt fx-pt-a" cx={7} cy={7} r={4.6} />
        </svg>
        Group A
      </li>
      <li>
        <svg viewBox="0 0 14 14" aria-hidden="true">
          <rect className="fx-pt fx-pt-b" x={2.8} y={2.8} width={8.4} height={8.4} />
        </svg>
        Group B
      </li>
      <li>
        <span className="fx-swatch" aria-hidden="true">
          <span className="fx-swatch-a" />
          <span className="fx-swatch-b" />
        </span>
        Predicted region (stronger = more certain)
      </li>
      <li>
        <svg viewBox="0 0 22 14" aria-hidden="true">
          <path className="fx-line" d="M1 7H21" />
        </svg>
        Boundary
      </li>
      <li>
        <svg viewBox="0 0 22 22" aria-hidden="true">
          <circle className="fx-miss" cx={11} cy={11} r={8} />
          <circle className="fx-pt fx-pt-a" cx={11} cy={11} r={4.6} />
        </svg>
        Wrong side
      </li>
    </ul>
  );
}

/* ------------------------------------------------------------------ the network the learner built */

/** Re-drawn only when the architecture changes, not on every training frame. */
const NetDiagram = memo(function NetDiagram({ hidden }: { hidden: number[] }) {
  const sizes = [2, ...hidden, 1];
  const W = 300;
  const H = 168;
  const top = 150;
  const pad = 14;
  const colX = (i: number) => pad + ((W - 2 * pad) * i) / (sizes.length - 1);
  const rowY = (n: number, j: number) => (n === 1 ? top / 2 : pad + ((top - 2 * pad) * j) / (n - 1));
  const r = (n: number) => Math.max(2, Math.min(7, (top - 2 * pad) / n / 2.4));
  const edges: string[] = [];
  for (let i = 1; i < sizes.length; i++)
    for (let a = 0; a < sizes[i - 1]; a++)
      for (let b = 0; b < sizes[i]; b++)
        edges.push(
          `M${colX(i - 1).toFixed(1)} ${rowY(sizes[i - 1], a).toFixed(1)}L${colX(i).toFixed(1)} ${rowY(sizes[i], b).toFixed(1)}`,
        );
  const desc =
    hidden.length === 0
      ? 'Two inputs connected directly to one output.'
      : `Two inputs, ${hidden.map((u, i) => `layer ${i + 1} with ${plural(u, 'neuron', 'neurons')}`).join(', ')}, and one output.`;
  return (
    <svg
      className="fx-net"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Your network: ${desc}`}
      data-value="fx-net"
      data-sizes={sizes.join('-')}
    >
      {/* Fainter lines when there are many, so a large network still reads as layers. */}
      <path
        className="fx-net-edge"
        d={edges.join('')}
        style={{ opacity: Math.min(0.4, 5 / Math.sqrt(edges.length)) }}
      />
      {sizes.map((n, i) =>
        Array.from({ length: n }, (_, j) => (
          <circle
            key={`${i}-${j}`}
            className={i === 0 ? 'fx-net-in' : i === sizes.length - 1 ? 'fx-net-out' : 'fx-net-hid'}
            cx={colX(i)}
            cy={rowY(n, j)}
            r={r(n)}
          />
        )),
      )}
      <text className="fx-net-label" x={colX(0)} y={H - 3} textAnchor="start">
        inputs
      </text>
      <text className="fx-net-label" x={colX(sizes.length - 1)} y={H - 3} textAnchor="end">
        output
      </text>
    </svg>
  );
});
