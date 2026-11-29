/**
 * Experiment 03 — Linear vs Nonlinear Transformations (refined: ADR-107).
 *
 * Every coordinate drawn and every number in an equation is an engine output or a weight the engine was given
 * (ADR-082):
 *  - Part 1: one dense layer with linear activation moves the points and the grid lines. The engine computes
 *    x′ = (x₁ × W[0]) + (x₂ × W[2]) + b[0] and y′ = (x₁ × W[1]) + (x₂ × W[3]) + b[1] (W input-major, row-major).
 *  - Part 2: two such layers in a row; the single equivalent layer is read off the network's outputs for (0,0),
 *    (1,0) and (0,1), then run by the engine on the same points and compared.
 *  - Part 3: a linear classifier on XOR (the perceptron of Experiment 02).
 *  - Part 4: a 2-2-1 network with fixed weights (hidden: all 1; output: 1 and −2, bias −0.5) whose hidden activation
 *    is none or ReLU. Checked by hand and by tests/unit/level1-exp03.test.ts: with the default hidden biases (0, −1)
 *    ReLU gets 4 of 4 and no activation 3 of 4, because without it the network is z = −(x₁ + x₂) + 1.5.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { EXP03_XOR_NET, GATES, level1ById } from '../../experiments/level1';
import type { Activation, ModelConfig } from '../../core/layers/model';
import { ExperimentLayout } from '../components/ExperimentLayout';
import type { LiveQuestion } from '../components/KnowledgeCheck';
import { MathNote } from '../components/MathNote';
import { Disclosure, EngineBadge, ErrorNote, Segmented, Term, ValueSlider } from '../components/ui';
import { probe, probeGrid, stepRule } from '../engine/probe';
import { fixed, fmt, plusFixed, precisionFor, thresholdWords } from '../format';
import { signal } from '../signals';
import { BoundaryLegend, DecisionBoundary } from '../viz/DecisionBoundary';
import { TransformPlot, type PlotPoint } from '../viz/TransformPlot';
import { perceptronRows } from './Experiment02';

const EXP = level1ById('03')!;

/** Eight points in two groups, and a square grid of lines sampled at five points each. */
const POINTS: PlotPoint[] = [
  { x: -1.4, y: -0.8, cls: 0 },
  { x: -0.9, y: -1.3, cls: 0 },
  { x: -1.6, y: -1.5, cls: 0 },
  { x: -0.6, y: -0.6, cls: 0 },
  { x: 0.7, y: 0.9, cls: 1 },
  { x: 1.3, y: 0.5, cls: 1 },
  { x: 0.9, y: 1.5, cls: 1 },
  { x: 1.6, y: 1.2, cls: 1 },
];
/** The point used for Part 1's worked example. */
const EXAMPLE = 4;
const TICKS = [-2, -1, 0, 1, 2];
const LINES: [number, number][][] = [
  ...TICKS.map((c) => TICKS.map((t) => [c, t] as [number, number])),
  ...TICKS.map((c) => TICKS.map((t) => [t, c] as [number, number])),
];

/**
 * Presets in the engine's weight layout: W[i][j] connects input i to output j, row-major, so
 * x′ = x₁·W[0] + x₂·W[2] + b[0] and y′ = x₁·W[1] + x₂·W[3] + b[1]. Each description says what these numbers do.
 */
export const PRESETS: Record<string, { label: string; W: number[]; b: number[]; text: string }> = {
  identity: {
    label: 'Leave as is',
    W: [1, 0, 0, 1],
    b: [0, 0],
    text: 'x′ = x₁ and y′ = x₂: every point stays where it is.',
  },
  stretch: {
    label: 'Stretch',
    W: [1.6, 0, 0, 0.6],
    b: [0, 0],
    text: 'Stretching increases or decreases the distance between points. Here every horizontal distance is multiplied by 1.6 (points move farther apart) and every vertical distance by 0.6 (closer together), but straight grid lines remain straight.',
  },
  rotate: {
    label: 'Turn',
    W: [0.866, 0.5, -0.5, 0.866],
    b: [0, 0],
    text: 'Turning changes the orientation of the points. Here everything turns 30° anticlockwise about the origin; their relative arrangement is preserved, but their direction changes.',
  },
  shear: {
    label: 'Shear',
    W: [1, 0, 0.8, 1],
    b: [0, 0],
    text: 'Shearing slants the arrangement of points. Here each point moves sideways by 0.8 times its height (x′ = x₁ + 0.8 × x₂). A square grid becomes slanted, but straight and parallel lines remain straight and parallel.',
  },
  flip: {
    label: 'Mirror',
    W: [-1, 0, 0, 1],
    b: [0, 0],
    text: 'Mirroring flips the arrangement of points across an axis. Here x′ = −x₁, so the points flip across the vertical axis; y′ = x₂ is unchanged.',
  },
  shift: {
    label: 'Shift',
    W: [1, 0, 0, 1],
    b: [0.8, -0.6],
    text: 'Shifting moves all the points by a fixed amount: here 0.8 to the right and 0.6 down (the two biases). Their relative positions remain the same.',
  },
};
type PresetId = keyof typeof PRESETS;

const linear2 = (layers = 1): ModelConfig => ({
  inputShape: [2],
  layers: Array.from({ length: layers }, () => ({
    type: 'dense' as const,
    units: 2,
    activation: 'linear' as const,
  })),
});

/** Points and grid lines after `layers` linear layers, from one engine probe. */
function transformed(params: Record<string, number[]>, layers: 1 | 2) {
  const xs = [...POINTS.map((p) => [p.x, p.y]), ...LINES.flat()];
  const r = probe({ model: linear2(layers), params, xs });
  const at = (layer: string) => {
    const out = r.examples.map((e) => e.layers[layer].a!);
    const pts = POINTS.map((p, i) => ({ ...p, x: out[i][0], y: out[i][1] }));
    const lines = LINES.map((l, k) =>
      l.map((_, j) => {
        const v = out[POINTS.length + k * TICKS.length + j];
        return { x: v[0], y: v[1] };
      }),
    );
    return { pts, lines };
  };
  return { r, at };
}

const ORIGINAL = { pts: POINTS, lines: LINES.map((l) => l.map(([x, y]) => ({ x, y }))) };

/** The two output rows of a 2-unit layer, in the engine's layout: x′ uses W[0], W[2], b[0]; y′ uses W[1], W[3], b[1]. */
export const rowsOf = (W: number[], b: number[]) => [
  { out: 'x′', w: [W[0], W[2]], b: b[0] },
  { out: 'y′', w: [W[1], W[3]], b: b[1] },
];
/** "x′ = (x₁ × 1.00) + (x₂ × 0.80) + 0.00", for each row. */
export function layerEquations(W: number[], b: number[]): string[] {
  const { d } = precisionFor([...W, ...b]);
  return rowsOf(W, b).map(
    (r) => `${r.out} = (x₁ × ${fixed(r.w[0], d)}) + (x₂ × ${fixed(r.w[1], d)}) ${plusFixed(r.b, d)}`,
  );
}
/** The layer squashes the plane onto a line (or a point) when its two rows are proportional. */
export const squashes = (W: number[]): boolean => Math.abs(W[0] * W[3] - W[1] * W[2]) < 1e-9;

function PresetPicker({
  legend,
  value,
  onChange,
  tour,
  control,
}: {
  legend: string;
  value: PresetId | null;
  onChange: (p: PresetId) => void;
  tour?: string;
  control: string;
}) {
  return (
    <Segmented
      legend={legend}
      options={(Object.keys(PRESETS) as PresetId[]).map((k) => ({ value: k, label: PRESETS[k].label }))}
      value={value as PresetId}
      onChange={onChange}
      tour={tour}
      control={control}
    />
  );
}

type P1Change =
  | { kind: 'preset'; id: PresetId }
  | { kind: 'weight'; row: number; input: number }
  | { kind: 'bias'; row: number }
  | { kind: 'rows' };

/**
 * Phones (ADR-110): a graph sticks just below the sticky site header while the sliders beneath it scroll under it.
 * Sets `--lv-header-h` (the header's height) and `--lv-graph-h` (the graph's height) on the group, so the CSS can
 * place the graph and end the group with a spacer of the graph's height: no slider is ever left under the graph.
 */
function useStickyGraph(graph: string) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const header = document.querySelector('.lv-header');
    const box = ref.current;
    if (!box || typeof ResizeObserver === 'undefined') return;
    const measure = (): void => {
      box.style.setProperty('--lv-header-h', `${header ? header.getBoundingClientRect().height : 0}px`);
      const g = box.querySelector(graph);
      box.style.setProperty('--lv-graph-h', `${g ? g.getBoundingClientRect().height : 0}px`);
    };
    const ro = new ResizeObserver(measure);
    if (header) ro.observe(header);
    ro.observe(box);
    measure();
    return () => ro.disconnect();
  }, [graph]);
  return ref;
}

/** Which way each output coordinate moves points in Part 1's "After" graph (ADR-110). */
const AXIS_OF = [
  { axis: 'horizontal', arrow: '↔', moves: 'left or right' },
  { axis: 'vertical', arrow: '↕', moves: 'up or down' },
] as const;

function Part1() {
  const [preset, setPreset] = useState<PresetId | null>('shear');
  const [W, setW] = useState(PRESETS.shear.W);
  const [b, setB] = useState(PRESETS.shear.b);
  const [change, setChange] = useState<P1Change>({ kind: 'preset', id: 'shear' });
  const touched = useRef(new Set<number>());
  const result = useMemo(() => {
    try {
      return { t: transformed({ 'L1.W': W, 'L1.b': b }, 1), error: null };
    } catch (e) {
      return { t: null, error: e instanceof Error ? e.message : String(e) };
    }
  }, [W, b]);
  const squashed = squashes(W);
  const work = useStickyGraph('[data-plot="after"]');
  useEffect(() => {
    if (squashed && preset === null) signal('plane-squashed');
  }, [squashed, preset]);
  const choose = (p: PresetId): void => {
    setPreset(p);
    setW(PRESETS[p].W);
    setB(PRESETS[p].b);
    setChange({ kind: 'preset', id: p });
    touched.current.clear();
    signal('transform-preset');
  };
  /** Engine index of the weight from input `input` to output `row` (W input-major). */
  const wIndex = (row: number, input: number) => input * 2 + row;
  const setWeight = (row: number, input: number, v: number): void => {
    const k = wIndex(row, input);
    setW(W.map((q, i) => (i === k ? v : q)));
    setPreset(null);
    touched.current.add(row);
    setChange(touched.current.size > 1 ? { kind: 'rows' } : { kind: 'weight', row, input });
    signal('transform-custom');
  };
  const setBias = (row: number, v: number): void => {
    setB(b.map((p, i) => (i === row ? v : p)));
    setPreset(null);
    setChange({ kind: 'bias', row });
    signal('transform-custom');
  };
  const out = ['x′', 'y′'];
  const feedback =
    change.kind === 'preset'
      ? PRESETS[change.id].text
      : change.kind === 'weight'
        ? `You changed how strongly x${'₁₂'[change.input]} influences ${out[change.row]}. Every point’s ${out[change.row]} changes by its x${'₁₂'[change.input]} times the change in that weight, so points move ${change.row === 0 ? 'sideways' : 'up or down'} by different amounts and the grid is stretched or slanted.`
        : change.kind === 'bias'
          ? `You changed the bias of ${out[change.row]}. Every point’s ${out[change.row]} shifts by the same amount, so the whole picture moves ${change.row === 0 ? 'sideways' : 'up or down'} without changing shape.`
          : 'You have changed weights in both rows. Together they decide how both new coordinates are made, so the overall arrangement of the points can change: stretched, turned, slanted or flipped.';
  const ex = result.t?.at('L1').pts[EXAMPLE];
  return (
    <section className="lv-part" aria-labelledby="lv-p1">
      <p className="lv-part-kicker">Part 1</p>
      <h3 id="lv-p1">What one linear layer does</h3>
      <p className="lv-muted">
        A layer of two neurons, with no activation, takes each point (x₁, x₂) to a new point (x′, y′). Each
        new coordinate is a weighted sum plus a bias, exactly like the neuron in Experiment 01. This is called
        a{' '}
        <Term meaning="Multiply by weights and add a bias. Strictly, adding a bias makes it an affine transformation; a purely linear one has no bias and always keeps the origin in place. ‘Linear’ is the everyday name.">
          linear transformation
        </Term>
        .
      </p>
      <div className="lv-p3-eq" data-value="layer-equation">
        <p className="lv-n1-eq">x′ = (x₁ × weight) + (x₂ × weight) + bias</p>
        <p className="lv-n1-eq">y′ = (x₁ × weight) + (x₂ × weight) + bias</p>
        <p className="lv-small">
          <strong>x₁, x₂</strong>: a point’s original coordinates. <strong>x′, y′</strong>: its new
          coordinates. <strong>Weights</strong> decide how much each original coordinate contributes to each
          new coordinate. <strong>Biases</strong> shift the resulting coordinates.
        </p>
      </div>
      <PresetPicker
        legend="Choose a transformation"
        value={preset}
        onChange={choose}
        tour="transform-presets"
        control="preset"
      />
      <div
        className="lv-p2-change"
        aria-live="polite"
        data-value="p1-feedback"
        style={{ marginTop: 'var(--lv-s3)' }}
      >
        <p>{feedback}</p>
        {squashed && (
          <p className="lv-small" data-value="squashed">
            The two rows of weights are proportional, so x′ and y′ always move together: every point lands on
            one line, and the original two-dimensional arrangement is lost.
          </p>
        )}
      </div>
      {result.error && <ErrorNote title="The engine could not run this setting.">{result.error}</ErrorNote>}
      <div className="lv-p1-work" data-layout="p1-work" ref={work}>
        {result.t && (
          <>
            <div className="lv-viz" data-plot="before">
              <TransformPlot
                points={ORIGINAL.pts}
                lines={ORIGINAL.lines}
                title="Before: the original points (x₁, x₂)"
              />
            </div>
            <div className="lv-viz" data-plot="after">
              <div className="lv-viz-title">
                <span />
                <EngineBadge text="Live engine calculation" instructions={result.t.r.length} />
              </div>
              <TransformPlot
                {...(() => {
                  const a = result.t!.at('L1');
                  return { points: a.pts, lines: a.lines };
                })()}
                title="After the layer: the same points at (x′, y′)"
                axes={['x′', 'y′']}
              />
            </div>
          </>
        )}
        <div
          className="lv-p1-controls lv-sliders-lg lv-sliders-fill"
          role="group"
          aria-label="The layer’s weights and biases"
          data-value="p1-controls"
        >
          {rowsOf(W, b).map((r, row) => (
            <fieldset key={row} className="lv-p3-row" data-row={r.out} data-axis={AXIS_OF[row].axis}>
              <legend>
                {r.out}: the new {AXIS_OF[row].axis} position{' '}
                <span aria-hidden="true">{AXIS_OF[row].arrow}</span>
                <span className="lv-p1-axis-note">
                  {' '}
                  · moves points {AXIS_OF[row].moves} in the “After” graph
                </span>
              </legend>
              {r.w.map((w, input) => (
                <ValueSlider
                  key={input}
                  label={`Weight: x${'₁₂'[input]} → ${r.out}`}
                  role="weight"
                  value={w}
                  min={-2}
                  max={2}
                  step={0.1}
                  onChange={(v) => setWeight(row, input, v)}
                  control={`p1:w${wIndex(row, input)}`}
                />
              ))}
              <ValueSlider
                label={`Bias: shift ${r.out}`}
                role="bias"
                value={r.b}
                min={-2}
                max={2}
                step={0.1}
                onChange={(v) => setBias(row, v)}
                control={`p1:b${row}`}
              />
            </fieldset>
          ))}
        </div>
      </div>
      <div className="lv-p3-eq" data-value="layer-now">
        <p className="lv-small">
          <strong>The layer the engine is running now:</strong>
        </p>
        {layerEquations(W, b).map((l) => (
          <p key={l} className="lv-n1-eq">
            {l}
          </p>
        ))}
        {ex && (
          <p className="lv-small">
            For example, the point ({fmt(POINTS[EXAMPLE].x)}, {fmt(POINTS[EXAMPLE].y)}) moves to ({fmt(ex.x)},{' '}
            {fmt(ex.y)}).
          </p>
        )}
      </div>
      <p className="lv-small lv-muted">
        Notice that the grid lines are still straight, and lines that were parallel are still parallel.
      </p>
    </section>
  );
}

/** Part 2's equivalent layer, read off the two-layer network's engine outputs, and the two pictures compared. */
export function equivalentLayer(p1: PresetId, p2: PresetId) {
  const params = {
    'L1.W': PRESETS[p1].W,
    'L1.b': PRESETS[p1].b,
    'L2.W': PRESETS[p2].W,
    'L2.b': PRESETS[p2].b,
  };
  const t = transformed(params, 2);
  const basis = probe({
    model: linear2(2),
    params,
    xs: [
      [0, 0],
      [1, 0],
      [0, 1],
    ],
  }).examples.map((e) => e.layers.L2.a!);
  const [o, e1, e2] = basis;
  const single = {
    'L1.W': [e1[0] - o[0], e1[1] - o[1], e2[0] - o[0], e2[1] - o[1]],
    'L1.b': [o[0], o[1]],
  };
  const one = transformed(single, 1);
  const a = t.at('L2');
  const s = one.at('L1');
  let maxDiff = 0;
  a.pts.forEach(
    (p, i) => (maxDiff = Math.max(maxDiff, Math.abs(p.x - s.pts[i].x), Math.abs(p.y - s.pts[i].y))),
  );
  a.lines.forEach((l, k) =>
    l.forEach(
      (p, j) =>
        (maxDiff = Math.max(maxDiff, Math.abs(p.x - s.lines[k][j].x), Math.abs(p.y - s.lines[k][j].y))),
    ),
  );
  return { t, one, single, maxDiff };
}

/** Differences this small are the computer's rounding, not a real difference. */
export const PRECISION = 1e-9;

function Part2() {
  const [p1, setP1] = useState<PresetId>('rotate');
  const [p2, setP2] = useState<PresetId>('stretch');
  const [combined, setCombined] = useState(false);
  const result = useMemo(() => {
    try {
      return { ...equivalentLayer(p1, p2), error: null };
    } catch (e) {
      return {
        t: null,
        one: null,
        single: null,
        maxDiff: 0,
        error: e instanceof Error ? e.message : String(e),
      };
    }
  }, [p1, p2]);
  const pickLayer = (which: 1 | 2, p: PresetId): void => {
    (which === 1 ? setP1 : setP2)(p);
    setCombined(false);
    signal('layer-preset-changed');
  };
  return (
    <section className="lv-part" aria-labelledby="lv-p2h" data-tour="two-layers">
      <p className="lv-part-kicker">Part 2</p>
      <h3 id="lv-p2h">Two linear layers in a row</h3>
      <p className="lv-muted">
        Layer 1 transforms the original points. Layer 2 then takes those transformed points and changes them
        again. But because both layers perform only linear or affine transformations, their combined effect
        can be reproduced by one equivalent layer.
      </p>
      <div className="lv-grid-2">
        <PresetPicker legend="Layer 1" value={p1} onChange={(p) => pickLayer(1, p)} control="layer1" />
        <PresetPicker legend="Layer 2" value={p2} onChange={(p) => pickLayer(2, p)} control="layer2" />
      </div>
      {result.error && <ErrorNote title="The engine could not run this setting.">{result.error}</ErrorNote>}
      {result.t && (
        <ol className="lv-p3-flow" style={{ marginTop: 'var(--lv-s4)' }}>
          <li className="lv-viz">
            <TransformPlot
              points={ORIGINAL.pts}
              lines={ORIGINAL.lines}
              title="① Original points"
              size={240}
            />
            <p className="lv-small lv-muted">These enter Layer 1.</p>
          </li>
          <li className="lv-viz">
            <TransformPlot
              points={result.t.at('L1').pts}
              lines={result.t.at('L1').lines}
              title={`② After Layer 1 (${PRESETS[p1].label})`}
              axes={['x′', 'y′']}
              size={240}
            />
            <p className="lv-small lv-muted">Layer 2 receives these transformed points.</p>
          </li>
          <li className="lv-viz">
            <TransformPlot
              points={result.t.at('L2').pts}
              lines={result.t.at('L2').lines}
              title={`③ After Layer 2 (${PRESETS[p2].label})`}
              axes={['x′', 'y′']}
              size={240}
            />
            <p className="lv-small lv-muted">Layer 2 has transformed them again.</p>
          </li>
          {combined && result.one && (
            <li className="lv-viz lv-p3-equiv">
              <TransformPlot
                points={result.one.at('L1').pts}
                lines={result.one.at('L1').lines}
                title="④ One equivalent layer instead"
                axes={['x′', 'y′']}
                size={240}
              />
              <p className="lv-small lv-muted">One layer, applied to the original points.</p>
            </li>
          )}
        </ol>
      )}
      <div className="lv-row" style={{ marginTop: 'var(--lv-s3)' }}>
        <button
          type="button"
          className="lv-btn"
          onClick={() => {
            setCombined(true);
            signal('layers-combined');
            if (p1 !== p2) signal('layers-combined-different');
          }}
          data-control="combine"
        >
          Find the single layer that does the same
        </button>
      </div>
      {combined && result.single && (
        <div
          className="lv-callout"
          style={{ marginTop: 'var(--lv-s3)' }}
          aria-live="polite"
          data-value="equivalent"
        >
          <p>
            <strong>One layer is enough.</strong> This single layer produces the same final arrangement:
          </p>
          {layerEquations(result.single['L1.W'], result.single['L1.b']).map((l) => (
            <p key={l} className="lv-n1-eq">
              {l}
            </p>
          ))}
          <p data-value="match">
            {result.maxDiff < PRECISION ? (
              <>
                <strong>✓ The results match.</strong> The engine ran both versions on all 8 points and every
                grid line. Any difference left is far smaller than 0.000000001: tiny leftovers like that come
                from rounding in the computer’s arithmetic, not from a real difference.
              </>
            ) : (
              <>✕ The two versions differ by up to {fmt(result.maxDiff, 3)}.</>
            )}
          </p>
          <p className="lv-small">
            <strong>How it was found:</strong> the two-layer network was run on (0, 0), (1, 0) and (0, 1). Its
            output for (0, 0) gives the biases, and the change from (0, 0) to (1, 0) and to (0, 1) gives the
            weights for x₁ and x₂.
          </p>
        </div>
      )}
      <p style={{ marginTop: 'var(--lv-s3)' }}>
        Each layer changes the coordinates using weights and biases. When two such transformations are
        combined, their effects can be combined into a new set of weights and biases. This means one
        equivalent layer can produce the same result as both layers together.
      </p>
      <MathNote
        summary="See the mathematical explanation"
        tex={'f(x) = (x\\,W_1 + b_1)\\,W_2 + b_2 = x\\,(W_1 W_2) + (b_1 W_2 + b_2)'}
        label="f of x equals x W 1 plus b 1, times W 2, plus b 2, which equals x times W 1 W 2, plus b 1 W 2 plus b 2"
      >
        <p className="lv-small lv-muted">
          Here x = (x₁, x₂) is a point written as a row of two numbers, as the engine stores it. W₁ and W₂ are
          each a 2 × 2 table of weights (row i holds input i’s weights), and b₁, b₂ are each a row of two
          biases. The right side has the same form as one layer: x times one 2 × 2 table of weights (W₁W₂),
          plus one row of biases (b₁W₂ + b₂). Strictly, a layer with a bias is an affine transformation, and
          combining two affine transformations always gives another affine one.
        </p>
      </MathNote>
    </section>
  );
}

function Part3() {
  const [w, setW] = useState([1, 1]);
  const [b, setB] = useState(-0.5);
  const [best, setBest] = useState(0);
  const [moved, setMoved] = useState(false);
  const work = useStickyGraph('[data-plot="p3-boundary"]');
  const result = useMemo(() => {
    try {
      const { rows, run } = perceptronRows({ gate: 'XOR', w, b });
      const grid = probeGrid(
        { inputShape: [2], layers: [{ type: 'dense', units: 1, activation: 'linear' }] },
        { 'L1.W': w, 'L1.b': [b] },
        [-0.5, 1.5, -0.5, 1.5],
        40,
      );
      return { rows, run, grid, error: null };
    } catch (e) {
      return { rows: [], run: null, grid: null, error: e instanceof Error ? e.message : String(e) };
    }
  }, [w, b]);
  const correct = result.rows.filter((r) => r.output === r.target).length;
  useEffect(() => {
    setBest((b) => Math.max(b, correct));
  }, [correct]);
  const changed = (): void => {
    setMoved(true);
    signal('xor-linear-changed');
  };
  return (
    <section className="lv-part" aria-labelledby="lv-p3h" data-tour="xor-linear">
      <p className="lv-part-kicker">Part 3</p>
      <h3 id="lv-p3h">XOR, with one straight line</h3>
      <p className="lv-muted">
        In Experiment 02, you saw that a single perceptron cannot correctly classify XOR. Here, you will
        investigate whether changing the weights and bias of a linear classifier can overcome that limitation.
      </p>
      <p>
        The decision boundary is the straight line that separates the two output classes. Changing the weights
        changes its orientation, while changing the bias shifts its position.
      </p>
      <p>
        <strong>
          Try different settings and observe how the decision boundary changes. Can any single straight line
          correctly separate all four XOR combinations?
        </strong>
      </p>
      {result.error && <ErrorNote title="The engine could not run this setting.">{result.error}</ErrorNote>}
      {result.grid && (
        <div className="lv-grid-main lv-p3-work lv-sticky-work" data-layout="p3-work" ref={work}>
          <div className="lv-viz" data-plot="p3-boundary">
            <DecisionBoundary
              grid={result.grid}
              level={0}
              points={result.rows.map((r) => ({ x: r.x, target: r.target, predicted: r.output }))}
              title="XOR with a linear classifier: inputs in the shaded region give output 1."
              axes={['input x₁', 'input x₂']}
              annotate
            />
          </div>
          <div
            className="lv-panel lv-sliders-lg lv-sliders-fill lv-p3-controls"
            role="group"
            aria-label="The classifier’s weights and bias"
          >
            {w.map((v, i) => (
              <ValueSlider
                key={i}
                label={`Weight w${'₁₂'[i]}`}
                role="weight"
                value={v}
                min={-5}
                max={5}
                step={0.1}
                onChange={(q) => {
                  setW(w.map((p, k) => (k === i ? q : p)));
                  changed();
                }}
                control={`p3:w${i}`}
              />
            ))}
            <ValueSlider
              label="Bias b"
              role="bias"
              value={b}
              min={-5}
              max={5}
              step={0.1}
              onChange={(q) => {
                setB(q);
                changed();
              }}
              control="p3:b"
            />
            <p aria-live="polite" style={{ marginTop: 'var(--lv-s3)' }} data-value="p3-score">
              <strong className="lv-mono">{correct} of 4</strong> correct now · best{' '}
              <strong className="lv-mono">{best} of 4</strong>
            </p>
            {moved && (
              <p className="lv-p2-change" aria-live="polite" data-value="p3-feedback">
                Changing the weights and bias moves or rotates the decision boundary. However, one straight
                line cannot correctly separate all four XOR combinations.
              </p>
            )}
            <p className="lv-small lv-muted" data-value="p3-expected">
              4 of 4 is impossible here: (0, 1) and (1, 0) need output 1 and sit on opposite corners from (0,
              0) and (1, 1). Reaching at most 3 of 4 is the expected result, not a mistake.
            </p>
          </div>
        </div>
      )}
      {result.grid && <BoundaryLegend />}
    </section>
  );
}

export interface XorNetSetting {
  activation: 'linear' | 'relu';
  hiddenBias: number[];
}

const xorNet = (act: Activation): ModelConfig => ({
  inputShape: [2],
  layers: [
    { type: 'dense', units: 2, activation: act },
    { type: 'dense', units: 1, activation: 'linear' },
  ],
});

/** Products x × w for one dense layer and one input, each from an engine run with only that input (Experiment 01). */
function productsOf(W: number[], b: number[], units: number, x: number[]): number[][] {
  const r = probe({
    model: { inputShape: [x.length], layers: [{ type: 'dense', units, activation: 'linear' }] },
    params: { 'L1.W': W, 'L1.b': b },
    xs: x.map((v, i) => x.map((_, k) => (k === i ? v : 0))),
  });
  // products[j][i]: input i's contribution to unit j.
  return Array.from({ length: units }, (_, j) => r.examples.map((e) => e.layers.L1.u![j]));
}

export interface XorRow {
  x: number[];
  /** Each hidden neuron's weighted sum before the activation (engine). */
  hiddenZ: number[];
  /** After the activation: the hidden-space point (engine). */
  hidden: number[];
  /** hiddenProducts[j][i] = xᵢ × w (input i into hidden neuron j), engine. */
  hiddenProducts: number[][];
  /** The output neuron's products hiddenⱼ × wⱼ, engine. */
  outputProducts: number[];
  z: number;
  output: 0 | 1;
  target: number;
}

/** The hidden-space plot's visible square at its smallest: hidden values −0.6 … 2.4 (the default configuration). */
export const HIDDEN_VIEW: [number, number] = [-0.6, 2.4];
/** How far inside the visible square a point must stay (hidden-value units), so its marker and label fit. */
export const HIDDEN_MARGIN = 0.4;

/**
 * The frame for the hidden-space plot (M3, ADR-109): the visible square grows to hold every hidden point with a
 * margin, grows outward from HIDDEN_VIEW in whole steps only when a point needs room (so the default view is
 * unchanged and small bias changes do not re-zoom), and stays
 * square (so the output line keeps its true slope). The grid's bounds are the frame given here.
 */
export function hiddenFrame(points: number[][]): [number, number, number, number] {
  const vals = points.flat().filter(Number.isFinite);
  const need = vals.length
    ? [Math.min(...vals) - HIDDEN_MARGIN, Math.max(...vals) + HIDDEN_MARGIN]
    : HIDDEN_VIEW;
  // Grow outward from the default edges in whole steps, only as far as a point needs.
  const lo = HIDDEN_VIEW[0] - Math.max(0, Math.ceil(HIDDEN_VIEW[0] - need[0] - 1e-9));
  const hi = HIDDEN_VIEW[1] + Math.max(0, Math.ceil(need[1] - HIDDEN_VIEW[1] - 1e-9));
  return [lo, hi, lo, hi];
}

/** The XOR network's rows, decision regions and hidden-space boundary, from the engine. */
export function xorNetRun(s: XorNetSetting) {
  const params = {
    'L1.W': EXP03_XOR_NET.hidden.W,
    'L1.b': s.hiddenBias,
    'L2.W': EXP03_XOR_NET.output.W,
    'L2.b': EXP03_XOR_NET.output.b,
  };
  const g = GATES.XOR;
  const r = probe({ model: xorNet(s.activation), params, xs: g.xs, ys: g.ys.map((y) => [y]) });
  const rows: XorRow[] = r.examples.map((e, i) => {
    const z = e.layers.L2.z![0];
    const hidden = e.layers.L1.a!;
    return {
      x: e.x,
      hiddenZ: e.layers.L1.z!,
      hidden,
      hiddenProducts: productsOf(EXP03_XOR_NET.hidden.W, s.hiddenBias, 2, e.x),
      outputProducts: productsOf(EXP03_XOR_NET.output.W, EXP03_XOR_NET.output.b, 1, hidden)[0],
      z,
      output: stepRule(z),
      target: g.ys[i],
    };
  });
  const grid = probeGrid(xorNet(s.activation), params, [-0.5, 1.5, -0.5, 1.5], 48);
  const hiddenGrid = probeGrid(
    { inputShape: [2], layers: [{ type: 'dense', units: 1, activation: 'linear' }] },
    { 'L1.W': EXP03_XOR_NET.output.W, 'L1.b': EXP03_XOR_NET.output.b },
    hiddenFrame(rows.map((r) => r.hidden)),
    40,
  );
  return { r, rows, grid, hiddenGrid };
}

/** The output neuron's rule, from the weights the engine is given: z = (hidden 1 × 1) + (hidden 2 × −2) + (−0.5). */
export const OUTPUT_RULE = `z = (hidden 1 × ${fmt(EXP03_XOR_NET.output.W[0], 0)}) + (hidden 2 × ${fmt(EXP03_XOR_NET.output.W[1], 0)}) + (${fmt(EXP03_XOR_NET.output.b[0], 1)})`;

export function xorQuestions(s: XorNetSetting): LiveQuestion[] {
  const { rows } = xorNetRun(s);
  const n = rows.filter((r) => r.output === r.target).length;
  const opts = [...new Set([2, 3, 4, n])].sort();
  const act = s.activation === 'relu' ? 'ReLU' : 'none (linear)';
  const each = rows
    .map(
      (r) =>
        `(${r.x.join(', ')}): z = ${fixed(r.z, rowPrecision(r, s).d)} → ${r.output} (target ${r.target}${r.output === r.target ? ', right' : ', wrong'})`,
    )
    .join('; ');
  const why =
    s.activation === 'relu'
      ? n === 4
        ? 'With ReLU the hidden layer rearranges the points so that the output neuron’s straight line can split them.'
        : 'ReLU can make XOR separable, but with these hidden biases the hidden points are not arranged so that the output neuron’s line splits them.'
      : 'Without a nonlinear step the whole network acts as one linear classifier, so at most 3 of 4 can be right.';
  return [
    {
      id: 'l-live',
      live: true,
      kind: 'predict',
      prompt: `Prediction for your current settings: with the hidden activation set to ${act} and hidden biases ${s.hiddenBias.map((v) => fmt(v)).join(' and ')}, how many of the four XOR examples does the network classify correctly?`,
      options: opts.map((k) => ({
        text: String(k),
        correct: k === n,
        feedback: `${k === n ? 'Right.' : `Not this one: it is ${n}.`} The engine’s run with these settings: ${each}. ${why}`,
      })),
    },
  ];
}

/** A value at the fewest decimals that show it exactly: 0, −1, 0.4, 0.499. */
const short = (x: number): string =>
  Number.isInteger(x)
    ? fixed(x, 0)
    : fixed(x, precisionFor([x], 1, 6).d)
        .replace(/(\.\d*?)0+$/, '$1')
        .replace(/\.$/, '');
const pt = (v: number[]) => `(${v.map(short).join(', ')})`;

/**
 * Every number of one example's Part 4 calculation, and the decimals that show them all exactly (M1, ADR-109): the
 * written operands then reproduce the written results, and nothing is in scientific notation.
 */
export function rowPrecision(row: XorRow, s: XorNetSetting): { d: number; exact: boolean } {
  return precisionFor([
    ...row.x,
    ...EXP03_XOR_NET.hidden.W,
    ...s.hiddenBias,
    ...row.hiddenProducts.flat(),
    ...row.hiddenZ,
    ...row.hidden,
    ...EXP03_XOR_NET.output.W,
    ...EXP03_XOR_NET.output.b,
    ...row.outputProducts,
    row.z,
  ]);
}

/**
 * What the activation did to the hidden points, derived from the engine's rows with and without ReLU (M2, ADR-109):
 * which examples moved (and from where to where), which share a spot, and whether the output line separates them.
 */
export function hiddenStory(s: XorNetSetting): string {
  const now = xorNetRun(s).rows;
  const correct = now.filter((r) => r.output === r.target).length;
  const same = (a: number[], b: number[]) => a.every((v, i) => Math.abs(v - b[i]) < 1e-12);
  const shared = now.flatMap((r, i) =>
    now
      .slice(i + 1)
      .filter((q) => same(q.hidden, r.hidden))
      .map((q) => `${pt(r.x)} and ${pt(q.x)}`),
  );
  const sharedText = shared.length ? ` ${shared.join('; ')} land on the same spot.` : '';
  if (s.activation === 'relu') {
    const lin = xorNetRun({ ...s, activation: 'linear' }).rows;
    const moved = now.filter((r, i) => !same(r.hidden, lin[i].hidden));
    const movedText = moved.length
      ? `ReLU moves ${moved.map((r) => `${pt(r.x)} from ${pt(lin[now.indexOf(r)].hidden)} to ${pt(r.hidden)}`).join(' and ')}: its negative hidden values become 0.`
      : 'With these biases ReLU changes no point: every hidden value is already 0 or more, so the arrangement is the same as with no activation.';
    return `${movedText}${sharedText} ${
      correct === 4
        ? 'Now the output neuron’s straight line separates the two classes.'
        : `The output neuron’s line gets ${correct} of 4 right with these biases. Try the default biases (0 and −1).`
    }`;
  }
  // No activation: both hidden neurons get the same x₁ + x₂ (all hidden weights are 1), so the points lie on a line.
  const order = [...now]
    .sort((a, b) => a.hidden[0] - b.hidden[0])
    .map((r) => r.target)
    .join('');
  const between =
    order === '0110'
      ? ', with the two 1s between the two 0s'
      : order === '1001'
        ? ', with the two 0s between the two 1s'
        : '';
  return `Without an activation, the hidden layer only moves the points along one straight line${between}, so no straight line can split them.${sharedText}`;
}

const ACT_TEXT = {
  linear: {
    what: 'The hidden neurons pass their calculated values forward without applying a nonlinear change. The network still behaves like a combination of linear or affine transformations.',
    compare:
      'Both layers perform linear or affine transformations. Their combined effect is still equivalent to one transformation, so the XOR points cannot be separated by a single straight line.',
  },
  relu: {
    what: 'ReLU changes every negative value to zero and leaves positive values unchanged. This changes the arrangement of the points, allowing the output neuron to separate groups that could not be separated before.',
    compare:
      'The hidden layer now applies a nonlinear change. This alters the arrangement of the points, allowing the output neuron to separate the two classes.',
  },
};

export function XorCalculation({ row, s }: { row: XorRow; s: XorNetSetting }) {
  const hw = EXP03_XOR_NET.hidden.W;
  const ow = EXP03_XOR_NET.output.W;
  const ob = EXP03_XOR_NET.output.b[0];
  const relu = s.activation === 'relu';
  const { d, exact } = rowPrecision(row, s);
  const f = (v: number) => fixed(v, d);
  const eq = exact ? '=' : '≈';
  const t = thresholdWords(row.z, d);
  return (
    <div className="lv-n1-calc" data-calc={row.x.join(',')} data-digits={d}>
      <p>
        <strong>Input:</strong> x₁ = {row.x[0]}, x₂ = {row.x[1]}
      </p>
      <h4>1–2 · Each hidden neuron’s weighted sum</h4>
      {[0, 1].map((j) => (
        <div key={j}>
          <p className="lv-n1-eq" data-eq={`hz${j}`}>
            hidden {j + 1}: z = (x₁ × {fixed(hw[j], 0)}) + (x₂ × {fixed(hw[2 + j], 0)}){' '}
            {plusFixed(s.hiddenBias[j], d)} = {f(row.hiddenProducts[j][0])} + {f(row.hiddenProducts[j][1])}{' '}
            {plusFixed(s.hiddenBias[j], d)} {eq} {f(row.hiddenZ[j])}
          </p>
        </div>
      ))}
      <h4>3 · The activation ({relu ? 'ReLU' : 'none'})</h4>
      {[0, 1].map((j) => (
        <p key={j} className="lv-n1-eq" data-eq={`ha${j}`}>
          hidden {j + 1} = {relu ? `ReLU(${f(row.hiddenZ[j])})` : f(row.hiddenZ[j])} = {f(row.hidden[j])}
          {relu && (row.hiddenZ[j] < 0 ? '   (negative → 0)' : '   (not negative → unchanged)')}
        </p>
      ))}
      <h4>4 · The output neuron combines the hidden values</h4>
      <p className="lv-n1-eq" data-eq="z">
        z = ({f(row.hidden[0])} × {fixed(ow[0], 0)}) + ({f(row.hidden[1])} × {fixed(ow[1], 0)}){' '}
        {plusFixed(ob, d)} = {f(row.outputProducts[0])} {plusFixed(row.outputProducts[1], d)}{' '}
        {plusFixed(ob, d)} {eq} {f(row.z)}
      </p>
      <h4>5 · The decision</h4>
      <p data-value="decision">
        {t.text}. XOR expects {row.target}: {row.output === row.target ? '✓ correct' : '✕ wrong'}.
      </p>
      {!exact && <p className="lv-small lv-muted">These values are rounded to {d} decimals.</p>}
    </div>
  );
}

function Part4({ s, setS }: { s: XorNetSetting; setS: (s: XorNetSetting) => void }) {
  const result = useMemo(() => {
    try {
      return { ...xorNetRun(s), error: null };
    } catch (e) {
      return {
        r: null,
        rows: [] as XorRow[],
        grid: null,
        hiddenGrid: null,
        error: e instanceof Error ? e.message : String(e),
      };
    }
  }, [s]);
  const [hover, setHover] = useState<number | null>(null);
  const [picked, setPicked] = useState(1);
  const focus = hover ?? picked;
  const correct = result.rows.filter((r) => r.output === r.target).length;
  const inspect = (i: number | null): void => {
    setHover(i);
    if (i !== null && s.activation === 'relu') signal('hidden-inspected');
  };
  const pick = (i: number): void => {
    setPicked(i);
    if (s.activation === 'relu') signal('hidden-inspected');
  };
  const label = (x: number[]) => `(${x.join(', ')})`;
  const row = result.rows[focus];
  const rd = row ? rowPrecision(row, s).d : 2;
  return (
    <section className="lv-part" aria-labelledby="lv-p4h">
      <p className="lv-part-kicker">Part 4</p>
      <h3 id="lv-p4h">Add a nonlinear step</h3>
      <p className="lv-muted">
        Now we introduce a nonlinear activation between the hidden layer and the output neuron. The hidden
        layer transforms the four XOR input combinations into a new representation. You can switch between no
        activation and ReLU to see how this changes the arrangement of the points and whether the output
        neuron can separate them.
      </p>
      <p>
        The hidden layer receives the original inputs and creates two new values. These values form a new
        representation of the original point. The output neuron uses these new values to make its final
        decision.
      </p>
      <div
        className="lv-p2-change"
        aria-live="polite"
        data-value="activation-explanation"
        style={{ marginTop: 'var(--lv-s3)' }}
      >
        <p>{ACT_TEXT[s.activation].what}</p>
        {s.activation === 'relu' && (
          <div className="lv-p2-rule" style={{ marginTop: 'var(--lv-s2)' }}>
            <p className="lv-n1-eq">Negative value → 0</p>
            <p className="lv-n1-eq">Positive value → unchanged</p>
          </div>
        )}
        <p className="lv-small" style={{ marginTop: 'var(--lv-s2)' }} data-value="activation-compare">
          {ACT_TEXT[s.activation].compare}
        </p>
      </div>
      {result.error && <ErrorNote title="The engine could not run this setting.">{result.error}</ErrorNote>}
      <div className="lv-p4-work" data-layout="p4-work">
        {result.grid && result.hiddenGrid && (
          <div className="lv-viz lv-p4-input" data-plot="input">
            <div className="lv-viz-title">
              <h4 style={{ margin: 0 }}>Original inputs: the network’s decision</h4>
              {result.r && <EngineBadge text="Live engine calculation" instructions={result.r.length} />}
            </div>
            <DecisionBoundary
              grid={result.grid}
              level={0}
              points={result.rows.map((r) => ({
                x: r.x,
                target: r.target,
                predicted: r.output,
                label: label(r.x),
              }))}
              title={
                s.activation === 'relu'
                  ? 'With ReLU: the decision boundary in the original inputs is no longer one straight line.'
                  : 'No activation: the decision is one straight boundary.'
              }
              axes={['input x₁', 'input x₂']}
              size={320}
              annotate
              selected={focus}
              onPick={pick}
              onHover={inspect}
            />
            <p
              className="lv-bigvalue"
              aria-live="polite"
              style={{ fontSize: '1.2rem' }}
              data-value="p4-score"
            >
              {correct} of 4 correct
            </p>
          </div>
        )}
        <div
          className="lv-panel lv-p4-controls lv-sliders-lg lv-sliders-fill"
          role="group"
          aria-labelledby="lv-p4-ctl"
          data-value="p4-controls"
        >
          <h4 id="lv-p4-ctl">Hidden layer settings</h4>
          <div className="lv-p4-act">
            <Segmented
              legend="Hidden-layer activation"
              options={[
                { value: 'linear', label: 'None (linear)' },
                { value: 'relu', label: 'ReLU (nonlinear)' },
              ]}
              value={s.activation}
              onChange={(a) => {
                setS({ ...s, activation: a });
                signal(a === 'relu' ? 'nonlinear:on' : 'nonlinear:off');
              }}
              tour="nonlinear-toggle"
              control="nonlinear"
            />
            <p className="lv-small lv-muted">
              Each hidden neuron computes (x₁ × 1) + (x₂ × 1) + its bias, then applies the activation. Its
              result is one coordinate of a point in the hidden-space graph.
            </p>
          </div>
          <div className="lv-p4-biases">
            {s.hiddenBias.map((v, i) => (
              <div key={i} className="lv-p4-bias" data-axis={i === 0 ? 'horizontal' : 'vertical'}>
                <ValueSlider
                  label={`Hidden bias ${i + 1}`}
                  role="bias"
                  value={v}
                  min={-2}
                  max={2}
                  step={0.1}
                  onChange={(q) => {
                    const next = { ...s, hiddenBias: s.hiddenBias.map((p, k) => (k === i ? q : p)) };
                    setS(next);
                    signal('hidden-changed');
                    if (s.activation === 'relu') {
                      signal('hidden-changed-relu');
                      try {
                        const after = xorNetRun(next).rows.filter((r) => r.output === r.target).length;
                        if (after !== correct) signal('xor-solution-broken');
                      } catch {
                        // An invalid setting is reported by the main render.
                      }
                    }
                  }}
                  control={`p4:b${i}`}
                />
                <p className="lv-small lv-p4-bias-note">
                  Changes hidden {i + 1}: moves points {i === 0 ? 'left or right' : 'up or down'}{' '}
                  <span aria-hidden="true">{i === 0 ? '↔' : '↕'}</span> in the hidden-space graph
                  {s.activation === 'relu' ? ' (a value below 0 stays at 0)' : ''}.
                </p>
              </div>
            ))}
          </div>
        </div>
        {result.grid && result.hiddenGrid && (
          <div className="lv-viz lv-p4-hidden" data-plot="hidden">
            <h4>Inside: where the hidden layer puts the same four points</h4>
            <DecisionBoundary
              grid={result.hiddenGrid}
              level={0}
              points={result.rows.map((r) => ({
                x: r.hidden,
                target: r.target,
                predicted: r.output,
                label: label(r.x),
              }))}
              title="Hidden space: the output neuron’s straight line (z = 0) and the four examples."
              axes={['hidden 1', 'hidden 2']}
              size={320}
              annotate
              selected={focus}
              onPick={pick}
              onHover={inspect}
            />
          </div>
        )}
      </div>
      {result.grid && result.hiddenGrid && (
        <>
          <p className="lv-small" data-value="hidden-explanation">
            <strong>In the hidden-space graph:</strong> These are the same four XOR examples, but shown using
            the values produced by the hidden layer. The activation function changes where these points are
            placed. The output neuron then attempts to separate the two groups using a straight decision
            boundary. <span data-value="hidden-story">{hiddenStory(s)}</span>
          </p>
          <BoundaryLegend />
          {row && (
            <section
              className="lv-panel lv-p3-output"
              aria-label="The output neuron"
              data-value="output-neuron"
            >
              <h4>The output neuron, for input {label(row.x)}</h4>
              <p className="lv-small lv-muted">
                Choose or point at a point in either graph to follow another input.
              </p>
              <p className="lv-n1-eq">{OUTPUT_RULE}</p>
              <dl className="lv-kv">
                <dt>Its inputs (from the hidden layer)</dt>
                <dd className="lv-mono" data-value="output-inputs">
                  hidden 1 = {fixed(row.hidden[0], rd)}, hidden 2 = {fixed(row.hidden[1], rd)}
                </dd>
                <dt>Its weights and bias</dt>
                <dd className="lv-mono">
                  {fmt(EXP03_XOR_NET.output.W[0], 0)} and {fmt(EXP03_XOR_NET.output.W[1], 0)}; bias{' '}
                  {fmt(EXP03_XOR_NET.output.b[0], 1)}
                </dd>
                <dt>Weighted sum z</dt>
                <dd className="lv-mono" data-value="output-z">
                  {fixed(row.z, rd)}
                </dd>
                <dt>Output (1 when z ≥ 0)</dt>
                <dd className="lv-mono" data-value="output-a">
                  {row.output} · XOR expects {row.target} {row.output === row.target ? '✓' : '✕'}
                </dd>
              </dl>
              {Math.abs(row.z) < 0.01 && (
                <p className="lv-small" data-value="threshold-note">
                  {thresholdWords(row.z, rd).text}.
                </p>
              )}
            </section>
          )}
          {row && (
            <Disclosure
              summary="Show the calculation"
              onOpen={() => s.activation === 'relu' && signal('hidden-inspected')}
            >
              <XorCalculation row={row} s={s} />
            </Disclosure>
          )}
        </>
      )}
      <div className="lv-callout" style={{ marginTop: 'var(--lv-s5)' }}>
        <p>
          <strong>Takeaway.</strong> More linear layers alone add no power: they always act as one. A
          nonlinear activation between layers is what lets a network draw a boundary that is not a straight
          line.
        </p>
      </div>
    </section>
  );
}

export function Experiment03() {
  const [xor, setXor] = useState<XorNetSetting>({
    activation: 'linear',
    hiddenBias: [...EXP03_XOR_NET.hidden.b],
  });
  const live = useMemo(() => xorQuestions(xor), [xor]);
  const explain = (id: string) => {
    switch (id) {
      case 'flatten':
        return (
          <p>
            Each row of weights makes one new coordinate. When the two rows are equal (or one is a multiple of
            the other), x′ and y′ are always tied together, so every point ends up on one line. Two different
            points can then land on the same spot: the layer has thrown away information.
          </p>
        );
      case 'compose': {
        const r = equivalentLayer('rotate', 'stretch');
        return (
          <>
            <p>
              Each layer is weights times the coordinates plus biases. Putting one such rule inside another
              still gives weights times the coordinates plus biases. For example, Turn then Stretch equals one
              layer:
            </p>
            {layerEquations(r.single['L1.W'], r.single['L1.b']).map((l) => (
              <p key={l} className="lv-n1-eq">
                {l}
              </p>
            ))}
          </>
        );
      }
      case 'hidden': {
        const { rows } = xorNetRun(xor);
        return (
          <>
            <p>
              Where the hidden layer puts each example right now (
              {xor.activation === 'relu' ? 'ReLU' : 'no activation'}):
            </p>
            <ul className="lv-p2-summary">
              {rows.map((r) => (
                <li key={r.x.join(',')}>
                  ({r.x.join(', ')}) → hidden {pt(r.hidden)}
                </li>
              ))}
            </ul>
            <p>{hiddenStory(xor)}</p>
          </>
        );
      }
      case 'break': {
        const { rows } = xorNetRun(xor);
        const n = rows.filter((r) => r.output === r.target).length;
        return (
          <>
            <p>
              With hidden biases {xor.hiddenBias.map((v) => fmt(v)).join(' and ')}, the network gets {n} of 4
              right:
            </p>
            <ul className="lv-p2-summary">
              {rows.map((r) => (
                <li key={r.x.join(',')}>
                  ({r.x.join(', ')}) → hidden {pt(r.hidden)} → z = {fixed(r.z, rowPrecision(r, xor).d)} →{' '}
                  {r.output} {r.output === r.target ? '✓' : '✕'}
                </li>
              ))}
            </ul>
            <p>
              A bias moves a hidden neuron’s values, so the hidden points move, and some may cross the output
              neuron’s line.
            </p>
          </>
        );
      }
      default:
        return null;
    }
  };
  return (
    <ExperimentLayout
      exp={EXP}
      intro={
        <div className="lv-n1-intro">
          <p className="lv-lede">
            A neural network layer can change the position and shape of the data it receives. But simply
            stacking more layers that perform these same kinds of transformations does not necessarily make a
            network more powerful. In this experiment, you’ll see why, and discover how adding a nonlinear
            activation allows a network to solve a problem that a single straight-line boundary cannot.
          </p>
        </div>
      }
      liveQuestions={live}
      explain={explain}
    >
      <Part1 />
      <Part2 />
      <Part3 />
      <Part4 s={xor} setS={setXor} />
    </ExperimentLayout>
  );
}
