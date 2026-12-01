/**
 * Page 2.3's visual components (ADR-119), in the visual language of Pages 2.1 and 2.2. Networks are drawn with Page
 * 2.2's `LayeredNet`; these add what Page 2.3 needs. They draw what they are given; they compute nothing.
 *
 * - `RegionPlot`: a plane with a network's predicted regions (shaded from a grid of its scores), labelled points that
 *   can be selected, and optionally a straight boundary line and the origin.
 * - `ActGraph`: an activation function's curve, from values computed elsewhere.
 * - `NeuronInspect`: one neuron's computation: incoming values, weighted contributions, bias, pre-activation,
 *   activation, output.
 * - `PlaneSketch`: a labelled sketch of a plane separating points in three dimensions (an illustration, not data).
 */
import type { ReactNode } from 'react';
import { num } from '../page21/viz';
import type { NeuronStep } from './compute';

export interface PlotPoint {
  id: string;
  x: number;
  y: number;
  c: 0 | 1;
  /** Shown next to the point. */
  label?: string;
  /** Whether the network's prediction for it matches its class (✓/✕). */
  ok?: boolean;
}

const S = 400;
const M = 48;

export function RegionPlot({
  lo,
  hi,
  grid,
  threshold = 0.5,
  points,
  selected = null,
  onSelect,
  line,
  origin = false,
  xLabel,
  yLabel,
  label,
  caption,
  classNames = ['Class 0', 'Class 1'],
}: {
  lo: number;
  hi: number;
  /** Scores over an n × n grid of [lo, hi]², rows top to bottom. */
  grid?: number[][];
  threshold?: number;
  points: PlotPoint[];
  selected?: string | null;
  onSelect?: (id: string) => void;
  /** A straight boundary w₁x + w₂y + b = 0 to draw. */
  line?: { w: [number, number]; b: number } | null;
  origin?: boolean;
  xLabel: string;
  yLabel: string;
  label: string;
  caption?: ReactNode;
  classNames?: [string, string];
}) {
  const px = (v: number) => M + ((v - lo) / (hi - lo)) * (S - 2 * M);
  const py = (v: number) => S - M - ((v - lo) / (hi - lo)) * (S - 2 * M);
  const cell = grid ? (S - 2 * M) / grid.length : 0;
  const ticks: number[] = [];
  const span = hi - lo;
  const step = span > 3 ? 1 : 0.5;
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) ticks.push(+t.toFixed(2));
  // Where the line w·p + b = 0 crosses the plotting square.
  const seg = (() => {
    if (!line) return null;
    const [a, c] = line.w;
    const pts: [number, number][] = [];
    if (c !== 0)
      for (const x of [lo, hi]) {
        const y = -(a * x + line.b) / c;
        if (y >= lo - 1e-9 && y <= hi + 1e-9) pts.push([x, y]);
      }
    if (a !== 0)
      for (const y of [lo, hi]) {
        const x = -(c * y + line.b) / a;
        if (x >= lo - 1e-9 && x <= hi + 1e-9) pts.push([x, y]);
      }
    return pts.length >= 2 ? [pts[0], pts[pts.length - 1]] : null;
  })();
  const fmt = (t: number) => String(t).replace('-', '−');
  return (
    <figure className="p23-plot" style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${S} ${S}`} role="group" aria-label={label} data-figure="region-plot">
        <rect x={M} y={M} width={S - 2 * M} height={S - 2 * M} className="p22-plot-bg" />
        {grid?.map((row, r) =>
          row.map((s, c) => (
            <rect
              key={`${r}-${c}`}
              x={M + c * cell}
              y={M + r * cell}
              width={cell + 0.5}
              height={cell + 0.5}
              className={s >= threshold ? 'p22-region-1' : 'p22-region-0'}
            />
          )),
        )}
        {ticks.map((t) => (
          <g key={t}>
            <line x1={px(t)} x2={px(t)} y1={M} y2={S - M} className="p22-gridline" />
            <line x1={M} x2={S - M} y1={py(t)} y2={py(t)} className="p22-gridline" />
            <text x={px(t)} y={S - M + 18} textAnchor="middle" className="p22-tick">
              {fmt(t)}
            </text>
            <text x={M - 8} y={py(t) + 4} textAnchor="end" className="p22-tick">
              {fmt(t)}
            </text>
          </g>
        ))}
        <text x={S / 2} y={S - 8} textAnchor="middle" className="p22-axis">
          {xLabel}
        </text>
        <text x={14} y={S / 2} textAnchor="middle" className="p22-axis" transform={`rotate(-90 14 ${S / 2})`}>
          {yLabel}
        </text>
        {origin && lo <= 0 && hi >= 0 && (
          <g data-value="origin">
            <circle cx={px(0)} cy={py(0)} r={5} className="p23-origin" />
            <text x={px(0) + 8} y={py(0) + 16} className="p23-origin-label">
              origin (0, 0)
            </text>
          </g>
        )}
        {seg && (
          <line
            x1={px(seg[0][0])}
            y1={py(seg[0][1])}
            x2={px(seg[1][0])}
            y2={py(seg[1][1])}
            className="p22-line"
            data-value="boundary-line"
          />
        )}
        {points.map((p) => {
          const sel = selected === p.id;
          const act = onSelect
            ? {
                role: 'button',
                tabIndex: 0,
                'aria-pressed': sel,
                'aria-label': `${p.label ?? p.id}: class ${p.c}${p.ok === undefined ? '' : p.ok ? ', predicted correctly' : ', predicted wrongly'}`,
                onClick: () => onSelect(p.id),
                onKeyDown: (e: React.KeyboardEvent) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelect(p.id);
                  }
                },
              }
            : {};
          return (
            <g
              key={p.id}
              data-point={p.id}
              data-class={p.c}
              data-correct={p.ok}
              className={`p23-pt${sel ? ' p23-pt-on' : ''}${onSelect ? ' p23-pt-pick' : ''}`}
              {...act}
            >
              {sel && <circle cx={px(p.x)} cy={py(p.y)} r={17} className="p23-pt-ring" />}
              {p.c === 1 ? (
                <rect x={px(p.x) - 8} y={py(p.y) - 8} width={16} height={16} className="p22-pt p22-pt-1" />
              ) : (
                <circle cx={px(p.x)} cy={py(p.y)} r={9} className="p22-pt p22-pt-0" />
              )}
              {p.label && (
                <text x={px(p.x) + 13} y={py(p.y) - 9} className="p22-pt-label">
                  {p.label}
                </text>
              )}
              {p.ok !== undefined && (
                <text
                  x={px(p.x) + 13}
                  y={py(p.y) + 15}
                  className={`p22-pt-mark ${p.ok ? 'p22-ok' : 'p22-bad'}`}
                >
                  {p.ok ? '✓' : '✕'}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <figcaption className="p22-plot-caption">
        <span className="p22-mark p22-mark-1">■</span> {classNames[1]} ·{' '}
        <span className="p22-mark p22-mark-0">○</span> {classNames[0]}. Shading: the class the network
        predicts there.
        {caption && <> {caption}</>}
      </figcaption>
    </figure>
  );
}

/** One activation function's curve over [−zMax, zMax]. */
export function ActGraph({
  zs,
  values,
  yLo,
  yHi,
  label,
  guides,
}: {
  zs: number[];
  values: number[];
  yLo: number;
  yHi: number;
  label: string;
  /** Horizontal guides (the range's bounds). */
  guides?: number[];
}) {
  const W = 260;
  const H = 170;
  const m = 26;
  const z0 = zs[0];
  const z1 = zs[zs.length - 1];
  const x = (z: number) => m + ((z - z0) / (z1 - z0)) * (W - 2 * m);
  const y = (v: number) => H - m - ((Math.min(yHi, Math.max(yLo, v)) - yLo) / (yHi - yLo)) * (H - 2 * m);
  // The curve is drawn point to point; a jump (the step at 0) is drawn as a jump, not a slope.
  let d = '';
  values.forEach((v, i) => {
    const jump = i > 0 && Math.abs(v - values[i - 1]) > 0.5 && Math.abs(zs[i] - zs[i - 1]) < 0.5;
    d += `${i === 0 || jump ? 'M' : 'L'}${x(zs[i]).toFixed(1)} ${y(v).toFixed(1)} `;
  });
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="p23-act" role="img" aria-label={label} data-figure="activation">
      <line x1={m} x2={W - m} y1={y(0)} y2={y(0)} className="p23-axis-line" />
      <line x1={x(0)} x2={x(0)} y1={m - 8} y2={H - m + 4} className="p23-axis-line" />
      {guides?.map((v) => (
        <g key={v}>
          <line x1={m} x2={W - m} y1={y(v)} y2={y(v)} className="p23-guide" />
          <text x={m - 4} y={y(v) + 4} textAnchor="end" className="p22-tick">
            {String(v).replace('-', '−')}
          </text>
        </g>
      ))}
      <text x={W - m} y={y(0) + 14} textAnchor="end" className="p22-tick">
        z
      </text>
      <text x={x(z0)} y={H - 6} className="p22-tick">
        {String(z0).replace('-', '−')}
      </text>
      <text x={x(z1)} y={H - 6} textAnchor="end" className="p22-tick">
        {z1}
      </text>
      <path d={d} className="p23-curve" />
    </svg>
  );
}

const ACT_FORM: Record<string, string> = {
  sigmoid: 'sigmoid(z) = 1 / (1 + e^−z)',
  tanh: 'tanh(z)',
  relu: 'ReLU(z) = max(0, z)',
  linear: 'no activation: output = z',
};

/** One neuron's computation, every number from the engine trace it is given. */
export function NeuronInspect({ id, n, inputs }: { id: string; n: NeuronStep; inputs: string[] }) {
  const v = (x: number) => (Number.isInteger(x) ? num.input(x) : num.score(x));
  return (
    <div className="p23-inspect" data-value={`inspect-${id}`}>
      <p className="p23-inspect-title">
        <strong>{id}</strong>
      </p>
      <table className="p21-table p23-calc-table">
        <thead>
          <tr>
            <th scope="col">Incoming</th>
            <th scope="col">Value</th>
            <th scope="col">× weight</th>
            <th scope="col">= contribution</th>
          </tr>
        </thead>
        <tbody>
          {n.x.map((x, i) => (
            <tr key={i} data-value={`inspect-${id}-c${i}`}>
              <th scope="row">{inputs[i]}</th>
              <td>{v(x)}</td>
              <td>{num.param(n.w[i])}</td>
              <td>{num.score(n.contributions[i])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="p21-line" data-value={`inspect-${id}-z`}>
        Sum {num.score(n.sum)} + bias {num.param(n.b)} = pre-activation z = <strong>{num.sum(n.z)}</strong>
      </p>
      <p className="p21-line" data-value={`inspect-${id}-out`}>
        Activation: {ACT_FORM[n.act] ?? n.act} → output <strong>{num.score(n.score)}</strong>
      </p>
    </div>
  );
}

/** A plane separating two groups of points in three dimensions: an illustration of the idea, not computed data. */
export function PlaneSketch() {
  // An isometric box with a tilted plane through it and a few points on each side.
  const P = (x: number, y: number, z: number) => [120 + (x - y) * 60, 150 + (x + y) * 28 - z * 70] as const;
  const plane = [P(0, 0, 0.75), P(1, 0, 0.4), P(1, 1, 0.1), P(0, 1, 0.45)];
  const box = [
    [P(0, 0, 0), P(1, 0, 0)],
    [P(1, 0, 0), P(1, 1, 0)],
    [P(1, 1, 0), P(0, 1, 0)],
    [P(0, 1, 0), P(0, 0, 0)],
    [P(0, 0, 0), P(0, 0, 1)],
    [P(1, 0, 0), P(1, 0, 1)],
    [P(0, 1, 0), P(0, 1, 1)],
  ];
  const above = [P(0.2, 0.3, 0.9), P(0.6, 0.2, 0.85), P(0.3, 0.7, 0.8)];
  const below = [P(0.7, 0.6, 0.1), P(0.5, 0.8, 0.05), P(0.8, 0.3, 0.12)];
  return (
    <svg
      viewBox="0 0 240 230"
      className="p23-sketch"
      role="img"
      aria-label="Illustration: a flat plane separating two groups of points in three dimensions"
    >
      {box.map(([a, b], i) => (
        <line key={i} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} className="p23-axis-line" />
      ))}
      <polygon points={plane.map((p) => p.join(',')).join(' ')} className="p23-plane" />
      {above.map((p, i) => (
        <rect key={`a${i}`} x={p[0] - 5} y={p[1] - 5} width={10} height={10} className="p22-pt p22-pt-1" />
      ))}
      {below.map((p, i) => (
        <circle key={`b${i}`} cx={p[0]} cy={p[1]} r={5} className="p22-pt p22-pt-0" />
      ))}
    </svg>
  );
}
