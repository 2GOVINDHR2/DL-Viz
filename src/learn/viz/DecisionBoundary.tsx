/**
 * A two-input classifier's decision boundary. The shaded region is where the network's output reaches `level`,
 * read cell by cell from the engine's evaluation grid. The line is where the grid crosses `level`. Points show
 * their target class by shape (filled circle = 1, open square = 0) and whether the network got them right by
 * symbol (✓ or ✕), as well as by colour.
 *
 * Opt-in (Level 1 Experiment 02, ADR-106): `annotate` labels each point with its inputs, names the two regions,
 * enlarges the axis text and gives each point a tooltip; `onPick` makes the points buttons that choose a row
 * (`selected` outlines the chosen one). Without them the chart is unchanged for every other page.
 */
import { scaleLinear } from 'd3-scale';
import { memo, useMemo, type KeyboardEvent } from 'react';
import type { Grid } from '../engine/probe';
import { fmt } from '../format';
import { contourSegments, shareAbove } from './contour';

export interface BoundaryPoint {
  x: number[];
  target: number;
  /** The network's answer for this point, when the record holds it; without it no correctness is shown. */
  predicted?: number;
  label?: string;
}

const Regions = memo(function Regions({
  grid,
  level,
  sx,
  sy,
}: {
  grid: Grid;
  level: number;
  sx: (v: number) => number;
  sy: (v: number) => number;
}) {
  const { resolution: n, bounds, values } = grid;
  const cw = (bounds[1] - bounds[0]) / n;
  const ch = (bounds[3] - bounds[2]) / n;
  const rects = [];
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      if (values[r * n + c] < level) continue;
      const x0 = sx(bounds[0] + c * cw);
      const y0 = sy(bounds[2] + (r + 1) * ch);
      rects.push(
        <rect
          key={r * n + c}
          x={x0}
          y={y0}
          width={sx(bounds[0] + (c + 1) * cw) - x0 + 0.5}
          height={sy(bounds[2] + r * ch) - y0 + 0.5}
          className="lv-region-pos"
        />,
      );
    }
  return <g aria-hidden="true">{rects}</g>;
});

export function DecisionBoundary({
  grid,
  level,
  points,
  size = 360,
  title,
  axes = ['x₁', 'x₂'],
  annotate = false,
  onPick,
  onHover,
  selected,
  previous,
  explaining,
}: {
  grid: Grid;
  level: number;
  points: BoundaryPoint[];
  size?: number;
  title: string;
  axes?: [string, string];
  annotate?: boolean;
  onPick?: (index: number) => void;
  /** Pointing at a point (or leaving it, null): lets a page highlight the same example elsewhere. */
  onHover?: (index: number | null) => void;
  selected?: number | null;
  /**
   * Opt-in (ADR-111): the state before the last change, drawn faintly: the old boundary as a dashed line, and each
   * point's old position (null: not moved) with a trail to the new one.
   */
  previous?: { grid?: Grid; points?: (number[] | null)[] };
  /** Opt-in: the part of the chart being explained, for highlighting ('points', 'boundary', 'regions', 'marks', 'axes'). */
  explaining?: string | null;
}) {
  const m = 34;
  const [x0, x1, y0, y1] = grid.bounds;
  const sx = useMemo(
    () =>
      scaleLinear()
        .domain([x0, x1])
        .range([m, size - 8]),
    [x0, x1, size],
  );
  const sy = useMemo(
    () =>
      scaleLinear()
        .domain([y0, y1])
        .range([size - m, 8]),
    [y0, y1, size],
  );
  const segs = useMemo(() => contourSegments(grid, level), [grid, level]);
  const oldSegs = useMemo(
    () => (previous?.grid ? contourSegments(previous.grid, level) : []),
    [previous?.grid, level],
  );
  const share = shareAbove(grid, level);
  const judged = points.filter((p) => p.predicted !== undefined);
  const right = judged.filter((p) => p.predicted === p.target).length;
  const desc =
    `The region where the output is 1 covers about ${Math.round(share * 100)} % of the square` +
    (segs.length
      ? ', separated from the rest by the decision boundary. '
      : '; there is no boundary inside the square. ') +
    points
      .map((p) =>
        p.predicted === undefined
          ? `Point (${p.x.map((v) => fmt(v, 1)).join(', ')}): target ${p.target}.`
          : `Point (${p.x.map((v) => fmt(v, 1)).join(', ')}): target ${p.target}, output ${p.predicted}, ${p.predicted === p.target ? 'correct' : 'incorrect'}.`,
      )
      .join(' ') +
    (judged.length ? ` ${right} of ${judged.length} correct.` : '');
  const ticks = sx.ticks(4);
  const regions = annotate ? regionCentres(grid, level, points, size) : null;
  const name = (p: BoundaryPoint): string => p.label ?? `(${p.x.map((v) => fmt(v, 0)).join(', ')})`;
  /** Points drawn at the same place (as ReLU can make them) get their labels stacked, not overprinted. */
  const stackAt = points.map(
    (p, i) => points.slice(0, i).filter((q) => q.x[0] === p.x[0] && q.x[1] === p.x[1]).length,
  );
  const pointText = (p: BoundaryPoint): string =>
    `Input ${name(p)}` +
    (p.predicted === undefined
      ? `: target ${p.target}`
      : `: perceptron output ${p.predicted}, target ${p.target}, ${p.predicted === p.target ? 'correct' : 'wrong'}`);
  return (
    <figure
      style={{ margin: 0 }}
      className={annotate ? 'lv-db-annot' : undefined}
      data-explaining={explaining ?? undefined}
    >
      <svg viewBox={`0 0 ${size} ${size}`} role={onPick ? 'group' : 'img'} aria-label={`${title}. ${desc}`}>
        <rect x={m} y={8} width={size - 8 - m} height={size - m - 8} className="lv-region-neg" />
        <Regions grid={grid} level={level} sx={sx} sy={sy} />
        {ticks.map((t) => (
          <g key={t}>
            <line x1={sx(t)} x2={sx(t)} y1={8} y2={size - m} className="lv-svg-grid" opacity={0.6} />
            <line x1={m} x2={size - 8} y1={sy(t)} y2={sy(t)} className="lv-svg-grid" opacity={0.6} />
            <text x={sx(t)} y={size - m + 16} textAnchor="middle" className="lv-svg-muted">
              {fmt(t, 1)}
            </text>
            <text x={m - 6} y={sy(t) + 4} textAnchor="end" className="lv-svg-muted">
              {fmt(t, 1)}
            </text>
          </g>
        ))}
        <text
          x={size - 8}
          y={size - 4}
          textAnchor="end"
          className={explaining === undefined ? 'lv-svg-muted' : 'lv-svg-muted lv-db-axis-label'}
        >
          {axes[0]} →
        </text>
        <text
          x={4}
          y={14}
          className={explaining === undefined ? 'lv-svg-muted' : 'lv-svg-muted lv-db-axis-label'}
        >
          {axes[1]} ↑
        </text>
        {/* The boundary before the last change (opt-in), only when it was drawn in the same frame. */}
        {previous?.grid &&
          previous.grid.bounds.every((v, k) => v === grid.bounds[k]) &&
          oldSegs.map((s, i) => (
            <line
              key={`old${i}`}
              x1={sx(s[0])}
              y1={sy(s[1])}
              x2={sx(s[2])}
              y2={sy(s[3])}
              className="lv-boundary-old"
              data-old-boundary="true"
            />
          ))}
        {segs.map((s, i) => (
          <line
            key={i}
            x1={sx(s[0])}
            y1={sy(s[1])}
            x2={sx(s[2])}
            y2={sy(s[3])}
            className="lv-boundary-line"
          />
        ))}
        {regions &&
          (['pos', 'neg'] as const).map((k) =>
            regions[k] ? (
              <g key={k} aria-hidden="true" className="lv-db-region-label">
                <rect x={sx(regions[k]![0]) - 42} y={sy(regions[k]![1]) - 12} width={84} height={22} rx={5} />
                <text x={sx(regions[k]![0])} y={sy(regions[k]![1]) + 4} textAnchor="middle">
                  output {k === 'pos' ? 1 : 0}
                </text>
              </g>
            ) : null,
          )}
        {previous?.points?.map((q, i) =>
          q && points[i] && (q[0] !== points[i].x[0] || q[1] !== points[i].x[1]) ? (
            <g key={`trail${i}`} className="lv-db-trail" data-trail={i} aria-hidden="true">
              <line
                x1={sx(q[0])}
                y1={sy(q[1])}
                x2={sx(points[i].x[0])}
                y2={sy(points[i].x[1])}
                stroke="var(--lv-muted)"
                strokeWidth={2}
                strokeDasharray="3 4"
              />
              <circle
                cx={sx(q[0])}
                cy={sy(q[1])}
                r={8}
                fill="none"
                stroke="var(--lv-muted)"
                strokeWidth={2}
              />
            </g>
          ) : null,
        )}
        {points.map((p, i) => {
          const cx = sx(p.x[0]);
          const cy = sy(p.x[1]);
          const judgedHere = p.predicted !== undefined;
          const ok = p.predicted === p.target;
          const hover = onHover
            ? {
                onMouseEnter: () => onHover(i),
                onMouseLeave: () => onHover(null),
                onFocus: () => onHover(i),
                onBlur: () => onHover(null),
              }
            : {};
          const pick = onPick
            ? {
                role: 'button',
                tabIndex: 0,
                'aria-label': `${pointText(p)}. Show its calculation.`,
                'aria-pressed': selected === i,
                onClick: () => onPick(i),
                onKeyDown: (e: KeyboardEvent) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onPick(i);
                  }
                },
                className: 'lv-db-pick',
                'data-point': p.x.join(','),
              }
            : {};
          return (
            <g key={i} {...pick} {...hover}>
              {annotate && <title>{pointText(p)}</title>}
              {selected === i && (
                <circle cx={cx} cy={cy} r={23} fill="none" stroke="var(--lv-focus)" strokeWidth={3} />
              )}
              {judgedHere && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={17}
                  fill="none"
                  strokeWidth={3}
                  className={ok ? 'lv-pt-ok' : 'lv-pt-bad'}
                  strokeDasharray={ok ? undefined : '4 3'}
                />
              )}
              {p.target === 1 ? (
                <circle
                  cx={cx}
                  cy={cy}
                  r={9}
                  fill="var(--lv-input)"
                  stroke="var(--lv-text)"
                  strokeWidth={1.5}
                />
              ) : (
                <rect
                  x={cx - 8}
                  y={cy - 8}
                  width={16}
                  height={16}
                  fill="var(--lv-surface)"
                  stroke="var(--lv-text)"
                  strokeWidth={2}
                />
              )}
              {judgedHere && (
                <text x={cx + 20} y={cy - 12} className="lv-svg-mono" style={{ fontSize: 14 }}>
                  {ok ? '✓' : '✕'}
                </text>
              )}
              {annotate && (
                <text x={cx} y={cy + 34 + 15 * stackAt[i]} textAnchor="middle" className="lv-db-point-label">
                  {name(p)}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <figcaption className="lv-small lv-muted">{title}</figcaption>
    </figure>
  );
}

/**
 * Where to label each region (output 1 and output 0), in input coordinates: the cell of that region farthest from
 * every data point, so a label never covers one; null when the region has no cell clear of the points.
 */
function regionCentres(
  grid: Grid,
  level: number,
  points: BoundaryPoint[],
  size: number,
): Record<'pos' | 'neg', [number, number] | null> {
  const { resolution: n, bounds, values } = grid;
  // The label box is 84 × 22 px; keep it whole inside the plot (about size − 42 px across n cells).
  const cell = (size - 42) / n;
  const hx = Math.ceil(46 / cell);
  const hy = Math.ceil(13 / cell);
  const cw = (bounds[1] - bounds[0]) / n;
  const ch = (bounds[3] - bounds[2]) / n;
  const span = Math.max(bounds[1] - bounds[0], bounds[3] - bounds[2]);
  const best = {
    pos: { d: -1, at: null as [number, number] | null },
    neg: { d: -1, at: null as [number, number] | null },
  };
  for (let r = hy; r < n - hy; r++)
    for (let c = hx; c < n - hx; c++) {
      const x = bounds[0] + (c + 0.5) * cw;
      const y = bounds[2] + (r + 0.5) * ch;
      const k = values[r * n + c] >= level ? 'pos' : 'neg';
      // The label (about 0.24 × 0.06 of the square) must lie wholly inside its region.
      const ok = [-3, 3].every((dc) =>
        [-1, 1].every((dr) => (values[(r + dr) * n + c + dc] >= level ? 'pos' : 'neg') === k),
      );
      if (!ok) continue;
      const d = Math.min(...points.map((p) => Math.hypot((p.x[0] - x) / 1.6, (p.x[1] - y) * 1.6)));
      if (d > best[k].d) best[k] = { d, at: [x, y] };
    }
  const clear = 0.16 * span;
  return {
    pos: best.pos.d >= clear ? best.pos.at : null,
    neg: best.neg.d >= clear ? best.neg.at : null,
  };
}

export function BoundaryLegend({
  positive = 'output 1',
  negative = 'output 0',
  marks = true,
}: {
  positive?: string;
  negative?: string;
  marks?: boolean;
}) {
  return (
    <ul className="lv-legend">
      <li>
        <svg width="18" height="14" aria-hidden="true">
          <rect width="18" height="14" className="lv-region-pos" stroke="var(--lv-border)" />
        </svg>
        shaded: {positive}
      </li>
      <li>
        <svg width="18" height="14" aria-hidden="true">
          <rect width="18" height="14" className="lv-region-neg" stroke="var(--lv-border)" />
        </svg>
        unshaded: {negative}
      </li>
      <li>
        <svg width="24" height="4" aria-hidden="true">
          <line x1="0" x2="24" y1="2" y2="2" className="lv-boundary-line" />
        </svg>
        decision boundary
      </li>
      <li>
        <svg width="14" height="14" aria-hidden="true">
          <circle cx="7" cy="7" r="5" fill="var(--lv-input)" stroke="var(--lv-text)" />
        </svg>
        target 1
      </li>
      <li>
        <svg width="14" height="14" aria-hidden="true">
          <rect
            x="2"
            y="2"
            width="10"
            height="10"
            fill="var(--lv-surface)"
            stroke="var(--lv-text)"
            strokeWidth="2"
          />
        </svg>
        target 0
      </li>
      {marks && <li>✓ solid green ring: correct</li>}
      {marks && <li>✕ dashed red ring: incorrect</li>}
    </ul>
  );
}
