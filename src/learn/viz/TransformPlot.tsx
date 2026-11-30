/**
 * Points and grid lines in a plane, as some layer left them. The coordinates are passed in from engine probes.
 * The plot draws them and computes nothing.
 */
import { scaleLinear } from 'd3-scale';
import { Fragment, useId, type KeyboardEvent, type ReactNode } from 'react';
import { fmt } from '../format';

export interface PlotPoint {
  x: number;
  y: number;
  cls: 0 | 1;
  label?: string;
}

export function TransformPlot({
  points,
  lines = [],
  frame = [-3, 3, -3, 3],
  title,
  size = 260,
  axes = ['x₁', 'x₂'],
  extra,
  onPick,
  onHover,
  selected,
  trails,
  ghost,
  pointName,
  overlay,
}: {
  points: PlotPoint[];
  lines?: { x: number; y: number }[][];
  frame?: [number, number, number, number];
  title: string;
  size?: number;
  axes?: [string, string];
  extra?: ReactNode;
  /** Opt-in (ADR-111): the points become buttons; choosing one calls this with its index. */
  onPick?: (index: number) => void;
  /** Opt-in: pointing at a point (or leaving it, null), so a page can highlight it elsewhere too. */
  onHover?: (index: number | null) => void;
  /** Opt-in: the index of the point to mark with a ring. */
  selected?: number | null;
  /** Opt-in: where each point was before the last change (null: not moved); drawn faintly with a trail. */
  trails?: ({ x: number; y: number } | null)[];
  /** Opt-in: grid lines drawn faintly underneath, such as the original grid for comparison. */
  ghost?: { x: number; y: number }[][];
  /** Opt-in: a point's name in words, for its button label (default "point at (x, y)"). */
  pointName?: (index: number) => string;
  /** Opt-in (ADR-112): a second set of positions drawn as dashed rings over the points, to compare two results. */
  overlay?: { x: number; y: number }[];
}) {
  const m = 26;
  const sx = scaleLinear()
    .domain([frame[0], frame[1]])
    .range([m, size - 6]);
  const sy = scaleLinear()
    .domain([frame[2], frame[3]])
    .range([size - m, 6]);
  const clip = `lv-clip-${useId().replace(/:/g, '')}`;
  const desc = points.map((p) => `${p.label ?? 'point'} at (${fmt(p.x)}, ${fmt(p.y)})`).join('; ');
  return (
    <figure style={{ margin: 0 }}>
      <figcaption className="lv-tp-title">{title}</figcaption>
      <svg viewBox={`0 0 ${size} ${size}`} role={onPick ? 'group' : 'img'} aria-label={`${title}. ${desc}.`}>
        <defs>
          <clipPath id={clip}>
            <rect x={m} y={6} width={size - 6 - m} height={size - m - 6} />
          </clipPath>
        </defs>
        <rect
          x={m}
          y={6}
          width={size - 6 - m}
          height={size - m - 6}
          fill="var(--lv-surface)"
          stroke="var(--lv-border)"
        />
        <line x1={sx(0)} x2={sx(0)} y1={6} y2={size - m} stroke="var(--lv-muted)" strokeWidth={1.5} />
        <line x1={m} x2={size - 6} y1={sy(0)} y2={sy(0)} stroke="var(--lv-muted)" strokeWidth={1.5} />
        {[-2, 2].map((t) => (
          <g key={t} aria-hidden="true">
            <text x={sx(t)} y={size - m + 12} textAnchor="middle" className="lv-svg-muted lv-tp-tick">
              {t}
            </text>
            <text x={m - 4} y={sy(t) + 4} textAnchor="end" className="lv-svg-muted lv-tp-tick">
              {t}
            </text>
          </g>
        ))}
        <text x={size - 6} y={size - 4} textAnchor="end" className="lv-tp-axis">
          {axes[0]} →
        </text>
        <text x={2} y={14} className="lv-tp-axis">
          {axes[1]} ↑
        </text>
        <g clipPath={`url(#${clip})`}>
          {ghost?.map((l, i) => (
            <polyline
              key={`g${i}`}
              points={l.map((p) => `${sx(p.x)},${sy(p.y)}`).join(' ')}
              fill="none"
              stroke="var(--lv-muted)"
              strokeWidth={1}
              strokeDasharray="3 3"
              opacity={0.45}
              className="lv-tp-ghost"
            />
          ))}
          {lines.map((l, i) => (
            <polyline
              key={i}
              points={l.map((p) => `${sx(p.x)},${sy(p.y)}`).join(' ')}
              fill="none"
              stroke="var(--lv-weight)"
              strokeWidth={1.25}
              opacity={0.55}
            />
          ))}
          {extra && <g>{extra}</g>}
          {overlay?.map((q, i) => (
            <circle
              key={`o${i}`}
              cx={sx(q.x)}
              cy={sy(q.y)}
              r={11}
              fill="none"
              stroke="var(--lv-focus)"
              strokeWidth={2}
              strokeDasharray="3 2"
              data-overlay={i}
              aria-hidden="true"
            />
          ))}
          {trails?.map((t, i) =>
            t && points[i] && Math.hypot(t.x - points[i].x, t.y - points[i].y) > 1e-9 ? (
              <g key={`t${i}`} className="lv-tp-trail" data-trail={i} aria-hidden="true">
                <line
                  x1={sx(t.x)}
                  y1={sy(t.y)}
                  x2={sx(points[i].x)}
                  y2={sy(points[i].y)}
                  stroke="var(--lv-muted)"
                  strokeWidth={1.5}
                  strokeDasharray="2 3"
                />
                <circle
                  cx={sx(t.x)}
                  cy={sy(t.y)}
                  r={5}
                  fill="none"
                  stroke="var(--lv-muted)"
                  strokeWidth={1.5}
                />
              </g>
            ) : null,
          )}
          {points.map((p, i) => {
            const mark =
              p.cls === 1 ? (
                <circle
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={7}
                  fill="var(--lv-input)"
                  stroke="var(--lv-text)"
                  strokeWidth={1.5}
                />
              ) : (
                <rect
                  x={sx(p.x) - 6}
                  y={sy(p.y) - 6}
                  width={12}
                  height={12}
                  fill="var(--lv-surface)"
                  stroke="var(--lv-text)"
                  strokeWidth={2}
                />
              );
            if (!onPick && selected === undefined) return <Fragment key={i}>{mark}</Fragment>;
            const name = pointName?.(i) ?? `${p.label ?? 'point'} at (${fmt(p.x)}, ${fmt(p.y)})`;
            return (
              <g
                key={i}
                data-point={i}
                className={onPick ? 'lv-tp-pick' : undefined}
                {...(onPick
                  ? {
                      role: 'button',
                      tabIndex: 0,
                      'aria-label': `${name}. Follow this point.`,
                      'aria-pressed': selected === i,
                      onClick: () => onPick(i),
                      onKeyDown: (e: KeyboardEvent) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onPick(i);
                        }
                      },
                    }
                  : {})}
                {...(onHover
                  ? {
                      onMouseEnter: () => onHover(i),
                      onMouseLeave: () => onHover(null),
                      onFocus: () => onHover(i),
                      onBlur: () => onHover(null),
                    }
                  : {})}
              >
                {onPick && <circle cx={sx(p.x)} cy={sy(p.y)} r={14} fill="transparent" />}
                {selected === i && (
                  <circle
                    cx={sx(p.x)}
                    cy={sy(p.y)}
                    r={12}
                    fill="none"
                    stroke="var(--lv-focus)"
                    strokeWidth={3}
                    data-selected="true"
                  />
                )}
                {mark}
              </g>
            );
          })}
        </g>
      </svg>
    </figure>
  );
}
