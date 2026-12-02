/**
 * Several series over epochs or updates on one chart (Level 3). Series are told apart by colour and by line pattern,
 * and listed in a legend with their last value; a table with every value is available on request. The values are
 * passed in from engine runs; the chart only draws them.
 */
import { fmt } from '../../format';
import { Disclosure } from '../../components/ui';

export interface Series {
  label: string;
  values: number[];
}

const COLORS = [
  'var(--lv-input)',
  'var(--lv-incorrect)',
  'var(--lv-weight)',
  'var(--lv-bias)',
  'var(--lv-correct)',
];
const DASHES = [undefined, '7 4', '2 3', '10 3 2 3', '4 4'];

export function RunsChart({
  series,
  title,
  xLabel = 'epoch',
  log = false,
  marker,
  cap,
  height = 230,
  start0 = false,
  marks = [],
  wide = false,
  fit = false,
  onPick,
  emphasis,
  offset,
  colors,
}: {
  series: Series[];
  title: string;
  xLabel?: string;
  /** Logarithmic loss axis (losses from 0.001 to 10 on one chart). */
  log?: boolean;
  /** A 0-based position to mark with a vertical line. */
  marker?: number;
  /** Values above the cap are drawn at the cap (the table holds the exact values). */
  cap?: number;
  height?: number;
  /** Number positions from 0 (iteration 0 = the starting parameters) instead of 1. */
  start0?: boolean;
  /** Further 0-based positions to mark with thin vertical lines (e.g. where the learning rate changed). */
  marks?: number[];
  /** Use the full width of the container. */
  wide?: boolean;
  /** Linear axis spanning the data's own range (a parameter that moves from 90.00 to 90.09), not from 0. */
  fit?: boolean;
  /** Pointer selection of a position (the page offers the same choice as buttons for the keyboard). */
  onPick?: (i: number) => void;
  /** One series drawn emphasised (with a dot at the marker); the others subdued. */
  emphasis?: number;
  /** The number of the first position (overrides start0), e.g. 600 for a run's later part. */
  offset?: number;
  /** One colour per series (default: the chart's own palette); line patterns still differ. */
  colors?: string[];
}) {
  const o = offset ?? (start0 ? 0 : 1);
  const W = 560;
  const H = height;
  const m = { l: 52, r: 14, t: 12, b: 32 };
  const n = Math.max(...series.map((s) => s.values.length), 2);
  const finite = series.flatMap((s) => s.values).filter((v) => Number.isFinite(v));
  const spread = Math.max(...finite) - Math.min(...finite);
  const pad = spread > 0 ? spread * 0.08 : Math.abs(Math.max(...finite)) * 0.01 || 1;
  const top = fit && !log ? Math.max(...finite) + pad : Math.min(cap ?? Infinity, Math.max(...finite, 1e-6));
  // A linear axis spans the data (parameter values can be negative); a log axis needs positive values.
  const low = fit && !log ? Math.min(...finite) - pad : Math.min(...finite, 0);
  const bottom = log ? Math.max(Math.min(...finite.filter((v) => v > 0), top / 10), 1e-4) : low;
  const lo = log ? Math.log10(bottom) : low;
  const hi = log ? Math.log10(top) : top + (top - low) * 0.05;
  const x = (i: number): number => m.l + (i * (W - m.l - m.r)) / Math.max(1, n - 1);
  const y = (v: number): number => {
    const c = Math.min(Number.isFinite(v) ? v : top, top);
    const q = log ? Math.log10(Math.max(c, bottom)) : c;
    return H - m.b - ((q - lo) / (hi - lo || 1)) * (H - m.t - m.b);
  };
  // At most about six labelled decades on a log axis.
  const decades = Math.floor(hi) - Math.ceil(lo) + 1;
  const every = Math.max(1, Math.ceil(decades / 6));
  const ticks = log
    ? Array.from({ length: decades }, (_, i) => Math.ceil(lo) + i)
        .filter((e) => (e - Math.ceil(lo)) % every === 0)
        .map((e) => 10 ** e)
    : fit
      ? [low, (low + hi) / 2, hi]
      : low < 0
        ? [low, 0, top]
        : [0, hi / 2, hi];
  const desc = series
    .map((s) => `${s.label}: from ${fmt(s.values[0], 3)} to ${fmt(s.values.at(-1), 3)}`)
    .join('; ');
  return (
    <figure style={{ margin: 0, maxWidth: wide ? 'none' : 680 }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}. ${desc}.`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} className="lv-svg-grid" />
            <text x={m.l - 6} y={y(t) + 4} textAnchor="end" className="lv-svg-muted">
              {log && (t >= 1e4 || t < 1e-3)
                ? `1e${Math.round(Math.log10(t)) > 0 ? '+' : ''}${Math.round(Math.log10(t))}`
                : fmt(t, (fit && spread < 1) || (Math.abs(t) < 0.01 && t !== 0) ? 3 : 2)}
            </text>
          </g>
        ))}
        {[0, Math.floor((n - 1) / 2), n - 1].map((i) => (
          <text key={i} x={x(i)} y={H - m.b + 16} textAnchor="middle" className="lv-svg-muted">
            {i + o}
          </text>
        ))}
        {marks.map((p) => (
          <line
            key={`m${p}`}
            x1={x(p)}
            x2={x(p)}
            y1={m.t}
            y2={H - m.b}
            stroke="var(--lv-muted)"
            strokeWidth={1}
            strokeDasharray="2 3"
          />
        ))}
        <text x={W - m.r} y={H - 2} textAnchor="end" className="lv-svg-muted">
          {xLabel} →
        </text>
        {marker !== undefined && (
          <line
            x1={x(marker)}
            x2={x(marker)}
            y1={m.t}
            y2={H - m.b}
            stroke="var(--lv-text)"
            strokeWidth={1.5}
            strokeDasharray="3 3"
          />
        )}
        {series.map((s, k) => (
          <path
            key={s.label}
            d={s.values.map((v, i) => `${i ? 'L' : 'M'}${x(i)},${y(v)}`).join(' ')}
            fill="none"
            stroke={(colors ?? COLORS)[k % (colors ?? COLORS).length]}
            strokeWidth={emphasis === undefined ? 2.5 : emphasis === k ? 3.5 : 1.8}
            strokeDasharray={DASHES[k % DASHES.length]}
            opacity={emphasis === undefined || emphasis === k ? 1 : 0.35}
            data-series={k}
            data-emphasis={emphasis === k || undefined}
          />
        ))}
        {marker !== undefined &&
          emphasis !== undefined &&
          series[emphasis]?.values[marker] !== undefined &&
          Number.isFinite(series[emphasis].values[marker]) && (
            <circle
              cx={x(marker)}
              cy={y(series[emphasis].values[marker])}
              r={5.5}
              fill={(colors ?? COLORS)[emphasis % (colors ?? COLORS).length]}
              stroke="var(--lv-surface)"
              strokeWidth={2}
              data-value="chart-point"
            />
          )}
        {onPick && (
          <rect
            x={m.l}
            y={m.t}
            width={W - m.l - m.r}
            height={H - m.t - m.b}
            fill="transparent"
            style={{ cursor: 'crosshair' }}
            aria-hidden="true"
            data-control="chart-pick"
            onClick={(e) => {
              const box = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
              const px = ((e.clientX - box.left) / box.width) * W;
              const i = Math.round(((px - m.l) / (W - m.l - m.r)) * Math.max(1, n - 1));
              onPick(Math.min(n - 1, Math.max(0, i)));
            }}
          />
        )}
      </svg>
      <ul className="lv-legend">
        {series.map((s, k) => (
          <li key={s.label}>
            <svg width="28" height="8" aria-hidden="true">
              <line
                x1="0"
                y1="4"
                x2="28"
                y2="4"
                stroke={(colors ?? COLORS)[k % (colors ?? COLORS).length]}
                strokeWidth="2.5"
                strokeDasharray={DASHES[k % DASHES.length]}
              />
            </svg>
            {s.label} · last {fmt(s.values.at(-1), 4)}
          </li>
        ))}
      </ul>
      <Disclosure summary={`${title}: every value as a table`}>
        <div className="lv-table-wrap" tabIndex={0} role="region" aria-label={`${title}, as a table`}>
          <table className="lv-table lv-small">
            <thead>
              <tr>
                <th scope="col">{xLabel}</th>
                {series.map((s) => (
                  <th key={s.label} scope="col">
                    {s.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Array.from({ length: n }, (_, i) => (
                <tr key={i}>
                  <td className="num">{i + o}</td>
                  {series.map((s) => (
                    <td key={s.label} className="num">
                      {s.values[i] === undefined ? '—' : fmt(s.values[i], 4)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Disclosure>
    </figure>
  );
}
