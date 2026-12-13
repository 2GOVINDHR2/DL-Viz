/**
 * The decision-boundary chart of the final experiment (ADR-136/137/138). Everything drawn comes from the actual
 * network: the regions are its predictions over a grid of the input square, the line is where they cross ½, and the
 * learner's own points and generated examples carry the network's own prediction for them. Training points (filled)
 * and test points (hollow) are the arrangement's real split; nothing is ever added to them here.
 */
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { contourSegments } from '../viz/contour';
import type { Grid, Points, XY } from './net';

/** The chart is drawn in a square of this many units. */
export const S = 480;

type RGB = [number, number, number];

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

function rgb(color: string): RGB {
  const m = /^#([0-9a-f]{6})$/i.exec(color.trim());
  if (m) {
    const n = parseInt(m[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const p = color.match(/\d+(\.\d+)?/g)?.map(Number) ?? [128, 128, 128];
  return [p[0], p[1], p[2]];
}

function regionImage(grid: Grid, a: RGB, b: RGB): string {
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

/** How long the points take to move to their new positions when only the noise changes. */
const MOVE_MS = 700;
const reducedMotion = () =>
  typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

/**
 * The positions to draw. When the learner changes only the noise (same pattern, arrangement and split), the points
 * are the same points moved by a different amount, so each one glides from where it was to where it now is — the
 * data the engine will train on — and a faint trail shows how far it moved. Any other change redraws at once.
 */
function useMoves(pts: Points): { xs: XY[]; from: XY[] | null; t: number } {
  const prev = useRef(pts);
  const [move, setMove] = useState<{ from: XY[]; to: Points; t: number } | null>(null);
  useEffect(() => {
    const a = prev.current;
    prev.current = pts;
    const b = pts;
    const same =
      a !== b &&
      a.config.dataset === b.config.dataset &&
      a.config.arrangement === b.config.arrangement &&
      a.config.trainPct === b.config.trainPct &&
      a.config.noise !== b.config.noise &&
      a.xs.length === b.xs.length;
    if (!same || reducedMotion()) return setMove(null);
    const from = a.xs;
    let frame = 0;
    const t0 = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, (now - t0) / MOVE_MS);
      setMove(t < 1 ? { from, to: b, t } : null);
      if (t < 1) frame = requestAnimationFrame(step);
    };
    setMove({ from, to: b, t: 0 });
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [pts]);
  if (!move || move.to !== pts) return { xs: pts.xs, from: null, t: 1 };
  const e = 1 - (1 - move.t) ** 3; // ease out
  const xs = pts.xs.map(
    ([x, y], i) =>
      [move.from[i][0] + (x - move.from[i][0]) * e, move.from[i][1] + (y - move.from[i][1]) * e] as XY,
  );
  return { xs, from: move.from, t: move.t };
}

export interface Probe {
  xy: XY;
  /** The network's probability of group B at this point. */
  p: number;
  /** For generated examples from the pattern: their true group (0 or 1). The learner's own points have none. */
  y?: number;
  /** In a comparison: the two models predict different groups here. */
  disagree?: boolean;
}

/** How sure the network is, in words, from its probability of the predicted group. */
export function sureness(p: number): string {
  const q = Math.max(p, 1 - p);
  return q >= 0.95 ? 'very sure' : q >= 0.8 ? 'fairly sure' : q >= 0.6 ? 'leaning that way' : 'unsure';
}
export const groupOf = (p: number): 'A' | 'B' => (p >= 0.5 ? 'B' : 'A');

export interface ChartProps {
  pts: Points;
  grid: Grid;
  /** Training points on the wrong side (indices into pts.xs). */
  wrong: number[];
  /** Test points on the wrong side. */
  testWrong: number[];
  /** Points this model classifies correctly that the previous one did not (comparison only). */
  fixed?: number[];
  tests?: Probe[];
  examples?: Probe[];
  /** When set, clicking (or Enter with the keyboard cursor) places a point of the learner's own here. */
  onPick?: (xy: XY) => void;
  /** When set (and not placing points), clicking a data point makes the network follow it. */
  onFollow?: (i: number) => void;
  /** The point the network diagram is following, ringed. */
  follow?: XY | null;
  label: string;
  /** Distinguishes the two charts of a comparison in tests. */
  which?: string;
}

function Marker({
  cx,
  cy,
  group,
  r,
  className,
}: {
  cx: number;
  cy: number;
  group: 0 | 1;
  r: number;
  className: string;
}) {
  return group === 0 ? (
    <circle className={`${className} fx-pt-a`} cx={cx} cy={cy} r={r} />
  ) : (
    <rect
      className={`${className} fx-pt-b`}
      x={cx - r * 0.92}
      y={cy - r * 0.92}
      width={r * 1.84}
      height={r * 1.84}
    />
  );
}

export function Chart({
  pts,
  grid,
  wrong,
  testWrong,
  fixed,
  tests,
  examples,
  onPick,
  onFollow,
  follow,
  label,
  which = 'main',
}: ChartProps) {
  const isTest = useMemo(() => new Set(pts.test), [pts]);
  const moved = useMoves(pts);
  const [x0, x1, y0, y1] = grid.bounds;
  const X = (x: number) => ((x - x0) / (x1 - x0)) * S;
  const Y = (y: number) => S - ((y - y0) / (y1 - y0)) * S;
  const ref = useRef<SVGSVGElement>(null);
  const theme = useThemeKey();
  const [colors, setColors] = useState<[RGB, RGB] | null>(null);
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
  const path = segs
    .map((s) => `M${X(s[0]).toFixed(1)} ${Y(s[1]).toFixed(1)}L${X(s[2]).toFixed(1)} ${Y(s[3]).toFixed(1)}`)
    .join('');
  const badTrain = new Set(wrong);
  const badTest = new Set(testWrong);
  const good = new Set(fixed ?? []);
  const [cursor, setCursor] = useState<XY | null>(null);

  const fromEvent = (e: PointerEvent<SVGSVGElement>): XY => {
    const r = e.currentTarget.getBoundingClientRect();
    const sx = ((e.clientX - r.left) / r.width) * S;
    const sy = ((e.clientY - r.top) / r.height) * S;
    return [x0 + (sx / S) * (x1 - x0), y0 + ((S - sy) / S) * (y1 - y0)];
  };
  const onDown = (e: PointerEvent<SVGSVGElement>) => {
    const xy = fromEvent(e);
    if (onPick) return onPick(xy);
    if (!onFollow) return;
    // The nearest data point within a small radius on screen.
    let best = -1;
    let bd = 14;
    pts.xs.forEach(([x, y], i) => {
      const d = Math.hypot(X(x) - X(xy[0]), Y(y) - Y(xy[1]));
      if (d < bd) {
        bd = d;
        best = i;
      }
    });
    if (best >= 0) onFollow(best);
  };
  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    if (!onPick) return;
    const step = (x1 - x0) / 20;
    const c = cursor ?? [(x0 + x1) / 2, (y0 + y1) / 2];
    const move: Record<string, XY> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, step],
      ArrowDown: [0, -step],
    };
    if (move[e.key]) {
      e.preventDefault();
      setCursor([
        Math.min(x1, Math.max(x0, c[0] + move[e.key][0])),
        Math.min(y1, Math.max(y0, c[1] + move[e.key][1])),
      ]);
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      onPick(c);
      setCursor(c);
    }
  };

  return (
    <svg
      ref={ref}
      className={`fx-chart${onPick ? ' fx-chart-pick' : ''}`}
      viewBox={`0 0 ${S} ${S}`}
      role="img"
      aria-label={label}
      data-value="fx-boundary"
      data-which={which}
      data-wrong={wrong.length}
      data-test-wrong={testWrong.length}
      tabIndex={onPick ? 0 : undefined}
      onPointerDown={onPick || onFollow ? onDown : undefined}
      onKeyDown={onPick ? onKey : undefined}
      onBlur={() => setCursor(null)}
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
      <path className="fx-line" d={path} data-value="fx-line" data-segments={segs.length} />
      {moved.from && (
        <g className="fx-trails" aria-hidden="true" style={{ opacity: 1 - moved.t }}>
          {moved.from.map(([x, y], i) => (
            <line key={i} x1={X(x)} y1={Y(y)} x2={X(moved.xs[i][0])} y2={Y(moved.xs[i][1])} />
          ))}
        </g>
      )}
      <g data-value="fx-points" data-moving={moved.from ? 'true' : undefined}>
        {moved.xs.map(([x, y], i) => {
          const cx = X(x);
          const cy = Y(y);
          const g = pts.ys[i] >= 0.5 ? 1 : 0;
          const test = isTest.has(i);
          // Wrong training points: a solid ring. Wrong held-out points (test, new examples): a dashed ring.
          const off = test ? badTest.has(i) : badTrain.has(i);
          const now = good.has(i);
          return (
            <g
              key={i}
              data-group={g ? 'b' : 'a'}
              data-split={test ? 'test' : 'train'}
              data-wrong={off ? 'true' : undefined}
              data-fixed={now ? 'true' : undefined}
            >
              {off && <circle className={test ? 'fx-miss fx-miss-held' : 'fx-miss'} cx={cx} cy={cy} r={9} />}
              {now && <circle className="fx-fixed" cx={cx} cy={cy} r={9} />}
              <Marker
                cx={cx}
                cy={cy}
                group={g}
                r={test ? 4.2 : 4.6}
                className={test ? 'fx-pt fx-pt-test' : 'fx-pt'}
              />
            </g>
          );
        })}
      </g>
      {examples && (
        <g data-value="fx-example-points">
          {examples.map((u, i) => {
            const cx = X(u.xy[0]);
            const cy = Y(u.xy[1]);
            const off = (u.p >= 0.5 ? 1 : 0) !== u.y;
            return (
              <g
                key={i}
                data-wrong={off ? 'true' : undefined}
                data-disagree={u.disagree ? 'true' : undefined}
                data-p={u.p.toFixed(6)}
              >
                {off && <circle className="fx-miss fx-miss-held" cx={cx} cy={cy} r={9} />}
                {u.disagree && <circle className="fx-disagree" cx={cx} cy={cy} r={12} />}
                <Marker cx={cx} cy={cy} group={u.y ? 1 : 0} r={5} className="fx-new" />
              </g>
            );
          })}
        </g>
      )}
      {tests && (
        <g data-value="fx-test-points">
          {tests.map((t, i) => {
            const cx = X(t.xy[0]);
            const cy = Y(t.xy[1]);
            const b = t.p >= 0.5;
            const pct = Math.round(Math.max(t.p, 1 - t.p) * 100);
            return (
              <g
                key={i}
                data-group={b ? 'b' : 'a'}
                data-p={t.p.toFixed(6)}
                data-disagree={t.disagree ? 'true' : undefined}
              >
                {t.disagree && <circle className="fx-disagree" cx={cx} cy={cy} r={14} />}
                <path
                  className={`fx-test ${b ? 'fx-test-b' : 'fx-test-a'}`}
                  d={`M${cx} ${cy - 9}L${cx + 9} ${cy}L${cx} ${cy + 9}L${cx - 9} ${cy}Z`}
                />
                <text className="fx-test-label" x={cx + 12} y={cy + 4}>
                  {groupOf(t.p)} · {pct}%
                </text>
              </g>
            );
          })}
        </g>
      )}
      {follow && (
        <circle
          className="fx-follow"
          cx={X(follow[0])}
          cy={Y(follow[1])}
          r={10}
          data-value="fx-follow"
          aria-hidden="true"
        />
      )}
      {cursor && onPick && (
        <g className="fx-cursor" aria-hidden="true">
          <circle cx={X(cursor[0])} cy={Y(cursor[1])} r={11} />
          <path
            d={`M${X(cursor[0]) - 16} ${Y(cursor[1])}H${X(cursor[0]) + 16}M${X(cursor[0])} ${Y(cursor[1]) - 16}V${Y(cursor[1]) + 16}`}
          />
        </g>
      )}
      <rect className="fx-chart-frame" x={0.5} y={0.5} width={S - 1} height={S - 1} />
    </svg>
  );
}

type Extra = 'examples' | 'tests' | 'fixed' | 'disagree' | 'follow';
export function Legend({ extras }: { extras?: Extra[] }) {
  const has = (k: Extra) => extras?.includes(k);
  return (
    <ul className="fx-legend" aria-label="Legend">
      <li>
        <svg viewBox="0 0 30 14" aria-hidden="true">
          <circle className="fx-pt fx-pt-a" cx={7} cy={7} r={4.6} />
          <rect className="fx-pt fx-pt-b" x={17.8} y={2.8} width={8.4} height={8.4} />
        </svg>
        Training points (A, B)
      </li>
      <li>
        <svg viewBox="0 0 30 14" aria-hidden="true">
          <circle className="fx-pt fx-pt-test fx-pt-a" cx={7} cy={7} r={4.2} />
          <rect className="fx-pt fx-pt-test fx-pt-b" x={18.2} y={3.2} width={7.6} height={7.6} />
        </svg>
        Test points (never trained on)
      </li>
      <li>
        <span className="fx-swatch" aria-hidden="true">
          <span className="fx-swatch-a" />
          <span className="fx-swatch-b" />
        </span>
        Predicted region (stronger = more sure)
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
        Wrong side: training point
      </li>
      <li>
        <svg viewBox="0 0 22 22" aria-hidden="true">
          <circle className="fx-miss fx-miss-held" cx={11} cy={11} r={8} />
          <circle className="fx-pt fx-pt-test fx-pt-a" cx={11} cy={11} r={4.2} />
        </svg>
        Wrong side: test point or new example
      </li>
      {has('follow') && (
        <li>
          <svg viewBox="0 0 22 22" aria-hidden="true">
            <circle className="fx-follow" cx={11} cy={11} r={8} />
          </svg>
          Followed in the network
        </li>
      )}
      {has('fixed') && (
        <li>
          <svg viewBox="0 0 22 22" aria-hidden="true">
            <circle className="fx-fixed" cx={11} cy={11} r={8} />
            <circle className="fx-pt fx-pt-a" cx={11} cy={11} r={4.6} />
          </svg>
          Now correct
        </li>
      )}
      {has('examples') && (
        <li>
          <svg viewBox="0 0 14 14" aria-hidden="true">
            <circle className="fx-new fx-pt-a" cx={7} cy={7} r={4.6} />
          </svg>
          New example (not trained on)
        </li>
      )}
      {has('tests') && (
        <li>
          <svg viewBox="0 0 22 22" aria-hidden="true">
            <path className="fx-test fx-test-b" d="M11 2L20 11L11 20L2 11Z" />
          </svg>
          Your point (prediction only)
        </li>
      )}
      {has('disagree') && (
        <li>
          <svg viewBox="0 0 22 22" aria-hidden="true">
            <circle className="fx-disagree" cx={11} cy={11} r={9} />
          </svg>
          The two models disagree
        </li>
      )}
    </ul>
  );
}
