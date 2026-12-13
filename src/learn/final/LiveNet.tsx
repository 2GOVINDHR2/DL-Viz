/**
 * The learner's network as the experiment's main visual (ADR-138). Everything drawn is the actual model:
 *   - connections: colour = the sign of the current weight, thickness = its size (relative to the largest weight);
 *   - neurons: filled by their activation for the followed point, read from the engine's own forward pass (`trace`);
 *   - the connections the last update changed most are outlined in the "update" colour, thicker for bigger changes;
 *   - in slow and step-by-step training, each epoch replays as a sweep: the forward pass layer by layer, then the
 *     update. The values shown at every moment are the real ones; the sweep only reveals them in computation order.
 *
 * Connections are painted on a canvas (thousands of lines cost little there); neurons are SVG elements, so they can be
 * focused and selected with the keyboard. A connection is selected by clicking near it, or from a neuron's equation.
 */
import {
  memo,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from 'react';
import type { LayerParams, LayerSpec, LayerUpdate, Trace } from './net';

export const NW = 720;
export const NH = 360;
const TOP = 34;
const BOTTOM = 18;

export type Sel =
  { kind: 'neuron'; col: number; j: number } | { kind: 'edge'; col: number; i: number; j: number } | null;

export interface NetGeom {
  sizes: number[];
  x: (col: number) => number;
  y: (col: number, j: number) => number;
  r: number;
}

export function geometry(hidden: LayerSpec[]): NetGeom {
  const sizes = [2, ...hidden.map((l) => l.units), 1];
  const left = 64;
  const right = NW - 64;
  const x = (c: number) => left + ((right - left) * c) / (sizes.length - 1);
  const span = NH - TOP - BOTTOM;
  const most = Math.max(...sizes);
  // Each column spreads its neurons over the height, up to a comfortable spacing; the radius suits the densest.
  const gapOf = (n: number) => Math.min(64, span / Math.max(1, n));
  const y = (c: number, j: number) => TOP + span / 2 + (j - (sizes[c] - 1) / 2) * gapOf(sizes[c]);
  const r = Math.max(3.6, Math.min(13, gapOf(most) * 0.36));
  return { sizes, x, y, r };
}

type RGB = [number, number, number];
const parse = (s: string, fb: RGB): RGB => {
  const m = /#([0-9a-f]{6})/i.exec(s);
  if (!m) return fb;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const css = ([r, g, b]: RGB, a: number) => `rgba(${r},${g},${b},${a.toFixed(3)})`;

function useColors(ref: React.RefObject<HTMLElement | null>) {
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
  const [c, setC] = useState({
    pos: [109, 63, 209] as RGB,
    neg: [15, 139, 141] as RGB,
    upd: [214, 51, 108] as RGB,
    sel: [26, 86, 196] as RGB,
  });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const s = getComputedStyle(el);
    setC({
      pos: parse(s.getPropertyValue('--fx-pos'), [109, 63, 209]),
      neg: parse(s.getPropertyValue('--fx-neg'), [15, 139, 141]),
      upd: parse(s.getPropertyValue('--fx-upd'), [214, 51, 108]),
      sel: parse(s.getPropertyValue('--lv-focus'), [26, 86, 196]),
    });
  }, [k, ref]);
  return c;
}

const reduced = () =>
  typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

/** How many of the most-changed connections the update highlight shows: about one in seven, at least 3 and at most
 * 24 — enough to see where the update acted, few enough to read. */
export const highlightCount = (edges: number): number => Math.max(3, Math.min(24, Math.round(edges / 7)));

/** The connections the last update changed most, largest change first. */
export function mostChanged(
  update: LayerUpdate[] | null,
): { col: number; i: number; j: number; d: number }[] {
  if (!update) return [];
  const all: { col: number; i: number; j: number; d: number }[] = [];
  update.forEach((u, l) =>
    u.dW.forEach((row, i) => row.forEach((d, j) => all.push({ col: l + 1, i, j, d }))),
  );
  return all.sort((a, b) => Math.abs(b.d) - Math.abs(a.d)).slice(0, highlightCount(all.length));
}

export interface LiveNetProps {
  hidden: LayerSpec[];
  params: LayerParams[];
  trace: Trace;
  update: LayerUpdate[] | null;
  sel: Sel;
  onSelect: (s: Sel) => void;
  /** Increments once per epoch to replay that epoch as a sweep (slow / step-by-step training). */
  pulse: number;
  /** Milliseconds a sweep takes. */
  sweepMs: number;
  label: string;
  /**
   * In the execution trace: the last column whose values the followed example has reached at this instruction. Later
   * columns are drawn dimmed — their values for this example have not been computed yet.
   */
  reached?: number;
  /** In the execution trace: the column the current instruction works on, and whether it reads that column's weights. */
  mark?: { col: number; edges: boolean } | null;
  /** The column of the layer being edited in the architecture strip, highlighted. */
  focusCol?: number | null;
}

export const LiveNet = memo(function LiveNet({
  hidden,
  params,
  trace,
  update,
  sel,
  onSelect,
  pulse,
  sweepMs,
  label,
  reached,
  mark,
  focusCol,
}: LiveNetProps) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const colors = useColors(wrap);
  const g = geometry(hidden);
  const [focus, setFocus] = useState<{ col: number; j: number }>({ col: 0, j: 0 });
  const [sweep, setSweep] = useState<number | null>(null); // 0..1 progress of the current sweep
  const [size, setSize] = useState({ w: 0, h: 0 });

  useEffect(() => {
    const el = wrap.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    setSize({ w: el.clientWidth, h: el.clientHeight });
    return () => ro.disconnect();
  }, []);

  // A sweep per pulse: forward through the columns, then the update.
  useEffect(() => {
    if (pulse === 0 || reduced()) return;
    let raf = 0;
    const t0 = performance.now();
    const step = () => {
      const t = (performance.now() - t0) / sweepMs;
      if (t >= 1) {
        setSweep(null);
        return;
      }
      setSweep(t);
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [pulse, sweepMs]);

  const cols = g.sizes.length;
  // During a sweep, the first 70 % reveals the forward pass column by column; the rest shows the update.
  const fwdCol = sweep !== null ? Math.floor((sweep / 0.7) * cols) : reached !== undefined ? reached : cols;
  const showUpdate = sweep === null || sweep >= 0.7;

  useLayoutEffect(() => {
    const cv = canvas.current;
    if (!cv || size.w === 0) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(size.w * dpr);
    cv.height = Math.round(size.h * dpr);
    const ctx = cv.getContext('2d');
    if (!ctx) return;
    // The SVG uses viewBox 0 0 NW NH with the default "xMidYMid meet": match it.
    const k = Math.min(size.w / NW, size.h / NH);
    const ox = (size.w - NW * k) / 2;
    const oy = (size.h - NH * k) / 2;
    ctx.setTransform(dpr * k, 0, 0, dpr * k, dpr * ox, dpr * oy);
    ctx.clearRect(0, 0, NW, NH);
    let wmax = 1e-9;
    for (const l of params) for (const row of l.W) for (const w of row) wmax = Math.max(wmax, Math.abs(w));
    const edges = params.reduce((n, l) => n + l.W.length * (l.W[0]?.length ?? 0), 0);
    // Every connection stays visible (ADR-141): a floor on opacity and width, so a weak weight is thin and lighter but
    // never vanishes; the floor is a little lower for very dense networks, where many lines overlap.
    const floor = edges > 600 ? 0.35 : edges > 150 ? 0.5 : 0.65;
    ctx.lineCap = 'round';
    params.forEach((l, li) => {
      const c = li + 1;
      const lit = sweep !== null && c <= fwdCol;
      l.W.forEach((row, i) =>
        row.forEach((w, j) => {
          const m = Math.abs(w) / wmax;
          const alpha = floor + (1 - floor) * Math.sqrt(m);
          ctx.strokeStyle = css(w >= 0 ? colors.pos : colors.neg, lit ? Math.min(1, alpha + 0.2) : alpha);
          ctx.lineWidth = 1 + 3.4 * m;
          ctx.beginPath();
          ctx.moveTo(g.x(c - 1), g.y(c - 1, i));
          ctx.lineTo(g.x(c), g.y(c, j));
          ctx.stroke();
        }),
      );
    });
    if (showUpdate) {
      const top = mostChanged(update);
      const dmax = Math.abs(top[0]?.d ?? 0) || 1;
      for (const e of top) {
        ctx.strokeStyle = css(colors.upd, 0.65 + 0.35 * (Math.abs(e.d) / dmax));
        ctx.lineWidth = 1.6 + 2.4 * (Math.abs(e.d) / dmax);
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(g.x(e.col - 1), g.y(e.col - 1, e.i));
        ctx.lineTo(g.x(e.col), g.y(e.col, e.j));
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    if (sel?.kind === 'edge') {
      ctx.strokeStyle = css(colors.sel, 1);
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(g.x(sel.col - 1), g.y(sel.col - 1, sel.i));
      ctx.lineTo(g.x(sel.col), g.y(sel.col, sel.j));
      ctx.stroke();
    }
    if (mark && mark.edges && mark.col > 0) {
      // The weights the current trace instruction reads or changes.
      ctx.strokeStyle = css(colors.sel, 0.55);
      ctx.lineWidth = 1.6;
      for (let i = 0; i < g.sizes[mark.col - 1]; i++)
        for (let j = 0; j < g.sizes[mark.col]; j++) {
          ctx.beginPath();
          ctx.moveTo(g.x(mark.col - 1), g.y(mark.col - 1, i));
          ctx.lineTo(g.x(mark.col), g.y(mark.col, j));
          ctx.stroke();
        }
    }
    if (sel?.kind === 'neuron' && sel.col > 0) {
      // The selected neuron's incoming connections, so its equation can be matched to them.
      ctx.strokeStyle = css(colors.sel, 0.75);
      ctx.lineWidth = 2;
      for (let i = 0; i < g.sizes[sel.col - 1]; i++) {
        ctx.beginPath();
        ctx.moveTo(g.x(sel.col - 1), g.y(sel.col - 1, i));
        ctx.lineTo(g.x(sel.col), g.y(sel.col, sel.j));
        ctx.stroke();
      }
    }
  }, [params, update, sel, size, colors, g, fwdCol, showUpdate, sweep, mark]);

  // Activations for colouring: inputs are the point's coordinates, then each layer's a.
  const acts = [trace.input as number[], ...trace.layers.map((l) => l.a)];
  const actKind = (c: number) => (c === 0 ? 'input' : c === cols - 1 ? 'sigmoid' : hidden[c - 1].act);
  const fill = (c: number, j: number): { cls: string; o: number } => {
    const a = acts[c][j];
    const kind = actKind(c);
    if (kind === 'input') return { cls: a >= 0 ? 'fx-n-pos' : 'fx-n-neg', o: Math.min(1, Math.abs(a) / 2) };
    if (kind === 'relu') {
      const m = Math.max(1e-9, ...acts[c]);
      return { cls: 'fx-n-pos', o: a / m };
    }
    if (kind === 'tanh') return { cls: a >= 0 ? 'fx-n-pos' : 'fx-n-neg', o: Math.abs(a) };
    return { cls: 'fx-n-pos', o: a };
  };

  const nearestEdge = (vx: number, vy: number): Sel => {
    let best: Sel = null;
    let bd = 6;
    for (let c = 1; c < cols; c++) {
      const xa = g.x(c - 1);
      const xb = g.x(c);
      if (vx < xa || vx > xb) continue;
      for (let i = 0; i < g.sizes[c - 1]; i++)
        for (let j = 0; j < g.sizes[c]; j++) {
          const ya = g.y(c - 1, i);
          const yb = g.y(c, j);
          const t = (vx - xa) / (xb - xa);
          const yy = ya + t * (yb - ya);
          // Perpendicular distance from the point to the line.
          const d = Math.abs(vy - yy) / Math.sqrt(1 + ((yb - ya) / (xb - xa)) ** 2);
          if (d < bd) {
            bd = d;
            best = { kind: 'edge', col: c, i, j };
          }
        }
    }
    return best;
  };

  const onPointer = (e: PointerEvent<SVGSVGElement>) => {
    if ((e.target as Element).closest('[data-neuron]')) return;
    const svg = e.currentTarget;
    const pt = svg.createSVGPoint?.();
    if (!pt) return;
    pt.x = e.clientX;
    pt.y = e.clientY;
    const ctm = svg.getScreenCTM();
    if (!ctm) return;
    const v = pt.matrixTransform(ctm.inverse());
    onSelect(nearestEdge(v.x, v.y));
  };

  const onKey = (e: KeyboardEvent<SVGGElement>, c: number, j: number) => {
    const go = (nc: number, nj: number) => {
      e.preventDefault();
      const cc = Math.max(0, Math.min(cols - 1, nc));
      const jj = Math.max(0, Math.min(g.sizes[cc] - 1, nj));
      setFocus({ col: cc, j: jj });
      wrap.current?.querySelector<SVGGElement>(`[data-neuron="${cc}-${jj}"]`)?.focus();
    };
    if (e.key === 'ArrowDown') go(c, j + 1);
    else if (e.key === 'ArrowUp') go(c, j - 1);
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      const nc = c + (e.key === 'ArrowRight' ? 1 : -1);
      if (nc < 0 || nc >= cols) return;
      go(nc, Math.round(((j + 0.5) / g.sizes[c]) * g.sizes[nc] - 0.5));
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      onSelect({ kind: 'neuron', col: c, j });
    } else if (e.key === 'Escape') onSelect(null);
  };

  const name = (c: number, j: number) =>
    c === 0 ? `Input x${j + 1}` : c === cols - 1 ? 'Output neuron' : `Layer ${c} neuron ${j + 1}`;

  return (
    <div className="fx-livenet" ref={wrap} data-value="fx-net" data-sizes={g.sizes.join('-')}>
      <canvas ref={canvas} className="fx-livenet-edges" aria-hidden="true" />
      <svg
        className="fx-livenet-svg"
        viewBox={`0 0 ${NW} ${NH}`}
        role="group"
        aria-label={label}
        onPointerDown={onPointer}
        data-sweep={sweep === null ? undefined : 'on'}
        data-mark={mark ? mark.col : undefined}
        data-reached={reached}
      >
        {focusCol != null && focusCol > 0 && focusCol < cols && (
          <rect
            className="fx-col-sel"
            data-value="fx-col-sel"
            data-col={focusCol}
            x={g.x(focusCol) - g.r - 12}
            y={2}
            width={2 * g.r + 24}
            height={NH - 4}
            rx={10}
          />
        )}
        {g.sizes.map((_, c) => (
          <text
            key={`h${c}`}
            className={`fx-livenet-head${c === focusCol ? ' fx-livenet-head-sel' : ''}`}
            x={g.x(c)}
            y={16}
            textAnchor="middle"
          >
            {c === 0 ? 'inputs' : c === cols - 1 ? 'output' : `layer ${c}`}
          </text>
        ))}
        {g.sizes.map((n, c) =>
          Array.from({ length: n }, (_, j) => {
            const f = fill(c, j);
            const selected = sel?.kind === 'neuron' && sel.col === c && sel.j === j;
            const ends =
              sel?.kind === 'edge' && ((sel.col === c && sel.j === j) || (sel.col - 1 === c && sel.i === j));
            const lit = c <= fwdCol;
            const marked = mark?.col === c;
            return (
              <g
                key={`${c}-${j}`}
                data-neuron={`${c}-${j}`}
                data-a={acts[c][j].toFixed(6)}
                role="button"
                tabIndex={focus.col === c && focus.j === j ? 0 : -1}
                aria-label={`${name(c, j)}: activation ${acts[c][j].toFixed(3)}. Press Enter to see its calculation.`}
                aria-pressed={selected}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  setFocus({ col: c, j });
                  onSelect(selected ? null : { kind: 'neuron', col: c, j });
                }}
                onKeyDown={(e) => onKey(e, c, j)}
                className={`fx-node${selected ? ' fx-node-sel' : ''}${ends ? ' fx-node-end' : ''}${lit ? '' : ' fx-node-dim'}${marked ? ' fx-node-mark' : ''}`}
              >
                <circle className="fx-node-hit" cx={g.x(c)} cy={g.y(c, j)} r={Math.max(g.r + 4, 8)} />
                <circle className="fx-node-bg" cx={g.x(c)} cy={g.y(c, j)} r={g.r} />
                <circle
                  className={`fx-node-fill ${f.cls}`}
                  cx={g.x(c)}
                  cy={g.y(c, j)}
                  r={g.r}
                  style={{ fillOpacity: Math.max(0, Math.min(1, f.o)) }}
                />
                <circle className="fx-node-ring" cx={g.x(c)} cy={g.y(c, j)} r={g.r} />
              </g>
            );
          }),
        )}
        {[0, 1].map((j) => (
          <text
            key={`x${j}`}
            className="fx-livenet-lab"
            x={g.x(0) - g.r - 8}
            y={g.y(0, j) + 4}
            textAnchor="end"
          >
            x{j === 0 ? '₁' : '₂'}
          </text>
        ))}
        <text className="fx-livenet-lab" x={g.x(cols - 1) + g.r + 8} y={g.y(cols - 1, 0) + 4}>
          ŷ
        </text>
      </svg>
    </div>
  );
});
