/**
 * Page 2.2's visual components (ADR-118), in Page 2.1's visual language (lettered input tiles, circled neurons,
 * arrows, values written where they are). They draw what they are given; they compute nothing except geometry.
 *
 * - `LayeredNet`: a small feed-forward network drawn layer by layer (2–1, 2–2–1, 2–4–1, 2–2–2–1), with optional
 *   values on neurons and connections, values travelling along one layer's connections, marks for guided inspection,
 *   and neurons or a whole layer marked as added.
 * - `XorPlot`: the four XOR points on the input plane, with an optional straight line that can be dragged (by either
 *   handle, or by the line itself) and moved with the arrow keys, the two sides of that line shaded, or a network's
 *   decision regions shaded from a grid of its scores.
 */
import { useRef, useState, type ReactNode } from 'react';
import { useReducedMotion } from '../page21/viz';
import { XOR, type Bit } from './data';
import type { LineResult, Pt } from './compute';

/* ------------------------------------------------------------------ the layered network */

export interface NetLayer {
  name: string;
  ids: string[];
  /** Drawn as added (Passages 5 and 6). */
  added?: boolean;
}

const pressable = (label: string, pressed: boolean, act: () => void) => ({
  role: 'button',
  tabIndex: 0,
  'aria-pressed': pressed,
  'aria-label': label,
  onClick: act,
  onKeyDown: (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      act();
    }
  },
});

export function LayeredNet({
  layers,
  values = {},
  selected = null,
  onSelect,
  selectable = () => false,
  marks = {},
  edgeLabel,
  edgeActive,
  flow = null,
  flowLabel,
  flowMs = 1200,
  highlightLayer = null,
  addedIds = [],
  dimOthers = false,
  label,
  output,
  height = 300,
  onSelectEdge,
  selectedEdge = null,
  edgeName,
  highlight,
  backward = [],
  notes = {},
  boxIds = [],
  maxGap = 78,
  soft = [],
  focus = [],
  edgeWeight,
  weightScale = 1,
  labelSpread = false,
  flowReverse = false,
  flowOnly,
  nodeFill = {},
}: {
  layers: NetLayer[];
  /** Text written by a neuron (its output, a score). */
  values?: Record<string, string | undefined>;
  selected?: string | null;
  onSelect?: (id: string) => void;
  selectable?: (id: string) => boolean;
  marks?: Record<string, 'next' | 'done' | undefined>;
  edgeLabel?: (from: string, to: string) => string | null;
  edgeActive?: (from: string, to: string) => boolean;
  /** Values in flight along the connections leaving this layer (index). */
  flow?: number | null;
  flowLabel?: (from: string) => string | undefined;
  flowMs?: number;
  highlightLayer?: number | null;
  /** Neurons drawn as newly added. */
  addedIds?: string[];
  /** Fade connections that do not lead into the selected neuron. */
  dimOthers?: boolean;
  label: string;
  /** A word written after the output neuron's arrow (e.g. "output"). */
  output?: string;
  height?: number;
  /** Connections can be selected (Learning Stage 2): each gets a press target. */
  onSelectEdge?: (from: string, to: string) => void;
  /** The selected connection, as "from-to". */
  selectedEdge?: string | null;
  /** Accessible name of a selectable connection. */
  edgeName?: (from: string, to: string) => string;
  /** Nodes and connections ("from-to") to highlight; everything else fades. */
  highlight?: string[];
  /** Connections drawn as carrying information backwards (dashed, reversed arrow). */
  backward?: string[];
  /** A short text under a node (e.g. a gradient). */
  notes?: Record<string, string | undefined>;
  /** Non-input nodes drawn as boxes (e.g. the loss). */
  boxIds?: string[];
  /** Largest vertical distance between neurons of a layer. */
  maxGap?: number;
  /** With `highlight`: nodes and connections shown half-lit (a path already followed, kept in view). */
  soft?: string[];
  /** Nodes and connections singled out within the highlight (e.g. one chain-rule term's step). */
  focus?: string[];
  /**
   * Signed weights (Learning Stage 3, ADR-130): each connection is drawn by its weight. The sign is shown by colour
   * and by line pattern (positive solid, negative dashed, near zero dotted), the magnitude by thickness.
   */
  edgeWeight?: (from: string, to: string) => number | null;
  /** The magnitude drawn at full thickness. */
  weightScale?: number;
  /** Place the labels of crossing connections apart (near their sources, above or below the line). */
  labelSpread?: boolean;
  /** The values in flight travel backwards (gradients, from the loss towards the inputs). */
  flowReverse?: boolean;
  /** Only these connections ("from-to") carry packets when `flow` is set (all of the layer's, when not given). */
  flowOnly?: string[];
  /** A neuron's fill from 0 to 1 (e.g. its sigmoid activation). */
  nodeFill?: Record<string, number | undefined>;
}) {
  const reduced = useReducedMotion();
  // The drawing is as wide as its layers need, so a two-layer network is not stretched (and its text not shrunk).
  const W = 140 + 210 * (layers.length - 1) + (output ? 110 : 0);
  const H = height;
  const R = 24;
  const x0 = 70;
  const x1 = W - (output ? 180 : 70);
  const lx = (l: number) => x0 + ((x1 - x0) * l) / Math.max(1, layers.length - 1);
  const pos: Record<string, { x: number; y: number; layer: number }> = {};
  layers.forEach((L, l) => {
    const gap = Math.min(maxGap, (H - 80) / Math.max(1, L.ids.length - 1));
    L.ids.forEach((id, k) => {
      pos[id] = { x: lx(l), y: (H - 30) / 2 + (k - (L.ids.length - 1) / 2) * gap, layer: l };
    });
  });
  const boxes = new Set(boxIds);
  const isInput = (id: string) => pos[id].layer === 0 || boxes.has(id);
  const lit = highlight ? new Set(highlight) : null;
  const half = new Set(soft);
  const foc = new Set(focus);
  const back = new Set(backward);
  const radius = (id: string) => (isInput(id) ? 26 : R);
  const end = (a: { x: number; y: number }, b: { x: number; y: number }, r: number) => {
    const d = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    return { x: a.x + ((b.x - a.x) / d) * r, y: a.y + ((b.y - a.y) / d) * r };
  };
  const edges: { from: string; to: string; l: number }[] = [];
  layers.forEach((L, l) => {
    if (l === layers.length - 1) return;
    for (const f of L.ids) for (const t of layers[l + 1].ids) edges.push({ from: f, to: t, l });
  });
  const added = new Set(addedIds);
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="p22-net"
      role="group"
      aria-label={label}
      data-figure="layered-net"
      data-layers={layers.map((L) => L.ids.length).join('-')}
    >
      <defs>
        <marker
          id="p22-arrow"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerUnits="userSpaceOnUse"
          markerWidth="10"
          markerHeight="10"
          orient="auto-start-reverse"
        >
          <path d="M0 0 L10 5 L0 10 z" className="p21-arrowhead" />
        </marker>
      </defs>
      {layers.map((L, l) => (
        <g
          key={L.name}
          className={`p22-band${highlightLayer === l ? ' p22-band-on' : ''}${L.added ? ' p22-band-added' : ''}`}
          data-layer-index={l}
        >
          <rect x={lx(l) - 46} y={6} width={92} height={H - 12} rx={14} />
          <text x={lx(l)} y={H - 14} textAnchor="middle" className="p22-band-name">
            {L.name}
          </text>
        </g>
      ))}
      {edges.map(({ from, to, l }) => {
        const a = end(pos[from], pos[to], radius(from) + 2);
        const b = end(pos[to], pos[from], radius(to) + 6);
        const key = `${from}-${to}`;
        const on =
          !!edgeActive?.(from, to) ||
          (selected !== null && selected === to) ||
          selectedEdge === key ||
          !!lit?.has(key) ||
          (lit !== null && half.has(key));
        const dim =
          (dimOthers && selected !== null && selected !== to && selected !== from) ||
          (lit !== null && !lit.has(key) && !half.has(key));
        const isBack = back.has(key);
        const text = edgeLabel?.(from, to) ?? null;
        // Labels sit near the start of a connection, where connections from the same neuron are still apart.
        const crossing = labelSpread && Math.abs(pos[from].y - pos[to].y) > 1;
        const at = crossing ? 0.2 : l === 0 ? 0.3 : 0.42;
        // A crossing connection's label sits nearer its source than a straight one's, so the two never meet.
        const ly = -7;
        const w = edgeWeight?.(from, to);
        const signed = w !== undefined && w !== null;
        const sign = signed ? (Math.abs(w) < 0.005 ? 'zero' : w > 0 ? 'pos' : 'neg') : null;
        const width = signed
          ? 1.4 + 4.2 * Math.min(1, Math.log1p(Math.abs(w)) / Math.log1p(Math.max(weightScale, 1e-9)))
          : undefined;
        const fl = flow === l ? flowLabel?.(from) : undefined;
        return (
          <g
            key={key}
            className={`${dim ? 'p21-dim' : ''}${added.has(from) || added.has(to) ? ' p22-edge-added' : ''}${lit && !lit.has(key) && half.has(key) ? ' p22-soft' : ''}`}
            data-lit={lit ? (lit.has(key) ? 'true' : half.has(key) ? 'soft' : 'false') : undefined}
            data-focus={foc.has(key) || undefined}
          >
            <line
              x1={a.x}
              y1={a.y}
              x2={b.x}
              y2={b.y}
              className={`p21-edge${on && !signed ? ' p21-edge-active' : ''}${signed ? ` p22-w p22-w-${sign}${on ? ' p22-w-on' : ''}` : ''}${selectedEdge === key ? ' p22-edge-selected' : ''}${foc.has(key) ? ' p22-edge-focus' : ''}${isBack ? ' p22-edge-back' : ''}`}
              style={signed ? { strokeWidth: width } : undefined}
              data-sign={sign ?? undefined}
              markerEnd={isBack ? undefined : 'url(#p22-arrow)'}
              markerStart={isBack ? 'url(#p22-arrow)' : undefined}
              data-edge={key}
              data-back={isBack || undefined}
            />
            {onSelectEdge && (
              // A rotated rectangle rather than a thick line: it has an area, so it can be found and pressed.
              <rect
                x={a.x}
                y={a.y - 8}
                width={Math.hypot(b.x - a.x, b.y - a.y)}
                height={16}
                transform={`rotate(${(Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI} ${a.x} ${a.y})`}
                className="p22-edge-hit"
                data-control={`edge:${key}`}
                {...pressable(
                  edgeName?.(from, to) ?? `Connection ${from} to ${to}`,
                  selectedEdge === key,
                  () => onSelectEdge(from, to),
                )}
              />
            )}
            {text !== null && (
              <text
                x={a.x + (b.x - a.x) * at}
                y={a.y + (b.y - a.y) * at + ly}
                textAnchor="middle"
                className="p21-edge-label"
                data-value={`edge-label-${from}-${to}`}
              >
                {text}
              </text>
            )}
            {flow === l && (!flowOnly || flowOnly.includes(key)) && (
              <Packet
                a={flowReverse ? b : a}
                b={flowReverse ? a : b}
                reduced={reduced}
                ms={flowMs}
                label={fl}
                big={!!fl && fl.length > 2}
                grad={flowReverse}
              />
            )}
          </g>
        );
      })}
      {output &&
        layers[layers.length - 1].ids.map((id) => {
          const a = end(pos[id], { x: W, y: pos[id].y }, R + 2);
          return (
            <g key={`out-${id}`}>
              <line
                x1={a.x}
                y1={a.y}
                x2={W - 70}
                y2={pos[id].y}
                className="p21-edge"
                markerEnd="url(#p22-arrow)"
              />
              <text x={W - 64} y={pos[id].y + 5} className="p21-in-name">
                {output}
              </text>
            </g>
          );
        })}
      {Object.entries(pos).map(([id, p]) => {
        const can = !!onSelect && selectable(id);
        const sel = selected === id;
        const mark = marks[id];
        return (
          <g
            key={id}
            className={`p22-node${added.has(id) ? ' p22-added' : ''}${mark ? ` p22-node-${mark}` : ''}${lit && !lit.has(id) ? (half.has(id) ? ' p22-soft' : ' p21-dim') : ''}${lit?.has(id) ? ' p22-node-lit' : ''}`}
            data-neuron={id}
            data-lit={lit ? (lit.has(id) ? 'true' : half.has(id) ? 'soft' : 'false') : undefined}
            data-focus={foc.has(id) || undefined}
            data-mark={mark}
            {...(can
              ? pressable(
                  `${isInput(id) ? 'Input' : 'Neuron'} ${id}${values[id] ? `, ${values[id]}` : ''}`,
                  sel,
                  () => onSelect!(id),
                )
              : {})}
          >
            {foc.has(id) && (
              <circle cx={p.x} cy={p.y} r={R + 7} className="p22-focus-ring" aria-hidden="true" />
            )}
            {mark === 'next' && (
              <circle cx={p.x} cy={p.y} r={R + 8} className="p21-next-ring" aria-hidden="true" />
            )}
            {isInput(id) ? (
              <rect
                x={p.x - 26}
                y={p.y - 22}
                width={52}
                height={44}
                rx={8}
                className={`p21-in-box${sel || lit?.has(id) ? ' p21-selected' : ''}`}
              />
            ) : (
              <circle
                cx={p.x}
                cy={p.y}
                r={R}
                className={`p21-neuron${sel || lit?.has(id) ? ' p21-selected' : ''}${highlightLayer === p.layer ? ' p21-stage-on' : ''}${nodeFill[id] !== undefined ? ' p22-node-fill' : ''}`}
                style={
                  nodeFill[id] !== undefined
                    ? {
                        fill: `color-mix(in srgb, var(--lv-input) ${Math.round(8 + 40 * Math.min(1, Math.max(0, nodeFill[id]!)))}%, var(--lv-surface))`,
                      }
                    : undefined
                }
                data-fill={nodeFill[id] !== undefined ? nodeFill[id]!.toFixed(3) : undefined}
              />
            )}
            <text
              x={p.x}
              y={p.y + (isInput(id) && values[id] ? -3 : 5)}
              textAnchor="middle"
              className="p21-neuron-id"
            >
              {id}
            </text>
            {values[id] !== undefined &&
              (isInput(id) ? (
                <text
                  x={p.x}
                  y={p.y + 15}
                  textAnchor="middle"
                  className="p22-in-value"
                  data-value={`node-${id}`}
                >
                  {values[id]}
                </text>
              ) : (
                <text
                  x={p.x}
                  y={p.y - R - 7}
                  textAnchor="middle"
                  className="p21-node-value"
                  data-value={`node-${id}`}
                >
                  {values[id]}
                </text>
              ))}
            {notes[id] !== undefined && (
              <text
                x={p.x}
                y={p.y + R + 18}
                textAnchor="middle"
                className="p22-node-note"
                data-value={`note-${id}`}
              >
                {notes[id]}
              </text>
            )}
            {mark && (
              <text
                x={p.x}
                y={p.y + R + 16}
                textAnchor="middle"
                className={`p21-mark-text p21-mark-${mark}`}
                aria-hidden="true"
              >
                {mark === 'done' ? '✓ inspected' : 'inspect next'}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

/** A value travelling along one connection, from its source to its destination. */
function Packet({
  a,
  b,
  reduced,
  ms,
  label,
  big,
  grad = false,
}: {
  a: { x: number; y: number };
  b: { x: number; y: number };
  reduced: boolean;
  ms: number;
  label?: string;
  big?: boolean;
  /** A gradient travelling backwards (drawn in the gradient colour). */
  grad?: boolean;
}) {
  const style = (dy = 0) =>
    ({
      '--x1': `${a.x}px`,
      '--y1': `${a.y + dy}px`,
      '--x2': `${b.x}px`,
      '--y2': `${b.y + dy}px`,
      animationDuration: `${ms}ms`,
      transform: reduced ? `translate(${b.x}px, ${b.y + dy}px)` : undefined,
    }) as React.CSSProperties;
  return (
    <g aria-hidden="true" data-packet>
      <circle
        r={label ? (big ? 21 : 11) : 7}
        className={`p21-packet${grad ? ' p22-packet-grad' : ''}${reduced ? '' : ' p21-packet-move'}`}
        style={style()}
      />
      {label && (
        <text
          className={`p21-packet-text${reduced ? '' : ' p21-packet-move'}`}
          style={style(4)}
          textAnchor="middle"
        >
          {label}
        </text>
      )}
    </g>
  );
}

/* ------------------------------------------------------------------ the XOR plane */

const LO = -0.5;
const HI = 1.5;
const S = 400;
const M = 48;
const px = (v: number) => M + ((v - LO) / (HI - LO)) * (S - 2 * M);
const py = (v: number) => S - M - ((v - LO) / (HI - LO)) * (S - 2 * M);
const clamp = (v: number) => Math.min(HI, Math.max(LO, v));

/** The part of the plotting square on the given side of the line through p and q (Sutherland–Hodgman, one edge). */
function halfPlane(p: Pt, q: Pt, sign: 1 | -1): Pt[] {
  const box: Pt[] = [
    { x: LO, y: LO },
    { x: HI, y: LO },
    { x: HI, y: HI },
    { x: LO, y: HI },
  ];
  const f = (s: Pt) => sign * ((q.x - p.x) * (s.y - p.y) - (q.y - p.y) * (s.x - p.x));
  const out: Pt[] = [];
  box.forEach((cur, i) => {
    const prev = box[(i + 3) % 4];
    const fc = f(cur);
    const fp = f(prev);
    if (fc >= 0) {
      if (fp < 0) out.push(cut(prev, cur, fp, fc));
      out.push(cur);
    } else if (fp >= 0) out.push(cut(prev, cur, fp, fc));
  });
  return out;
}
const cut = (a: Pt, b: Pt, fa: number, fb: number): Pt => {
  const t = fa / (fa - fb);
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
};
/** Where the infinite line through p and q crosses the plotting square. */
function clipLine(p: Pt, q: Pt): [Pt, Pt] | null {
  const pts: Pt[] = [];
  const dx = q.x - p.x;
  const dy = q.y - p.y;
  for (const xe of [LO, HI])
    if (dx !== 0) {
      const y = p.y + ((xe - p.x) * dy) / dx;
      if (y >= LO - 1e-9 && y <= HI + 1e-9) pts.push({ x: xe, y });
    }
  for (const ye of [LO, HI])
    if (dy !== 0) {
      const x = p.x + ((ye - p.y) * dx) / dy;
      if (x >= LO - 1e-9 && x <= HI + 1e-9) pts.push({ x, y: ye });
    }
  if (pts.length < 2) return null;
  let best: [Pt, Pt] = [pts[0], pts[1]];
  let d = -1;
  for (const a of pts)
    for (const b of pts) {
      const e = Math.hypot(a.x - b.x, a.y - b.y);
      if (e > d) {
        d = e;
        best = [a, b];
      }
    }
  return best;
}
const poly = (ps: Pt[]) => ps.map((s) => `${px(s.x)},${py(s.y)}`).join(' ');

export interface PlotLine {
  p: Pt;
  q: Pt;
  onChange: (p: Pt, q: Pt) => void;
  result: LineResult;
}

export function XorPlot({
  line,
  grid,
  predicted,
  label,
  caption,
}: {
  /** A straight line the learner can move. */
  line?: PlotLine;
  /** A network's scores on a grid (rows top to bottom), shaded by predicted class. */
  grid?: { scores: number[][]; threshold: number };
  /** The predicted class of each XOR point (for ✓/✕ when a grid is shown). */
  predicted?: Bit[];
  label: string;
  caption?: ReactNode;
}) {
  const svg = useRef<SVGSVGElement | null>(null);
  const drag = useRef<{ what: 'p' | 'q' | 'line'; start: Pt; p: Pt; q: Pt } | null>(null);
  const [focus, setFocus] = useState<'p' | 'q' | null>(null);
  const toData = (e: React.PointerEvent): Pt => {
    const m = svg.current!.getScreenCTM()!.inverse();
    const s = new DOMPoint(e.clientX, e.clientY).matrixTransform(m);
    return {
      x: LO + ((s.x - M) / (S - 2 * M)) * (HI - LO),
      y: LO + ((S - M - s.y) / (S - 2 * M)) * (HI - LO),
    };
  };
  const down = (what: 'p' | 'q' | 'line') => (e: React.PointerEvent) => {
    if (!line) return;
    e.preventDefault();
    (e.target as Element).setPointerCapture?.(e.pointerId);
    drag.current = { what, start: toData(e), p: line.p, q: line.q };
  };
  const move = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d || !line) return;
    const at = toData(e);
    if (d.what === 'line') {
      // Move both ends by the same amount, without letting either leave the square.
      let dx = at.x - d.start.x;
      let dy = at.y - d.start.y;
      dx = Math.min(HI - Math.max(d.p.x, d.q.x), Math.max(LO - Math.min(d.p.x, d.q.x), dx));
      dy = Math.min(HI - Math.max(d.p.y, d.q.y), Math.max(LO - Math.min(d.p.y, d.q.y), dy));
      line.onChange({ x: d.p.x + dx, y: d.p.y + dy }, { x: d.q.x + dx, y: d.q.y + dy });
    } else {
      const s = { x: clamp(at.x), y: clamp(at.y) };
      const other = d.what === 'p' ? line.q : line.p;
      if (Math.hypot(s.x - other.x, s.y - other.y) < 0.05) return; // the two ends must stay apart
      if (d.what === 'p') line.onChange(s, line.q);
      else line.onChange(line.p, s);
    }
  };
  const up = () => (drag.current = null);
  const key = (what: 'p' | 'q') => (e: React.KeyboardEvent) => {
    if (!line) return;
    const step = e.shiftKey ? 0.2 : 0.05;
    const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[
      e.key
    ];
    if (!d) return;
    e.preventDefault();
    const cur = what === 'p' ? line.p : line.q;
    const other = what === 'p' ? line.q : line.p;
    const s = { x: clamp(+(cur.x + d[0]).toFixed(4)), y: clamp(+(cur.y + d[1]).toFixed(4)) };
    if (Math.hypot(s.x - other.x, s.y - other.y) < 0.05) return;
    if (what === 'p') line.onChange(s, line.q);
    else line.onChange(line.p, s);
  };
  const seg = line ? clipLine(line.p, line.q) : null;
  const ticks = [-0.5, 0, 0.5, 1, 1.5];
  const cell = grid ? (S - 2 * M) / grid.scores.length : 0;
  const coord = (v: number) => v.toFixed(2).replace('-', '−');
  return (
    <figure className="p22-plot" style={{ margin: 0 }}>
      <svg
        ref={svg}
        viewBox={`0 0 ${S} ${S}`}
        role="group"
        aria-label={label}
        data-figure="xor-plot"
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={up}
      >
        <rect x={M} y={M} width={S - 2 * M} height={S - 2 * M} className="p22-plot-bg" />
        {grid &&
          grid.scores.map((row, r) =>
            row.map((s, c) => (
              <rect
                key={`${r}-${c}`}
                x={M + c * cell}
                y={M + r * cell}
                width={cell + 0.5}
                height={cell + 0.5}
                className={s >= grid.threshold ? 'p22-region-1' : 'p22-region-0'}
              />
            )),
          )}
        {line && (
          <>
            <polygon
              points={poly(halfPlane(line.p, line.q, 1))}
              className={line.result.plusClass === 1 ? 'p22-region-1' : 'p22-region-0'}
              data-value="side-plus"
            />
            <polygon
              points={poly(halfPlane(line.p, line.q, -1))}
              className={line.result.plusClass === 1 ? 'p22-region-0' : 'p22-region-1'}
              data-value="side-minus"
            />
          </>
        )}
        {ticks.map((t) => (
          <g key={t}>
            <line x1={px(t)} x2={px(t)} y1={M} y2={S - M} className="p22-gridline" />
            <line x1={M} x2={S - M} y1={py(t)} y2={py(t)} className="p22-gridline" />
            <text x={px(t)} y={S - M + 18} textAnchor="middle" className="p22-tick">
              {coord(t).replace('.00', '').replace(/0$/, '')}
            </text>
            <text x={M - 8} y={py(t) + 4} textAnchor="end" className="p22-tick">
              {coord(t).replace('.00', '').replace(/0$/, '')}
            </text>
          </g>
        ))}
        <text x={S / 2} y={S - 8} textAnchor="middle" className="p22-axis">
          Input A
        </text>
        <text x={14} y={S / 2} textAnchor="middle" className="p22-axis" transform={`rotate(-90 14 ${S / 2})`}>
          Input B
        </text>
        {seg && (
          <>
            <line
              x1={px(seg[0].x)}
              y1={py(seg[0].y)}
              x2={px(seg[1].x)}
              y2={py(seg[1].y)}
              className="p22-line"
              data-value="line"
            />
            <line
              x1={px(seg[0].x)}
              y1={py(seg[0].y)}
              x2={px(seg[1].x)}
              y2={py(seg[1].y)}
              className="p22-line-hit"
              onPointerDown={down('line')}
              data-control="p3-line"
            />
          </>
        )}
        {XOR.map((r, i) => {
          const ok = line ? line.result.correct[i] : predicted ? predicted[i] === r.y : undefined;
          const onLine = line?.result.sides[i] === 0;
          return (
            <g key={i} data-point={`${r.a}${r.b}`} data-class={r.y} data-correct={ok}>
              {r.y === 1 ? (
                <rect x={px(r.a) - 9} y={py(r.b) - 9} width={18} height={18} className="p22-pt p22-pt-1" />
              ) : (
                <circle cx={px(r.a)} cy={py(r.b)} r={10} className="p22-pt p22-pt-0" />
              )}
              <text x={px(r.a) + 15} y={py(r.b) - 10} className="p22-pt-label">
                ({r.a},{r.b}) → {r.y}
              </text>
              {ok !== undefined && (
                <text
                  x={px(r.a) + 15}
                  y={py(r.b) + 14}
                  className={`p22-pt-mark ${ok ? 'p22-ok' : 'p22-bad'}`}
                >
                  {ok ? '✓' : onLine ? '✕ on the line' : '✕'}
                </text>
              )}
            </g>
          );
        })}
        {line &&
          (['p', 'q'] as const).map((w) => {
            const h = line[w];
            return (
              <circle
                key={w}
                cx={px(h.x)}
                cy={py(h.y)}
                r={focus === w ? 11 : 9}
                className="p22-handle"
                tabIndex={0}
                role="button"
                aria-label={`Line handle ${w === 'p' ? 1 : 2} at A ${coord(h.x)}, B ${coord(h.y)}. Drag it, or use the arrow keys.`}
                onPointerDown={down(w)}
                onKeyDown={key(w)}
                onFocus={() => setFocus(w)}
                onBlur={() => setFocus(null)}
                data-control={`p3-handle-${w}`}
              />
            );
          })}
      </svg>
      {caption && <figcaption className="p22-plot-caption">{caption}</figcaption>}
    </figure>
  );
}

/** Class 0 and class 1 markers, as in the plot, for legends and tables. */
export function ClassMark({ c }: { c: Bit }) {
  return (
    <span className={`p22-mark p22-mark-${c}`} aria-label={`class ${c}`}>
      <span aria-hidden="true">{c === 1 ? '■' : '○'}</span> {c}
    </span>
  );
}
