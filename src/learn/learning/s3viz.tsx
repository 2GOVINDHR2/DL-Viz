/**
 * Stage 3's shared visual model (ADR-130). The network is the teaching surface; equations and numbers support it.
 *
 * - `Tex`: KaTeX (the project's existing math renderer), inline or display.
 * - `LiveNet`: the 2–2–2–1 network with its parameters drawn as signed weights (colour and pattern for the sign,
 *   thickness for the magnitude), activations as neuron shading, forward values revealed layer by layer, gradients or
 *   changes on the connections, values or gradients travelling forwards or backwards, and selection of a connection
 *   (its weight) or a neuron (its bias and its computation).
 * - `ParamInspector`: a selected parameter's update, with its numbers (NeuronInspector and GradInspector were removed
 *   with the old slides, ADR-131).
 *
 * Every number is passed in from the engine (`train.ts`, `gradients.ts`); nothing here computes a value of its own
 * beyond formatting and the products and sums the equations display.
 */
import katex from 'katex';
import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { LayeredNet } from '../page22/viz';
import { NODES, type Layer } from './experiment';
import type { Trace } from './gradients';
import { drawn } from './netdraw';
import { PARAMS, fx, paramAt, paramMarks, sx } from './s3common';
import { valueOf, type LayerGrad, type ParamRef } from './train';

/* ------------------------------------------------------------------ typeset mathematics */

export function Tex({
  tex,
  block = false,
  label,
  name,
}: {
  tex: string;
  block?: boolean;
  label?: string;
  name?: string;
}) {
  const html = useMemo(
    () => katex.renderToString(tex, { throwOnError: false, displayMode: block, output: 'htmlAndMathml' }),
    [tex, block],
  );
  // A display equation wider than its column scrolls sideways; it then takes keyboard focus so it can be scrolled.
  const ref = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(false);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || !block) return;
    const check = () => setWide(el.scrollWidth > el.clientWidth + 1);
    check();
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(check) : null;
    ro?.observe(el);
    return () => ro?.disconnect();
  }, [html, block]);
  return block ? (
    <div
      ref={ref}
      className="s3-tex s3-tex-block"
      aria-label={label}
      data-value={name}
      {...(wide ? { tabIndex: 0, role: 'region', 'aria-label': label ?? 'Equation (scrolls sideways)' } : {})}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  ) : (
    <span
      className="s3-tex"
      aria-label={label}
      data-value={name}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

/** A number for TeX: fixed decimals, ASCII minus (KaTeX typesets it). */
export const tn = (v: number, d = 3): string => {
  const s = v.toFixed(d);
  return /^-0\.?0*$/.test(s) ? s.slice(1) : s;
};
/** Decimals that keep a tiny value's significant digits (3 for ordinary values). */
export const ad = (v: number): number =>
  v === 0 || !Number.isFinite(v) || Math.abs(v) >= 0.001
    ? 3
    : Math.min(10, 2 - Math.floor(Math.log10(Math.abs(v))));
/** Negative numbers in parentheses, for products. */
export const tp = (v: number, d = 3) => (v < 0 ? `(${tn(v, d)})` : tn(v, d));
const node = (n: string) => (n === 'Out' ? '\\text{Out}' : `\\text{${n}}`);
/** A parameter's TeX name: w_{A→H1}, b_{H1}. */
export const texName = (p: ParamRef) =>
  p.kind === 'w' ? `w_{${node(p.from!)}\\to ${node(p.to)}}` : `b_{${node(p.to)}}`;

/* ------------------------------------------------------------------ the network */

const LAYER_OF: Record<string, number> = {};
NODES.n2221.forEach((ids, l) => ids.forEach((n) => (LAYER_OF[n] = l)));
const MAX_W = (layers: Layer[]) => Math.max(...layers.flatMap((l) => l.w.flat().map(Math.abs)), 1);

/** Forward values of a trace, revealed up to a layer (0 inputs … 3 output, 4 the loss). */
export function revealValues(t: Trace, upTo = 4, loss?: string): Record<string, string> {
  const v: Record<string, string> = {};
  NODES.n2221.forEach((ids, l) =>
    ids.forEach((n, j) => {
      if (l <= upTo) v[n] = l === 0 ? fx(t.x[j], 2) : fx(t.layers[l - 1].a[j]);
    }),
  );
  if (upTo >= 4) v.L = loss ?? fx(t.loss);
  return v;
}
/** Sigmoid activations as neuron shading (hidden neurons only; the output is linear). */
const fillOf = (t: Trace | undefined, upTo: number) => {
  const f: Record<string, number> = {};
  if (!t) return f;
  NODES.n2221.slice(1, 3).forEach((ids, l) =>
    ids.forEach((n, j) => {
      if (l + 1 <= upTo) f[n] = t.layers[l].a[j];
    }),
  );
  return f;
};

export type EdgeMode = 'weight' | 'grad' | 'change' | 'none';

export function LiveNet({
  layers,
  trace,
  upTo = 4,
  lossText,
  sel,
  onSel,
  label,
  mode = 'weight',
  grads,
  prev,
  flow = null,
  flowReverse = false,
  flowLabel,
  highlight,
  soft,
  notes,
  showBias = true,
  height = 300,
  name,
}: {
  layers: Layer[];
  /** Forward values and activations (the engine's trace for one house). */
  trace?: Trace;
  /** Layers whose values are shown (0 inputs … 4 loss). */
  upTo?: number;
  /** The text in the loss box (default: the trace's loss). */
  lossText?: string;
  sel?: string | null;
  onSel?: (id: string) => void;
  label: string;
  /** What the connections are labelled with. */
  mode?: EdgeMode;
  grads?: LayerGrad[];
  /** The parameters before an update (for 'change' labels). */
  prev?: Layer[];
  flow?: number | null;
  flowReverse?: boolean;
  flowLabel?: (from: string) => string | undefined;
  highlight?: string[];
  soft?: string[];
  /** Extra notes under neurons (after the bias). */
  notes?: Record<string, string | undefined>;
  showBias?: boolean;
  height?: number;
  name?: string;
}) {
  const p = sel ? PARAMS.find((x) => x.id === sel) : undefined;
  const all: Record<string, string> = {};
  NODES.n2221.slice(1).forEach((ids, l) =>
    ids.forEach((n, j) => {
      const parts: string[] = [];
      if (showBias) {
        const b = layers[l].b[j];
        if (mode === 'change' && prev) parts.push(`b ${sx(b - prev[l].b[j], 4)}`);
        else if (mode === 'grad' && grads) parts.push(`∂b ${fx(grads[l].b[j])}`);
        else parts.push(`b ${fx(b, 2)}`);
      }
      if (notes?.[n]) parts.push(notes[n]!);
      if (parts.length) all[n] = parts.join(' · ');
    }),
  );
  const edgeText = (f: string, to: string) => {
    if (to === 'L' || mode === 'none') return null;
    const q = PARAMS.find((x) => x.id === `w:${f}-${to}`)!;
    if (mode === 'grad' && grads) return `∇ ${fx(valueOf(q, grads))}`;
    if (mode === 'change' && prev) return sx(valueOf(q, layers) - valueOf(q, prev), 4);
    return fx(valueOf(q, layers), 2);
  };
  return (
    <div className="lr-net lr-net-n2221 s3-live" data-no-swipe data-value={name}>
      <LayeredNet
        label={label}
        layers={drawn('n2221')}
        values={trace ? revealValues(trace, upTo, lossText) : undefined}
        boxIds={['L']}
        notes={all}
        edgeLabel={edgeText}
        edgeWeight={(f, to) =>
          to === 'L'
            ? null
            : valueOf(
                PARAMS.find((x) => x.id === `w:${f}-${to}`)!,
                layers,
              )
        }
        weightScale={MAX_W(layers)}
        labelSpread
        nodeFill={fillOf(trace, upTo)}
        selectedEdge={p?.kind === 'w' ? `${p.from}-${p.to}` : null}
        selected={p?.kind === 'b' ? p.to : null}
        onSelectEdge={onSel ? (f, to) => to !== 'L' && onSel(`w:${f}-${to}`) : undefined}
        onSelect={onSel ? (n) => paramAt(n) && onSel(`b:${n}`) : undefined}
        selectable={(n) => !!onSel && !!paramAt(n)}
        edgeName={(f, to) => {
          if (to === 'L') return 'Prediction to loss (not a parameter)';
          const q = PARAMS.find((x) => x.id === `w:${f}-${to}`)!;
          return `Weight ${f} to ${to}, ${fx(valueOf(q, layers))}`;
        }}
        highlight={highlight ?? (p ? paramMarks(p) : undefined)}
        soft={soft}
        flow={flow}
        flowReverse={flowReverse}
        flowLabel={flowLabel}
        flowMs={900}
        height={height}
        maxGap={112}
      />
      <p className="s3-legend" aria-hidden="true">
        <span className="s3-key s3-key-pos" /> positive weight <span className="s3-key s3-key-neg" /> negative
        <span className="s3-key-w">thickness = size</span>
        <span className="s3-key s3-key-fill" /> activation
      </p>
    </div>
  );
}

/* ------------------------------------------------------------------ inspectors */

/** One parameter's update: value, gradient, learning rate, change, new value. */
export function ParamInspector({
  p,
  before,
  grad,
  lr,
  after,
  title,
}: {
  p: ParamRef;
  before: number;
  grad: number;
  lr: number;
  after?: number;
  title?: ReactNode;
}) {
  const d = -lr * grad;
  const n = after ?? before + d;
  const dd = Math.max(4, Math.min(8, 3 - Math.floor(Math.log10(Math.abs(d) || 1e-9))));
  return (
    <div className="s3-insp" data-value="insp-param" data-param={p.id}>
      <p className="s3-insp-head">
        {title ?? (
          <>
            <Tex tex={texName(p)} /> {p.kind === 'w' ? `weight ${p.from} → ${p.to}` : `bias of ${p.to}`}
          </>
        )}
      </p>
      <Tex
        block
        name="insp-param-math"
        tex={`\\begin{aligned}
${texName(p)} &= ${tn(before, 4)} \\qquad \\frac{\\partial L}{\\partial ${texName(p)}} = ${tn(grad, ad(grad))} \\qquad \\eta = ${lr}\\\\
\\Delta ${texName(p)} &= -\\eta\\,\\frac{\\partial L}{\\partial ${texName(p)}} = -${lr}\\times ${tp(grad, ad(grad))} = ${tn(d, dd)}\\\\
${texName(p)}^{\\text{new}} &= ${tn(before, 4)} ${d < 0 ? '-' : '+'} ${tn(Math.abs(d), dd)} = ${tn(n, dd)}
\\end{aligned}`}
      />
      <p className="s3-insp-dir" data-value="insp-dir">
        {grad > 0
          ? '∂L/∂θ > 0 → the update lowers it ↓'
          : grad < 0
            ? '∂L/∂θ < 0 → the update raises it ↑'
            : 'zero gradient → no change'}
      </p>
    </div>
  );
}

/** A pair of numbers before → after, with the change. */
export function Change({ a, b, d = 3, name }: { a: number; b: number; d?: number; name?: string }) {
  return (
    <span className="s3-change" data-value={name}>
      {fx(a, d)} → <strong>{fx(b, d)}</strong>{' '}
      <span className={b > a ? 's3-up' : b < a ? 's3-down' : ''}>({sx(b - a, d)})</span>
    </span>
  );
}
