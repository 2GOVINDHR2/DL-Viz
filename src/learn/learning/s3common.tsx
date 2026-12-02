/**
 * Pieces shared by Stage 3's slides and the Training Lab (ADR-129): the 2–2–2–1 network drawn with its current
 * parameters (weights on the connections, biases under the neurons), a parameter table linked to it both ways, the
 * names of the fifteen parameters, number formats, and a ticker for running training at a readable pace.
 *
 * Nothing here computes a value: every number passed in comes from the engine (`train.ts`, `gradients.ts`).
 */
import { useEffect, useRef, type ReactNode } from 'react';
import { LayeredNet } from '../page22/viz';
import { NODES, type Layer } from './experiment';
import { drawn } from './netdraw';
import { paramRefs, valueOf, type LayerGrad, type ParamRef } from './train';

/** A number with a true minus sign and a fixed number of decimals. */
export const fx = (v: number, d = 3): string => {
  if (!Number.isFinite(v)) return v > 0 ? '∞' : v < 0 ? '−∞' : 'not a number';
  const s = v.toFixed(d);
  return (/^-0\.?0*$/.test(s) ? s.slice(1) : s).replace('-', '−');
};
/** Negative values in parentheses, for products and sums. */
export const px = (v: number, d = 3) => (v < 0 ? `(${fx(v, d)})` : fx(v, d));
/** A signed change: +0.120, −0.120. */
export const sx = (v: number, d = 3) => (v > 0 ? `+${fx(v, d)}` : fx(v, d));
/** A learning rate as written: 0.0002, 0.00002. */
export const lrText = (lr: number) => (lr === 0 ? '0' : lr.toFixed(Math.max(0, -Math.floor(Math.log10(lr)))));
/** Decimals that show a value with this many significant figures (for tiny updates). */
export const sig = (v: number, n = 4): number =>
  v === 0 || !Number.isFinite(v) ? 3 : Math.min(9, Math.max(3, n - 1 - Math.floor(Math.log10(Math.abs(v)))));

export const PARAMS = paramRefs();
export const paramById = (id: string): ParamRef => PARAMS.find((p) => p.id === id)!;

/** w_{A→H1} or b_{H1}, typeset. */
export function PName({ p }: { p: ParamRef }) {
  return (
    <span className="s3-pname">
      <var>{p.kind}</var>
      <sub>{p.kind === 'w' ? `${p.from}→${p.to}` : p.to}</sub>
    </span>
  );
}
/** The same, as plain text (for labels). */
export const pText = (p: ParamRef) => (p.kind === 'w' ? `w ${p.from}→${p.to}` : `b ${p.to}`);

/** The graph elements a parameter belongs to: its connection, or its neuron for a bias. */
export const paramMarks = (p: ParamRef): string[] => (p.kind === 'w' ? [`${p.from}-${p.to}`, p.to] : [p.to]);

/** The parameter a connection or a neuron selects (a neuron selects its bias; the inputs have none). */
export function paramAt(edgeOrNode: string): ParamRef | undefined {
  if (edgeOrNode.includes('-')) return PARAMS.find((p) => p.id === `w:${edgeOrNode}`);
  return PARAMS.find((p) => p.id === `b:${edgeOrNode}`);
}

/**
 * The network with a set of parameters: each connection labelled with its weight, each neuron with its bias (and
 * any note), forward values on the neurons. Selecting a connection or a neuron selects that parameter.
 */
export function ParamNet({
  layers,
  values,
  sel,
  onSel,
  label,
  highlight,
  notes,
  edgeText,
  height = 300,
}: {
  layers: Layer[];
  values?: Record<string, string>;
  sel?: string | null;
  onSel?: (id: string) => void;
  label: string;
  highlight?: string[];
  /** Extra notes under neurons (after the bias). */
  notes?: Record<string, string>;
  /** Text on a connection (default: its weight). */
  edgeText?: (p: ParamRef) => string;
  height?: number;
}) {
  const p = sel ? PARAMS.find((x) => x.id === sel) : undefined;
  const all: Record<string, string> = {};
  NODES.n2221.slice(1).forEach((ids, l) =>
    ids.forEach((n, j) => {
      const b = `b ${fx(layers[l].b[j], 2)}`;
      all[n] = notes?.[n] ? `${b} · ${notes[n]}` : b;
    }),
  );
  return (
    <div className="lr-net lr-net-n2221" data-no-swipe>
      <LayeredNet
        label={label}
        layers={drawn('n2221')}
        values={values}
        boxIds={['L']}
        notes={all}
        edgeLabel={(f, to) => {
          if (to === 'L') return null;
          const q = PARAMS.find((x) => x.id === `w:${f}-${to}`)!;
          return edgeText ? edgeText(q) : fx(valueOf(q, layers), 2);
        }}
        selectedEdge={p?.kind === 'w' ? `${p.from}-${p.to}` : null}
        selected={p?.kind === 'b' ? p.to : null}
        onSelectEdge={onSel ? (f, to) => to !== 'L' && onSel(`w:${f}-${to}`) : undefined}
        onSelect={onSel ? (n) => paramAt(n) && onSel(`b:${n}`) : undefined}
        selectable={(n) => !!onSel && !!paramAt(n)}
        edgeName={(f, to) => (to === 'L' ? 'Prediction to loss (not a parameter)' : `Weight ${f} to ${to}`)}
        highlight={highlight ?? (p ? paramMarks(p) : undefined)}
        height={height}
        maxGap={112}
      />
    </div>
  );
}

export interface Column {
  head: ReactNode;
  cell: (p: ParamRef) => ReactNode;
  /** data-value prefix for the cells (`<prefix>-<param id>`). */
  name?: string;
}

/** The fifteen parameters as a table; a row selects its parameter (and the network shows it). */
export function ParamTable({
  cols,
  sel,
  onSel,
  name,
  caption,
  rows = PARAMS,
}: {
  cols: Column[];
  sel?: string | null;
  onSel?: (id: string) => void;
  name: string;
  caption: string;
  rows?: ParamRef[];
}) {
  return (
    <div className="lv-table-wrap s3-ptable" role="region" aria-label={caption} tabIndex={0}>
      <table className="lv-table lv-small" data-value={`${name}-table`}>
        <caption className="lv-visually-hidden">{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Parameter</th>
            {cols.map((c, i) => (
              <th key={i} scope="col" className="num">
                {c.head}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((p) => (
            <tr key={p.id} className={sel === p.id ? 's3-row-on' : undefined} data-row={p.id}>
              <th scope="row">
                {onSel ? (
                  <button
                    type="button"
                    className="s3-rowbtn"
                    aria-pressed={sel === p.id}
                    onClick={() => onSel(p.id)}
                    data-control={`${name}-row:${p.id}`}
                  >
                    <PName p={p} />
                  </button>
                ) : (
                  <PName p={p} />
                )}
              </th>
              {cols.map((c, i) => (
                <td key={i} className="num" data-value={c.name ? `${c.name}-${p.id}` : undefined}>
                  {c.cell(p)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Calls `tick` every `ms` while `on`; `tick` returns false to stop. Reduced motion does not change correctness. */
export function useTicker(on: boolean, ms: number, tick: () => boolean | void, stop: () => void) {
  const f = useRef(tick);
  const s = useRef(stop);
  f.current = tick;
  s.current = stop;
  useEffect(() => {
    if (!on) return;
    const id = window.setInterval(() => {
      if (f.current() === false) s.current();
    }, ms);
    return () => window.clearInterval(id);
  }, [on, ms]);
}

/** A row of choices (learning rates, weight values, iterations): one pressed at a time. */
export function Choices<T extends string | number>({
  label,
  options,
  value,
  set,
  name,
  text = (v) => String(v),
  disabled,
}: {
  label: ReactNode;
  options: readonly T[];
  value: T | null;
  set: (v: T) => void;
  name: string;
  text?: (v: T) => ReactNode;
  disabled?: boolean;
}) {
  return (
    <div className="lv-row s3-choices" role="group" aria-label={typeof label === 'string' ? label : name}>
      <span className="lr-pick-label">{label}</span>
      {options.map((o) => (
        <button
          key={String(o)}
          type="button"
          className="lv-btn p22-btn-sm"
          aria-pressed={value === o}
          onClick={() => set(o)}
          disabled={disabled}
          data-control={`${name}:${o}`}
        >
          {text(o)}
        </button>
      ))}
    </div>
  );
}

/** Values of one parameter along a run's history: before each update, then after the last. */
export function trajectory(p: ParamRef, hist: { before: LayerGrad[]; after: LayerGrad[] }[]): number[] {
  if (!hist.length) return [];
  return [...hist.map((h) => valueOf(p, h.before)), valueOf(p, hist[hist.length - 1].after)];
}
/** The loss before each update, then after the last. */
export const lossCurve = (hist: { loss: number; lossAfter: number }[]): number[] =>
  hist.length ? [...hist.map((h) => h.loss), hist[hist.length - 1].lossAfter] : [];
