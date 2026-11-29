/**
 * Experiment 04's network picture (ADR-108), used by Key Ideas, Part 1, the learning loop and the trace view, so the
 * learner sees one network throughout. Colours follow the experiment's mapping: inputs blue, hidden neurons purple,
 * the output light grey, weights and biases (connections and parameters) amber, loss red, correct green.
 *
 * It draws what it is given: layer sizes from the engine's model builder, and any values passed in from engine
 * runs. A highlight names a column (layer), neurons in it, the connections into it, or its biases.
 */
import type { KeyboardEvent } from 'react';
import { fmt } from '../../format';

export interface NetHighlight {
  /** Column: 0 = inputs, 1 = first hidden layer, …, last = output. */
  column?: number;
  /** Neurons of that column to mark (all when omitted). */
  nodes?: number[];
  /** Mark the connections into that column (its weights). */
  edges?: boolean;
  /** Mark that column's biases. */
  bias?: boolean;
  /** Draw the flow direction: 'forward' (left to right) or 'backward' (right to left). */
  flow?: 'forward' | 'backward';
}

export interface EdgeRef {
  /** Column the connection enters (1 … last). */
  column: number;
  from: number;
  to: number;
}

export const columnName = (c: number, n: number): string =>
  c === 0 ? 'Input layer' : c === n - 1 ? 'Output layer' : n > 3 ? `Hidden layer ${c}` : 'Hidden layer';

export function Exp04Network({
  sizes,
  highlight,
  values,
  onPickEdge,
  picked,
  caption,
  compact = false,
  labels = true,
}: {
  sizes: number[];
  highlight?: NetHighlight | null;
  /** Values to print in the neurons, per column (engine results). */
  values?: (number[] | null)[];
  onPickEdge?: (e: EdgeRef) => void;
  picked?: EdgeRef | null;
  caption?: string;
  compact?: boolean;
  labels?: boolean;
}) {
  const hi = highlight ?? null;
  const W = 620;
  const H = compact ? 230 : 280;
  const top = hi?.flow ? 46 : 26;
  const bottom = labels ? 64 : 18;
  const xs = sizes.map((_, i) => 70 + (i * (W - 140)) / (sizes.length - 1));
  const ys = (n: number): number[] =>
    Array.from({ length: n }, (_, k) =>
      n === 1 ? (top + H - bottom) / 2 : top + (k * (H - bottom - top)) / (n - 1),
    );
  const last = sizes.length - 1;
  const r = (n: number) => (n > 6 ? 10 : 15);
  const cls = (c: number) => (c === 0 ? 'lv-x4-in' : c === last ? 'lv-x4-out' : 'lv-x4-hid');
  const nodeOn = (c: number, i: number) => hi?.column === c && (!hi.nodes || hi.nodes.includes(i));
  const edgeOn = (c: number, to: number) =>
    hi?.column === c && hi.edges === true && (!hi.nodes || hi.nodes.includes(to));
  const desc =
    `${sizes.length} layers: ${sizes.map((n, c) => `${columnName(c, sizes.length)} with ${n} neuron${n === 1 ? '' : 's'}`).join(', ')}. Every neuron is connected to every neuron of the next layer.` +
    (hi?.column !== undefined
      ? ` Highlighted: ${hi.edges ? 'the connections (weights) into ' : hi.bias ? 'the biases of ' : ''}${columnName(hi.column, sizes.length).toLowerCase()}.`
      : '');
  return (
    <figure style={{ margin: 0 }} className="lv-x4-net" data-flow={hi?.flow}>
      <svg viewBox={`0 0 ${W} ${H}`} role={onPickEdge ? 'group' : 'img'} aria-label={`The network. ${desc}`}>
        {hi?.flow && (
          <text x={W / 2} y={16} textAnchor="middle" className="lv-x4-flow">
            {hi.flow === 'forward' ? 'information flows forward →' : '← the error flows backward'}
          </text>
        )}
        {sizes.slice(0, -1).map((n, c) =>
          ys(n).flatMap((y1, i) =>
            ys(sizes[c + 1]).map((y2, j) => {
              const ref = { column: c + 1, from: i, to: j };
              const on = edgeOn(c + 1, j);
              const sel = picked && picked.column === c + 1 && picked.from === i && picked.to === j;
              const pick = onPickEdge
                ? {
                    role: 'button',
                    tabIndex: 0,
                    'aria-label': `Connection from ${columnName(c, sizes.length).toLowerCase()} neuron ${i + 1} to ${columnName(c + 1, sizes.length).toLowerCase()} neuron ${j + 1}: show its weight`,
                    'aria-pressed': !!sel,
                    onClick: () => onPickEdge(ref),
                    onKeyDown: (e: KeyboardEvent) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        onPickEdge(ref);
                      }
                    },
                    className: 'lv-x4-edge-hit',
                    'data-edge': `${c + 1}:${i}:${j}`,
                  }
                : {};
              return (
                <g key={`${c}-${i}-${j}`} {...pick}>
                  <line
                    x1={xs[c]}
                    y1={y1}
                    x2={xs[c + 1]}
                    y2={y2}
                    className={`lv-x4-edge${on || sel ? ' lv-x4-edge-on' : ''}`}
                  />
                  {onPickEdge && (
                    <line x1={xs[c]} y1={y1} x2={xs[c + 1]} y2={y2} stroke="transparent" strokeWidth={12} />
                  )}
                </g>
              );
            }),
          ),
        )}
        {sizes.map((n, c) =>
          ys(n).map((y, i) => {
            const v = values?.[c]?.[i];
            return (
              <g key={`${c}-${i}`} data-node={`${c}:${i}`}>
                {hi?.bias && hi.column === c && (!hi.nodes || hi.nodes.includes(i)) && (
                  <circle cx={xs[c]} cy={y} r={r(n) + 6} className="lv-x4-bias-ring" />
                )}
                <circle
                  cx={xs[c]}
                  cy={y}
                  r={r(n)}
                  className={`lv-x4-node ${cls(c)}${nodeOn(c, i) ? ' lv-x4-node-on' : ''}`}
                />
                {v !== undefined && n <= 6 && (
                  <text
                    x={c === 0 ? xs[c] - r(n) - 6 : xs[c] + r(n) + 5}
                    y={y + 4}
                    textAnchor={c === 0 ? 'end' : 'start'}
                    className="lv-x4-val"
                  >
                    {Number.isInteger(v) ? String(v) : fmt(v, 2)}
                  </text>
                )}
              </g>
            );
          }),
        )}
        {labels &&
          sizes.map((n, c) => (
            <g key={`l${c}`}>
              <text x={xs[c]} y={H - 28} textAnchor="middle" className="lv-x4-label">
                {c === 0 ? 'Input' : c === last ? 'Output' : sizes.length > 3 ? `Hidden ${c}` : 'Hidden'}
              </text>
              <text x={xs[c]} y={H - 10} textAnchor="middle" className="lv-svg-muted">
                {n} neuron{n === 1 ? '' : 's'}
              </text>
            </g>
          ))}
      </svg>
      {caption && <figcaption className="lv-small lv-muted">{caption}</figcaption>}
    </figure>
  );
}

/** The colour key, said in words. */
export function ColourKey() {
  return (
    <ul className="lv-legend lv-x4-key" aria-label="Colour key">
      <li>
        <span className="lv-x4-dot lv-x4-in" aria-hidden="true" /> inputs
      </li>
      <li>
        <span className="lv-x4-dot lv-x4-hid" aria-hidden="true" /> hidden neurons
      </li>
      <li>
        <span className="lv-x4-dot lv-x4-out" aria-hidden="true" /> output (the prediction)
      </li>
      <li>
        <span className="lv-x4-bar lv-x4-amber" aria-hidden="true" /> weights and biases (parameters)
      </li>
      <li>
        <span className="lv-x4-bar lv-x4-red" aria-hidden="true" /> loss and errors
      </li>
      <li>
        <span className="lv-x4-bar lv-x4-green" aria-hidden="true" /> correct
      </li>
    </ul>
  );
}
