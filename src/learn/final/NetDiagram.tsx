/** The learner's network, drawn from the architecture the engine is running (ADR-136/137). */
import { memo } from 'react';

const plural = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;

/** Re-drawn only when the architecture changes, not on every training frame. */
export const NetDiagram = memo(function NetDiagram({ hidden }: { hidden: number[] }) {
  const sizes = [2, ...hidden, 1];
  const W = 380;
  const top = 210;
  const H = top + 30;
  const pad = 14;
  const colX = (i: number) => pad + 8 + ((W - 2 * pad - 16) * i) / (sizes.length - 1);
  const rowY = (n: number, j: number) => (n === 1 ? top / 2 : pad + ((top - 2 * pad) * j) / (n - 1));
  const r = (n: number) => Math.max(2.4, Math.min(9, (top - 2 * pad) / n / 2.4));
  const edges: string[] = [];
  for (let i = 1; i < sizes.length; i++)
    for (let a = 0; a < sizes[i - 1]; a++)
      for (let b = 0; b < sizes[i]; b++)
        edges.push(
          `M${colX(i - 1).toFixed(1)} ${rowY(sizes[i - 1], a).toFixed(1)}L${colX(i).toFixed(1)} ${rowY(sizes[i], b).toFixed(1)}`,
        );
  const desc =
    hidden.length === 0
      ? 'Two inputs connected directly to one output.'
      : `Two inputs, ${hidden.map((u, i) => `layer ${i + 1} with ${plural(u, 'neuron', 'neurons')}`).join(', ')}, and one output.`;
  return (
    <svg
      className="fx-net"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Your network: ${desc}`}
      data-value="fx-net"
      data-sizes={sizes.join('-')}
    >
      {/* Fainter lines when there are many, so a large network still reads as layers. */}
      <path
        className="fx-net-edge"
        d={edges.join('')}
        style={{ opacity: Math.min(0.45, 5 / Math.sqrt(edges.length)) }}
      />
      {sizes.map((n, i) =>
        Array.from({ length: n }, (_, j) => (
          <circle
            key={`${i}-${j}`}
            className={i === 0 ? 'fx-net-in' : i === sizes.length - 1 ? 'fx-net-out' : 'fx-net-hid'}
            cx={colX(i)}
            cy={rowY(n, j)}
            r={r(n)}
          />
        )),
      )}
      {sizes.map((n, i) => (
        <text
          key={`l${i}`}
          className="fx-net-label"
          x={colX(i)}
          y={H - 6}
          textAnchor={i === 0 ? 'start' : i === sizes.length - 1 ? 'end' : 'middle'}
          dx={i === 0 ? -8 : i === sizes.length - 1 ? 8 : 0}
        >
          {i === 0 ? 'inputs' : i === sizes.length - 1 ? 'output' : n}
        </text>
      ))}
    </svg>
  );
});
