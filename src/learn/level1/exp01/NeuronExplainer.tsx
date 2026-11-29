/**
 * Experiment 01's neuron, left to right: inputs → weighted connections → combine (Σ, with the bias) → activation →
 * output, with what each part does on hover, focus or tap, and the two stages' live calculations directly beneath.
 *
 * Every number is passed in from the engine probe (`neuronValues`); this component computes nothing. The diagram is
 * Experiment 01's own: Level 2 keeps the plain `NeuronDiagram` it shares with nothing else.
 *
 * Non-colour cues: a negative weight is a dashed line, a zero weight a grey dotted line; line thickness grows with the
 * weight's size; every node and edge carries its value as text.
 */
import { useState, useSyncExternalStore, type KeyboardEvent, type ReactNode } from 'react';
import { fmt } from '../../format';
import { activationEquation, combineLines, showA, type Exp01Values } from './calc';

export type Part = 'input' | 'weight' | 'bias' | 'combine' | 'activation' | 'output';

/** What each part does, in the words of the brief (ADR-105). */
export const PART_TEXT: Record<Part, { title: string; text: string }> = {
  input: {
    title: 'Input (x₁, x₂)',
    text: 'Numbers received by the neuron. Each input contributes to the neuron’s calculation.',
  },
  weight: {
    title: 'Weight (w₁, w₂)',
    text: 'Determines how strongly each input influences the calculation. A positive weight increases the weighted sum when its input is positive, while a negative weight contributes in the opposite direction.',
  },
  bias: {
    title: 'Bias (b)',
    text: 'An additional value added to the weighted inputs before activation. It shifts the weighted sum independently of the input values.',
  },
  combine: {
    title: 'Aggregation node (combine)',
    text: 'Multiplies each input by its corresponding weight, adds the results, and includes the bias to calculate the weighted sum.',
  },
  activation: {
    title: 'Activation function',
    text: 'Takes the weighted sum as its input and transforms it into the neuron’s final output.',
  },
  output: {
    title: 'Output (a)',
    text: 'The value produced by the neuron after applying the selected activation function.',
  },
};
const PARTS = Object.keys(PART_TEXT) as Part[];
const ROLE: Record<Part, string> = {
  input: 'input',
  weight: 'weight',
  bias: 'bias',
  combine: 'combine',
  activation: 'activation',
  output: 'output',
};
const SUB = ['₁', '₂'];

/** Two layouts of the same diagram: on a phone the narrower one keeps every label at a readable size. */
const WIDE = {
  W: 700,
  inX: 92,
  ys: [104, 252],
  sum: { x: 380, y: 178 },
  act: { x: 530, y: 178, half: 52 },
  out: { x: 648, y: 178 },
  bias: { x: 380, y: 50 },
  wLabelX: 235,
  wHalf: 66,
  combineLabel: '③ combine → z',
};
const COMPACT = {
  W: 480,
  inX: 70,
  ys: [96, 260],
  sum: { x: 262, y: 178 },
  act: { x: 362, y: 178, half: 44 },
  out: { x: 444, y: 178 },
  bias: { x: 262, y: 50 },
  wLabelX: 162,
  wHalf: 56,
  combineLabel: '③ combine',
};
const NARROW = '(max-width: 600px)';
function useNarrow(): boolean {
  return useSyncExternalStore(
    (on) => {
      const m = window.matchMedia?.(NARROW);
      m?.addEventListener('change', on);
      return () => m?.removeEventListener('change', on);
    },
    () => window.matchMedia?.(NARROW).matches ?? false,
    () => false,
  );
}

export function NeuronExplainer({ v }: { v: Exp01Values }) {
  /** The part being pointed at (hover or focus) wins over the one chosen by a click or tap. */
  const [hover, setHover] = useState<Part | null>(null);
  const [pinned, setPinned] = useState<Part | null>(null);
  const active = hover ?? pinned;
  const handlers = (p: Part) => ({
    onMouseEnter: () => setHover(p),
    onMouseLeave: () => setHover(null),
    onFocus: () => setHover(p),
    onBlur: () => setHover(null),
    onClick: () => setPinned((q) => (q === p ? null : p)),
  });
  /** An SVG group that behaves as a button: focusable, Enter or Space toggles its explanation. */
  const hit = (p: Part, label: string) => ({
    ...handlers(p),
    role: 'button',
    tabIndex: 0,
    'aria-label': `${label}: what does it do?`,
    'aria-pressed': pinned === p,
    'data-part': p,
    'data-active': active === p ? 'true' : undefined,
    className: 'lv-part-hit',
    onKeyDown: (e: KeyboardEvent) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        setPinned((q) => (q === p ? null : p));
      } else if (e.key === 'Escape') setPinned(null);
    },
  });

  const compact = useNarrow();
  const g = compact ? COMPACT : WIDE;
  const { W, inX, ys, sum, act, out, bias } = g;
  const H = 330;
  const desc =
    v.x
      .map(
        (x, i) =>
          `input x${SUB[i]} = ${fmt(x)} times weight w${SUB[i]} = ${fmt(v.w[i])} adds ${fmt(v.contributions[i])}`,
      )
      .join('; ') +
    `. Adding the bias ${fmt(v.b)} gives the weighted sum z = ${fmt(v.z)}. ${v.activation} turns z into the output a = ${showA(v.a, v.act).text}.`;

  return (
    <figure className={`lv-n1${compact ? ' lv-n1-compact' : ''}`} style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-labelledby="lv-n1-t lv-n1-d" className="lv-n1-svg">
        <title id="lv-n1-t">The neuron, from inputs to output</title>
        <desc id="lv-n1-d">{desc}</desc>
        <defs>
          <marker
            id="lv-n1-arrow"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="7"
            markerHeight="7"
            orient="auto-start-reverse"
          >
            <path d="M0,0 L10,5 L0,10 z" fill="var(--lv-text)" />
          </marker>
        </defs>
        {/* stage bands: the flow reads left to right */}
        <text x={inX} y={20} textAnchor="middle" className="lv-n1-stage">
          ① inputs
        </text>
        <text x={g.wLabelX} y={20} textAnchor="middle" className="lv-n1-stage">
          ② × weights
        </text>
        <text x={sum.x} y={H - 10} textAnchor="middle" className="lv-n1-stage">
          {g.combineLabel}
        </text>
        <text x={act.x} y={H - 10} textAnchor="middle" className="lv-n1-stage">
          ④ activate
        </text>
        <text x={out.x} y={H - 10} textAnchor="middle" className="lv-n1-stage">
          ⑤ output
        </text>

        {/* weighted connections */}
        {v.x.map((_, i) => {
          const w = v.w[i];
          const cls = w === 0 ? 'lv-edge lv-edge-zero' : w < 0 ? 'lv-edge lv-edge-neg' : 'lv-edge';
          const sw = w === 0 ? 2 : 1.5 + 2.5 * Math.min(Math.abs(w), 2);
          const mx = (inX + 30 + sum.x - 38) / 2;
          const my = (ys[i] + sum.y) / 2 + (i === 0 ? -6 : 6);
          return (
            <g key={`w${i}`} {...hit('weight', `Weight w${SUB[i]}`)}>
              <line x1={inX + 30} y1={ys[i]} x2={sum.x - 38} y2={sum.y} className={cls} strokeWidth={sw} />
              <line
                x1={inX + 30}
                y1={ys[i]}
                x2={sum.x - 38}
                y2={sum.y}
                stroke="transparent"
                strokeWidth={22}
              />
              <rect
                x={mx - g.wHalf}
                y={my - 26}
                width={2 * g.wHalf}
                height={50}
                rx={8}
                className="lv-label-bg"
              />
              <text x={mx} y={my - 5} textAnchor="middle" className="lv-n1-label lv-n1-weight">
                w{SUB[i]} = {fmt(w)}
              </text>
              <text x={mx} y={my + 16} textAnchor="middle" className="lv-n1-small">
                adds {fmt(v.contributions[i])}
              </text>
            </g>
          );
        })}

        {/* inputs */}
        {v.x.map((x, i) => (
          <g key={`x${i}`} {...hit('input', `Input x${SUB[i]}`)}>
            <circle cx={inX} cy={ys[i]} r={30} className="lv-node lv-node-input" />
            <text x={inX} y={ys[i] + 6} textAnchor="middle" className="lv-n1-value">
              {fmt(x)}
            </text>
            <text x={inX - 40} y={ys[i] + 7} textAnchor="end" className="lv-n1-label lv-n1-input">
              x{SUB[i]}
            </text>
          </g>
        ))}

        {/* bias */}
        <g {...hit('bias', 'Bias b')}>
          <line
            x1={bias.x}
            y1={bias.y + 27}
            x2={sum.x}
            y2={sum.y - 38}
            stroke="var(--lv-bias)"
            strokeWidth={2.5}
            markerEnd="url(#lv-n1-arrow)"
          />
          <circle cx={bias.x} cy={bias.y} r={27} className="lv-node lv-node-bias" />
          <text x={bias.x} y={bias.y + 6} textAnchor="middle" className="lv-n1-value">
            {fmt(v.b)}
          </text>
          <text x={bias.x + 36} y={bias.y + 7} className="lv-n1-label lv-n1-bias">
            bias b
          </text>
        </g>

        {/* combine */}
        <g {...hit('combine', 'The combine step (aggregation node)')}>
          <circle cx={sum.x} cy={sum.y} r={38} className="lv-node lv-node-sum" />
          <text x={sum.x} y={sum.y + 2} textAnchor="middle" className="lv-n1-label" style={{ fontSize: 24 }}>
            Σ
          </text>
          <text x={sum.x} y={sum.y + 22} textAnchor="middle" className="lv-n1-small">
            add up
          </text>
          <rect x={sum.x - 62} y={sum.y + 48} width={124} height={34} rx={8} className="lv-label-bg" />
          <text x={sum.x} y={sum.y + 71} textAnchor="middle" className="lv-n1-value">
            z = {fmt(v.z)}
          </text>
        </g>

        {/* activation */}
        <line
          x1={sum.x + 38}
          y1={sum.y}
          x2={act.x - act.half}
          y2={act.y}
          stroke="var(--lv-text)"
          strokeWidth={2}
          markerEnd="url(#lv-n1-arrow)"
        />
        <text x={(sum.x + act.x) / 2 - 7} y={sum.y - 10} textAnchor="middle" className="lv-n1-small">
          z
        </text>
        <g {...hit('activation', `The activation function, ${v.activation}`)}>
          <rect
            x={act.x - act.half}
            y={act.y - 40}
            width={2 * act.half}
            height={80}
            rx={10}
            className="lv-node lv-node-out"
            style={{ strokeWidth: 2 }}
          />
          <text x={act.x} y={act.y - 10} textAnchor="middle" className="lv-n1-label">
            a = f(z)
          </text>
          <text x={act.x} y={act.y + 20} textAnchor="middle" className="lv-n1-small">
            f = {v.activation}
          </text>
        </g>

        {/* output */}
        <line
          x1={act.x + act.half}
          y1={act.y}
          x2={out.x - 34}
          y2={out.y}
          stroke="var(--lv-text)"
          strokeWidth={2}
          markerEnd="url(#lv-n1-arrow)"
        />
        <g {...hit('output', 'Output a')}>
          <circle cx={out.x} cy={out.y} r={34} className="lv-node lv-node-out" />
          <text x={out.x} y={out.y + 6} textAnchor="middle" className="lv-n1-value">
            {showA(v.a, v.act).text}
          </text>
          <text x={out.x} y={out.y - 46} textAnchor="middle" className="lv-n1-label">
            a
          </text>
        </g>
      </svg>

      <div
        className="lv-n1-parts"
        role="group"
        aria-label="Parts of the neuron: choose one to see what it does"
      >
        {PARTS.map((p) => (
          <button
            key={p}
            type="button"
            className={`lv-n1-part lv-n1-part-${ROLE[p]}`}
            aria-pressed={pinned === p}
            data-control={`part:${p}`}
            {...handlers(p)}
          >
            {PART_TEXT[p].title.replace(/ \(.*\)$/, '')}
          </button>
        ))}
      </div>
      <div className="lv-n1-explain" aria-live="polite" data-explaining={active ?? ''}>
        {active ? (
          <>
            <strong>{PART_TEXT[active].title}.</strong> {PART_TEXT[active].text}
          </>
        ) : (
          <span className="lv-muted">
            Point at, tap or tab to any part of the neuron (or a button above) to see what it does.
          </span>
        )}
      </div>

      <div className="lv-n1-stages" data-tour="neuron-stages">
        <StageCard
          kicker="Stage 1 · Combine"
          sub="Before activation"
          name="Weighted sum"
          symbol="z"
          value={fmt(v.z)}
          valueAttr="z"
        >
          {combineLines(v).map((l, i) => (
            <p key={i} className="lv-n1-eq" data-eq={`z${i}`}>
              {l}
            </p>
          ))}
        </StageCard>
        <StageCard
          kicker="Stage 2 · Activate"
          sub="After activation"
          name="Neuron output"
          symbol="a"
          value={showA(v.a, v.act).text}
          valueAttr="a"
        >
          <p className="lv-n1-eq">a = f(z)</p>
          <p className="lv-n1-eq" data-eq="f">
            {activationEquation(v.act)}
          </p>
          {showA(v.a, v.act).tiny && (
            <p className="lv-small">The output is very close to 0, but not exactly 0.</p>
          )}
          <p className="lv-small lv-muted">
            z is the weighted sum from stage 1, f is the selected activation function ({v.activation}), and a
            is the neuron’s output.
          </p>
        </StageCard>
      </div>
    </figure>
  );
}

function StageCard({
  kicker,
  sub,
  name,
  symbol,
  value,
  valueAttr,
  children,
}: {
  kicker: string;
  sub: string;
  name: string;
  symbol: string;
  value: string;
  valueAttr: string;
  children: ReactNode;
}) {
  return (
    <section className="lv-n1-stage-card" aria-label={`${kicker}: ${sub.toLowerCase()}`}>
      <p className="lv-n1-kicker">
        {kicker} <span className="lv-muted">· {sub}</span>
      </p>
      {children}
      <p className="lv-n1-result">
        <span>
          {name} <span className="lv-mono">{symbol}</span>
        </span>
        <span className="lv-n1-result-value" data-value={valueAttr} aria-live="polite">
          {value}
        </span>
      </p>
    </section>
  );
}
