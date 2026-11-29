/**
 * Experiment 02 — Perceptrons and Logic Gates (refined: ADR-106).
 *
 * A perceptron is a linear output unit whose z the step rule turns into 0 or 1 (ADR-081): output 1 when z ≥ 0,
 * including z = 0. The truth-table rows' weighted sums come from an engine probe over the gate's inputs (the AND
 * rows of experiment 1, through the same `points` dataset and `initialParams` machinery); each row's products come
 * from a second probe of single-input runs, as in Experiment 01; the shaded regions come from the engine's
 * evaluation grid. The graph, the table, the score, the row explanations, the live question and the execution
 * details all read those runs. No training happens here: the learner sets the weights and the bias.
 */
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { EXP02_DEFAULTS, GATES, level1ById, type GateName } from '../../experiments/level1';
import type { ModelConfig } from '../../core/layers/model';
import { ExperimentLayout } from '../components/ExperimentLayout';
import type { LiveQuestion } from '../components/KnowledgeCheck';
import { Disclosure, EngineBadge, ErrorNote, RecordList, Segmented, ValueSlider } from '../components/ui';
import { probe, probeGrid, stepRule, type Grid, type ProbeResult } from '../engine/probe';
import { fmt } from '../format';
import { signal } from '../signals';
import { shareAbove } from '../viz/contour';
import { DecisionBoundary } from '../viz/DecisionBoundary';
import { digitsFor } from './exp01/calc';

const EXP = level1ById('02')!;
const GATE_NAMES: GateName[] = ['AND', 'OR', 'NOT', 'XOR'];
const FRAME: [number, number, number, number] = [-0.5, 1.5, -0.5, 1.5];
/** Weights and bias range over −5 to 5 in steps of 0.1; the number fields accept any value in range. */
const RANGE = { min: -5, max: 5, step: 0.1 };
const SOLUTIONS: Partial<Record<GateName, { w: number[]; b: number }>> = {
  AND: { w: [1, 1], b: -1.5 },
  OR: { w: [1, 1], b: -0.5 },
  NOT: { w: [-1], b: 0.5 },
};
/** What each gate does, in the brief's words. */
export const GATE_BEHAVIOUR: Record<GateName, string> = {
  AND: 'AND produces 1 only when both inputs are 1.',
  OR: 'OR produces 1 when at least one input is 1.',
  NOT: 'NOT reverses its single input: 0 becomes 1 and 1 becomes 0.',
  XOR: 'XOR produces 1 when the two inputs are different.',
};
/** After this many different XOR settings, the explanation of why 4 of 4 is out of reach appears. */
export const XOR_ATTEMPTS = 5;

export interface PerceptronSetting {
  gate: GateName;
  w: number[];
  b: number;
}

const model = (inputs: number): ModelConfig => ({
  inputShape: [inputs],
  layers: [{ type: 'dense', units: 1, activation: 'linear' }],
});

export interface Row {
  x: number[];
  z: number;
  output: 0 | 1;
  target: number;
  /** xᵢ × wᵢ for each input: the weighted sum of an engine run with only that input. */
  products: number[];
}

/** The truth-table rows, read from an engine probe; each row's products from a second probe of single-input runs. */
export function perceptronRows(s: PerceptronSetting): { rows: Row[]; run: ProbeResult } {
  const g = GATES[s.gate];
  const params = { 'L1.W': s.w, 'L1.b': [s.b] };
  const run = probe({ model: model(g.inputs), params, xs: g.xs, ys: g.ys.map((y) => [y]) });
  const singles = g.xs.flatMap((x) => x.map((v, i) => x.map((_, k) => (k === i ? v : 0))));
  const parts = probe({ model: model(g.inputs), params, xs: singles });
  const rows = run.examples.map((e, i) => {
    const z = e.layers.L1.z![0];
    const products = g.xs[i].map((_, k) => parts.examples[i * g.inputs + k].layers.L1.u![0]);
    return { x: e.x, z, output: stepRule(z), target: g.ys[i], products };
  });
  return { rows, run };
}

/** The calculation lines for one row: the rule with the values in, the products, z. */
export function rowLines(row: Row, s: PerceptronSetting): string[] {
  const d = digitsFor([...s.w, s.b, ...row.products]);
  const one = row.x.length === 1;
  const sub = row.x
    .map((x, i) => `(${fmt(x, 0)} × ${fmt(s.w[i], d)})`)
    .concat(fmt(s.b, d))
    .join(' + ');
  const sum = [...row.products, s.b]
    .map((v, i) => (i === 0 ? fmt(v, d) : `${v < 0 ? '−' : '+'} ${fmt(Math.abs(v), d)}`))
    .join(' ');
  return [
    one ? 'z = (x × w) + b' : 'z = (x₁ × w₁) + (x₂ × w₂) + b',
    `z = ${sub}`,
    `z = ${sum}`,
    `z = ${fmt(row.z, d)}`,
  ];
}

/** Why a row is right or wrong, in plain words. */
export function rowVerdict(
  row: Row,
  gate: GateName,
  d = 2,
): { predicted: string; expected: string; why: string } {
  const z = fmt(row.z, d);
  const inputs = row.x.length === 1 ? `input ${fmt(row.x[0], 0)}` : `(${row.x.join(', ')})`;
  const predicted =
    row.z >= 0
      ? `z = ${z} is greater than or equal to 0, so the perceptron outputs 1.`
      : `z = ${z} is less than 0, so the perceptron outputs 0.`;
  const expected = `${gate} expects ${row.target} for ${inputs}.`;
  const why =
    row.output === row.target
      ? `Correct: the perceptron’s output ${row.output} matches the target ${row.target}.`
      : `Wrong: the perceptron outputs ${row.output}, but ${gate} expects ${row.target}. For this input, z would need to be ${row.target === 1 ? 'at least 0' : 'below 0'}.`;
  return { predicted, expected, why };
}

/** The live prediction: the stated settings, the stated input, the threshold, and the calculation step by step. */
export function perceptronQuestions(s: PerceptronSetting): LiveQuestion[] {
  const g = GATES[s.gate];
  const x = g.inputs === 1 ? [1] : [1, 0];
  const params = { 'L1.W': s.w, 'L1.b': [s.b] };
  const r = probe({ model: model(g.inputs), params, xs: [x] });
  const parts = probe({
    model: model(g.inputs),
    params,
    xs: x.map((v, i) => x.map((_, k) => (k === i ? v : 0))),
  });
  const z = r.examples[0].layers.L1.z![0];
  const row: Row = {
    x,
    z,
    output: stepRule(z),
    target: 0,
    products: x.map((_, k) => parts.examples[k].layers.L1.u![0]),
  };
  const d = digitsFor([...s.w, s.b, ...row.products]);
  const lines = rowLines(row, s);
  const settings =
    g.inputs === 1
      ? `w = ${fmt(s.w[0], d)}, b = ${fmt(s.b, d)}`
      : `w₁ = ${fmt(s.w[0], d)}, w₂ = ${fmt(s.w[1], d)}, b = ${fmt(s.b, d)}`;
  const at = g.inputs === 1 ? 'the input x = 1' : 'the inputs x₁ = 1 and x₂ = 0';
  const steps = `${lines[1]}, so ${lines[3]}. Since ${fmt(z, d)} is ${z >= 0 ? 'greater than or equal to 0, the output is 1' : 'less than 0, the output is 0'}.`;
  return [
    {
      id: 'p-live',
      live: true,
      kind: 'predict',
      prompt: `The perceptron outputs 1 when z ≥ 0 and 0 when z < 0. With the settings on screen (${settings}), what does it output for ${at}?`,
      options: ['0', '1'].map((t) => ({
        text: t,
        correct: Number(t) === row.output,
        feedback:
          Number(t) === row.output
            ? `Right. ${steps}`
            : `Not this one. ${steps} The output ${t} would need z to be ${t === '1' ? 'at least 0' : 'below 0'}.`,
      })),
    },
  ];
}

/** Section A: the approved introduction. */
function Intro() {
  return (
    <div className="lv-n1-intro">
      <h2 id="lv-p2-intro">Introduction</h2>
      <p>
        A perceptron is a simple type of artificial neuron that makes a decision based on its inputs. It
        combines the inputs using weights and a bias, then produces either 0 or 1 depending on whether the
        result reaches a certain threshold.
      </p>
      <p>
        In this experiment, you will adjust the weights and bias to make a perceptron behave like familiar
        logic gates such as AND, OR, and NOT. You will also investigate why a single perceptron cannot
        correctly represent XOR.
      </p>
    </div>
  );
}

/** Section B: the decision equation and the threshold rule. */
function DecisionEquation() {
  return (
    <div className="lv-panel" style={{ marginTop: 'var(--lv-s3)' }} data-value="decision-equation">
      <h3>How the perceptron decides</h3>
      <p className="lv-p2-big-eq">z = (x₁ × w₁) + (x₂ × w₂) + b</p>
      <ul className="lv-p2-where">
        <li>
          <span className="lv-mono lv-n1-input">x₁</span> and <span className="lv-mono lv-n1-input">x₂</span>{' '}
          are the input values.
        </li>
        <li>
          <span className="lv-mono lv-n1-weight">w₁</span> and{' '}
          <span className="lv-mono lv-n1-weight">w₂</span> are their corresponding weights.
        </li>
        <li>
          <span className="lv-mono lv-p2-bias">b</span> is the bias.
        </li>
        <li>
          <span className="lv-mono">z</span> is the weighted sum used to make the decision.
        </li>
      </ul>
      <p>Then the threshold rule turns z into the output:</p>
      <div className="lv-p2-rule">
        <p className="lv-n1-eq">Output = 1 when z ≥ 0</p>
        <p className="lv-n1-eq">Output = 0 when z &lt; 0</p>
      </div>
      <p className="lv-small lv-muted">
        A weighted sum of exactly 0 counts as reaching the threshold, so it gives 1.
      </p>
    </div>
  );
}

function NumberLine({
  s,
  rows,
  selected,
  onPick,
}: {
  s: PerceptronSetting;
  rows: Row[];
  selected: number | null;
  onPick: (i: number) => void;
}) {
  // z at 21 points along the input axis, from the engine; the threshold is located between two of them.
  const xs = Array.from({ length: 21 }, (_, i) => -0.5 + i * 0.1);
  const r = probe({ model: model(1), params: { 'L1.W': s.w, 'L1.b': [s.b] }, xs: xs.map((x) => [x]) });
  const zs = r.examples.map((e) => e.layers.L1.z![0]);
  const W = 440;
  const sx = (x: number): number => 30 + ((x + 0.5) / 2) * (W - 60);
  let cross: number | null = null;
  for (let i = 0; i + 1 < zs.length; i++)
    if (zs[i] >= 0 !== zs[i + 1] >= 0) cross = xs[i] + ((xs[i + 1] - xs[i]) * zs[i]) / (zs[i] - zs[i + 1]);
  const posSide = zs[0] >= 0 ? 'left' : 'right';
  const desc =
    `Output 1 where z ≥ 0: ${cross === null ? (zs[0] >= 0 ? 'everywhere on the line' : 'nowhere on the line') : `${posSide} of x = ${fmt(cross)}`}. ` +
    rows
      .map(
        (p) =>
          `Input ${p.x[0]}: target ${p.target}, output ${p.output}, ${p.output === p.target ? 'correct' : 'incorrect'}.`,
      )
      .join(' ');
  return (
    <figure style={{ margin: 0 }} className="lv-db-annot">
      <svg viewBox={`0 0 ${W} 150`} role="group" aria-label={`NOT gate on a number line. ${desc}`}>
        {xs.slice(0, -1).map((x, i) => (
          <rect
            key={i}
            x={sx(x)}
            y={34}
            width={sx(xs[i + 1]) - sx(x) + 0.5}
            height={32}
            className={zs[i] >= 0 && zs[i + 1] >= 0 ? 'lv-region-pos' : 'lv-region-neg'}
          />
        ))}
        <line x1={30} x2={W - 30} y1={66} y2={66} stroke="var(--lv-text)" />
        {[-0.5, 0, 0.5, 1, 1.5].map((t) => (
          <text key={t} x={sx(t)} y={86} textAnchor="middle" className="lv-svg-muted">
            {fmt(t, 1)}
          </text>
        ))}
        <text x={W - 30} y={104} textAnchor="end" className="lv-db-axis">
          input x →
        </text>
        {cross !== null && (
          <line x1={sx(cross)} x2={sx(cross)} y1={24} y2={74} className="lv-boundary-line" />
        )}
        {rows.map((p, i) => {
          const ok = p.output === p.target;
          const cx = sx(p.x[0]);
          return (
            <g
              key={p.x[0]}
              role="button"
              tabIndex={0}
              aria-label={`Input ${p.x[0]}: perceptron output ${p.output}, target ${p.target}, ${ok ? 'correct' : 'wrong'}. Show its calculation.`}
              aria-pressed={selected === i}
              className="lv-db-pick"
              data-point={String(p.x[0])}
              onClick={() => onPick(i)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onPick(i);
                }
              }}
            >
              {selected === i && (
                <circle cx={cx} cy={50} r={20} fill="none" stroke="var(--lv-focus)" strokeWidth={3} />
              )}
              <circle
                cx={cx}
                cy={50}
                r={14}
                fill="none"
                strokeWidth={3}
                className={ok ? 'lv-pt-ok' : 'lv-pt-bad'}
                strokeDasharray={ok ? undefined : '4 3'}
              />
              {p.target === 1 ? (
                <circle cx={cx} cy={50} r={7} fill="var(--lv-input)" stroke="var(--lv-text)" />
              ) : (
                <rect
                  x={cx - 6}
                  y={44}
                  width={12}
                  height={12}
                  fill="var(--lv-surface)"
                  stroke="var(--lv-text)"
                  strokeWidth={2}
                />
              )}
              <text x={cx} y={128} textAnchor="middle" className="lv-db-point-label">
                x = {p.x[0]} {ok ? '✓' : '✕'}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption className="lv-small lv-muted">
        NOT has a single input, so the inputs lie on a line instead of a square. Its decision boundary is the
        one point on the line where z = 0.
      </figcaption>
    </figure>
  );
}

/** Shape, ring and shading, each said in words: target versus prediction. */
function Legend() {
  return (
    <ul className="lv-legend lv-p2-legend">
      <li>
        <svg width="18" height="14" aria-hidden="true">
          <rect width="18" height="14" className="lv-region-pos" stroke="var(--lv-border)" />
        </svg>
        shaded: the perceptron outputs 1 here
      </li>
      <li>
        <svg width="18" height="14" aria-hidden="true">
          <rect width="18" height="14" className="lv-region-neg" stroke="var(--lv-border)" />
        </svg>
        unshaded: it outputs 0
      </li>
      <li>
        <svg width="24" height="4" aria-hidden="true">
          <line x1="0" x2="24" y1="2" y2="2" className="lv-boundary-line" />
        </svg>
        decision boundary (z = 0)
      </li>
      <li>
        <svg width="14" height="14" aria-hidden="true">
          <circle cx="7" cy="7" r="5" fill="var(--lv-input)" stroke="var(--lv-text)" />
        </svg>
        target 1 (what the gate expects)
      </li>
      <li>
        <svg width="14" height="14" aria-hidden="true">
          <rect
            x="2"
            y="2"
            width="10"
            height="10"
            fill="var(--lv-surface)"
            stroke="var(--lv-text)"
            strokeWidth="2"
          />
        </svg>
        target 0
      </li>
      <li>✓ solid green ring: prediction matches the target</li>
      <li>✕ dashed red ring: prediction is wrong</li>
    </ul>
  );
}

function TruthTable({
  rows,
  inputs,
  s,
  selected,
  onPick,
}: {
  rows: Row[];
  inputs: 1 | 2;
  s: PerceptronSetting;
  selected: number | null;
  onPick: (i: number) => void;
}) {
  const cols = inputs + 5;
  return (
    <div className="lv-table-wrap" data-tour="truth-table">
      <table className="lv-table lv-p2-table">
        <caption>Truth table and the perceptron’s answers. Choose a row to see its calculation.</caption>
        <thead>
          <tr>
            {inputs === 1 ? (
              <th scope="col">x</th>
            ) : (
              <>
                <th scope="col">x₁</th>
                <th scope="col">x₂</th>
              </>
            )}
            <th scope="col">Weighted sum z</th>
            <th scope="col">Perceptron output</th>
            <th scope="col">Target output</th>
            <th scope="col">Result</th>
            <th scope="col">
              <span className="lv-visually-hidden">Calculation</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => {
            const open = selected === i;
            const lines = open ? rowLines(r, s) : [];
            const v = open ? rowVerdict(r, s.gate, digitsFor([...s.w, s.b, ...r.products])) : null;
            return [
              <tr key={i} data-row={r.x.join(',')} aria-selected={open || undefined}>
                {r.x.map((x, k) => (
                  <td key={k} className="num">
                    {x}
                  </td>
                ))}
                <td className="num">{fmt(r.z)}</td>
                <td className="num">{r.output}</td>
                <td className="num">{r.target}</td>
                <td>
                  {r.output === r.target ? (
                    <span className="lv-mark-ok">✓ correct</span>
                  ) : (
                    <span className="lv-mark-bad">✕ wrong</span>
                  )}
                </td>
                <td>
                  <button
                    type="button"
                    className="lv-btn lv-btn-small"
                    aria-expanded={open}
                    onClick={() => onPick(i)}
                    data-control={`row:${r.x.join(',')}`}
                  >
                    {open ? 'Hide' : 'Why?'}
                  </button>
                </td>
              </tr>,
              open && v && (
                <tr key={`${i}-why`} className="lv-p2-why-row">
                  <td colSpan={cols}>
                    <div className="lv-p2-why" data-explain-row={r.x.join(',')}>
                      <p>
                        <strong>Input:</strong>{' '}
                        {inputs === 1 ? `x = ${r.x[0]}` : `x₁ = ${r.x[0]}, x₂ = ${r.x[1]}`}
                      </p>
                      <p>
                        <strong>Calculation:</strong>
                      </p>
                      {lines.map((l, k) => (
                        <p key={k} className="lv-n1-eq" data-eq={`row${k}`}>
                          {l}
                        </p>
                      ))}
                      <p>
                        <strong>Perceptron output:</strong> {v.predicted}
                      </p>
                      <p>
                        <strong>Target:</strong> {v.expected}
                      </p>
                      <p className={r.output === r.target ? 'lv-mark-ok' : 'lv-mark-bad'}>{v.why}</p>
                    </div>
                  </td>
                </tr>
              ),
            ];
          })}
        </tbody>
      </table>
    </div>
  );
}

/** What the last change did, in words that match the change, and which rows changed their output. */
type Change = 'bias' | 'weight' | 'weights' | 'setting';
const CHANGE_TEXT: Record<Change, string> = {
  bias: 'Changing the bias shifts the decision boundary. This changes which input combinations produce an output of 1.',
  weight:
    'Changing a weight changes how strongly its input influences the decision. This can change the orientation and position of the decision boundary.',
  weights:
    'The contributions of both inputs have changed, so the decision boundary may change its orientation and position.',
  setting: 'A complete setting was applied: both weights and the bias changed together.',
};

/** The rows of one gate at the given weights and bias (for the explore explanations). */
const rowsFor = (gate: GateName, w: number[], b: number): Row[] => perceptronRows({ gate, w, b }).rows;

function RowSummary({ gate, rows }: { gate: GateName; rows: Row[] }) {
  return (
    <ul className="lv-p2-summary">
      {rows.map((r) => (
        <li key={r.x.join(',')}>
          ({r.x.join(', ')}): z = {fmt(r.z)} → {r.output}, {gate} expects {r.target}{' '}
          {r.output === r.target ? '✓' : '✕'}
        </li>
      ))}
    </ul>
  );
}

export function Experiment02() {
  const [gate, setGate] = useState<GateName>(EXP02_DEFAULTS.gate);
  const [two, setTwo] = useState({ w: [...EXP02_DEFAULTS.w], b: EXP02_DEFAULTS.b });
  const [one, setOne] = useState({ w: [0.5], b: 0 });
  const [selected, setSelected] = useState<number | null>(null);
  const [change, setChange] = useState<Change | null>(null);
  const inputs = GATES[gate].inputs;
  const cur = inputs === 1 ? one : two;
  const setCur = inputs === 1 ? setOne : setTwo;
  const s: PerceptronSetting = { gate, w: cur.w, b: cur.b };

  const result = useMemo(() => {
    try {
      const { rows, run } = perceptronRows(s);
      const grid: Grid | null =
        inputs === 2 ? probeGrid(model(2), { 'L1.W': s.w, 'L1.b': [s.b] }, FRAME, 40) : null;
      return { rows, run, grid, error: null };
    } catch (e) {
      return { rows: [] as Row[], run: null, grid: null, error: e instanceof Error ? e.message : String(e) };
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gate, cur.w.join(','), cur.b]);
  const live = useMemo(() => perceptronQuestions(s), [gate, cur.w.join(','), cur.b]); // eslint-disable-line react-hooks/exhaustive-deps

  const correct = result.rows.filter((r) => r.output === r.target).length;
  const all = result.rows.length > 0 && correct === result.rows.length;

  // Which rows changed their output with the last change of a weight or the bias (same gate only).
  const before = useRef<{ gate: GateName; outputs: number[] } | null>(null);
  const [flipped, setFlipped] = useState<string[]>([]);
  useEffect(() => {
    const outs = result.rows.map((r) => r.output);
    const prev = before.current;
    if (prev && prev.gate === gate && prev.outputs.length === outs.length)
      setFlipped(
        result.rows
          .filter((r, i) => prev.outputs[i] !== r.output)
          .map((r) => `(${r.x.join(', ')}) now gives ${r.output}`),
      );
    else setFlipped([]);
    before.current = { gate, outputs: outs };
  }, [result.rows, gate]);

  // XOR attempts: distinct settings tried, and the best score among them.
  const tried = useRef(new Set<string>());
  const [xor, setXor] = useState({ attempts: 0, best: 0 });
  useEffect(() => {
    if (gate !== 'XOR' || !result.rows.length) return;
    const key = `${cur.w.join(',')}|${cur.b}`;
    if (tried.current.has(key)) return;
    tried.current.add(key);
    setXor((x) => ({ attempts: x.attempts + 1, best: Math.max(x.best, correct) }));
    if (tried.current.size === XOR_ATTEMPTS) signal('xor-attempts');
  }, [gate, cur.w, cur.b, correct, result.rows.length]);

  // A gate counts as built by the learner only when the sliders got it there, not the "one setting" button.
  const viaSolution = useRef(false);
  useEffect(() => {
    if (!all) return;
    signal(`all-correct:${gate}`);
    if (!viaSolution.current) signal(`built:${gate}`);
  }, [all, gate]);

  // Turn the line: one weight changed with the bias fixed, the boundary's direction changed, and it is in view.
  const turned = useRef(false);
  useEffect(() => {
    if (!turned.current || !result.grid) return;
    turned.current = false;
    const share = shareAbove(result.grid, 0);
    if (share > 0.02 && share < 0.98) signal('line-turned');
  }, [result.grid]);

  const lastWeight = useRef<number | null>(null);
  const setW = (i: number, v: number): void => {
    viaSolution.current = false;
    if (inputs === 2) {
      const [a, b] = cur.w;
      const next = cur.w.map((q, k) => (k === i ? v : q));
      const angle = (w: number[]) => Math.atan2(w[1], w[0]);
      if (
        (a !== 0 || b !== 0) &&
        (next[0] !== 0 || next[1] !== 0) &&
        Math.abs(angle(next) - angle(cur.w)) > 1e-3
      )
        turned.current = true;
    }
    setCur((p) => ({ ...p, w: p.w.map((q, k) => (k === i ? v : q)) }));
    setChange(inputs === 2 && lastWeight.current !== null && lastWeight.current !== i ? 'weights' : 'weight');
    lastWeight.current = i;
    signal('weight-changed');
  };
  const setB = (v: number): void => {
    viaSolution.current = false;
    setCur((p) => ({ ...p, b: v }));
    setChange('bias');
    lastWeight.current = null;
    signal('bias-changed');
  };
  const pickGate = (g: GateName): void => {
    setGate(g);
    setSelected(null);
    setChange(null);
    lastWeight.current = null;
    signal(`gate:${g}`);
  };
  const reset = (): void => {
    setTwo({ w: [...EXP02_DEFAULTS.w], b: EXP02_DEFAULTS.b });
    setOne({ w: [0.5], b: 0 });
    setChange(null);
    lastWeight.current = null;
  };
  const pick = (i: number): void => setSelected((q) => (q === i ? null : i));
  const solution = SOLUTIONS[gate];
  const d = digitsFor([...cur.w, cur.b]);
  const boundary =
    inputs === 1
      ? `Boundary: (x × ${fmt(cur.w[0], d)}) + ${fmt(cur.b, d)} = 0`
      : `Boundary: (x₁ × ${fmt(cur.w[0], d)}) + (x₂ × ${fmt(cur.w[1], d)}) + ${fmt(cur.b, d)} = 0`;

  const explain = (id: string): ReactNode => {
    switch (id) {
      case 'or':
        return (
          <>
            <p>
              With your current two-input settings (w₁ = {fmt(two.w[0])}, w₂ = {fmt(two.w[1])}, b ={' '}
              {fmt(two.b)}):
            </p>
            <RowSummary gate="OR" rows={rowsFor('OR', two.w, two.b)} />
            <p>Raising the bias raises every z by the same amount, so more inputs reach z ≥ 0.</p>
          </>
        );
      case 'not':
        return (
          <>
            <p>
              With your current one-input settings (w = {fmt(one.w[0])}, b = {fmt(one.b)}):
            </p>
            <RowSummary gate="NOT" rows={rowsFor('NOT', one.w, one.b)} />
            <p>
              For input 0, z is just the bias. For input 1, z is w + b. A negative weight makes z smaller for
              the larger input, which is what reverses the output.
            </p>
          </>
        );
      case 'rotate':
        return (
          <>
            <p className="lv-n1-eq">
              Boundary: (x₁ × {fmt(two.w[0])}) + (x₂ × {fmt(two.w[1])}) + {fmt(two.b)} = 0
            </p>
            <p>
              The boundary is every input where z = 0. Changing one weight changes how much that input counts
              against the other, so the line tilts. Changing the bias alone only slides it.
            </p>
          </>
        );
      case 'xor':
        return (
          <>
            <p>
              With your current settings,{' '}
              {rowsFor('XOR', two.w, two.b).filter((r) => r.output === r.target).length} of 4 XOR rows are
              correct. Best so far: {xor.best} of 4.
            </p>
            <RowSummary gate="XOR" rows={rowsFor('XOR', two.w, two.b)} />
            <p>
              (0, 1) and (1, 0) need output 1, (0, 0) and (1, 1) need output 0. They sit on opposite corners,
              so one straight line always leaves at least one of them on the wrong side.
            </p>
          </>
        );
      default:
        return null;
    }
  };

  return (
    <ExperimentLayout
      exp={EXP}
      intro={<Intro />}
      primerDemo={<DecisionEquation />}
      liveQuestions={live}
      explain={explain}
    >
      <div className="lv-viz-title">
        <h3>Your perceptron</h3>
        <div className="lv-row">
          {result.run && <EngineBadge text="Live engine calculation" instructions={result.run.length} />}
          <button type="button" className="lv-btn lv-btn-small" onClick={reset} data-control="reset">
            Reset to starting values
          </button>
        </div>
      </div>
      <div style={{ margin: 'var(--lv-s4) 0' }}>
        <Segmented
          legend="Target gate"
          options={GATE_NAMES.map((g) => ({ value: g, label: g }))}
          value={gate}
          onChange={pickGate}
          tour="gate-picker"
          control="gate"
        />
        <p className="lv-p2-gate" data-value="gate-behaviour">
          {GATE_BEHAVIOUR[gate]}
          {gate === 'NOT' && ' It has only one input, x, and one weight, w.'}
        </p>
      </div>
      {result.error && <ErrorNote title="The engine could not run this setting.">{result.error}</ErrorNote>}
      {!result.error && (
        <div className="lv-grid-main">
          <div className="lv-viz" data-tour="boundary">
            {result.grid ? (
              <DecisionBoundary
                grid={result.grid}
                level={0}
                points={result.rows.map((r) => ({ x: r.x, target: r.target, predicted: r.output }))}
                title={`${gate}: inputs in the shaded region give output 1. Choose a point to see its calculation.`}
                axes={['input x₁', 'input x₂']}
                annotate
                selected={selected}
                onPick={pick}
              />
            ) : (
              <NumberLine s={s} rows={result.rows} selected={selected} onPick={pick} />
            )}
            <Legend />
            <div className="lv-p2-boundary-note">
              <p>
                The decision boundary is the line where the weighted sum reaches zero. Inputs on one side
                produce an output of 1, while inputs on the other side produce an output of 0.
              </p>
              <p className="lv-n1-eq" data-value="boundary-equation">
                {boundary}
              </p>
            </div>
          </div>
          <div className="lv-stack">
            <section
              className="lv-panel lv-sliders-lg"
              aria-label="Perceptron controls"
              data-tour="perceptron-controls"
            >
              <h3>Weights and bias</h3>
              {inputs === 1 && (
                <p className="lv-small lv-muted" data-value="single-input-note">
                  NOT uses a single input, so only one weight is shown. There is no x₂ or w₂.
                </p>
              )}
              {cur.w.map((w, i) => (
                <ValueSlider
                  key={`${gate}-${i}`}
                  label={inputs === 1 ? 'Weight w' : `Weight w${'₁₂'[i]}`}
                  role="weight"
                  value={w}
                  {...RANGE}
                  onChange={(v) => setW(i, v)}
                  control={`w${i + 1}`}
                />
              ))}
              <ValueSlider label="Bias b" role="bias" value={cur.b} {...RANGE} onChange={setB} control="b" />
              <div className="lv-p2-change" aria-live="polite" data-value="change-feedback">
                {change ? (
                  <>
                    <p>{CHANGE_TEXT[change]}</p>
                    <p className="lv-small">
                      {flipped.length
                        ? `This change: ${flipped.join('; ')}.`
                        : 'This change did not change any input combination’s output.'}
                    </p>
                  </>
                ) : (
                  <p className="lv-small lv-muted">
                    Change a weight or the bias, and this note explains what that does to the boundary.
                  </p>
                )}
              </div>
              {solution && (
                <button
                  type="button"
                  className="lv-btn lv-btn-small lv-btn-quiet"
                  onClick={() => {
                    viaSolution.current = true;
                    setCur({ w: [...solution.w], b: solution.b });
                    setChange('setting');
                    signal('weight-changed');
                  }}
                  data-control="solution"
                >
                  Show me one setting that works
                </button>
              )}
            </section>
            <section className="lv-panel" aria-label="Score" aria-live="polite">
              <p className="lv-bigvalue" style={{ marginBottom: 4 }} data-value="score">
                {correct} of {result.rows.length}
              </p>
              <p className="lv-muted" style={{ marginBottom: 0 }}>
                {all ? `rows correct: this perceptron is an ${gate} gate.` : 'rows correct'}
              </p>
            </section>
          </div>
        </div>
      )}
      <div style={{ marginTop: 'var(--lv-s5)' }}>
        <TruthTable rows={result.rows} inputs={inputs} s={s} selected={selected} onPick={pick} />
      </div>
      {gate === 'XOR' && (
        <div
          className="lv-callout"
          style={{ marginTop: 'var(--lv-s5)' }}
          aria-live="polite"
          data-value="xor-panel"
        >
          <h3>XOR: can one straight line split it?</h3>
          <p>
            Settings tried: <strong className="lv-mono">{xor.attempts}</strong> · best so far:{' '}
            <strong className="lv-mono">{xor.best} of 4</strong> rows correct.
          </p>
          {xor.attempts < XOR_ATTEMPTS ? (
            <p>
              Try different weights and biases, and see how many of the four rows you can get right. Each new
              setting counts as an attempt.
            </p>
          ) : (
            <>
              <p data-value="xor-explanation">
                You have explored several possible settings. A single perceptron cannot correctly classify all
                four XOR combinations because one straight decision boundary is not enough to separate them.
              </p>
              <p>
                That is the expected result, not a mistake on your part: (0, 1) and (1, 0) must give 1, while
                (0, 0) and (1, 1) must give 0, and they sit on opposite corners of the square. The best any
                setting can manage is 3 of 4.
              </p>
            </>
          )}
          <p className="lv-small lv-muted" style={{ marginBottom: 0 }}>
            Experiment 03 shows what a network needs to solve it.
          </p>
        </div>
      )}
      {result.run && (
        <div style={{ marginTop: 'var(--lv-s5)' }}>
          <Disclosure summary="View execution details">
            <p className="lv-small lv-muted">
              These are the operations the engine recorded while evaluating the perceptron on every row of the{' '}
              {gate} truth table ({result.run.length} steps). Each row’s z above is the result of its
              <code> ADD_BIAS</code> step. The threshold rule then gives 0 or 1, because the engine itself has
              no step activation. Each row’s products come from a second engine run with one input at a time.
            </p>
            <RecordList instructions={result.run.examples.flatMap((e) => e.instructions)} max={24} />
          </Disclosure>
        </div>
      )}
    </ExperimentLayout>
  );
}
