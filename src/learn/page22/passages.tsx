/**
 * Page 2.2 · Understanding Network Architecture (ADR-118): the seven passages. XOR runs through the whole page.
 * Every number shown comes from `compute.ts` (the engine's forward passes, and the line geometry of Passage 3).
 */
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { PassageProps } from '../passages/PassagePage';
import { networkTrace } from '../page21/compute';
import { MAIN } from '../page21/data';
import { NetworkFigure, num, useReducedMotion, type NetSelection } from '../page21/viz';
import {
  lineResult,
  predict,
  scoreGrid,
  singleTable,
  singleTrace,
  xorTable,
  xorTrace,
  type NeuronTrace,
  type Pt,
} from './compute';
import { SINGLE, THRESHOLD, XOR, XOR_NET, rowKey, xorOf, type Bit } from './data';
import { ClassMark, LayeredNet, XorPlot } from './viz';

const fmt = {
  in: (v: number) => num.input(v),
  w: (v: number) => num.param(v),
  sum: (v: number) => num.sum(v),
  out: (v: number) => num.score(v),
};

/** One neuron's computation, line by line: inputs × weights, the sum, the bias, the sigmoid. */
function Calc({
  t,
  names,
  id,
  inputsAreScores = false,
}: {
  t: NeuronTrace;
  names: string[];
  id: string;
  inputsAreScores?: boolean;
}) {
  const v = inputsAreScores ? fmt.out : fmt.in;
  const c = inputsAreScores ? fmt.out : fmt.sum;
  return (
    <div className="p21-calc p22-calc" data-value={`calc-${id}`}>
      {t.x.map((x, i) => (
        <p key={i} className="p21-line" data-value={`calc-${id}-c${i}`}>
          {names[i]}: {v(x)} × weight {fmt.w(t.w[i])} = {c(t.contributions[i])}
        </p>
      ))}
      <p className="p21-line" data-value={`calc-${id}-z`}>
        Combined: {t.contributions.map(c).join(' + ')} + bias ({fmt.w(t.b)}) = z = {fmt.sum(t.z)}
      </p>
      <p className="p21-line" data-value={`calc-${id}-out`}>
        Activation: sigmoid(z) = <strong>{fmt.out(t.score)}</strong>
      </p>
    </div>
  );
}

/** The predicted output next to the expected one, never merged. */
function Outcome({ score, expected, who }: { score: number; expected: Bit; who: string }) {
  const p = predict(score);
  const ok = p === expected;
  return (
    <div className="p22-outcome" data-value="outcome" data-correct={ok}>
      <dl>
        <div>
          <dt>{who}’s output (score)</dt>
          <dd data-value="score">{fmt.out(score)}</dd>
        </div>
        <div>
          <dt>Predicted output (score ≥ {num.threshold(THRESHOLD)} → 1)</dt>
          <dd data-value="predicted">{p}</dd>
        </div>
        <div>
          <dt>Expected XOR output</dt>
          <dd data-value="expected">{expected}</dd>
        </div>
      </dl>
      <p className="p22-verdict" aria-live="polite">
        {ok
          ? '✓ The prediction matches the expected output.'
          : '✕ The prediction differs from the expected output.'}
      </p>
    </div>
  );
}

function Closing({ conclusion, transition }: { conclusion: ReactNode; transition: ReactNode }) {
  return (
    <div className="p22-closing" data-value="closing">
      <p className="p21-takeaway">{conclusion}</p>
      <p className="p22-transition">{transition}</p>
    </div>
  );
}

/* ================================================================== Section 1 */

const LAYER_ROLE = {
  input: 'Receives the input features: here, the email’s four characteristics.',
  hidden: 'Processes information through its neurons: H1, H2 and H3 each compute their own output.',
  output: 'Produces the final result: one score.',
};
const LAYERS = ['input', 'hidden', 'output'] as const;

/** Passage 1: the 4–3–1 network of Page 2.1, layer by layer. The page moves on once all three are inspected. */
export function P1({ setDone }: PassageProps) {
  const t = useMemo(() => networkTrace(MAIN.x), []);
  const [sel, setSel] = useState<(typeof LAYERS)[number] | null>(null);
  const [seen, setSeen] = useState<ReadonlySet<string>>(new Set());
  const all = seen.size === 3;
  useEffect(() => setDone(all), [all, setDone]);
  const pick = (l: (typeof LAYERS)[number]) => {
    setSel(l);
    setSeen((s) => (s.has(l) ? s : new Set([...s, l])));
  };
  return (
    <div className="p21-body">
      <p className="p21-lede">
        This is the network from <em>From a Neuron to a Network</em>: four inputs, three hidden neurons, one
        output neuron.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <NetworkFigure
            trace={t}
            layers
            show={{ inputs: false }}
            selection={sel ? { kind: 'layer', id: sel } : null}
            onSelect={(s: NetSelection) => s?.kind === 'layer' && pick(s.id)}
          />
        </div>
        <div className="p21-side">
          <p className="p21-task" data-value="p1-task">
            <strong>Select each layer to see its role.</strong> ({seen.size} of 3 inspected)
          </p>
          <div className="p21-emails" role="radiogroup" aria-label="Layers" data-own-arrows>
            {LAYERS.map((l) => (
              <button
                key={l}
                type="button"
                role="radio"
                aria-checked={sel === l}
                className={`p21-email-pick${seen.has(l) ? ' p21-pick-done' : ''}`}
                onClick={() => pick(l)}
                data-control={`p1-layer:${l}`}
                data-state={seen.has(l) ? 'inspected' : 'waiting'}
              >
                <span className="p21-pick-from">{l[0].toUpperCase() + l.slice(1)} layer</span>
                <span className="p21-pick-state">{seen.has(l) ? '✓ inspected' : 'not yet'}</span>
              </button>
            ))}
          </div>
          <p className="p21-note" aria-live="polite" data-value="p1-role">
            {sel ? (
              <>
                <strong>{sel[0].toUpperCase() + sel.slice(1)} layer.</strong> {LAYER_ROLE[sel]}
              </>
            ) : (
              'Select a layer in the diagram or above.'
            )}
          </p>
          {all && (
            <Closing
              conclusion="The number of neurons and layers can vary depending on the problem a network needs to solve."
              transition="Let’s look at a problem that a single neuron cannot solve."
            />
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== Section 2 */

/** Passage 2: XOR through a truth table and two input switches, both driving one neuron with fixed parameters. */
export function P2() {
  const [a, setA] = useState<Bit>(0);
  const [b, setB] = useState<Bit>(0);
  const [mode, setMode] = useState<'table' | 'toggles'>('table');
  const [seen, setSeen] = useState<ReadonlySet<string>>(new Set());
  const [toggled, setToggled] = useState<{ A: boolean; B: boolean }>({ A: false, B: false });
  const t = useMemo(() => singleTrace(a, b), [a, b]);
  const expected = xorOf(a, b);
  const allRows = seen.size === 4;
  const inspect = (r: { a: Bit; b: Bit }) => {
    setA(r.a);
    setB(r.b);
    setSeen((s) => new Set([...s, rowKey(r.a, r.b)]));
  };
  const steps = [
    {
      text: 'Select the Inspect button beside each row to explore its input combination.',
      status: `${seen.size} of 4 rows inspected`,
      done: allRows,
    },
    {
      text: 'After inspecting the table, switch to the input controls. Change A and B between 0 and 1 and observe how the output responds.',
      status: toggled.A && toggled.B ? 'A and B both changed' : 'not yet',
      done: toggled.A && toggled.B,
    },
    {
      text: 'Look for the pattern: what happens when both inputs are the same compared with when they are different?',
      status: '',
      done: false,
    },
  ];
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Can two binary inputs produce different outputs depending on their combination?
      </p>
      <ol className="p22-steps" data-value="p2-instructions">
        {steps.map((s, i) => (
          <li key={i} className={s.done ? 'p22-step-done' : ''}>
            <span>{s.text}</span>
            {s.status && <span className="p22-step-status">{s.done ? `✓ ${s.status}` : s.status}</span>}
          </li>
        ))}
      </ol>
      <div className="p22-three">
        <div className="p21-side">
          <div className="p22-modes" role="radiogroup" aria-label="How to choose the inputs" data-own-arrows>
            {(
              [
                ['table', 'Truth table'],
                ['toggles', 'Input controls'],
              ] as const
            ).map(([m, name]) => (
              <button
                key={m}
                type="button"
                role="radio"
                aria-checked={mode === m}
                className="p21-tab"
                onClick={() => setMode(m)}
                data-control={`p2-mode:${m}`}
              >
                {name}
              </button>
            ))}
          </div>
          <table className="p21-table p22-truth" data-value="p2-table">
            <caption>XOR truth table</caption>
            <thead>
              <tr>
                <th scope="col">Input A</th>
                <th scope="col">Input B</th>
                <th scope="col">XOR output</th>
                <th scope="col">
                  <span className="lv-visually-hidden">Inspect</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {XOR.map((r) => {
                const k = rowKey(r.a, r.b);
                const on = r.a === a && r.b === b;
                return (
                  <tr
                    key={k}
                    className={on ? 'p21-row-on' : ''}
                    data-row={k}
                    aria-selected={on}
                    data-seen={seen.has(k)}
                  >
                    <td className="p21-num">{r.a}</td>
                    <td className="p21-num">{r.b}</td>
                    <td className="p21-num">
                      <strong>{r.y}</strong>
                    </td>
                    <td>
                      {mode === 'table' ? (
                        <button
                          type="button"
                          className="lv-btn p22-btn-sm"
                          onClick={() => inspect(r)}
                          aria-pressed={on}
                          data-control={`p2-inspect:${k}`}
                        >
                          {seen.has(k) ? '✓ Inspect' : 'Inspect'}
                        </button>
                      ) : (
                        <span className="p22-step-status">{on ? '← current' : ''}</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {mode === 'toggles' && (
            <div className="p22-toggles" data-value="p2-toggles">
              {(['A', 'B'] as const).map((n) => {
                const v = n === 'A' ? a : b;
                return (
                  <button
                    key={n}
                    type="button"
                    role="switch"
                    aria-checked={v === 1}
                    className={`p22-switch${v ? ' p22-switch-on' : ''}`}
                    onClick={() => {
                      if (n === 'A') setA(v ? 0 : 1);
                      else setB(v ? 0 : 1);
                      setToggled((s) => ({ ...s, [n]: true }));
                    }}
                    data-control={`p2-toggle:${n}`}
                  >
                    Input {n} = <strong>{v}</strong>
                  </button>
                );
              })}
            </div>
          )}
        </div>
        <div className="p21-side">
          <LayeredNet
            label={`One neuron with inputs A = ${a} and B = ${b}`}
            layers={[
              { name: 'Inputs', ids: ['A', 'B'] },
              { name: 'Neuron', ids: ['N'] },
            ]}
            values={{ A: String(a), B: String(b), N: fmt.out(t.score) }}
            edgeLabel={(from) => `${from === 'A' ? a : b} × ${fmt.w(SINGLE.w[from === 'A' ? 0 : 1])}`}
            output="output"
            height={240}
          />
        </div>
        <div className="p21-side">
          <p className="p21-line" data-value="p2-z">
            z = {t.contributions.map(fmt.sum).join(' + ')} + ({fmt.w(t.b)}) = {fmt.sum(t.z)}; score =
            sigmoid(z) = {fmt.out(t.score)}
          </p>
          <Outcome score={t.score} expected={expected} who="The neuron" />
          <p className="p21-hint">
            This neuron has fixed weights (1, 1) and bias −0.5. It is only here to show the inputs going in:
            it was not built to compute XOR.
          </p>
        </div>
      </div>
      {allRows && (
        <div data-value="p2-complete">
          <p className="p22-complete">
            ✓ All four combinations inspected. Revisit any of them, or try the input controls.
          </p>
          <Closing
            conclusion="XOR produces 1 when its inputs are different and 0 when they are identical."
            transition="Can a single neuron represent this relationship?"
          />
        </div>
      )}
    </div>
  );
}

/* ================================================================== Section 3 */

const LINE0: [Pt, Pt] = [
  { x: -0.3, y: 0.15 },
  { x: 1.3, y: 0.55 },
];

/** Passage 3: try to separate the XOR points with one straight line; the name "decision boundary" comes after. */
export function P3() {
  const [[p, q], setLine] = useState<[Pt, Pt]>(LINE0);
  const [moves, setMoves] = useState(0);
  const [step, setStep] = useState(0);
  const r = useMemo(() => lineResult(p, q), [p, q]);
  const [best, setBest] = useState(() => lineResult(...LINE0).count);
  const change = (np: Pt, nq: Pt) => {
    setLine([np, nq]);
    setMoves((m) => m + 1);
    setBest((b) => Math.max(b, lineResult(np, nq).count));
  };
  return (
    <div className="p21-body">
      <p className="p21-lede">
        We have seen how a single neuron processes two inputs. But can it correctly classify all four XOR
        combinations?
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <XorPlot
            label="The four XOR points on the plane of inputs A and B, with a straight line you can move"
            line={{ p, q, onChange: change, result: r }}
          />
        </div>
        <div className="p21-side">
          <p className="p21-task" data-value="p3-prompt">
            <strong>Can you draw a single straight line that separates all the 0s from the 1s?</strong> Drag
            either handle (●) to turn the line, or drag the line to move it. The arrow keys move a focused
            handle.
          </p>
          <p className="p22-legend">
            <ClassMark c={1} /> XOR output 1 · <ClassMark c={0} /> XOR output 0. Each side of the line is
            shaded with the class it would give.
          </p>
          <p className="p22-count" aria-live="polite" data-value="p3-count">
            Correctly separated: <strong>{r.count} of 4</strong>
            <span className="p22-best"> · best so far: {best} of 4</span>
          </p>
          <ul className="p22-points" data-value="p3-points">
            {XOR.map((x, i) => (
              <li key={i} data-point={`${x.a}${x.b}`} data-correct={r.correct[i]}>
                ({x.a}, {x.b}) → {x.y}:{' '}
                {r.correct[i]
                  ? '✓ on its class’s side'
                  : r.sides[i] === 0
                    ? '✕ on the line'
                    : '✕ on the other side'}
              </li>
            ))}
          </ul>
          <div className="lv-row">
            <button type="button" className="lv-btn" onClick={() => setLine(LINE0)} data-control="p3-reset">
              Reset the line
            </button>
            {step === 0 && (
              <button
                type="button"
                className="lv-btn lv-btn-primary"
                onClick={() => setStep(1)}
                disabled={moves === 0}
                data-control="p3-reveal"
                title={moves === 0 ? 'Move the line first' : undefined}
              >
                Reveal why
              </button>
            )}
          </div>
          {moves === 0 && <p className="p21-hint">Move the line a few times first.</p>}
          {step >= 1 && (
            <div className="p21-reveal" data-value="p3-why">
              <p>
                A neuron separates inputs into different groups based on its output. It predicts 1 where w₁·A
                + w₂·B + b is high enough for the score to reach the threshold, and 0 elsewhere; the inputs
                where it is exactly at the threshold form a straight line.
              </p>
              <p>
                The straight line that separates these groups is called a <strong>decision boundary</strong>:
                the separation between the regions assigned to different predicted classes.
              </p>
              {step === 1 && (
                <button
                  type="button"
                  className="lv-btn"
                  onClick={() => setStep(2)}
                  data-control="p3-continue"
                >
                  Continue
                </button>
              )}
            </div>
          )}
          {step >= 2 && (
            <div className="p21-reveal" data-value="p3-limit">
              <p>
                Notice that no matter how you position the straight line, you cannot separate all four XOR
                points correctly.
              </p>
              <p>
                The 1s, (0, 1) and (1, 0), sit on one diagonal; the 0s, (0, 0) and (1, 1), on the other. A
                straight line with both 1s on one side always has at least one 0 there too: the best it can do
                is 3 of 4.
              </p>
            </div>
          )}
        </div>
      </div>
      {step >= 2 && (
        <Closing
          conclusion="The limitation is not simply the neuron’s weights or bias. A single neuron cannot represent every type of relationship."
          transition="What if we combine multiple neurons to solve this problem?"
        />
      )}
    </div>
  );
}

/* ================================================================== Section 4 */

const TRAVEL_MS = 1300;
const NET221 = [
  { name: 'Input layer', ids: ['A', 'B'] },
  { name: 'Hidden layer', ids: ['H1', 'H2'] },
  { name: 'Output layer', ids: ['Out'] },
];

/** Passage 4: the 2–2–1 network: inspect H1 and H2, then follow their outputs into the output neuron. */
export function P4() {
  const [[a, b], setX] = useState<[Bit, Bit]>([0, 1]);
  const t = useMemo(() => xorTrace(a, b), [a, b]);
  const [sel, setSel] = useState<'H1' | 'H2' | null>(null);
  const [seen, setSeen] = useState<ReadonlySet<string>>(new Set());
  const [sent, setSent] = useState(false);
  const [arrived, setArrived] = useState(false);
  const reduced = useReducedMotion();
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => void (timer.current && clearTimeout(timer.current)), []);
  const next = (['H1', 'H2'] as const).find((h) => !seen.has(h)) ?? null;
  const pick = (h: 'H1' | 'H2') => {
    setSel(h);
    setSeen((s) => (s.has(h) ? s : new Set([...s, h])));
  };
  const send = () => {
    setSent(true);
    setArrived(false);
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => setArrived(true), reduced ? 0 : TRAVEL_MS);
  };
  const choose = (na: Bit, nb: Bit) => {
    setX([na, nb]);
    setSent(false);
    setArrived(false);
  };
  const j = sel === 'H2' ? 1 : 0;
  const shown = (h: 'H1' | 'H2') => seen.has(h) || sent;
  const rows = useMemo(() => xorTable(), []);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        We couldn’t separate the XOR points using one straight line. What if we use multiple neurons instead?
        Here is a fixed network: two inputs, two hidden neurons, one output neuron.
      </p>
      <div className="p21-emails" role="radiogroup" aria-labelledby="p4-inputs-label" data-own-arrows>
        <span id="p4-inputs-label" className="p21-emails-label">
          Inputs:
        </span>
        {XOR.map((r) => (
          <button
            key={rowKey(r.a, r.b)}
            type="button"
            role="radio"
            aria-checked={r.a === a && r.b === b}
            className="p21-email-pick"
            onClick={() => choose(r.a, r.b)}
            data-control={`p4-input:${rowKey(r.a, r.b)}`}
          >
            <span className="p21-pick-from">
              A = {r.a}, B = {r.b}
            </span>
          </button>
        ))}
      </div>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <LayeredNet
            label={`The 2–2–1 network with inputs A = ${a}, B = ${b}`}
            layers={NET221}
            values={{
              A: String(a),
              B: String(b),
              H1: shown('H1') ? fmt.out(t.hidden[0].score) : undefined,
              H2: shown('H2') ? fmt.out(t.hidden[1].score) : undefined,
              Out: arrived ? `score ${fmt.out(t.output.score)}` : undefined,
            }}
            selected={sent ? null : sel}
            onSelect={(id) => (id === 'H1' || id === 'H2') && pick(id)}
            selectable={(id) => id === 'H1' || id === 'H2'}
            marks={
              sent
                ? {}
                : {
                    H1: seen.has('H1') ? 'done' : next === 'H1' ? 'next' : undefined,
                    H2: seen.has('H2') ? 'done' : next === 'H2' ? 'next' : undefined,
                  }
            }
            edgeLabel={(from, to) => {
              if (!sent && sel && to === sel) {
                const i = from === 'A' ? 0 : 1;
                return `${t.x[i]} × ${fmt.w(XOR_NET.hidden[j].w[i])}`;
              }
              if (arrived && to === 'Out') {
                const k = from === 'H1' ? 0 : 1;
                return `${fmt.out(t.output.x[k])} × ${fmt.w(XOR_NET.output.w[k])}`;
              }
              return null;
            }}
            edgeActive={(_, to) => sent && to === 'Out'}
            flow={sent && !arrived ? 1 : null}
            flowLabel={(from) => fmt.out(t.hidden[from === 'H1' ? 0 : 1].score)}
            flowMs={TRAVEL_MS}
            output="output"
          />
        </div>
        <div className="p21-side">
          <section className="p22-card" aria-labelledby="p4-s1">
            <h2 id="p4-s1" className="p22-card-title">
              Step 1 · Inspect the hidden neurons
            </h2>
            <p className="p21-task" data-value="p4-task">
              {next ? (
                <>
                  Select <strong>{next}</strong> to see what it computes from A and B.
                </>
              ) : (
                <>✓ Both inspected. The two hidden neurons compute different things from the same inputs.</>
              )}
            </p>
            <div className="p21-tabs" role="tablist" aria-label="Hidden neuron">
              {(['H1', 'H2'] as const).map((h) => (
                <button
                  key={h}
                  type="button"
                  role="tab"
                  aria-selected={sel === h}
                  className={`p21-tab${sel === h ? ' p21-tab-on' : ''}`}
                  onClick={() => pick(h)}
                  data-control={`p4-hidden:${h}`}
                  data-state={seen.has(h) ? 'inspected' : h === next ? 'next' : 'waiting'}
                >
                  {h} {seen.has(h) ? '✓' : ''}
                </button>
              ))}
            </div>
            {sel && <Calc t={t.hidden[j]} names={['A', 'B']} id={sel} />}
          </section>
          <section className="p22-card" aria-labelledby="p4-s2">
            <h2 id="p4-s2" className="p22-card-title">
              Step 2 · See how they work together
            </h2>
            {!sent ? (
              <button type="button" className="lv-btn lv-btn-primary" onClick={send} data-control="p4-send">
                Send H1 and H2’s outputs to the output neuron
              </button>
            ) : !arrived ? (
              <p>H1 and H2 are sending their outputs to the output neuron…</p>
            ) : (
              <div data-value="p4-out">
                <p data-value="p4-handover">
                  The output neuron receives H1 = <strong>{fmt.out(t.output.x[0])}</strong> and H2 ={' '}
                  <strong>{fmt.out(t.output.x[1])}</strong>: exactly the hidden neurons’ outputs.
                </p>
                <Calc t={t.output} names={['H1', 'H2']} id="Out" inputsAreScores />
                <Outcome score={t.output.score} expected={xorOf(a, b)} who="The network" />
                <button type="button" className="lv-btn" onClick={send} data-control="p4-again">
                  Send again
                </button>
              </div>
            )}
          </section>
        </div>
      </div>
      {arrived && (
        <>
          <table className="p21-table p22-results" data-value="p4-all">
            <caption>The same network on all four XOR inputs</caption>
            <thead>
              <tr>
                <th scope="col">A</th>
                <th scope="col">B</th>
                <th scope="col">H1</th>
                <th scope="col">H2</th>
                <th scope="col">Output score</th>
                <th scope="col">Predicted</th>
                <th scope="col">Expected</th>
                <th scope="col">
                  <span className="lv-visually-hidden">Match</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr
                  key={rowKey(r.a, r.b)}
                  data-row={rowKey(r.a, r.b)}
                  className={r.a === a && r.b === b ? 'p21-row-on' : ''}
                >
                  <td>{r.a}</td>
                  <td>{r.b}</td>
                  <td className="p21-num">{fmt.out(r.t.hidden[0].score)}</td>
                  <td className="p21-num">{fmt.out(r.t.hidden[1].score)}</td>
                  <td className="p21-num">{fmt.out(r.t.output.score)}</td>
                  <td>{r.predicted}</td>
                  <td>{r.y}</td>
                  <td aria-label={r.ok ? 'matches' : 'differs'}>{r.ok ? '✓' : '✕'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Closing
            conclusion="By combining the computations of multiple neurons, a network can represent relationships that a single neuron cannot."
            transition="We added neurons to a layer and introduced another layer. What do these changes mean for a network’s architecture?"
          />
        </>
      )}
    </div>
  );
}

/* ================================================================== Section 5 */

/** Passage 5: width, two hidden neurons against four. Structure only: no accuracy is claimed. */
export function P5() {
  const [width, setWidth] = useState<2 | 4>(2);
  const hidden = width === 2 ? ['H1', 'H2'] : ['H1', 'H2', 'H3', 'H4'];
  return (
    <div className="p21-body">
      <p className="p21-lede">
        We used two hidden neurons to solve XOR. What happens when we add more neurons to the same layer?
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <LayeredNet
            label={`A network with ${width} hidden neurons in one hidden layer`}
            layers={[
              { name: 'Input layer', ids: ['A', 'B'] },
              { name: 'Hidden layer', ids: hidden },
              { name: 'Output layer', ids: ['Out'] },
            ]}
            highlightLayer={1}
            addedIds={width === 4 ? ['H3', 'H4'] : []}
            height={340}
          />
        </div>
        <div className="p21-side">
          <div className="p22-modes" role="radiogroup" aria-label="Hidden layer width" data-own-arrows>
            {([2, 4] as const).map((w) => (
              <button
                key={w}
                type="button"
                role="radio"
                aria-checked={width === w}
                className="p21-tab"
                onClick={() => setWidth(w)}
                data-control={`p5-width:${w}`}
              >
                {w} hidden neurons
              </button>
            ))}
          </div>
          <p className="p22-count" data-value="p5-width">
            Hidden layer width: <strong>{width} neurons</strong>
            {width === 4 && <span className="p22-best"> (2 added: H3 and H4)</span>}
          </p>
          <p className="p21-note">
            <strong>Width</strong> refers to the number of neurons in a layer. A wider layer provides more
            neurons that can learn different patterns from the input.
          </p>
          <p className="p21-hint">
            Wider is not automatically better: these two networks are drawn to compare their structure, not
            their accuracy. The layers and the inputs stay the same; only the hidden layer grows.
          </p>
        </div>
      </div>
    </div>
  );
}

/* ================================================================== Section 5 */

/** Passage 6: depth, one hidden layer against two; the flow shows information passing through each stage. */
export function P6() {
  const [depth, setDepth] = useState<1 | 2>(1);
  const [flow, setFlow] = useState<number | null>(null);
  const reduced = useReducedMotion();
  const layers =
    depth === 1
      ? NET221
      : [
          { name: 'Input layer', ids: ['A', 'B'] },
          { name: 'Hidden layer 1', ids: ['H1', 'H2'] },
          { name: 'Hidden layer 2', ids: ['G1', 'G2'], added: true },
          { name: 'Output layer', ids: ['Out'] },
        ];
  const stages = layers.map((l) => l.name.toLowerCase());
  const STEP = reduced ? 500 : 1000;
  useEffect(() => {
    if (flow === null) return;
    const tm = setTimeout(() => setFlow(flow + 1 < layers.length - 1 ? flow + 1 : null), STEP + 150);
    return () => clearTimeout(tm);
  }, [flow, layers.length, STEP]);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        We can add more neurons to a layer. But what happens when we add another hidden layer?
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <LayeredNet
            key={`${depth}`}
            label={`A network with ${depth} hidden layer${depth === 2 ? 's' : ''}`}
            layers={layers}
            highlightLayer={depth === 2 ? 2 : null}
            addedIds={depth === 2 ? ['G1', 'G2'] : []}
            edgeActive={(f, t) => depth === 2 && (f.startsWith('G') || t.startsWith('G'))}
            flow={flow}
            flowMs={STEP}
            height={300}
          />
        </div>
        <div className="p21-side">
          <div className="p22-modes" role="radiogroup" aria-label="Number of hidden layers" data-own-arrows>
            {([1, 2] as const).map((d) => (
              <button
                key={d}
                type="button"
                role="radio"
                aria-checked={depth === d}
                className="p21-tab"
                onClick={() => {
                  setFlow(null);
                  setDepth(d);
                }}
                data-control={`p6-depth:${d}`}
              >
                {d} hidden layer{d === 2 ? 's' : ''}
              </button>
            ))}
          </div>
          <p className="p22-count" data-value="p6-depth">
            Hidden layers: <strong>{depth}</strong> · layers in total: <strong>{layers.length}</strong>
            {depth === 2 && <span className="p22-best"> (added: hidden layer 2)</span>}
          </p>
          <button
            type="button"
            className="lv-btn"
            onClick={() => setFlow(0)}
            disabled={flow !== null}
            data-control="p6-flow"
          >
            ▶ Show how information passes through
          </button>
          <ol className="p22-path" aria-label="The stages information passes through" data-value="p6-path">
            {stages.map((s, i) => (
              <li
                key={s}
                className={`${flow !== null && (i === flow || i === flow + 1) ? 'p22-path-on' : ''}${depth === 2 && i === 2 ? ' p22-path-added' : ''}`}
              >
                {s}
              </li>
            ))}
          </ol>
          <p className="p21-note">
            <strong>Depth</strong> refers to the number of layers in a network. Additional hidden layers allow
            networks to build more complex representations by processing information through successive
            stages.
          </p>
          <p className="p21-hint">
            Deeper is not automatically better: the drawing compares structure only. Hidden layer 2 receives
            hidden layer 1’s outputs and passes its own to the output neuron.
          </p>
        </div>
      </div>
      <Closing
        conclusion="Both width and depth change how a network is structured."
        transition="But what have we learned from the XOR problem about why this architecture matters?"
      />
    </div>
  );
}

/* ================================================================== Section 6 */

const GRID = 40;

/** Passage 7: the single neuron and the 2–2–1 network side by side, each with its actual results on XOR. */
export function P7() {
  const [focus, setFocus] = useState<'A' | 'B'>('A');
  const single = useMemo(() => singleTable(), []);
  const net = useMemo(() => xorTable(), []);
  const gridA = useMemo(() => scoreGrid('single', GRID, -0.5, 1.5), []);
  const gridB = useMemo(() => scoreGrid('network', GRID, -0.5, 1.5), []);
  const card = (k: 'A' | 'B') => {
    const rows = k === 'A' ? single : net;
    const right = rows.filter((r) => r.ok).length;
    return (
      <section
        className={`p22-arch${focus === k ? ' p22-arch-on' : ' p22-arch-off'}`}
        aria-labelledby={`p7-${k}`}
        data-arch={k}
      >
        <h2 id={`p7-${k}`} className="p22-card-title">
          Architecture {k} · {k === 'A' ? 'Single neuron' : 'Network with a hidden layer'}
        </h2>
        <LayeredNet
          label={k === 'A' ? 'Two inputs, one neuron' : 'Two inputs, two hidden neurons, one output neuron'}
          layers={
            k === 'A'
              ? [
                  { name: 'Input layer', ids: ['A', 'B'] },
                  { name: 'Output layer', ids: ['N'] },
                ]
              : [
                  { name: 'Input layer', ids: ['A', 'B'] },
                  { name: 'Hidden layer', ids: ['H1', 'H2'], added: focus === 'B' },
                  { name: 'Output layer', ids: ['Out'] },
                ]
          }
          highlightLayer={focus === 'B' && k === 'B' ? 1 : null}
          height={220}
        />
        <div className="p22-arch-body">
          <XorPlot
            label={`${k === 'A' ? 'The single neuron' : 'The network'}: its predicted regions on the input plane, and the four XOR points`}
            grid={{ scores: k === 'A' ? gridA : gridB, threshold: THRESHOLD }}
            predicted={rows.map((r) => r.predicted)}
            caption={
              k === 'A'
                ? 'Shaded: where this neuron predicts 1 or 0. Its boundary is one straight line.'
                : 'Shaded: where the network predicts 1 or 0. Two hidden neurons give a boundary no single line can.'
            }
          />
          <table className="p21-table p22-results" data-value={`p7-${k}-table`}>
            <thead>
              <tr>
                <th scope="col">Inputs</th>
                <th scope="col">Score</th>
                <th scope="col">Predicted</th>
                <th scope="col">Expected</th>
                <th scope="col">
                  <span className="lv-visually-hidden">Match</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={rowKey(r.a, r.b)} data-row={rowKey(r.a, r.b)} data-correct={r.ok}>
                  <td>
                    {r.a}, {r.b}
                  </td>
                  <td className="p21-num">{fmt.out('output' in r.t ? r.t.output.score : r.t.score)}</td>
                  <td>{r.predicted}</td>
                  <td>{r.y}</td>
                  <td aria-label={r.ok ? 'matches' : 'differs'}>{r.ok ? '✓' : '✕'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="p22-count" data-value={`p7-${k}-count`}>
          Correct: <strong>{right} of 4</strong>
        </p>
      </section>
    );
  };
  return (
    <div className="p21-body">
      <p className="p21-lede">
        We have seen that a single neuron cannot solve XOR, but a network with a hidden layer can. Let’s
        compare what they can represent.
      </p>
      <div className="p22-modes" role="radiogroup" aria-label="Architecture to focus on" data-own-arrows>
        {(
          [
            ['A', 'A · Single neuron'],
            ['B', 'B · Network with a hidden layer'],
          ] as const
        ).map(([k, name]) => (
          <button
            key={k}
            type="button"
            role="radio"
            aria-checked={focus === k}
            className="p21-tab"
            onClick={() => setFocus(k)}
            data-control={`p7-arch:${k}`}
          >
            {name}
          </button>
        ))}
      </div>
      <p className="p21-note" aria-live="polite" data-value="p7-explain">
        {focus === 'A' ? (
          <>
            <strong>Architecture A</strong> has no hidden layer: one neuron draws one straight boundary across
            the input plane, so at best 3 of the 4 XOR points can be on the right side.
          </>
        ) : (
          <>
            <strong>Architecture B</strong> adds a hidden layer: H1 and H2 each draw their own boundary, and
            the output neuron combines them. Together they mark off the band between the two lines, where XOR
            is 1.
          </>
        )}
      </p>
      <div className="p22-compare">
        {card('A')}
        {card('B')}
      </div>
      <div className="p22-closing" data-value="p7-takeaway">
        <p className="p21-takeaway">
          <strong>
            A neural network’s architecture determines how its neurons are organized and how information is
            processed.
          </strong>
        </p>
        <ul className="p22-takeaways">
          <li>
            <strong>Width</strong> determines how many neurons are present in a layer.
          </li>
          <li>
            <strong>Depth</strong> determines how many layers the network contains.
          </li>
          <li>
            <strong>Hidden layers</strong> allow networks to represent relationships that a single neuron
            cannot.
          </li>
        </ul>
        <p className="p22-transition">
          We understand how a network is structured and why its architecture matters. But how exactly does
          information travel through each neuron to produce a prediction?
        </p>
      </div>
    </div>
  );
}
