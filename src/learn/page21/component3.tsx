/**
 * Page 2.1, Component 3 · Multiple neurons working together (Passages 12–16). One fixed 4–3–1 network throughout.
 * Every value drawn (inputs, hidden outputs, what each connection carries, the final score) comes from one engine
 * forward pass (`networkTrace`); the prediction comes from the threshold.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { href } from '../router';
import type { PassageProps } from './Page21';
import { classify, networkTrace, type NeuronTrace } from './compute';
import { EMAILS, FEATURES, MAIN, NETWORK, THRESHOLD, byId } from './data';
import {
  Line,
  NetworkFigure,
  PredictionPair,
  ScoreScale,
  num,
  useReducedMotion,
  type NetSelection,
} from './viz';

const HID = ['H1', 'H2', 'H3'] as const;
const hIndex = (id: string) => HID.indexOf(id as (typeof HID)[number]);

/** Hovering a neuron selects it too (click, tap and keyboard always do). */
const hoverSelect = (set: (s: NetSelection) => void) => ({
  onMouseOver: (e: React.MouseEvent) => {
    const n = (e.target as Element).closest('[data-neuron]')?.getAttribute('data-neuron');
    if (n && n !== 'N') set({ kind: 'neuron', id: n as 'H1' | 'H2' | 'H3' | 'Out' });
  },
});

/** One neuron's computation written out: inputs × weights, the sum, the bias, the sigmoid. */
function NeuronCalc({ t, inputs, name }: { t: NeuronTrace; inputs: string[]; name: string }) {
  const isOut = name === 'Out';
  const v = isOut ? num.score : num.input;
  return (
    <div className="p21-calc" data-value={`calc-${name}`}>
      {t.x.map((x, i) => (
        <Line key={i} value={`calc-${name}-c${i}`}>
          {inputs[i]}: {v(x)} × weight {num.param(t.w[i])} ={' '}
          {isOut ? num.score(t.contributions[i]) : num.sum(t.contributions[i])}
        </Line>
      ))}
      <Line value={`calc-${name}-z`}>
        Sum {isOut ? '≈' : '='} {num.sum(t.sum)}; plus bias {num.param(t.b)}: z {isOut ? '≈' : '='}{' '}
        {num.sum(t.z)}
      </Line>
      <Line value={`calc-${name}-out`}>
        Output = sigmoid(z) = <strong>{num.score(t.score)}</strong>
      </Line>
    </div>
  );
}

/** Passage 12: from the single neuron to a network of four inputs, three hidden neurons and one output neuron. */
export function P12() {
  const t = useMemo(() => networkTrace(MAIN.x), []);
  const [net, setNet] = useState(false);
  const [sel, setSel] = useState<NetSelection>(null);
  const reduced = useReducedMotion();
  const name = sel?.kind === 'neuron' ? sel.id : null;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        {net
          ? 'Now several neurons work together. Four inputs feed three neurons; their outputs feed one more neuron, which gives the final score.'
          : 'This is the single neuron from before: four inputs, one neuron, one score.'}
      </p>
      <div
        className={net && !reduced ? 'p21-fade-in' : ''}
        key={String(net)}
        {...(net ? hoverSelect(setSel) : {})}
        data-no-swipe
      >
        <NetworkFigure trace={t} single={!net} selection={sel} onSelect={net ? setSel : undefined} />
      </div>
      {!net ? (
        <button
          type="button"
          className="lv-btn lv-btn-primary"
          onClick={() => {
            setSel(null);
            setNet(true);
          }}
          data-control="p12-network"
        >
          Add more neurons
        </button>
      ) : (
        <>
          <p className="p21-note" aria-live="polite" data-value="p12-note">
            {name === 'Out'
              ? 'Out, the output neuron, receives the outputs of H1, H2 and H3 and gives the final score.'
              : name
                ? `${name} receives all four inputs and sends its own output to the output neuron.`
                : 'Point at, tap or select a neuron to see its connections.'}
          </p>
          <button
            type="button"
            className="lv-btn"
            onClick={() => {
              setSel(null);
              setNet(false);
            }}
            data-control="p12-single"
          >
            ← Back to the single neuron
          </button>
        </>
      )}
    </div>
  );
}

/**
 * Passage 13: three hidden neurons, same inputs, different weights and biases, different outputs. A short guided
 * inspection: H1, then H2, then H3 (any order works, the next one is marked); the page lets the learner move on once
 * all three have been inspected (`setDone`). Inspected neurons can be revisited.
 */
export function P13({ setDone }: PassageProps) {
  const t = useMemo(() => networkTrace(MAIN.x), []);
  const [id, setId] = useState<'H1' | 'H2' | 'H3' | null>(null);
  const [seen, setSeen] = useState<ReadonlySet<string>>(new Set());
  const next = HID.find((h) => !seen.has(h)) ?? null;
  useEffect(() => setDone(next === null), [next, setDone]);
  const pick = (h: 'H1' | 'H2' | 'H3') => {
    setId(h);
    setSeen((v) => (v.has(h) ? v : new Set([...v, h])));
  };
  const j = id ? hIndex(id) : -1;
  const marks = Object.fromEntries(
    HID.map((h) => [h, seen.has(h) ? 'done' : h === next ? 'next' : undefined]).filter(([, m]) => m),
  ) as Partial<Record<'H1' | 'H2' | 'H3', 'next' | 'done'>>;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        All three hidden neurons receive the same four inputs from our email, but each has its own weights and
        bias. Inspect each one in turn.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <NetworkFigure
            trace={t}
            selection={id ? { kind: 'neuron', id } : null}
            onSelect={(s) => s?.kind === 'neuron' && s.id !== 'Out' && pick(s.id)}
            show={{ inputs: true, hidden: false }}
            marks={marks}
            edgeLabel={(from, to) =>
              id && to === id && from.startsWith('x')
                ? `${num.input(t.x[Number(from.slice(1))])} × ${num.param(NETWORK.hidden[j].w[Number(from.slice(1))])}`
                : null
            }
          />
        </div>
        <div className="p21-side">
          <p className="p21-task" aria-live="polite" data-value="p13-task">
            {next ? (
              <>
                <strong>Step {HID.indexOf(next) + 1} of 3:</strong> select <strong>{next}</strong> to inspect
                its computation.
              </>
            ) : (
              <>
                <strong>✓ All three inspected.</strong> Compare their outputs below, then continue.
              </>
            )}
          </p>
          <div className="p21-emails" role="radiogroup" aria-label="Hidden neurons" data-own-arrows>
            {HID.map((h) => (
              <button
                key={h}
                type="button"
                role="radio"
                aria-checked={h === id}
                className={`p21-email-pick${h === next ? ' p21-pick-next' : ''}${seen.has(h) ? ' p21-pick-done' : ''}`}
                onClick={() => pick(h)}
                data-control={`p13-neuron:${h}`}
                data-state={seen.has(h) ? 'inspected' : h === next ? 'next' : 'waiting'}
              >
                <span className="p21-pick-from">
                  {h}{' '}
                  <span className="p21-pick-state">
                    {seen.has(h) ? '✓ inspected' : h === next ? '← inspect next' : 'not yet'}
                  </span>
                </span>
                <span className="p21-pick-subject">
                  {seen.has(h) ? `output ${num.score(t.hidden[hIndex(h)].score)}` : 'output ?'}
                </span>
              </button>
            ))}
          </div>
          {id ? (
            <>
              <p className="p21-note" data-value="p13-params">
                <strong>{id}</strong>: inputs ({t.x.map(num.input).join(', ')}); weights{' '}
                {NETWORK.hidden[j].w.map(num.param).join(', ')}; bias {num.param(NETWORK.hidden[j].b)}.
              </p>
              <div className="p21-calc-grid">
                <NeuronCalc t={t.hidden[j]} inputs={FEATURES.map((f) => f.glyph)} name={id} />
              </div>
            </>
          ) : (
            <p className="p21-note">Select H1 in the diagram or above to see its calculation here.</p>
          )}
          <ul className="p21-bars" aria-label="The hidden outputs inspected so far" data-value="p13-bars">
            {HID.map((h, k) => (
              <li key={h} className={h === id ? 'p21-bar-on' : ''}>
                <span>{h}</span>
                <span className="p21-bar">
                  <span style={{ width: seen.has(h) ? `${t.hidden[k].score * 100}%` : 0 }} />
                </span>
                <span className="p21-num">{seen.has(h) ? num.score(t.hidden[k].score) : '?'}</span>
              </li>
            ))}
          </ul>
          {next === null && (
            <p className="p21-takeaway">
              <strong>Takeaway.</strong> Different neurons respond differently to the same information,
              because each performs its own computation.
            </p>
          )}
          <p className="p21-hint" data-value="p13-params-note">
            These weights and biases were set by hand for this example. How a network finds its own is a later
            topic.
          </p>
        </div>
      </div>
    </div>
  );
}

/** Passage 14: the hidden outputs travel along the connections and become the output neuron's inputs. */
export function P14() {
  const t = useMemo(() => networkTrace(MAIN.x), []);
  const [sel, setSel] = useState<NetSelection>(null);
  const [step, setStep] = useState<0 | 1 | 2>(0);
  const [flow, setFlow] = useState<'in' | 'out' | null>(null);
  const reduced = useReducedMotion();
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => void (timer.current && clearTimeout(timer.current)), []);
  const advance = () => {
    const next = (step + 1) as 1 | 2;
    setFlow(next === 1 ? 'in' : 'out');
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(
      () => {
        setFlow(null);
        setStep(next);
      },
      reduced ? 0 : 900,
    );
  };
  const edgeInfo = () => {
    if (sel?.kind !== 'edge') return null;
    if (sel.from.startsWith('x')) {
      const i = Number(sel.from.slice(1));
      const j = hIndex(sel.to);
      return (
        <>
          <strong>From</strong> {FEATURES[i].name} <strong>to</strong> {sel.to}. It carries the input{' '}
          <strong>{num.input(t.x[i])}</strong>; {sel.to} multiplies it by its weight{' '}
          {num.param(NETWORK.hidden[j].w[i])} → {num.sum(t.hidden[j].contributions[i])}.
        </>
      );
    }
    const j = hIndex(sel.from);
    if (step < 1)
      return (
        <>
          <strong>From</strong> {sel.from} <strong>to</strong> Out. It will carry {sel.from}’s output, once{' '}
          {sel.from} has computed it.
        </>
      );
    return (
      <>
        <strong>From</strong> {sel.from} <strong>to</strong> Out. It carries {sel.from}’s output{' '}
        <strong data-value="p14-carried">{num.score(t.hidden[j].score)}</strong>; Out multiplies it by its
        weight {num.param(NETWORK.output.w[j])} → {num.score(t.output.contributions[j])}.
      </>
    );
  };
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The outputs of the hidden neurons do not stop there: they travel along connections and become the
        inputs of the output neuron. Select a neuron or a connection to inspect it.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <NetworkFigure
            trace={t}
            selection={sel}
            onSelect={setSel}
            show={{ inputs: true, hidden: step >= 1, output: step >= 2 }}
            flow={flow}
            stageFocus={step === 2 ? 'output' : step === 1 ? 'hidden' : null}
          />
        </div>
        <div>
          <p className="p21-note" aria-live="polite" data-value="p14-inspect">
            {sel?.kind === 'neuron'
              ? sel.id === 'Out'
                ? step >= 2
                  ? `Out received ${t.output.x.map(num.score).join(', ')} and computed the score ${num.score(t.output.score)}.`
                  : 'Out is waiting for the hidden outputs.'
                : step >= 1
                  ? `${sel.id}’s output is ${num.score(t.hidden[hIndex(sel.id)].score)}. It is sent to Out.`
                  : `${sel.id} has not computed yet.`
              : (edgeInfo() ?? 'Select a neuron or a connection.')}
          </p>
          {step < 2 ? (
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              onClick={advance}
              disabled={flow !== null}
              data-control="p14-continue"
            >
              {step === 0 ? 'Compute the hidden neurons' : 'Send the hidden outputs to the output neuron'}
            </button>
          ) : (
            <>
              <p className="p21-line" data-value="p14-out">
                Out received ({t.output.x.map(num.score).join(', ')}) and computed the score{' '}
                <strong>{num.score(t.output.score)}</strong>.
              </p>
              <button type="button" className="lv-btn" onClick={() => setStep(0)} data-control="p14-again">
                Start again
              </button>
            </>
          )}
          <p className="p21-takeaway">
            <strong>Takeaway.</strong> The outputs of one layer become the inputs of the next layer.
          </p>
        </div>
      </div>
    </div>
  );
}

const LAYER_TEXT = {
  input:
    'The input layer holds the email’s four characteristics, as 0s and 1s. It passes them on and computes nothing.',
  hidden:
    'The hidden layer is the three neurons H1, H2 and H3. Each receives all four inputs and computes its own output. Their outputs are not the final answer: they are passed on.',
  output:
    'The output layer is the neuron Out. It receives the three hidden outputs and computes the final score, which the threshold turns into a classification.',
};

/** Passage 15: the same network, organized into layers. */
export function P15() {
  const t = useMemo(() => networkTrace(MAIN.x), []);
  const [sel, setSel] = useState<NetSelection>({ kind: 'layer', id: 'hidden' });
  const layer = sel?.kind === 'layer' ? sel.id : null;
  return (
    <div className="p21-body">
      <p className="p21-lede">The same network, organized into layers. Select a layer to see its role.</p>
      <div className="p21-two p21-two-wide">
        <div
          data-no-swipe
          onMouseOver={(e) => {
            const l = (e.target as Element).closest('[data-layer]')?.getAttribute('data-layer');
            if (l) setSel({ kind: 'layer', id: l as 'input' | 'hidden' | 'output' });
          }}
        >
          <NetworkFigure
            trace={t}
            layers
            selection={sel}
            onSelect={(s) => s?.kind === 'layer' && setSel(s)}
          />
        </div>
        <div className="p21-side">
          <div className="p21-emails" role="radiogroup" aria-label="Layers" data-own-arrows>
            {(['input', 'hidden', 'output'] as const).map((l) => (
              <button
                key={l}
                type="button"
                role="radio"
                aria-checked={layer === l}
                className="p21-email-pick"
                onClick={() => setSel({ kind: 'layer', id: l })}
                data-control={`p15-layer:${l}`}
              >
                <span className="p21-pick-from">{l[0].toUpperCase() + l.slice(1)} layer</span>
              </button>
            ))}
          </div>
          <p className="p21-note" aria-live="polite" data-value="p15-role">
            {layer ? LAYER_TEXT[layer] : 'Select a layer.'}
          </p>
        </div>
      </div>
    </div>
  );
}

const STAGE16 = [
  'The input values',
  'The hidden neurons compute',
  'Hidden outputs travel to Out',
  'The output neuron computes',
  'The classification',
];
/** The same stages, named briefly for the stage list. */
const STAGE16_SHORT = [
  'Inputs',
  'Hidden neurons compute',
  'Outputs travel to Out',
  'Out computes',
  'Classification',
];
const LAST = STAGE16.length;
/** How long a value takes to travel along a connection in Passage 16, and how long a stage stays on screen in Replay. */
const TRAVEL_MS = 1300;
const DWELL_MS = 3400;

/**
 * Passage 16: the whole forward pass on any email, five stages. Every number comes from one engine forward pass
 * (`networkTrace`): the inputs, each hidden neuron's contributions, sum, bias, z and output, the values Out receives
 * (the trace's own hidden outputs), Out's computation, and the score; the prediction uses the page's threshold.
 * Values travel along the connections they belong to and are written on them; a stage's numbers appear when its
 * values have arrived. Step forward and back, replay (with pause), inspect any neuron or connection, or restart.
 */
export function P16() {
  const [id, setId] = useState(MAIN.id);
  const e = byId(id);
  const t = useMemo(() => networkTrace(e.x), [e]);
  const [stage, setStage] = useState(1);
  const [reached, setReached] = useState(1);
  const [hid, setHid] = useState<'H1' | 'H2' | 'H3'>('H1');
  const [inspect, setInspect] = useState(false);
  const [sel, setSel] = useState<NetSelection>(null);
  const [playing, setPlaying] = useState(false);
  const [run, setRun] = useState(0);
  const [arrived, setArrived] = useState(true);
  const reduced = useReducedMotion();
  const travel = reduced ? 0 : TRAVEL_MS;
  const moving = stage === 2 || stage === 3;
  // Values in flight: a stage that moves values shows its numbers once they have arrived.
  useEffect(() => {
    if (!moving) {
      setArrived(true);
      return;
    }
    setArrived(false);
    const tm = setTimeout(() => setArrived(true), travel + (stage === 2 ? 300 : 0));
    return () => clearTimeout(tm);
  }, [stage, run, id, moving, travel]);
  const goStage = (k: number) => {
    const to = Math.min(Math.max(k, 1), LAST);
    setStage(to);
    setReached((r) => Math.max(r, to));
  };
  // Replay: one stage after another, until the classification.
  useEffect(() => {
    if (!playing) return;
    if (stage >= LAST) {
      setPlaying(false);
      return;
    }
    const tm = setTimeout(
      () => {
        setStage(stage + 1);
        setReached((r) => Math.max(r, stage + 1));
      },
      reduced ? 900 : DWELL_MS,
    );
    return () => clearTimeout(tm);
  }, [playing, stage, reduced]);
  /** Back to the first stage of this email: no playback, no selection, no inspector, animations from the start. */
  const restart = () => {
    setPlaying(false);
    setStage(1);
    setReached(1);
    setHid('H1');
    setSel(null);
    setInspect(false);
    setRun((r) => r + 1);
  };
  const replay = () => {
    restart();
    setPlaying(true);
  };
  const predicted = classify(t.output.score);
  const hj = hIndex(hid);
  const xi = (from: string) => Number(from.slice(1));
  const shown = arrived || !moving;
  const figure = {
    show: { inputs: true, hidden: stage > 2 || (stage === 2 && shown), output: stage >= 4 },
    flow: stage === 2 && !arrived ? ('in' as const) : stage === 3 && !arrived ? ('out' as const) : null,
    stageFocus: stage === 1 ? ('inputs' as const) : stage <= 3 ? ('hidden' as const) : ('output' as const),
    edgeActive: (from: string, to: string) =>
      stage === 1 ? from.startsWith('x') : stage === 2 ? to === hid : to === 'Out',
    edgeLabel: (from: string, to: string): string | null => {
      if (stage === 2 && shown && to === hid && from.startsWith('x'))
        return `${num.input(t.x[xi(from)])} × ${num.param(NETWORK.hidden[hj].w[xi(from)])}`;
      if (stage === 3 && shown && to === 'Out') return `carries ${num.score(t.output.x[hIndex(from)])}`;
      if (stage === 4 && to === 'Out') {
        const k = hIndex(from);
        return `${num.score(t.output.x[k])} × ${num.param(NETWORK.output.w[k])}`;
      }
      return null;
    },
  };
  const inspected = (() => {
    if (!sel) return <p>Select a neuron or a connection in the network to inspect it.</p>;
    if (sel.kind === 'neuron' && sel.id !== 'Out')
      return stage >= 2 && (stage > 2 || shown) ? (
        <NeuronCalc t={t.hidden[hIndex(sel.id)]} inputs={FEATURES.map((f) => f.glyph)} name={sel.id} />
      ) : (
        <p>{sel.id} has not computed yet: that happens at stage 2.</p>
      );
    if (sel.kind === 'neuron')
      return stage >= 4 ? (
        <NeuronCalc t={t.output} inputs={[...HID]} name="Out" />
      ) : (
        <p>Out has not computed yet: that happens at stage 4.</p>
      );
    if (sel.kind === 'edge' && sel.from.startsWith('x')) {
      const i = xi(sel.from);
      const k = hIndex(sel.to);
      return (
        <p data-value="p16-inspect-edge">
          {FEATURES[i].name} → {sel.to}: carries the input {num.input(t.x[i])}; {sel.to} multiplies it by its
          weight {num.param(NETWORK.hidden[k].w[i])} → {num.sum(t.hidden[k].contributions[i])}.
        </p>
      );
    }
    if (sel.kind === 'edge') {
      const k = hIndex(sel.from);
      return stage > 3 || (stage === 3 && shown) ? (
        <p data-value="p16-inspect-edge">
          {sel.from} → Out: carries {sel.from}’s output {num.score(t.output.x[k])}; Out multiplies it by its
          weight {num.param(NETWORK.output.w[k])} → {num.score(t.output.contributions[k])}.
        </p>
      ) : (
        <p>
          {sel.from} → Out carries nothing yet: {sel.from}’s output travels at stage 3.
        </p>
      );
    }
    return null;
  })();
  const panel: Record<number, React.ReactNode> = {
    1: (
      <>
        <p>
          The email from <strong>{e.from}</strong>, as four inputs. Each value is sent along four connections:
          to H1, H2 and H3.
        </p>
        <table className="p21-table p21-table-tight" data-value="p16-inputs">
          <tbody>
            {FEATURES.map((f, i) => (
              <tr key={f.id}>
                <th scope="row">
                  <span className="p21-glyph" aria-hidden="true">
                    {f.glyph}
                  </span>{' '}
                  {f.name}
                </th>
                <td className="p21-num">{num.input(t.x[i])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </>
    ),
    2: !shown ? (
      <p>The four input values are travelling to H1, H2 and H3…</p>
    ) : (
      <>
        <div className="p21-tabs" role="tablist" aria-label="Hidden neuron to show" data-own-arrows>
          {HID.map((h) => (
            <button
              key={h}
              type="button"
              role="tab"
              aria-selected={h === hid}
              className={`p21-tab${h === hid ? ' p21-tab-on' : ''}`}
              onClick={() => setHid(h)}
              data-control={`p16-hidden:${h}`}
            >
              {h}
            </button>
          ))}
        </div>
        <NeuronCalc t={t.hidden[hj]} inputs={FEATURES.map((f) => f.glyph)} name={hid} />
        <p className="p21-subhead">All three hidden neurons</p>
        <table className="p21-table p21-table-tight p21-num-table" data-value="p16-hidden-table">
          <thead>
            <tr>
              <th scope="col">Neuron</th>
              <th scope="col">Weighted sum</th>
              <th scope="col">+ bias</th>
              <th scope="col">z</th>
              <th scope="col">sigmoid(z)</th>
            </tr>
          </thead>
          <tbody>
            {HID.map((h, k) => (
              <tr key={h} className={h === hid ? 'p21-row-on' : ''} data-hidden-row={h}>
                <th scope="row">{h}</th>
                <td>{num.sum(t.hidden[k].sum)}</td>
                <td>{num.param(t.hidden[k].b)}</td>
                <td>{num.sum(t.hidden[k].z)}</td>
                <td>
                  <strong>{num.score(t.hidden[k].score)}</strong>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </>
    ),
    3: !shown ? (
      <p>H1, H2 and H3 are sending their outputs to Out…</p>
    ) : (
      <>
        <p>Out’s three inputs are exactly the hidden neurons’ outputs:</p>
        <table className="p21-table p21-table-tight p21-num-table" data-value="p16-handover">
          <thead>
            <tr>
              <th scope="col">From</th>
              <th scope="col">Output computed</th>
              <th scope="col">Received by Out</th>
            </tr>
          </thead>
          <tbody>
            {HID.map((h, k) => (
              <tr key={h} data-handover={h}>
                <th scope="row">{h}</th>
                <td>{num.score(t.hidden[k].score)}</td>
                <td>
                  <strong>{num.score(t.output.x[k])}</strong>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </>
    ),
    4: (
      <>
        <p>
          Out weighs each hidden output, adds them up with its bias, and applies the sigmoid. Weights{' '}
          {NETWORK.output.w.map(num.param).join(', ')}; bias {num.param(NETWORK.output.b)}.
        </p>
        <NeuronCalc t={t.output} inputs={[...HID]} name="Out" />
      </>
    ),
    5: (
      <>
        <ScoreScale score={t.output.score} threshold={THRESHOLD} />
        <PredictionPair predicted={predicted} actual={e.actual} />
      </>
    ),
  };
  return (
    <div className="p21-body">
      <div className="p21-emails" role="radiogroup" aria-labelledby="p16-emails-label" data-own-arrows>
        <span id="p16-emails-label" className="p21-emails-label">
          Email:
        </span>
        {EMAILS.map((m) => (
          <button
            key={m.id}
            type="button"
            role="radio"
            aria-checked={m.id === id}
            className="p21-email-pick"
            onClick={() => {
              setId(m.id);
              restart();
            }}
            data-control={`p16-email:${m.id}`}
          >
            <span className="p21-pick-from">{m.from}</span>
          </button>
        ))}
      </div>
      <div className="p21-stagenav" data-value="p16-nav">
        <button
          type="button"
          className="lv-btn"
          onClick={() => {
            setPlaying(false);
            goStage(stage - 1);
          }}
          disabled={stage === 1}
          data-control="p16-back"
        >
          ← Previous stage
        </button>
        <ol className="p21-steps" aria-label="Stages of the forward pass" data-own-arrows>
          {STAGE16_SHORT.map((name, i) => (
            <li key={name}>
              <button
                type="button"
                aria-current={stage === i + 1 ? 'step' : undefined}
                aria-label={`Stage ${i + 1}: ${STAGE16[i]}`}
                className={`p21-step${stage === i + 1 ? ' p21-step-on' : ''}${i + 1 <= reached && stage !== i + 1 ? ' p21-step-done' : ''}`}
                disabled={i + 1 > reached}
                onClick={() => {
                  setPlaying(false);
                  goStage(i + 1);
                }}
                data-control={`p16-stage:${i + 1}`}
              >
                {i + 1} · {name}
              </button>
            </li>
          ))}
        </ol>
        <button
          type="button"
          className="lv-btn lv-btn-primary"
          onClick={() => {
            setPlaying(false);
            goStage(stage + 1);
          }}
          disabled={stage === LAST}
          data-control="p16-step"
        >
          Step forward →
        </button>
      </div>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <NetworkFigure
            key={`${id}-${stage}-${run}`}
            trace={t}
            selection={inspect ? sel : stage === 2 && shown ? { kind: 'neuron', id: hid } : null}
            onSelect={(s) => {
              if (inspect) setSel(s);
              else if (stage === 2 && s?.kind === 'neuron' && s.id !== 'Out') setHid(s.id);
            }}
            show={figure.show}
            flow={figure.flow}
            flowLabels
            flowMs={TRAVEL_MS}
            stageFocus={figure.stageFocus}
            edgeActive={figure.edgeActive}
            edgeLabel={figure.edgeLabel}
          />
        </div>
        <div>
          <div className="p21-controls" data-value="p16-controls">
            {stage === LAST ? null : playing ? (
              <button
                type="button"
                className="lv-btn"
                onClick={() => setPlaying(false)}
                data-control="p16-pause"
              >
                ❚❚ Pause
              </button>
            ) : (
              <button
                type="button"
                className="lv-btn"
                onClick={() => setPlaying(true)}
                data-control="p16-play"
              >
                ▶ {stage === 1 && reached === 1 ? 'Play' : 'Resume'}
              </button>
            )}
            <button
              type="button"
              className="lv-btn"
              aria-pressed={inspect}
              onClick={() => {
                setPlaying(false);
                setInspect((v) => !v);
              }}
              data-control="p16-inspect"
            >
              Inspect
            </button>
            <button type="button" className="lv-btn" onClick={replay} data-control="p16-replay">
              ↻ Replay
            </button>
            <button type="button" className="lv-btn" onClick={restart} data-control="p16-restart">
              ⟲ Restart example
            </button>
          </div>
          <div className="p21-stagepanel" aria-live="polite" data-value="p16-stage" data-stage={stage}>
            <p className="p21-stagepanel-title">
              <strong>
                Stage {stage} of {LAST} · {STAGE16[stage - 1]}
              </strong>
              {playing && <span className="p21-playing"> · playing</span>}
            </p>
            {panel[stage]}
          </div>
          {inspect && (
            <div className="p21-inspect" data-value="p16-inspect">
              <p className="p21-inspect-title">
                <strong>Inspector</strong> (playback paused): select any neuron or connection.
              </p>
              {inspected}
            </div>
          )}
        </div>
      </div>
      {stage === LAST && (
        <div className="p21-reveal" data-value="p16-end">
          <p>
            Four inputs, three hidden neurons, one output neuron: each neuron does the same small computation,
            and the outputs of one layer become the inputs of the next. Together they reach a decision that
            one neuron alone could not: this network classifies all eight emails correctly.
          </p>
          <p className="p21-question">
            <strong>
              How does the arrangement of neurons and layers affect what a network can represent?
            </strong>
          </p>
          <p className="p21-hint">
            That is the question of{' '}
            <a href={href.page22()} data-control="go-page-2-2">
              Page 2.2 · Understanding Network Architecture
            </a>
            .
          </p>
        </div>
      )}
    </div>
  );
}
