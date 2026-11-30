/**
 * Page 2.1, Component 3 · Multiple neurons working together (Passages 12–16). One fixed 4–3–1 network throughout.
 * Every value drawn (inputs, hidden outputs, what each connection carries, the final score) comes from one engine
 * forward pass (`networkTrace`); the prediction comes from the threshold.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { classify, networkTrace, type NeuronTrace } from './compute';
import { EMAILS, FEATURES, MAIN, NETWORK, THRESHOLD, byId } from './data';
import {
  LabelText,
  Line,
  NetworkFigure,
  PredictionPair,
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
          onClick={() => setNet(true)}
          data-control="p12-network"
        >
          Add more neurons
        </button>
      ) : (
        <p className="p21-note" aria-live="polite" data-value="p12-note">
          {name === 'Out'
            ? 'Out, the output neuron, receives the outputs of H1, H2 and H3 and gives the final score.'
            : name
              ? `${name} receives all four inputs and sends its own output to the output neuron.`
              : 'Point at, tap or select a neuron to see its connections.'}
        </p>
      )}
    </div>
  );
}

/** Passage 13: three hidden neurons, same inputs, different weights and biases, different outputs. */
export function P13() {
  const t = useMemo(() => networkTrace(MAIN.x), []);
  const [id, setId] = useState<'H1' | 'H2' | 'H3'>('H1');
  const j = hIndex(id);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        All three hidden neurons receive the same four inputs from our email, but each has its own weights and
        bias. Choose a neuron to compare.
      </p>
      <p className="p21-hint" data-value="p13-params-note">
        These weights and biases were set by hand for this example. How a network finds its own is a later
        topic.
      </p>
      <div className="p21-emails" role="radiogroup" aria-label="Hidden neurons" data-own-arrows>
        {HID.map((h) => (
          <button
            key={h}
            type="button"
            role="radio"
            aria-checked={h === id}
            className="p21-email-pick"
            onClick={() => setId(h)}
            data-control={`p13-neuron:${h}`}
          >
            <span className="p21-pick-from">{h}</span>
            <span className="p21-pick-subject">output {num.score(t.hidden[hIndex(h)].score)}</span>
          </button>
        ))}
      </div>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <NetworkFigure
            trace={t}
            selection={{ kind: 'neuron', id }}
            onSelect={(s) => s?.kind === 'neuron' && s.id !== 'Out' && setId(s.id)}
            show={{ inputs: true, hidden: true }}
          />
        </div>
        <div>
          <p className="p21-note">
            <strong>{id}</strong>: weights {NETWORK.hidden[j].w.map(num.param).join(', ')}; bias{' '}
            {num.param(NETWORK.hidden[j].b)}.
          </p>
          <NeuronCalc t={t.hidden[j]} inputs={FEATURES.map((f) => f.glyph)} name={id} />
          <ul className="p21-bars" aria-label="The three hidden outputs" data-value="p13-bars">
            {HID.map((h, k) => (
              <li key={h} className={h === id ? 'p21-bar-on' : ''}>
                <span>{h}</span>
                <span className="p21-bar">
                  <span style={{ width: `${t.hidden[k].score * 100}%` }} />
                </span>
                <span className="p21-num">{num.score(t.hidden[k].score)}</span>
              </li>
            ))}
          </ul>
          <p className="p21-takeaway">
            <strong>Takeaway.</strong> Different neurons respond differently to the same information, because
            each performs its own computation.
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
      <div
        data-no-swipe
        onMouseOver={(e) => {
          const l = (e.target as Element).closest('[data-layer]')?.getAttribute('data-layer');
          if (l) setSel({ kind: 'layer', id: l as 'input' | 'hidden' | 'output' });
        }}
      >
        <NetworkFigure trace={t} layers selection={sel} onSelect={(s) => s?.kind === 'layer' && setSel(s)} />
      </div>
      <p className="p21-note" aria-live="polite" data-value="p15-role">
        {layer ? LAYER_TEXT[layer] : 'Select a layer.'}
      </p>
    </div>
  );
}

const STAGE16 = [
  'The four inputs',
  'The hidden neurons compute',
  'The hidden outputs',
  'Passed to the output neuron',
  'The final score',
  'The classification',
];

/** Passage 16: the whole forward pass, one stage at a time, on any email. */
export function P16() {
  const [id, setId] = useState(MAIN.id);
  const e = byId(id);
  const t = useMemo(() => networkTrace(e.x), [e]);
  const [stage, setStage] = useState(1);
  const [inspect, setInspect] = useState(false);
  const [sel, setSel] = useState<NetSelection>(null);
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  const stop = () => {
    if (timer.current) clearInterval(timer.current);
    timer.current = null;
    setPlaying(false);
  };
  useEffect(() => stop, []);
  const replay = () => {
    stop();
    setStage(1);
    setPlaying(true);
    timer.current = setInterval(
      () =>
        setStage((s) => {
          if (s >= 6) {
            stop();
            return 6;
          }
          return s + 1;
        }),
      reduced ? 700 : 1100,
    );
  };
  const predicted = classify(t.output.score);
  const detail: Record<number, React.ReactNode> = {
    1: (
      <>
        Inputs from {e.from}’s email: ({t.x.map(num.input).join(', ')}) for{' '}
        {FEATURES.map((f) => f.glyph).join(', ')}.
      </>
    ),
    2: (
      <>
        {HID.map((h, j) => (
          <span key={h} className="p21-block">
            {h}: z = {t.hidden[j].contributions.map(num.sum).join(' + ')} + ({num.param(t.hidden[j].b)}) ={' '}
            {num.sum(t.hidden[j].z)}
          </span>
        ))}
      </>
    ),
    3: (
      <>
        Hidden outputs (sigmoid of each z):{' '}
        {HID.map((h, j) => `${h} = ${num.score(t.hidden[j].score)}`).join(', ')}.
      </>
    ),
    4: (
      <>
        Out receives exactly these three values: ({t.output.x.map(num.score).join(', ')}), and weighs them by{' '}
        {NETWORK.output.w.map(num.param).join(', ')}.
      </>
    ),
    5: (
      <>
        Out: z ≈ {t.output.contributions.map(num.score).join(' + ')} + ({num.param(t.output.b)}) ≈{' '}
        {num.sum(t.output.z)}; score = sigmoid(z) = {num.score(t.output.score)}.
      </>
    ),
    6: (
      <>
        Score {num.score(t.output.score)} is {t.output.score >= THRESHOLD ? 'at or above' : 'below'} the
        threshold {num.score(THRESHOLD)}: predicted <LabelText label={predicted} />.
      </>
    ),
  };
  return (
    <div className="p21-body">
      <p className="p21-lede">Follow the whole network as it processes an email, one stage at a time.</p>
      <div className="p21-emails" role="radiogroup" aria-label="Emails" data-own-arrows>
        {EMAILS.map((m) => (
          <button
            key={m.id}
            type="button"
            role="radio"
            aria-checked={m.id === id}
            className="p21-email-pick"
            onClick={() => {
              stop();
              setId(m.id);
              setStage(1);
            }}
            data-control={`p16-email:${m.id}`}
          >
            <span className="p21-pick-from">{m.from}</span>
          </button>
        ))}
      </div>
      <ol className="p21-steps" aria-label="Stages of the forward pass" data-own-arrows>
        {STAGE16.map((s, i) => (
          <li key={s}>
            <button
              type="button"
              aria-current={stage === i + 1 ? 'step' : undefined}
              className={`p21-step${stage === i + 1 ? ' p21-step-on' : ''}${stage > i + 1 ? ' p21-step-done' : ''}`}
              disabled={i + 1 > stage}
              onClick={() => {
                stop();
                setStage(i + 1);
              }}
              data-control={`p16-stage:${i + 1}`}
            >
              {i + 1} · {s}
            </button>
          </li>
        ))}
      </ol>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <NetworkFigure
            trace={t}
            selection={sel}
            onSelect={setSel}
            show={{ inputs: stage >= 1, hidden: stage >= 3, output: stage >= 5 }}
            flow={stage === 2 ? 'in' : stage === 4 ? 'out' : null}
            stageFocus={stage <= 1 ? 'inputs' : stage <= 3 ? 'hidden' : 'output'}
            key={`${id}-${stage}`}
          />
        </div>
        <div>
          <p className="p21-line" aria-live="polite" data-value="p16-stage" data-stage={stage}>
            <strong>
              Stage {stage} · {STAGE16[stage - 1]}.
            </strong>{' '}
            {detail[stage]}
          </p>
          <div className="lv-row">
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              onClick={() => setStage((s) => Math.min(6, s + 1))}
              disabled={stage === 6 || playing}
              data-control="p16-step"
            >
              Step forward →
            </button>
            <button
              type="button"
              className="lv-btn"
              aria-pressed={inspect}
              onClick={() => setInspect((v) => !v)}
              data-control="p16-inspect"
            >
              Inspect
            </button>
            <button type="button" className="lv-btn" onClick={replay} data-control="p16-replay">
              ↻ Replay
            </button>
          </div>
          {inspect && (
            <div className="p21-inspect" data-value="p16-inspect">
              {sel?.kind === 'neuron' && sel.id !== 'Out' && stage >= 3 ? (
                <NeuronCalc
                  t={t.hidden[hIndex(sel.id)]}
                  inputs={FEATURES.map((f) => f.glyph)}
                  name={sel.id}
                />
              ) : sel?.kind === 'neuron' && sel.id === 'Out' && stage >= 5 ? (
                <NeuronCalc t={t.output} inputs={[...HID]} name="Out" />
              ) : sel?.kind === 'edge' && !sel.from.startsWith('x') && stage >= 3 ? (
                <p>
                  {sel.from} → Out carries {num.score(t.hidden[hIndex(sel.from)].score)}.
                </p>
              ) : (
                <p>
                  Select a neuron or a connection in the network to inspect it (its values appear once that
                  stage is reached).
                </p>
              )}
            </div>
          )}
          {stage === 6 && <PredictionPair predicted={predicted} actual={e.actual} />}
        </div>
      </div>
      {stage === 6 && (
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
          <p className="p21-hint">That is the question of Page 2.2 · Understanding Network Architecture.</p>
        </div>
      )}
    </div>
  );
}
