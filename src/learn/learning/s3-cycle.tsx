/**
 * Stage 3, Section 3 — Inside a complete learning iteration (ADR-132). One continuous, guided animation of one
 * iteration of training on the 2–2–2–1 network, with the equations of each phase kept in view and selectable:
 *
 *   A  Forward propagation, neuron by neuron (z = Σ w·a + b, a = σ(z)), then the loss over the three houses.
 *   B  Backpropagation, from the loss towards the inputs, in four stages; Stage 2's interactive chain-rule equation
 *      and derivation panel for every factor; the weight and bias gradients averaged over the houses.
 *   C  Gradient descent: θ_new = θ_old − η ∂L/∂θ for every weight and bias; the network takes the new values.
 *   D  Forward propagation again with the updated parameters; the new loss; before and after compared.
 *
 * Start, pause, resume, replay, step back and forward, jump to a phase; select a neuron, a connection or a factor of
 * the equation in view at any time (the animation pauses). Every number is the engine's: the forward and backward
 * values are `traceAll` (one engine pass per house), the update is the engine's training iteration
 * (`firstUpdate` → `Trainer`), and the after-values are an engine pass on the updated parameters.
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { backChains, type BackStep, type Chain, type Sym, type Term } from './chain';
import { DerivationPanel, D } from './derive';
import { InteractiveEquation, selectionMarks, type EqSel } from './equation';
import { HOUSES, NODES, type Layer } from './experiment';
import type { Trace } from './gradients';
import { HousePicker } from './netdraw';
import { ETA, evaluate, firstUpdate, houseGrad, param, valueOf } from './s3-runs';
import { fx, paramMarks } from './s3common';
import { UpdateEquation, UpdateExplain, type UpdKey } from './s3-ui';
import { Change, LiveNet, Tex, tn, tp } from './s3viz';

/* ================================================================== the timeline */

type Phase = 'A' | 'B' | 'C' | 'D';
interface Beat {
  phase: Phase;
  kind: 'layers' | 'neuron' | 'loss' | 'back' | 'rule' | 'apply' | 'compare';
  n?: string;
  stage?: 1 | 2 | 3 | 4;
  title: string;
  ms: number;
  /** The animation pauses when this beat ends. */
  hold?: boolean;
}
const NEURONS = ['H1', 'H2', 'G1', 'G2', 'Out'];
const forward = (phase: Phase): Beat[] =>
  NEURONS.map((n) => ({ phase, kind: 'neuron', n, title: `Neuron ${n}`, ms: 5000 }));
export const BEATS: Beat[] = [
  { phase: 'A', kind: 'layers', title: 'The network and its layers', ms: 3500 },
  ...forward('A'),
  { phase: 'A', kind: 'loss', title: 'The loss over the three houses', ms: 4000, hold: true },
  { phase: 'B', kind: 'back', stage: 1, title: 'Loss → output', ms: 4500 },
  { phase: 'B', kind: 'back', stage: 2, title: 'Output → second hidden layer', ms: 4500 },
  { phase: 'B', kind: 'back', stage: 3, title: 'Second → first hidden layer', ms: 4500 },
  { phase: 'B', kind: 'back', stage: 4, title: 'Weight and bias gradients', ms: 5000, hold: true },
  { phase: 'C', kind: 'rule', title: 'The update rule and the learning rate', ms: 5000 },
  { phase: 'C', kind: 'apply', title: 'Every weight and bias updated', ms: 5000, hold: true },
  ...forward('D'),
  { phase: 'D', kind: 'loss', title: 'The new loss', ms: 4000 },
  { phase: 'D', kind: 'compare', title: 'Before and after the update', ms: 4000, hold: true },
];
export const PHASES: { id: Phase; name: string }[] = [
  { id: 'A', name: 'Forward propagation' },
  { id: 'B', name: 'Backpropagation' },
  { id: 'C', name: 'Gradient descent' },
  { id: 'D', name: 'Forward pass again' },
];
/** Sub-steps of a neuron's beat: weights, values travelling, products, sum and bias, activation. */
const SUBS = 5;

/* ================================================================== the network's structure */

const LAYER_IDS = NODES.n2221; // [['A','R'], ['H1','H2'], ['G1','G2'], ['Out']]
const layerOf = (n: string) => LAYER_IDS.findIndex((x) => x.includes(n));
const srcsOf = (n: string) => LAYER_IDS[layerOf(n) - 1];
const inEdges = (n: string) => srcsOf(n).map((s) => `${s}-${n}`);
/** Neurons whose values are known after the forward pass has reached neuron k (inputs first). */
const knownUpTo = (k: number) => [...LAYER_IDS[0], ...NEURONS.slice(0, k)];

/** A neuron's forward computation from the engine's trace. */
function neuronVals(n: string, layers: Layer[], t: Trace) {
  const l = layerOf(n);
  const j = LAYER_IDS[l].indexOf(n);
  const srcs = srcsOf(n);
  const ins = l === 1 ? t.x : t.layers[l - 2].a;
  const w = layers[l - 1].w[j];
  return {
    srcs,
    w,
    ins,
    prods: w.map((x, i) => x * ins[i]),
    b: layers[l - 1].b[j],
    z: t.layers[l - 1].z[j],
    a: t.layers[l - 1].a[j],
    out: n === 'Out',
  };
}

const tx = (n: string) => `\\text{${n}}`;
const srcSym = (s: string) => (s === 'A' || s === 'R' ? `x_{${tx(s)}}` : `a_{${tx(s)}}`);

/* ================================================================== A, D: one neuron's equation */

function NeuronEquation({
  n,
  layers,
  t,
  sub,
  sel,
  onSel,
}: {
  n: string;
  layers: Layer[];
  t: Trace;
  sub: number;
  sel: string | null;
  onSel: (k: string) => void;
}) {
  const v = neuronVals(n, layers, t);
  const zName = v.out ? '\\hat y' : `z_{${tx(n)}}`;
  const B = (k: string, tex: string, value: string | null, label: string) => (
    <span className="s3-ueq-f">
      <button
        type="button"
        className="eq-sym s3-ueq-b"
        aria-pressed={sel === k}
        aria-label={label}
        onClick={() => onSel(k)}
        data-control={`s35-nf:${k}`}
      >
        <Tex tex={tex} />
      </button>
      <span className="eq-val" data-value={`s35-nv-${k}`}>
        {value ?? '·'}
      </span>
    </span>
  );
  return (
    <div
      className="eq s3-ueq s3-neq"
      role="group"
      aria-label={`Forward computation of ${n}`}
      data-equation="s35-n"
    >
      <div className="eq-line">
        {B('z', zName, sub >= 3 ? fx(v.z) : null, `Weighted sum of ${n}`)}
        <span className="eq-op">=</span>
        {v.srcs.map((s, i) => (
          <span key={s} className="eq-term">
            {i > 0 && <span className="eq-op">+</span>}
            {B(
              `t:${s}`,
              `w_{${tx(s)}\\to ${tx(n)}}\\,${srcSym(s)}`,
              sub >= 2 ? `${fx(v.w[i], 2)}×${fx(v.ins[i], 2)}` : null,
              `Contribution of ${s}`,
            )}
          </span>
        ))}
        <span className="eq-op">+</span>
        {B('b', `b_{${tx(n)}}`, sub >= 3 ? fx(v.b, 2) : null, `Bias of ${n}`)}
      </div>
      <div className="eq-line">
        {v.out ? (
          <span className="s3-neq-note">The output neuron has no activation: the prediction is ŷ = z.</span>
        ) : (
          <>
            {B('a', `a_{${tx(n)}}`, sub >= 4 ? fx(v.a) : null, `Output of ${n}`)}
            <span className="eq-op">=</span>
            {B('sig', `\\sigma(z_{${tx(n)}})`, sub >= 4 ? `σ(${fx(v.z)})` : null, 'The sigmoid activation')}
          </>
        )}
      </div>
    </div>
  );
}

function NeuronExplain({ n, layers, t, sel }: { n: string; layers: Layer[]; t: Trace; sel: string | null }) {
  const v = neuronVals(n, layers, t);
  const z = v.out ? '\\hat y' : `z_{${tx(n)}}`;
  let title = '';
  let tex = '';
  let note: ReactNode = null;
  if (!sel) {
    return (
      <div className="eq-explain eq-explain-empty" data-value="s35-explain">
        Select any part of {n}’s equation, or a neuron or connection on the network.
      </div>
    );
  }
  if (sel.startsWith('t:')) {
    const s = sel.slice(2);
    const i = v.srcs.indexOf(s);
    title = `${s}’s contribution to ${n}`;
    tex = `w_{${tx(s)}\\to ${tx(n)}}\\,${srcSym(s)} = ${tp(v.w[i])}\\times ${tp(v.ins[i])} = ${tn(v.prods[i])}`;
    note = `The value from ${s} travels along the connection and is multiplied by its weight.`;
  } else if (sel === 'b') {
    title = `${n}’s bias`;
    tex = `b_{${tx(n)}} = ${tn(v.b)}`;
    note = 'Added after the weighted inputs: it shifts the weighted sum.';
  } else if (sel === 'z') {
    title = v.out ? 'The prediction (weighted sum of the output neuron)' : `${n}’s weighted sum`;
    tex = `${z} = ${v.prods.map((p) => tp(p)).join(' + ')} + ${tp(v.b)} = ${tn(v.z)}`;
    note = 'The contributions added together, plus the bias.';
  } else if (sel === 'sig') {
    title = 'The sigmoid activation';
    tex = `\\sigma(z) = \\frac{1}{1+e^{-z}}:\\quad \\sigma(${tn(v.z)}) = \\frac{1}{1+e^{${tn(-v.z)}}} = ${tn(v.a)}`;
    note = 'Squashes the weighted sum into a value between 0 and 1.';
  } else if (sel === 'a') {
    title = `${n}’s output`;
    tex = `a_{${tx(n)}} = ${tn(v.a)}`;
    note = `Passed on to ${layerOf(n) === 1 ? 'G1 and G2' : 'the output neuron'}.`;
  }
  return (
    <div className="eq-explain" aria-live="polite" data-value="s35-explain" data-kind={sel}>
      <p className="eq-explain-title">{title}</p>
      <Tex block tex={tex} name="s35-explain-math" />
      <p className="p21-hint">{note}</p>
    </div>
  );
}

/* ================================================================== A, D: the loss over the houses */

function LossEquation({
  preds,
  sel,
  onSel,
  name,
}: {
  preds: number[];
  sel: number | null;
  onSel: (i: number) => void;
  name: string;
}) {
  const ys = HOUSES.map((h) => h.actual);
  const ls = preds.map((p, i) => (p - ys[i]) ** 2);
  const L = ls.reduce((a, b) => a + b, 0) / 3;
  return (
    <>
      <div
        className="eq s3-ueq"
        role="group"
        aria-label="The loss over the three houses"
        data-equation={name}
      >
        <div className="eq-line">
          <Tex tex="L = \tfrac13\big[" />
          {HOUSES.map((h, i) => (
            <span key={h.id} className="eq-term">
              {i > 0 && <span className="eq-op">+</span>}
              <span className="s3-ueq-f">
                <button
                  type="button"
                  className="eq-sym s3-ueq-b"
                  aria-pressed={sel === i}
                  aria-label={`House ${i + 1}, ${h.area} m²`}
                  onClick={() => onSel(i)}
                  data-control={`${name}-h:${i}`}
                >
                  <Tex tex={`(\\hat y_{${i + 1}} - y_{${i + 1}})^2`} />
                </button>
                <span className="eq-val">{fx(ls[i])}</span>
              </span>
            </span>
          ))}
          <Tex tex="\big]" />
          <span className="eq-op">=</span>
          <strong className="s3-neq-res" data-value={`${name}-L`}>
            {fx(L)}
          </strong>
        </div>
      </div>
      {sel !== null && (
        <div className="eq-explain" aria-live="polite" data-value={`${name}-explain`}>
          <p className="eq-explain-title">
            House {sel + 1}: {HOUSES[sel].area} m², {HOUSES[sel].rooms} rooms
          </p>
          <Tex
            block
            tex={`(\\hat y_{${sel + 1}} - y_{${sel + 1}})^2 = (${tn(preds[sel])} - ${ys[sel]})^2 = ${tn(preds[sel] - ys[sel])}^2 = ${tn(ls[sel])}`}
          />
          <p className="p21-hint">
            The engine runs the same forward pass for each house; the network shows this house now.
          </p>
        </div>
      )}
    </>
  );
}

/* ================================================================== B: bias gradients as a chain */

/** ∂L/∂b = ∂L/∂z · ∂z/∂b with ∂z/∂b = 1, built from the backward step that calculated ∂L/∂z (one house). */
export function biasChain(steps: BackStep[], n: string): Chain {
  const src = steps.find((s) => s.id === (n === 'Out' ? 'dyhat' : `dz-${n}`))!;
  const den = src.chain.lhs.den;
  const b: Sym = { id: `b_${n}`, text: 'b', sub: n, meaning: `the bias of ${n}`, marks: [n] };
  const g: Term = {
    key: `grad:${src.id}`,
    num: src.chain.lhs.num,
    den,
    expr: '',
    uses: '',
    formula: '',
    value: src.engine,
    meaning: 'A gradient already calculated earlier in the backward pass.',
    marks: [n],
    kind: 'grad',
    at: n,
    from: src.id,
  };
  const one: Term = {
    key: `${den.id}/db`,
    num: den,
    den: b,
    expr: n === 'Out' ? 'ŷ = Σ w·a + b' : `z = Σ w·a + b (${n})`,
    uses: 'nothing: the bias is added once',
    formula: '1',
    value: 1,
    meaning: 'How much the weighted sum changes when the bias changes slightly: by exactly as much.',
    marks: [n],
    kind: 'bias',
    at: n,
  };
  return {
    lhs: {
      num: src.chain.lhs.num,
      den: b,
      meaning: `How much this house’s loss changes when ${n}’s bias changes.`,
    },
    rows: [{ label: '', terms: [g, one], product: src.engine }],
    total: src.engine,
  };
}

const STAGE_STEPS: Record<1 | 2 | 3, string[]> = {
  1: ['dyhat'],
  2: ['da-G1', 'dz-G1', 'da-G2', 'dz-G2'],
  3: ['da-H1', 'dz-H1', 'da-H2', 'dz-H2'],
};
/** Neurons whose ∂L/∂z is known after backward stage s. */
const backKnown = (s: number) => (s >= 3 ? ['G1', 'G2', 'H1', 'H2'] : s >= 2 ? ['G1', 'G2'] : []);
/** Connections carrying gradients back after stage s. */
const backEdges = (s: number) => [
  'Out-L',
  ...(s >= 2 ? ['G1-Out', 'G2-Out'] : []),
  ...(s >= 3 ? ['H1-G1', 'H2-G1', 'H1-G2', 'H2-G2'] : []),
  ...(s >= 4 ? ['A-H1', 'R-H1', 'A-H2', 'R-H2'] : []),
];

/* ================================================================== the slide */

export function S5Cycle() {
  const [beat, setBeat] = useState(0);
  const [sub, setSub] = useState(SUBS - 1);
  const [playing, setPlaying] = useState(false);
  const [started, setStarted] = useState(false);
  const [held, setHeld] = useState(false);
  const [house, setHouse] = useState(0);
  // Selections: a forward factor (neuron + factor), a loss term, a backward equation (step + factor), a parameter.
  const [fn, setFn] = useState<string>('H1');
  const [ff, setFf] = useState<string | null>(null);
  const [lsel, setLsel] = useState<number | null>(null);
  const [bstep, setBstep] = useState<string>('dyhat');
  const [bsel, setBsel] = useState<EqSel>('lhs');
  const [pid, setPid] = useState('w:A-H1');
  const [ukey, setUkey] = useState<UpdKey>('grad');
  const [showAfter, setShowAfter] = useState(true);

  const b = BEATS[beat];
  const it = firstUpdate(ETA);
  const before = it.before as Layer[];
  const after = it.after as Layer[];
  const ev0 = useMemo(() => evaluate(before), [before]);
  const ev1 = useMemo(() => evaluate(after), [after]);
  const t0 = ev0.traces[house];
  const t1 = ev1.traces[house];
  const steps = useMemo(() => backChains('n2221', before, t0), [before, t0]);

  /** Enter a beat: the selections follow it. */
  const enter = (k: number, s = SUBS - 1) => {
    const x = BEATS[k];
    setBeat(k);
    setSub(x.kind === 'neuron' ? s : SUBS - 1);
    setHeld(false);
    if (x.kind === 'neuron') {
      setFn(x.n!);
      setFf(null);
    }
    if (x.kind === 'loss') setLsel(null);
    if (x.kind === 'back') {
      setBstep(x.stage! < 4 ? STAGE_STEPS[x.stage as 1 | 2 | 3][0] : 'w-A-H1');
      setBsel('lhs');
    }
    if (x.kind === 'rule') setUkey('grad');
    if (x.kind === 'apply') setUkey('new');
    if (x.kind === 'compare') setShowAfter(true);
  };

  // The animation: sub-steps of a neuron's beat, then the next beat; it pauses where a beat says so.
  useEffect(() => {
    if (!playing || held) return;
    const subs = b.kind === 'neuron' ? SUBS : 1;
    const id = window.setTimeout(() => {
      if (b.kind === 'neuron' && sub < SUBS - 1) {
        // The explanation follows the animation: the products, then the sum and bias, then the activation.
        const n = b.n!;
        const next = sub + 1;
        setSub(next);
        setFn(n);
        setFf(
          next === 2
            ? `t:${srcsOf(n)[0]}`
            : next === 3
              ? 'z'
              : next === 4
                ? n === 'Out'
                  ? 'z'
                  : 'sig'
                : null,
        );
      } else if (b.hold || beat === BEATS.length - 1) {
        setHeld(true);
        setPlaying(false);
      } else enter(beat + 1, 0);
    }, b.ms / subs);
    return () => window.clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, held, beat, sub]);

  const play = () => {
    if (!started) {
      setStarted(true);
      enter(0, 0);
      setPlaying(true);
      return;
    }
    if (playing) {
      setPlaying(false);
      return;
    }
    if (held && beat < BEATS.length - 1) enter(beat + 1, 0);
    else if (held) return;
    setPlaying(true);
  };
  const replay = () => {
    setStarted(true);
    enter(0, 0);
    setPlaying(true);
  };
  const go = (k: number) => {
    setPlaying(false);
    setStarted(true);
    enter(Math.max(0, Math.min(BEATS.length - 1, k)));
  };
  const pause = () => setPlaying(false);

  /* ------------------------------------------------ what the network shows */
  const inD = b.phase === 'D';
  const updated = b.phase === 'D' || b.kind === 'apply' || (b.kind === 'compare' && showAfter);
  const layers = updated ? after : before;
  const tr = updated ? t1 : t0;
  const ev = updated ? ev1 : ev0;
  const k = b.kind === 'neuron' ? NEURONS.indexOf(b.n!) : -1;
  let reveal: string[] | undefined;
  let highlight: string[] | undefined;
  let flow: number | null = null;
  let flowOnly: string[] | undefined;
  let flowReverse = false;
  let backward: string[] | undefined;
  let notes: Record<string, string | undefined> | undefined;
  let mode: 'weight' | 'grad' | 'change' = 'weight';
  if (b.kind === 'layers') reveal = knownUpTo(0);
  if (b.kind === 'neuron') {
    reveal = [...knownUpTo(k), ...(sub >= 4 ? [b.n!] : [])];
    const n = fn;
    highlight = [n, ...srcsOf(n), ...inEdges(n)];
    if (sub >= 1 && sub <= 2 && fn === b.n) {
      flow = layerOf(n) - 1;
      flowOnly = inEdges(n);
    }
  }
  if (b.kind === 'loss') reveal = [...knownUpTo(5), 'L'];
  if (b.kind === 'back') {
    const s = b.stage!;
    backward = backEdges(s);
    flow = s === 1 ? 3 : s === 2 ? 2 : s === 3 ? 1 : 0;
    flowReverse = true;
    notes = Object.fromEntries(
      backKnown(s).map((n) => {
        const st = steps.find((x) => x.id === `dz-${n}`)!;
        return [n, `∂z ${fx(st.engine)}`];
      }),
    );
    notes.Out = `∂ŷ ${fx(t0.dyhat)}`;
    if (s === 4) mode = 'grad';
  }
  if (b.kind === 'rule') mode = 'grad';
  if (b.kind === 'apply') mode = 'change';

  // Selection on the network.
  const pickNet = (id: string) => {
    pause();
    const p = param(id);
    if (b.kind === 'neuron' || b.kind === 'layers') {
      if (b.kind === 'layers') go(1 + NEURONS.indexOf(p.to));
      setFn(p.to);
      setFf(p.kind === 'w' ? `t:${p.from}` : 'b');
    } else if (b.kind === 'back') {
      if (b.stage === 4) {
        setBstep(p.kind === 'w' ? `w-${p.from}-${p.to}` : `b-${p.to}`);
        setBsel('lhs');
      } else {
        const want = p.kind === 'b' ? `dz-${p.to}` : null;
        if (want && STAGE_STEPS[b.stage as 1 | 2 | 3].includes(want)) {
          setBstep(want);
          setBsel('lhs');
        }
      }
    } else if (b.kind === 'rule' || b.kind === 'apply') {
      setPid(id);
    }
  };
  // The parameter or neuron the panel refers to (for the network's selection outline).
  let netSel: string | null = null;
  if (b.kind === 'neuron' && ff)
    netSel = ff === 'b' ? `b:${fn}` : ff.startsWith('t:') ? `w:${ff.slice(2)}-${fn}` : null;
  if (b.kind === 'back' && b.stage === 4)
    netSel = bstep.startsWith('w-')
      ? `w:${bstep.slice(2)}`
      : bstep.startsWith('b-')
        ? `b:${bstep.slice(2)}`
        : null;
  if (b.kind === 'rule' || b.kind === 'apply') netSel = pid;

  /* ------------------------------------------------ the backward equation in view */
  const chain: Chain | null =
    b.kind === 'back'
      ? bstep.startsWith('b-')
        ? biasChain(steps, bstep.slice(2))
        : (steps.find((x) => x.id === bstep)?.chain ?? null)
      : null;
  const stepEngine = bstep.startsWith('b-')
    ? houseGrad(t0, param(`b:${bstep.slice(2)}`))
    : steps.find((x) => x.id === bstep)?.engine;
  const gp =
    b.kind === 'back' && b.stage === 4
      ? param(bstep.startsWith('w-') ? `w:${bstep.slice(2)}` : `b:${bstep.slice(2)}`)
      : null;
  if (chain && bsel) {
    const extra = selectionMarks(chain, bsel) ?? [];
    highlight = [...new Set([...(highlight ?? []), ...extra, ...(gp ? paramMarks(gp) : [])])];
  }

  const p = param(pid);
  const pb = valueOf(p, it.before);
  const pg = valueOf(p, it.grads);
  const pa = valueOf(p, it.after);
  if (b.kind === 'rule' || b.kind === 'apply')
    highlight = [...paramMarks(p), ...(ukey === 'grad' ? ['L'] : [])];

  const phaseIx = PHASES.findIndex((x) => x.id === b.phase);
  const inPhase = BEATS.filter((x) => x.phase === b.phase);
  const status = `${b.phase} · ${PHASES[phaseIx].name} — ${b.title} (${inPhase.indexOf(b) + 1} of ${inPhase.length})`;

  /* ------------------------------------------------ the math panel */
  let math: ReactNode = null;
  if (b.kind === 'layers')
    math = (
      <div className="s3-phase" data-value="s35-layers">
        <p className="s3-phase-title">Each neuron computes</p>
        <Tex
          block
          tex={`z_j = \\sum_i w_{ij}\\,a_i + b_j \\qquad a_j = \\sigma(z_j) = \\frac{1}{1+e^{-z_j}}`}
        />
        <dl className="s3-kv s3-kv-wide">
          <dt>Input</dt>
          <dd>A = area ÷ 100, R = rooms</dd>
          <dt>Hidden 1, Hidden 2</dt>
          <dd>two sigmoid neurons each</dd>
          <dt>Output</dt>
          <dd>no activation: ŷ = z</dd>
        </dl>
      </div>
    );
  else if (b.kind === 'neuron')
    math = (
      <>
        <NeuronEquation
          n={fn}
          layers={layers}
          t={tr}
          sub={fn === b.n ? sub : SUBS - 1}
          sel={ff}
          onSel={(x) => {
            pause();
            setFf(x);
          }}
        />
        <NeuronExplain n={fn} layers={layers} t={tr} sel={ff} />
      </>
    );
  else if (b.kind === 'loss')
    math = (
      <>
        <LossEquation
          preds={ev.preds}
          sel={lsel}
          onSel={(i) => {
            pause();
            setLsel(i);
            setHouse(i);
          }}
          name={inD ? 's35-loss1' : 's35-loss0'}
        />
        {inD && (
          <p className="lr-math" data-value="s35-dL">
            L: <Change a={ev0.mse} b={ev1.mse} />
          </p>
        )}
      </>
    );
  else if (b.kind === 'back' && chain)
    math = (
      <>
        <p className="s3-chip-line" data-value="s35-house-note">
          Chain rule for the {HOUSES[house].area} m² house (L here is its own (ŷ − y)²).
          {b.stage === 4 && ' Select any connection (a weight) or neuron (a bias).'}
        </p>
        {b.stage! < 4 && (
          <div
            className="lr-s5-earlier"
            role="group"
            aria-label="Gradients of this stage"
            data-value="s35-steps"
          >
            {STAGE_STEPS[b.stage as 1 | 2 | 3].map((id) => {
              const st = steps.find((x) => x.id === id)!;
              return (
                <button
                  key={id}
                  type="button"
                  className="lr-step"
                  aria-pressed={bstep === id}
                  onClick={() => {
                    pause();
                    setBstep(id);
                    setBsel('lhs');
                  }}
                  data-control={`s35-step:${id}`}
                >
                  {D(st.chain.lhs.num, st.chain.lhs.den)} = {fx(st.engine)}
                </button>
              );
            })}
          </div>
        )}
        <div className="lr-eq-wrap">
          <InteractiveEquation
            chain={chain}
            sel={bsel}
            onSel={(x) => {
              pause();
              setBsel(x);
            }}
            name="s35-bp"
            fmt={(x) => fx(x)}
            label={`Chain rule for ${bstep}`}
          />
        </div>
        <DerivationPanel
          chain={chain}
          sel={bsel}
          name="s35-bp"
          steps={steps}
          engine={stepEngine}
          onOpen={undefined}
        />
        {gp && (
          <div className="s3-phase" data-value="s35-mean">
            <p className="s3-phase-title">Over the three houses: the gradient used for the update</p>
            <Tex
              block
              name="s35-mean-math"
              tex={`\\frac{\\partial L}{\\partial ${gp.kind === 'w' ? `w_{${tx(gp.from!)}\\to ${tx(gp.to)}}` : `b_{${tx(gp.to)}}`}} = \\tfrac13\\big(${ev0.traces.map((x) => tp(houseGrad(x, gp))).join(' + ')}\\big) = ${tn(valueOf(gp, it.grads))}`}
            />
          </div>
        )}
      </>
    );
  else if (b.kind === 'rule' || b.kind === 'apply')
    math = (
      <>
        <Tex
          block
          name="s35-rules"
          tex={`w_{ij}^{\\text{new}} = w_{ij}^{\\text{old}} - \\eta\\,\\frac{\\partial L}{\\partial w_{ij}} \\qquad b_j^{\\text{new}} = b_j^{\\text{old}} - \\eta\\,\\frac{\\partial L}{\\partial b_j} \\qquad \\eta = ${ETA}`}
        />
        <p className="s3-chip-line">
          {b.kind === 'rule'
            ? 'Backpropagation has calculated every gradient. Gradient descent now uses them.'
            : 'All fifteen weights and biases have moved (connections: their change). Select any one.'}
        </p>
        <UpdateEquation
          p={p}
          before={pb}
          grad={pg}
          lr={ETA}
          after={pa}
          sel={ukey}
          onSel={(x) => {
            pause();
            setUkey(x);
          }}
          name="s35-upd"
          showNew={b.kind === 'apply'}
        />
        <UpdateExplain
          p={p}
          sel={ukey}
          before={pb}
          grad={pg}
          lr={ETA}
          after={pa}
          houses={ev0.traces.map((x) => houseGrad(x, p))}
          name="s35-upd"
        />
      </>
    );
  else if (b.kind === 'compare')
    math = (
      <>
        <table className="lv-table lv-small" data-value="s35-compare">
          <thead>
            <tr>
              <th scope="col">House</th>
              <th scope="col" className="num">
                target y
              </th>
              <th scope="col" className="num">
                ŷ before
              </th>
              <th scope="col" className="num">
                ŷ after
              </th>
            </tr>
          </thead>
          <tbody>
            {HOUSES.map((h, i) => (
              <tr key={h.id}>
                <th scope="row">{h.area} m²</th>
                <td className="num">{h.actual}</td>
                <td className="num">{fx(ev0.preds[i], 2)}</td>
                <td className="num" data-value={`s35-y1-${i}`}>
                  {fx(ev1.preds[i], 2)}
                </td>
              </tr>
            ))}
            <tr>
              <th scope="row">L</th>
              <td />
              <td className="num">{fx(ev0.mse)}</td>
              <td className="num" data-value="s35-L1">
                {fx(ev1.mse)}
              </td>
            </tr>
          </tbody>
        </table>
        <p className="p21-hint" data-value="s35-verdict">
          {ev1.mse < ev0.mse
            ? `One update lowered the loss from ${fx(ev0.mse)} to ${fx(ev1.mse)}. Training repeats this iteration many times.`
            : `This update raised the loss from ${fx(ev0.mse)} to ${fx(ev1.mse)}: it can happen when the learning rate is too large.`}
        </p>
        <Tex
          block
          name="s35-cycle"
          tex={`\\boxed{\\text{Forward pass}\\rightarrow\\text{Loss}\\rightarrow\\text{Backpropagation}\\rightarrow\\text{Gradient descent}\\rightarrow\\text{Forward pass again}}`}
        />
      </>
    );

  return (
    <div className="p21-body">
      <div className="s3-cycle-bar" role="group" aria-label="Animation controls">
        <button
          type="button"
          className="lv-btn lv-btn-primary p22-btn-sm"
          onClick={play}
          aria-pressed={playing}
          disabled={held && beat === BEATS.length - 1 && !playing}
          data-control="s35-play"
        >
          {playing ? '❚❚ Pause' : !started ? '▶ Start' : '▶ Resume'}
        </button>
        <button type="button" className="lv-btn p22-btn-sm" onClick={replay} data-control="s35-replay">
          ↺ Replay
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => go(beat - 1)}
          disabled={beat === 0}
          data-control="s35-back"
        >
          ← Step
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => go(beat + 1)}
          disabled={beat === BEATS.length - 1}
          data-control="s35-next"
        >
          Step →
        </button>
        <span className="s3-cycle-phases" role="group" aria-label="Phases">
          {PHASES.map((x) => (
            <button
              key={x.id}
              type="button"
              className="lv-btn p22-btn-sm s3-phase-btn"
              aria-pressed={b.phase === x.id}
              onClick={() => go(BEATS.findIndex((y) => y.phase === x.id))}
              data-control={`s35-phase:${x.id}`}
            >
              {x.id} · {x.name}
            </button>
          ))}
        </span>
      </div>
      <p className="s3-cycle-status" data-value="s35-status" aria-live="polite">
        {status}
      </p>
      <div className="s3-stage s3-stage-cycle">
        <div>
          <LiveNet
            name="s35-net"
            layers={layers}
            prev={before}
            mode={mode}
            grads={it.grads}
            trace={tr}
            upTo={4}
            lossText={fx(ev.mse)}
            reveal={reveal}
            highlight={highlight}
            flow={flow}
            flowOnly={flowOnly}
            flowReverse={flowReverse}
            flowLabel={(f) =>
              flowReverse ? undefined : reveal?.includes(f) ? fx(neuronOut(f, tr), 2) : undefined
            }
            backward={backward}
            notes={notes}
            sel={netSel}
            onSel={pickNet}
            height={340}
            label={`${status}. The network for the ${HOUSES[house].area} m² house${updated ? ', with the updated parameters' : ''}.`}
          />
          <div className="s3-row">
            <HousePicker value={house} set={setHouse} name="s35" />
            {b.kind === 'compare' && (
              <span className="lv-row" role="group" aria-label="Network shown">
                <button
                  type="button"
                  className="lv-btn p22-btn-sm"
                  aria-pressed={!showAfter}
                  onClick={() => setShowAfter(false)}
                  data-control="s35-show:before"
                >
                  Original
                </button>
                <button
                  type="button"
                  className="lv-btn p22-btn-sm"
                  aria-pressed={showAfter}
                  onClick={() => setShowAfter(true)}
                  data-control="s35-show:after"
                >
                  Updated
                </button>
              </span>
            )}
          </div>
        </div>
        <div className="s3-aside s3-math" data-value="s35-math" data-beat={beat}>
          {math}
        </div>
      </div>
      <ol className="s3-timeline" aria-label="The iteration">
        {PHASES.map((x, i) => (
          <li key={x.id} data-state={i < phaseIx ? 'done' : i === phaseIx ? 'now' : undefined}>
            {x.id} {x.name}
          </li>
        ))}
      </ol>
    </div>
  );
}

/** A node's forward value on a trace (inputs and neurons). */
function neuronOut(n: string, t: Trace): number {
  const l = layerOf(n);
  const j = LAYER_IDS[l].indexOf(n);
  return l === 0 ? t.x[j] : t.layers[l - 1].a[j];
}
