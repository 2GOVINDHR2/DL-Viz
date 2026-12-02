/**
 * Learning phase · How Neural Networks Learn · Stage 2: Gradients and Backpropagation (ADR-121). Eleven slides in
 * the shared passage shell, under the stage bar, continuing Stage 1's experiment: the same houses and the same loss.
 *
 * 1–3   Section 1 (`section1.tsx`, ADR-123): nudging w or b; ΔMSE/Δw and ∂MSE/∂w; the gradient as a tangent's slope.
 * 4–5   Section 2 (`section2.tsx`, ADR-123): a photo editor's two steps; the chain x → a → L (a = 2x, L = a²).
 * 6     The chain rule on x → a → L, with the equation itself as the control.
 * 7     A 2–2–1 network: select a weight, follow its effect forward to the prediction and the loss.
 * 8     A 2–2–2–1 network: a first-layer weight reaches the loss along two paths, a second-layer weight along one.
 * 9     Backpropagation, step by step from the loss back to the first layer.
 * 10    One weight's gradient, written out as an interactive chain-rule equation.
 * 11    Forward pass, loss, backward pass and every weight's gradient over the three houses.
 *
 * Every number comes from the engine (`gradients.ts`) or is a chain-rule term built from the engine's forward values
 * (`chain.ts`); the unit tests check that the terms multiply out to the engine's own gradients. Nothing on these
 * slides changes a parameter: nudges are tried on copies, and the shared parameters are only read.
 */
import { useMemo, useState } from 'react';
import { PassagePage, type Passage } from '../passages/PassagePage';
import '../page22/page22.css';
import '../page23/page23.css';
import { LayeredNet, type NetLayer } from '../page22/viz';
import { href, LEARNING_STAGE2_PASSAGES } from '../router';
import { allWeights, chainMarks, introChain, weightChain, weightInfo, type Chain } from './chain';
import { EquationExplain, InteractiveEquation, selectionMarks, type EqSel } from './equation';
import { HOUSES, NODES, useNet, type House, type Layer, type NetId } from './experiment';
import { f3, lakh, num } from './format';
import { datasetGradients, traceHouse, type Trace } from './gradients';
import { Closing } from './Stage1';
import { Guide, type Step } from './guide';
import { S1Nudge, S2Graph, S2Rate } from './section1';
import { S3Chain, S3Photo } from './section2';
import { StageBar } from './StageBar';
import './learning.css';

/* ================================================================== shared pieces */

const LAYER_NAMES: Record<NetId, string[]> = {
  n221: ['Input', 'Hidden', 'Output', 'Loss'],
  n2221: ['Input', 'Hidden 1', 'Hidden 2', 'Output', 'Loss'],
};
/** A network's layers as drawn: its neurons, then the loss as a box. */
const drawn = (id: NetId): NetLayer[] =>
  [...NODES[id], ['L']].map((ids, l) => ({ name: LAYER_NAMES[id][l], ids }));

/** The forward values written on the drawing: inputs, neuron outputs, the prediction and the loss. */
function forwardValues(id: NetId, t: Trace): Record<string, string> {
  const v: Record<string, string> = {};
  NODES[id].forEach((ids, l) =>
    ids.forEach((n, j) => (v[n] = l === 0 ? lakh(t.x[j]) : f3(t.layers[l - 1].a[j]))),
  );
  v.Out = f3(t.yhat);
  v.L = f3(t.loss);
  return v;
}

const weightOf = (id: NetId, layers: Layer[]) => (from: string, to: string) =>
  to === 'L' ? null : weightInfo(id, layers, from, to).w;

function HousePicker({ value, set, name }: { value: number; set: (i: number) => void; name: string }) {
  return (
    <div className="lv-row lr-houses-pick" role="group" aria-label="House" data-no-swipe>
      <span className="lr-pick-label">House:</span>
      {HOUSES.map((h, i) => (
        <button
          key={h.id}
          type="button"
          className="lv-btn p22-btn-sm"
          aria-pressed={value === i}
          onClick={() => set(i)}
          data-control={`${name}-house:${i}`}
        >
          {h.area} m² · {h.rooms} rooms
        </button>
      ))}
    </div>
  );
}

/** The house's facts as the network sees them. */
function HouseLine({ h }: { h: House }) {
  return (
    <p className="p21-hint" data-value="house-line">
      House: {h.area} m², {h.rooms} rooms, sold for ₹{h.actual} lakh. Inputs: A = area ÷ 100 ={' '}
      {lakh(h.area / 100)}, R = rooms = {h.rooms}. Target y = {h.actual}.
    </p>
  );
}

/** A copy of the layers with one weight changed (never stored: Stage 2 changes no parameter). */
function withWeight(layers: Layer[], layer: number, j: number, i: number, w: number): Layer[] {
  return layers.map((l, k) => ({
    ...l,
    w: l.w.map((row, jj) => row.map((v, ii) => (k === layer && jj === j && ii === i ? w : v))),
  }));
}

function NetDrawing({
  id,
  layers,
  t,
  label,
  selectedEdge = null,
  onSelectEdge,
  highlight,
  backward,
  notes,
  edgeLabel,
  height = 330,
  hideValues = false,
}: {
  id: NetId;
  layers: Layer[];
  t: Trace;
  label: string;
  selectedEdge?: string | null;
  onSelectEdge?: (from: string, to: string) => void;
  highlight?: string[];
  backward?: string[];
  notes?: Record<string, string | undefined>;
  edgeLabel?: (from: string, to: string) => string | null;
  height?: number;
  /** Leave the neurons' values out (before the forward pass has been run). */
  hideValues?: boolean;
}) {
  const w = weightOf(id, layers);
  return (
    <div className={`lr-net lr-net-${id}`} data-no-swipe>
      <LayeredNet
        label={label}
        layers={drawn(id)}
        values={hideValues ? {} : forwardValues(id, t)}
        boxIds={['L']}
        edgeLabel={edgeLabel ?? ((f, to) => (to === 'L' ? null : lakh(w(f, to)!)))}
        selectedEdge={selectedEdge}
        onSelectEdge={onSelectEdge ? (f, to) => to !== 'L' && onSelectEdge(f, to) : undefined}
        edgeName={(f, to) =>
          to === 'L' ? 'Prediction to loss (not a weight)' : `Weight ${f} to ${to}, ${lakh(w(f, to)!)}`
        }
        highlight={highlight}
        backward={backward}
        notes={notes}
        height={height}
        maxGap={notes ? 112 : 92}
      />
    </div>
  );
}

/** Every connection and node from a weight forward to the loss (the forward path of its effect). */
function forwardPath(id: NetId, from: string, to: string): string[] {
  const out = new Set<string>([from, to, `${from}-${to}`]);
  const L = NODES[id];
  const walk = (n: string) => {
    const l = L.findIndex((ids) => ids.includes(n));
    if (l === L.length - 1) {
      out.add(`${n}-L`);
      out.add('L');
      return;
    }
    for (const next of L[l + 1]) {
      out.add(`${n}-${next}`);
      out.add(next);
      walk(next);
    }
  };
  walk(to);
  return [...out];
}

/** A path written out: the weight's source and destination, the neurons named in the row's label, Out, L. */
const pathText = ([from, to]: [string, string], label: string) =>
  [
    from,
    to,
    ...(label ? label.replace('through ', '').split(', ') : []),
    ...(to === 'Out' ? [] : ['Out']),
    'L',
  ].join(' → ');

const sgn = (v: number) => (v > 0 ? `+${f3(v)}` : f3(v));

/* ================================================================== Section 2: the chain rule */

const INTRO = introChain(3);

const INTRO_LAYERS: NetLayer[] = [
  { name: 'Input', ids: ['x'] },
  { name: 'Intermediate', ids: ['a'] },
  { name: 'Loss', ids: ['L'] },
];

function IntroGraph({ highlight, x = INTRO.x, label }: { highlight?: string[]; x?: number; label: string }) {
  const a = 2 * x;
  return (
    <div className="lr-small-net lr-chain-net" data-no-swipe>
      <LayeredNet
        label={label}
        layers={INTRO_LAYERS}
        values={{ x: num(x), a: num(a), L: num(a * a) }}
        boxIds={['L']}
        edgeLabel={(f) => (f === 'x' ? 'a = 2x' : 'L = a²')}
        highlight={highlight}
        height={170}
      />
    </div>
  );
}

/** Slide 4: the chain rule, with the equation as the control. */
function S4() {
  const { chain } = INTRO;
  const [sel, setSel] = useState<EqSel>(null);
  const [seen, setSeen] = useState<Set<string>>(new Set());
  const pick = (k: string) => {
    setSel(k);
    setSeen(new Set(seen).add(k));
  };
  const steps: Step[] = [
    { text: 'Select the intermediate variable a in the equation.', done: seen.has('sym:a') },
    {
      text: <>Select the fraction bar of ∂L/∂a: how the loss L depends on a.</>,
      done: seen.has('term:0:0'),
    },
    {
      text: 'Now inspect how the output a depends on the original input x: select the bar of ∂a/∂x.',
      done: seen.has('term:0:1'),
    },
    {
      text: 'Combine both local derivatives to determine how x influences the final loss: select the bar of ∂L/∂x.',
      done: seen.has('lhs'),
    },
  ];
  const marks = selectionMarks(chain, sel);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The <strong>chain rule</strong>: when x affects L only through a, the derivative of L with respect to
        x is the product of the two local derivatives. Every symbol and every fraction bar below can be
        selected.
      </p>
      <div className="p21-two">
        <div className="p21-side" data-no-swipe>
          <InteractiveEquation
            chain={chain}
            sel={sel}
            onSel={pick}
            name="s4"
            label="The chain rule: dL by dx equals dL by da times da by dx"
            revealed={(k) => seen.has(k)}
            fmt={num}
          />
          <p className="p21-hint">
            Select a symbol to see what it stands for; select a fraction bar to see that derivative. A number
            appears under a derivative once you have inspected it.
          </p>
          <EquationExplain
            chain={chain}
            sel={sel}
            name="s4"
            fmt={num}
            empty={<p>Start with step 1: select a in the equation.</p>}
          />
        </div>
        <div className="p21-side">
          <IntroGraph
            label={`x to a to L${marks ? `; highlighted: ${marks.join(', ')}` : ''}`}
            highlight={marks}
          />
          <Guide name="s4" steps={steps} />
          {seen.has('lhs') && (
            <Closing>
              ∂L/∂x = ∂L/∂a × ∂a/∂x = 12 × 2 = 24: when x changes slightly, L changes about 24 times as much
              (the 0.01 nudge on the previous slide raised L by about 0.24). Each local derivative needs only
              one step of the chain and the value computed there in the forward pass.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== Section 3: a 2–2–1 network */

/** Slide 5: a weight's effect, followed forward to the prediction and the loss. */
function S5() {
  const layers = useNet('n221');
  const [house, setHouse] = useState(0);
  const [edge, setEdge] = useState<[string, string] | null>(null);
  const [delta, setDelta] = useState(0);
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const h = HOUSES[house];
  const t = useMemo(() => traceHouse(layers, h), [layers, h]);
  const info = edge ? weightInfo('n221', layers, edge[0], edge[1]) : null;
  const tried = useMemo(
    () =>
      info && delta !== 0
        ? traceHouse(withWeight(layers, info.layer, info.j, info.i, info.w + delta), h)
        : null,
    [info, delta, layers, h],
  );
  const select = (f: string, to: string) => {
    setEdge([f, to]);
    setDelta(0);
    setPicked(new Set(picked).add(to === 'Out' ? 'out' : 'hidden'));
  };
  const src =
    info &&
    (info.layer === 0
      ? `input ${edge![0]} = ${lakh(t.x[info.i])}`
      : `${edge![0]}’s output a = ${f3(t.layers[0].a[info.i])}`);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        A hidden layer: inputs A (area) and R (rooms), two sigmoid hidden neurons, a linear output that
        predicts the price ŷ, and the loss L = (ŷ − y)² for one house. Select a connection to follow its
        weight.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <HousePicker value={house} set={setHouse} name="s5" />
          <NetDrawing
            id="n221"
            layers={layers}
            t={t}
            label={`2–2–1 network for the ${h.area} m² house: prediction ${f3(t.yhat)}, loss ${f3(t.loss)}`}
            selectedEdge={edge ? `${edge[0]}-${edge[1]}` : null}
            onSelectEdge={select}
            highlight={edge ? forwardPath('n221', edge[0], edge[1]) : undefined}
          />
          <HouseLine h={h} />
        </div>
        <div className="p21-side">
          <Guide
            name="s5"
            steps={[
              {
                text: 'Select a weight going into a hidden neuron (from A or R).',
                done: picked.has('hidden'),
              },
              {
                text: 'Select a weight going into the output neuron (from H1 or H2).',
                done: picked.has('out'),
              },
              {
                text: 'Change the selected weight slightly and watch the prediction and the loss.',
                done: delta !== 0,
              },
            ]}
          />
          {!info ? (
            <p className="p21-note">Select a connection in the network.</p>
          ) : (
            <div className="lr-weight" aria-live="polite" data-value="s5-weight">
              <p className="eq-explain-title">
                Weight {edge![0]} → {edge![1]} = {lakh(info.w)}
              </p>
              <ul className="lr-notes">
                <li>
                  Source: {src}. Destination:{' '}
                  {edge![1] === 'Out' ? 'the output neuron, the prediction ŷ' : `hidden neuron ${edge![1]}`}.
                </li>
                <li data-value="s5-path">
                  Forward path:{' '}
                  {edge![1] === 'Out'
                    ? `${edge![0]} → Out (ŷ = ${f3(t.yhat)}) → L = ${f3(t.loss)}`
                    : `${edge![0]} → ${edge![1]} (a = ${f3(t.layers[0].a[info.j])}) → Out (ŷ = ${f3(t.yhat)}) → L = ${f3(t.loss)}`}
                  .
                </li>
                <li>
                  It multiplies its source’s value: {lakh(info.w)} ×{' '}
                  {info.layer === 0 ? lakh(t.x[info.i]) : f3(t.layers[0].a[info.i])} ={' '}
                  {f3(info.w * (info.layer === 0 ? t.x[info.i] : t.layers[0].a[info.i]))}, part of{' '}
                  {edge![1] === 'Out'
                    ? 'the prediction'
                    : `${edge![1]}’s pre-activation z = ${f3(t.layers[0].z[info.j])}`}
                  .
                </li>
              </ul>
              <div className="lv-row">
                {[-0.1, 0.1].map((dd) => (
                  <button
                    key={dd}
                    type="button"
                    className="lv-btn p22-btn-sm"
                    aria-pressed={delta === dd}
                    onClick={() => setDelta(dd)}
                    data-control={`s5-try:${dd}`}
                  >
                    Try {lakh(info.w + dd)} ({dd > 0 ? '+' : '−'}0.1)
                  </button>
                ))}
                <button
                  type="button"
                  className="lv-btn p22-btn-sm"
                  onClick={() => setDelta(0)}
                  disabled={delta === 0}
                  data-control="s5-restore"
                >
                  ↺ Restore {lakh(info.w)}
                </button>
              </div>
              {tried && (
                <p className="p21-note" data-value="s5-effect">
                  With {lakh(info.w + delta)}: prediction {f3(t.yhat)} → {f3(tried.yhat)} (
                  {sgn(tried.yhat - t.yhat)}), loss {f3(t.loss)} → {f3(tried.loss)} (
                  {sgn(tried.loss - t.loss)}). The change travelled along the highlighted path. (Tried only:
                  the network’s weight is still {lakh(info.w)}.)
                </p>
              )}
            </div>
          )}
          {picked.has('hidden') && picked.has('out') && (
            <Closing>
              A weight into the output neuron reaches the loss in two steps; a weight into a hidden neuron
              needs one more: through its hidden neuron, then the output. Each step is a link in a chain.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== Section 4: a 2–2–2–1 network */

/** Slide 6: paths to the loss in a deeper network, and the chain-rule terms along them. */
function S6() {
  const layers = useNet('n2221');
  const t = useMemo(() => traceHouse(layers, HOUSES[0]), [layers]);
  const [edge, setEdge] = useState<[string, string] | null>(null);
  const [shown, setShown] = useState(1);
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [sel, setSel] = useState<EqSel>(null);
  const info = edge ? weightInfo('n2221', layers, edge[0], edge[1]) : null;
  const chain = useMemo(
    () => (edge ? weightChain('n2221', layers, t, edge[0], edge[1]) : null),
    [edge, layers, t],
  );
  const n = chain ? chain.rows[0].terms.length : 0;
  const partial: Chain | null = chain && {
    ...chain,
    rows: chain.rows.map((r) => ({ ...r, terms: r.terms.slice(0, shown) })),
  };
  const select = (f: string, to: string) => {
    setEdge([f, to]);
    setShown(1);
    setSel(null);
    const li = weightInfo('n2221', layers, f, to).layer;
    setPicked(new Set(picked).add(li));
  };
  const marks =
    partial && sel
      ? selectionMarks(partial, sel, edge![0])
      : edge
        ? forwardPath('n2221', edge[0], edge[1])
        : undefined;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        A second hidden layer (G1, G2) lengthens the chain. Compare a weight in the second layer with a weight
        in the first: how many paths lead from each to the loss?
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <NetDrawing
            id="n2221"
            layers={layers}
            t={t}
            label={`2–2–2–1 network for the 100 m² house: prediction ${f3(t.yhat)}, loss ${f3(t.loss)}`}
            selectedEdge={edge ? `${edge[0]}-${edge[1]}` : null}
            onSelectEdge={select}
            highlight={marks}
          />
          {partial && (
            <div className="lr-eq-wrap" data-no-swipe>
              <InteractiveEquation
                chain={partial}
                sel={sel}
                onSel={setSel}
                name="s6"
                label={`Chain rule for the weight ${edge![0]} to ${edge![1]}, ${shown} of ${n} terms per path`}
                complete={shown === n}
              />
            </div>
          )}
        </div>
        <div className="p21-side">
          <Guide
            name="s6"
            steps={[
              {
                text: 'Select a weight in the second layer (from H1 or H2 to G1 or G2).',
                done: picked.has(1),
              },
              { text: 'Select a weight in the first layer (from A or R to H1 or H2).', done: picked.has(0) },
              {
                text: 'Reveal its chain-rule terms one by one, from the loss backwards.',
                done: !!chain && shown === n,
              },
            ]}
          />
          {info && chain && (
            <div className="lr-weight" data-value="s6-weight">
              <p className="eq-explain-title">
                Weight {edge![0]} → {edge![1]} (
                {info.layer === 0 ? 'first layer' : info.layer === 1 ? 'second layer' : 'output layer'})
              </p>
              <p data-value="s6-paths">
                {chain.rows.length === 1
                  ? `One path to the loss: ${pathText(edge!, chain.rows[0].label)}.`
                  : `${chain.rows.length} paths to the loss: ${chain.rows
                      .map((r) => pathText(edge!, r.label))
                      .join(', and ')}. Its effect reaches the loss along both, so the chain rule adds them.`}
              </p>
              <div className="lv-row">
                <button
                  type="button"
                  className="lv-btn p22-btn-sm"
                  onClick={() => setShown(Math.min(n, shown + 1))}
                  disabled={shown >= n}
                  data-control="s6-reveal"
                >
                  Reveal the next term ({shown} of {n})
                </button>
                <button
                  type="button"
                  className="lv-btn p22-btn-sm"
                  onClick={() => setShown(n)}
                  disabled={shown >= n}
                  data-control="s6-reveal-all"
                >
                  Reveal all
                </button>
              </div>
              <p className="p21-hint">
                Each term is one step of the path, read from the loss back towards the weight. Select any
                symbol or fraction bar in the equation to see it in the network.
              </p>
              <EquationExplain chain={partial!} sel={sel} name="s6" empty={null} />
            </div>
          )}
          {picked.has(0) && picked.has(1) && (
            <Closing>
              A second-layer weight has {weightChain('n2221', layers, t, 'H1', 'G1').rows[0].terms.length}{' '}
              terms on one path; a first-layer weight has{' '}
              {weightChain('n2221', layers, t, 'A', 'H1').rows[0].terms.length} terms on each of two paths.
              The deeper the weight, the longer the chain, and the more paths it can have.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== Section 5: backpropagation */

const BP_STEPS = [
  'Forward pass done',
  'Loss → output',
  'Output → second hidden layer',
  'Second → first hidden layer',
  'Weight gradients',
];

/** Slide 7: backpropagation, step by step. */
function S7() {
  const layers = useNet('n2221');
  const [house, setHouse] = useState(0);
  const [step, setStep] = useState(0);
  const h = HOUSES[house];
  const t = useMemo(() => traceHouse(layers, h), [layers, h]);
  const [L1, L2, L3] = layers;
  const G = NODES.n2221[2];
  const H = NODES.n2221[1];
  const notes: Record<string, string | undefined> = {};
  if (step >= 1) notes.Out = `∂L/∂ŷ ${f3(t.dyhat)}`;
  if (step >= 2) G.forEach((g, k) => (notes[g] = `∂L/∂z ${f3(t.back[1].dz[k])}`));
  if (step >= 3) H.forEach((n, k) => (notes[n] = `∂L/∂z ${f3(t.back[0].dz[k])}`));
  const back = [
    ...(step >= 1 ? ['Out-L'] : []),
    ...(step >= 2 ? G.map((g) => `${g}-Out`) : []),
    ...(step >= 3 ? H.flatMap((n) => G.map((g) => `${n}-${g}`)) : []),
    ...(step >= 4 ? ['A', 'R'].flatMap((x) => H.map((n) => `${x}-${n}`)) : []),
  ];
  const aG = t.layers[1].a;
  const aH = t.layers[0].a;
  return (
    <div className="p21-body">
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <HousePicker
            value={house}
            set={(i) => {
              setHouse(i);
            }}
            name="s7"
          />
          <NetDrawing
            id="n2221"
            layers={layers}
            t={t}
            label={`Backpropagation, step ${step} of 4: ${BP_STEPS[step]}`}
            backward={back}
            notes={notes}
            height={360}
            edgeLabel={(f, to) => (to === 'L' ? null : lakh(weightInfo('n2221', layers, f, to).w))}
          />
          <div className="lr-dirs">
            <p className="lr-dir lr-dir-fwd" data-value="s7-forward">
              <strong>Forward pass →</strong> inputs to prediction to loss. Computes each neuron’s value
              (written above it).
            </p>
            <p className="lr-dir lr-dir-back" data-value="s7-backward">
              <strong>← Backward pass</strong> loss back to the first layer (dashed). Computes how the loss
              depends on each value (written below it), then on each weight.
            </p>
          </div>
        </div>
        <div className="p21-side">
          <p className="lr-definition" data-value="s7-definition">
            <strong>Backpropagation</strong> is the process of calculating gradients for the network’s
            parameters by propagating information about the loss backwards through the network using the chain
            rule.
          </p>
          <ol className="lr-bp-steps" aria-label="Backward steps">
            {BP_STEPS.map((s, i) => (
              <li
                key={s}
                className={i === step ? 'lr-guide-now' : i < step ? 'lr-guide-done' : 'lr-guide-later'}
                data-step={i}
              >
                {s}
              </li>
            ))}
          </ol>
          <div className="lv-row" data-no-swipe>
            <button
              type="button"
              className="lv-btn"
              onClick={() => setStep(Math.max(0, step - 1))}
              disabled={step === 0}
              data-control="s7-back"
            >
              ← Previous step
            </button>
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              onClick={() => setStep(Math.min(4, step + 1))}
              disabled={step === 4}
              data-control="s7-step"
            >
              {step === 0 ? 'Start the backward pass' : 'Next backward step'} →
            </button>
          </div>
          <div className="lr-bp-calc" aria-live="polite" data-value="s7-calc" data-step={step}>
            {step === 0 && (
              <p>
                The forward pass has given every neuron’s value, the prediction ŷ = {f3(t.yhat)} and the loss
                L = {f3(t.loss)}. The backward pass starts at the loss.
              </p>
            )}
            {step === 1 && (
              <>
                <p>How the loss depends on the prediction:</p>
                <p className="eq-calc" data-value="s7-dyhat">
                  ∂L/∂ŷ = 2(ŷ − y) = 2 × ({f3(t.yhat)} − {h.actual}) = <strong>{f3(t.dyhat)}</strong>
                </p>
                <p className="p21-hint">
                  The output neuron has no activation, so this is also ∂L/∂z for the output.
                </p>
              </>
            )}
            {step === 2 && (
              <>
                <p>Back through the output’s weights, then each G neuron’s sigmoid:</p>
                {G.map((g, k) => (
                  <div key={g} className="lr-bp-neuron" data-value={`s7-${g}`}>
                    <p className="eq-calc">
                      ∂L/∂a<sub>{g}</sub> = ∂L/∂ŷ × w({g}→Out) = {f3(t.dyhat)} × {lakh(L3.w[0][k])} ={' '}
                      {f3(t.back[2].dIn[k])}
                    </p>
                    <p className="eq-calc">
                      ∂L/∂z<sub>{g}</sub> = ∂L/∂a × a(1 − a) = {f3(t.back[2].dIn[k])} × {f3(aG[k])} × (1 −{' '}
                      {f3(aG[k])}) = <strong>{f3(t.back[1].dz[k])}</strong>
                    </p>
                  </div>
                ))}
              </>
            )}
            {step === 3 && (
              <>
                <p>
                  Each H neuron feeds both G neurons, so what comes back from both is added, then its sigmoid:
                </p>
                {H.map((n, k) => (
                  <div key={n} className="lr-bp-neuron" data-value={`s7-${n}`}>
                    <p className="eq-calc">
                      ∂L/∂a<sub>{n}</sub> ={' '}
                      {G.map((_, q) => `${f3(t.back[1].dz[q])} × ${lakh(L2.w[q][k])}`).join(' + ')} ={' '}
                      {f3(t.back[1].dIn[k])}
                    </p>
                    <p className="eq-calc">
                      ∂L/∂z<sub>{n}</sub> = {f3(t.back[1].dIn[k])} × {f3(aH[k])} × (1 − {f3(aH[k])}) ={' '}
                      <strong>{f3(t.back[0].dz[k])}</strong>
                    </p>
                  </div>
                ))}
                <p className="p21-hint">
                  The terms are ∂L/∂z of G1 and G2 times the weights from {H.join(' and ')} to them.
                </p>
              </>
            )}
            {step === 4 && (
              <>
                <p>
                  A weight’s gradient is the ∂L/∂z of the neuron it feeds, times the value it multiplies:
                  ∂L/∂w(i→j) = ∂L/∂z<sub>j</sub> × value<sub>i</sub>. (A bias’s gradient is ∂L/∂z itself.)
                </p>
                <table className="p21-table lr-houses lr-grad-table" data-value="s7-weights">
                  <thead>
                    <tr>
                      <th scope="col">Weight</th>
                      <th scope="col">∂L/∂z × value</th>
                      <th scope="col">∂L/∂w</th>
                    </tr>
                  </thead>
                  <tbody>
                    {allWeights('n2221').map(([f, to]) => {
                      const wi = weightInfo('n2221', layers, f, to);
                      const dz = wi.layer === 2 ? t.dyhat : t.back[wi.layer].dz[wi.j];
                      const v = wi.layer === 0 ? t.x[wi.i] : t.layers[wi.layer - 1].a[wi.i];
                      return (
                        <tr key={`${f}-${to}`} data-weight={`${f}-${to}`}>
                          <th scope="row">
                            {f} → {to}
                          </th>
                          <td>
                            {f3(dz)} × {f3(v)}
                          </td>
                          <td data-value={`s7-dw-${f}-${to}`}>{f3(t.back[wi.layer].dw[wi.j][wi.i])}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                <Closing>
                  One backward pass gave the gradient of the loss for every weight, reusing each neuron’s
                  ∂L/∂z instead of recomputing every path. The weights themselves have not changed (
                  {L1.w[0][0]} for A → H1, as before).
                </Closing>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

/* ================================================================== Section 6: one weight's gradient */

/** Slide 8: trace one weight's gradient as an interactive equation. */
function S8() {
  const layers = useNet('n2221');
  const [house, setHouse] = useState(0);
  const [edge, setEdge] = useState<[string, string]>(['A', 'H1']);
  const [sel, setSel] = useState<EqSel>(null);
  const [seen, setSeen] = useState<Set<string>>(new Set());
  const [weights, setWeights] = useState<Set<string>>(new Set());
  const h = HOUSES[house];
  const t = useMemo(() => traceHouse(layers, h), [layers, h]);
  const chain = useMemo(() => weightChain('n2221', layers, t, edge[0], edge[1]), [layers, t, edge]);
  const info = weightInfo('n2221', layers, edge[0], edge[1]);
  const engine = t.back[info.layer].dw[info.j][info.i];
  const pick = (k: string) => {
    setSel(k);
    setSeen(new Set(seen).add(k));
  };
  const terms = chain.rows.flatMap((r, ri) => r.terms.map((_, ti) => `term:${ri}:${ti}`));
  const termsSeen = terms.filter((k) => seen.has(k)).length;
  const marks = sel ? selectionMarks(chain, sel, edge[0]) : chainMarks(chain, edge[0]);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Select any weight in the network to write out its gradient with the chain rule. Every symbol and
        fraction bar in the equation is selectable, and lights up its part of the network.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <HousePicker value={house} set={setHouse} name="s8" />
          <NetDrawing
            id="n2221"
            layers={layers}
            t={t}
            label={`Gradient of the weight ${edge[0]} to ${edge[1]}`}
            selectedEdge={`${edge[0]}-${edge[1]}`}
            onSelectEdge={(f, to) => {
              setEdge([f, to]);
              setSel(null);
              setSeen(new Set());
              setWeights(new Set(weights).add(`${f}-${to}`));
            }}
            highlight={marks}
            height={300}
          />
          <div className="lr-eq-wrap">
            <InteractiveEquation
              chain={chain}
              sel={sel}
              onSel={pick}
              name="s8"
              label={`Chain rule for the weight ${edge[0]} to ${edge[1]}`}
            />
          </div>
        </div>
        <div className="p21-side">
          <Guide
            name="s8"
            steps={[
              {
                text: 'Select a weight in the network (A → H1 is selected to start).',
                done: weights.size > 0,
              },
              {
                text: `Select each fraction bar in the equation to inspect every local derivative (${termsSeen} of ${terms.length}).`,
                done: termsSeen === terms.length,
              },
              { text: 'Select the result on the left, ∂L/∂w.', done: seen.has('lhs') },
            ]}
          />
          <EquationExplain
            chain={chain}
            sel={sel}
            name="s8"
            empty={<p>Select a symbol or a fraction bar in the equation.</p>}
            resultNote={
              <p className="p21-note" data-value="s8-engine">
                The engine’s backward pass gives ∂L/∂w = {f3(engine)} for this weight and house: the same
                number.
              </p>
            }
          />
        </div>
      </div>
    </div>
  );
}

/* ================================================================== Section 7: putting it together */

/** Slide 9: forward pass, MSE, backward pass, every weight's gradient. */
function S9() {
  const layers = useNet('n2221');
  const [fwd, setFwd] = useState(false);
  const [bwd, setBwd] = useState(false);
  const [edge, setEdge] = useState<[string, string] | null>(null);
  const g = useMemo(() => datasetGradients(layers), [layers]);
  const t = g.traces[0];
  const info = edge ? weightInfo('n2221', layers, edge[0], edge[1]) : null;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Now all three houses at once: run the forward pass, read the MSE, run the backward pass, and inspect
        any weight’s gradient. The MSE is the mean of the three houses’ losses, so its gradient is the mean of
        their gradients.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <NetDrawing
            id="n2221"
            layers={layers}
            t={t}
            label="2–2–2–1 network; values shown for the 100 m² house"
            hideValues={!fwd}
            selectedEdge={edge ? `${edge[0]}-${edge[1]}` : null}
            onSelectEdge={bwd ? (f, to) => setEdge([f, to]) : undefined}
            highlight={edge ? forwardPath('n2221', edge[0], edge[1]) : undefined}
            edgeLabel={(f, to) => {
              if (to === 'L') return null;
              const wi = weightInfo('n2221', layers, f, to);
              return bwd ? `∇ ${f3(g.dw[wi.layer][wi.j][wi.i])}` : lakh(wi.w);
            }}
            height={300}
          />
          <p className="p21-hint">
            {bwd
              ? 'Connections are labelled with ∂MSE/∂w (∇). Select one to inspect it.'
              : 'Connections are labelled with their weights. Values on the neurons are for the 100 m² house.'}
          </p>
        </div>
        <div className="p21-side">
          <Guide
            name="s9"
            steps={[
              { text: 'Run the forward pass.', done: fwd },
              { text: 'Run the backward pass.', done: bwd },
              { text: 'Select a weight to inspect its gradient.', done: !!edge },
            ]}
          />
          <div className="lv-row" data-no-swipe>
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              onClick={() => setFwd(true)}
              disabled={fwd}
              data-control="s9-forward"
            >
              Run the forward pass →
            </button>
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              onClick={() => setBwd(true)}
              disabled={!fwd || bwd}
              data-control="s9-backward"
            >
              ← Run the backward pass
            </button>
          </div>
          {fwd && (
            <table className="p21-table lr-houses" data-value="s9-forward-table">
              <thead>
                <tr>
                  <th scope="col">House</th>
                  <th scope="col">Actual y</th>
                  <th scope="col">Prediction ŷ</th>
                  <th scope="col">Loss (ŷ − y)²</th>
                </tr>
              </thead>
              <tbody>
                {HOUSES.map((hh, i) => (
                  <tr key={hh.id}>
                    <th scope="row">{hh.area} m²</th>
                    <td>{hh.actual}</td>
                    <td data-value={`s9-pred-${i}`}>{f3(g.traces[i].yhat)}</td>
                    <td data-value={`s9-loss-${i}`}>{f3(g.traces[i].loss)}</td>
                  </tr>
                ))}
                <tr>
                  <th scope="row">MSE</th>
                  <td colSpan={2} />
                  <td data-value="s9-mse">
                    <strong>{f3(g.mse)} lakh²</strong>
                  </td>
                </tr>
              </tbody>
            </table>
          )}
          {info && edge && (
            <div className="lr-weight" aria-live="polite" data-value="s9-weight">
              <p className="eq-explain-title">
                Weight {edge[0]} → {edge[1]} = {lakh(info.w)} (unchanged)
              </p>
              <p className="eq-calc" data-value="s9-grad">
                ∂MSE/∂w = ({g.traces.map((tt) => f3(tt.back[info.layer].dw[info.j][info.i])).join(' + ')}) / 3
                = <strong>{f3(g.dw[info.layer][info.j][info.i])}</strong>
              </p>
              <p className="p21-hint">
                One gradient per house (from each house’s backward pass), averaged like the losses. A{' '}
                {g.dw[info.layer][info.j][info.i] < 0 ? 'negative' : 'positive'} gradient: a slight increase
                in this weight would make the MSE{' '}
                {g.dw[info.layer][info.j][info.i] < 0 ? 'decrease' : 'increase'}.
              </p>
            </div>
          )}
          {edge && (
            <>
              <Closing
                transition={
                  <>
                    We can now calculate how each weight influences the network’s loss. The next step is to
                    use these gradients to update the weights and improve the network’s predictions.
                  </>
                }
              >
                Stage 2 complete: forward pass, loss, backward pass, and a gradient for every weight.
              </Closing>
              <div className="lr-next" data-value="s9-next">
                <p className="lr-next-kicker">Next in this experiment</p>
                <p className="lr-next-title">Stage 3 · Updating Weights and Observing Learning</p>
                <p className="p21-hint">
                  It will use these gradients to change the weights and watch the loss fall. It is not
                  available yet.
                </p>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== the stage */

export const SECTIONS = [
  'Gradients on a single neuron',
  'The chain rule',
  'A 2–2–1 network',
  'A deeper network: 2–2–2–1',
  'Backpropagation',
  'Tracing one weight’s gradient',
  'Putting it together',
];

export const PASSAGES: Passage[] = [
  { title: 'Nudging one parameter', group: 1, Body: S1Nudge },
  { title: 'From parameter changes to rate of change', group: 1, Body: S2Rate },
  { title: 'Understanding the gradient visually', group: 1, Body: S2Graph },
  { title: 'An interactive photo editor', group: 2, Body: S3Photo },
  { title: 'A mathematical chain of effects', group: 2, Body: S3Chain },
  { title: 'The chain rule, step by step', group: 2, Body: S4 },
  { title: 'Following a weight through a 2–2–1 network', group: 3, Body: S5 },
  { title: 'Paths through a 2–2–2–1 network', group: 4, Body: S6 },
  { title: 'Backpropagation, step by step', group: 5, Body: S7 },
  { title: 'Tracing one weight’s gradient', group: 6, Body: S8 },
  { title: 'Putting it together', group: 7, Body: S9 },
];

export function LearningStage2({ passage }: { passage: number }) {
  if (PASSAGES.length !== LEARNING_STAGE2_PASSAGES) throw new Error('Stage 2 must have 11 passages');
  return (
    <div className="lr" data-page="learning-stage-2">
      <StageBar current={2} />
      <PassagePage
        passage={passage}
        name="Learning · How Neural Networks Learn · Stage 2: Gradients and Backpropagation"
        pageId="learning-stage-2-passages"
        groupWord="Stage 2 · Section"
        groups={SECTIONS}
        passages={PASSAGES}
        hrefFor={href.learning2}
      />
    </div>
  );
}
