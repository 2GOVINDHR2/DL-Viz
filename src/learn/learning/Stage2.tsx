/**
 * Learning phase · How Neural Networks Learn · Stage 2: Gradients and Backpropagation (ADR-121). Ten slides in
 * the shared passage shell, under the stage bar, continuing Stage 1's experiment: the same houses and the same loss.
 *
 * 1–3   Section 1 (`section1.tsx`, ADR-123): nudging w or b; ΔMSE/Δw and ∂MSE/∂w; the gradient as a tangent's slope.
 * 4–5   Section 2 (`section2.tsx`, ADR-123): a photo editor's two steps; the chain x → a → L (a = 2x, L = a²).
 * 6     The chain rule on x → a → L, with the equation itself as the control.
 * 7     A 2–2–1 network: select a weight, follow its effect forward to the prediction and the loss.
 * 8     A 2–2–2–1 network (`section4.tsx`, ADR-124): one path for a second-layer weight, then a first-layer weight's
 *       two paths followed one at a time, and why their contributions add.
 * 9     Backpropagation (`section5.tsx`, ADR-125): the forward pass layer by layer, then the backward pass as four
 *       calculation stages ending in all ten weight gradients.
 * 10    Tracing one weight's gradient (`section6.tsx`, ADR-125): Section 5's finished network, any weight, any path,
 *       any term; then the question that leads to Stage 3. (The former "Putting it together" slide was removed.)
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
import { introChain, weightInfo } from './chain';
import { EquationExplain, InteractiveEquation, selectionMarks, type EqSel } from './equation';
import { HOUSES, useNet } from './experiment';
import { f3, lakh, num } from './format';
import { traceHouse } from './gradients';
import { Closing } from './Stage1';
import { Guide, type Step } from './guide';
import { S1Nudge, S2Graph, S2Rate } from './section1';
import { S3Chain, S3Photo } from './section2';
import { S6Paths } from './section4';
import { S5Backprop } from './section5';
import { S6Inspect } from './section6';
import { StageBar } from './StageBar';
import { HouseLine, HousePicker, NetDrawing, forwardPath, withWeight } from './netdraw';
import './learning.css';

/* ================================================================== shared pieces */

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

/* ================================================================== the stage */

export const SECTIONS = [
  'Gradients on a single neuron',
  'The chain rule',
  'A 2–2–1 network',
  'A deeper network: 2–2–2–1',
  'Backpropagation',
  'Tracing one weight’s gradient',
];

export const PASSAGES: Passage[] = [
  { title: 'Nudging one parameter', group: 1, Body: S1Nudge },
  { title: 'From parameter changes to rate of change', group: 1, Body: S2Rate },
  { title: 'Understanding the gradient visually', group: 1, Body: S2Graph },
  { title: 'An interactive photo editor', group: 2, Body: S3Photo },
  { title: 'A mathematical chain of effects', group: 2, Body: S3Chain },
  { title: 'The chain rule, step by step', group: 2, Body: S4 },
  { title: 'Following a weight through a 2–2–1 network', group: 3, Body: S5 },
  { title: 'Paths through a 2–2–2–1 network', group: 4, Body: S6Paths },
  { title: 'Backpropagation, step by step', group: 5, Body: S5Backprop },
  { title: 'Tracing one weight’s gradient', group: 6, Body: S6Inspect },
];

export function LearningStage2({ passage }: { passage: number }) {
  if (PASSAGES.length !== LEARNING_STAGE2_PASSAGES) throw new Error('Stage 2 must have 10 passages');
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
