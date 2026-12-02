/**
 * Stage 2, Section 5 — Backpropagation, step by step (ADR-125). One slide, in three parts, on the 2–2–2–1 network:
 *
 * 1. The forward pass, layer by layer (inputs, H, G, output, loss), played at a readable pace or stepped by hand,
 *    with each layer's weighted sums and activations written out.
 * 2. Why go backwards: forward and backward drawn differently, and what ∂ means.
 * 3. The backward pass as four calculation stages: loss → output; output → G1, G2; G → H1, H2; then all ten weight
 *    gradients, in three groups. Every calculation is a card that stays on screen, and every result stays on the
 *    network; selecting a card reopens its full derivation.
 *
 * Every number is the engine's (`traceHouse`): the backward values are read from its backward pass, and the cards
 * show how each follows from the ones before. Displayed values are rounded to three decimals; nothing is computed
 * from rounded values. The house and the completed state are handed to Section 6 (`backprop.ts`).
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { LayeredNet } from '../page22/viz';
import { backprop, useBackprop } from './backprop';
import { HOUSES, NODES, useNet, type Layer } from './experiment';
import { lakh } from './format';
import { traceHouse, type Trace } from './gradients';
import { Guide } from './guide';
import { HousePicker, drawn } from './netdraw';
import { Closing } from './Stage1';

const f3 = (v: number) => (v.toFixed(3) === '-0.000' ? '0.000' : v.toFixed(3)).replace('-', '−');
/** A value inside a sum or product: negative values in parentheses. */
const p3 = (v: number) => (v < 0 ? `(${f3(v)})` : f3(v));
const S = (n: string) => <sub>{n}</sub>;
const Hs = ['H1', 'H2'];
const Gs = ['G1', 'G2'];

/* ================================================================== the forward pass */

const FWD = ['Inputs', 'First hidden layer', 'Second hidden layer', 'Output', 'Loss'];
/** Milliseconds a layer stays on screen while the forward pass plays. */
export const FWD_MS = 2600;

function forwardText(k: number, t: Trace, layers: Layer[], y: number): ReactNode {
  const [L1, L2, L3] = layers;
  const sumLine = (ids: string[], w: number[], vals: number[], b: number, z: number) =>
    `${ids.map((_, i) => `${p3(w[i])} × ${f3(vals[i])}`).join(' + ')} + ${p3(b)} = ${f3(z)}`;
  if (k === 0)
    return (
      <>
        <p>The house enters as two numbers. They are data: nothing is computed yet.</p>
        <p className="lr-math">
          A = area ÷ 100 = {f3(t.x[0])} · R = rooms = {f3(t.x[1])}
        </p>
      </>
    );
  if (k === 1)
    return (
      <>
        <p>
          Each first-layer neuron adds up its inputs, each times its weight, plus its bias: the{' '}
          <strong>weighted sum z</strong>. The sigmoid then turns z into the neuron’s output, its{' '}
          <strong>activation a</strong>.
        </p>
        {Hs.map((h, j) => (
          <p key={h} className="lr-math" data-value={`s5-fwd-${h}`}>
            z{S(h)} = {sumLine(['A', 'R'], L1.w[j], t.x, L1.b[j], t.layers[0].z[j])} → a{S(h)} = σ(z{S(h)}) ={' '}
            <strong>{f3(t.layers[0].a[j])}</strong>
          </p>
        ))}
      </>
    );
  if (k === 2)
    return (
      <>
        <p>
          H1’s and H2’s outputs, {f3(t.layers[0].a[0])} and {f3(t.layers[0].a[1])}, are now the{' '}
          <strong>inputs</strong> of G1 and G2, which do the same calculation.
        </p>
        {Gs.map((g, j) => (
          <p key={g} className="lr-math" data-value={`s5-fwd-${g}`}>
            z{S(g)} = {sumLine(Hs, L2.w[j], t.layers[0].a, L2.b[j], t.layers[1].z[j])} → a{S(g)} = σ(z{S(g)})
            = <strong>{f3(t.layers[1].a[j])}</strong>
          </p>
        ))}
      </>
    );
  if (k === 3)
    return (
      <>
        <p>
          The output neuron adds G1’s and G2’s outputs, each times its weight, plus its bias. It has no
          activation function: a price can be any number.
        </p>
        <p className="lr-math" data-value="s5-fwd-Out">
          ŷ = {sumLine(Gs, L3.w[0], t.layers[1].a, L3.b[0], t.yhat)} → ŷ = <strong>{f3(t.yhat)}</strong>
        </p>
      </>
    );
  return (
    <>
      <p>
        The loss compares the prediction with the actual price y = {y}: the squared error. This ends the
        forward pass.
      </p>
      <p className="lr-math" data-value="s5-fwd-L">
        L = (ŷ − y)<sup>2</sup> = ({f3(t.yhat)} − {y})<sup>2</sup> = <strong>{f3(t.loss)}</strong>
      </p>
    </>
  );
}

/* ================================================================== the backward calculations */

type Phase = 'b1' | 'b2' | 'b3' | 'b4';
interface Derivation {
  what: ReactNode;
  why: ReactNode;
  relation: ReactNode;
  steps: ReactNode[];
  numbers: ReactNode;
  means: ReactNode;
  next: ReactNode;
}
export interface Item {
  id: string;
  phase: Phase;
  /** Stage 4's group: 1 input → H, 2 H → G, 3 G → Out (0: the general rule). */
  group?: number;
  title: ReactNode;
  /** Symbolic = numbers = result, on one line. */
  eq: ReactNode;
  value: number | null;
  marks: string[];
  /** A note under a neuron, or a label on a connection, once this item is calculated. */
  note?: { node: string; text: string };
  edge?: { key: string; text: string };
  back?: string[];
  d: Derivation;
}

const sigmoidSteps = (n: string): ReactNode[] => [
  <>
    The relationship is a{S(n)} = σ(z{S(n)}) = 1 / (1 + e<sup>−z</sup>): z{S(n)} is {n}’s{' '}
    <strong>pre-activation</strong> (its weighted sum plus bias), a{S(n)} its <strong>activation</strong> (its
    output). We differentiate a with respect to z.
  </>,
  <>
    Write σ(z) = (1 + e<sup>−z</sup>)<sup>−1</sup>. The power rule with the chain rule gives σ′(z) = −(1 + e
    <sup>−z</sup>)<sup>−2</sup> × (−e<sup>−z</sup>) = e<sup>−z</sup> / (1 + e<sup>−z</sup>)<sup>2</sup>.
  </>,
  <>
    Split it: e<sup>−z</sup> / (1 + e<sup>−z</sup>)<sup>2</sup> = [1 / (1 + e<sup>−z</sup>)] × [e<sup>−z</sup>{' '}
    / (1 + e<sup>−z</sup>)] = σ(z) × (1 − σ(z)).
  </>,
  <>
    Since a = σ(z), the derivative is <strong>∂a/∂z = a(1 − a)</strong>: it needs only the activation the
    forward pass already computed.
  </>,
];

export function buildItems(t: Trace, layers: Layer[]): Item[] {
  const [L1, L2, L3] = layers;
  const aH = t.layers[0].a;
  const aG = t.layers[1].a;
  const dyhat = t.dyhat;
  const daG = t.back[2].dIn;
  const dzG = t.back[1].dz;
  const daH = t.back[1].dIn;
  const dzH = t.back[0].dz;
  const items: Item[] = [];

  // Stage 1: the loss and the prediction.
  items.push({
    id: 'dyhat',
    phase: 'b1',
    title: <>∂L/∂ŷ</>,
    eq: (
      <>
        ∂L/∂ŷ = 2(ŷ − y) = 2 × ({f3(t.yhat)} − {t.y}) = <strong>{f3(dyhat)}</strong>
      </>
    ),
    value: dyhat,
    marks: ['Out', 'L', 'Out-L'],
    note: { node: 'Out', text: `∂L/∂ŷ ${f3(dyhat)}` },
    back: ['Out-L'],
    d: {
      what: (
        <>
          <strong>∂L/∂ŷ</strong>, read “the partial derivative of L with respect to ŷ”: how much the loss L
          changes when the prediction ŷ changes by a small amount. L is the loss for this house, ŷ the
          network’s prediction, and y = {t.y} the target, the actual price. L, ŷ and y are quantities with
          values ({f3(t.loss)}, {f3(t.yhat)}, {t.y}); ∂L/∂ŷ is a different thing, a rate of change.
        </>
      ),
      why: (
        <>
          Every effect on the loss passes through the prediction, so every gradient in the network starts from
          this one. It is the first link of every chain.
        </>
      ),
      relation: (
        <>
          L = (ŷ − y)<sup>2</sup>
        </>
      ),
      steps: [
        <>We differentiate L with respect to ŷ. y is a fixed number from the data, so it does not change.</>,
        <>
          The outer operation is squaring. Write u = ŷ − y, so L = u<sup>2</sup>. The power rule: the
          derivative of u<sup>2</sup> with respect to u is 2u.
        </>,
        <>
          The inner expression is u = ŷ − y. When ŷ grows by a small amount, u grows by the same amount (y
          stays put), so the derivative of u with respect to ŷ is 1.
        </>,
        <>
          The chain rule multiplies the two: ∂L/∂ŷ = 2u × 1 = <strong>2(ŷ − y)</strong>.
        </>,
      ],
      numbers: (
        <>
          2 × ({f3(t.yhat)} − {t.y}) = 2 × {p3(t.yhat - t.y)} = <strong>{f3(dyhat)}</strong>
        </>
      ),
      means: (
        <>
          {dyhat > 0
            ? 'Positive: the prediction is above the target, so a higher prediction would make the loss larger.'
            : 'Negative: the prediction is below the target, so a higher prediction would make the loss smaller.'}{' '}
          Its size grows with the error: twice the error, twice this gradient.
        </>
      ),
      next: <>Stage 2 passes this gradient back along the output’s two connections, to G1 and G2.</>,
    },
  });

  // Stage 2: the output and G1, G2.
  Gs.forEach((g, k) => {
    const w = L3.w[0][k];
    items.push({
      id: `da-${g}`,
      phase: 'b2',
      title: <>∂L/∂a{S(g)}</>,
      eq: (
        <>
          ∂L/∂a{S(g)} = ∂L/∂ŷ × w({g}→Out) = {f3(dyhat)} × {p3(w)} = <strong>{f3(daG[k])}</strong>
        </>
      ),
      value: daG[k],
      marks: [g, `${g}-Out`, 'Out'],
      back: [`${g}-Out`],
      d: {
        what: (
          <>
            <strong>∂L/∂a{S(g)}</strong>: how much the loss changes when {g}’s activation a{S(g)} (its output)
            changes slightly. The subscript names the neuron.
          </>
        ),
        why: (
          <>
            a{S(g)} reaches the loss only through the prediction ŷ. So we need how ŷ depends on a{S(g)}, then
            combine it with ∂L/∂ŷ from stage 1.
          </>
        ),
        relation: (
          <>
            ŷ = w(G1→Out)·a{S('G1')} + w(G2→Out)·a{S('G2')} + c (c: the output’s bias)
          </>
        ),
        steps: [
          <>
            Differentiate ŷ with respect to a{S(g)}. It is a <em>partial</em> derivative: the other activation
            and the bias are held fixed.
          </>,
          <>
            Only the term w({g}→Out)·a{S(g)} contains a{S(g)}. The derivative of (a constant × a{S(g)}) is the
            constant, so ∂ŷ/∂a{S(g)} = w({g}→Out) = {f3(w)}.
          </>,
          <>
            The chain rule: ∂L/∂a{S(g)} = ∂L/∂ŷ × ∂ŷ/∂a{S(g)}. Each unit of a{S(g)} moves ŷ by {f3(w)}, and
            each unit of ŷ moves L by {f3(dyhat)}, so the two rates multiply: that is why the gradient is
            multiplied by the connection’s weight.
          </>,
        ],
        numbers: (
          <>
            {f3(dyhat)} × {p3(w)} = <strong>{f3(daG[k])}</strong>
          </>
        ),
        means: (
          <>
            A slight increase in {g}’s output would {daG[k] > 0 ? 'increase' : 'decrease'} the loss, at about{' '}
            {f3(Math.abs(daG[k]))} per unit.
          </>
        ),
        next: (
          <>
            Next: cross {g}’s sigmoid, to its weighted sum z{S(g)}.
          </>
        ),
      },
    });
    items.push({
      id: `dz-${g}`,
      phase: 'b2',
      title: <>∂L/∂z{S(g)}</>,
      eq: (
        <>
          ∂L/∂z{S(g)} = ∂L/∂a{S(g)} × a{S(g)}(1 − a{S(g)}) = {f3(daG[k])} × {f3(aG[k])} × (1 − {f3(aG[k])}) ={' '}
          <strong>{f3(dzG[k])}</strong>
        </>
      ),
      value: dzG[k],
      marks: [g],
      note: { node: g, text: `∂L/∂z ${f3(dzG[k])}` },
      d: {
        what: (
          <>
            <strong>∂L/∂z{S(g)}</strong>: how much the loss changes when {g}’s weighted sum z{S(g)}, before
            the sigmoid, changes slightly.
          </>
        ),
        why: (
          <>
            The weights into {g} act on z{S(g)}, not on a{S(g)}. To reach them, and the layer before, the
            gradient must cross {g}’s activation function.
          </>
        ),
        relation: (
          <>
            a{S(g)} = σ(z{S(g)})
          </>
        ),
        steps: [
          ...sigmoidSteps(g),
          <>
            The chain rule: ∂L/∂z{S(g)} = ∂L/∂a{S(g)} × ∂a{S(g)}/∂z{S(g)}. A change in z{S(g)} first changes a
            {S(g)} (by a(1 − a) per unit), which then changes L (by ∂L/∂a per unit): the rates multiply.
          </>,
        ],
        numbers: (
          <>
            a{S(g)} = {f3(aG[k])}: {f3(daG[k])} × {f3(aG[k])} × (1 − {f3(aG[k])}) = {f3(daG[k])} ×{' '}
            {f3(aG[k] * (1 - aG[k]))} = <strong>{f3(dzG[k])}</strong>
          </>
        ),
        means: (
          <>
            The sigmoid passes on {f3(aG[k] * (1 - aG[k]))} of the change (at most 0.25), so the gradient
            shrinks from {f3(daG[k])} to {f3(dzG[k])}. This value is written under {g}.
          </>
        ),
        next: (
          <>
            Stage 3 sends it back to H1 and H2 through the weights into {g}; stage 4 uses it for those
            weights’ gradients.
          </>
        ),
      },
    });
  });

  // Stage 3: G1, G2 and H1, H2.
  Hs.forEach((h, j) => {
    const parts = Gs.map((g, q) => ({ g, q, w: L2.w[q][j], c: dzG[q] * L2.w[q][j] }));
    parts.forEach(({ g, q, w, c }) =>
      items.push({
        id: `via-${h}-${g}`,
        phase: 'b3',
        title: (
          <>
            {h} via {g}
          </>
        ),
        eq: (
          <>
            <span className="lr-s5-lab">
              {h} via {g}:
            </span>{' '}
            ∂L/∂z{S(g)} × w({h}→{g}) = {f3(dzG[q])} × {p3(w)} = <strong>{f3(c)}</strong>
          </>
        ),
        value: c,
        marks: [h, g, `${h}-${g}`],
        back: [`${h}-${g}`],
        d: {
          what: (
            <>
              The part of {h}’s effect on the loss that travels <strong>through {g}</strong>.
            </>
          ),
          why: (
            <>
              {h} is connected to both G1 and G2, so a change in its output reaches the loss along two routes
              (the two paths of Section 4). Each route is calculated on its own first.
            </>
          ),
          relation: (
            <>
              z{S(g)} = w(H1→{g})·a{S('H1')} + w(H2→{g})·a{S('H2')} + b{S(g)}
            </>
          ),
          steps: [
            <>
              Differentiate z{S(g)} with respect to a{S(h)}, holding the other activation and the bias fixed.
            </>,
            <>
              Only w({h}→{g})·a{S(h)} contains a{S(h)}, so ∂z{S(g)}/∂a{S(h)} = w({h}→{g}) = {f3(w)}.
            </>,
            <>
              Along this route, the chain rule multiplies: ∂L/∂z{S(g)} × ∂z{S(g)}/∂a{S(h)}. The weight is the
              factor because each unit of a{S(h)} moves z{S(g)} by {f3(w)}.
            </>,
          ],
          numbers: (
            <>
              {f3(dzG[q])} × {p3(w)} = <strong>{f3(c)}</strong>
            </>
          ),
          means: (
            <>
              Through {g} alone, a slight increase in {h}’s output would {c > 0 ? 'increase' : 'decrease'} the
              loss by about {f3(Math.abs(c))} per unit.
            </>
          ),
          next: <>Added to the route through the other G neuron, it gives ∂L/∂a{S(h)}.</>,
        },
      }),
    );
    items.push({
      id: `da-${h}`,
      phase: 'b3',
      title: <>∂L/∂a{S(h)}</>,
      eq: (
        <>
          ∂L/∂a{S(h)} = Σ{S('G')} ∂L/∂z{S('G')} × w({h}→G) = {parts.map((p) => p3(p.c)).join(' + ')} ={' '}
          <strong>{f3(daH[j])}</strong>
        </>
      ),
      value: daH[j],
      marks: [h, ...Gs, ...Gs.map((g) => `${h}-${g}`)],
      d: {
        what: (
          <>
            <strong>∂L/∂a{S(h)}</strong>: the total effect of {h}’s output on the loss, through both G1 and
            G2.
          </>
        ),
        why: (
          <>
            A change in a{S(h)} changes z{S('G1')} and z{S('G2')} at the same time, and the loss feels both
            changes.
          </>
        ),
        relation: (
          <>
            ∂L/∂a{S(h)} = Σ{S('G')} ∂L/∂z{S('G')} × w({h}→G). Σ (sigma) means “add up over G1 and G2”.
          </>
        ),
        steps: [
          <>Each route’s contribution is the change in L that route carries, per unit of a{S(h)}.</>,
          <>
            For a small change, the routes do not interfere: the total change in L is the change through G1{' '}
            <em>plus</em> the change through G2. So the contributions are added, not multiplied.
          </>,
        ],
        numbers: (
          <>
            {parts.map((p) => p3(p.c)).join(' + ')} = <strong>{f3(daH[j])}</strong>
          </>
        ),
        means: (
          <>
            Overall, a slight increase in {h}’s output would {daH[j] > 0 ? 'increase' : 'decrease'} the loss
            by about {f3(Math.abs(daH[j]))} per unit.
          </>
        ),
        next: (
          <>
            Next: cross {h}’s sigmoid, to z{S(h)}.
          </>
        ),
      },
    });
    items.push({
      id: `dz-${h}`,
      phase: 'b3',
      title: <>∂L/∂z{S(h)}</>,
      eq: (
        <>
          ∂L/∂z{S(h)} = ∂L/∂a{S(h)} × a{S(h)}(1 − a{S(h)}) = {f3(daH[j])} × {f3(aH[j])} × (1 − {f3(aH[j])}) ={' '}
          <strong>{f3(dzH[j])}</strong>
        </>
      ),
      value: dzH[j],
      marks: [h],
      note: { node: h, text: `∂L/∂z ${f3(dzH[j])}` },
      d: {
        what: (
          <>
            <strong>∂L/∂z{S(h)}</strong>: how much the loss changes when {h}’s weighted sum changes slightly.
          </>
        ),
        why: (
          <>
            The sigmoid comes after the weighted sum, so it is applied after the routes have been added: first
            the total effect of a{S(h)}, then how a{S(h)} depends on z{S(h)}.
          </>
        ),
        relation: (
          <>
            a{S(h)} = σ(z{S(h)})
          </>
        ),
        steps: [
          ...sigmoidSteps(h),
          <>
            The chain rule: ∂L/∂z{S(h)} = ∂L/∂a{S(h)} × a{S(h)}(1 − a{S(h)}).
          </>,
        ],
        numbers: (
          <>
            {f3(daH[j])} × {f3(aH[j])} × (1 − {f3(aH[j])}) = {f3(daH[j])} × {f3(aH[j] * (1 - aH[j]))} ={' '}
            <strong>{f3(dzH[j])}</strong>
          </>
        ),
        means: <>This value is written under {h}. The backward pass has now reached the first layer.</>,
        next: <>Stage 4 uses it for the gradients of the weights into {h}, from A and R.</>,
      },
    });
  });

  // Stage 4: the rule, then the ten weights in three groups.
  items.push({
    id: 'rule',
    phase: 'b4',
    group: 0,
    title: <>The weight rule</>,
    eq: (
      <>
        ∂L/∂w(i→j) = ∂L/∂z{S('j')} × a{S('i')}
      </>
    ),
    value: null,
    marks: [],
    d: {
      what: (
        <>
          The gradient of a weight, <strong>∂L/∂w(i→j)</strong>: how the loss changes when the weight on the
          connection from i to j changes slightly. The weights are what the network can change.
        </>
      ),
      why: <>These are the numbers Stage 3 will use to change the weights. Every earlier stage led here.</>,
      relation: (
        <>
          z{S('j')} = Σ{S('i')} w(i→j)·a{S('i')} + b{S('j')}: neuron j’s weighted sum adds each source’s value
          a{S('i')} times its weight, plus j’s bias. (For an input, a{S('i')} is the input value.)
        </>
      ),
      steps: [
        <>
          Differentiate z{S('j')} with respect to one weight, w(i→j), holding every other weight, value and
          the bias fixed.
        </>,
        <>
          Only the term w(i→j)·a{S('i')} contains that weight. The derivative of (w × a constant) with respect
          to w is the constant:{' '}
          <strong>
            ∂z{S('j')}/∂w(i→j) = a{S('i')}
          </strong>
          , the value the weight multiplies.
        </>,
        <>
          The chain rule: ∂L/∂w(i→j) = ∂L/∂z{S('j')} × ∂z{S('j')}/∂w(i→j) = ∂L/∂z{S('j')} × a{S('i')}: the
          gradient at the destination’s weighted sum, times the value at the source.
        </>,
        <>The output neuron has no activation, so its ∂L/∂z is ∂L/∂ŷ.</>,
      ],
      numbers: <>Applied below to each of the ten weights, layer by layer.</>,
      means: (
        <>A weight multiplying a large value, into a neuron with a large gradient, has a large gradient.</>
      ),
      next: (
        <>
          Group 1: input → first hidden layer; group 2: first → second hidden layer; group 3: second → output.
        </>
      ),
    },
  });
  const W = (
    group: number,
    from: string,
    to: string,
    w: number,
    a: number,
    dz: number,
    dw: number,
    isIn: boolean,
  ) =>
    items.push({
      id: `w-${from}-${to}`,
      phase: 'b4',
      group,
      title: (
        <>
          ∂L/∂w({from}→{to})
        </>
      ),
      eq: (
        <>
          ∂L/∂w({from}→{to}) = {to === 'Out' ? '∂L/∂ŷ' : <>∂L/∂z{S(to)}</>} ×{' '}
          {isIn ? <>x{S(from)}</> : <>a{S(from)}</>} = {f3(dz)} × {f3(a)} = <strong>{f3(dw)}</strong>
        </>
      ),
      value: dw,
      marks: [from, to, `${from}-${to}`],
      edge: { key: `${from}-${to}`, text: `∇ ${f3(dw)}` },
      d: {
        what: (
          <>
            <strong>
              ∂L/∂w({from}→{to})
            </strong>
            : how the loss changes when the weight from {from} to {to} (now {f3(w)}) changes slightly.
          </>
        ),
        why: <>It is one of the ten numbers that say how each weight affects the loss.</>,
        relation: (
          <>
            {to === 'Out' ? 'ŷ' : <>z{S(to)}</>} = w({from}→{to})·{isIn ? <>x{S(from)}</> : <>a{S(from)}</>} +
            (the other terms){to === 'Out' ? ' + c' : <> + b{S(to)}</>}
          </>
        ),
        steps: [
          <>
            ∂{to === 'Out' ? 'ŷ' : <>z{S(to)}</>}/∂w({from}→{to}) = {isIn ? <>x{S(from)}</> : <>a{S(from)}</>}{' '}
            = {f3(a)}: the value this weight multiplies.
          </>,
          <>
            Times the gradient already calculated at {to}: {to === 'Out' ? '∂L/∂ŷ' : <>∂L/∂z{S(to)}</>} ={' '}
            {f3(dz)}.
          </>,
        ],
        numbers: (
          <>
            {f3(dz)} × {f3(a)} = <strong>{f3(dw)}</strong>
          </>
        ),
        means: (
          <>
            {dw > 0 ? 'Positive' : 'Negative'}: a slight increase in this weight would locally{' '}
            {dw > 0 ? 'increase' : 'decrease'} the loss, by about {f3(Math.abs(dw))} per unit. The weight
            itself has not changed.
          </>
        ),
        next: <>Written on the connection. Section 6 traces it path by path.</>,
      },
    });
  ['A', 'R'].forEach((x, i) =>
    Hs.forEach((h, j) => W(1, x, h, L1.w[j][i], t.x[i], dzH[j], t.back[0].dw[j][i], true)),
  );
  Hs.forEach((h, i) =>
    Gs.forEach((g, q) => W(2, h, g, L2.w[q][i], aH[i], dzG[q], t.back[1].dw[q][i], false)),
  );
  Gs.forEach((g, k) => W(3, g, 'Out', L3.w[0][k], aG[k], dyhat, t.back[2].dw[0][k], false));
  return items;
}

/* ================================================================== the slide */

const PHASES = ['forward', 'intro', 'b1', 'b2', 'b3', 'b4'] as const;
type P = (typeof PHASES)[number];
const STEP_NAMES: Record<P, string> = {
  forward: 'The forward pass',
  intro: 'Why go backwards',
  b1: 'Stage 1: loss → output',
  b2: 'Stage 2: output → G1, G2',
  b3: 'Stage 3: G1, G2 → H1, H2',
  b4: 'Stage 4: all ten weight gradients',
};
const GROUPS = [
  '',
  'Group 1 · input → first hidden layer',
  'Group 2 · first → second hidden layer',
  'Group 3 · second hidden layer → output',
];

function DerivationView({ it }: { it: Item }) {
  return (
    <div className="eq-explain lr-term-detail" aria-live="polite" data-value="s5-explain" data-item={it.id}>
      <p className="eq-explain-title">{it.title}</p>
      <dl className="lr-term-parts">
        <div>
          <dt>What we calculate</dt>
          <dd>{it.d.what}</dd>
        </div>
        <div>
          <dt>Why it is needed</dt>
          <dd>{it.d.why}</dd>
        </div>
        <div>
          <dt>The relationship</dt>
          <dd className="lr-term-num">{it.d.relation}</dd>
        </div>
        <div>
          <dt>Differentiating</dt>
          <dd>
            <ol className="lr-deriv-steps">
              {it.d.steps.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ol>
          </dd>
        </div>
        <div>
          <dt>With the numbers</dt>
          <dd className="lr-term-num" data-value="s5-explain-numbers">
            {it.d.numbers}
          </dd>
        </div>
        <div>
          <dt>What the result means</dt>
          <dd>{it.d.means}</dd>
        </div>
        <div>
          <dt>How it is used next</dt>
          <dd>{it.d.next}</dd>
        </div>
      </dl>
    </div>
  );
}

export function S5Backprop() {
  const layers = useNet('n2221');
  const { house } = useBackprop();
  const h = HOUSES[house];
  const t = useMemo(() => traceHouse(layers, h), [layers, h]);
  const items = useMemo(() => buildItems(t, layers), [t, layers]);
  const [phase, setPhase] = useState<P>('forward');
  const [fs, setFs] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [shown, setShown] = useState<Record<string, number>>({ b1: 0, b2: 0, b3: 0, b4: 0 });
  const [sel, setSel] = useState<string | null>(null);
  const pi = PHASES.indexOf(phase);

  // The forward pass plays one layer at a time, at a readable pace.
  useEffect(() => {
    if (!playing || phase !== 'forward') return;
    if (fs >= FWD.length - 1) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => setFs((k) => Math.min(k + 1, FWD.length - 1)), FWD_MS);
    return () => window.clearTimeout(id);
  }, [playing, fs, phase]);

  const of = (p: Phase) => items.filter((i) => i.phase === p);
  const revealed = items.filter((i) => of(i.phase).indexOf(i) < shown[i.phase]);
  const isBack = (p: P) => p === 'b1' || p === 'b2' || p === 'b3' || p === 'b4';
  const allShown = (p: P) => !isBack(p) || shown[p] >= of(p as Phase).length;
  const done = shown.b4 >= of('b4').length;
  useEffect(() => {
    if (done) backprop.complete();
  }, [done]);

  const enter = (p: P) => {
    setPhase(p);
    if (isBack(p)) {
      const list = of(p as Phase);
      const n = Math.max(shown[p], 1);
      if (shown[p] === 0) setShown((s) => ({ ...s, [p]: 1 }));
      setSel(list[n - 1].id);
    } else setSel(null);
  };
  const calc = (all = false) => {
    if (!isBack(phase)) return;
    const list = of(phase as Phase);
    let n = shown[phase] + 1;
    if (all) {
      // Through the end of the group the next calculation belongs to (the rule counts with group 1).
      const target = Math.max(1, list[shown[phase]]?.group ?? 1);
      n = list.filter((i) => (i.group ?? 0) <= target).length;
    }
    n = Math.min(n, list.length);
    setShown((s) => ({ ...s, [phase]: n }));
    setSel(list[n - 1].id);
  };

  // What the network shows: forward values (layer by layer during the forward pass), gradients under neurons,
  // gradients on connections, backward connections dashed.
  const fwdLayers = phase === 'forward' ? fs : FWD.length - 1;
  const values: Record<string, string> = {};
  NODES.n2221.forEach((ids, l) =>
    ids.forEach((n, j) => {
      if (l > fwdLayers) return;
      values[n] = l === 0 ? f3(t.x[j]) : f3(t.layers[l - 1].a[j]);
    }),
  );
  if (fwdLayers >= 3) values.Out = f3(t.yhat);
  if (fwdLayers >= 4) values.L = f3(t.loss);
  const notes: Record<string, string> = {};
  const back = new Set<string>();
  const edgeText: Record<string, string> = {};
  revealed.forEach((i) => {
    if (i.note) notes[i.note.node] = i.note.text;
    i.back?.forEach((b) => back.add(b));
    if (i.edge) {
      edgeText[i.edge.key] = i.edge.text;
      back.add(i.edge.key);
    }
  });
  const selItem = items.find((i) => i.id === sel);
  let highlight: string[] | undefined;
  let soft: string[] = [];
  let focus: string[] = [];
  if (phase === 'forward') {
    const ids = NODES.n2221;
    const cur = fs <= 3 ? ids[fs] : ['L'];
    const prev = fs <= 3 ? (ids[fs - 1] ?? []) : ['Out'];
    highlight = [...cur, ...prev.flatMap((p) => cur.map((c) => `${p}-${c}`)), ...prev];
    soft = ids.slice(0, Math.max(0, fs - 1)).flat();
  } else if (selItem && selItem.marks.length) {
    highlight = selItem.marks;
    focus = selItem.marks;
    soft = [...new Set(revealed.flatMap((i) => i.marks))];
  }
  const weightLabel = (f: string, to: string) => {
    if (to === 'L') return null;
    if (edgeText[`${f}-${to}`]) return edgeText[`${f}-${to}`];
    const l = NODES.n2221.findIndex((x) => x.includes(to));
    return lakh(layers[l - 1].w[NODES.n2221[l].indexOf(to)][NODES.n2221[l - 1].indexOf(f)]);
  };

  const cards = isBack(phase) ? of(phase as Phase).slice(0, shown[phase]) : [];
  const earlier = items.filter(
    (i) => PHASES.indexOf(i.phase) < pi && of(i.phase).indexOf(i) < shown[i.phase] && i.value !== null,
  );

  return (
    <div className="p21-body">
      <div className="lr-s5">
        <div className="lr-s5-main" data-no-swipe>
          <HousePicker value={house} set={backprop.setHouse} name="s5" />
          <div className="lr-net lr-net-n2221">
            <LayeredNet
              label={`2–2–2–1 network, ${STEP_NAMES[phase]}${phase === 'forward' ? `: ${FWD[fs]}` : ''}`}
              layers={drawn('n2221')}
              values={values}
              boxIds={['L']}
              edgeLabel={weightLabel}
              highlight={highlight}
              soft={soft}
              focus={focus}
              backward={[...back]}
              notes={notes}
              flow={phase === 'forward' && fs > 0 && fs <= 3 ? fs - 1 : null}
              flowLabel={(f) => values[f]}
              flowMs={1400}
              height={340}
              maxGap={112}
            />
          </div>
          <div className="lr-s6-bar">
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              onClick={() => enter(PHASES[pi - 1])}
              disabled={pi === 0}
              data-control="s5-back"
            >
              ← Back
            </button>
            {phase === 'forward' && (
              <>
                <button
                  type="button"
                  className="lv-btn p22-btn-sm"
                  onClick={() => setPlaying(!playing)}
                  disabled={fs >= FWD.length - 1 && !playing}
                  aria-pressed={playing}
                  data-control="s5-play"
                >
                  {playing ? '❚❚ Pause' : fs === 0 ? '▶ Play the forward pass' : '▶ Resume'}
                </button>
                <button
                  type="button"
                  className="lv-btn p22-btn-sm"
                  onClick={() => {
                    setPlaying(false);
                    setFs(Math.min(fs + 1, FWD.length - 1));
                  }}
                  disabled={fs >= FWD.length - 1}
                  data-control="s5-fwd-next"
                >
                  Next layer →
                </button>
                <button
                  type="button"
                  className="lv-btn p22-btn-sm"
                  onClick={() => {
                    setFs(0);
                    setPlaying(true);
                  }}
                  data-control="s5-replay"
                >
                  ↺ Replay
                </button>
              </>
            )}
            {isBack(phase) && (
              <>
                <button
                  type="button"
                  className="lv-btn p22-btn-sm"
                  onClick={() => calc()}
                  disabled={allShown(phase)}
                  data-control="s5-calc"
                >
                  Calculate the next ({shown[phase]} of {of(phase as Phase).length})
                </button>
                {phase === 'b4' && (
                  <button
                    type="button"
                    className="lv-btn p22-btn-sm"
                    onClick={() => calc(true)}
                    disabled={allShown(phase)}
                    data-control="s5-group"
                  >
                    Finish this group
                  </button>
                )}
              </>
            )}
            <button
              type="button"
              className="lv-btn lv-btn-primary p22-btn-sm"
              onClick={() => enter(PHASES[pi + 1])}
              disabled={
                pi === PHASES.length - 1 || (phase === 'forward' ? fs < FWD.length - 1 : !allShown(phase))
              }
              data-control="s5-next"
            >
              {pi < PHASES.length - 1 ? `Next: ${STEP_NAMES[PHASES[pi + 1]]} →` : 'Backward pass complete'}
            </button>
          </div>
          <div className="lr-dirs">
            <p className="lr-dir lr-dir-fwd" data-value="s5-legend-forward">
              <strong>Forward pass →</strong> solid connections, input to output. Values above the neurons.
            </p>
            <p className="lr-dir lr-dir-back" data-value="s5-legend-backward">
              <strong>← Backward pass</strong> dashed purple, loss back to the inputs. Gradients below the
              neurons and on the connections.
            </p>
          </div>
          {isBack(phase) && (
            <div className="lr-s5-cards" data-value="s5-cards">
              {cards.map((c, k) => (
                <div key={c.id}>
                  {phase === 'b4' && c.group !== cards[k - 1]?.group && c.group ? (
                    <p className="lr-s5-group" data-group={c.group}>
                      {GROUPS[c.group]}
                    </p>
                  ) : null}
                  <button
                    type="button"
                    className="lr-s5-card"
                    aria-pressed={sel === c.id}
                    onClick={() => setSel(c.id)}
                    data-control={`s5-item:${c.id}`}
                    data-value={`s5-eq-${c.id}`}
                  >
                    {c.eq}
                  </button>
                </div>
              ))}
            </div>
          )}
          {earlier.length > 0 && (
            <div className="lr-s5-earlier" role="group" aria-label="Earlier results: select one to reopen it">
              <span className="lr-steps-label">Earlier results</span>
              {earlier.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  className="lr-step"
                  aria-pressed={sel === c.id}
                  onClick={() => setSel(c.id)}
                  data-control={`s5-item:${c.id}`}
                >
                  {c.title} = {f3(c.value!)}
                </button>
              ))}
            </div>
          )}
        </div>
        <div className="p21-side">
          <Guide
            name="s5"
            steps={PHASES.map((p, i) => ({ text: STEP_NAMES[p], done: pi > i || (p === 'b4' && done) }))}
          />
          {phase === 'forward' && (
            <div className="lr-why" data-value="s5-forward" data-stage={fs}>
              <p className="lr-why-title">
                Forward pass · {FWD[fs]} ({fs + 1} of {FWD.length})
              </p>
              {forwardText(fs, t, layers, h.actual)}
            </div>
          )}
          {phase === 'intro' && (
            <div className="lr-why" data-value="s5-intro">
              <p className="lr-why-title">Why go backwards</p>
              <p>
                The forward pass computed the prediction, ŷ = {f3(t.yhat)}, and the loss measured its error, L
                = {f3(t.loss)}. Now we ask the reverse question: if an earlier quantity, or a weight, changed
                slightly, how would the loss change?
              </p>
              <p>
                That has to start at the loss and work back, because each quantity affects the loss only
                through the ones after it. <strong>Backpropagation</strong> is the process of calculating
                gradients for the network’s parameters by propagating information about the loss backwards
                through the network using the chain rule.
              </p>
              <p>
                A <strong>gradient</strong> here is written ∂L/∂(something). The symbol <strong>∂</strong>{' '}
                means a partial derivative: the top (L) is the quantity whose change we measure; the bottom is
                the quantity we change slightly, while every other quantity is held fixed. “Partial” because
                the network has many variables at once. A <em>variable</em> (like ŷ) has a <em>value</em>{' '}
                (like {f3(t.yhat)}); a <em>derivative</em> is a rate of change between two variables; a{' '}
                <em>gradient</em> is that rate for the loss.
              </p>
              <p>
                On the network, the backward pass is drawn dashed and purple, and its results appear below the
                neurons and on the connections; the forward values stay above.
              </p>
            </div>
          )}
          {selItem && <DerivationView it={selItem} />}
          {done && phase === 'b4' && (
            <Closing
              transition={
                <>
                  The next slide keeps this network, with all its values and gradients, and lets you inspect
                  any weight’s gradient path by path.
                </>
              }
            >
              The backward pass is complete: one pass from the loss back to the inputs gave the gradient of
              every weight. No weight has changed.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}
