/**
 * Stage 2, Section 4 — A deeper network: 2–2–2–1 (ADR-124). One guided slide in six steps:
 *
 * 1. A second-layer weight, H1 → G1: one downstream path, H1 → G1 → Out → L, and its chain-rule product.
 * 2. A first-layer weight, A → H1: H1 feeds both G1 and G2, so there are two routes to the loss.
 * 3. Path 1, A → H1 → G1 → Out → L: its terms revealed one at a time, from the loss backwards.
 * 4. Path 2, A → H1 → G2 → Out → L: the same, with path 1 kept in view, subdued.
 * 5. Both paths: within a path the local derivatives multiply; across paths the contributions add.
 * 6. A comparison of the two kinds of weight, and the central idea.
 *
 * Every term, product and sum comes from `weightChain` on the engine's forward values for the 100 m² house, and the
 * sum is checked against the engine's own backward-pass gradient. Displayed numbers are rounded; every calculation
 * uses the full-precision values.
 */
import { useMemo, useState, type ReactNode } from 'react';
import { rowMarks, weightChain, weightInfo, type Chain, type ChainRow, type Term } from './chain';
import { EquationExplain, InteractiveEquation, selectionMarks, type EqSel } from './equation';
import { HOUSES, NODES, useNet } from './experiment';
import { lakh } from './format';
import { traceHouse, type Trace } from './gradients';
import { Guide } from './guide';
import { NetDrawing } from './netdraw';
import { Closing } from './Stage1';

const STEPS = [
  'One path: a second-layer weight',
  'A first-layer weight',
  'Path 1, through G1',
  'Path 2, through G2',
  'Both paths together',
  'Compare and recap',
];

const H = HOUSES[0];
/** Three decimals throughout this slide, so path contributions and their sum read alike (132.481, −9.861). */
const f3 = (v: number) => (v.toFixed(3) === '-0.000' ? '0.000' : v.toFixed(3)).replace('-', '−');
/** A value in a sum: negative values in parentheses. */
const term = (v: number) => (v < 0 ? `(${f3(v)})` : f3(v));

/* ================================================================== the explanation of one term */

const sub = (id: string) => <sub>{id}</sub>;
const W = (a: string, b: string) => (
  <>
    w({a}→{b})
  </>
);

interface Detail {
  what: ReactNode;
  notation: ReactNode;
  tells: ReactNode;
  from: ReactNode;
  numbers: ReactNode;
  means: ReactNode;
  why: ReactNode;
}

/** The five-part explanation of one local derivative, built from the term's own full-precision numbers. */
function detail(t: Term, path: string): Detail {
  const n = t.nums ?? {};
  const at = t.at ?? '';
  const from = t.from ?? '';
  switch (t.kind) {
    case 'loss': {
      const up = n.yhat > n.y;
      return {
        what: (
          <>
            The numerator <strong>L</strong> is this house’s loss, L = (ŷ − y)². The denominator{' '}
            <strong>ŷ</strong> is the network’s prediction, the value of the output neuron. y = {n.y} is the
            actual price: it comes from the data and does not change.
          </>
        ),
        notation: (
          <>
            ∂ marks a <em>partial derivative</em>. The top names the quantity whose change we measure (L), the
            bottom the quantity we change slightly (ŷ). “Partial” because the network has many values and
            parameters: we change one and hold all the others fixed. A derivative is a rate of change, not the
            loss itself.
          </>
        ),
        tells: (
          <>
            How much the loss moves when the prediction moves a little: if ŷ rose by a tiny amount, L would
            rise by about {f3(t.value)} times that amount.
          </>
        ),
        from: (
          <>
            L = (ŷ − y)² is a square. The derivative of u² is 2u times the derivative of u; here u = ŷ − y,
            whose derivative with respect to ŷ is 1 (y is fixed). So ∂L/∂ŷ = 2(ŷ − y).
          </>
        ),
        numbers: (
          <>
            2 × ({f3(n.yhat)} − {n.y}) = <strong>{f3(t.value)}</strong>
          </>
        ),
        means: up ? (
          <>
            Positive: the prediction is above the actual price, so pushing it higher would make the loss
            larger. The farther off the prediction, the larger this term.
          </>
        ) : (
          <>
            Negative: the prediction is below the actual price, so pushing it higher would make the loss
            smaller.
          </>
        ),
        why: (
          <>
            Every path ends at the loss, so reading backwards every path starts here: this term turns a change
            in the prediction into a change in the loss.
          </>
        ),
      };
    }
    case 'out':
      return {
        what: (
          <>
            The numerator <strong>ŷ</strong> is the prediction. The denominator <strong>a{sub(at)}</strong> is
            the activation of hidden neuron {at}: the value {at} sends to the output neuron.
          </>
        ),
        notation: (
          <>
            “a” stands for an activation (a neuron’s output after its activation function); the subscript {at}{' '}
            names the neuron.
          </>
        ),
        tells: (
          <>
            How much the prediction changes when {at}’s output changes a little, with everything else
            unchanged.
          </>
        ),
        from: (
          <>
            The output neuron has no activation function, so the prediction is a weighted sum: ŷ ={' '}
            {W('G1', 'Out')}·a
            {sub('G1')} + {W('G2', 'Out')}·a{sub('G2')} + c. Only one term contains a{sub(at)}, and the
            derivative of “weight × a{sub(at)}” with respect to a{sub(at)} is the weight. The other terms are
            held fixed, so they contribute nothing.
          </>
        ),
        numbers: (
          <>
            ∂ŷ/∂a{sub(at)} = {W(at, 'Out')} = <strong>{f3(t.value)}</strong> (with a{sub(at)} = {f3(n.a)})
          </>
        ),
        means: (
          <>
            Each extra unit of {at}’s output {t.value >= 0 ? 'adds' : 'subtracts'} {f3(Math.abs(t.value))} to
            the prediction, so a change in {at} reaches ŷ multiplied by {f3(t.value)}.
          </>
        ),
        why: (
          <>
            {path} reaches the prediction through {at}: this term is the link from {at} to ŷ.
          </>
        ),
      };
    case 'sigmoid':
      return {
        what: (
          <>
            The numerator <strong>a{sub(at)}</strong> is {at}’s activation, its output. The denominator{' '}
            <strong>z{sub(at)}</strong> is the weighted sum entering {at}, before the activation function.
            They are linked by the sigmoid: a{sub(at)} = σ(z{sub(at)}).
          </>
        ),
        notation: (
          <>
            “z” stands for a pre-activation (a neuron’s weighted sum of its inputs plus its bias), “a” for the
            activation it becomes; the subscript {at} names the neuron.
          </>
        ),
        tells: (
          <>
            How strongly {at} passes on a change in its weighted sum. The largest possible value is 0.25 (when
            a = 0.5); a value near 0 means {at} is saturated, close to 0 or 1, and passes on almost nothing.
          </>
        ),
        from: (
          <>
            σ(z) = 1 / (1 + e<sup>−z</sup>). Differentiating gives e<sup>−z</sup> / (1 + e<sup>−z</sup>)
            <sup>2</sup>, which simplifies to σ(z)·(1 − σ(z)). Since a = σ(z), that is a(1 − a): it needs only
            the activation already computed in the forward pass.
          </>
        ),
        numbers: (
          <>
            a{sub(at)} = {f3(n.a)} (from z{sub(at)} = {f3(n.z)}): {f3(n.a)} × (1 − {f3(n.a)}) ={' '}
            <strong>{f3(t.value)}</strong>
          </>
        ),
        means: (
          <>
            A small change in z{sub(at)} changes a{sub(at)} by about {f3(t.value)} times as much
            {t.value > 0.2 ? ': close to the most a sigmoid can pass on.' : '.'}
          </>
        ),
        why: (
          <>
            {path} passes through {at}, and a change can only cross a neuron through its activation function.
          </>
        ),
      };
    case 'between':
      return {
        what: (
          <>
            The numerator <strong>z{sub(at)}</strong> is the weighted sum entering {at}. The denominator{' '}
            <strong>a{sub(from)}</strong> is {from}’s activation, one of {at}’s inputs.
          </>
        ),
        notation: (
          <>
            z{sub(at)}: the pre-activation of {at}; a{sub(from)}: the activation of {from}.
          </>
        ),
        tells: (
          <>
            How much {at}’s weighted sum changes when {from}’s output changes a little.
          </>
        ),
        from: (
          <>
            z{sub(at)} = {W('H1', at)}·a{sub('H1')} + {W('H2', at)}·a{sub('H2')} + b{sub(at)}. With respect to
            a{sub(from)}, only its own term varies, and its derivative is the weight on the connection {from}{' '}
            → {at}.
          </>
        ),
        numbers: (
          <>
            ∂z{sub(at)}/∂a{sub(from)} = {W(from, at)} = <strong>{f3(t.value)}</strong>
          </>
        ),
        means: (
          <>
            {t.value >= 0 ? 'Positive' : 'Negative'}: raising {from}’s output{' '}
            {t.value >= 0 ? 'raises' : 'lowers'} {at}’s weighted sum, by {f3(Math.abs(t.value))} per unit.
          </>
        ),
        why: (
          <>
            This is the connection by which {path.toLowerCase()} crosses from {from} into {at}.
          </>
        ),
      };
    case 'weight':
    default: {
      const input = from === 'A' || from === 'R';
      return {
        what: (
          <>
            The numerator <strong>z{sub(at)}</strong> is the weighted sum entering {at}. The denominator{' '}
            <strong>w{sub(`${from}→${at}`)}</strong> is the weight whose gradient we are after (now {f3(n.w)}
            ).
          </>
        ),
        notation: (
          <>
            w{sub(`${from}→${at}`)}: the weight on the connection from {from} to {at}.
          </>
        ),
        tells: <>How much {at}’s weighted sum changes when this weight changes a little.</>,
        from: (
          <>
            z{sub(at)} = w{sub(`${from}→${at}`)}·{input ? <>x{sub(from)}</> : <>a{sub(from)}</>} + (the other
            inputs’ terms) + b{sub(at)}. With respect to the weight, the derivative is what the weight
            multiplies:{' '}
            {input ? (
              <>the input x{sub(from)}</>
            ) : (
              <>
                {from}’s activation a{sub(from)}
              </>
            )}
            .
          </>
        ),
        numbers: (
          <>
            ∂z{sub(at)}/∂w = {input ? <>x{sub(from)}</> : <>a{sub(from)}</>} = <strong>{f3(t.value)}</strong>
            {from === 'A'
              ? ` (area ÷ 100 = ${lakh(H.area)} ÷ 100)`
              : from === 'R'
                ? ` (${H.rooms} rooms)`
                : ''}
          </>
        ),
        means: (
          <>
            The weight’s effect is proportional to the value it multiplies: here {f3(t.value)}. Were that
            value 0, changing the weight would change nothing downstream.
          </>
        ),
        why: <>It is the first link of the chain: where the weight enters the network.</>,
      };
    }
  }
}

export function TermDetail({ t, path, extra }: { t: Term; path: string; extra?: ReactNode }) {
  const d = detail(t, path);
  return (
    <div className="eq-explain lr-term-detail" aria-live="polite" data-value="s6-explain" data-kind={t.kind}>
      <p className="eq-explain-title">
        ∂<var>{t.num.text}</var>
        {t.num.sub && <sub>{t.num.sub}</sub>} / ∂<var>{t.den.text}</var>
        {t.den.sub && <sub>{t.den.sub}</sub>} <span className="lr-term-path">· {path}</span>
      </p>
      <dl className="lr-term-parts">
        <div>
          <dt>What is differentiated</dt>
          <dd>
            {d.what} <span className="lr-term-note">{d.notation}</span>
          </dd>
        </div>
        <div>
          <dt>What it tells us</dt>
          <dd>{d.tells}</dd>
        </div>
        <div>
          <dt>Where the formula comes from</dt>
          <dd>{d.from}</dd>
        </div>
        <div>
          <dt>With the numbers</dt>
          <dd className="lr-term-num" data-value="s6-term-result">
            {d.numbers}
          </dd>
        </div>
        <div>
          <dt>What it means here</dt>
          <dd>
            {d.means} {d.why}
          </dd>
        </div>
        {extra && (
          <div>
            <dt>Its part in the path</dt>
            <dd data-value="s6-term-contribution">{extra}</dd>
          </div>
        )}
      </dl>
    </div>
  );
}

/* ================================================================== the gradient, propagated term by term */

/** "∂top/∂bottom" with subscripts. */
const D = (top: ReactNode, bottom: ReactNode) => (
  <span className="lr-d">
    ∂{top}/∂{bottom}
  </span>
);
const v = (letter: string, n: string) => (
  <>
    {letter}
    <sub>{n}</sub>
  </>
);

export interface Prop {
  term: Term;
  k: number;
  /** The gradient arriving at this step (the product of the factors before it); 1 at the loss. */
  incoming: number;
  /** incoming × this local derivative. */
  result: number;
  inName: ReactNode;
  outName: ReactNode;
  /** The result is this path's share only (the quantity has more than one route to the loss). */
  partial: boolean;
  /** The incoming gradient is already a path share. */
  inPartial: boolean;
  /** The engine's own value of the full quantity the result belongs to. */
  full: number;
}

/** Where a node sits in the 2–2–2–1 network: its level (0 = inputs) and index. */
const level = (id: string): [number, number] => {
  const L = NODES.n2221.findIndex((ids) => ids.includes(id));
  return [L, NODES.n2221[L].indexOf(id)];
};

/**
 * Backpropagation along one path, factor by factor: each step multiplies the gradient arriving from the loss side
 * by the step's local derivative. The running products use full precision; `full` is the engine's own value for
 * the quantity reached (for H1 and the weight, the sum over every path, of which this path is a share).
 */
export function propagate(
  row: ChainRow,
  multi: boolean,
  t: Trace,
  layers: ReturnType<typeof useNet>,
): Prop[] {
  let g = 1;
  let inName: ReactNode = <>∂L/∂L</>;
  let branched = false;
  let inPartial = false;
  return row.terms.map((term, k) => {
    const at = term.at ?? '';
    const from = term.from ?? '';
    if (term.kind === 'between') branched = multi;
    let outName: ReactNode;
    let full: number;
    if (term.kind === 'loss') {
      outName = D('L', 'ŷ');
      full = t.dyhat;
    } else if (term.kind === 'out') {
      const [l, j] = level(at);
      outName = D('L', v('a', at));
      full = t.back[l].dIn[j];
    } else if (term.kind === 'sigmoid') {
      const [l, j] = level(at);
      outName = D('L', v('z', at));
      full = t.back[l - 1].dz[j];
    } else if (term.kind === 'between') {
      const [l, j] = level(from);
      outName = D('L', v('a', from));
      full = t.back[l].dIn[j];
    } else {
      const wi = weightInfo('n2221', layers, from, at);
      outName = D('L', v('w', `${from}→${at}`));
      full = t.back[wi.layer].dw[wi.j][wi.i];
    }
    const incoming = g;
    g *= term.value;
    const p: Prop = { term, k, incoming, result: g, inName, outName, partial: branched, inPartial, full };
    inName = outName;
    inPartial = branched;
    return p;
  });
}

const KIND: Record<string, string> = {
  loss: 'Squared-error loss',
  out: 'Linear output, with respect to an activation',
  sigmoid: 'Sigmoid derivative',
  between: 'Weighted sum, with respect to an input activation',
  weight: 'Weighted sum, with respect to a weight',
};

/** The selected factor, in five short parts: identity, what it measures, its formula, its numbers, its role. */
function ComponentPanel({ p, path }: { p: Prop; path: string }) {
  const { term: t } = p;
  const n = t.nums ?? {};
  const at = t.at ?? '';
  const from = t.from ?? '';
  const input = from === 'A' || from === 'R';
  const src = input ? v('x', from) : v('a', from);
  const local = D(
    t.num.sub ? v(t.num.text, t.num.sub) : t.num.text,
    t.den.sub ? v(t.den.text, t.den.sub) : t.den.text,
  );
  let where: ReactNode;
  let measures: ReactNode;
  let formula: ReactNode[];
  let why: ReactNode;
  let numbers: ReactNode;
  let role: ReactNode;
  switch (t.kind) {
    case 'loss':
      where = 'Loss L, from the output ŷ';
      measures = (
        <>
          How much the loss changes when the prediction ŷ changes slightly (y = {n.y}, the target, is fixed).
        </>
      );
      formula = [
        <>
          L = (ŷ − y)<sup>2</sup>
        </>,
        <>∂L/∂ŷ = 2(ŷ − y) · 1 = 2(ŷ − y)</>,
      ];
      why = <>Power rule on the square; the inner expression ŷ − y has derivative 1.</>;
      numbers = (
        <>
          2 × ({f3(n.yhat)} − {n.y}) = {f3(t.value)}
        </>
      );
      role = (
        <>The first factor of every path: nothing comes before it, so the incoming gradient is ∂L/∂L = 1.</>
      );
      break;
    case 'out':
      where = <>Connection {at} → Out</>;
      measures = (
        <>How much the prediction changes when {at}’s activation changes, everything else held fixed.</>
      );
      formula = [
        <>
          ŷ = w(G1→Out)·{v('a', 'G1')} + w(G2→Out)·{v('a', 'G2')} + c
        </>,
        <>
          ∂ŷ/∂{v('a', at)} = w({at}→Out)
        </>,
      ];
      why = (
        <>
          The output is linear; only the term w·{v('a', at)} contains {v('a', at)}, and its derivative is the
          weight.
        </>
      );
      numbers = (
        <>
          w({at}→Out) = {f3(t.value)}
        </>
      );
      role = <>Carries the gradient from the prediction back to {at}’s activation.</>;
      break;
    case 'sigmoid':
      where = <>Neuron {at}</>;
      measures = (
        <>
          How much {at}’s activation {v('a', at)} changes when its pre-activation {v('z', at)} changes.
        </>
      );
      formula = [
        <>
          {v('a', at)} = σ({v('z', at)}) = 1 / (1 + e<sup>−z</sup>)
        </>,
        <>
          dσ/dz = e<sup>−z</sup> / (1 + e<sup>−z</sup>)<sup>2</sup> = σ(z)(1 − σ(z))
        </>,
        <>
          ∂{v('a', at)}/∂{v('z', at)} = {v('a', at)}(1 − {v('a', at)})
        </>,
      ];
      why = (
        <>
          {at} applies a sigmoid to its weighted sum; to go from {v('a', at)} back to {v('z', at)} we cross
          it.
        </>
      );
      numbers = (
        <>
          {f3(n.a)} × (1 − {f3(n.a)}) = {f3(t.value)}
        </>
      );
      role = (
        <>
          The incoming gradient is with respect to the activation {v('a', at)}; times this local derivative it
          becomes a gradient with respect to the pre-activation {v('z', at)}.
        </>
      );
      break;
    case 'between':
      where = (
        <>
          Connection {from} → {at}
        </>
      );
      measures = (
        <>
          How much {at}’s weighted sum changes when {from}’s activation changes.
        </>
      );
      formula = [
        <>
          {v('z', at)} = w(H1→{at})·{v('a', 'H1')} + w(H2→{at})·{v('a', 'H2')} + {v('b', at)}
        </>,
        <>
          ∂{v('z', at)}/∂{v('a', from)} = w({from}→{at})
        </>,
      ];
      why = (
        <>
          Only the term w({from}→{at})·{v('a', from)} contains {v('a', from)}; the weight is its multiplier.
        </>
      );
      numbers = (
        <>
          w({from}→{at}) = {f3(t.value)}
        </>
      );
      role = (
        <>
          Carries the gradient across the connection, from {at}’s pre-activation to {from}’s activation.
        </>
      );
      break;
    default:
      where = (
        <>
          Connection {from} → {at} (the selected weight)
        </>
      );
      measures = (
        <>
          How much {at}’s weighted sum changes when the weight w({from}→{at}) changes.
        </>
      );
      formula = [
        <>
          {v('z', at)} = w({from}→{at})·{src} + (other terms) + {v('b', at)}
        </>,
        <>
          ∂{v('z', at)}/∂w({from}→{at}) = {src}
        </>,
      ];
      why = (
        <>
          The weight multiplies {src}, so its rate of change is {src}:{' '}
          {input ? 'the input value' : `${from}’s activation`}.
        </>
      );
      numbers = (
        <>
          {src} = {f3(t.value)}
        </>
      );
      role = <>The last factor: it turns the gradient at {v('z', at)} into the gradient of the weight.</>;
  }
  return (
    <div className="lr-comp" aria-live="polite" data-value="s6-explain" data-kind={t.kind}>
      <div className="lr-comp-head">
        <span className="lr-comp-d">{local}</span>
        <span className="lr-comp-chip">{where}</span>
        <span className="lr-comp-chip lr-comp-chip-op">{KIND[t.kind ?? 'weight']}</span>
        <span className="lr-comp-path">{path}</span>
      </div>
      <dl className="lr-comp-parts">
        <dt>Measures</dt>
        <dd>{measures}</dd>
        <dt>Formula</dt>
        <dd>
          {formula.map((f, i) => (
            <span key={i} className="lr-comp-math">
              {f}
            </span>
          ))}
          <span className="lr-comp-why">{why}</span>
        </dd>
        <dt>Numbers</dt>
        <dd className="lr-comp-math" data-value="s6-term-result">
          {numbers}
        </dd>
        <dt>In backprop</dt>
        <dd>
          <table className="lr-role" data-value="s6-role">
            <tbody>
              <tr className="lr-role-in">
                <th scope="row">Incoming gradient</th>
                <td>
                  {p.inName}
                  {p.inPartial && <span className="lr-role-share"> (this path)</span>}
                </td>
                <td data-value="s6-role-in">{f3(p.incoming)}</td>
              </tr>
              <tr className="lr-role-local">
                <th scope="row">× local derivative</th>
                <td>{local}</td>
                <td data-value="s6-role-local">{f3(t.value)}</td>
              </tr>
              <tr className="lr-role-out">
                <th scope="row">= propagated gradient</th>
                <td>
                  {p.outName}
                  {p.partial && <span className="lr-role-share"> (this path)</span>}
                </td>
                <td data-value="s6-role-out">{f3(p.result)}</td>
              </tr>
            </tbody>
          </table>
          <span className="lr-comp-why">{role}</span>
          <span className="lr-comp-why" data-value="s6-role-engine">
            {p.partial ? (
              <>
                This path’s share. The full {p.outName}, over both paths, from the engine: {f3(p.full)}.
              </>
            ) : (
              <>
                Engine’s backward pass: {p.outName} = {f3(p.full)}.
              </>
            )}
          </span>
        </dd>
      </dl>
    </div>
  );
}

/** Backpropagation along one path: each revealed factor turns the incoming gradient into the next one. */
function Strip({
  props,
  row,
  sel,
  onSel,
  name,
  label,
  shown,
}: {
  props: Prop[];
  row: number;
  sel: EqSel;
  onSel: (k: string) => void;
  name: string;
  label: ReactNode;
  shown: number;
}) {
  return (
    <div className="lr-why lr-strip" data-value={name}>
      <p className="lr-why-title">{label}</p>
      <ol className="lr-strip-list">
        {props.slice(0, shown).map((p) => {
          const key = `term:${row}:${p.k}`;
          return (
            <li key={p.k}>
              <button
                type="button"
                className="lr-strip-row"
                aria-pressed={sel === key}
                onClick={() => onSel(key)}
                data-control={`${name}:${p.k}`}
              >
                <span className="lr-strip-out">
                  {p.outName}
                  {p.partial && <span className="lr-role-share"> (this path)</span>}
                </span>{' '}
                = <span className="lr-strip-in">{p.inName}</span> ×{' '}
                <span className="lr-strip-local">local</span> = {f3(p.incoming)} × {term(p.term.value)} ={' '}
                <strong data-value={`${name}-${p.k}`}>{f3(p.result)}</strong>
              </button>
            </li>
          );
        })}
      </ol>
      <p className="p21-hint">
        Within a path each step multiplies: the incoming gradient (dotted in the equation) times the step’s
        local derivative (solid).
      </p>
    </div>
  );
}

/* ================================================================== the slide */

export function S6Paths() {
  const layers = useNet('n2221');
  const t = useMemo(() => traceHouse(layers, H), [layers]);
  const one = useMemo(() => weightChain('n2221', layers, t, 'H1', 'G1'), [layers, t]);
  const two = useMemo(() => weightChain('n2221', layers, t, 'A', 'H1'), [layers, t]);
  const engine = t.back[0].dw[0][0];
  const engineOne = t.back[1].dw[0][0];
  const [phase, setPhase] = useState(0);
  const [k1, setK1] = useState(1);
  const [k2, setK2] = useState(1);
  const [sel, setSel] = useState<EqSel>('term:0:0');
  const n = two.rows[0].terms.length;
  const [p1, p2] = two.rows;
  const path1 = rowMarks(p1, 'A');
  const path2 = rowMarks(p2, 'A');
  const pathOne = rowMarks(one.rows[0], 'H1');
  const propOne = useMemo(() => propagate(one.rows[0], false, t, layers), [one, t, layers]);
  const prop1 = useMemo(() => propagate(two.rows[0], true, t, layers), [two, t, layers]);
  const prop2 = useMemo(() => propagate(two.rows[1], true, t, layers), [two, t, layers]);

  // The equation shown in each step.
  const chain: Chain | null =
    phase === 0
      ? one
      : phase === 1
        ? null
        : phase === 2
          ? { ...two, rows: [{ ...p1, terms: p1.terms.slice(0, k1) }] }
          : phase === 3
            ? { ...two, rows: [p1, { ...p2, terms: p2.terms.slice(0, k2) }] }
            : two;

  // The network: the current path lit, a path already followed half-lit, the rest faded.
  const selMarks = chain && sel ? selectionMarks(chain, sel, phase === 0 ? 'H1' : 'A') : undefined;
  let strong: string[];
  let soft: string[] = [];
  if (phase === 0) strong = pathOne;
  else if (phase === 1) {
    strong = ['A', 'A-H1', 'H1'];
    soft = ['H1-G1', 'H1-G2', 'G1', 'G2'];
  } else if (phase === 2) strong = path1;
  else if (phase === 3) {
    strong = path2;
    soft = path1;
  } else strong = [...new Set([...path1, ...path2])];
  // A selected term's step is singled out on top of its path (the path stays lit; an earlier path stays half-lit).
  const focus = sel && !sel.startsWith('lhs') && selMarks ? selMarks : [];
  if (selMarks) strong = [...new Set([...strong, ...selMarks])];

  const go = (p: number) => {
    setPhase(p);
    setSel(
      p === 0
        ? 'term:0:0'
        : p === 2
          ? `term:0:${k1 - 1}`
          : p === 3
            ? `term:1:${k2 - 1}`
            : p >= 4
              ? 'lhs'
              : null,
    );
  };
  const reveal = () => {
    if (phase === 2 && k1 < n) {
      setSel(`term:0:${k1}`);
      setK1(k1 + 1);
    }
    if (phase === 3 && k2 < n) {
      setSel(`term:1:${k2}`);
      setK2(k2 + 1);
    }
  };
  const canNext = phase < STEPS.length - 1 && !(phase === 2 && k1 < n) && !(phase === 3 && k2 < n);
  const pathName = (sel: EqSel) =>
    phase === 0
      ? 'The path through G1'
      : sel?.startsWith('term:1:')
        ? 'Path 2 (through G2)'
        : 'Path 1 (through G1)';
  const selAt = (() => {
    const m = sel && /^term:(\d+):(\d+)$/.exec(sel);
    return m && chain && chain.rows[Number(m[1])]?.terms[Number(m[2])] ? [Number(m[1]), Number(m[2])] : null;
  })();
  const selProp = selAt ? (phase === 0 ? propOne : selAt[0] === 0 ? prop1 : prop2)[selAt[1]] : undefined;

  const narrative: ReactNode[] = [
    <>
      A <strong>second-layer weight</strong>, H1 → G1: one route to the loss, H1 → G1 → Out → L, so one
      product of four local derivatives. Select any factor.
    </>,
    <>
      A <strong>first-layer weight</strong>, A → H1. H1 feeds <strong>both</strong> G1 and G2 (half-lit), so a
      change in this weight reaches the loss along two routes. We follow them one at a time.
    </>,
    <>
      <strong>Path 1</strong>, A → H1 → G1 → Out → L. Reveal its factors from the loss backwards; each one
      turns the incoming gradient into the next.
    </>,
    <>
      <strong>Path 2</strong>, A → H1 → G2 → Out → L: the same weight, another route. Path 1 stays in view.
    </>,
    <>
      <strong>Both paths.</strong> The weight’s gradient is the sum of the two path contributions.
    </>,
    <>
      <strong>Compare</strong> the two kinds of weight.
    </>,
  ];

  return (
    <div className="p21-body">
      <div className="lr-s6">
        <div className="lr-s6-main" data-no-swipe>
          <NetDrawing
            id="n2221"
            layers={layers}
            t={t}
            label={`2–2–2–1 network for the 100 m² house; step ${phase + 1}: ${STEPS[phase]}`}
            selectedEdge={phase === 0 ? 'H1-G1' : 'A-H1'}
            highlight={strong}
            soft={soft}
            focus={focus}
            height={300}
          />
          <div className="lr-s6-bar">
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              onClick={() => go(phase - 1)}
              disabled={phase === 0}
              data-control="s6-back"
            >
              ← Back
            </button>
            <span className="lr-s6-step" data-value="s6-step">
              Step {phase + 1} of {STEPS.length}: {STEPS[phase]}
            </span>
            {(phase === 2 || phase === 3) && (
              <button
                type="button"
                className="lv-btn p22-btn-sm"
                onClick={reveal}
                disabled={(phase === 2 ? k1 : k2) >= n}
                data-control="s6-reveal"
              >
                Reveal the next term ({phase === 2 ? k1 : k2} of {n})
              </button>
            )}
            <button
              type="button"
              className="lv-btn lv-btn-primary p22-btn-sm"
              onClick={() => go(phase + 1)}
              disabled={!canNext}
              data-control="s6-next"
            >
              {phase < STEPS.length - 1 ? `Next: ${STEPS[phase + 1]} →` : 'Done'}
            </button>
          </div>
          {chain ? (
            <div className="lr-eq-wrap">
              <InteractiveEquation
                chain={chain}
                sel={sel}
                onSel={setSel}
                name="s6"
                fmt={f3}
                label={`Chain rule for the weight ${phase === 0 ? 'H1 to G1' : 'A to H1'}`}
                complete={phase === 0 || phase >= 4}
                rowMore={(r) => (phase === 2 ? k1 < n : phase === 3 && r === 1 ? k2 < n : false)}
                rowClass={(r) => (phase === 3 && r === 0 && selAt?.[0] !== 0 ? 'eq-row-soft' : undefined)}
                termClass={(r, k) => (selAt && r === selAt[0] && k < selAt[1] ? 'eq-frac-in' : undefined)}
              />
              {selAt && (
                <p className="lr-eq-legend" data-value="s6-legend">
                  <span className="lr-key-local">solid</span> the selected local derivative ·{' '}
                  <span className="lr-key-in">dotted</span> the factors before it: their product is the
                  incoming gradient
                </p>
              )}
              {phase === 2 && (
                <p className="lr-eq-after" data-value="s6-next-path">
                  + (path 2, through G2: next step)
                </p>
              )}
            </div>
          ) : (
            <div className="lr-eq-wrap lr-eq-words" data-value="s6-two-routes">
              <p>
                ∂L/∂w<sub>A→H1</sub> = (the contribution through G1) + (the contribution through G2)
              </p>
            </div>
          )}
        </div>
        <div className="p21-side">
          <Guide name="s6" steps={STEPS.map((text, i) => ({ text, done: phase > i }))} />
          <p className="p21-note lr-s6-narrative" data-value="s6-narrative">
            {narrative[phase]}
          </p>
          {selProp ? (
            <ComponentPanel p={selProp} path={pathName(sel)} />
          ) : chain && sel ? (
            <EquationExplain chain={chain} sel={sel} name="s6" empty={null} fmt={f3} />
          ) : null}
        </div>
      </div>

      <div className="lr-s6-below" aria-live="polite">
        {phase === 0 && (
          <div className="lr-s6-cards">
            <Strip
              props={propOne}
              row={0}
              sel={sel}
              onSel={setSel}
              name="s6-one-strip"
              label="Backpropagating along the path, from the loss to the weight"
              shown={propOne.length}
            />
            <p className="lr-why" data-value="s6-one-total">
              One path, so the gradient is this single product: ∂L/∂w<sub>H1→G1</sub> ={' '}
              <strong>{f3(one.total)}</strong>. The engine’s backward pass gives {f3(engineOne)}: the same.
            </p>
          </div>
        )}
        {phase === 2 && (
          <div className="lr-s6-cards">
            <Strip
              props={prop1}
              row={0}
              sel={sel}
              onSel={setSel}
              name="s6-strip-1"
              label="Backpropagating along path 1"
              shown={k1}
            />
            {k1 === n && (
              <p className="lr-why" data-value="s6-p1">
                Path 1’s contribution: {p1.terms.map((x) => term(x.value)).join(' × ')} ={' '}
                <strong>{f3(p1.product)}</strong>
              </p>
            )}
          </div>
        )}
        {phase === 3 && (
          <div className="lr-s6-cards">
            <Strip
              props={prop2}
              row={1}
              sel={sel}
              onSel={setSel}
              name="s6-strip-2"
              label="Backpropagating along path 2"
              shown={k2}
            />
            {k2 === n && (
              <p className="lr-why" data-value="s6-p2">
                Path 2’s contribution: {p2.terms.map((x) => term(x.value)).join(' × ')} ={' '}
                <strong>{f3(p2.product)}</strong>. It shares three terms with path 1 (the loss, H1’s sigmoid,
                the input) and differs where it passes through G2 instead of G1.
              </p>
            )}
          </div>
        )}
        {phase >= 4 && (
          <div className="lr-s6-cards">
            <div className="lr-why" data-value="s6-sum">
              <p className="lr-why-title">Why the two paths add</p>
              <ul className="lr-sum-rules">
                <li>
                  <strong>Within a path: multiply.</strong> Each step’s output is the next step’s input (chain
                  rule).
                </li>
                <li>
                  <strong>Across paths: add.</strong> The weight changes {v('a', 'H1')} once; that change
                  reaches L through G1 <em>and</em> through G2 at the same time, and the two effects add up.
                </li>
              </ul>
              <p className="lr-math">
                ∂L/∂{v('w', 'A→H1')} = ∂L/∂{v('w', 'A→H1')}|<sub>G1</sub> + ∂L/∂{v('w', 'A→H1')}|<sub>G2</sub>
              </p>
              <p className="lr-math lr-math-key" data-value="s6-sum-total">
                ∂L/∂w<sub>A→H1</sub> = path 1 + path 2 = {term(p1.product)} + {term(p2.product)} ={' '}
                <strong>{f3(two.total)}</strong>
              </p>
              <p data-value="s6-engine">
                Engine’s backward pass: ∂L/∂w<sub>A→H1</sub> = {f3(engine)}: the same number, the total rate
                at which this house’s loss changes with the weight.
              </p>
            </div>
            {phase === 5 && (
              <div className="lr-why" data-value="s6-compare">
                <table className="p21-table lr-compare">
                  <thead>
                    <tr>
                      <th scope="col">Second-layer weight (H1 → G1)</th>
                      <th scope="col">First-layer weight (A → H1)</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>One downstream path</td>
                      <td>Two downstream paths</td>
                    </tr>
                    <tr>
                      <td>One chain-rule product ({one.rows[0].terms.length} terms)</td>
                      <td>Sum of two chain-rule products ({n} terms each)</td>
                    </tr>
                    <tr>
                      <td>∂L/∂w = {f3(one.total)}</td>
                      <td>
                        ∂L/∂w = {term(p1.product)} + {term(p2.product)} = {f3(two.total)}
                      </td>
                    </tr>
                  </tbody>
                </table>
                <p>
                  The number of paths comes from the network’s connections: H1 feeds two neurons in the next
                  layer, so its incoming weights have two routes to the loss; G1 feeds only the output, so its
                  incoming weights have one.
                </p>
                <Closing>
                  A weight can influence the loss through one or more downstream paths. Its total gradient
                  accounts for the contributions from every relevant path.
                </Closing>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
