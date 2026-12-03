/**
 * Stage 3, "How does gradient descent update parameters?" (ADR-135): where the gradient in the update comes from.
 * Used only by that passage's current implementation (`S2Update`), under its "∂L/∂θ" explanation.
 *
 * For one house, the chain rule over every path from the parameter to that house's loss Lᵢ = (ŷᵢ − yᵢ)² — Stage 2's
 * `weightChain`, with the engine's forward values substituted, shown with Stage 2's interactive equation and
 * derivation panel. For a bias, the same paths, whose last factor is ∂z/∂b = 1 instead of ∂z/∂w. Then the three houses'
 * results averaged: L = ⅓ΣLᵢ, so ∂L/∂θ = ⅓Σ∂Lᵢ/∂θ, the gradient in the update. Unit tests check every house's chain
 * against the engine's back-propagated gradient, and the mean against `Trainer.step()`.
 */
import { weightChain, type Chain, type Sym, type Term } from './chain';
import { DerivationPanel } from './derive';
import { InteractiveEquation, type EqSel } from './equation';
import { HOUSES, NODES, type Layer } from './experiment';
import type { Trace } from './gradients';
import { houseGrad } from './s3-runs';
import { fx } from './s3common';
import { Tex, tn, tp, texName } from './s3viz';
import type { ParamRef } from './train';

/** One house's chain rule for a weight or a bias of the 2–2–2–1 network. */
export function paramChain(layers: Layer[], t: Trace, p: ParamRef): Chain {
  if (p.kind === 'w') return weightChain('n2221', layers, t, p.from!, p.to);
  // A bias: the paths of any weight into the same neuron, with ∂z/∂w (the weight's input) replaced by ∂z/∂b = 1.
  const L = NODES.n2221;
  const l = L.findIndex((layer) => layer.includes(p.to));
  const c = weightChain('n2221', layers, t, L[l - 1][0], p.to);
  const b: Sym = { id: `b_${p.to}`, text: 'b', sub: p.to, meaning: `the bias of ${p.to}`, marks: [p.to] };
  const rows = c.rows.map((r) => {
    const last = r.terms[r.terms.length - 1];
    const one: Term = {
      key: `${last.num.id}/db`,
      num: last.num,
      den: b,
      expr: p.to === 'Out' ? 'ŷ = Σ w·a + b' : `z = Σ w·a + b (${p.to})`,
      uses: 'nothing: the bias is added once',
      formula: '1',
      value: 1,
      meaning: `How much ${p.to === 'Out' ? 'the prediction' : `${p.to}'s pre-activation`} changes when the bias changes slightly: by exactly as much.`,
      marks: [p.to],
      kind: 'bias',
      at: p.to,
    };
    const terms = [...r.terms.slice(0, -1), one];
    return { ...r, terms, product: terms.reduce((s, x) => s * x.value, 1) };
  });
  return {
    lhs: {
      num: c.lhs.num,
      den: b,
      meaning: `How much this house's loss changes when the bias of ${p.to} changes slightly: its gradient.`,
    },
    rows,
    total: rows.reduce((s, r) => s + r.product, 0),
  };
}

export function GradTrace({
  p,
  layers,
  traces,
  grad,
  house,
  setHouse,
  sel,
  setSel,
  name,
}: {
  p: ParamRef;
  layers: Layer[];
  /** The engine's forward and backward pass for each house. */
  traces: Trace[];
  /** The gradient used in the update (the engine's). */
  grad: number;
  house: number;
  setHouse: (i: number) => void;
  sel: EqSel;
  setSel: (s: EqSel) => void;
  name: string;
}) {
  const per = traces.map((t) => houseGrad(t, p));
  const chain = paramChain(layers, traces[house], p);
  const n = texName(p);
  const what = p.kind === 'w' ? 'weight' : 'bias';
  const terms = per.map((g, i) => (i === house ? `\\boxed{${tp(g)}}` : tp(g))).join(' + ');
  return (
    <div className="s3-gtrace" data-value={`${name}`} data-house={house}>
      <div className="s3-gtrace-head">
        <p className="s3-why-title">Where the three numbers come from</p>
        <div className="lv-row s3-choices" role="group" aria-label="House">
          {HOUSES.map((h, i) => (
            <button
              key={h.id}
              type="button"
              className="lv-btn p22-btn-sm"
              aria-pressed={house === i}
              onClick={() => {
                setHouse(i);
                setSel('lhs');
              }}
              data-control={`${name}-h:${i}`}
            >
              House {i + 1}: <span data-value={`${name}-hg-${i}`}>{fx(per[i])}</span>
            </button>
          ))}
        </div>
      </div>
      <p className="p21-hint">
        House {house + 1} ({HOUSES[house].area} m², {HOUSES[house].rooms} rooms): its loss Lᵢ = (ŷᵢ − yᵢ)²
        depends on this {what} through {chain.rows.length === 1 ? 'one path' : `${chain.rows.length} paths`}{' '}
        in the network. The chain rule multiplies the local derivatives along each path, using this house’s
        forward values, and adds the paths. Select any factor to see where it comes from; the network below
        shows this house’s values.
      </p>
      <div className="lr-eq-wrap">
        <InteractiveEquation
          chain={chain}
          sel={sel}
          onSel={setSel}
          name={`${name}-eq`}
          fmt={(x) => fx(x)}
          label={`Chain rule for the ${what} ${p.id} on house ${house + 1}`}
        />
      </div>
      <div className="s3-stage s3-stage-even">
        <DerivationPanel chain={chain} sel={sel} name={`${name}-eq`} engine={per[house]} />
        <div data-value={`${name}-mean`}>
          <p className="s3-why-title">The three houses averaged</p>
          <p className="p21-hint">
            L = ⅓(L₁ + L₂ + L₃), so its gradient is the mean of the three houses’ gradients.
          </p>
          <Tex
            block
            name={`${name}-mean-math`}
            tex={`\\frac{\\partial L}{\\partial ${n}} = \\tfrac13\\big(${terms}\\big) = ${tn(grad)}`}
          />
        </div>
      </div>
    </div>
  );
}
