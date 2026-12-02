/**
 * The derivation panel under a chain-rule equation (ADR-127), shared by Section 4 (backpropagation through a deeper
 * network) and Section 5 (gradient inspection). For the selected factor it shows, in equations rather than prose:
 *
 *   Original operation → Differentiate → Substitute → Result → Contribution
 *
 * Every number comes from the factor itself (`chain.ts`, built from the engine's forward values) or, for a gradient
 * calculated earlier in the backward pass, from that step's own equation and the engine. The selected result or
 * path shows the products, the sum and the engine's value.
 */
import type { ReactNode } from 'react';
import type { BackStep, Chain, Sym, Term } from './chain';
import type { EqSel } from './equation';

const f3 = (v: number) => (v.toFixed(3) === '-0.000' ? '0.000' : v.toFixed(3)).replace('-', '−');
const p3 = (v: number) => (v < 0 ? `(${f3(v)})` : f3(v));
const v = (letter: string, n: string) => (
  <>
    {letter}
    <sub>{n}</sub>
  </>
);
const S = (s: Sym) => (s.sub ? v(s.text, s.sub) : <>{s.text}</>);
/** "∂num/∂den" for a factor or a result. */
export const D = (num: Sym, den: Sym) => (
  <span className="lr-d">
    ∂{S(num)}/∂{S(den)}
  </span>
);
const W = (a: string, b: string) => (
  <>
    w<sub>{`${a}→${b}`}</sub>
  </>
);

const KIND: Record<string, string> = {
  loss: 'Squared-error loss',
  out: 'Output’s weighted sum',
  sigmoid: 'Sigmoid',
  between: 'Weighted sum',
  weight: 'Weighted sum',
  grad: 'Gradient calculated earlier',
  bias: 'Weighted sum (bias)',
};

interface Parts {
  where: ReactNode;
  original: ReactNode[];
  differentiate: ReactNode[];
  substitute: ReactNode;
}

/** The operation a factor differentiates, its differentiation and its substitution, from the factor's own numbers. */
function parts(t: Term, steps?: BackStep[]): Parts {
  const n = t.nums ?? {};
  const at = t.at ?? '';
  const from = t.from ?? '';
  switch (t.kind) {
    case 'loss':
      return {
        where: 'Loss L, from the output ŷ',
        original: [
          <>
            L = (ŷ − y)<sup>2</sup>
          </>,
        ],
        differentiate: [<>∂L/∂ŷ = 2(ŷ − y) · ∂(ŷ − y)/∂ŷ</>, <>= 2(ŷ − y) · 1 = 2(ŷ − y)</>],
        substitute: (
          <>
            ŷ = {f3(n.yhat)} (forward pass), y = {n.y} (target): 2 × ({f3(n.yhat)} − {n.y})
          </>
        ),
      };
    case 'out':
      return {
        where: <>Connection {at} → Out</>,
        original: [
          <>
            ŷ = {W('G1', 'Out')}·{v('a', 'G1')} + {W('G2', 'Out')}·{v('a', 'G2')} + {v('b', 'Out')}
          </>,
        ],
        differentiate: [
          <>
            ∂ŷ/∂{v('a', at)} = {W(at, 'Out')} + 0 + 0
          </>,
        ],
        substitute: (
          <>
            {W(at, 'Out')} = {f3(t.value)} (network weight)
          </>
        ),
      };
    case 'sigmoid':
      return {
        where: <>Neuron {at}</>,
        original: [
          <>
            {v('a', at)} = σ({v('z', at)}), σ(z) = 1 / (1 + e<sup>−z</sup>)
          </>,
        ],
        differentiate: [
          <>
            dσ/dz = e<sup>−z</sup> / (1 + e<sup>−z</sup>)<sup>2</sup>
          </>,
          <>= σ(z) · (1 − σ(z))</>,
          <>
            ∂{v('a', at)}/∂{v('z', at)} = {v('a', at)}(1 − {v('a', at)})
          </>,
        ],
        substitute: (
          <>
            {v('a', at)} = σ({f3(n.z)}) = {f3(n.a)} (forward pass): {f3(n.a)} × (1 − {f3(n.a)})
          </>
        ),
      };
    case 'between':
      return {
        where: (
          <>
            Connection {from} → {at}
          </>
        ),
        original: [
          <>
            {v('z', at)} = {W('H1', at)}·{v('a', 'H1')} + {W('H2', at)}·{v('a', 'H2')} + {v('b', at)}
          </>,
        ],
        differentiate: [
          <>
            ∂{v('z', at)}/∂{v('a', from)} = {W(from, at)} + 0 + 0
          </>,
        ],
        substitute: (
          <>
            {W(from, at)} = {f3(t.value)} (network weight)
          </>
        ),
      };
    case 'weight': {
      const input = from === 'A' || from === 'R';
      const src = input ? v('x', from) : v('a', from);
      const target = at === 'Out' ? <>ŷ</> : v('z', at);
      const srcs = at === 'Out' ? ['G1', 'G2'] : at.startsWith('G') ? ['H1', 'H2'] : ['A', 'R'];
      return {
        where: (
          <>
            Connection {from} → {at}
          </>
        ),
        original: [
          <>
            {target} ={' '}
            {srcs.map((s, i) => (
              <span key={s}>
                {i > 0 && ' + '}
                {W(s, at)}·{input ? v('x', s) : v('a', s)}
              </span>
            ))}{' '}
            + {v('b', at)}
          </>,
        ],
        differentiate: [
          <>
            ∂{target}/∂{W(from, at)} = {src} + 0 + 0
          </>,
        ],
        substitute: (
          <>
            {src} = {f3(t.value)} (
            {from === 'A'
              ? 'area ÷ 100'
              : from === 'R'
                ? 'number of rooms'
                : `${from}’s activation, forward pass`}
            )
          </>
        ),
      };
    }
    case 'bias': {
      const target = at === 'Out' ? <>ŷ</> : v('z', at);
      const srcs = at === 'Out' ? ['G1', 'G2'] : at.startsWith('G') ? ['H1', 'H2'] : ['A', 'R'];
      const input = at.startsWith('H');
      return {
        where: <>Neuron {at}</>,
        original: [
          <>
            {target} ={' '}
            {srcs.map((s, i) => (
              <span key={s}>
                {i > 0 && ' + '}
                {W(s, at)}·{input ? v('x', s) : v('a', s)}
              </span>
            ))}{' '}
            + {v('b', at)}
          </>,
        ],
        differentiate: [
          <>
            ∂{target}/∂{v('b', at)} = 0 + 0 + 1 = 1
          </>,
        ],
        substitute: <>nothing to substitute: the bias is added once, so its derivative is 1</>,
      };
    }
    case 'grad':
    default: {
      const step = steps?.find((s) => s.id === from);
      const row = step?.chain.rows;
      return {
        where: <>Calculated earlier in the backward pass</>,
        original: step
          ? [
              <>
                {D(step.chain.lhs.num, step.chain.lhs.den)} ={' '}
                {row!.map((r, i) => (
                  <span key={i}>
                    {i > 0 && ' + '}
                    {r.terms.map((x, k) => (
                      <span key={k}>
                        {k > 0 && ' · '}
                        {D(x.num, x.den)}
                      </span>
                    ))}
                  </span>
                ))}
              </>,
            ]
          : [<>{D(t.num, t.den)}</>],
        differentiate: [],
        substitute: step ? (
          <>{row!.map((r) => r.terms.map((x) => p3(x.value)).join(' × ')).join(' + ')}</>
        ) : (
          <>{f3(t.value)}</>
        ),
      };
    }
  }
}

/** The selected factor inside its row: the factors before it (the incoming gradient), it, and the rest. */
function Contribution({ chain, row, k }: { chain: Chain; row: number; k: number }) {
  const r = chain.rows[row];
  const before = r.terms.slice(0, k).reduce((p, x) => p * x.value, 1);
  return (
    <>
      <span className="lr-dv-math">
        {r.terms.map((x, i) => (
          <span key={i} className={i === k ? 'lr-dv-sel' : i < k ? 'lr-dv-in' : undefined}>
            {i > 0 && ' × '}
            {p3(x.value)}
          </span>
        ))}{' '}
        = {f3(r.product)}
        {chain.rows.length > 1 ? `  (${r.label})` : ''}
      </span>
      {k > 0 && (
        <span className="lr-dv-math lr-dv-note">
          incoming {f3(before)} × this {f3(r.terms[k].value)} = {f3(before * r.terms[k].value)}
        </span>
      )}
    </>
  );
}

export function DerivationPanel({
  chain,
  sel,
  name,
  steps,
  engine,
  onOpen,
}: {
  chain: Chain;
  sel: EqSel;
  name: string;
  /** The backward-pass steps, for factors that are gradients calculated earlier. */
  steps?: BackStep[];
  /** The engine's value of the equation's result. */
  engine?: number;
  /** Open an earlier step's equation (for a 'grad' factor). */
  onOpen?: (stepId: string) => void;
}) {
  if (!sel)
    return (
      <div className="lr-dv lr-dv-empty" data-value={`${name}-derive`}>
        Select a factor in the equation (its fraction bar), a symbol, a path, or the result on the left.
      </div>
    );
  const m = /^term:(\d+):(\d+)$/.exec(sel);
  if (m) {
    const row = Number(m[1]);
    const k = Number(m[2]);
    const t = chain.rows[row]?.terms[k];
    if (!t) return null;
    const p = parts(t, steps);
    return (
      <div className="lr-dv" aria-live="polite" data-value={`${name}-derive`} data-kind={t.kind}>
        <div className="lr-dv-head">
          <span className="lr-comp-d">{D(t.num, t.den)}</span>
          <span className="lr-comp-chip">{p.where}</span>
          <span className="lr-comp-chip lr-comp-chip-op">{KIND[t.kind ?? 'weight']}</span>
          {t.kind === 'grad' && onOpen && (
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              onClick={() => onOpen(t.from!)}
              data-control={`${name}-open`}
            >
              Open its equation
            </button>
          )}
        </div>
        <dl className="lr-dv-grid">
          <dt>{t.kind === 'grad' ? 'Its equation' : 'Original operation'}</dt>
          <dd>
            {p.original.map((x, i) => (
              <span key={i} className="lr-dv-math">
                {x}
              </span>
            ))}
          </dd>
          {p.differentiate.length > 0 && (
            <>
              <dt>Differentiate</dt>
              <dd>
                {p.differentiate.map((x, i) => (
                  <span key={i} className="lr-dv-math">
                    {x}
                  </span>
                ))}
              </dd>
            </>
          )}
          <dt>Substitute</dt>
          <dd className="lr-dv-math" data-value={`${name}-derive-sub`}>
            {p.substitute}
          </dd>
          <dt>Result</dt>
          <dd>
            <span className="lr-dv-result" data-value={`${name}-derive-result`}>
              {D(t.num, t.den)} = {f3(t.value)}
            </span>
          </dd>
          <dt>Contribution</dt>
          <dd data-value={`${name}-derive-contrib`}>
            <Contribution chain={chain} row={row} k={k} />
          </dd>
        </dl>
      </div>
    );
  }
  const r = /^row:(\d+)$/.exec(sel);
  if (r || sel === 'lhs') {
    const rows = r ? [chain.rows[Number(r[1])]] : chain.rows;
    return (
      <div
        className="lr-dv"
        aria-live="polite"
        data-value={`${name}-derive`}
        data-kind={r ? 'row' : 'result'}
      >
        <div className="lr-dv-head">
          <span className="lr-comp-d">{D(chain.lhs.num, chain.lhs.den)}</span>
          <span className="lr-comp-chip">{r ? rows[0].label || 'the path' : 'the result'}</span>
        </div>
        <dl className="lr-dv-grid">
          <dt>Chain rule</dt>
          <dd>
            {rows.map((row, i) => (
              <span key={i} className="lr-dv-math">
                {i > 0 || (r && chain.rows.length > 1) ? '+ ' : ''}
                {row.terms.map((x, k) => (
                  <span key={k}>
                    {k > 0 && ' · '}
                    {D(x.num, x.den)}
                  </span>
                ))}
                {row.label && <span className="lr-dv-note"> ({row.label})</span>}
              </span>
            ))}
          </dd>
          <dt>Substitute</dt>
          <dd>
            {rows.map((row, i) => (
              <span key={i} className="lr-dv-math" data-value={`${name}-derive-row-${i}`}>
                {row.terms.map((x) => p3(x.value)).join(' × ')} = {f3(row.product)}
              </span>
            ))}
          </dd>
          <dt>Result</dt>
          <dd>
            <span className="lr-dv-result" data-value={`${name}-derive-result`}>
              {r ? (
                <>
                  {rows[0].label ? `${rows[0].label}: ` : ''}
                  {f3(rows[0].product)}
                </>
              ) : (
                <>
                  {D(chain.lhs.num, chain.lhs.den)} ={' '}
                  {chain.rows.length > 1 ? `${chain.rows.map((x) => p3(x.product)).join(' + ')} = ` : ''}
                  {f3(chain.total)}
                </>
              )}
            </span>
          </dd>
          {!r && engine !== undefined && (
            <>
              <dt>Engine</dt>
              <dd className="lr-dv-math" data-value={`${name}-derive-engine`}>
                backward pass: {f3(engine)}
              </dd>
            </>
          )}
          {!r && chain.rows.length > 1 && (
            <>
              <dt>Why +</dt>
              <dd className="lr-dv-note">
                Each row is a separate route to the loss; the change in L is the sum of the routes’ changes.
              </dd>
            </>
          )}
        </dl>
      </div>
    );
  }
  // A symbol: what it stands for, with its value.
  const id = sel.slice(4);
  const sym =
    [chain.lhs.num, chain.lhs.den, ...chain.rows.flatMap((x) => x.terms.flatMap((y) => [y.num, y.den]))].find(
      (s) => s.id === id,
    ) ?? null;
  return (
    <div className="lr-dv" aria-live="polite" data-value={`${name}-derive`} data-kind="symbol">
      <div className="lr-dv-head">
        <span className="lr-comp-d">{sym ? S(sym) : id}</span>
      </div>
      <p className="lr-dv-math">{sym?.meaning}</p>
    </div>
  );
}
