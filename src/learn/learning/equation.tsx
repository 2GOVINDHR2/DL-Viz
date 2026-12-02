/**
 * The interactive chain-rule equation (ADR-121). The equation itself is the control: every symbol (∂L, ∂a, ∂x, …)
 * and every fraction bar (one local derivative) is a button inside the written equation. Selecting one reports a
 * selection key; `selectionMarks` turns that key into the graph elements to highlight, and `EquationExplain` says
 * what was selected: for a derivative, the expression it comes from, the forward values it uses, its formula with
 * those values substituted, and its number.
 *
 * Selection keys: `sym:<id>` (a symbol, all its occurrences), `term:<row>:<index>` (one local derivative),
 * `lhs` (the whole gradient), `row:<row>` (one path's product).
 */
import type { ReactNode } from 'react';
import { rowMarks, type Chain, type Sym, type Term } from './chain';
import { f3 } from './format';

export type EqSel = string | null;

function symOf(chain: Chain, id: string): Sym | undefined {
  if (chain.lhs.num.id === id) return chain.lhs.num;
  if (chain.lhs.den.id === id) return chain.lhs.den;
  for (const r of chain.rows)
    for (const t of r.terms) {
      if (t.num.id === id) return t.num;
      if (t.den.id === id) return t.den;
    }
  return undefined;
}

function termOf(chain: Chain, sel: string): { term: Term; row: number; index: number } | undefined {
  const m = /^term:(\d+):(\d+)$/.exec(sel);
  if (!m) return undefined;
  const row = Number(m[1]);
  const index = Number(m[2]);
  const term = chain.rows[row]?.terms[index];
  return term ? { term, row, index } : undefined;
}

/** The graph elements (node ids, "from-to" connections) that a selection corresponds to. */
export function selectionMarks(chain: Chain, sel: EqSel, from?: string): string[] | undefined {
  if (!sel) return undefined;
  if (sel.startsWith('sym:')) return symOf(chain, sel.slice(4))?.marks;
  const t = termOf(chain, sel);
  if (t) return t.term.marks;
  const r = /^row:(\d+)$/.exec(sel);
  if (r) return rowMarks(chain.rows[Number(r[1])], from);
  if (sel === 'lhs') {
    const s = new Set<string>(from ? [from] : []);
    chain.rows.forEach((row) => rowMarks(row).forEach((m) => s.add(m)));
    chain.lhs.num.marks.forEach((m) => s.add(m));
    chain.lhs.den.marks.forEach((m) => s.add(m));
    return [...s];
  }
  return undefined;
}

function SymText({ s, d = true }: { s: Sym; d?: boolean }) {
  return (
    <>
      {d && '∂'}
      <var>{s.text}</var>
      {s.sub && <sub>{s.sub}</sub>}
    </>
  );
}

function SymButton({
  s,
  sel,
  onSel,
  name,
}: {
  s: Sym;
  sel: EqSel;
  onSel: (k: string) => void;
  name: string;
}) {
  const key = `sym:${s.id}`;
  return (
    <button
      type="button"
      className="eq-sym"
      aria-pressed={sel === key}
      aria-label={`Symbol ${s.text}${s.sub ? ` ${s.sub}` : ''}`}
      onClick={() => onSel(key)}
      data-control={`${name}-sym:${s.id}`}
    >
      <SymText s={s} />
    </button>
  );
}

/** One fraction: numerator symbol, fraction bar (the derivative), denominator symbol. */
function Frac({
  num,
  den,
  barKey,
  barLabel,
  sel,
  onSel,
  name,
  value,
  cls,
}: {
  num: Sym;
  den: Sym;
  barKey: string;
  barLabel: string;
  sel: EqSel;
  onSel: (k: string) => void;
  name: string;
  value?: string;
  /** An extra class (e.g. a factor of the incoming gradient). */
  cls?: string;
}) {
  return (
    <span
      className={`eq-frac${sel === barKey ? ' eq-frac-on' : ''}${cls ? ` ${cls}` : ''}`}
      data-frac={barKey}
    >
      <SymButton s={num} sel={sel} onSel={onSel} name={name} />
      <button
        type="button"
        className="eq-bar"
        aria-pressed={sel === barKey}
        aria-label={barLabel}
        onClick={() => onSel(barKey)}
        data-control={`${name}-${barKey}`}
      >
        <span aria-hidden="true" />
      </button>
      <SymButton s={den} sel={sel} onSel={onSel} name={name} />
      {value !== undefined && (
        <span className="eq-val" data-value={`${name}-val-${barKey}`}>
          {value}
        </span>
      )}
    </span>
  );
}

const plain = (s: Sym) => `${s.text}${s.sub ? ` ${s.sub}` : ''}`;

export function InteractiveEquation({
  chain,
  sel,
  onSel,
  name,
  revealed,
  label,
  showValues = true,
  fmt = f3,
  complete = true,
  rowClass,
  rowMore,
  termClass,
}: {
  chain: Chain;
  sel: EqSel;
  onSel: (k: string) => void;
  /** Prefix of the controls' names (data-control). */
  name: string;
  /** Which derivatives show their number under the fraction (all, when not given). */
  revealed?: (key: string) => boolean;
  label: string;
  showValues?: boolean;
  /** Number format (3 decimals by default). */
  fmt?: (v: number) => string;
  /** False while only some of the terms are written: the result stays unknown and the rows end in "× …". */
  complete?: boolean;
  /** An extra class for a row (e.g. a path already followed, shown subdued). */
  rowClass?: (row: number) => string | undefined;
  /** Whether a row ends in "× …" (terms still to come); by default, every row while the equation is incomplete. */
  rowMore?: (row: number) => boolean;
  /** An extra class for one term (e.g. the factors that make up the incoming gradient). */
  termClass?: (row: number, index: number) => string | undefined;
}) {
  const show = (k: string) => showValues && (revealed ? revealed(k) : true);
  const allShown = chain.rows.every((r, ri) => r.terms.every((_, ti) => show(`term:${ri}:${ti}`)));
  const multi = chain.rows.length > 1;
  return (
    <div className="eq" role="group" aria-label={label} data-equation={name}>
      <div className="eq-line">
        <Frac
          num={chain.lhs.num}
          den={chain.lhs.den}
          barKey="lhs"
          barLabel={`Derivative of ${plain(chain.lhs.num)} with respect to ${plain(chain.lhs.den)}: the result`}
          sel={sel}
          onSel={onSel}
          name={name}
          value={
            showValues && allShown && complete && (revealed ? revealed('lhs') : true)
              ? fmt(chain.total)
              : showValues
                ? '?'
                : undefined
          }
        />
        <span className="eq-op">=</span>
        <span className={multi ? 'eq-rows' : 'eq-row-one'}>
          {chain.rows.map((r, ri) => (
            <span key={ri} className={`eq-row${rowClass?.(ri) ? ` ${rowClass(ri)}` : ''}`} data-row={ri}>
              {ri > 0 && <span className="eq-op">+</span>}
              {multi && <span className="eq-paren">(</span>}
              {r.terms.map((t, ti) => (
                <span key={ti} className="eq-term">
                  {ti > 0 && <span className="eq-op">×</span>}
                  <Frac
                    num={t.num}
                    den={t.den}
                    barKey={`term:${ri}:${ti}`}
                    cls={termClass?.(ri, ti)}
                    barLabel={`Derivative of ${plain(t.num)} with respect to ${plain(t.den)}`}
                    sel={sel}
                    onSel={onSel}
                    name={name}
                    value={show(`term:${ri}:${ti}`) ? fmt(t.value) : showValues ? '?' : undefined}
                  />
                </span>
              ))}
              {(rowMore ? rowMore(ri) : !complete) && <span className="eq-op eq-more">× …</span>}
              {multi && <span className="eq-paren">)</span>}
              {multi && (
                <button
                  type="button"
                  className="eq-path"
                  aria-pressed={sel === `row:${ri}`}
                  onClick={() => onSel(`row:${ri}`)}
                  data-control={`${name}-row:${ri}`}
                >
                  {r.label || 'this path'}
                </button>
              )}
            </span>
          ))}
        </span>
      </div>
    </div>
  );
}

function Row({ k, children }: { k: string; children: ReactNode }) {
  return (
    <div>
      <dt>{k}</dt>
      <dd>{children}</dd>
    </div>
  );
}

/** What the current selection is, with its numbers. */
export function EquationExplain({
  chain,
  sel,
  name,
  empty,
  resultNote,
  fmt = f3,
}: {
  chain: Chain;
  sel: EqSel;
  name: string;
  empty: ReactNode;
  /** Shown with the result (e.g. the engine's own value). */
  resultNote?: ReactNode;
  fmt?: (v: number) => string;
}) {
  if (!sel) return <div className="eq-explain eq-explain-empty">{empty}</div>;
  if (sel.startsWith('sym:')) {
    const s = symOf(chain, sel.slice(4));
    if (!s) return null;
    return (
      <div className="eq-explain" aria-live="polite" data-value={`${name}-explain`} data-kind="symbol">
        <p className="eq-explain-title">
          Symbol <SymText s={s} d={false} />
        </p>
        <p>{s.meaning}</p>
      </div>
    );
  }
  const t = termOf(chain, sel);
  if (t) {
    const { term } = t;
    return (
      <div className="eq-explain" aria-live="polite" data-value={`${name}-explain`} data-kind="derivative">
        <p className="eq-explain-title">
          Local derivative{' '}
          <span className="eq-inline">
            ∂<var>{term.num.text}</var>
            {term.num.sub && <sub>{term.num.sub}</sub>} / ∂<var>{term.den.text}</var>
            {term.den.sub && <sub>{term.den.sub}</sub>}
          </span>
        </p>
        <p>{term.meaning}</p>
        <dl className="eq-facts">
          <Row k="From">{term.expr}</Row>
          <Row k="Value used">{term.uses}</Row>
          <Row k="Derivative">{term.formula}</Row>
          <Row k="Result">
            <span data-value={`${name}-term-result`}>
              {term.sub ? `${term.sub} = ` : ''}
              <strong>{fmt(term.value)}</strong>
            </span>
          </Row>
        </dl>
      </div>
    );
  }
  const r = /^row:(\d+)$/.exec(sel);
  if (r) {
    const row = chain.rows[Number(r[1])];
    return (
      <div className="eq-explain" aria-live="polite" data-value={`${name}-explain`} data-kind="path">
        <p className="eq-explain-title">The path {row.label}</p>
        <p>One route by which the weight affects the loss. Along it, the local derivatives multiply:</p>
        <p className="eq-calc" data-value={`${name}-row-product`}>
          {row.terms.map((x) => fmt(x.value)).join(' × ')} = <strong>{fmt(row.product)}</strong>
        </p>
      </div>
    );
  }
  if (sel === 'lhs') {
    const calc =
      chain.rows.length === 1
        ? chain.rows[0].terms.map((x) => fmt(x.value)).join(' × ')
        : chain.rows.map((row) => (row.product < 0 ? `(${fmt(row.product)})` : fmt(row.product))).join(' + ');
    return (
      <div className="eq-explain" aria-live="polite" data-value={`${name}-explain`} data-kind="result">
        <p className="eq-explain-title">
          The result{' '}
          <span className="eq-inline">
            ∂<var>{chain.lhs.num.text}</var>
            {chain.lhs.num.sub && <sub>{chain.lhs.num.sub}</sub>} / ∂<var>{chain.lhs.den.text}</var>
            {chain.lhs.den.sub && <sub>{chain.lhs.den.sub}</sub>}
          </span>
        </p>
        <p>{chain.lhs.meaning}</p>
        {chain.rows.length > 1 && (
          <p>Each path’s product is added: the weight affects the loss along every path.</p>
        )}
        <p className="eq-calc" data-value={`${name}-total`}>
          {calc} = <strong>{fmt(chain.total)}</strong>
        </p>
        {resultNote}
      </div>
    );
  }
  return null;
}
