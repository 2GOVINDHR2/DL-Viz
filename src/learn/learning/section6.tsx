/**
 * Stage 2, Section 6 — Tracing one weight's gradient (ADR-125). The interactive end of Section 5: the same network
 * and house, with every forward value and every gradient from the backward pass already on it. Nothing is replayed.
 *
 * - Select any of the ten weights (A → H1 to start): its paths to the loss are found by `weightChain`.
 * - Select a path (or all of them): it is lit, the others stay half-lit, and its chain-rule row is picked out.
 * - Select any term: its full explanation (`TermDetail`, as in Section 4), with its part in the path.
 * - The path contributions, their sum, and the engine's backward-pass gradient, side by side.
 *
 * It ends Stage 2 with the question that leads to Stage 3. Nothing changes a parameter.
 */
import { useMemo, useState } from 'react';
import { LayeredNet } from '../page22/viz';
import { backprop, useBackprop } from './backprop';
import { allWeights, rowMarks, weightChain, weightInfo } from './chain';
import { EquationExplain, InteractiveEquation, selectionMarks, type EqSel } from './equation';
import { HOUSES, NODES, useNet } from './experiment';
import { traceHouse } from './gradients';
import { HousePicker, drawn } from './netdraw';
import { TermDetail } from './section4';
import { Closing } from './Stage1';

const f3 = (v: number) => (v.toFixed(3) === '-0.000' ? '0.000' : v.toFixed(3)).replace('-', '−');
const p3 = (v: number) => (v < 0 ? `(${f3(v)})` : f3(v));

export function S6Inspect() {
  const layers = useNet('n2221');
  const { house, done } = useBackprop();
  const t = useMemo(() => traceHouse(layers, HOUSES[house]), [layers, house]);
  const [edge, setEdge] = useState<[string, string]>(['A', 'H1']);
  const [path, setPath] = useState<number | 'all'>('all');
  const [sel, setSel] = useState<EqSel>(null);
  const [seen, setSeen] = useState<Set<string>>(new Set(['A-H1']));
  const chain = useMemo(() => weightChain('n2221', layers, t, edge[0], edge[1]), [layers, t, edge]);
  const info = weightInfo('n2221', layers, edge[0], edge[1]);
  const engine = t.back[info.layer].dw[info.j][info.i];
  const rows = chain.rows;
  const multi = rows.length > 1;
  const cur = path === 'all' || path >= rows.length ? 'all' : path;

  const pick = (f: string, to: string) => {
    setEdge([f, to]);
    setSel(null);
    setSeen(new Set(seen).add(`${f}-${to}`));
    const n = weightChain('n2221', layers, t, f, to).rows.length;
    if (path !== 'all' && path >= n) setPath('all');
  };
  const onSel = (k: string) => {
    setSel(k);
    const r = /^row:(\d+)$/.exec(k);
    if (r) setPath(Number(r[1]));
    const m = /^term:(\d+):/.exec(k);
    if (m && multi && cur !== 'all' && Number(m[1]) !== cur) setPath(Number(m[1]));
    if (k === 'lhs') setPath('all');
  };

  // The completed network: values above, ∂L/∂z below, every weight's gradient on its connection.
  const values: Record<string, string> = {};
  NODES.n2221.forEach((ids, l) =>
    ids.forEach((n, j) => (values[n] = l === 0 ? f3(t.x[j]) : f3(t.layers[l - 1].a[j]))),
  );
  values.Out = f3(t.yhat);
  values.L = f3(t.loss);
  const notes: Record<string, string> = { Out: `∂L/∂ŷ ${f3(t.dyhat)}` };
  NODES.n2221[1].forEach((n, j) => (notes[n] = `∂L/∂z ${f3(t.back[0].dz[j])}`));
  NODES.n2221[2].forEach((n, j) => (notes[n] = `∂L/∂z ${f3(t.back[1].dz[j])}`));
  const grad = (f: string, to: string) => {
    const wi = weightInfo('n2221', layers, f, to);
    return t.back[wi.layer].dw[wi.j][wi.i];
  };
  const pathMarks = rows.map((r) => rowMarks(r, edge[0]));
  const strong = cur === 'all' ? [...new Set(pathMarks.flat())] : pathMarks[cur];
  const soft = cur === 'all' ? [] : [...new Set(pathMarks.filter((_, i) => i !== cur).flat())];
  const term = (() => {
    const m = sel && /^term:(\d+):(\d+)$/.exec(sel);
    return m ? { row: Number(m[1]), t: rows[Number(m[1])]?.terms[Number(m[2])] } : null;
  })();
  const focus = term?.t ? term.t.marks : sel?.startsWith('sym:') ? (selectionMarks(chain, sel) ?? []) : [];
  const pathName = (i: number) => (multi ? `Path ${i + 1} (${rows[i].label})` : 'The path');
  const pathText = (i: number) => {
    const via = rows[i].label ? rows[i].label.replace('through ', '').split(', ') : [];
    return [edge[0], edge[1], ...via, ...(edge[1] === 'Out' ? [] : ['Out']), 'L'].join(' → ');
  };

  return (
    <div className="p21-body">
      <p className="p21-lede" data-value="s8-start">
        {done
          ? 'The network as Section 5 left it: every value and every gradient is in place.'
          : 'The network with its forward values and every gradient, from the engine’s backward pass.'}{' '}
        Select any weight to see how its gradient is built.
      </p>
      <div className="lr-s6">
        <div className="lr-s6-main" data-no-swipe>
          <HousePicker value={house} set={backprop.setHouse} name="s8" />
          <div className="lr-net lr-net-n2221">
            <LayeredNet
              label={`2–2–2–1 network with all gradients; selected weight ${edge[0]} to ${edge[1]}`}
              layers={drawn('n2221')}
              values={values}
              boxIds={['L']}
              notes={notes}
              edgeLabel={(f, to) => (to === 'L' ? null : `∇ ${f3(grad(f, to))}`)}
              selectedEdge={`${edge[0]}-${edge[1]}`}
              onSelectEdge={(f, to) => to !== 'L' && pick(f, to)}
              edgeName={(f, to) =>
                to === 'L'
                  ? 'Prediction to loss (not a weight)'
                  : `Weight ${f} to ${to}, gradient ${f3(grad(f, to))}`
              }
              highlight={strong}
              soft={soft}
              focus={focus}
              height={320}
              maxGap={112}
            />
          </div>
          <div className="lr-s8-paths" role="group" aria-label="Paths to the loss" data-value="s8-paths">
            <span className="lr-steps-label">
              {rows.length} path{rows.length > 1 ? 's' : ''} to the loss
            </span>
            {rows.map((_, i) => (
              <button
                key={i}
                type="button"
                className="lv-btn p22-btn-sm"
                aria-pressed={cur === i}
                onClick={() => {
                  setPath(i);
                  setSel(`row:${i}`);
                }}
                data-control={`s8-path:${i}`}
              >
                {pathText(i)}
              </button>
            ))}
            {multi && (
              <button
                type="button"
                className="lv-btn p22-btn-sm"
                aria-pressed={cur === 'all'}
                onClick={() => {
                  setPath('all');
                  setSel('lhs');
                }}
                data-control="s8-path:all"
              >
                All paths together
              </button>
            )}
          </div>
          <div className="lr-eq-wrap">
            <InteractiveEquation
              chain={chain}
              sel={sel}
              onSel={onSel}
              name="s8"
              fmt={f3}
              label={`Chain rule for the weight ${edge[0]} to ${edge[1]}`}
              rowClass={(r) => (cur !== 'all' && r !== cur ? 'eq-row-soft' : undefined)}
            />
          </div>
        </div>
        <div className="p21-side">
          <div className="lr-why" data-value="s8-weight">
            <p className="lr-why-title">
              Weight {edge[0]} → {edge[1]} = {f3(info.w)}
            </p>
            <p>
              From {edge[0]} ({edge[0] === 'A' || edge[0] === 'R' ? 'an input' : 'a hidden neuron'}, value{' '}
              {values[edge[0]]}) into {edge[1] === 'Out' ? 'the output neuron' : `hidden neuron ${edge[1]}`}.{' '}
              {rows.length === 1
                ? 'Its effect reaches the loss along one path.'
                : `Its effect reaches the loss along ${rows.length} paths, because ${edge[1]} feeds ${rows.length} neurons in the next layer.`}
            </p>
            <table className="p21-table lr-compare" data-value="s8-compare">
              <tbody>
                {rows.map((r, i) => (
                  <tr key={i} className={cur === i ? 'lr-row-changed' : ''}>
                    <th scope="row">{pathName(i)}</th>
                    <td data-value={`s8-path-${i}`}>{f3(r.product)}</td>
                  </tr>
                ))}
                {multi && (
                  <tr>
                    <th scope="row">Sum of the paths</th>
                    <td data-value="s8-sum">
                      {rows.map((r) => p3(r.product)).join(' + ')} = <strong>{f3(chain.total)}</strong>
                    </td>
                  </tr>
                )}
                <tr>
                  <th scope="row">Engine’s backward pass</th>
                  <td data-value="s8-engine">
                    <strong>{f3(engine)}</strong>
                  </td>
                </tr>
              </tbody>
            </table>
            <p className="p21-hint" data-value="s8-agree">
              The chain rule, written out path by path, and the engine’s backward pass are two ways of
              computing the same derivative:{' '}
              {chain.total === engine
                ? 'they agree exactly.'
                : `they differ by ${Math.abs(chain.total - engine).toExponential(1)}, rounding error.`}
            </p>
          </div>
          {term?.t ? (
            <TermDetail
              t={term.t}
              path={pathName(term.row)}
              extra={
                <>
                  One of the {rows[term.row].terms.length} factors of {pathName(term.row)}:{' '}
                  {rows[term.row].terms.map((x) => p3(x.value)).join(' × ')} = {f3(rows[term.row].product)}
                </>
              }
            />
          ) : sel ? (
            <EquationExplain chain={chain} sel={sel} name="s8" empty={null} fmt={f3} />
          ) : (
            <p className="eq-explain eq-explain-empty">
              Select a path, the result on the left of the equation, or any term (fraction bar) or symbol in
              it.
            </p>
          )}
          <p className="p21-hint" data-value="s8-seen">
            Weights inspected: {seen.size} of {allWeights('n2221').length}.
          </p>
        </div>
      </div>
      <div className="lr-s6-below">
        <div className="lr-s6-cards">
          <Closing
            transition={
              <>
                Now that we know how each weight affects the loss, how can we use these gradients to improve
                the network’s predictions?
              </>
            }
          >
            Backpropagation has calculated the gradients: for every weight, how the loss changes when that
            weight changes. The weights themselves have not changed yet.
          </Closing>
          <div className="lr-next" data-value="s8-next">
            <p className="lr-next-kicker">Next in this experiment</p>
            <p className="lr-next-title">Stage 3 · Weight Updates and Observing Learning</p>
            <p className="p21-hint">
              It will use these gradients to update the weights, and watch the predictions and the loss
              change. It is not available yet.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
