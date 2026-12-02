/**
 * Stage 3, Section 2 — Understanding Gradient Descent (ADR-129). The single-weight rule applied to all fifteen
 * parameters of the 2–2–2–1 network (ten weights, five biases), on Stage 2's house:
 *
 * 4. From one weight to all parameters: θ and ∇θL written out with the engine's values.
 * 5. The gradient vector: the network and a parameter table, linked both ways; value, gradient, updated value.
 * 6. One complete gradient-descent step in seven guided phases, run by the engine (`Trainer`).
 * 7. Before and after the update, at η = 0.0001 and, for contrast, 0.0005 (where the same step overshoots).
 */
import { useMemo, useState, type ReactNode } from 'react';
import { NODES, type Layer } from './experiment';
import { traceHouse } from './gradients';
import { Guide } from './guide';
import { forwardValues } from './netdraw';
import { HOUSE, NET, traceGrads } from './s3-section1';
import {
  Choices,
  PARAMS,
  PName,
  ParamNet,
  ParamTable,
  fx,
  paramById,
  px,
  sig,
  sx,
  useTicker,
} from './s3common';
import { forwardMath } from './section4';
import { Closing } from './Stage1';
import { Trainer, housesData, valueOf, type Iter } from './train';

const ONE = housesData([HOUSE]);
export const ETA2 = 0.0001;

/** One engine step on the house at η (cached per rate: the run never changes). */
const steps = new Map<number, Iter>();
export function oneStep(lr: number): Iter {
  let it = steps.get(lr);
  if (!it) {
    it = new Trainer(NET, ONE, lr).step()!;
    steps.set(lr, it);
  }
  return it;
}

/* ================================================================== slide 4 */

export function S2All() {
  const t0 = useMemo(() => traceHouse(NET, HOUSE), []);
  const g = traceGrads(t0);
  const [sel, setSel] = useState<string | null>(null);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Every weight and every bias gets the same rule, each with its own gradient. Collect them in a list θ
        and write the rule once.
      </p>
      <div className="p21-two">
        <div className="p21-side">
          <p className="lr-formula" data-value="s34-rule">
            <span className="s3-boxed">
              θ<sub>new</sub> = θ<sub>old</sub> − η ∇<sub>θ</sub>L
            </span>
          </p>
          <table className="lv-table lv-small" data-value="s34-symbols">
            <tbody>
              <tr>
                <th scope="row">θ</th>
                <td>
                  all {PARAMS.length} trainable parameters: 10 weights and 5 biases (H1, H2, G1, G2, Out)
                </td>
              </tr>
              <tr>
                <th scope="row">∇θL</th>
                <td>the gradient vector: ∂L/∂θ for each of them, from one backward pass</td>
              </tr>
              <tr>
                <th scope="row">η</th>
                <td>one learning rate for all</td>
              </tr>
            </tbody>
          </table>
          <p className="lr-math">
            element by element: θ<sub>i</sub> ← θ<sub>i</sub> − η · ∂L/∂θ<sub>i</sub>, for i = 1 …{' '}
            {PARAMS.length}
          </p>
          <p className="p21-hint">
            Biases are trained too: ∂L/∂b = ∂L/∂z of their neuron (z = Σ w·a + b, so ∂z/∂b = 1).
          </p>
        </div>
        <div className="p21-side">
          <table className="lv-table lv-small s3-vec" data-value="s34-vectors">
            <caption className="lv-visually-hidden">θ and its gradient ∇θL, parameter by parameter</caption>
            <thead>
              <tr>
                <th scope="col">θ</th>
                <th scope="col" className="num">
                  value
                </th>
                <th scope="col" className="num">
                  ∇θL
                </th>
              </tr>
            </thead>
            <tbody>
              {PARAMS.map((p) => (
                <tr key={p.id} className={sel === p.id ? 's3-row-on' : undefined}>
                  <th scope="row">
                    <button
                      type="button"
                      className="s3-rowbtn"
                      aria-pressed={sel === p.id}
                      onClick={() => setSel(p.id)}
                      data-control={`s34-p:${p.id}`}
                    >
                      <PName p={p} />
                    </button>
                  </th>
                  <td className="num">{fx(valueOf(p, NET), 2)}</td>
                  <td className="num" data-value={`s34-g-${p.id}`}>
                    {fx(valueOf(p, g))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {sel && (
            <p className="lr-math" data-value="s34-one">
              <PName p={paramById(sel)} />: {fx(valueOf(paramById(sel), NET))} − η ×{' '}
              {px(valueOf(paramById(sel), g))}
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================== slide 5 */

export function S2Vector() {
  const t0 = useMemo(() => traceHouse(NET, HOUSE), []);
  const it = oneStep(ETA2);
  const [sel, setSel] = useState<string>('w:G1-Out');
  const [seen, setSeen] = useState<Set<string>>(new Set());
  const p = paramById(sel);
  const pick = (id: string, from: 'net' | 'table') => {
    setSel(id);
    setSeen(new Set(seen).add(from).add(paramById(id).kind));
  };
  const g = valueOf(p, it.grads);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The gradient vector, parameter by parameter (η = {ETA2}). Select a connection or a neuron in the
        network, or a row of the table: both show the same parameter.
      </p>
      <div className="p21-two">
        <div>
          <ParamNet
            layers={NET}
            values={forwardValues('n2221', t0)}
            sel={sel}
            onSel={(id) => pick(id, 'net')}
            label={`2–2–2–1 network; selected ${sel}`}
          />
          <p className="lr-math" data-value="s35-calc">
            <PName p={p} />: {fx(valueOf(p, it.before), 4)} − {ETA2} × {px(g)} ={' '}
            <strong>{fx(valueOf(p, it.after), 6)}</strong>
          </p>
          <Guide
            name="s35"
            steps={[
              { text: 'Select a connection in the network.', done: seen.has('net') },
              { text: 'Select a row in the table.', done: seen.has('table') },
              { text: 'Select a bias (a neuron, or a b row).', done: seen.has('b') },
            ]}
          />
        </div>
        <ParamTable
          name="s35"
          caption="Every parameter: current value, gradient, value after one update"
          sel={sel}
          onSel={(id) => pick(id, 'table')}
          cols={[
            { head: 'Value', cell: (q) => fx(valueOf(q, it.before), 4), name: 's35-v' },
            { head: '∂L/∂θ', cell: (q) => fx(valueOf(q, it.grads)), name: 's35-g' },
            { head: <>θ − η∂L/∂θ</>, cell: (q) => fx(valueOf(q, it.after), 6), name: 's35-new' },
          ]}
        />
      </div>
    </div>
  );
}

/* ================================================================== slide 6 */

const PHASES = [
  'Initial parameters',
  'Forward propagation',
  'Loss',
  'Backpropagation',
  'Parameter updates',
  'New forward propagation',
  'Updated loss and gradients',
] as const;
const PHASE_MS = 2800;

function phaseBody(
  k: number,
  it: Iter,
  t0: ReturnType<typeof traceHouse>,
  t1: ReturnType<typeof traceHouse>,
): ReactNode {
  const after = it.after as Layer[];
  const g1 = traceGrads(t1);
  switch (k) {
    case 0:
      return (
        <p className="lr-math">
          θ = the {PARAMS.length} values on the network (weights on the connections, biases under the
          neurons); η = {ETA2}
        </p>
      );
    case 1:
      return [0, 1, 2, 3].map((j) => <div key={j}>{forwardMath(j, t0, NET, HOUSE.actual)}</div>);
    case 2:
      return forwardMath(4, t0, NET, HOUSE.actual);
    case 3:
      return (
        <>
          <p className="lr-math" data-value="s36-dyhat">
            ∂L/∂ŷ = 2(ŷ − y) = 2 × ({fx(t0.yhat)} − {HOUSE.actual}) = {fx(t0.dyhat)}
          </p>
          <p className="lr-math" data-value="s36-dz">
            ∂L/∂z:{' '}
            {NODES.n2221
              .slice(1, 3)
              .flatMap((ids, l) => ids.map((n, j) => `${n} ${fx(t0.back[l].dz[j])}`))
              .join(' · ')}
          </p>
          <p className="lr-math">
            ∂L/∂w<sub>i→j</sub> = ∂L/∂z<sub>j</sub> · a<sub>i</sub>
          </p>
          <p className="lr-math">
            ∂L/∂b<sub>j</sub> = ∂L/∂z<sub>j</sub> (all 15 in the table)
          </p>
        </>
      );
    case 4:
      return (
        <p className="lr-math">
          θ<sub>new</sub> = θ<sub>old</sub> − {ETA2} × ∂L/∂θ, for all {PARAMS.length} (table)
        </p>
      );
    case 5:
      return [1, 2, 3].map((j) => <div key={j}>{forwardMath(j, t1, after, HOUSE.actual)}</div>);
    default:
      return (
        <>
          {forwardMath(4, t1, after, HOUSE.actual)}
          <p className="lr-math" data-value="s36-newgrad">
            new ∂L/∂ŷ = 2 × ({fx(t1.yhat)} − {HOUSE.actual}) = {fx(t1.dyhat)} · new ∂L/∂w<sub>G1→Out</sub> ={' '}
            {fx(valueOf(paramById('w:G1-Out'), g1))} (was {fx(valueOf(paramById('w:G1-Out'), it.grads))})
          </p>
        </>
      );
  }
}

export function S2Step() {
  const it = oneStep(ETA2);
  const t0 = useMemo(() => traceHouse(NET, HOUSE), []);
  const t1 = useMemo(() => traceHouse(it.after as Layer[], HOUSE), [it]);
  const [k, setK] = useState(0);
  const [on, setOn] = useState(false);
  const [sel, setSel] = useState<string | null>(null);
  useTicker(
    on,
    PHASE_MS,
    () => {
      if (k >= PHASES.length - 1) return false;
      setK(k + 1);
      return k + 1 < PHASES.length - 1;
    },
    () => setOn(false),
  );
  const newNet = k >= 5;
  const layers = newNet ? (it.after as Layer[]) : NET;
  const t = newNet ? t1 : t0;
  const values: Record<string, string> = {};
  if (k >= 1 || newNet) {
    const v = forwardValues('n2221', t);
    for (const n of Object.keys(v)) if (n !== 'L' || k === 2 || k >= 3) values[n] = v[n];
  }
  const g1 = traceGrads(t1);
  const table =
    k === 3 ? (
      <ParamTable
        name="s36"
        caption="Gradients from the backward pass"
        sel={sel}
        onSel={setSel}
        cols={[
          { head: 'Value', cell: (q) => fx(valueOf(q, it.before), 4) },
          { head: '∂L/∂θ', cell: (q) => fx(valueOf(q, it.grads)), name: 's36-g' },
        ]}
      />
    ) : k === 4 ? (
      <ParamTable
        name="s36"
        caption="Updates"
        sel={sel}
        onSel={setSel}
        cols={[
          { head: 'θ old', cell: (q) => fx(valueOf(q, it.before), 4) },
          { head: '−η ∂L/∂θ', cell: (q) => sx(-ETA2 * valueOf(q, it.grads), 6), name: 's36-d' },
          { head: 'θ new', cell: (q) => fx(valueOf(q, it.after), 6), name: 's36-new' },
        ]}
      />
    ) : k === 6 ? (
      <ParamTable
        name="s36"
        caption="Gradients before and after the update"
        sel={sel}
        onSel={setSel}
        cols={[
          { head: '∂L/∂θ before', cell: (q) => fx(valueOf(q, it.grads)) },
          { head: '∂L/∂θ after', cell: (q) => fx(valueOf(q, g1)), name: 's36-g1' },
        ]}
      />
    ) : null;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        One complete step of gradient descent on the {HOUSE.area} m² house, η = {ETA2}. Each phase stops to
        show its computations.
      </p>
      <div className="lr-s4">
        <div className="lr-s4-net">
          <ParamNet
            layers={layers}
            values={values}
            sel={sel}
            onSel={k >= 3 ? setSel : undefined}
            label={`Phase ${k + 1}: ${PHASES[k]}; ${newNet ? 'updated' : 'original'} parameters`}
          />
        </div>
        <div className="p21-side">
          <Guide
            name="s36"
            steps={PHASES.map((text, i) => ({ text, done: k > i || (i === 6 && k === 6) }))}
          />
        </div>
      </div>
      <div className="lr-s6-bar lr-s4-bar">
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => setK(Math.max(0, k - 1))}
          disabled={k === 0}
          data-control="s36-back"
        >
          ← Back
        </button>
        <span className="lr-s6-step" data-value="s36-phase">
          {k + 1}/{PHASES.length} · {PHASES[k]}
        </span>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => setOn(!on)}
          disabled={k >= PHASES.length - 1 && !on}
          aria-pressed={on}
          data-control="s36-play"
        >
          {on ? '❚❚ Pause' : k === 0 ? '▶ Start' : '▶ Resume'}
        </button>
        <button
          type="button"
          className="lv-btn lv-btn-primary p22-btn-sm"
          onClick={() => {
            setOn(false);
            setK(Math.min(PHASES.length - 1, k + 1));
          }}
          disabled={k >= PHASES.length - 1}
          data-control="s36-next"
        >
          Next phase →
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            setOn(false);
            setK(0);
          }}
          data-control="s36-restart"
        >
          ↺ Restart
        </button>
      </div>
      <div className="p21-two">
        <div className="lr-dv" data-value="s36-body" data-phase={k}>
          {phaseBody(k, it, t0, t1)}
        </div>
        <div>{table}</div>
      </div>
      {k === 6 && (
        <Closing>
          L: {fx(it.loss)} → {fx(it.lossAfter)}. The gradients changed too, because they depend on the
          parameters: the next step needs a new forward and backward pass.
        </Closing>
      )}
    </div>
  );
}

/* ================================================================== slide 7 */

export function S2After() {
  const [lr, setLr] = useState<number>(ETA2);
  const it = oneStep(lr);
  const [sel, setSel] = useState<string | null>(null);
  const t1 = useMemo(() => traceHouse(it.after as Layer[], HOUSE), [it]);
  const up = it.lossAfter > it.loss;
  return (
    <div className="p21-body">
      <p className="p21-lede">The same network before and after one update: what changed?</p>
      <Choices
        label="Learning rate η ="
        options={[0.0001, 0.0005] as const}
        value={lr}
        set={setLr}
        name="s37-lr"
      />
      <div className="p21-two">
        <div className="p21-side">
          <table className="lv-table s3-pair" data-value="s37-summary">
            <thead>
              <tr>
                <th scope="col" />
                <th scope="col" className="num">
                  Before
                </th>
                <th scope="col" className="num">
                  After
                </th>
                <th scope="col" className="num">
                  Change
                </th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Prediction ŷ (y = {HOUSE.actual})</th>
                <td className="num" data-value="s37-y0">
                  {fx(it.preds[0])}
                </td>
                <td className="num" data-value="s37-y1">
                  {fx(t1.yhat)}
                </td>
                <td className="num">{sx(t1.yhat - it.preds[0])}</td>
              </tr>
              <tr>
                <th scope="row">Loss L</th>
                <td className="num" data-value="s37-L0">
                  {fx(it.loss)}
                </td>
                <td className="num" data-value="s37-L1">
                  {fx(it.lossAfter)}
                </td>
                <td className="num" data-value="s37-dL">
                  {sx(it.lossAfter - it.loss)}
                </td>
              </tr>
            </tbody>
          </table>
          <ParamNet
            layers={it.after as Layer[]}
            values={forwardValues('n2221', t1)}
            sel={sel}
            onSel={setSel}
            label={`Network after one update at η ${lr}: prediction ${fx(t1.yhat)}, loss ${fx(t1.loss)}`}
          />
          <p className="p21-hint" data-value="s37-verdict">
            {up ? (
              <>
                At η = {lr} the loss went <strong>up</strong>: the step followed the right direction but went
                too far. ΔL ≈ ∂L/∂θ · Δθ holds only near the old values; this step left that region.
              </>
            ) : (
              <>
                At η = {lr} the loss went down. The step moved every parameter against its gradient, and the
                step was small enough for the local prediction to hold.
              </>
            )}
          </p>
        </div>
        <ParamTable
          name="s37"
          caption="Every parameter before and after one update"
          sel={sel}
          onSel={setSel}
          cols={[
            { head: 'Before', cell: (q) => fx(valueOf(q, it.before), 4) },
            {
              head: 'After',
              cell: (q) => fx(valueOf(q, it.after), sig(valueOf(q, it.after) - valueOf(q, it.before)) + 1),
              name: 's37-after',
            },
            {
              head: 'Change',
              cell: (q) =>
                sx(
                  valueOf(q, it.after) - valueOf(q, it.before),
                  sig(valueOf(q, it.after) - valueOf(q, it.before)),
                ),
            },
          ]}
        />
      </div>
      <Closing>
        Gradient descent picks a direction from the local slope; whether a step lowers the loss also depends
        on its size and on how the loss curves. Section 3 compares learning rates over many steps.
      </Closing>
    </div>
  );
}
