/**
 * Stage 3, Section 2 — Understanding Gradient Descent (ADR-129, refined in ADR-130). The single-weight rule applied to
 * all fifteen parameters of the 2–2–2–1 network (ten weights, five biases), on Stage 2's house, with the network as
 * the teaching surface:
 *
 * 4. From one weight to all parameters: the parameter groups lit on the network; θ, ∇θL and why biases are trained.
 * 5. The gradient vector: select a connection or a neuron; its inspector; the update shown on the network.
 * 6. One complete gradient-descent step in seven phases, animated on the network (forward values travelling, gradients
 *    travelling back, the parameters changing), run by the engine (`Trainer`).
 * 7. Two updates side by side (η = 0.0001 and 0.0005), and the loss along the step's direction (engine runs).
 *
 * The full parameter tables stay one click away, in step with the network.
 */
import { useMemo, useState, type ReactNode } from 'react';
import { Disclosure } from '../components/ui';
import { NODES, type Layer } from './experiment';
import { traceHouse } from './gradients';
import { Guide } from './guide';
import { HOUSE, NET, traceGrads } from './s3-section1';
import { Choices, PARAMS, ParamTable, fx, paramById, pText, sig, sx, useTicker } from './s3common';
import { GradInspector, LiveNet, NeuronInspector, ParamInspector, Tex, tn } from './s3viz';
import { Closing } from './Stage1';
import { Trainer, housesData, valueOf, type Iter, type LayerGrad } from './train';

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

const L = NODES.n2221;
const GROUPS = [
  {
    id: 'w1',
    name: 'Input → H weights',
    ids: L[0].flatMap((f) => L[1].map((t) => `${f}-${t}`)),
    params: (p: { kind: string; layer: number }) => p.kind === 'w' && p.layer === 0,
  },
  {
    id: 'b1',
    name: 'H biases',
    ids: L[1],
    params: (p: { kind: string; layer: number }) => p.kind === 'b' && p.layer === 0,
  },
  {
    id: 'w2',
    name: 'H → G weights',
    ids: L[1].flatMap((f) => L[2].map((t) => `${f}-${t}`)),
    params: (p: { kind: string; layer: number }) => p.kind === 'w' && p.layer === 1,
  },
  {
    id: 'b2',
    name: 'G biases',
    ids: L[2],
    params: (p: { kind: string; layer: number }) => p.kind === 'b' && p.layer === 1,
  },
  {
    id: 'o',
    name: 'Output weights and bias',
    ids: [...L[2].map((f) => `${f}-Out`), 'Out'],
    params: (p: { kind: string; layer: number }) => p.layer === 2,
  },
] as const;

export function S2All() {
  const t0 = useMemo(() => traceHouse(NET, HOUSE), []);
  const g = traceGrads(t0);
  const [grp, setGrp] = useState<string>('w1');
  const [sel, setSel] = useState<string | null>(null);
  const G = GROUPS.find((x) => x.id === grp)!;
  const members = PARAMS.filter(G.params);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Every weight and every bias gets the same rule, each with its own gradient. Collect them in a list θ
        and write the rule once.
      </p>
      <div className="s3-stage">
        <div>
          <Choices
            label="Parameter group"
            options={GROUPS.map((x) => x.id)}
            value={grp}
            set={(v) => {
              setGrp(v);
              setSel(null);
            }}
            name="s34-grp"
            text={(v) => GROUPS.find((x) => x.id === v)!.name}
          />
          <LiveNet
            name="s34-net"
            layers={NET}
            trace={t0}
            sel={sel}
            onSel={setSel}
            highlight={sel ? undefined : [...G.ids]}
            label={`2–2–2–1 network; group ${G.name} highlighted`}
          />
        </div>
        <div className="s3-aside">
          <Tex
            block
            name="s34-rule"
            tex={`\\boxed{\\theta_{\\text{new}} = \\theta_{\\text{old}} - \\eta\\,\\nabla_\\theta L}`}
          />
          <Tex
            block
            tex={`\\theta = (\\underbrace{w_{\\text{A}\\to\\text{H1}},\\dots}_{10\\text{ weights}},\\;\\underbrace{b_{\\text{H1}},\\dots,b_{\\text{Out}}}_{5\\text{ biases}}) \\qquad \\nabla_\\theta L = \\Big(\\frac{\\partial L}{\\partial \\theta_1},\\dots,\\frac{\\partial L}{\\partial \\theta_{15}}\\Big)`}
          />
          <p className="s3-phase-title">Why biases are trained</p>
          <Tex
            block
            name="s34-bias"
            tex={`z_j = \\sum_i w_{i\\to j}\\,a_i + b_j \\;\\Rightarrow\\; \\frac{\\partial z_j}{\\partial b_j} = 1 \\;\\Rightarrow\\; \\frac{\\partial L}{\\partial b_j} = \\frac{\\partial L}{\\partial z_j}\\cdot 1`}
          />
          <table className="lv-table lv-small" data-value="s34-group">
            <caption className="lv-visually-hidden">The selected group: values and gradients</caption>
            <thead>
              <tr>
                <th scope="col">{G.name}</th>
                <th scope="col" className="num">
                  θ
                </th>
                <th scope="col" className="num">
                  ∂L/∂θ
                </th>
              </tr>
            </thead>
            <tbody>
              {members.map((p) => (
                <tr key={p.id} className={sel === p.id ? 's3-row-on' : undefined}>
                  <th scope="row">
                    <button
                      type="button"
                      className="s3-rowbtn"
                      aria-pressed={sel === p.id}
                      onClick={() => setSel(p.id)}
                      data-control={`s34-p:${p.id}`}
                      aria-label={pText(p)}
                    >
                      <Tex
                        tex={
                          p.kind === 'w' ? `w_{\\text{${p.from}}\\to\\text{${p.to}}}` : `b_{\\text{${p.to}}}`
                        }
                      />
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
              {paramById(sel).id.slice(2)}: θ ← {fx(valueOf(paramById(sel), NET))} − η × (
              {fx(valueOf(paramById(sel), g))})
            </p>
          )}
        </div>
      </div>
      <Disclosure summary="All 15 parameters and their gradients">
        <ParamTable
          name="s34"
          caption="θ and ∇θL, parameter by parameter"
          sel={sel}
          onSel={setSel}
          cols={[
            { head: 'θ', cell: (q) => fx(valueOf(q, NET), 2) },
            { head: '∂L/∂θ', cell: (q) => fx(valueOf(q, g)), name: 's34-all' },
          ]}
        />
      </Disclosure>
    </div>
  );
}

/* ================================================================== slide 5 */

export function S2Vector() {
  const t0 = useMemo(() => traceHouse(NET, HOUSE), []);
  const it = oneStep(ETA2);
  const [sel, setSel] = useState<string>('w:G1-Out');
  const [seen, setSeen] = useState<Set<string>>(new Set());
  const [showAfter, setShowAfter] = useState(false);
  const p = paramById(sel);
  const pick = (id: string, from: 'net' | 'table') => {
    setSel(id);
    setSeen(new Set(seen).add(from).add(paramById(id).kind));
  };
  const g = valueOf(p, it.grads);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The gradient vector, parameter by parameter (η = {ETA2}). Select a connection or a neuron: its
        inspector shows its value, gradient and update. Show the update to see every parameter move on the
        network.
      </p>
      <div className="s3-stage">
        <div>
          <div className="s3-row">
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              aria-pressed={showAfter}
              onClick={() => setShowAfter(!showAfter)}
              data-control="s35-show"
            >
              {showAfter ? 'Show before the update' : 'Show the update →'}
            </button>
            <span className="p21-hint" data-value="s35-state">
              {showAfter ? 'After one update: connections labelled with their change' : 'Before the update'}
            </span>
          </div>
          <LiveNet
            name="s35-net"
            layers={showAfter ? (it.after as Layer[]) : NET}
            prev={NET}
            mode={showAfter ? 'change' : 'weight'}
            trace={t0}
            sel={sel}
            onSel={(id) => pick(id, 'net')}
            label={`2–2–2–1 network ${showAfter ? 'after' : 'before'} one update; selected ${sel}`}
          />
        </div>
        <div className="s3-aside">
          <ParamInspector
            p={p}
            before={valueOf(p, it.before)}
            grad={g}
            lr={ETA2}
            after={valueOf(p, it.after)}
          />
          <p className="lr-math" data-value="s35-calc">
            {p.id.slice(2)}: {fx(valueOf(p, it.before), 4)} − {ETA2} × ({fx(g)}) ={' '}
            {fx(valueOf(p, it.after), 6)}
          </p>
          {p.kind === 'b' && <NeuronInspector id={p.to} layers={NET} trace={t0} />}
          <Guide
            name="s35"
            steps={[
              { text: 'Select a connection in the network.', done: seen.has('net') },
              { text: 'Select a row in the table (below).', done: seen.has('table') },
              { text: 'Select a bias (a neuron, or a b row).', done: seen.has('b') },
            ]}
          />
        </div>
      </div>
      <Disclosure summary="All 15 parameters: value, gradient, value after one update" defaultOpen={false}>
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
      </Disclosure>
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
/** Animation steps within a phase (forward and backward layer by layer; the update before, then after). */
const SUBS = [1, 4, 1, 4, 2, 4, 1];
const STEP_MS = 1100;

const fromLayer = (l: number): string[] => {
  const LL = [...L, ['L']];
  const out: string[] = [];
  for (let k = l; k < LL.length; k++) {
    out.push(...LL[k]);
    if (k < LL.length - 1) for (const f of LL[k]) for (const t of LL[k + 1]) out.push(`${f}-${t}`);
  }
  return out;
};

export function S2Step() {
  const it = oneStep(ETA2);
  const t0 = useMemo(() => traceHouse(NET, HOUSE), []);
  const t1 = useMemo(() => traceHouse(it.after as Layer[], HOUSE), [it]);
  const g1 = traceGrads(t1);
  const [k, setK] = useState(0);
  const [sub, setSub] = useState(0);
  const [on, setOn] = useState(false);
  const [sel, setSel] = useState<string>('w:G1-Out');
  const p = paramById(sel);
  const go = (n: number, animate: boolean) => {
    setK(n);
    setSub(animate ? 0 : SUBS[n] - 1);
  };
  const advance = (): boolean => {
    if (sub < SUBS[k] - 1) {
      setSub(sub + 1);
      return true;
    }
    if (k >= PHASES.length - 1) return false;
    go(k + 1, true);
    return true;
  };
  useTicker(
    on,
    STEP_MS,
    () => advance() && !(k === PHASES.length - 1 && sub >= SUBS[k] - 1),
    () => setOn(false),
  );

  // The network in each phase.
  const after = it.after as Layer[];
  let layers: Layer[] = NET;
  let trace = t0;
  let upTo = 4;
  let flow: number | null = null;
  let reverse = false;
  let mode: 'weight' | 'grad' | 'change' = 'weight';
  let grads: LayerGrad[] = it.grads;
  let highlight: string[] | undefined;
  let lossText: string | undefined;
  if (k === 0) upTo = -1;
  else if (k === 1) {
    upTo = sub;
    flow = sub > 0 ? sub - 1 : null;
  } else if (k === 2) highlight = ['Out', 'Out-L', 'L'];
  else if (k === 3) {
    mode = 'grad';
    reverse = true;
    flow = 3 - sub;
    highlight = fromLayer(3 - sub);
  } else if (k === 4) {
    mode = 'change';
    if (sub >= 1) layers = after;
  } else if (k === 5) {
    layers = after;
    trace = t1;
    upTo = sub;
    flow = sub > 0 ? sub - 1 : null;
  } else {
    layers = after;
    trace = t1;
    mode = 'grad';
    grads = g1;
    lossText = fx(t1.loss);
  }

  const math: ReactNode = (() => {
    switch (k) {
      case 0:
        return (
          <Tex
            block
            tex={`\\theta^{(0)}:\\;15\\text{ parameters}\\qquad \\eta = ${ETA2}\\qquad \\text{house: } x = (${tn(t0.x[0], 2)},\\, ${tn(t0.x[1], 0)}),\\; y = ${HOUSE.actual}`}
          />
        );
      case 1:
        return (
          <>
            <Tex
              block
              tex={`z_j = \\sum_i w_{i\\to j}\\,a_i + b_j \\qquad a_j = \\sigma(z_j) \\qquad \\hat y = z_{\\text{Out}}`}
            />
            {p.kind === 'b' ? (
              <NeuronInspector id={p.to} layers={NET} trace={t0} />
            ) : (
              <p className="p21-hint">Select a neuron for its weighted sum and activation.</p>
            )}
          </>
        );
      case 2:
        return (
          <Tex
            block
            name="s36-loss"
            tex={`L = (\\hat y - y)^2 = (${tn(t0.yhat)} - ${HOUSE.actual})^2 = \\mathbf{${tn(t0.loss)}}`}
          />
        );
      case 3:
        return (
          <>
            <Tex
              block
              name="s36-dyhat"
              tex={`\\frac{\\partial L}{\\partial \\hat y} = 2(\\hat y - y) = 2\\times(${tn(t0.yhat)} - ${HOUSE.actual}) = ${tn(t0.dyhat)}`}
            />
            <Tex
              block
              name="s36-dz"
              tex={`\\frac{\\partial L}{\\partial z}:\\; ${L.slice(1, 3)
                .flatMap((ids, l) => ids.map((n, j) => `${n}\\;${tn(t0.back[l].dz[j])}`))
                .join(',\\;')}`}
            />
            <Tex
              block
              tex={`\\frac{\\partial L}{\\partial w_{i\\to j}} = \\frac{\\partial L}{\\partial z_j}\\cdot a_i \\qquad \\frac{\\partial L}{\\partial b_j} = \\frac{\\partial L}{\\partial z_j}`}
            />
            <GradInspector p={p} traces={[t0]} />
          </>
        );
      case 4:
        return (
          <>
            <Tex
              block
              tex={`\\theta_{\\text{new}} = \\theta_{\\text{old}} - ${ETA2}\\,\\frac{\\partial L}{\\partial \\theta}\\quad\\text{for all 15}`}
            />
            <ParamInspector
              p={p}
              before={valueOf(p, it.before)}
              grad={valueOf(p, it.grads)}
              lr={ETA2}
              after={valueOf(p, it.after)}
            />
          </>
        );
      case 5:
        return (
          <>
            <Tex block tex={`\\text{the same forward pass, with } \\theta_{\\text{new}}`} />
            {p.kind === 'b' ? (
              <NeuronInspector id={p.to} layers={after} trace={t1} />
            ) : (
              <p className="p21-hint">Select a neuron for its new weighted sum and activation.</p>
            )}
          </>
        );
      default:
        return (
          <>
            <Tex
              block
              name="s36-newloss"
              tex={`L_{\\text{new}} = (${tn(t1.yhat)} - ${HOUSE.actual})^2 = \\mathbf{${tn(t1.loss)}} \\qquad (\\text{was } ${tn(t0.loss)})`}
            />
            <Tex
              block
              name="s36-newgrad"
              tex={`\\frac{\\partial L}{\\partial \\hat y}_{\\text{new}} = 2\\times(${tn(t1.yhat)} - ${HOUSE.actual}) = ${tn(t1.dyhat)} \\qquad \\frac{\\partial L}{\\partial ${p.kind === 'w' ? `w_{\\text{${p.from}}\\to\\text{${p.to}}}` : `b_{\\text{${p.to}}}`}}:\\; ${tn(valueOf(p, it.grads))} \\to ${tn(valueOf(p, g1))}`}
            />
          </>
        );
    }
  })();

  return (
    <div className="p21-body">
      <p className="p21-lede">
        One complete step of gradient descent on the {HOUSE.area} m² house, η = {ETA2}. Each phase stops to
        show its computations; select any connection or neuron.
      </p>
      <div className="lr-s6-bar lr-s4-bar">
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => go(Math.max(0, k - 1), false)}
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
            go(Math.min(PHASES.length - 1, k + 1), false);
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
            go(0, false);
          }}
          data-control="s36-restart"
        >
          ↺ Restart
        </button>
      </div>
      <div className="s3-stage">
        <LiveNet
          name="s36-net"
          layers={layers}
          trace={trace}
          upTo={upTo}
          lossText={lossText}
          sel={sel}
          onSel={setSel}
          mode={mode}
          grads={grads}
          prev={NET}
          flow={flow}
          flowReverse={reverse}
          highlight={highlight}
          label={`Phase ${k + 1}: ${PHASES[k]}; ${layers === after ? 'updated' : 'original'} parameters`}
        />
        <div className="s3-aside">
          <div className="s3-phase" data-value="s36-body" data-phase={k}>
            <p className="s3-phase-title">{PHASES[k]}</p>
            {math}
          </div>
          <Guide
            name="s36"
            steps={PHASES.map((text, i) => ({ text, done: k > i || (i === 6 && k === 6) }))}
          />
        </div>
      </div>
      <Disclosure summary="All 15 parameters in this phase">
        {k === 6 ? (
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
        ) : (
          <ParamTable
            name="s36"
            caption="Values, gradients and updates"
            sel={sel}
            onSel={setSel}
            cols={[
              { head: 'θ old', cell: (q) => fx(valueOf(q, it.before), 4) },
              { head: '∂L/∂θ', cell: (q) => fx(valueOf(q, it.grads)), name: 's36-g' },
              { head: '−η ∂L/∂θ', cell: (q) => sx(-ETA2 * valueOf(q, it.grads), 6), name: 's36-d' },
              { head: 'θ new', cell: (q) => fx(valueOf(q, it.after), 6), name: 's36-new' },
            ]}
          />
        )}
      </Disclosure>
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

const RATES7 = [0.0001, 0.0005] as const;

/** The loss along the update's direction, L(θ − α∇θL), for step sizes α from 0 to just past the larger η (engine runs). */
function AlongStep({ it }: { it: Iter }) {
  const max = RATES7[1] * 1.2;
  const pts = useMemo(
    () =>
      Array.from({ length: 41 }, (_, i) => {
        const a = (max * i) / 40;
        const layers = (it.before as Layer[]).map((l, k) => ({
          act: l.act,
          w: l.w.map((row, j) => row.map((v, q) => v - a * it.grads[k].w[j][q])),
          b: l.b.map((v, j) => v - a * it.grads[k].b[j]),
        }));
        return { a, L: traceHouse(layers, HOUSE).loss };
      }),
    [it, max],
  );
  const W = 420;
  const H = 200;
  const m = { l: 46, r: 12, t: 12, b: 34 };
  const top = Math.max(...pts.map((q) => q.L)) * 1.05;
  const x = (a: number) => m.l + (a / max) * (W - m.l - m.r);
  const y = (v: number) => H - m.b - (v / top) * (H - m.t - m.b);
  const at = (a: number) => pts.reduce((b, q) => (Math.abs(q.a - a) < Math.abs(b.a - a) ? q : b));
  return (
    <figure className="s3-plot" data-value="s37-along">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Loss along the update direction: L at step size 0 is ${fx(pts[0].L)}; at ${RATES7[0]}, ${fx(at(RATES7[0]).L)}; at ${RATES7[1]}, ${fx(at(RATES7[1]).L)}`}
      >
        <line x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} className="lv-svg-grid" />
        {[0, top / 2].map((v) => (
          <text key={v} x={m.l - 6} y={y(v) + 4} textAnchor="end" className="lv-svg-muted">
            {fx(v, 0)}
          </text>
        ))}
        <path
          d={pts.map((q, i) => `${i ? 'L' : 'M'}${x(q.a)},${y(q.L)}`).join(' ')}
          fill="none"
          className="s3-curve"
        />
        {RATES7.map((r) => (
          <g key={r}>
            <line x1={x(r)} x2={x(r)} y1={m.t} y2={y(0)} stroke="var(--lv-muted)" strokeDasharray="3 3" />
            <circle
              cx={x(r)}
              cy={y(at(r).L)}
              r={5}
              className={r === RATES7[0] ? 's3-dot-orig' : 's3-dot-cur'}
            />
            <text x={x(r)} y={H - m.b + 15} textAnchor="middle" className="lv-svg-muted">
              η {r}
            </text>
          </g>
        ))}
        <text x={W - m.r} y={H - 2} textAnchor="end" className="lv-svg-muted">
          step size along −∇θL →
        </text>
      </svg>
      <figcaption className="p21-hint">
        Each point is an engine run with θ − α∇θL. The loss falls, reaches a low point, then rises again: a
        step that is too long passes the low point.
      </figcaption>
    </figure>
  );
}

function Outcome({ lr, sel, setSel }: { lr: number; sel: string; setSel: (id: string) => void }) {
  const it = oneStep(lr);
  const t1 = useMemo(() => traceHouse(it.after as Layer[], HOUSE), [it]);
  const p = paramById(sel);
  const up = it.lossAfter > it.loss;
  const k = RATES7.indexOf(lr as never);
  return (
    <div className="s3-outcome" data-value={`s37-out-${k}`}>
      <p className="s3-phase-title">η = {lr}</p>
      <LiveNet
        name={`s37-net-${k}`}
        layers={it.after as Layer[]}
        prev={it.before as Layer[]}
        mode="change"
        trace={t1}
        sel={sel}
        onSel={setSel}
        height={230}
        label={`After one update at η ${lr}: prediction ${fx(t1.yhat)}, loss ${fx(t1.loss)}`}
      />
      <Tex
        block
        tex={`\\hat y:\\; ${tn(it.preds[0])} \\to ${tn(t1.yhat)}\\;(y = ${HOUSE.actual}) \\qquad L:\\; ${tn(it.loss)} \\to ${tn(it.lossAfter)}`}
      />
      <p className="p21-hint" data-value={`s37-verdict-${k}`}>
        {up
          ? `The loss went up: the step followed the right direction but went past the low point (ŷ crossed y).`
          : `The loss went down: the step was short enough for the local prediction to hold.`}
      </p>
      <p className="lr-math">
        {pText(p)}: {fx(valueOf(p, it.before), 4)} →{' '}
        {fx(valueOf(p, it.after), sig(valueOf(p, it.after) - valueOf(p, it.before)) + 1)} (
        {sx(valueOf(p, it.after) - valueOf(p, it.before), sig(valueOf(p, it.after) - valueOf(p, it.before)))})
      </p>
    </div>
  );
}

export function S2After() {
  const [lr, setLr] = useState<number>(ETA2);
  const it = oneStep(lr);
  const [sel, setSel] = useState<string>('w:G1-Out');
  const t1 = useMemo(() => traceHouse(it.after as Layer[], HOUSE), [it]);
  const up = it.lossAfter > it.loss;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The same gradient, two step sizes: two actual updates from the same network. Select a connection or a
        neuron to compare one parameter.
      </p>
      <div className="s3-stage s3-stage-even">
        <Outcome lr={RATES7[0]} sel={sel} setSel={setSel} />
        <Outcome lr={RATES7[1]} sel={sel} setSel={setSel} />
      </div>
      <div className="s3-stage s3-stage-even">
        <AlongStep it={oneStep(RATES7[0])} />
        <div>
          <Choices label="Details for η =" options={RATES7} value={lr} set={setLr} name="s37-lr" />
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
      </div>
      <Disclosure summary={`All 15 parameters before and after one update at η = ${lr}`}>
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
      </Disclosure>
      <Closing>
        Gradient descent picks a direction from the local slope; whether a step lowers the loss also depends
        on its size and on how the loss curves along that direction. These are two actual updates under these
        conditions, not a rule that larger steps always fail. Section 3 compares learning rates over many
        steps.
      </Closing>
    </div>
  );
}
