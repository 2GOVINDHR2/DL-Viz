/**
 * Stage 3, Section 4 — Training the Complete Network (ADR-129, refined in ADR-130). One engine run on the three
 * houses (η = 0.0002), iteration after iteration, each in five phases, shown on the network itself:
 *
 *   forward      values travel layer by layer for the selected house; neurons shade with their activation
 *   loss         the output against the target, each house's ℓ and their mean L
 *   backprop     gradients travel back from the loss; connections carry ∇, neurons ∂L/∂b (= mean ∂ℓ/∂z)
 *   update       every weight and bias moves by −η·∂L/∂θ; the connections change in place
 *   next         the updated network's forward pass and loss: the next iteration starts here
 *
 * The side panel holds the phase's equation and the inspector of the selected element; the full parameter table and
 * the per-house calculations are a click away. Every value is the engine's: the iteration record (`Trainer`) and engine
 * probes (`traceHouse`) of the same parameters. Any stored iteration can be inspected without stopping the run.
 */
import { useMemo, useRef, useState } from 'react';
import { Disclosure } from '../components/ui';
import { RunsChart } from '../level3/common/RunsChart';
import { HOUSES, NODES, type Layer } from './experiment';
import { traceHouse } from './gradients';
import { HousePicker } from './netdraw';
import { NET } from './s3-section1';
import { HOUSES3 } from './s3-section3';
import { PName, ParamTable, fx, lossCurve, paramById, sx, useTicker } from './s3common';
import { GradInspector, LiveNet, NeuronInspector, ParamInspector, Tex, tn } from './s3viz';
import { forwardMath } from './section4';
import { Closing } from './Stage1';
import { Trainer, valueOf } from './train';

export const ETA4 = 0.0002;
const PHASES = [
  'Forward propagation',
  'Loss',
  'Backpropagation',
  'Parameter updates',
  'Next iteration',
] as const;
/** Animation steps within a phase: forward and backward go layer by layer; the update shows before, then after. */
const SUBS = [4, 1, 4, 2, 1];
const STEP_MS = 1100;
const MAX = 400;

/** Nodes and connections from a layer of the network to the loss (what a backward step has reached). */
const fromLayer = (l: number): string[] => {
  const L = [...NODES.n2221, ['L']];
  const out: string[] = [];
  for (let k = l; k < L.length; k++) {
    out.push(...L[k]);
    if (k < L.length - 1) for (const f of L[k]) for (const t of L[k + 1]) out.push(`${f}-${t}`);
  }
  return out;
};

export function S4Train() {
  const run = useRef<Trainer | null>(null);
  if (!run.current) {
    run.current = new Trainer(NET, HOUSES3, ETA4);
    run.current.step();
  }
  const [, setV] = useState(0);
  const [k, setK] = useState(0);
  const [ph, setPh] = useState(0);
  const [sub, setSub] = useState(SUBS[0] - 1);
  const [on, setOn] = useState(false);
  const [house, setHouse] = useState(0);
  const [sel, setSel] = useState('w:G1-Out');
  const t = run.current;
  const h = t.history;
  const it = h[k];
  const latest = h.length - 1;

  const goPhase = (p: number, animate: boolean) => {
    setPh(p);
    setSub(animate ? 0 : SUBS[p] - 1);
  };
  /** One animation step; past the last step of the last phase, the next iteration (run if not run yet). */
  const advance = (): boolean => {
    if (sub < SUBS[ph] - 1) {
      setSub(sub + 1);
      return true;
    }
    if (ph < PHASES.length - 1) {
      goPhase(ph + 1, true);
      return true;
    }
    if (k + 1 >= MAX) return false;
    if (k + 1 > latest) t.step();
    setK(k + 1);
    goPhase(0, true);
    setV((x) => x + 1);
    return true;
  };
  useTicker(on, STEP_MS, advance, () => setOn(false));
  const nextPhase = () => {
    setOn(false);
    if (ph < PHASES.length - 1) goPhase(ph + 1, false);
    else {
      if (k + 1 > latest) t.step();
      setK(k + 1);
      goPhase(0, false);
      setV((x) => x + 1);
    }
  };
  const runMore = (n: number) => {
    setOn(false);
    const target = Math.min(MAX - 1, latest + n);
    while (t.history.length - 1 < target) t.step();
    setK(target);
    goPhase(PHASES.length - 1, false);
    setV((x) => x + 1);
  };
  const inspect = (i: number) => {
    setOn(false);
    setK(Math.max(0, Math.min(latest, i)));
  };

  const before = it.before as Layer[];
  const after = it.after as Layer[];
  const trB = useMemo(() => HOUSES.map((hh) => traceHouse(before, hh)), [before]);
  const trA = useMemo(() => HOUSES.map((hh) => traceHouse(after, hh)), [after]);
  const p = paramById(sel);
  const selNode = p.kind === 'b' ? p.to : null;

  // What the network shows in each phase.
  let layers = before;
  let trace = trB[house];
  let upTo = 4;
  let flow: number | null = null;
  let reverse = false;
  let mode: 'weight' | 'grad' | 'change' = 'weight';
  let highlight: string[] | undefined;
  let lossText = fx(it.loss);
  if (ph === 0) {
    upTo = sub;
    flow = sub > 0 ? sub - 1 : null;
    lossText = '';
  } else if (ph === 1) {
    highlight = ['Out', 'Out-L', 'L', 'G1-Out', 'G2-Out', 'G1', 'G2'];
    lossText = fx(trB[house].loss);
  } else if (ph === 2) {
    mode = 'grad';
    reverse = true;
    flow = 3 - sub;
    highlight = fromLayer(3 - sub);
  } else if (ph === 3) {
    mode = 'change';
    if (sub >= 1) layers = after;
  } else {
    layers = after;
    trace = trA[house];
    lossText = fx(it.lossAfter);
  }
  const grads = it.grads;
  const notes: Record<string, string> = {};
  if (ph === 0 && sub >= 1)
    NODES.n2221.slice(1).forEach((ids, l) =>
      ids.forEach((n, j) => {
        if (l + 1 <= sub) notes[n] = `z ${fx(trace.layers[l].z[j])}`;
      }),
    );

  const phaseMath = (() => {
    switch (ph) {
      case 0:
        return (
          <>
            <Tex
              block
              tex={`z_j = \\sum_i w_{i\\to j}\\,a_i + b_j \\qquad a_j = \\sigma(z_j)\\;\\;(\\text{H, G}) \\qquad \\hat y = z_{\\text{Out}}`}
            />
            {selNode ? (
              <NeuronInspector id={selNode} layers={before} trace={trB[house]} />
            ) : (
              <p className="p21-hint">
                Select a neuron to see its weighted sum and activation for this house.
              </p>
            )}
          </>
        );
      case 1:
        return (
          <Tex
            block
            name="s411-L"
            tex={`\\begin{aligned}
${HOUSES.map((hh, n) => `\\ell_${n + 1} &= (${tn(it.preds[n])} - ${hh.actual})^2 = ${tn(trB[n].loss)}`).join('\\\\\n')}\\\\
L &= \\tfrac13(\\ell_1+\\ell_2+\\ell_3) = \\mathbf{${tn(it.loss)}}
\\end{aligned}`}
          />
        );
      case 2:
        return (
          <>
            <Tex
              block
              tex={`\\frac{\\partial \\ell_n}{\\partial \\hat y} = 2(\\hat y_n - y_n) = ${trB.map((x) => tn(x.dyhat)).join(',\\;')} \\qquad \\frac{\\partial L}{\\partial a_H} = \\sum_G \\frac{\\partial L}{\\partial z_G}\\,w_{H\\to G}`}
            />
            <div data-value="s411-mean">
              <GradInspector p={p} traces={trB} mean={valueOf(p, grads)} />
            </div>
          </>
        );
      case 3:
        return (
          <div data-value="s411-upd">
            <ParamInspector
              p={p}
              before={valueOf(p, it.before)}
              grad={valueOf(p, grads)}
              lr={ETA4}
              after={valueOf(p, it.after)}
            />
          </div>
        );
      default:
        return (
          <>
            <Tex
              block
              name="s411-next"
              tex={`L^{(${k + 1})} = ${tn(it.loss)} \\;\\longrightarrow\\; L^{(${k + 2})} = ${tn(it.lossAfter)} \\quad (${it.lossAfter - it.loss < 0 ? '' : '+'}${tn(it.lossAfter - it.loss, 4)})`}
            />
            <GradInspector p={p} traces={trA} />
            <p className="p21-hint">
              The next iteration starts from these updated parameters: a new forward pass, a new loss, new
              gradients.
            </p>
          </>
        );
    }
  })();

  return (
    <div className="p21-body">
      <p className="p21-lede">
        forward → loss → backpropagation → update → next iteration, repeated on the three houses, η = {ETA4}.
      </p>
      <div className="lr-s6-bar lr-s4-bar s3-controls">
        <button
          type="button"
          className="lv-btn lv-btn-primary p22-btn-sm"
          onClick={() => setOn(!on)}
          aria-pressed={on}
          data-control="s411-play"
        >
          {on ? '❚❚ Pause' : k === 0 && ph === 0 && sub === SUBS[0] - 1 ? '▶ Start training' : '▶ Resume'}
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            setOn(false);
            advance();
          }}
          data-control="s411-stepper"
        >
          Next step
        </button>
        <button type="button" className="lv-btn p22-btn-sm" onClick={nextPhase} data-control="s411-phase">
          Next phase →
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => {
            if (ph < PHASES.length - 1) {
              setOn(false);
              goPhase(PHASES.length - 1, false);
            } else nextPhase();
          }}
          data-control="s411-iter"
        >
          {ph < PHASES.length - 1 ? 'Finish this iteration' : 'Next iteration →'}
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => runMore(10)}
          data-control="s411-ten"
        >
          Run 10 more
        </button>
        <span className="lr-steps-label">Inspect:</span>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => inspect(k - 1)}
          disabled={k === 0}
          data-control="s411-prev"
        >
          ‹ Previous iteration
        </button>
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => inspect(k + 1)}
          disabled={k >= latest}
          data-control="s411-later"
        >
          Later iteration ›
        </button>
        <span className="p21-hint" data-value="s411-count">
          {latest + 1} iteration{latest ? 's' : ''} run
        </span>
      </div>
      <div className="s3-stage">
        <div>
          <div className="s3-row">
            <HousePicker value={house} set={setHouse} name="s411" />
          </div>
          <LiveNet
            name="s411-net"
            layers={layers}
            trace={trace}
            upTo={upTo}
            lossText={lossText}
            sel={sel}
            onSel={setSel}
            mode={mode}
            grads={grads}
            prev={before}
            flow={flow}
            flowReverse={reverse}
            flowLabel={(f) => (ph === 0 && f in revealed(trace) ? revealed(trace)[f] : undefined)}
            highlight={highlight}
            notes={notes}
            label={`Iteration ${k + 1}, ${PHASES[ph]}; ${layers === after ? 'updated' : 'current'} parameters; ${HOUSES[house].area} m² house`}
          />
        </div>
        <div className="s3-aside">
          <div className="s3-phase" data-value="s411-body" data-phase={ph} data-iter={k}>
            <p className="s3-phase-title" data-value="s411-where">
              Iteration {k + 1} · {PHASES[ph]}
            </p>
            {phaseMath}
          </div>
          <RunsChart
            title="Loss L so far"
            xLabel="iteration"
            log
            start0
            wide
            height={130}
            marker={k}
            emphasis={0}
            onPick={inspect}
            series={[{ label: `η = ${ETA4}`, values: lossCurve(h) }]}
          />
        </div>
      </div>
      <p className="p21-hint" data-value="s411-selected">
        Selected: <PName p={p} /> = {fx(valueOf(p, before), 4)} (select a connection, or a neuron for its bias
        and its computation).
      </p>
      <Disclosure summary={`All 15 parameters at iteration ${k + 1}: value, gradient, update`}>
        <ParamTable
          name="s411"
          caption={`Iteration ${k + 1}: parameters, gradients and updates`}
          sel={sel}
          onSel={setSel}
          cols={[
            { head: 'θ', cell: (q) => fx(valueOf(q, it.before), 4) },
            { head: '∂L/∂θ', cell: (q) => fx(valueOf(q, it.grads)), name: 's411-g' },
            { head: '−η ∂L/∂θ', cell: (q) => sx(-ETA4 * valueOf(q, it.grads), 6) },
            { head: 'θ new', cell: (q) => fx(valueOf(q, it.after), 5), name: 's411-new' },
          ]}
        />
      </Disclosure>
      <Disclosure summary="Per-house forward passes and losses">
        {HOUSES.map((hh, n) => (
          <div key={hh.id} className="lr-dv" data-value={`s411-house-${n}`}>
            <p className="s3-phase-title">
              {hh.area} m² · {hh.rooms} rooms · y = {hh.actual}
            </p>
            {[0, 1, 2, 3, 4].map((j) => (
              <div key={j}>{forwardMath(j, trB[n], before, hh.actual)}</div>
            ))}
          </div>
        ))}
      </Disclosure>
      {latest >= 9 && (
        <Closing>
          After {latest + 1} iterations L is {fx(h[latest].lossAfter)} (it started at {fx(h[0].loss)}). Each
          iteration ran the same five phases, each time from the parameters the previous one left.
        </Closing>
      )}
    </div>
  );
}

/** The forward values of a trace, for the packets travelling along the connections. */
function revealed(t: ReturnType<typeof traceHouse>): Record<string, string> {
  const v: Record<string, string> = {};
  NODES.n2221.forEach((ids, l) =>
    ids.forEach((n, j) => (v[n] = l === 0 ? fx(t.x[j], 1) : fx(t.layers[l - 1].a[j], 2))),
  );
  return v;
}
