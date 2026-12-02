/**
 * Stage 2, Section 4 — Backpropagation through a deeper network (ADR-127). One slide, one continuous progression on
 * the 2–2–2–1 network, built around one interaction: a complete chain-rule equation whose factors are selected
 * directly, with the network highlighting the factor's step and the derivation panel under the equation showing
 * its original operation, differentiation, substitution, result and contribution.
 *
 *   A   The forward pass, layer by layer (play, pause, replay, step): the values the backward pass will use.
 *   B   One path: the weight H1 → G1.
 *   C   Two paths: the weight A → H1, through G1, through G2, then both (their contributions add).
 *   D   The backward pass in four stages, each an equation of selectable factors: ∂L/∂ŷ; ∂L/∂a and ∂L/∂z for G1,
 *       G2; the same for H1, H2 (a sum over G1, G2); then all ten weight gradients, layer by layer.
 *
 * Every factor is a `chain.ts` term built from the engine's forward values, every earlier gradient is the engine's
 * backward value, and every equation's total is checked against the engine (unit tests). Nothing changes a
 * parameter. The house and completion are handed to Section 5 (`backprop.ts`).
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { LayeredNet } from '../page22/viz';
import { backprop, useBackprop } from './backprop';
import { backChains, chainMarks, rowMarks, weightChain, weightInfo, type Chain } from './chain';
import { DerivationPanel, D } from './derive';
import { InteractiveEquation, selectionMarks, type EqSel } from './equation';
import { HOUSES, NODES, useNet, type Layer } from './experiment';
import { lakh } from './format';
import { traceHouse, type Trace } from './gradients';
import { Guide } from './guide';
import { HousePicker, drawn } from './netdraw';
import { Closing } from './Stage1';

const f3 = (v: number) => (v.toFixed(3) === '-0.000' ? '0.000' : v.toFixed(3)).replace('-', '−');
const p3 = (v: number) => (v < 0 ? `(${f3(v)})` : f3(v));
const sub = (n: string) => <sub>{n}</sub>;
const Hs = ['H1', 'H2'];
const Gs = ['G1', 'G2'];

/* ================================================================== the steps */

export const STEPS = [
  'Forward pass',
  'One path: H1 → G1',
  'A → H1: path through G1',
  'A → H1: path through G2',
  'A → H1: both paths',
  'Backward 1: loss → output',
  'Backward 2: output → G1, G2',
  'Backward 3: G1, G2 → H1, H2',
  'Backward 4: all ten weight gradients',
];
const STAGE_OF_STEP: Record<number, 1 | 2 | 3 | 4> = { 5: 1, 6: 2, 7: 3, 8: 4 };
/** The ten weights, by layer, as the final step lists them for inspection. */
const WEIGHT_GROUPS: { label: string; ids: [string, string][] }[] = [
  {
    label: 'Input → H',
    ids: [
      ['A', 'H1'],
      ['R', 'H1'],
      ['A', 'H2'],
      ['R', 'H2'],
    ],
  },
  {
    label: 'H → G',
    ids: [
      ['H1', 'G1'],
      ['H2', 'G1'],
      ['H1', 'G2'],
      ['H2', 'G2'],
    ],
  },
  {
    label: 'G → Out',
    ids: [
      ['G1', 'Out'],
      ['G2', 'Out'],
    ],
  },
];
const FWD = ['Inputs', 'First hidden layer', 'Second hidden layer', 'Output', 'Loss'];
/** Milliseconds a layer stays on screen while the forward pass plays. */
export const FWD_MS = 2600;

/** The forward pass, one layer at a time: equations, each with its result. */
export function forwardMath(k: number, t: Trace, layers: Layer[], y: number): ReactNode {
  const [L1, L2, L3] = layers;
  const sum = (ids: string[], w: number[], vals: number[], b: number) =>
    `${ids.map((_, i) => `${p3(w[i])} × ${f3(vals[i])}`).join(' + ')} + ${p3(b)}`;
  if (k === 0)
    return (
      <p className="lr-math" data-value="fwd-in">
        A = area ÷ 100 = {f3(t.x[0])} · R = rooms = {f3(t.x[1])}
      </p>
    );
  if (k === 1 || k === 2) {
    const ids = k === 1 ? Hs : Gs;
    const L = k === 1 ? L1 : L2;
    const ins = k === 1 ? t.x : t.layers[0].a;
    const names = k === 1 ? ['A', 'R'] : Hs;
    return ids.map((n, j) => (
      <p key={n} className="lr-math" data-value={`fwd-${n}`}>
        z{sub(n)} = {sum(names, L.w[j], ins, L.b[j])} = {f3(t.layers[k - 1].z[j])} → a{sub(n)} = σ(z{sub(n)})
        = <strong>{f3(t.layers[k - 1].a[j])}</strong>
      </p>
    ));
  }
  if (k === 3)
    return (
      <p className="lr-math" data-value="fwd-Out">
        ŷ = {sum(Gs, L3.w[0], t.layers[1].a, L3.b[0])} = <strong>{f3(t.yhat)}</strong> (no activation)
      </p>
    );
  return (
    <p className="lr-math" data-value="fwd-L">
      L = (ŷ − y)<sup>2</sup> = ({f3(t.yhat)} − {y})<sup>2</sup> = <strong>{f3(t.loss)}</strong>
    </p>
  );
}

/* ================================================================== the slide */

export function S4Backprop() {
  const layers = useNet('n2221');
  const { house } = useBackprop();
  const h = HOUSES[house];
  const t = useMemo(() => traceHouse(layers, h), [layers, h]);
  const one = useMemo(() => weightChain('n2221', layers, t, 'H1', 'G1'), [layers, t]);
  const two = useMemo(() => weightChain('n2221', layers, t, 'A', 'H1'), [layers, t]);
  const steps = useMemo(() => backChains('n2221', layers, t), [layers, t]);
  const [step, setStep] = useState(0);
  const [fs, setFs] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [shown, setShown] = useState<Record<number, number>>({ 1: 0, 2: 0, 3: 0, 4: 0 });
  const [cur, setCur] = useState<string>('dyhat');
  const [sel, setSel] = useState<EqSel>('term:0:0');
  // The final step, once all ten gradients are calculated: the weight being inspected, its path, what was seen.
  const [insp, setInsp] = useState<[string, string] | null>(null);
  const [ipath, setIpath] = useState<number | 'all'>('all');
  const [seen, setSeen] = useState<Set<string>>(new Set());

  // The forward pass plays one layer at a time.
  useEffect(() => {
    if (!playing || step !== 0) return;
    if (fs >= FWD.length - 1) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => setFs((k) => Math.min(k + 1, FWD.length - 1)), FWD_MS);
    return () => window.clearTimeout(id);
  }, [playing, fs, step]);

  const ofStage = (s: number) => steps.filter((x) => x.stage === s);
  const computed = steps.filter((x) => ofStage(x.stage).indexOf(x) < shown[x.stage]);
  const stage = STAGE_OF_STEP[step];
  const done = shown[4] >= ofStage(4).length;
  useEffect(() => {
    if (done) backprop.complete();
  }, [done]);

  // Inspecting a weight (final step): its complete chain rule, path by path, from the same forward values.
  const inspecting = step === 8 && done && insp !== null;
  const wchain = useMemo(
    () => (insp ? weightChain('n2221', layers, t, insp[0], insp[1]) : null),
    [layers, t, insp],
  );
  const wstep = insp ? steps.find((x) => x.id === `w-${insp[0]}-${insp[1]}`) : undefined;
  const wengine = insp
    ? (() => {
        const wi = weightInfo('n2221', layers, insp[0], insp[1]);
        return t.back[wi.layer].dw[wi.j][wi.i];
      })()
    : undefined;
  const wpath = wchain && ipath !== 'all' && ipath < wchain.rows.length ? ipath : 'all';

  // The equation in view.
  const curStep = steps.find((x) => x.id === cur);
  const chain: Chain | null = inspecting
    ? wchain
    : step === 0
      ? null
      : step === 1
        ? one
        : step <= 4
          ? two
          : (curStep?.chain ?? null);
  const engine = inspecting
    ? wengine
    : step === 1
      ? t.back[1].dw[0][0]
      : step >= 2 && step <= 4
        ? t.back[0].dw[0][0]
        : curStep?.engine;

  const go = (s: number) => {
    setStep(s);
    const st = STAGE_OF_STEP[s];
    if (st) {
      const list = ofStage(st);
      const n = Math.max(shown[st], 1);
      if (shown[st] === 0) setShown((x) => ({ ...x, [st]: 1 }));
      setCur(list[n - 1].id);
      setSel('lhs');
    } else setSel(s === 0 ? null : s === 2 ? 'row:0' : s === 3 ? 'row:1' : s === 4 ? 'lhs' : 'term:0:0');
  };
  const inspect = (f: string, to: string) => {
    setInsp([f, to]);
    setIpath('all');
    setSel('lhs');
    setSeen((x) => new Set(x).add(`${f}-${to}`));
  };
  const calc = () => {
    if (!stage) return;
    const list = ofStage(stage);
    const n = Math.min(shown[stage] + 1, list.length);
    setShown((x) => ({ ...x, [stage]: n }));
    setCur(list[n - 1].id);
    setSel('lhs');
    // The last gradient completes the pass: its full chain rule opens, and every weight can now be inspected.
    if (stage === 4 && n === list.length) {
      const [, f, to] = list[n - 1].id.split('-');
      inspect(f, to);
    }
  };
  const open = (id: string) => {
    setCur(id);
    setSel('lhs');
    setInsp(null);
  };
  const onEqSel = (k: string) => {
    setSel(k);
    if (!inspecting || !wchain || wchain.rows.length < 2) return;
    const r = /^row:(\d+)$/.exec(k);
    if (r) setIpath(Number(r[1]));
    const m = /^term:(\d+):/.exec(k);
    if (m && wpath !== 'all' && Number(m[1]) !== wpath) setIpath(Number(m[1]));
    if (k === 'lhs') setIpath('all');
  };

  // The network: forward values, the gradients calculated so far, and what the equation in view refers to.
  const fwdLayers = step === 0 ? fs : FWD.length - 1;
  const values: Record<string, string> = {};
  NODES.n2221.forEach((ids, l) =>
    ids.forEach((n, j) => {
      if (l <= fwdLayers) values[n] = l === 0 ? f3(t.x[j]) : f3(t.layers[l - 1].a[j]);
    }),
  );
  if (fwdLayers >= 3) values.Out = f3(t.yhat);
  if (fwdLayers >= 4) values.L = f3(t.loss);
  const notes: Record<string, string> = {};
  const back = new Set<string>();
  const grads: Record<string, string> = {};
  computed.forEach((x) => {
    if (x.id === 'dyhat') {
      notes.Out = `∂L/∂ŷ ${f3(x.engine)}`;
      back.add('Out-L');
    } else if (x.id.startsWith('dz-')) notes[x.id.slice(3)] = `∂L/∂z ${f3(x.engine)}`;
    else if (x.id.startsWith('da-')) {
      const n = x.id.slice(3);
      (n.startsWith('G') ? [`${n}-Out`] : Gs.map((g) => `${n}-${g}`)).forEach((e) => back.add(e));
    } else if (x.id.startsWith('w-')) {
      const key = x.id.slice(2);
      grads[key] = `∇ ${f3(x.engine)}`;
      back.add(key);
    }
  });
  let strong: string[] | undefined;
  let soft: string[] = [];
  if (step === 0) {
    const ids = NODES.n2221;
    const now = fs <= 3 ? ids[fs] : ['L'];
    const prev = fs <= 3 ? (ids[fs - 1] ?? []) : ['Out'];
    strong = [...now, ...prev.flatMap((p) => now.map((c) => `${p}-${c}`)), ...prev];
    soft = ids.slice(0, Math.max(0, fs - 1)).flat();
  } else if (step === 1) strong = rowMarks(one.rows[0], 'H1');
  else if (step <= 4) {
    const p1 = rowMarks(two.rows[0], 'A');
    const p2 = rowMarks(two.rows[1], 'A');
    strong = step === 2 ? p1 : step === 3 ? p2 : [...new Set([...p1, ...p2])];
    soft = step === 2 ? p2 : step === 3 ? p1 : [];
  } else if (inspecting && wchain && insp) {
    const pm = wchain.rows.map((r) => rowMarks(r, insp[0]));
    strong = wpath === 'all' ? [...new Set(pm.flat())] : pm[wpath];
    soft = wpath === 'all' ? [] : [...new Set(pm.filter((_, i) => i !== wpath).flat())];
  } else if (chain) {
    strong = chainMarks(chain);
    soft = [...new Set(computed.flatMap((x) => chainMarks(x.chain)))];
  }
  const focus = chain && sel && sel !== 'lhs' ? (selectionMarks(chain, sel) ?? []) : [];
  if (strong) strong = [...new Set([...strong, ...focus])];
  const label = (f: string, to: string) => {
    if (to === 'L') return null;
    if (grads[`${f}-${to}`]) return grads[`${f}-${to}`];
    const l = NODES.n2221.findIndex((x) => x.includes(to));
    return lakh(layers[l - 1].w[NODES.n2221[l].indexOf(to)][NODES.n2221[l - 1].indexOf(f)]);
  };

  const canNext =
    step < STEPS.length - 1 &&
    (step === 0 ? fs >= FWD.length - 1 : !stage || shown[stage] >= ofStage(stage).length);
  const lead: ReactNode[] = [
    <>The values the backward pass will use: inputs → H → G → ŷ → L.</>,
    <>One route from the weight to the loss, so one product of local derivatives. Select any factor.</>,
    <>
      H1 feeds G1 <em>and</em> G2: two routes to the loss. Path 1 (through G1) is lit; path 2 is kept in view.
    </>,
    <>Path 2, through G2: the same weight, another route. Path 1 is kept in view.</>,
    <>Both routes carry the weight’s effect, so their contributions add: ∂L/∂w = path 1 + path 2.</>,
    <>
      The backward pass starts at the loss. Each later equation reuses the gradient just calculated (dashed on
      the network; written under the neurons).
    </>,
    <>Back through the output’s weights, then through each G neuron’s sigmoid.</>,
    <>Each H neuron feeds G1 and G2: its gradient is a sum over both, then its sigmoid.</>,
    done ? (
      <>All ten calculated. Select a weight for its complete chain rule, a path, then any factor.</>
    ) : (
      <>
        Every weight: ∂L/∂w<sub>i→j</sub> = ∂L/∂z<sub>j</sub> · ∂z<sub>j</sub>/∂w<sub>i→j</sub>, layer by
        layer.
      </>
    ),
  ];

  return (
    <div className="p21-body">
      <div className="lr-s4">
        <div className="lr-s4-net" data-no-swipe>
          <HousePicker value={house} set={backprop.setHouse} name="bp" />
          <div className="lr-net lr-net-n2221">
            <LayeredNet
              label={`2–2–2–1 network; ${STEPS[step]}`}
              layers={drawn('n2221')}
              values={values}
              boxIds={['L']}
              edgeLabel={label}
              highlight={strong}
              soft={soft}
              focus={focus}
              backward={[...back]}
              notes={notes}
              selectedEdge={
                inspecting && insp
                  ? `${insp[0]}-${insp[1]}`
                  : step === 1
                    ? 'H1-G1'
                    : step >= 2 && step <= 4
                      ? 'A-H1'
                      : null
              }
              onSelectEdge={
                step === 8
                  ? (f, to) => {
                      if (!grads[`${f}-${to}`]) return;
                      if (done) inspect(f, to);
                      else open(`w-${f}-${to}`);
                    }
                  : undefined
              }
              edgeName={(f, to) =>
                `Weight ${f} to ${to}${grads[`${f}-${to}`] ? `, gradient ${grads[`${f}-${to}`]}` : ''}`
              }
              flow={step === 0 && fs > 0 && fs <= 3 ? fs - 1 : null}
              flowLabel={(f) => values[f]}
              flowMs={1400}
              height={320}
              maxGap={112}
            />
          </div>
        </div>
        <div className="p21-side">
          <Guide name="bp" steps={STEPS.map((text, i) => ({ text, done: step > i || (i === 8 && done) }))} />
        </div>
      </div>

      <div className="lr-s6-bar lr-s4-bar">
        <button
          type="button"
          className="lv-btn p22-btn-sm"
          onClick={() => go(step - 1)}
          disabled={step === 0}
          data-control="bp-back"
        >
          ← Back
        </button>
        <span className="lr-s6-step" data-value="bp-step">
          {step + 1}/{STEPS.length} · {STEPS[step]}
        </span>
        {step === 0 && (
          <>
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              onClick={() => setPlaying(!playing)}
              disabled={fs >= FWD.length - 1 && !playing}
              aria-pressed={playing}
              data-control="bp-play"
            >
              {playing ? '❚❚ Pause' : fs === 0 ? '▶ Play' : '▶ Resume'}
            </button>
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              onClick={() => {
                setPlaying(false);
                setFs(Math.min(fs + 1, FWD.length - 1));
              }}
              disabled={fs >= FWD.length - 1}
              data-control="bp-fwd-next"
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
              data-control="bp-replay"
            >
              ↺ Replay
            </button>
          </>
        )}
        {stage && (
          <button
            type="button"
            className="lv-btn p22-btn-sm"
            onClick={calc}
            disabled={shown[stage] >= ofStage(stage).length}
            data-control="bp-calc"
          >
            Calculate the next ({shown[stage]} of {ofStage(stage).length})
          </button>
        )}
        <button
          type="button"
          className="lv-btn lv-btn-primary p22-btn-sm"
          onClick={() => go(step + 1)}
          disabled={!canNext}
          data-control="bp-next"
        >
          {step < STEPS.length - 1 ? `Next: ${STEPS[step + 1]} →` : 'Backward pass complete'}
        </button>
      </div>
      <p className="lr-s4-lead" data-value="bp-lead">
        {lead[step]}
      </p>

      {step === 0 ? (
        <div className="lr-dv" data-value="bp-forward" data-stage={fs}>
          <div className="lr-dv-head">
            <span className="lr-comp-chip">
              Forward {fs + 1}/{FWD.length} · {FWD[fs]}
            </span>
          </div>
          {Array.from({ length: fs + 1 }, (_, k) => (
            <div key={k} className={k === fs ? '' : 'lr-dv-note'}>
              {forwardMath(k, t, layers, h.actual)}
            </div>
          ))}
        </div>
      ) : (
        chain && (
          <>
            {step === 8 && done && (
              <div
                className="lr-s4-weights"
                role="group"
                aria-label="The ten weight gradients"
                data-value="bp-weights"
              >
                {WEIGHT_GROUPS.map((g) => (
                  <div key={g.label} className="lr-s4-wgroup">
                    <span className="lr-steps-label">{g.label}</span>
                    {g.ids.map(([f, to]) => {
                      const st = steps.find((x) => x.id === `w-${f}-${to}`)!;
                      const on = inspecting && insp?.[0] === f && insp?.[1] === to;
                      return (
                        <button
                          key={`${f}-${to}`}
                          type="button"
                          className={`lr-step${seen.has(`${f}-${to}`) ? ' lr-step-seen' : ''}`}
                          aria-pressed={on}
                          onClick={() => inspect(f, to)}
                          data-control={`bp-w:${f}-${to}`}
                        >
                          {D(st.chain.lhs.num, st.chain.lhs.den)} = {f3(st.engine)}
                        </button>
                      );
                    })}
                  </div>
                ))}
              </div>
            )}
            {stage && computed.length > 0 && (
              <div
                className="lr-s5-earlier"
                role="group"
                aria-label="Gradients calculated so far"
                data-value="bp-computed"
              >
                <span className="lr-steps-label">{step === 8 && done ? 'Backward pass' : 'Calculated'}</span>
                {computed
                  .filter((x) => !(step === 8 && done && x.stage === 4))
                  .map((x) => (
                    <button
                      key={x.id}
                      type="button"
                      className="lr-step"
                      aria-pressed={!inspecting && cur === x.id}
                      onClick={() => open(x.id)}
                      data-control={`bp-item:${x.id}`}
                    >
                      {D(x.chain.lhs.num, x.chain.lhs.den)} = {f3(x.engine)}
                    </button>
                  ))}
              </div>
            )}
            {inspecting && wchain && insp && wstep && (
              <div className="lr-s4-insp" data-value="bp-insp">
                <p className="lr-math" data-value="bp-wback">
                  Backward pass: {D(wstep.chain.lhs.num, wstep.chain.lhs.den)} ={' '}
                  {wstep.chain.rows[0].terms.map((x, k) => (
                    <span key={k}>
                      {k > 0 && ' · '}
                      {D(x.num, x.den)}
                    </span>
                  ))}{' '}
                  = {wstep.chain.rows[0].terms.map((x) => p3(x.value)).join(' × ')} ={' '}
                  <strong>{f3(wstep.engine)}</strong>{' '}
                  <button
                    type="button"
                    className="lv-btn p22-btn-sm"
                    onClick={() => open(wstep.id)}
                    data-control="bp-wstep"
                  >
                    Open that step
                  </button>
                </p>
                <div
                  className="lr-s8-paths"
                  role="group"
                  aria-label="Paths to the loss"
                  data-value="bp-paths"
                >
                  <span className="lr-steps-label">
                    {wchain.rows.length === 1 ? 'One path' : `${wchain.rows.length} paths`}
                  </span>
                  {wchain.rows.map((r, i) => (
                    <button
                      key={i}
                      type="button"
                      className="lv-btn p22-btn-sm"
                      aria-pressed={wchain.rows.length > 1 && wpath === i}
                      onClick={() => {
                        setIpath(i);
                        setSel(`row:${i}`);
                      }}
                      data-control={`bp-path:${i}`}
                    >
                      {[
                        insp[0],
                        insp[1],
                        ...(r.label ? r.label.replace('through ', '').split(', ') : []),
                        ...(insp[1] === 'Out' ? [] : ['Out']),
                        'L',
                      ].join(' → ')}{' '}
                      = {f3(r.product)}
                    </button>
                  ))}
                  {wchain.rows.length > 1 && (
                    <button
                      type="button"
                      className="lv-btn p22-btn-sm"
                      aria-pressed={wpath === 'all'}
                      onClick={() => {
                        setIpath('all');
                        setSel('lhs');
                      }}
                      data-control="bp-path:all"
                    >
                      Both paths
                    </button>
                  )}
                </div>
              </div>
            )}
            <div className="lr-eq-wrap">
              <InteractiveEquation
                chain={chain}
                sel={sel}
                onSel={onEqSel}
                name="bp"
                fmt={f3}
                label={`Chain rule for ${inspecting && insp ? `the weight ${insp[0]} to ${insp[1]}` : step === 1 ? 'the weight H1 to G1' : step <= 4 ? 'the weight A to H1' : (curStep?.id ?? '')}`}
                complete={step === 1 || step >= 4}
                rowMore={() => false}
                rowClass={(r) =>
                  (step === 2 && r === 1) ||
                  (step === 3 && r === 0) ||
                  (inspecting && wpath !== 'all' && r !== wpath)
                    ? 'eq-row-soft'
                    : undefined
                }
                termClass={(r, k) => {
                  const m = sel && /^term:(\d+):(\d+)$/.exec(sel);
                  return m && Number(m[1]) === r && k < Number(m[2]) ? 'eq-frac-in' : undefined;
                }}
              />
            </div>
            <DerivationPanel
              chain={chain}
              sel={sel}
              name="bp"
              steps={steps}
              engine={step === 2 || step === 3 ? undefined : engine}
              onOpen={stage && !inspecting ? open : undefined}
            />
            {inspecting && wchain && sel !== 'lhs' && (
              <p className="lr-math lr-math-key" data-value="bp-wsum">
                {D(wchain.lhs.num, wchain.lhs.den)} ={' '}
                {wchain.rows.length > 1 && (
                  <>
                    {wchain.rows.map((r, i) => (
                      <span key={i} className={wpath === i ? 'lr-dv-sel' : undefined}>
                        {i > 0 && ' + '}
                        {p3(r.product)}
                      </span>
                    ))}{' '}
                    ={' '}
                  </>
                )}
                <strong>{f3(wchain.total)}</strong> · engine {f3(wengine!)}
              </p>
            )}
            {step === 4 && sel !== 'lhs' && (
              <p className="lr-math lr-math-key" data-value="bp-sum">
                ∂L/∂w<sub>A→H1</sub> = ∂L/∂w<sub>A→H1</sub>|<sub>G1</sub> + ∂L/∂w<sub>A→H1</sub>|<sub>G2</sub>{' '}
                = {p3(two.rows[0].product)} + {p3(two.rows[1].product)} = <strong>{f3(two.total)}</strong> ·
                engine {f3(t.back[0].dw[0][0])}
              </p>
            )}
            {done && step === 8 && (
              <Closing>
                Ten gradients from one backward pass; no weight has changed. Section 5 explores every weight,
                path and factor freely.
              </Closing>
            )}
          </>
        )
      )}
    </div>
  );
}
