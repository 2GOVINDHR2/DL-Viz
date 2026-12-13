/**
 * Page 2.3 · From Inputs to Predictions (ADR-119): the nine passages. Every number, region and curve comes from
 * `compute.ts` (engine forward passes; the step function is defined there).
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { ValueSlider } from '../components/ui';
import { EMAILS, FEATURES, MAIN, byId } from '../page21/data';
import { LabelText, ScoreScale, num, useReducedMotion } from '../page21/viz';
import { LayeredNet } from '../page22/viz';
import {
  activationValues,
  composeLinear,
  correctCount,
  predict,
  runNet,
  scoreGrid,
  type NetRun,
} from './compute';
import {
  ACTIVATIONS,
  BIAS_DEFAULT,
  BIAS_POINTS,
  BIAS_W,
  EMAIL_IDS,
  EMAIL_NET,
  LINEAR_NEURON,
  LINEAR_POINTS,
  THRESHOLD,
  XOR_POINTS,
  actNet,
  type ActName,
  type DenseLayer,
} from './data';
import { ActGraph, NeuronInspect, PlaneSketch, RegionPlot, type PlotPoint } from './viz';

const GRID = 40;
const LAYER_NAMES = ['Input layer', 'Hidden layer 1', 'Hidden layer 2', 'Output layer'];
const NET_LAYERS = EMAIL_IDS.map((ids, l) => ({ name: LAYER_NAMES[l], ids }));
const label = (c: 0 | 1) => (c === 1 ? 'suspicious' : 'legitimate');
const actual = (id: string) => (byId(id).actual === 'suspicious' ? 1 : 0) as 0 | 1;
/** The names of a neuron's inputs: the four characteristics, or the previous layer's neurons. */
const inputNames = (layer: number) => (layer === 0 ? FEATURES.map((f) => f.glyph) : EMAIL_IDS[layer]);
/** Which layer (1–3) and index a neuron id belongs to. */
const where = (id: string): [number, number] => {
  for (let l = 1; l < EMAIL_IDS.length; l++) {
    const j = EMAIL_IDS[l].indexOf(id);
    if (j >= 0) return [l, j];
  }
  return [0, EMAIL_IDS[0].indexOf(id)];
};

function Closing({ children, transition }: { children: ReactNode; transition?: ReactNode }) {
  return (
    <div className="p22-closing" data-value="closing">
      <p className="p21-takeaway">{children}</p>
      {transition && <p className="p22-transition">{transition}</p>}
    </div>
  );
}

function EmailPicker({ id, onPick, name }: { id: string; onPick: (id: string) => void; name: string }) {
  return (
    <div className="p21-emails" role="radiogroup" aria-labelledby={`${name}-label`} data-own-arrows>
      <span id={`${name}-label`} className="p21-emails-label">
        Email:
      </span>
      {EMAILS.map((m) => (
        <button
          key={m.id}
          type="button"
          role="radio"
          aria-checked={m.id === id}
          className="p21-email-pick"
          onClick={() => onPick(m.id)}
          data-control={`${name}-email:${m.id}`}
        >
          <span className="p21-pick-from">{m.from}</span>
        </button>
      ))}
    </div>
  );
}

/** Score, prediction and actual label, kept apart. */
function Terms({ score, id }: { score: number; id: string }) {
  const p = predict(score);
  const a = actual(id);
  return (
    <dl className="p23-terms" data-value="terms" data-correct={p === a}>
      <div data-term="score">
        <dt>Output score</dt>
        <dd data-value="term-score">{num.score(score)}</dd>
        <dd className="p23-term-note">The number the output neuron produced.</dd>
      </div>
      <div data-term="prediction">
        <dt>Prediction</dt>
        <dd data-value="term-prediction">
          <LabelText label={label(p)} />
        </dd>
        <dd className="p23-term-note">
          The class after the threshold: score ≥ {num.threshold(THRESHOLD)} → suspicious.
        </dd>
      </div>
      <div data-term="actual">
        <dt>Actual label</dt>
        <dd data-value="term-actual">
          <LabelText label={label(a)} />
        </dd>
        <dd className="p23-term-note">The correct class of this email.</dd>
      </div>
    </dl>
  );
}

/* ================================================================== Section 1 */

const LAYER_ROLE = [
  'The four characteristics of an email, as 0s and 1s: L links, W wording, S sender, F formatting.',
  'H1 and H2 each combine all four characteristics.',
  'G1 and G2 combine H1’s and H2’s outputs: a second stage of computation, working on the first stage’s results.',
  'Out combines G1 and G2 into the final score.',
];

/** Passage 1: the 4–2–2–1 network, layer by layer. */
export function P1() {
  const [layer, setLayer] = useState<number | null>(null);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        This network decides whether an email is suspicious from the four characteristics you met in{' '}
        <em>From a Neuron to a Network</em>. It has two hidden layers, so information passes through two
        stages of computation before the output.
      </p>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <LayeredNet
            label="A 4–2–2–1 network: four inputs, two hidden layers of two neurons, one output neuron"
            layers={NET_LAYERS}
            highlightLayer={layer}
            output="score"
            height={300}
          />
        </div>
        <div className="p21-side">
          <p className="p21-task">
            <strong>Select a layer</strong> to see what it does in this network.
          </p>
          <div className="p22-modes" role="radiogroup" aria-label="Layers" data-own-arrows>
            {LAYER_NAMES.map((n, l) => (
              <button
                key={n}
                type="button"
                role="radio"
                aria-checked={layer === l}
                className="p21-tab"
                onClick={() => setLayer(l)}
                data-control={`p1-layer:${l}`}
              >
                {n}
              </button>
            ))}
          </div>
          <p className="p21-note" aria-live="polite" data-value="p1-role">
            {layer === null ? (
              'Each layer works on the previous layer’s outputs.'
            ) : (
              <>
                <strong>{LAYER_NAMES[layer]}.</strong> {LAYER_ROLE[layer]}
              </>
            )}
          </p>
          <ul className="p23-legend">
            {FEATURES.map((f) => (
              <li key={f.id}>
                <strong>{f.glyph}</strong> {f.name}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}

const STAGES = [
  'Four input features enter the network',
  'The first hidden layer computes',
  'Its outputs become the second hidden layer’s inputs',
  'The second hidden layer computes',
  'Its outputs are passed to the output neuron',
  'The output neuron produces the score',
  'The threshold turns the score into a prediction',
];
const LAST = STAGES.length;
/** The layer whose values travel at a stage (along the connections leaving it). */
const FLOW: Record<number, number> = { 2: 0, 3: 1, 5: 2 };
/** The neuron inspected by default when a stage computes. */
const FOCUS: Record<number, string> = { 2: 'H1', 4: 'G1', 6: 'Out' };
const TRAVEL_MS = 1200;

/**
 * The forward pass of the email network, stage by stage, on any email: values travel along the connections they
 * belong to, a layer's values appear when it has computed, and any computed neuron can be inspected.
 */
function ForwardPass({
  name,
  play = false,
  email,
}: {
  name: string;
  play?: boolean;
  /** An email chosen elsewhere on the passage; without it the forward pass has its own email picker. */
  email?: string;
}) {
  const [own, setId] = useState(MAIN.id);
  const id = email ?? own;
  const run = useMemo(() => runNet(EMAIL_NET, byId(id).x), [id]);
  const [stage, setStage] = useState(1);
  const [sel, setSel] = useState<string | null>(null);
  const [playing, setPlaying] = useState(play);
  const [arrived, setArrived] = useState(true);
  const [runKey, setRunKey] = useState(0);
  const reduced = useReducedMotion();
  const travel = reduced ? 0 : TRAVEL_MS;
  const moving = FLOW[stage] !== undefined;
  useEffect(() => {
    if (!moving) {
      setArrived(true);
      return;
    }
    setArrived(false);
    const t = setTimeout(() => setArrived(true), travel);
    return () => clearTimeout(t);
  }, [stage, runKey, id, moving, travel]);
  useEffect(() => {
    if (!playing) return;
    if (stage >= LAST) {
      setPlaying(false);
      return;
    }
    const t = setTimeout(
      () => {
        const k = stage + 1;
        setStage(k);
        if (FOCUS[k]) setSel(FOCUS[k]);
      },
      (reduced ? 700 : TRAVEL_MS) + 1200,
    );
    return () => clearTimeout(t);
  }, [playing, stage, reduced]);
  function go(s: number) {
    const k = Math.min(LAST, Math.max(1, s));
    setStage(k);
    if (FOCUS[k]) setSel(FOCUS[k]);
  }
  const restart = (andPlay: boolean) => {
    setStage(1);
    setSel(null);
    setRunKey((r) => r + 1);
    setPlaying(andPlay);
  };
  // Which layers have computed (their values are shown).
  const done = (l: number) =>
    l === 1 ? stage > 2 || (stage === 2 && arrived) : l === 2 ? stage >= 4 : stage >= 6;
  const values: Record<string, string | undefined> = {};
  EMAIL_IDS[0].forEach((f, i) => (values[f] = String(run.x[i])));
  for (let l = 1; l < 4; l++)
    if (done(l))
      EMAIL_IDS[l].forEach(
        (nid, j) => (values[nid] = (l === 3 ? 'score ' : '') + num.score(run.layers[l - 1][j].score)),
      );
  const highlight = stage === 1 ? 0 : stage <= 2 ? 1 : stage <= 4 ? 2 : 3;
  const shown = sel && done(where(sel)[0]) ? sel : null;
  const [sl, sj] = shown ? where(shown) : [0, 0];
  return (
    <div className="p23-fp" data-value={`${name}-fp`}>
      {email === undefined && (
        <EmailPicker
          id={id}
          onPick={(e) => {
            setId(e);
            restart(false);
          }}
          name={name}
        />
      )}
      <ol className="p21-steps" aria-label="Stages of the computation" data-own-arrows>
        {STAGES.map((s, i) => (
          <li key={s}>
            <button
              type="button"
              aria-current={stage === i + 1 ? 'step' : undefined}
              className={`p21-step${stage === i + 1 ? ' p21-step-on' : ''}${stage > i + 1 ? ' p21-step-done' : ''}`}
              onClick={() => {
                setPlaying(false);
                go(i + 1);
              }}
              data-control={`${name}-stage:${i + 1}`}
            >
              {i + 1}
            </button>
          </li>
        ))}
      </ol>
      <div className="p21-two p21-two-wide">
        <div data-no-swipe>
          <LayeredNet
            key={`${id}-${stage}-${runKey}`}
            label={`The network computing on ${byId(id).from}’s email, stage ${stage}`}
            layers={NET_LAYERS}
            values={values}
            highlightLayer={highlight}
            selected={shown}
            onSelect={(n) => done(where(n)[0]) && setSel(n)}
            selectable={(n) => where(n)[0] > 0 && done(where(n)[0])}
            edgeActive={(from) => {
              const l = where(from)[0];
              return stage === 1 ? l === 0 : FLOW[stage] === l;
            }}
            flow={moving && !arrived ? FLOW[stage] : null}
            flowLabel={(from) => values[from]?.replace('score ', '')}
            flowMs={TRAVEL_MS}
            output="score"
            height={300}
          />
        </div>
        <div className="p21-side">
          <div className="p21-controls">
            <button
              type="button"
              className="lv-btn"
              onClick={() => {
                setPlaying(false);
                go(stage - 1);
              }}
              disabled={stage === 1}
              data-control={`${name}-back`}
            >
              ← Back
            </button>
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              onClick={() => {
                setPlaying(false);
                go(stage + 1);
              }}
              disabled={stage === LAST}
              data-control={`${name}-next`}
            >
              Next stage →
            </button>
            {playing ? (
              <button
                type="button"
                className="lv-btn"
                onClick={() => setPlaying(false)}
                data-control={`${name}-pause`}
              >
                ❚❚ Pause
              </button>
            ) : (
              <button
                type="button"
                className="lv-btn"
                onClick={() => restart(true)}
                data-control={`${name}-replay`}
              >
                ↻ Replay
              </button>
            )}
            <button
              type="button"
              className="lv-btn"
              onClick={() => restart(false)}
              data-control={`${name}-restart`}
            >
              ⟲ Restart
            </button>
          </div>
          <div className="p21-stagepanel" aria-live="polite" data-value={`${name}-stage`} data-stage={stage}>
            <p className="p21-stagepanel-title">
              <strong>
                Stage {stage} of {LAST} · {STAGES[stage - 1]}
              </strong>
            </p>
            {stage === 1 && (
              <p>
                {byId(id).from}’s email: L = {run.x[0]}, W = {run.x[1]}, S = {run.x[2]}, F = {run.x[3]}. Each
                value is sent to both neurons of hidden layer 1.
              </p>
            )}
            {stage === 3 && (
              <p data-value={`${name}-handover-1`}>
                H1 = {num.score(run.layers[0][0].score)} and H2 = {num.score(run.layers[0][1].score)} travel
                to G1 and G2: they are hidden layer 2’s inputs.
              </p>
            )}
            {stage === 5 && (
              <p data-value={`${name}-handover-2`}>
                G1 = {num.score(run.layers[1][0].score)} and G2 = {num.score(run.layers[1][1].score)} travel
                to the output neuron.
              </p>
            )}
            {stage === LAST && (
              <>
                <ScoreScale score={run.score} threshold={THRESHOLD} />
                <p data-value={`${name}-prediction`}>
                  Prediction: <LabelText label={label(predict(run.score))} /> · actual label:{' '}
                  <LabelText label={byId(id).actual} />
                </p>
              </>
            )}
            {shown ? (
              <NeuronInspect id={shown} n={run.layers[sl - 1][sj]} inputs={inputNames(sl - 1)} />
            ) : (
              stage !== 1 &&
              stage !== LAST && <p className="p21-hint">Select a neuron that has computed to inspect it.</p>
            )}
            {stage > 1 && stage !== LAST && shown && (
              <p className="p21-hint">Select another neuron that has computed to inspect it.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

/** Passage 2: follow the computation, stage by stage. */
export function P2() {
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Follow one email through the network. Use <strong>Next stage</strong> to move on; select any neuron
        that has computed to see its calculation.
      </p>
      <ForwardPass name="p2" />
    </div>
  );
}

const SLICE_LO = -0.25;
const SLICE_HI = 1.25;

/** Passage 3: the network's predicted regions on a two-dimensional slice, synchronised with one email's computation. */
export function P3() {
  const [L, setL] = useState<0 | 1>(0);
  const [S, setS] = useState<0 | 1>(0);
  const [id, setId] = useState('bank-pin');
  const [inspect, setInspect] = useState<string>('Out');
  const grid = useMemo(() => scoreGrid(EMAIL_NET, (u, v) => [L, u, S, v], GRID, SLICE_LO, SLICE_HI), [L, S]);
  const onSlice = EMAILS.filter((e) => e.x[0] === L && e.x[2] === S);
  const run = useMemo(() => runNet(EMAIL_NET, byId(id).x), [id]);
  const pick = (e: string) => {
    const x = byId(e).x;
    setL(x[0] as 0 | 1);
    setS(x[2] as 0 | 1);
    setId(e);
  };
  const setFixed = (nL: 0 | 1, nS: 0 | 1) => {
    setL(nL);
    setS(nS);
    const first = EMAILS.find((e) => e.x[0] === nL && e.x[2] === nS)!;
    setId(first.id);
  };
  const points: PlotPoint[] = onSlice.map((e) => ({
    id: e.id,
    x: e.x[1],
    y: e.x[3],
    c: actual(e.id),
    label: e.from,
    ok: predict(runNet(EMAIL_NET, e.x).score) === actual(e.id),
  }));
  const values: Record<string, string> = {};
  EMAIL_IDS[0].forEach((f, i) => (values[f] = String(run.x[i])));
  EMAIL_IDS.slice(1).forEach((ids, l) =>
    ids.forEach((n, j) => (values[n] = (l === 2 ? 'score ' : '') + num.score(run.layers[l][j].score))),
  );
  const [il, ij] = where(inspect);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The plot shows where the network predicts each class. Select a point (an email) to send it through the
        network.
      </p>
      <div className="p23-slicebar">
        <p className="p23-slice-note" data-value="p3-slice">
          <strong>A two-dimensional slice</strong> of the four-dimensional input space: wording (W) and
          formatting (F) vary along the axes; links (L) and sender (S) are held fixed at:
        </p>
        {(
          [
            ['L', L, (v: 0 | 1) => setFixed(v, S)],
            ['S', S, (v: 0 | 1) => setFixed(L, v)],
          ] as const
        ).map(([n, v, set]) => (
          <div
            key={n}
            className="p22-modes"
            role="radiogroup"
            aria-label={`Fixed value of ${n}`}
            data-own-arrows
          >
            <span className="p21-emails-label">{n} =</span>
            {([0, 1] as const).map((k) => (
              <button
                key={k}
                type="button"
                role="radio"
                aria-checked={v === k}
                className="p21-tab"
                onClick={() => set(k)}
                data-control={`p3-fix-${n}:${k}`}
              >
                {k}
              </button>
            ))}
          </div>
        ))}
      </div>
      <div className="p21-two">
        <div data-no-swipe>
          <RegionPlot
            lo={SLICE_LO}
            hi={SLICE_HI}
            grid={grid}
            points={points}
            selected={id}
            onSelect={setId}
            xLabel="W · unusual wording"
            yLabel="F · unusual formatting"
            label={`The network's predicted classes over wording and formatting, with links = ${L} and sender = ${S}`}
            classNames={['legitimate', 'suspicious']}
            caption={`Only this slice (L = ${L}, S = ${S}) is drawn: the full input space has four dimensions.`}
          />
          <EmailPicker id={id} onPick={pick} name="p3" />
        </div>
        <div className="p21-side">
          <LayeredNet
            label={`The network on ${byId(id).from}’s email`}
            layers={NET_LAYERS}
            values={values}
            selected={inspect}
            onSelect={setInspect}
            selectable={(n) => where(n)[0] > 0}
            height={260}
          />
          <p className="p21-line" data-value="p3-layers">
            Layer 1: ({run.layers[0].map((n) => num.score(n.score)).join(', ')}) → layer 2: (
            {run.layers[1].map((n) => num.score(n.score)).join(', ')}) → score {num.score(run.score)}
          </p>
          <p className="p21-note" data-value="p3-sync">
            <strong>{byId(id).from}</strong> sits at W = {run.x[1]}, F = {run.x[3]} on this slice, in the{' '}
            <LabelText label={label(predict(run.score))} /> region: score {num.score(run.score)}{' '}
            {run.score >= THRESHOLD ? '≥' : '<'} {num.threshold(THRESHOLD)}. Actual label:{' '}
            <LabelText label={byId(id).actual} />.
          </p>
          <NeuronInspect id={inspect} n={run.layers[il - 1][ij]} inputs={inputNames(il - 1)} />
        </div>
      </div>
    </div>
  );
}

/** Passage 4: the name for what the learner has followed, and the three outcomes kept apart. */
export function P4() {
  const [id, setId] = useState(MAIN.id);
  const run = useMemo(() => runNet(EMAIL_NET, byId(id).x), [id]);
  return (
    <div className="p21-body">
      <div className="p23-definition" data-value="p4-definition">
        <p className="p23-def-term">Forward propagation (forward pass)</p>
        <p>
          Forward propagation is the process through which information travels from the input layer, through
          the network’s computations, to produce its final output.
        </p>
      </div>
      <p className="p21-lede">
        What you followed on the last passages was a forward pass. It ends in three different things:
      </p>
      <EmailPicker id={id} onPick={setId} name="p4" />
      <Terms score={run.score} id={id} />
      <p className="p21-task">
        <strong>Replay the forward pass</strong> below, from the inputs to the prediction.
      </p>
      <ForwardPass key={id} name="p4fp" email={id} />
      <Closing transition="Why does each neuron add a bias and apply an activation function? The next section looks at both.">
        Information moves forward only: each layer uses the previous layer’s outputs, and the output neuron’s
        score is turned into a prediction by the threshold.
      </Closing>
    </div>
  );
}

/* ================================================================== Section 2 */

const BIAS_LO = -1;
const BIAS_HI = 3;

/** Passage 5: the same neuron, the same weights; bias on or off. */
export function P5() {
  const [on, setOn] = useState(false);
  const [b, setB] = useState(BIAS_DEFAULT);
  const bias = on ? b : 0;
  const net: DenseLayer[] = useMemo(() => [{ w: [[...BIAS_W]], b: [bias], act: 'sigmoid' }], [bias]);
  const grid = useMemo(() => scoreGrid(net, (u, v) => [u, v], GRID, BIAS_LO, BIAS_HI), [net]);
  const right = correctCount(net, BIAS_POINTS);
  const points: PlotPoint[] = BIAS_POINTS.map((p, i) => ({
    id: `b${i}`,
    ...p,
    ok: predict(runNet(net, [p.x, p.y]).score) === p.c,
  }));
  return (
    <div className="p21-body">
      <p className="p21-lede">
        One neuron with two inputs and fixed weights (1, 1): z = 1·x₁ + 1·x₂ + bias. It predicts class 1 where
        z ≥ 0. Switch the bias on and move it.
      </p>
      <div className="p21-two">
        <div data-no-swipe>
          <RegionPlot
            lo={BIAS_LO}
            hi={BIAS_HI}
            grid={grid}
            points={points}
            line={{ w: [BIAS_W[0], BIAS_W[1]], b: bias }}
            origin
            xLabel="x₁"
            yLabel="x₂"
            label={`One neuron's predicted classes, bias ${num.param(bias)}`}
          />
        </div>
        <div className="p21-side">
          <div className="p22-modes" role="radiogroup" aria-label="Bias" data-own-arrows>
            {(
              [
                [false, 'Without bias'],
                [true, 'With bias'],
              ] as const
            ).map(([v, n]) => (
              <button
                key={n}
                type="button"
                role="radio"
                aria-checked={on === v}
                className="p21-tab"
                onClick={() => setOn(v)}
                data-control={`p5-bias:${v ? 'on' : 'off'}`}
              >
                {n}
              </button>
            ))}
          </div>
          {on ? (
            <div className="lv-sliders-lg lv-sliders-fill p21-sliders" data-no-swipe>
              <ValueSlider
                label="Bias"
                role="bias"
                value={b}
                min={-4}
                max={2}
                step={0.1}
                onChange={setB}
                control="p5-b"
              />
            </div>
          ) : (
            <p className="p21-hint">Bias is 0: nothing can shift the boundary.</p>
          )}
          <p className="p21-line" data-value="p5-eq">
            z = 1·x₁ + 1·x₂ + ({num.param(bias)}); boundary (z = 0): x₁ + x₂ = {num.param(-bias)}
          </p>
          <p className="p22-count" data-value="p5-count">
            Correctly classified: <strong>{right} of 8</strong>
          </p>
          <p className="p21-note" data-value="p5-note">
            {on
              ? 'The weights have not changed, so the boundary keeps its direction; the bias slides it across the plane.'
              : 'Without bias, the boundary must pass through the origin (0, 0): the points cannot be separated here.'}
          </p>
          <Closing>
            Weights determine how strongly inputs influence a neuron. Bias provides an adjustable offset that
            shifts the neuron’s response.
          </Closing>
        </div>
      </div>
    </div>
  );
}

const STEPS6 = [
  'One straight line is enough',
  'One straight line is not enough',
  'Curved boundaries, several regions',
  'Beyond two dimensions',
];

/** Passage 6: linear and nonlinear relationships, in four steps. */
export function P6() {
  const [k, setK] = useState(0);
  const lin = useMemo(() => scoreGrid([LINEAR_NEURON], (u, v) => [u, v], GRID, -0.25, 1.5), []);
  const xorLine = useMemo(() => scoreGrid(actNet('linear'), (u, v) => [u, v], GRID, -0.5, 1.5), []);
  const xorNet = useMemo(() => scoreGrid(actNet('sigmoid'), (u, v) => [u, v], GRID, -0.5, 1.5), []);
  const pts = (net: DenseLayer[], data: typeof XOR_POINTS): PlotPoint[] =>
    data.map((p, i) => ({ id: `p${i}`, ...p, ok: predict(runNet(net, [p.x, p.y]).score) === p.c }));
  return (
    <div className="p21-body">
      <ol className="p21-steps" aria-label="Steps" data-own-arrows>
        {STEPS6.map((s, i) => (
          <li key={s}>
            <button
              type="button"
              aria-current={k === i ? 'step' : undefined}
              className={`p21-step${k === i ? ' p21-step-on' : ''}${k > i ? ' p21-step-done' : ''}`}
              onClick={() => setK(i)}
              data-control={`p6-step:${i + 1}`}
            >
              {i + 1} · {s}
            </button>
          </li>
        ))}
      </ol>
      <div className="p21-two" data-value="p6-view" data-step={k + 1}>
        <div data-no-swipe>
          {k === 0 && (
            <RegionPlot
              lo={-0.25}
              hi={1.5}
              grid={lin}
              points={pts([LINEAR_NEURON], LINEAR_POINTS)}
              line={{ w: [LINEAR_NEURON.w[0][0], LINEAR_NEURON.w[0][1]], b: LINEAR_NEURON.b[0] }}
              xLabel="x₁"
              yLabel="x₂"
              label="A dataset one straight line separates, with one neuron's regions"
            />
          )}
          {k === 1 && (
            <RegionPlot
              lo={-0.5}
              hi={1.5}
              grid={xorLine}
              points={pts(actNet('linear'), XOR_POINTS)}
              line={{
                w: composeLinear(actNet('linear')).w as [number, number],
                b: composeLinear(actNet('linear')).b,
              }}
              xLabel="A"
              yLabel="B"
              label="The XOR points with one straight boundary"
            />
          )}
          {k === 2 && (
            <RegionPlot
              lo={-0.5}
              hi={1.5}
              grid={xorNet}
              points={pts(actNet('sigmoid'), XOR_POINTS)}
              xLabel="A"
              yLabel="B"
              label="The XOR points with a small network's regions"
            />
          )}
          {k === 3 && (
            <div className="p23-dims">
              <figure>
                <RegionPlot
                  lo={-0.25}
                  hi={1.5}
                  grid={lin}
                  points={[]}
                  line={{ w: [LINEAR_NEURON.w[0][0], LINEAR_NEURON.w[0][1]], b: LINEAR_NEURON.b[0] }}
                  xLabel="x₁"
                  yLabel="x₂"
                  label="Two inputs: the boundary is a line"
                />
                <figcaption>2 inputs: a line</figcaption>
              </figure>
              <figure>
                <PlaneSketch />
                <figcaption>3 inputs: a plane (illustration)</figcaption>
              </figure>
            </div>
          )}
        </div>
        <div className="p21-side" aria-live="polite">
          {k === 0 && (
            <p className="p21-note" data-value="p6-text">
              These two groups can be separated by one straight line. One neuron does it: all eight points are
              on their class’s side ({correctCount([LINEAR_NEURON], LINEAR_POINTS)} of 8).
            </p>
          )}
          {k === 1 && (
            <p className="p21-note" data-value="p6-text">
              Recall XOR from <em>Understanding Network Architecture</em>: whichever way a straight line is
              drawn, one side holds a mix. This line gets {correctCount(actNet('linear'), XOR_POINTS)} of 4.
            </p>
          )}
          {k === 2 && (
            <p className="p21-note" data-value="p6-text">
              Some problems need more than one straight boundary. This small network (two hidden neurons)
              marks out a band between two boundaries: several regions, and a boundary that bends. It gets{' '}
              {correctCount(actNet('sigmoid'), XOR_POINTS)} of 4. Its boundary is curved, not literally made
              of straight pieces.
            </p>
          )}
          {k === 3 && (
            <div className="p21-note" data-value="p6-text">
              <p>A single threshold-based neuron always splits its inputs with something flat:</p>
              <ul>
                <li>2 inputs: a straight line.</li>
                <li>3 inputs: a flat plane.</li>
                <li>More inputs: a hyperplane, the same idea in more dimensions (w·x + b = 0).</li>
              </ul>
            </div>
          )}
          <div className="lv-row">
            <button
              type="button"
              className="lv-btn"
              onClick={() => setK(k - 1)}
              disabled={k === 0}
              data-control="p6-back"
            >
              ← Back
            </button>
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              onClick={() => setK(k + 1)}
              disabled={k === STEPS6.length - 1}
              data-control="p6-next"
            >
              Next →
            </button>
          </div>
          {k === STEPS6.length - 1 && (
            <Closing>
              A single threshold-based neuron produces a linear decision boundary. More complex classification
              relationships may require a network capable of representing nonlinear decision boundaries.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}

/** Passage 7: the same network with and without nonlinear hidden activations. */
export function P7() {
  const [cfg, setCfg] = useState<'linear' | 'sigmoid'>('linear');
  const net = useMemo(() => actNet(cfg), [cfg]);
  const grid = useMemo(() => scoreGrid(net, (u, v) => [u, v], GRID, -0.5, 1.5), [net]);
  const comp = useMemo(() => composeLinear(actNet('linear')), []);
  const rows = XOR_POINTS.map((p) => ({ p, r: runNet(net, [p.x, p.y]) }));
  const points: PlotPoint[] = rows.map(({ p, r }, i) => ({
    id: `x${i}`,
    ...p,
    ok: predict(r.score) === p.c,
  }));
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Stacking layers that only multiply, add and shift still gives one multiply-add-shift: the whole
        network stays a linear function of its inputs, whatever the number of layers. Compare the same network
        with and without a nonlinear activation in its hidden layer.
      </p>
      <div className="p22-modes" role="radiogroup" aria-label="Configuration" data-own-arrows>
        {(
          [
            ['linear', 'A · Linear only (no hidden activation)'],
            ['sigmoid', 'B · Sigmoid in the hidden layer'],
          ] as const
        ).map(([c, n]) => (
          <button
            key={c}
            type="button"
            role="radio"
            aria-checked={cfg === c}
            className="p21-tab"
            onClick={() => setCfg(c)}
            data-control={`p7-config:${c}`}
          >
            {n}
          </button>
        ))}
      </div>
      <div className="p21-two">
        <div data-no-swipe>
          <RegionPlot
            lo={-0.5}
            hi={1.5}
            grid={grid}
            points={points}
            xLabel="A"
            yLabel="B"
            label={`The network's predicted regions, configuration ${cfg === 'linear' ? 'A' : 'B'}`}
          />
        </div>
        <div className="p21-side">
          <LayeredNet
            label="A 2–2–1 network"
            layers={[
              { name: 'Inputs', ids: ['A', 'B'] },
              { name: cfg === 'linear' ? 'Hidden · no activation' : 'Hidden · sigmoid', ids: ['H1', 'H2'] },
              { name: 'Output · sigmoid', ids: ['Out'] },
            ]}
            highlightLayer={1}
            height={200}
          />
          <p className="p21-line" data-value="p7-weights">
            Same weights in both: H1 = 10A + 10B − 5, H2 = −4A − 4B + 6 (before activation); Out = 10·H1 +
            10·H2 − 14.5.
          </p>
          {cfg === 'linear' ? (
            <p className="p21-note" data-value="p7-collapse">
              Without a hidden activation, the network collapses to one line: Out’s z = {num.param(comp.w[0])}
              ·A + {num.param(comp.w[1])}·B {comp.b < 0 ? '−' : '+'} {num.param(Math.abs(comp.b))}. Its
              boundary is the straight line where that is 0, so at best 3 of the 4 points are on the right
              side.
            </p>
          ) : (
            <p className="p21-note" data-value="p7-collapse">
              With the sigmoid between the layers, no single line describes the network: its regions bend into
              a band around the two class-1 points.
            </p>
          )}
          <table className="p21-table p22-results" data-value="p7-table">
            <thead>
              <tr>
                <th scope="col">A, B</th>
                <th scope="col">Score</th>
                <th scope="col">Predicted</th>
                <th scope="col">Actual</th>
                <th scope="col">
                  <span className="lv-visually-hidden">Match</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ p, r }) => (
                <tr key={`${p.x}${p.y}`} data-row={`${p.x}${p.y}`}>
                  <td>
                    {p.x}, {p.y}
                  </td>
                  <td className="p21-num">{num.score(r.score)}</td>
                  <td>{predict(r.score)}</td>
                  <td>{p.c}</td>
                  <td>{predict(r.score) === p.c ? '✓' : '✕'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="p22-count" data-value="p7-count">
            Correct: <strong>{rows.filter(({ p, r }) => predict(r.score) === p.c).length} of 4</strong>
          </p>
          <p className="p21-hint">
            The point is what each network can represent, not that a nonlinear activation always gives better
            accuracy.
          </p>
        </div>
      </div>
      <Closing>
        Nonlinear activation functions between layers are what let a network represent boundaries that are not
        straight lines.
      </Closing>
    </div>
  );
}

const ACT_INFO: Record<
  ActName,
  { name: string; formula: string; range: string; use: string; yLo: number; yHi: number; guides: number[] }
> = {
  step: {
    name: 'Step',
    formula: 'step(z) = 1 if z ≥ 0, otherwise 0',
    range: 'Two values only: 0 or 1.',
    use: 'The threshold rule you have used to turn a score into a class. Early perceptrons used it as their activation. It is generally unsuitable for gradient-based training: its derivative is zero almost everywhere and undefined at the threshold.',
    yLo: -0.2,
    yHi: 1.2,
    guides: [0, 1],
  },
  relu: {
    name: 'ReLU',
    formula: 'ReLU(z) = max(0, z)',
    range: '0 and above: 0 for negative z, z itself for positive z.',
    use: 'Commonly used in hidden layers.',
    yLo: -0.5,
    yHi: 4,
    guides: [0],
  },
  sigmoid: {
    name: 'Sigmoid',
    formula: 'sigmoid(z) = 1 / (1 + e^−z)',
    range: 'Between 0 and 1 (never reaching either).',
    use: 'Common in the output layer for binary classification, when a probability-like score is wanted (as in these pages).',
    yLo: -0.2,
    yHi: 1.2,
    guides: [0, 1],
  },
  tanh: {
    name: 'Tanh',
    formula: 'tanh(z) = (e^z − e^−z) / (e^z + e^−z)',
    range: 'Between −1 and 1 (never reaching either).',
    use: 'Used in some hidden layers, where outputs centred on 0 are wanted.',
    yLo: -1.2,
    yHi: 1.2,
    guides: [-1, 1],
  },
};

/** Passage 8: four common activation functions, each computed (step: its definition). */
export function P8() {
  const zs = useMemo(() => Array.from({ length: 161 }, (_, i) => -4 + i * 0.05), []);
  const values = useMemo(
    () =>
      Object.fromEntries(ACTIVATIONS.map((a) => [a, activationValues(a, zs)])) as Record<ActName, number[]>,
    [zs],
  );
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Four activation functions you will meet often. They behave differently and are used in different
        places; a network does not need all of them.
      </p>
      <div className="p23-acts">
        {ACTIVATIONS.map((a) => {
          const i = ACT_INFO[a];
          return (
            <section key={a} className="p22-card p23-act-card" aria-labelledby={`p8-${a}`} data-act={a}>
              <h2 id={`p8-${a}`} className="p22-card-title">
                {i.name}
              </h2>
              <p className="p23-formula">{i.formula}</p>
              <ActGraph
                zs={zs}
                values={values[a]}
                yLo={i.yLo}
                yHi={i.yHi}
                guides={i.guides}
                label={`${i.name} for z from −4 to 4`}
              />
              <p>
                <strong>Output range:</strong> {i.range}
              </p>
              <p>
                <strong>Typical use:</strong> {i.use}
              </p>
            </section>
          );
        })}
      </div>
      <p className="p21-hint" data-value="p8-later">
        Comparing them inside a network, and seeing how each affects learning, comes later in the curriculum,
        once you have seen how a network adjusts its weights.
      </p>
    </div>
  );
}

/* ================================================================== Section 3 */

interface Q {
  id: string;
  topic: string;
  q: string;
  options: { text: string; right: boolean; why: string }[];
}

/** Passage 9: three short questions on one small network, each checked against its computation. */
export function P9() {
  const net = useMemo(() => actNet('sigmoid'), []);
  const [pt, setPt] = useState(3);
  const p = XOR_POINTS[pt];
  const run: NetRun = useMemo(() => runNet(net, [p.x, p.y]), [net, p]);
  const comp = useMemo(() => composeLinear(actNet('linear')), []);
  const shifted = useMemo(() => runNet([{ w: [[10, 10]], b: [-15], act: 'sigmoid' }], [p.x, p.y]).score, [p]);
  const [ans, setAns] = useState<Record<string, number>>({});
  const QS: Q[] = [
    {
      id: 'bias',
      topic: 'Bias',
      q: 'H1 computes sigmoid(10A + 10B − 5). If only its bias changes, from −5 to −15, what happens to H1’s boundary?',
      options: [
        {
          text: 'It shifts: same direction, different position.',
          right: true,
          why: `Right. The weights fix the direction; the bias moves it. At this input H1’s output goes from ${num.score(run.layers[0][0].score)} to ${num.score(shifted)}.`,
        },
        {
          text: 'It turns to a new direction.',
          right: false,
          why: 'The direction comes from the weights (10, 10), which did not change.',
        },
        {
          text: 'It becomes curved.',
          right: false,
          why: 'A bias only adds a constant; it adds no curve. Curves come from activation functions between layers.',
        },
      ],
    },
    {
      id: 'activation',
      topic: 'Activation functions',
      q: 'If the hidden layer had no activation function, what could this network’s boundary be?',
      options: [
        {
          text: 'Any curve, if there are enough layers.',
          right: false,
          why: 'Without activations, any number of linear layers still collapses to one linear function: one straight boundary.',
        },
        {
          text: 'Two separate lines, one per hidden neuron.',
          right: false,
          why: 'The two hidden neurons’ linear outputs add up into one linear function: one line.',
        },

        {
          text: 'Only a single straight line.',
          right: true,
          why: `Right. The layers collapse to one linear function: z = ${num.param(comp.w[0])}·A + ${num.param(comp.w[1])}·B − ${num.param(-comp.b)}.`,
        },
      ],
    },
    {
      id: 'forward',
      topic: 'Forward propagation',
      q: `For A = ${p.x}, B = ${p.y}, in what order is the prediction produced?`,
      options: [
        {
          text: 'The output neuron first, then the hidden neurons.',
          right: false,
          why: 'The output neuron needs H1’s and H2’s outputs as its inputs, so they must compute first.',
        },

        {
          text: 'Inputs → H1 and H2 → output neuron’s score → threshold → prediction.',
          right: true,
          why: `Right. Here: H1 = ${num.score(run.layers[0][0].score)}, H2 = ${num.score(run.layers[0][1].score)} → score ${num.score(run.score)} → prediction ${predict(run.score)} (actual ${p.c}).`,
        },
        {
          text: 'All neurons at the same time, from the inputs.',
          right: false,
          why: 'Only the hidden layer receives the inputs; the output neuron receives the hidden layer’s outputs.',
        },
      ],
    },
  ];
  const done = QS.filter((q) => ans[q.id] !== undefined && q.options[ans[q.id]].right).length;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        One last look, at the small network of the previous passages (sigmoid hidden layer). Pick an input,
        inspect its computation, then answer the three questions.
      </p>
      <div className="p21-emails" role="radiogroup" aria-label="Input" data-own-arrows>
        {XOR_POINTS.map((q, i) => (
          <button
            key={i}
            type="button"
            role="radio"
            aria-checked={pt === i}
            className="p21-email-pick"
            onClick={() => setPt(i)}
            data-control={`p9-input:${q.x}${q.y}`}
          >
            <span className="p21-pick-from">
              A = {q.x}, B = {q.y}
            </span>
          </button>
        ))}
      </div>
      <div className="p21-two">
        <div className="p21-side">
          <LayeredNet
            label={`The network on A = ${p.x}, B = ${p.y}`}
            layers={[
              { name: 'Inputs', ids: ['A', 'B'] },
              { name: 'Hidden · sigmoid', ids: ['H1', 'H2'] },
              { name: 'Output', ids: ['Out'] },
            ]}
            values={{
              A: String(p.x),
              B: String(p.y),
              H1: num.score(run.layers[0][0].score),
              H2: num.score(run.layers[0][1].score),
              Out: `score ${num.score(run.score)}`,
            }}
            height={220}
          />
          <NeuronInspect id="Out" n={run.layers[1][0]} inputs={['H1', 'H2']} />
          <p data-value="p9-result">
            Score {num.score(run.score)} → prediction <strong>{predict(run.score)}</strong> · actual{' '}
            <strong>{p.c}</strong>
          </p>
        </div>
        <div className="p21-side">
          {QS.map((q) => (
            <fieldset key={q.id} className="p23-q" data-question={q.id}>
              <legend>
                <strong>{q.topic}.</strong> {q.q}
              </legend>
              {q.options.map((o, i) => (
                <button
                  key={i}
                  type="button"
                  className="lv-btn p23-opt"
                  aria-pressed={ans[q.id] === i}
                  onClick={() => setAns((s) => ({ ...s, [q.id]: i }))}
                  data-control={`p9-${q.id}:${i}`}
                >
                  {o.text}
                </button>
              ))}
              {ans[q.id] !== undefined && (
                <p
                  className={q.options[ans[q.id]].right ? 'p23-right' : 'p23-wrong'}
                  aria-live="polite"
                  data-value={`p9-${q.id}-feedback`}
                >
                  {q.options[ans[q.id]].right ? '✓ ' : '✕ '}
                  {q.options[ans[q.id]].why}
                </p>
              )}
            </fieldset>
          ))}
          <p className="p22-count" data-value="p9-score">
            Answered correctly: <strong>{done} of 3</strong>
          </p>
        </div>
      </div>
      {done === 3 && (
        <Closing>
          Bias shifts a neuron’s boundary; nonlinear activations let layers build boundaries that are not
          straight; and forward propagation carries the inputs through every layer to the score and the
          prediction.
        </Closing>
      )}
    </div>
  );
}
