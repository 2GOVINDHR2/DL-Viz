/**
 * Page 2.1, Component 2 · Understanding a single neuron (Passages 5–11). Every number is the engine's
 * (`neuronTrace`): inputs from the email, weights and bias from the neuron, contributions, the weighted sum, the
 * sigmoid score; the classification follows the configured threshold.
 */
import { useMemo, useRef, useState } from 'react';
import { ValueSlider } from '../components/ui';
import { classify, neuronTrace } from './compute';
import { EMAILS, FEATURES, MAIN, NEURON, PARAM_RANGE, THRESHOLD, byId, type Label } from './data';
import {
  FeatureTile,
  LabelText,
  Line,
  NeuronFigure,
  PredictionPair,
  ScoreScale,
  num,
  type NeuronStage,
} from './viz';

/** Passage 5: four inputs, one neuron, one output; the neuron explains its role on hover, focus or tap. */
export function P05() {
  const [open, setOpen] = useState(false);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Here is the artificial neuron with our email problem: the four characteristics come in on the left,
        one result comes out on the right.
      </p>
      <div className="p21-two p21-two-wide" onMouseLeave={() => setOpen(false)}>
        <div onMouseOver={(e) => (e.target as Element).closest('[data-neuron]') && setOpen(true)}>
          <NeuronFigure onNeuron={() => setOpen((o) => !o)} neuronActive={open} />
        </div>
        <div className="p21-side">
          <p className="p21-note" aria-live="polite" data-value="p5-role">
            {open ? (
              <>
                <strong>The neuron’s role.</strong> It receives the four inputs, gives each one its own
                importance, adds them up, and turns the total into one score: a number between 0 and 1.
              </>
            ) : (
              'Point at, tap or select the neuron (N) to see what it does.'
            )}
          </p>
          <p className="p21-hint">
            You met these mechanics in <em>Inside a Neuron</em>. Here they work on emails.
          </p>
        </div>
      </div>
    </div>
  );
}

/** Passage 6: the email's characteristics become numbers, and travel to the neuron. */
export function P06() {
  const [sel, setSel] = useState<number | null>(null);
  const [flowKey, setFlowKey] = useState(0);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        A neuron works with numbers. Each characteristic becomes one input: <strong>1</strong> if the email
        shows it, <strong>0</strong> if it does not. These are the email’s inputs, not something the neuron
        learned.
      </p>
      <div className="p21-two p21-two-wide">
        <table className="p21-table" data-value="p6-table">
          <caption>The highlighted email as inputs</caption>
          <thead>
            <tr>
              <th scope="col">Characteristic</th>
              <th scope="col">Input</th>
            </tr>
          </thead>
          <tbody>
            {FEATURES.map((f, i) => (
              <tr key={f.id} aria-selected={sel === i} className={sel === i ? 'p21-row-on' : ''}>
                <th scope="row">
                  <button
                    type="button"
                    className="p21-rowbtn"
                    onClick={() => setSel(sel === i ? null : i)}
                    data-control={`p6-input:${f.id}`}
                  >
                    <span className="p21-glyph" aria-hidden="true">
                      {f.glyph}
                    </span>{' '}
                    {f.name}
                  </button>
                </th>
                <td className="p21-num" data-value={`p6-x-${f.id}`}>
                  {num.input(MAIN.x[i])}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div>
          <NeuronFigure
            key={flowKey}
            x={MAIN.x}
            selectedInput={sel}
            onInput={(i) => setSel(sel === i ? null : i)}
            flow={flowKey > 0}
          />
          <p className="p21-note" aria-live="polite" data-value="p6-note">
            {sel !== null
              ? `${FEATURES[sel].name} = ${num.input(MAIN.x[sel])}: ${MAIN.x[sel] ? FEATURES[sel].present : FEATURES[sel].absent}.`
              : 'Select an input to see which characteristic it stands for.'}
          </p>
          <button
            type="button"
            className="lv-btn lv-btn-primary"
            onClick={() => setFlowKey((k) => k + 1)}
            data-control="p6-send"
          >
            {flowKey ? 'Send the inputs again' : 'Send the inputs to the neuron'}
          </button>
        </div>
      </div>
    </div>
  );
}

const STAGES = ['Inputs', 'Weighted contributions', 'Combine and add the bias', 'Activation', 'Output score'];

/** Passage 7: the neuron's computation on the email, one stage at a time, every value from the engine. */
export function P07() {
  const t = useMemo(() => neuronTrace(MAIN.x, NEURON.w, NEURON.b), []);
  const [stage, setStage] = useState<NeuronStage>(1);
  const [sel, setSel] = useState<number | null>(null);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The neuron has one <strong>weight</strong> per input (how much that input counts) and one{' '}
        <strong>bias</strong>. Step through its computation on our email.
      </p>
      <ol className="p21-steps" aria-label="Stages of the computation" data-own-arrows>
        {STAGES.map((s, i) => (
          <li key={s}>
            <button
              type="button"
              aria-current={stage === i + 1 ? 'step' : undefined}
              className={`p21-step${stage === i + 1 ? ' p21-step-on' : ''}${stage > i + 1 ? ' p21-step-done' : ''}`}
              onClick={() => setStage((i + 1) as NeuronStage)}
              data-control={`p7-stage:${i + 1}`}
            >
              {i + 1} · {s}
            </button>
          </li>
        ))}
      </ol>
      <div className="p21-two p21-two-wide">
        <NeuronFigure
          x={t.x}
          contributions={t.contributions}
          score={t.score}
          stage={stage}
          selectedInput={sel}
          onInput={(i) => setSel(sel === i ? null : i)}
        />
        <div className="p21-calc" aria-live="polite" data-value="p7-calc" data-stage={stage}>
          {stage >= 1 && (
            <Line value="p7-inputs">
              Inputs: ({t.x.map(num.input).join(', ')}) for {FEATURES.map((f) => f.glyph).join(', ')}
            </Line>
          )}
          {stage >= 2 && (
            <div className="p21-contribs">
              {FEATURES.map((f, i) => (
                <button
                  key={f.id}
                  type="button"
                  className={`p21-contrib${sel === i ? ' p21-contrib-on' : ''}`}
                  onClick={() => setSel(sel === i ? null : i)}
                  aria-pressed={sel === i}
                  data-value={`p7-contrib-${f.id}`}
                >
                  {f.glyph}: input {num.input(t.x[i])} × weight {num.param(t.w[i])} ={' '}
                  {num.sum(t.contributions[i])}
                </button>
              ))}
            </div>
          )}
          {stage >= 3 && (
            <Line value="p7-z">
              Combine: {t.contributions.map(num.sum).join(' + ')} = {num.sum(t.sum)}; add the bias{' '}
              {num.param(t.b)}: z = <strong>{num.sum(t.z)}</strong>
            </Line>
          )}
          {stage >= 4 && (
            <Line value="p7-activation">
              Activation (sigmoid): score = 1 / (1 + e<sup>−z</sup>) = 1 / (1 + e<sup>−{num.sum(t.z)}</sup>) ={' '}
              <strong>{num.score(t.score)}</strong>
            </Line>
          )}
          {stage >= 5 && (
            <Line value="p7-score">
              Output: the neuron’s score for this email is <strong>{num.score(t.score)}</strong>, a number
              between 0 and 1.
            </Line>
          )}
          <div className="lv-row" style={{ marginTop: 'var(--lv-s3)' }}>
            <button
              type="button"
              className="lv-btn"
              disabled={stage === 1}
              onClick={() => setStage((s) => (s - 1) as NeuronStage)}
              data-control="p7-back"
            >
              ← Back
            </button>
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              disabled={stage === 5}
              onClick={() => setStage((s) => (s + 1) as NeuronStage)}
              data-control="p7-step"
            >
              Next stage →
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

/**
 * Passage 8: the score against a threshold; the predicted label next to the actual one. One value, `th`, is the
 * threshold for everything on this passage: the sentence, the scale's line and label, the above/below text and the
 * prediction. It starts at the page's configured threshold and can be put back there.
 */
export function P08() {
  const t = useMemo(() => neuronTrace(MAIN.x, NEURON.w, NEURON.b), []);
  const [th, setTh] = useState(THRESHOLD);
  const predicted = classify(t.score, th);
  const above = t.score >= th;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The neuron gives a <strong>score</strong>, not a decision. A <strong>threshold</strong> turns the
        score into a classification: at or above it, suspicious; below it, legitimate. Move the threshold and
        watch what changes, and what does not.
      </p>
      <div className="p21-two p21-two-wide">
        <div className="p21-panel">
          <ScoreScale score={t.score} threshold={th} />
          <div className="lv-sliders-lg p21-slider-one" data-no-swipe>
            <ValueSlider
              label="Decision threshold"
              value={th}
              min={0.05}
              max={0.95}
              step={0.05}
              onChange={setTh}
              control="p8-threshold"
              digits={2}
            />
          </div>
          <button
            type="button"
            className="lv-btn"
            onClick={() => setTh(THRESHOLD)}
            disabled={th === THRESHOLD}
            data-control="p8-reset"
          >
            Back to the page’s threshold ({num.threshold(THRESHOLD)})
          </button>
        </div>
        <div className="p21-side">
          <p className="p21-note" aria-live="polite" data-value="p8-explain">
            The threshold is now <strong data-value="p8-threshold-text">{num.threshold(th)}</strong>. The
            neuron’s score for this email is <strong>{num.score(t.score)}</strong>, which is{' '}
            <strong>{above ? 'at or above' : 'below'}</strong> the threshold, so the predicted classification
            is <LabelText label={predicted} />.
          </p>
          <PredictionPair predicted={predicted} actual={MAIN.actual} />
          <p className="p21-hint">
            The score is a measure of how strongly the neuron leans towards “suspicious”; it is not a
            calibrated probability. The actual classification is fixed: it belongs to the email, not to the
            neuron, so the threshold never changes it.
          </p>
        </div>
      </div>
    </div>
  );
}

/**
 * Sliders for the neuron's weights and bias, shared by Passages 9 and 11: one compact row each (name, track, exact
 * value), so all five fit beside the diagram on a desktop window.
 */
function ParamSliders({
  w,
  b,
  setW,
  setB,
  prefix,
}: {
  w: number[];
  b: number;
  setW: (w: number[]) => void;
  setB: (b: number) => void;
  prefix: string;
}) {
  return (
    <div className="lv-sliders-lg lv-sliders-fill p21-sliders" data-no-swipe>
      <p className="p21-sliders-head">Weights</p>
      {FEATURES.map((f, i) => (
        <ValueSlider
          key={f.id}
          label={
            <>
              <span className="lv-visually-hidden">Weight · </span>
              {f.name}
            </>
          }
          role="weight"
          value={w[i]}
          min={PARAM_RANGE.min}
          max={PARAM_RANGE.max}
          step={PARAM_RANGE.step}
          onChange={(v) => setW(w.map((q, k) => (k === i ? v : q)))}
          control={`${prefix}:w${i}`}
        />
      ))}
      <p className="p21-sliders-head">Bias</p>
      <ValueSlider
        label="Bias"
        role="bias"
        value={b}
        min={PARAM_RANGE.min}
        max={PARAM_RANGE.max}
        step={PARAM_RANGE.step}
        onChange={setB}
        control={`${prefix}:b`}
      />
    </div>
  );
}

/** Passage 9: change the weights and bias by hand; everything is recomputed at once. */
export function P09() {
  const [w, setW] = useState<number[]>([...NEURON.w]);
  const [b, setB] = useState(NEURON.b);
  const t = useMemo(() => neuronTrace(MAIN.x, w, b), [w, b]);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Change the neuron’s weights and bias and watch the score and the classification follow. The email
        stays the same. This is you adjusting the neuron by hand: the neuron is not learning.
      </p>
      <div className="p21-exp">
        <div className="p21-exp-fig">
          <NeuronFigure x={t.x} contributions={t.contributions} score={t.score} stage={5} />
        </div>
        <div className="p21-exp-result">
          <p className="p21-line" data-value="p9-z">
            z = {t.contributions.map(num.sum).join(' + ')} + ({num.param(t.b)}) = {num.sum(t.z)} → score{' '}
            {num.score(t.score)}
          </p>
          <ScoreScale score={t.score} threshold={THRESHOLD} />
          <PredictionPair predicted={classify(t.score)} actual={MAIN.actual} />
        </div>
        <div className="p21-exp-controls">
          <ParamSliders w={w} b={b} setW={setW} setB={setB} prefix="p9" />
          <button
            type="button"
            className="lv-btn"
            onClick={() => {
              setW([...NEURON.w]);
              setB(NEURON.b);
            }}
            data-control="p9-reset"
          >
            Reset to the neuron’s setting
          </button>
        </div>
      </div>
    </div>
  );
}

/** Passage 10: one fixed neuron on every email. */
export function P10() {
  const [id, setId] = useState(MAIN.id);
  const e = byId(id);
  const t = useMemo(() => neuronTrace(e.x, NEURON.w, NEURON.b), [e]);
  const right = EMAILS.filter(
    (m) => classify(neuronTrace(m.x, NEURON.w, NEURON.b).score) === m.actual,
  ).length;
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The same neuron, with the same weights ({NEURON.w.map(num.param).join(', ')}) and bias (
        {num.param(NEURON.b)}), on other emails. Choose an email.
      </p>
      <div className="p21-emails" role="radiogroup" aria-label="Emails" data-own-arrows>
        {EMAILS.map((m) => (
          <button
            key={m.id}
            type="button"
            role="radio"
            aria-checked={m.id === id}
            className="p21-email-pick"
            onClick={() => setId(m.id)}
            data-control={`p10-email:${m.id}`}
          >
            <span className="p21-pick-from">{m.from}</span>
            <span className="p21-pick-subject">{m.subject}</span>
          </button>
        ))}
      </div>
      <div className="p21-two p21-two-wide">
        <div>
          <div className="p21-tiles" data-value="p10-inputs">
            {FEATURES.map((f, i) => (
              <FeatureTile key={f.id} i={i} value={e.x[i]} compact state={e.x[i] ? 'on' : 'off'} />
            ))}
          </div>
          <p className="p21-line" data-value="p10-z">
            z = {t.contributions.map(num.sum).join(' + ')} + ({num.param(t.b)}) = {num.sum(t.z)} → score{' '}
            {num.score(t.score)}
          </p>
          <ScoreScale score={t.score} threshold={THRESHOLD} />
        </div>
        <div>
          <PredictionPair predicted={classify(t.score)} actual={e.actual} />
          <p className="p21-hint">{e.why}</p>
          <p className="p21-note" data-value="p10-summary">
            With this one setting, the neuron is right on {right} of {EMAILS.length} emails.
          </p>
        </div>
      </div>
    </div>
  );
}

/** How many emails the page's neuron gets right: the starting point of Passage 11's challenge. */
const START_RIGHT = EMAILS.filter(
  (e) => classify(neuronTrace(e.x, NEURON.w, NEURON.b).score) === e.actual,
).length;
const START_EMAIL = 'bank-pin';

/**
 * Passage 11: the challenge, to get all eight emails right with one neuron. The page names what each change fixes and
 * breaks. "Restore" puts the whole experiment back as it started (parameters, selected email, counts, explanation).
 */
export function P11() {
  const [w, setW] = useState<number[]>([...NEURON.w]);
  const [b, setB] = useState(NEURON.b);
  const [sel, setSel] = useState<string>(START_EMAIL);
  const [why, setWhy] = useState(false);
  const rows = useMemo(
    () =>
      EMAILS.map((e) => {
        const t = neuronTrace(e.x, w, b);
        const predicted: Label = classify(t.score);
        return { e, t, predicted, ok: predicted === e.actual };
      }),
    [w, b],
  );
  const right = rows.filter((r) => r.ok).length;
  // What the last change did: compared with the rows just before it.
  const before = useRef(rows);
  const [note, setNote] = useState<string | null>(null);
  const [best, setBest] = useState(START_RIGHT);
  const restore = () => {
    setW([...NEURON.w]);
    setB(NEURON.b);
    setSel(START_EMAIL);
    setWhy(false);
    setNote(null);
    setBest(START_RIGHT);
  };
  const changed = b !== NEURON.b || w.some((v, i) => v !== NEURON.w[i]) || sel !== START_EMAIL || why;
  const change = (nw: number[], nb: number) => {
    const prev = before.current;
    const next = EMAILS.map((e) => classify(neuronTrace(e.x, nw, nb).score) === e.actual);
    const fixed = prev.filter((r, i) => !r.ok && next[i]).map((r) => r.e.from);
    const broke = prev.filter((r, i) => r.ok && !next[i]).map((r) => r.e.from);
    setNote(
      fixed.length && broke.length
        ? `Fixing ${fixed.join(', ')} made ${broke.join(', ')} incorrect.`
        : fixed.length
          ? `Now correct: ${fixed.join(', ')}.`
          : broke.length
            ? `Now incorrect: ${broke.join(', ')}.`
            : null,
    );
    setBest((m) => Math.max(m, next.filter(Boolean).length));
    setW(nw);
    setB(nb);
  };
  before.current = rows;
  const s = rows.find((r) => r.e.id === sel)!;
  const pair = ['bank-pin', 'supplier', 'newsletter', 'meeting'].map(byId);
  return (
    <div className="p21-body">
      <section className="p21-challenge" aria-labelledby="p11-challenge" data-value="p11-challenge">
        <div>
          <h2 id="p11-challenge" className="p21-challenge-title">
            Challenge: can any setting get all eight right?
          </h2>
          <p>
            Find <strong>one</strong> set of four weights and one bias with which this neuron classifies{' '}
            <strong>all eight emails</strong> correctly. Select an email in the table to inspect it.
          </p>
        </div>
        <div className="p21-challenge-status">
          <p className="p21-challenge-count" aria-live="polite" data-value="p11-score">
            Correct now: <strong>{right} of 8</strong>
            <br />
            <span className="p21-challenge-best">best so far: {best} of 8</span>
          </p>
          <ol className="p21-challenge-dots" aria-hidden="true">
            {rows.map((r) => (
              <li key={r.e.id} className={r.ok ? 'p21-dot-ok' : 'p21-dot-bad'}>
                {r.ok ? '✓' : '✕'}
              </li>
            ))}
          </ol>
        </div>
      </section>
      <div className="p21-two p21-two-wide">
        <div>
          <div className="p21-scroll" tabIndex={0} role="region" aria-label="The eight emails">
            <table className="p21-table p21-table-emails" data-value="p11-table">
              <thead>
                <tr>
                  <th scope="col">Email</th>
                  <th scope="col">
                    <abbr title="Inputs: links, wording, sender, formatting">L W S F</abbr>
                  </th>
                  <th scope="col">Score</th>
                  <th scope="col">Predicted</th>
                  <th scope="col">Actual</th>
                  <th scope="col">
                    <span className="lv-visually-hidden">Correct?</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr
                    key={r.e.id}
                    className={`${r.ok ? '' : 'p21-row-wrong'}${sel === r.e.id ? ' p21-row-on' : ''}`}
                    data-email-row={r.e.id}
                    data-correct={r.ok}
                  >
                    <th scope="row">
                      <button
                        type="button"
                        className="p21-rowbtn"
                        onClick={() => setSel(r.e.id)}
                        aria-pressed={sel === r.e.id}
                      >
                        {r.e.from}
                      </button>
                    </th>
                    <td className="p21-mono">{r.e.x.join(' ')}</td>
                    <td className="p21-num">{num.score(r.t.score)}</td>
                    <td>
                      <LabelText label={r.predicted} />
                    </td>
                    <td>
                      <LabelText label={r.e.actual} />
                    </td>
                    <td aria-label={r.ok ? 'correct' : 'incorrect'}>{r.ok ? '✓' : '✕'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {note && (
            <p className="p21-change" aria-live="polite" data-value="p11-change">
              {note}
            </p>
          )}
        </div>
        <div>
          <ParamSliders w={w} b={b} setW={(nw) => change(nw, b)} setB={(nb) => change(w, nb)} prefix="p11" />
          <div className="p21-inspect" data-value="p11-inspect">
            <p>
              <strong>{s.e.from}</strong>: inputs ({s.e.x.join(', ')}). z ={' '}
              {s.t.contributions.map(num.sum).join(' + ')} + ({num.param(s.t.b)}) = {num.sum(s.t.z)}, score{' '}
              {num.score(s.t.score)}.
            </p>
            <PredictionPair predicted={s.predicted} actual={s.e.actual} />
          </div>
          <div className="lv-row">
            <button type="button" className="lv-btn" onClick={() => setWhy(true)} data-control="p11-why">
              I’ve tried: show me the answer
            </button>
            <button
              type="button"
              className="lv-btn"
              onClick={restore}
              disabled={!changed}
              data-control="p11-restore"
            >
              ↺ Restore the original single-neuron experiment
            </button>
          </div>
        </div>
      </div>
      {why && (
        <div className="p21-reveal" aria-live="polite" data-value="p11-why-text">
          <p>
            <strong>No: not with one neuron.</strong> Look at four of the emails:
          </p>
          <ul>
            {pair.map((e) => (
              <li key={e.id}>
                {e.from}: wording {e.x[1]}, formatting {e.x[3]} (the other two 0) → actually{' '}
                <LabelText label={e.actual} />
              </li>
            ))}
          </ul>
          <p>
            Unusual wording alone is suspicious, and unusual formatting alone is suspicious, but the two
            together are legitimate. A neuron adds up its evidence: if each sign alone pushes the score high
            enough, both signs together push it even higher. Whatever the weights and bias, at least one of
            these four ends up on the wrong side. The best any single neuron can do with these eight emails is
            7 of 8 (checked mathematically).
          </p>
          <p className="p21-takeaway">
            <strong>Takeaway.</strong> One neuron can solve some decision problems, but not every one. What if
            several neurons worked together?
          </p>
        </div>
      )}
    </div>
  );
}
