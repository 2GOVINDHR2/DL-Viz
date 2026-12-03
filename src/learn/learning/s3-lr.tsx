/**
 * Stage 3, Section 2 — Understanding learning rates (ADR-133).
 *
 * 3. How does learning rate affect parameter updates? (ADR-135) A guided experiment: one learning-rate scenario at a
 *    time (rates chosen from engine sweeps), trained live by the engine's own loop for 200 iterations and drawn on one
 *    loss-per-iteration chart as it trains; earlier runs stay, faded, for comparison. One short reading under the
 *    chart, computed from the run's own losses and update sizes. Every value is the engine's (`s3-runs.ts`).
 * 4. Exploring the learning-rate landscape. Gradient descent on an ILLUSTRATIVE one-dimensional loss landscape
 *    (`s3-landscape.ts`: a formula, not the network): the learner picks η and a starting position, and runs, pauses,
 *    steps and resets the updates, watching w move along the fixed curve L(w).
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  DATA,
  ITERS,
  NET,
  P3_RATES,
  behaviour,
  lossHistory,
  reachedAt,
  trainRun,
  updateSizes,
  type P3Id,
} from './s3-runs';
import {
  CRITICAL,
  GLOBAL_MIN,
  LOCAL_MIN,
  LR_RANGE,
  MAX_STEPS,
  PRESETS,
  STARTS,
  W_RANGE,
  descend,
  describe,
  loss,
  type Update,
} from './s3-landscape';
import { fx } from './s3common';
import { LossChart, LrSlider } from './s3-ui';
import { Tex } from './s3viz';
import { Trainer } from './train';

/* ================================================================== slide 3 */

const P3_COLOR: Record<P3Id, string> = {
  small: 'var(--lv-input)',
  suitable: 'var(--lv-weight)',
  large: 'var(--lv-incorrect)',
};
const P3_DASH: Record<P3Id, string | undefined> = { small: '7 4', suitable: undefined, large: '2 3' };
/** Iterations trained per animation frame while a run is drawn. */
const P3_PER_FRAME = 2;

/** The three runs (engine, computed once): the readings and the chart's fixed axes come from them. */
let p3Cache: ReturnType<typeof computeP3> | null = null;
function computeP3() {
  return P3_RATES.map((r) => {
    const t = trainRun(r.lr, ITERS);
    const L = lossHistory(t);
    const sizes = updateSizes(t);
    // How often the loss changed direction between consecutive iterations (rise after fall, or fall after rise).
    const d = L.slice(1).map((v, i) => v - L[i]);
    const flips = d.filter((v, i) => i > 0 && Math.sign(v) !== Math.sign(d[i - 1])).length;
    return { ...r, L, b: behaviour(t), first: sizes[0], flips, peakAt: L.indexOf(Math.max(...L)) };
  });
}
export const p3Runs = () => (p3Cache ??= computeP3());

/**
 * What one run shows, read from its own losses and update sizes (never from its label): the update size the rate
 * produced, and what the recalculated loss did. A steady run is "slow" only if another steady run got lower.
 */
export function p3Reading(id: P3Id) {
  const runs = p3Runs();
  const r = runs.find((x) => x.id === id)!;
  const steady = runs.filter((x) => x.b.rises === 0);
  const best = steady.reduce<(typeof runs)[number] | null>((a, x) => (!a || x.b.end < a.b.end ? x : a), null);
  const smallest = runs.reduce((a, x) => (x.first < a.first ? x : a));
  const size =
    r.id === smallest.id
      ? `Each update moved the parameters only a little (the first by ‖Δθ‖ = ${fx(r.first, 4)})`
      : `Each update was about ${Math.round(r.first / smallest.first)}× larger than at η = ${smallest.lr} (the first ‖Δθ‖ = ${fx(r.first, 4)})`;
  if (r.b.rises === 0 && best && r.id !== best.id)
    return {
      kind: 'slow' as const,
      text: `${size}, so each recalculated loss was only slightly lower. The loss fell at every iteration, but after ${ITERS} it is still ${fx(r.b.end)}; at η = ${best.lr} it was that low after ${reachedAt(best.L, r.b.end)} iterations.`,
    };
  if (r.b.rises === 0)
    return {
      kind: 'effective' as const,
      text: `${size}, still in the gradient’s direction, so every recalculated loss was clearly lower: ${fx(r.b.start)} → ${fx(r.b.end)} after ${ITERS} iterations, without a single rise.`,
    };
  const alternating = r.flips >= ITERS * 0.75;
  if (r.b.end > r.b.start)
    return {
      kind: 'overshoot' as const,
      text: `${size}: too far. The updates carry the parameters past the values that lower the loss, so the recalculated loss climbed to ${fx(r.b.max, 1)} by iteration ${r.peakAt}, then ${alternating ? 'rose and fell on alternating iterations' : `rose on ${r.b.rises} of ${ITERS} iterations`}. After ${ITERS} it is ${fx(r.b.end)}, higher than where it started (${fx(r.b.start)}).`,
    };
  return {
    kind: 'fluctuating' as const,
    text: `${size}. The loss fell overall (${fx(r.b.start)} → ${fx(r.b.end)}) but rose on ${r.b.rises} iterations: some updates overshot.`,
  };
}

export function S3Rates() {
  const runs = p3Runs();
  const [scn, setScn] = useState<P3Id>('small');
  /** Finished runs, trained on this page (their losses, iteration 0 … ITERS). */
  const [done, setDone] = useState<Partial<Record<P3Id, number[]>>>({});
  /** The run being trained now, if any. */
  const [live, setLive] = useState<{ id: P3Id; L: number[] } | null>(null);
  const raf = useRef(0);
  useEffect(() => () => cancelAnimationFrame(raf.current), []);
  const r = runs.find((x) => x.id === scn)!;
  const all = runs.flatMap((x) => x.L);
  const choose = (id: P3Id) => {
    cancelAnimationFrame(raf.current);
    setLive(null);
    setScn(id);
  };
  const train = () => {
    cancelAnimationFrame(raf.current);
    const id = scn;
    // The engine's own training loop, the same start for every rate (s3-runs: NET, DATA).
    const t = new Trainer(NET, DATA, r.lr);
    const L: number[] = [];
    const advance = (k: number) => {
      for (let i = 0; i < k && t.history.length < ITERS; i++) {
        const it = t.step();
        if (!it) break;
        L.push(it.loss);
      }
      const finished = t.history.length >= ITERS;
      if (finished) L.push(t.history[t.history.length - 1].lossAfter);
      return finished;
    };
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      advance(ITERS);
      setLive(null);
      setDone((d) => ({ ...d, [id]: [...L] }));
      return;
    }
    setDone((d) => ({ ...d, [id]: undefined }));
    const tick = () => {
      if (advance(P3_PER_FRAME)) {
        setLive(null);
        setDone((d) => ({ ...d, [id]: [...L] }));
      } else {
        setLive({ id, L: [...L] });
        raf.current = requestAnimationFrame(tick);
      }
    };
    raf.current = requestAnimationFrame(tick);
  };
  const running = live?.id === scn;
  const cur = running ? live.L : done[scn];
  const finished = !running && !!done[scn];
  const read = p3Reading(scn);
  const series = runs
    .filter((x) => x.id !== scn && done[x.id])
    .map((x) => ({ x, values: done[x.id]! }))
    .concat(cur && cur.length ? [{ x: r, values: cur }] : [])
    .map(({ x, values }) => ({
      key: x.id,
      label: `${x.name} η = ${x.lr}`,
      values,
      color: P3_COLOR[x.id],
      dash: P3_DASH[x.id],
    }));
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Train the same network — the same starting weights and biases, the same three houses — at one learning
        rate at a time, and watch the loss recalculated after every update.
      </p>
      <ol className="s3-causal" data-value="s33-causal" aria-label="How the learning rate affects the loss">
        <li>Learning rate η</li>
        <li>size of each update</li>
        <li>weights and biases change</li>
        <li>predictions change</li>
        <li>loss is recalculated</li>
      </ol>
      <p className="p21-hint">
        The gradient sets each update’s direction; η only scales how far the parameters move. The graph plots
        that recalculated loss against the iteration — not against η.
      </p>
      <div className="lv-row s3-choices" role="group" aria-label="Learning-rate scenario">
        {runs.map((x, i) => (
          <button
            key={x.id}
            type="button"
            className="lv-btn p22-btn-sm"
            aria-pressed={scn === x.id}
            onClick={() => choose(x.id)}
            data-control={`s33-scn:${x.id}`}
          >
            <span className="s3-run-dot" style={{ background: P3_COLOR[x.id] }} /> {i + 1} · {x.name} η ={' '}
            {x.lr}
          </button>
        ))}
        <span className="s3-sep" aria-hidden="true" />
        <button
          type="button"
          className="lv-btn lv-btn-primary p22-btn-sm"
          disabled={running}
          onClick={train}
          data-control="s33-run"
        >
          {done[scn] ? '↻ Train again' : `▶ Train ${ITERS} iterations`}
        </button>
        <span className="s3-chip-line" data-value="s33-status" aria-live="polite">
          {running
            ? `Iteration ${live.L.length - 1} of ${ITERS} · L = ${fx(live.L[live.L.length - 1])}`
            : finished
              ? `${ITERS} iterations at η = ${r.lr}`
              : `Not trained yet at η = ${r.lr}`}
        </span>
      </div>
      <div
        className="s3-p3"
        data-value="s33-exp"
        data-run={scn}
        data-state={running ? 'running' : finished ? 'done' : 'idle'}
      >
        <LossChart
          name="s33-chart"
          title={`Loss after each update, η = ${r.lr}${series.length > 1 ? ' (earlier runs faded, for comparison)' : ''}`}
          emphasis={scn}
          series={series}
          iters={ITERS}
          range={[Math.min(...all), Math.max(...all)]}
          start={runs[0].L[0]}
        />
        <p
          className="s3-p3-read"
          data-value="s33-read"
          data-kind={finished ? read.kind : undefined}
          style={{ borderLeftColor: P3_COLOR[scn] }}
        >
          {finished
            ? read.text
            : running
              ? 'Each point is the loss recalculated after one update of all fifteen weights and biases.'
              : `Train the network to see what η = ${r.lr} does to the loss.`}
        </p>
      </div>
    </div>
  );
}

/* ================================================================== slide 4 */

/** The landscape drawn as a curve, with the trajectory so far. */
function Landscape({
  us,
  k,
  inspect,
  start,
}: {
  us: Update[];
  k: number;
  inspect: number | null;
  start: number;
}) {
  const W = 900;
  const H = 400;
  const m = { l: 64, r: 20, t: 18, b: 50 };
  const [a, b] = W_RANGE;
  const pts = useMemo(
    () => Array.from({ length: 241 }, (_, i) => a + ((b - a) * i) / 240).map((w) => ({ w, L: loss(w) })),
    [a, b],
  );
  const Lmax = Math.ceil(Math.max(...pts.map((p) => p.L)));
  const x = (w: number) => m.l + ((w - a) / (b - a)) * (W - m.l - m.r);
  const y = (L: number) => H - m.b - (L / Lmax) * (H - m.t - m.b);
  const shown = us.slice(0, k);
  const hi = inspect ?? k - 1;
  const cur = k ? us[k - 1].wNew : start;
  const xt = [-2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5];
  const yt = Array.from({ length: Lmax + 1 }, (_, i) => i);
  const last = hi >= 0 ? us[hi] : null;
  return (
    <figure className="s3-plot s3-land" data-value="s34-land">
      <figcaption className="s3-plot-title">
        Loss landscape L(w) <span className="s3-badge">Illustrative mathematical landscape</span>
      </figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Loss L against the weight w. Start at w = ${fx(start, 2)}; ${k} updates shown; now at w = ${fx(cur, 4)} with L = ${fx(loss(cur), 4)}. The global minimum is at w = ${fx(GLOBAL_MIN.w, 3)}, a local minimum at w = ${fx(LOCAL_MIN.w, 3)}.`}
      >
        <defs>
          <marker
            id="s34-arrow"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="4"
            markerHeight="4"
            orient="auto"
          >
            <path d="M0 0 L10 5 L0 10 z" className="s3-land-head" />
          </marker>
          <marker
            id="s34-arrow-dw"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="4"
            markerHeight="4"
            orient="auto"
          >
            <path d="M0 0 L10 5 L0 10 z" className="s3-land-dw-head" />
          </marker>
        </defs>
        {yt.map((t) => (
          <g key={t}>
            <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} className="lv-svg-grid" />
            <text x={m.l - 8} y={y(t) + 4} textAnchor="end" className="lv-svg-muted">
              {t}
            </text>
          </g>
        ))}
        {xt.map((t) => (
          <text key={t} x={x(t)} y={H - m.b + 18} textAnchor="middle" className="lv-svg-muted">
            {String(t).replace('-', '−')}
          </text>
        ))}
        <text x={(m.l + W - m.r) / 2} y={H - 8} textAnchor="middle" className="lv-svg-muted">
          weight w
        </text>
        <text
          transform={`translate(18 ${(H - m.b + m.t) / 2}) rotate(-90)`}
          textAnchor="middle"
          className="lv-svg-muted"
        >
          loss L(w)
        </text>
        <path
          d={pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.w)},${y(p.L)}`).join(' ')}
          fill="none"
          className="s3-curve"
        />
        {CRITICAL.filter((c) => c.kind === 'min').map((c) => (
          <g key={c.w} data-min={c === GLOBAL_MIN ? 'global' : 'local'}>
            <line x1={x(c.w)} x2={x(c.w)} y1={y(c.L)} y2={y(0)} className="s3-land-min" />
            <text x={x(c.w) + 6} y={y(0) - 6} className="s3-land-label">
              {c === GLOBAL_MIN ? 'global minimum' : 'local minimum'}
            </text>
          </g>
        ))}
        {shown.map((u, i) => (
          <line
            key={u.k}
            x1={x(u.w)}
            y1={y(u.L)}
            x2={x(u.wNew)}
            y2={y(u.LNew)}
            className="s3-land-step"
            data-on={i === hi || undefined}
            markerEnd={
              Math.hypot(x(u.wNew) - x(u.w), y(u.LNew) - y(u.L)) > 10 ? 'url(#s34-arrow)' : undefined
            }
          />
        ))}
        {shown.map((u, i) => (
          <circle key={u.k} cx={x(u.wNew)} cy={y(u.LNew)} r={i === hi ? 6 : 3.5} className="s3-land-dot" />
        ))}
        <circle cx={x(start)} cy={y(loss(start))} r={7} className="s3-dot-orig" />
        <circle
          cx={x(cur)}
          cy={y(loss(cur))}
          r={8}
          className="s3-land-cur"
          data-value="s34-cur"
          data-w={cur}
        />
        {last && (
          <g data-value="s34-dw">
            {Math.abs(x(last.wNew) - x(last.w)) > 6 && (
              <line
                x1={x(last.w)}
                x2={x(last.wNew)}
                y1={m.t + 22}
                y2={m.t + 22}
                className="s3-land-dw"
                markerEnd="url(#s34-arrow-dw)"
              />
            )}
            <text
              x={(x(last.w) + x(last.wNew)) / 2}
              y={m.t + 12}
              textAnchor="middle"
              className="s3-land-label"
            >
              update {last.k}: Δw {last.dw >= 0 ? '+' : '−'}
              {fx(Math.abs(last.dw), 4)}
            </text>
          </g>
        )}
      </svg>
    </figure>
  );
}

/** The four suggested experiments; each sets η and the start, nothing else. */
const TRY = [
  { id: 'small', label: '1 · Small η', lr: 0.01, start: -2.2 },
  { id: 'suitable', label: '2 · Suitable η', lr: 0.1, start: -2.2 },
  { id: 'large', label: '3 · Large η', lr: 0.45, start: -0.6 },
  { id: 'local', label: '4 · Another start', lr: 0.1, start: 2.2 },
] as const;

export function S4Landscape() {
  const [lr, setLr] = useState(0.1);
  const [start, setStart] = useState<number>(-2.2);
  const [kRaw, setK] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [inspectRaw, setInspect] = useState<number | null>(null);
  const us = useMemo(() => descend(start, lr), [start, lr]);
  // A change of η or start resets the run (effect below); until then, never index past the new trajectory.
  const k = Math.min(kRaw, us.length);
  const inspect = inspectRaw !== null && inspectRaw < k ? inspectRaw : null;
  const done = k >= us.length;
  const reset = () => {
    setK(0);
    setPlaying(false);
    setInspect(null);
  };
  useEffect(() => {
    setK(0);
    setPlaying(false);
    setInspect(null);
  }, [start, lr]);
  useEffect(() => {
    if (!playing) return;
    if (k >= us.length) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => setK((v) => v + 1), k === 0 ? 150 : 450);
    return () => window.clearTimeout(id);
  }, [playing, k, us.length]);
  const d = describe(us);
  const hi = inspect ?? k - 1;
  const u = hi >= 0 ? us[hi] : null;
  const reading = !done
    ? null
    : d.state === 'moving'
      ? `After ${MAX_STEPS} updates w is still moving (now ${fx(d.end, 3)}): each update was small — the largest was ${fx(d.maxStep, 3)}. A very small learning rate can make progress slow because each update changes the parameter by only a small amount.`
      : d.state === 'oscillating' || d.crossings >= 3
        ? `w jumped across the minimum ${d.crossings} times${d.settled ? ` before settling after ${d.updates} updates` : ` and after ${d.updates} updates it is still jumping between both sides`}. If updates are too large, the parameter can repeatedly jump across a minimum instead of settling near it.`
        : `w settled after ${d.updates} updates at ${fx(d.end, 3)} (L = ${fx(d.Lend, 3)}). An appropriately selected learning rate can make progress towards a minimum more efficient.`;
  const minNote = !done
    ? null
    : d.near === 'local'
      ? `It ended in the local minimum (L ≈ ${fx(LOCAL_MIN.L, 3)}), not the global one (L ≈ ${fx(GLOBAL_MIN.L, 3)}): gradient descent follows the local slope and does not know where the global minimum is.`
      : `It ended near the global minimum (L ≈ ${fx(GLOBAL_MIN.L, 3)}). From another start it could end in the local one.`;
  const play = () => {
    if (done) return;
    setInspect(null);
    setPlaying((p) => !p);
  };
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The learning rate does not change the loss directly: it controls how far the weight moves in each
        update. The moved weight changes what the network computes, which changes its predictions and so the
        loss.
      </p>
      <ol className="s3-causal" aria-label="From learning rate to loss" data-value="s34-causal">
        <li>Learning rate</li>
        <li>controls update size</li>
        <li>weight changes</li>
        <li>network computation changes</li>
        <li>predictions change</li>
        <li>loss is recalculated</li>
      </ol>
      <div className="s3-land-intro">
        <p className="p21-hint">
          Each point on this graph is a possible value of one weight and the loss at that value. A network has
          many parameters, L = L(w₁, w₂, …, wₙ); here only one weight varies and the others are held fixed — a
          one-parameter slice through a many-dimensional landscape. Its lowest point is the minimum of this
          slice, not necessarily of the whole network.
        </p>
        <p className="p21-hint">
          <strong>Illustrative:</strong> this landscape is the formula{' '}
          <Tex tex={`L(w) = \\tfrac14 w^4 - w^2 + 0.3\\,w + 2`} />, chosen to have two minima. It is not
          computed by the house-price network; the formula stands in for the network’s computation.
        </p>
      </div>
      <div className="s3-land-controls" role="group" aria-label="Experiment controls">
        <div className="lv-row s3-choices" role="group" aria-label="Try">
          <span className="lr-pick-label">Try</span>
          {TRY.map((t) => (
            <button
              key={t.id}
              type="button"
              className="lv-btn p22-btn-sm"
              aria-pressed={lr === t.lr && start === t.start}
              onClick={() => {
                setLr(t.lr);
                setStart(t.start);
              }}
              data-control={`s34-try:${t.id}`}
            >
              {t.label}
            </button>
          ))}
        </div>
        <div className="lv-row s3-choices">
          <LrSlider value={lr} set={setLr} range={LR_RANGE} name="s34" />
          <span className="lv-row" role="group" aria-label="Learning-rate presets">
            {PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                className="lv-btn p22-btn-sm"
                aria-pressed={lr === p.lr}
                onClick={() => setLr(p.lr)}
                data-control={`s34-lr:${p.id}`}
              >
                {p.name} {p.lr}
              </button>
            ))}
          </span>
        </div>
        <div className="lv-row s3-choices" role="group" aria-label="Starting position">
          <span className="lr-pick-label">Start at w =</span>
          {STARTS.map((s) => (
            <button
              key={s}
              type="button"
              className="lv-btn p22-btn-sm"
              aria-pressed={start === s}
              onClick={() => setStart(s)}
              data-control={`s34-start:${s}`}
            >
              {String(s).replace('-', '−')}
            </button>
          ))}
        </div>
        <div className="s3-cycle-bar" role="group" aria-label="Run controls">
          <button
            type="button"
            className="lv-btn lv-btn-primary p22-btn-sm"
            onClick={play}
            aria-pressed={playing}
            disabled={done}
            data-control="s34-play"
          >
            {playing ? '❚❚ Pause' : k === 0 ? '▶ Start' : '▶ Resume'}
          </button>
          <button
            type="button"
            className="lv-btn p22-btn-sm"
            onClick={() => {
              setPlaying(false);
              setInspect(null);
              setK((v) => Math.min(us.length, v + 1));
            }}
            disabled={done}
            data-control="s34-step"
          >
            Step →
          </button>
          <button
            type="button"
            className="lv-btn p22-btn-sm"
            onClick={reset}
            disabled={k === 0}
            data-control="s34-reset"
          >
            ↺ Reset
          </button>
          <span className="s3-cycle-status" data-value="s34-status" aria-live="polite">
            Update {k} of {us.length}
            {done
              ? d.settled
                ? ' · settled'
                : ` · stopped after ${MAX_STEPS}`
              : playing
                ? ' · running'
                : ''}
          </span>
        </div>
      </div>
      <div className="s3-stage s3-stage-chart">
        <div>
          <Landscape us={us} k={k} inspect={inspect} start={start} />
          <p className="p21-hint">
            Changing η does not change this curve — only the path the weight takes along it.
          </p>
        </div>
        <div className="s3-aside" data-value="s34-inspect">
          <div className="s3-row">
            <p className="s3-phase-title">{u ? `Update ${u.k}` : 'Before the first update'}</p>
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              onClick={() => {
                setPlaying(false);
                setInspect(Math.max(0, hi - 1));
              }}
              disabled={hi <= 0}
              aria-label="Inspect the previous update"
              data-control="s34-prev"
            >
              ‹
            </button>
            <button
              type="button"
              className="lv-btn p22-btn-sm"
              onClick={() => setInspect(hi + 1 >= k - 1 ? null : hi + 1)}
              disabled={hi >= k - 1}
              aria-label="Inspect the next update"
              data-control="s34-next"
            >
              ›
            </button>
          </div>
          {u ? (
            <dl className="s3-kv s3-kv-wide" data-value="s34-update">
              <dt>current weight w</dt>
              <dd data-value="s34-w">{fx(u.w, 4)}</dd>
              <dt>current loss L(w)</dt>
              <dd data-value="s34-L">{fx(u.L, 4)}</dd>
              <dt>gradient dL/dw</dt>
              <dd data-value="s34-g">{fx(u.g, 4)}</dd>
              <dt>learning rate η</dt>
              <dd>{u.lr}</dd>
              <dt>update Δw = −η · dL/dw</dt>
              <dd data-value="s34-d">{fx(u.dw, 4)}</dd>
              <dt>new weight</dt>
              <dd data-value="s34-wnew">{fx(u.wNew, 4)}</dd>
              <dt>new loss</dt>
              <dd data-value="s34-Lnew">{fx(u.LNew, 4)}</dd>
            </dl>
          ) : (
            <p className="p21-hint">
              w = {fx(start, 4)}, L(w) = {fx(loss(start), 4)}. Press Start or Step: each update computes the
              gradient at the current w, moves w by −η · dL/dw, and recalculates the loss there.
            </p>
          )}
          {u && (
            <Tex
              block
              name="s34-eq"
              tex={`w_{\\text{new}} = ${fx(u.w, 4).replace('−', '-')} - ${u.lr}\\times(${fx(u.g, 4).replace('−', '-')}) = ${fx(u.wNew, 4).replace('−', '-')}`}
            />
          )}
          {reading && (
            <div className="s3-phase" data-value="s34-reading" data-state={d.state} data-near={d.near}>
              <p className="p21-hint">{reading}</p>
              <p className="p21-hint" data-value="s34-minnote">
                {minNote}
              </p>
            </div>
          )}
        </div>
      </div>
      <p className="p21-hint">
        A small learning rate does not by itself trap the weight in a local minimum: where it ends depends on
        the landscape, the starting position and the size of the steps.
      </p>
    </div>
  );
}
