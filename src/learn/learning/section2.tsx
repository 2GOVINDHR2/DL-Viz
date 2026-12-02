/**
 * Stage 2, Section 2 — A chain of effects (ADR-123), before the chain rule (Slide 4):
 *
 * - Slide 3A, An interactive photo editor: original → brightness → contrast → final, on real pixels (`photo.ts`).
 *   The contrast step receives the brightness step's output, so changing brightness changes the final picture too.
 * - Slide 3B, A mathematical chain of effects: x → a → L with a = 2x and L = a² (`introChain`), with cumulative
 *   nudges of x and the change shown travelling through a to L.
 *
 * A change travels visibly: the earlier stage updates first, the later one a moment after (immediately when the
 * learner prefers reduced motion).
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { useReducedMotion } from '../page21/viz';
import { introChain } from './chain';
import { Guide } from './guide';
import { Nudger } from './Nudger';
import {
  BRIGHT_RANGE,
  CONTRAST_RANGE,
  PHOTO_H,
  PHOTO_W,
  brightness,
  edit,
  makePhoto,
  meanLevel,
} from './photo';
import { Closing } from './Stage1';

/** How long a later stage waits before showing what an earlier stage passed on. */
export const PROPAGATE_MS = 260;

const clamp = (v: number, [lo, hi]: readonly [number, number]) => Math.max(lo, Math.min(hi, v));
const sgn = (v: number) => (v > 0 ? `+${v}` : v < 0 ? `−${-v}` : '0');

/* ================================================================== Slide 3A */

/** One picture of the pipeline: draws its pixels to a canvas and cross-fades from the previous version. */
function PhotoStage({
  px,
  name,
  title,
  caption,
  settings,
  pulse,
}: {
  px: Uint8ClampedArray;
  name: string;
  title: string;
  caption: string;
  settings: { b?: number; c?: number };
  pulse: boolean;
}) {
  const a = useRef<HTMLCanvasElement>(null);
  const b = useRef<HTMLCanvasElement>(null);
  const [front, setFront] = useState(0);
  const first = useRef(true);
  useEffect(() => {
    const target = first.current ? a.current : (front === 0 ? b : a).current;
    if (!target) return;
    const ctx = target.getContext('2d');
    if (!ctx) return;
    ctx.putImageData(new ImageData(new Uint8ClampedArray(px), PHOTO_W, PHOTO_H), 0, 0);
    if (first.current) first.current = false;
    else setFront((f) => 1 - f);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [px]);
  return (
    <figure
      className={`lr-photo${pulse ? ' lr-photo-pulse' : ''}`}
      data-photo={name}
      data-brightness={settings.b}
      data-contrast={settings.c}
    >
      <figcaption>
        <strong>{title}</strong> <span className="lr-photo-cap">{caption}</span>
      </figcaption>
      <div className="lr-photo-frame">
        <canvas
          ref={a}
          width={PHOTO_W}
          height={PHOTO_H}
          className={front === 0 ? 'lr-photo-front' : ''}
          data-front={front === 0}
          aria-hidden="true"
        />
        <canvas
          ref={b}
          width={PHOTO_W}
          height={PHOTO_H}
          className={front === 1 ? 'lr-photo-front' : ''}
          data-front={front === 1}
          aria-hidden="true"
        />
      </div>
    </figure>
  );
}

function Flow({ label, active, name }: { label: string; active: boolean; name: string }) {
  return (
    <div className={`lr-flow${active ? ' lr-flow-on' : ''}`} data-flow={name} aria-hidden="true">
      <span className="lr-flow-label">{label}</span>
      <span className="lr-flow-arrow">→</span>
    </div>
  );
}

export function S3Photo() {
  const reduced = useReducedMotion();
  const orig = makePhoto();
  const [b, setB] = useState(0);
  const [c, setC] = useState(0);
  const [stepB, setStepB] = useState(10);
  const [stepC, setStepC] = useState(10);
  // What each picture currently shows: the later picture follows the earlier one after a short delay.
  const [shownB, setShownB] = useState(0);
  const [final, setFinal] = useState({ b: 0, c: 0 });
  const [pulse, setPulse] = useState<'mid' | 'final' | null>(null);
  const [last, setLast] = useState<'b' | 'c' | null>(null);
  const [seq, setSeq] = useState({ any: false, b: false, cAfterB: false, bAfterC: false });
  const timers = useRef<number[]>([]);
  useEffect(() => () => timers.current.forEach(clearTimeout), []);
  const later = (f: () => void, ms: number) => {
    if (reduced || ms === 0) f();
    else timers.current.push(window.setTimeout(f, ms));
  };
  const changeB = (v: number) => {
    const nb = clamp(v, BRIGHT_RANGE);
    setB(nb);
    setLast('b');
    setShownB(nb);
    setPulse('mid');
    // Functional updates: a contrast change made meanwhile is kept.
    later(() => {
      setFinal((f) => ({ ...f, b: nb }));
      setPulse('final');
    }, PROPAGATE_MS);
    later(() => setPulse(null), PROPAGATE_MS * 2.5);
    setSeq((s) => ({ ...s, any: true, b: true, bAfterC: s.bAfterC || s.cAfterB }));
  };
  const changeC = (v: number) => {
    const nc = clamp(v, CONTRAST_RANGE);
    setC(nc);
    setLast('c');
    setFinal((f) => ({ ...f, c: nc }));
    setPulse('final');
    later(() => setPulse(null), PROPAGATE_MS * 1.5);
    setSeq((s) => ({ ...s, any: true, cAfterB: s.cAfterB || s.b }));
  };
  // Recomputed only when a setting changes, so each picture redraws once per change.
  const mid = useMemo(() => brightness(orig, shownB), [orig, shownB]);
  const out = useMemo(() => edit(orig, final.b, final.c), [orig, final.b, final.c]);
  return (
    <div className="p21-body">
      <p className="p21-lede">
        A photo editor applies its adjustments one after another. Here the picture goes through two:{' '}
        <strong>brightness</strong>, then <strong>contrast</strong>.
      </p>
      <div className="lr-s3a">
        <div className="lr-editor" data-no-swipe>
          <div
            className="lr-pipeline"
            role="group"
            aria-label="Original image, then brightness, then contrast"
          >
            <PhotoStage
              px={orig}
              name="original"
              title="Original"
              caption="unchanged"
              settings={{}}
              pulse={false}
            />
            <Flow label={`Brightness ${sgn(b)}`} active={pulse === 'mid'} name="brightness" />
            <PhotoStage
              px={mid}
              name="intermediate"
              title="After brightness"
              caption="input to contrast"
              settings={{ b: shownB }}
              pulse={pulse === 'mid'}
            />
            <Flow label={`Contrast ${sgn(c)}`} active={pulse === 'final'} name="contrast" />
            <PhotoStage
              px={out}
              name="final"
              title="Final image"
              caption="after both"
              settings={{ b: final.b, c: final.c }}
              pulse={pulse === 'final'}
            />
          </div>
          <div className="lr-editor-controls">
            <Nudger
              name="s3a-brightness"
              label={
                <>
                  <span className="lr-op-n">1</span> Brightness
                </>
              }
              original={0}
              current={b}
              steps={[5, 10, 25]}
              step={stepB}
              setStep={setStepB}
              onNudge={(d) => changeB(b + d * stepB)}
              onReset={() => changeB(0)}
              format={(v) => String(v)}
            >
              <p className="lr-op-note">Adds the same amount to every pixel of the original.</p>
            </Nudger>
            <Nudger
              name="s3a-contrast"
              label={
                <>
                  <span className="lr-op-n">2</span> Contrast
                </>
              }
              original={0}
              current={c}
              steps={[5, 10, 25]}
              step={stepC}
              setStep={setStepC}
              onNudge={(d) => changeC(c + d * stepC)}
              onReset={() => changeC(0)}
              format={(v) => String(v)}
            >
              <p className="lr-op-note">
                Spreads the <em>brightness-adjusted</em> pixels away from mid-grey (or squeezes them towards
                it).
              </p>
            </Nudger>
          </div>
          <p className="lr-photo-levels" data-value="s3a-levels">
            Average level (0–255): original {meanLevel(orig).toFixed(1)} → after brightness{' '}
            {meanLevel(mid).toFixed(1)} → final {meanLevel(out).toFixed(1)}
          </p>
        </div>
        <div className="p21-side">
          <Guide
            name="s3a"
            steps={[
              { text: 'Look at the original photograph on the left: a dim lakeside at dusk.', done: seq.any },
              { text: 'Change the brightness. Watch the middle picture change first.', done: seq.b },
              { text: 'Now change the contrast. Watch the final picture.', done: seq.cAfterB },
              {
                text: 'Change the brightness again, and watch the final picture change too, although you did not touch contrast.',
                done: seq.bAfterC,
              },
            ]}
          />
          <p className="p21-note" data-value="s3a-explain" aria-live="polite">
            {last === 'b'
              ? `Brightness ${sgn(b)}: the original was ${b >= 0 ? 'brightened' : 'darkened'}, and that result is passed on. The contrast step (still ${sgn(c)}) now works on the new picture, so the final image changes as well.`
              : last === 'c'
                ? `Contrast ${sgn(c)}: applied to the brightness-adjusted picture (brightness ${sgn(b)}), not to the original.`
                : 'Each step receives the picture produced by the step before it.'}
          </p>
          {seq.bAfterC && (
            <Closing>
              The output of one operation becomes the input to the next. Therefore, changing an earlier
              operation can affect the final result.
            </Closing>
          )}
          <p className="p21-hint">
            This is an analogy for how steps depend on each other. A brighter or more contrasted picture is
            not automatically a better one: nothing here is scored.
          </p>
        </div>
      </div>
    </div>
  );
}

/* ================================================================== Slide 3B */

const X0 = 3;
const fmt4 = (v: number) => {
  const s = (Math.round(v * 1e4) / 1e4).toFixed(4).replace(/\.?0+$/, '');
  return (s === '-0' ? '0' : s).replace('-', '−');
};
const signed4 = (v: number) => (v > 1e-12 ? `+${fmt4(v)}` : fmt4(v));
const clean = (v: number) => Math.round(v * 1e9) / 1e9;

export function S3Chain() {
  const reduced = useReducedMotion();
  const [x, setX] = useState(X0);
  const [step, setStep] = useState(0.01);
  // What the chain shows: the new x at once, then a, then L, so the change can be seen travelling.
  const [shown, setShown] = useState({
    x: X0,
    a: introChain(X0).a,
    L: introChain(X0).L,
    aL: introChain(X0).a,
  });
  const [active, setActive] = useState<'x' | 'a' | 'L' | null>(null);
  const [flags, setFlags] = useState({ up: false, again: false, down: false, reset: false });
  const ups = useRef(0);
  const timers = useRef<number[]>([]);
  useEffect(() => () => timers.current.forEach(clearTimeout), []);
  const change = (nx: number) => {
    const v = clean(nx);
    const next = introChain(v);
    setX(v);
    timers.current.forEach(clearTimeout);
    timers.current = [];
    if (reduced) {
      setShown({ x: v, a: next.a, L: next.L, aL: next.a });
      return;
    }
    const at = (f: () => void, ms: number) => timers.current.push(window.setTimeout(f, ms));
    setShown((s) => ({ ...s, x: v }));
    setActive('x');
    at(() => {
      setShown((s) => ({ ...s, a: next.a }));
      setActive('a');
    }, PROPAGATE_MS);
    at(() => {
      setShown((s) => ({ ...s, L: next.L, aL: next.a }));
      setActive('L');
    }, PROPAGATE_MS * 2);
    at(() => setActive(null), PROPAGATE_MS * 3.5);
  };
  const c0 = introChain(X0);
  const cx = introChain(x);
  const d = { x: x - X0, a: cx.a - c0.a, L: cx.L - c0.L };
  return (
    <div className="p21-body">
      <p className="p21-lede">
        The photo editor had an input, an operation, an intermediate result, another operation and a final
        output. Here is the same structure as a precise numerical model.
      </p>
      <div className="lr-s3b">
        <div className="lr-chain-main" data-no-swipe>
          <div className="lr-chain" role="group" aria-label="x, then a = 2x, then L = a squared">
            <div className={`lr-chain-box${active === 'x' ? ' lr-chain-on' : ''}`} data-chain="x">
              <p className="lr-chain-kicker">Input</p>
              <p className="lr-chain-val">
                x = <strong data-value="s3b-x">{fmt4(shown.x)}</strong>
              </p>
              <p className="lr-chain-eq">an input, not a weight</p>
            </div>
            <div className={`lr-chain-arrow${active === 'a' ? ' lr-chain-arrow-on' : ''}`} aria-hidden="true">
              <span>× 2</span>→
            </div>
            <div className={`lr-chain-box${active === 'a' ? ' lr-chain-on' : ''}`} data-chain="a">
              <p className="lr-chain-kicker">Intermediate result</p>
              <p className="lr-chain-val">
                a = <strong data-value="s3b-a">{fmt4(shown.a)}</strong>
              </p>
              <p className="lr-chain-eq" data-value="s3b-a-eq">
                a = 2x = 2 × {fmt4(shown.a / 2)} = {fmt4(shown.a)}
              </p>
            </div>
            <div className={`lr-chain-arrow${active === 'L' ? ' lr-chain-arrow-on' : ''}`} aria-hidden="true">
              <span>square</span>→
            </div>
            <div className={`lr-chain-box${active === 'L' ? ' lr-chain-on' : ''}`} data-chain="L">
              <p className="lr-chain-kicker">Final output</p>
              <p className="lr-chain-val">
                L = <strong data-value="s3b-L">{fmt4(shown.L)}</strong>
              </p>
              <p className="lr-chain-eq" data-value="s3b-L-eq">
                L = a<sup>2</sup> = {fmt4(shown.aL)}
                <sup>2</sup> = {fmt4(shown.L)}
              </p>
            </div>
          </div>
          <Nudger
            name="s3b-x"
            label={<>Input x</>}
            original={X0}
            current={x}
            steps={[0.01, 0.1, 1]}
            step={step}
            setStep={setStep}
            onNudge={(dir) => {
              change(x + dir * step);
              if (dir > 0) ups.current += 1;
              setFlags((f) => ({
                up: f.up || dir > 0,
                again: f.again || (dir > 0 && ups.current >= 2),
                down: f.down || (dir < 0 && f.up),
                reset: f.reset,
              }));
            }}
            onReset={() => {
              change(X0);
              setFlags((f) => ({ ...f, reset: f.up || f.down }));
            }}
            format={fmt4}
          />
          <dl className="lr-deltas" data-value="s3b-deltas" aria-live="polite">
            <div>
              <dt>Δx</dt>
              <dd data-value="s3b-dx">{signed4(d.x)}</dd>
            </div>
            <div>
              <dt>Δa</dt>
              <dd data-value="s3b-da">{signed4(d.a)}</dd>
            </div>
            <div>
              <dt>ΔL</dt>
              <dd data-value="s3b-dL">{signed4(d.L)}</dd>
            </div>
          </dl>
          <p className="p21-hint">Changes are measured from the original x = 3, a = 6, L = 36.</p>
        </div>
        <div className="p21-side">
          <Guide
            name="s3b"
            steps={[
              {
                text: 'Nudge x up by 0.01. Watch the change travel: x first, then a, then L.',
                done: flags.up,
              },
              { text: 'Nudge it up again: x = 3.02. The changes add up.', done: flags.again },
              { text: 'Reverse: nudge x down.', done: flags.down },
              { text: 'Reset x to 3.', done: flags.reset },
            ]}
          />
          <p className="p21-note" data-value="s3b-explain">
            {Math.abs(d.x) < 1e-12
              ? 'x is the input to this chain. It is not a network weight: it simply starts the chain, so we can watch how a change travels.'
              : `x changed by ${signed4(d.x)}. That first changed the intermediate value a, by ${signed4(d.a)} (a = 2x), and the new a then changed the final output L, by ${signed4(d.L)} (L = a²). x reaches L only through a.`}
          </p>
          {flags.again && (
            <Closing
              transition={
                <>
                  How much does L change for a small change in x? The next slide answers that by combining two
                  smaller questions: how L depends on a, and how a depends on x.
                </>
              }
            >
              L depends on a, and a depends on x: a change in x reaches L through the intermediate value.
            </Closing>
          )}
        </div>
      </div>
    </div>
  );
}
