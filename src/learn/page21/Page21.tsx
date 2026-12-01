/**
 * Page 2.1 · From a Neuron to a Network (ADR-116): sixteen passages in three components, one passage at a time.
 *
 * Navigation: the progress bar (each segment opens its passage), previous and next, swipe on touch screens, and the
 * left and right arrow keys (not while a slider or text field has focus). The address follows the passage
 * (`#/page-2-1/N`), so the browser's back button and links work. A passage, once visited, stays mounted (hidden
 * when not shown): going back finds it as the learner left it.
 *
 * Gates: a passage listed in `GATES` asks for one interaction before the learner moves past it (Passage 13: inspect H1,
 * H2 and H3). Until the passage reports it done, Next, →, a swipe and the progress bar cannot move beyond it; a jump
 * from earlier lands on the gate instead. Going back is always possible. Opening a later passage's address directly
 * is not blocked.
 */
import { useCallback, useEffect, useRef, useState, type ComponentType } from 'react';
import { href, PAGE21_PASSAGES } from '../router';
import { P01, P02, P03, P04 } from './component1';
import { P05, P06, P07, P08, P09, P10, P11 } from './component2';
import { P12, P13, P14, P15, P16 } from './component3';
import './page21.css';

/** What a passage receives from the page. `setDone` reports whether a gated passage's interaction is complete. */
export interface PassageProps {
  active: boolean;
  go: (n: number) => void;
  setDone: (done: boolean) => void;
}

interface Passage {
  title: string;
  component: 1 | 2 | 3;
  Body: ComponentType<PassageProps>;
}

/** Passages that ask for an interaction before moving on, and what the learner is told. */
export const GATES: Record<number, string> = {
  13: 'Inspect H1, H2 and H3 to continue.',
};

export const PASSAGES: Passage[] = [
  { title: 'Can we identify a suspicious email?', component: 1, Body: P01 },
  { title: 'What makes an email suspicious?', component: 1, Body: P02 },
  { title: 'Is one characteristic enough?', component: 1, Body: P03 },
  { title: 'How can a computer make this decision?', component: 1, Body: P04 },
  { title: 'Meet the artificial neuron', component: 2, Body: P05 },
  { title: 'Give the neuron an email', component: 2, Body: P06 },
  { title: 'How does the neuron process information?', component: 2, Body: P07 },
  { title: 'What does the output mean?', component: 2, Body: P08 },
  { title: 'Experiment with the neuron', component: 2, Body: P09 },
  { title: 'Test the neuron on other emails', component: 2, Body: P10 },
  { title: 'Discover the limits of a single neuron', component: 2, Body: P11 },
  { title: 'Beyond one neuron', component: 3, Body: P12 },
  { title: 'Different neurons, different computations', component: 3, Body: P13 },
  { title: 'How does information flow through the network?', component: 3, Body: P14 },
  { title: 'How is a network organized?', component: 3, Body: P15 },
  { title: 'Follow the complete network', component: 3, Body: P16 },
];

export const COMPONENTS = [
  'Introducing the problem',
  'Understanding a single neuron',
  'Multiple neurons working together',
];

/** Whether a key press belongs to a control that uses the arrow keys itself. */
const ownsArrows = (t: EventTarget | null) => {
  const el = t as HTMLElement | null;
  if (!el) return false;
  if (el.isContentEditable) return true;
  const tag = el.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (tag === 'INPUT') return true;
  return !!el.closest?.('[role="radiogroup"], [data-own-arrows]');
};

export function Page21({ passage }: { passage: number }) {
  if (PASSAGES.length !== PAGE21_PASSAGES) throw new Error('Page 2.1 must have 16 passages');
  const n = Math.min(Math.max(passage, 1), PASSAGES.length);
  const [visited, setVisited] = useState<Set<number>>(() => new Set([n]));
  const [entering, setEntering] = useState(false);
  useEffect(() => {
    setVisited((v) => (v.has(n) ? v : new Set([...v, n])));
    setEntering(true);
    const t = setTimeout(() => setEntering(false), 260);
    return () => clearTimeout(t);
  }, [n]);
  const [done, setDoneMap] = useState<Record<number, boolean>>({});
  const doneSetters = useRef<Record<number, (d: boolean) => void>>({});
  const setDoneFor = useCallback((p: number) => {
    doneSetters.current[p] ??= (d: boolean) => setDoneMap((m) => (m[p] === d ? m : { ...m, [p]: d }));
    return doneSetters.current[p];
  }, []);
  /** The first gated passage, from the current one up to (not including) `k`, whose interaction is not done. */
  const gateBefore = (k: number) => {
    for (let p = n; p < k; p++) if (GATES[p] && !done[p]) return p;
    return null;
  };
  const [notice, setNotice] = useState<string | null>(null);
  useEffect(() => setNotice(null), [n]);
  const go = (k: number) => {
    let to = Math.min(Math.max(k, 1), PASSAGES.length);
    const gate = to > n ? gateBefore(to) : null;
    if (gate !== null) {
      if (gate === n) {
        setNotice(GATES[n]);
        return;
      }
      to = gate;
    }
    if (to !== n) window.location.hash = href.page21(to);
  };
  const blocked = !!GATES[n] && !done[n];
  // Keyboard: ← and → move between passages, unless a control uses the arrows itself.
  useEffect(() => {
    const f = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey || ownsArrows(e.target)) return;
      if (e.key === 'ArrowRight') go(n + 1);
      else if (e.key === 'ArrowLeft') go(n - 1);
    };
    window.addEventListener('keydown', f);
    return () => window.removeEventListener('keydown', f);
  });
  // Swipe: a mostly horizontal touch gesture of at least 60 px, not starting on a slider or a diagram control.
  const start = useRef<{ x: number; y: number } | null>(null);
  const onPointerDown = (e: React.PointerEvent) => {
    const el = e.target as HTMLElement;
    if (e.pointerType !== 'touch' || el.closest('input, [data-no-swipe]')) {
      start.current = null;
      return;
    }
    start.current = { x: e.clientX, y: e.clientY };
  };
  const onPointerUp = (e: React.PointerEvent) => {
    const s = start.current;
    start.current = null;
    if (!s) return;
    const dx = e.clientX - s.x;
    const dy = e.clientY - s.y;
    if (Math.abs(dx) >= 60 && Math.abs(dx) > 2 * Math.abs(dy)) go(dx < 0 ? n + 1 : n - 1);
  };
  const cur = PASSAGES[n - 1];
  return (
    <div className="p21" data-page="page-2-1">
      <header className="p21-head">
        <p className="p21-kicker lv-visually-hidden">Page 2.1 · From a Neuron to a Network</p>
        <nav className="p21-progress" aria-label="Passages">
          {COMPONENTS.map((c, ci) => (
            <div key={c} className="p21-progress-group">
              <span className="p21-progress-name" aria-hidden="true">
                {ci + 1} · {c}
              </span>
              <ol>
                {PASSAGES.map((p, i) =>
                  p.component === ci + 1 ? (
                    <li key={i}>
                      <a
                        href={href.page21(i + 1)}
                        onClick={(e) => {
                          if (i + 1 > n && gateBefore(i + 1) !== null) {
                            e.preventDefault();
                            go(i + 1);
                          }
                        }}
                        className={`p21-seg${i + 1 === n ? ' p21-seg-current' : ''}${i + 1 < n ? ' p21-seg-done' : ''}`}
                        aria-current={i + 1 === n ? 'step' : undefined}
                        aria-label={`Passage ${i + 1} of ${PASSAGES.length}: ${p.title}`}
                        data-control={`passage:${i + 1}`}
                      />
                    </li>
                  ) : null,
                )}
              </ol>
            </div>
          ))}
        </nav>
        <p className="p21-count" data-value="passage-count">
          Component {cur.component} · {COMPONENTS[cur.component - 1]} · Passage {n} of {PASSAGES.length}
        </p>
      </header>
      <div
        className="p21-stage"
        onPointerDown={onPointerDown}
        onPointerUp={onPointerUp}
        onPointerCancel={() => (start.current = null)}
      >
        {PASSAGES.map((p, i) =>
          visited.has(i + 1) ? (
            <section
              key={i}
              className={`p21-passage${i + 1 === n && entering ? ' p21-enter' : ''}`}
              hidden={i + 1 !== n}
              aria-labelledby={`p21-title-${i + 1}`}
              data-passage={i + 1}
            >
              <h1 id={`p21-title-${i + 1}`} className="p21-title">
                {p.title}
              </h1>
              <p.Body active={i + 1 === n} go={go} setDone={setDoneFor(i + 1)} />
            </section>
          ) : null,
        )}
      </div>
      <nav className="p21-nav" aria-label="Passage navigation">
        <button
          type="button"
          className="lv-btn"
          onClick={() => go(n - 1)}
          disabled={n === 1}
          data-control="p21-prev"
        >
          ← Previous
        </button>
        <span className="p21-nav-count" aria-hidden="true">
          {n} / {PASSAGES.length}
        </span>
        {blocked && (
          <span className="p21-gate" role="status" data-value="p21-gate">
            {notice ?? GATES[n]}
          </span>
        )}
        <button
          type="button"
          className="lv-btn lv-btn-primary"
          onClick={() => go(n + 1)}
          disabled={n === PASSAGES.length || blocked}
          data-control="p21-next"
        >
          Next →
        </button>
      </nav>
    </div>
  );
}
