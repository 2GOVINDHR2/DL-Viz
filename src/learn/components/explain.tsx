/**
 * "What am I looking at?" for any visualisation (ADR-111): a row of named parts the learner can point at, tap or tab
 * to, and a strip that says what the active part is. Extracted from Experiment 01's neuron diagram, which uses it
 * unchanged.
 *
 * - `useExplainable` holds the state: the part pointed at (hover or focus) wins over the one chosen by a click or tap.
 * - `ExplainParts` draws the button row and the explanation strip. The class names are parameters, so Experiment 01
 *   keeps its own look and markup.
 */
import { useState, type KeyboardEvent, type ReactNode } from 'react';

export interface Explainable<P extends string> {
  hover: P | null;
  pinned: P | null;
  /** The part to explain now: the one pointed at, else the one chosen. */
  active: P | null;
  setPinned: (p: P | null) => void;
  /** Pointer, focus and click handlers for anything that stands for part `p` (a button, or an SVG element). */
  handlers: (p: P) => {
    onMouseEnter: () => void;
    onMouseLeave: () => void;
    onFocus: () => void;
    onBlur: () => void;
    onClick: () => void;
  };
  /** Everything an SVG group needs to behave as a button for part `p`: focusable, Enter or Space toggles it. */
  hit: (
    p: P,
    label: string,
  ) => ReturnType<Explainable<P>['handlers']> & {
    role: 'button';
    tabIndex: number;
    'aria-label': string;
    'aria-pressed': boolean;
    'data-part': P;
    'data-active': 'true' | undefined;
    className: string;
    onKeyDown: (e: KeyboardEvent) => void;
  };
}

export function useExplainable<P extends string>(): Explainable<P> {
  const [hover, setHover] = useState<P | null>(null);
  const [pinned, setPinned] = useState<P | null>(null);
  const active = hover ?? pinned;
  const handlers = (p: P) => ({
    onMouseEnter: () => setHover(p),
    onMouseLeave: () => setHover(null),
    onFocus: () => setHover(p),
    onBlur: () => setHover(null),
    onClick: () => setPinned((q) => (q === p ? null : p)),
  });
  const hit = (p: P, label: string) => ({
    ...handlers(p),
    role: 'button' as const,
    tabIndex: 0,
    'aria-label': `${label}: what does it do?`,
    'aria-pressed': pinned === p,
    'data-part': p,
    'data-active': active === p ? ('true' as const) : undefined,
    className: 'lv-part-hit',
    onKeyDown: (e: KeyboardEvent) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        setPinned((q) => (q === p ? null : p));
      } else if (e.key === 'Escape') setPinned(null);
    },
  });
  return { hover, pinned, active, setPinned, handlers, hit };
}

export interface PartText {
  title: string;
  text: ReactNode;
}

/** The row of part buttons and the explanation strip beneath it. */
export function ExplainParts<P extends string>({
  ex,
  parts,
  text,
  label,
  hint,
  control = 'part',
  buttonLabel = (p) => text[p].title.replace(/ \(.*\)$/, ''),
  rowClass = 'lv-explain-parts',
  buttonClass = () => 'lv-explain-part',
  stripClass = 'lv-explain-strip',
  stripAttrs,
}: {
  ex: Explainable<P>;
  parts: P[];
  text: Record<P, PartText>;
  /** Accessible name of the button row. */
  label: string;
  /** What the strip says while nothing is active. */
  hint: ReactNode;
  /** `data-control` prefix of each button: `${control}:${part}`. */
  control?: string;
  buttonLabel?: (p: P) => ReactNode;
  rowClass?: string;
  buttonClass?: (p: P) => string;
  stripClass?: string;
  stripAttrs?: Record<string, string>;
}) {
  const { active, pinned, handlers } = ex;
  return (
    <>
      <div className={rowClass} role="group" aria-label={label}>
        {parts.map((p) => (
          <button
            key={p}
            type="button"
            className={buttonClass(p)}
            aria-pressed={pinned === p}
            data-control={`${control}:${p}`}
            {...handlers(p)}
          >
            {buttonLabel(p)}
          </button>
        ))}
      </div>
      <div className={stripClass} aria-live="polite" data-explaining={active ?? ''} {...stripAttrs}>
        {active ? (
          <>
            <strong>{text[active].title}.</strong> {text[active].text}
          </>
        ) : (
          <span className="lv-muted">{hint}</span>
        )}
      </div>
    </>
  );
}
