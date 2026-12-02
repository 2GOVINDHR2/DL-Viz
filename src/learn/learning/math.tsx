/**
 * Small pieces of written mathematics for Stage 2 (ADR-123): a stacked fraction and a displayed equation line, sized
 * and spaced so that superscripts, subscripts and fraction bars are never clipped.
 */
import type { ReactNode } from 'react';

export function Frac({ num, den, label }: { num: ReactNode; den: ReactNode; label?: string }) {
  return (
    <span className="lr-frac" role={label ? 'math' : undefined} aria-label={label}>
      <span className="lr-frac-num">{num}</span>
      <span className="lr-frac-den">{den}</span>
    </span>
  );
}

/** One line of displayed mathematics. */
export function MathLine({
  children,
  value,
  tone,
}: {
  children: ReactNode;
  value?: string;
  tone?: 'key' | 'muted';
}) {
  return (
    <p className={`lr-math${tone ? ` lr-math-${tone}` : ''}`} data-value={value}>
      {children}
    </p>
  );
}
