/** The guided list of steps used on every Stage 2 slide (ADR-121, ADR-123). */
import type { ReactNode } from 'react';

export interface Step {
  text: ReactNode;
  done: boolean;
}

/** A guided list of steps: done steps ticked, the first open step marked as the current one. */
export function Guide({ steps, name }: { steps: Step[]; name: string }) {
  const current = steps.findIndex((s) => !s.done);
  return (
    <ol className="lr-guide" data-value={`${name}-guide`} aria-label="Steps">
      {steps.map((s, i) => (
        <li
          key={i}
          className={s.done ? 'lr-guide-done' : i === current ? 'lr-guide-now' : 'lr-guide-later'}
          data-step={i + 1}
          data-done={s.done}
          aria-current={i === current ? 'step' : undefined}
        >
          <span className="lr-guide-mark" aria-hidden="true">
            {s.done ? '✓' : i + 1}
          </span>
          <span>{s.text}</span>
        </li>
      ))}
    </ol>
  );
}
