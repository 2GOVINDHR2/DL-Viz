/**
 * A nudge control (ADR-123): one quantity, its original and current value, the size and direction of the next change,
 * repeated − and + nudges that add up, a choice of step size, and a reset. Used for the neuron's w and b (Slides 1,
 * 2A, 2B), the photo editor's brightness and contrast (Slide 3A) and the chain's input x (Slide 3B).
 */
import type { ReactNode } from 'react';

export function Nudger({
  name,
  label,
  original,
  current,
  steps,
  step,
  setStep,
  onNudge,
  onReset,
  format,
  unit,
  children,
}: {
  /** Prefix of the controls' data-control names. */
  name: string;
  label: ReactNode;
  original: number;
  current: number;
  steps: readonly number[];
  step: number;
  setStep: (s: number) => void;
  onNudge: (dir: 1 | -1) => void;
  onReset: () => void;
  format: (v: number) => string;
  unit?: string;
  children?: ReactNode;
}) {
  const changed = Math.abs(current - original) > 1e-12;
  const diff = current - original;
  return (
    <div className="lr-nudger" data-nudger={name} data-changed={changed}>
      <div className="lr-nudger-head">
        <span className="lr-nudger-label">{label}</span>
        <span className="lr-nudger-values">
          <span className="lr-nudger-orig">
            original <span data-value={`${name}-original`}>{format(original)}</span>
          </span>
          <span className="lr-nudger-now" aria-live="polite">
            now{' '}
            <strong data-value={`${name}-current`}>
              {format(current)}
              {unit}
            </strong>
            {changed && (
              <span className="lr-nudger-diff" data-value={`${name}-diff`}>
                {' '}
                ({diff > 0 ? '+' : '−'}
                {format(Math.abs(diff))})
              </span>
            )}
          </span>
        </span>
      </div>
      <div className="lr-nudger-row">
        <button
          type="button"
          className="lv-btn lr-nudge-btn"
          onClick={() => onNudge(-1)}
          data-control={`${name}-down`}
          aria-label={`Decrease by ${format(step)}`}
        >
          − {format(step)}
        </button>
        <button
          type="button"
          className="lv-btn lr-nudge-btn"
          onClick={() => onNudge(1)}
          data-control={`${name}-up`}
          aria-label={`Increase by ${format(step)}`}
        >
          + {format(step)}
        </button>
        <span className="lr-steps" role="group" aria-label="Step size">
          <span className="lr-steps-label">step</span>
          {steps.map((s) => (
            <button
              key={s}
              type="button"
              className="lr-step"
              aria-pressed={s === step}
              onClick={() => setStep(s)}
              data-control={`${name}-step:${s}`}
            >
              {format(s)}
            </button>
          ))}
        </span>
        <button
          type="button"
          className="lv-btn p22-btn-sm lr-nudge-reset"
          onClick={onReset}
          disabled={!changed}
          data-control={`${name}-reset`}
        >
          ↺ Reset
        </button>
      </div>
      {children}
    </div>
  );
}
