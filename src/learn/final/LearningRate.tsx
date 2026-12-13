/**
 * The learning-rate control (ADR-140): a continuous logarithmic slider from 0.003 to 0.3 with labelled reference marks,
 * and a number field for an exact value. Dragging previews a value; releasing the slider (or pressing Enter in the
 * field) applies it, so one adjustment creates one new model, not one per pixel. The value shown after applying is
 * exactly the value the engine trains with.
 */
import { useEffect, useState, type FormEvent } from 'react';
import { LEARNING_RATES, LR_RANGE, lrAt, lrFraction, lrPos, parseLr } from './net';

export interface LearningRateProps {
  value: number;
  disabled: boolean;
  onCommit: (lr: number) => void;
}

export function LearningRate({ value, disabled, onCommit }: LearningRateProps) {
  /** The slider position while it is being dragged (or moved with the keys), before it is applied. */
  const [drag, setDrag] = useState<number | null>(null);
  const [text, setText] = useState(String(value));
  const [note, setNote] = useState('');
  useEffect(() => {
    setText(String(value));
    setDrag(null);
  }, [value]);

  const shown = drag === null ? value : lrAt(drag);
  const commit = () => {
    if (drag === null) return;
    const lr = lrAt(drag);
    setDrag(null);
    setNote('');
    if (lr !== value) onCommit(lr);
  };
  const submit = (ev?: FormEvent) => {
    ev?.preventDefault();
    const r = parseLr(text);
    setNote(r.note);
    if (r.lr === null) return;
    setText(String(r.lr));
    if (r.lr !== value) onCommit(r.lr);
  };

  return (
    <div className="fx-lr" data-value="fx-lr-row">
      <div className="fx-lr-head">
        <label htmlFor="fx-lr" className="fx-ctl-label">
          Learning rate
        </label>
        <b
          className="fx-lr-value"
          data-value="fx-lr-value"
          data-lr={value}
          data-pending={drag !== null || undefined}
        >
          {shown}
        </b>
        <form className="fx-lr-exact" onSubmit={submit}>
          <label htmlFor="fx-lr-input" className="fx-sr">
            Exact learning rate, {LR_RANGE.min} to {LR_RANGE.max}
          </label>
          <input
            id="fx-lr-input"
            type="text"
            inputMode="decimal"
            value={text}
            disabled={disabled}
            spellCheck={false}
            aria-describedby="fx-lr-input-note"
            aria-invalid={note.startsWith('Enter') || undefined}
            data-control="fx-lr-input"
            onChange={(e) => setText(e.target.value)}
            onBlur={() => text.trim() !== String(value) && submit()}
          />
          <button type="submit" className="lv-btn p22-btn-sm" disabled={disabled} data-control="fx-lr-apply">
            Set
          </button>
        </form>
      </div>
      <div className="fx-range" style={{ ['--fill' as string]: `${lrFraction(shown) * 100}%` }}>
        <input
          id="fx-lr"
          type="range"
          min={0}
          max={LR_RANGE.steps}
          step={1}
          value={drag ?? lrPos(value)}
          disabled={disabled}
          aria-valuetext={`${shown}${drag !== null ? ' (release to apply)' : ''}`}
          aria-describedby="fx-lr-help"
          data-control="fx-lr"
          onChange={(e) => setDrag(Number(e.target.value))}
          onPointerUp={commit}
          onKeyUp={commit}
          onBlur={commit}
        />
        <div className="fx-ticks fx-ticks-log" aria-hidden="true">
          {LEARNING_RATES.map((r) => (
            <span
              key={r}
              data-on={r === shown ? 'true' : undefined}
              style={{ left: `${lrFraction(r) * 100}%` }}
            >
              {r}
            </span>
          ))}
        </div>
      </div>
      <div className="fx-lr-ends" aria-hidden="true">
        <span>Smaller, steadier steps</span>
        <span>Larger, faster steps</span>
      </div>
      <p className="fx-lr-note" id="fx-lr-input-note" aria-live="polite" data-value="fx-lr-note">
        {note}
      </p>
      <p className="fx-lr-note" id="fx-lr-help" data-value="fx-train-help">
        How large each adjustment of the weights is. The scale is logarithmic: each labelled mark is about
        three times the one before. Too small and learning is slow; too large and the loss can jump around
        instead of falling. Changing it starts a new model; the old one is kept for comparison.
      </p>
    </div>
  );
}
