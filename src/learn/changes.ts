/**
 * "What changed?" (ADR-111): the state just before the learner's current change, kept while they keep using the same
 * control. A drag of one slider is one change, measured from where the drag started; a pause of more than `gapMs`,
 * or a different control, starts a new one. The snapshot is whatever the page passes in (engine results), so every
 * note and trail drawn from it compares two real computations.
 */
import { useCallback, useRef, useState } from 'react';

export interface Baseline<T> {
  /** The state before the current change, and the control that made it; null before the first change. */
  base: { cause: string; snap: T } | null;
  /** Call before applying a change made with control `cause`, passing the state as it is now. */
  mark: (cause: string, snapshot: T) => void;
  clear: () => void;
}

export function useChangeBaseline<T>(gapMs = 1500): Baseline<T> {
  const [base, setBase] = useState<{ cause: string; snap: T } | null>(null);
  const last = useRef<{ cause: string; t: number } | null>(null);
  const mark = useCallback(
    (cause: string, snapshot: T) => {
      const now = Date.now();
      const l = last.current;
      if (!l || l.cause !== cause || now - l.t > gapMs) setBase({ cause, snap: snapshot });
      last.current = { cause, t: now };
    },
    [gapMs],
  );
  const clear = useCallback(() => {
    setBase(null);
    last.current = null;
  }, []);
  return { base, mark, clear };
}
