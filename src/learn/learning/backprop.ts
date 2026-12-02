/**
 * What Section 5 (backpropagation) hands to Section 6 (gradient inspection) (ADR-125): the house being followed and
 * whether the backward pass has been completed. Both slides compute every value from the engine for that house;
 * nothing here holds a number, and nothing changes a parameter.
 */
import { useSyncExternalStore } from 'react';

interface State {
  house: number;
  done: boolean;
}
let state: State = { house: 0, done: false };
const listeners = new Set<() => void>();
const set = (s: State) => {
  state = s;
  listeners.forEach((f) => f());
};

export const backprop = {
  get: () => state,
  setHouse: (house: number) => set({ ...state, house }),
  complete: () => set({ ...state, done: true }),
};

export function useBackprop(): State {
  return useSyncExternalStore(
    (f) => {
      listeners.add(f);
      return () => listeners.delete(f);
    },
    () => state,
    () => state,
  );
}
