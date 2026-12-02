/**
 * The Training Lab's data and starting points (ADR-129), kept apart from the page so the tests can check them.
 * Datasets are the experiment's houses and the engine's own generators; random starts are the engine's initialiser.
 */
import { START_NETS, type Layer } from './experiment';
import { engineData, housesData, randomStart, type TrainData } from './train';

export const DATASETS: Record<string, () => TrainData> = {
  houses: () => housesData(),
  xor: () => engineData({ kind: 'xor' }, 'XOR (4 points)'),
  gaussians: () => engineData({ kind: 'gaussians', n: 40, seed: 3 }, 'Two clusters (40 points)'),
  noisyXor: () => engineData({ kind: 'xorClusters', n: 40, seed: 5 }, 'Noisy XOR (40 points)'),
  circles: () => engineData({ kind: 'circles', n: 60, seed: 4 }, 'Circles (60 points)'),
};
export const DATA_NAMES: Record<string, string> = {
  houses: 'Houses (3)',
  xor: 'XOR (4)',
  gaussians: 'Two clusters (40)',
  noisyXor: 'Noisy XOR (40)',
  circles: 'Circles (60)',
};
export const STARTS = ['stage2', 'seed1', 'seed2', 'seed3'] as const;
export type Start = (typeof STARTS)[number];
export const START_NAMES: Record<Start, string> = {
  stage2: 'Stage 2’s values',
  seed1: 'Random (seed 1)',
  seed2: 'Random (seed 2)',
  seed3: 'Random (seed 3)',
};
export const startOf = (s: Start): Layer[] =>
  s === 'stage2' ? START_NETS.n2221 : randomStart(START_NETS.n2221, Number(s.slice(4)));

/** Settings checked to train well within the lab's 1000 iterations (tests/unit/learning-stage3-train.test.ts). */
export const PRESETS: { id: string; data: string; start: Start; lr: number }[] = [
  { id: 'houses', data: 'houses', start: 'stage2', lr: 0.0002 },
  { id: 'clusters', data: 'gaussians', start: 'seed1', lr: 0.5 },
  { id: 'xor', data: 'xor', start: 'seed2', lr: 0.5 },
  { id: 'noisyXor', data: 'noisyXor', start: 'seed2', lr: 0.5 },
  { id: 'circles', data: 'circles', start: 'seed3', lr: 0.5 },
];
