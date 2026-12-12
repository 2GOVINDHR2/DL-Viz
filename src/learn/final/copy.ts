/** Wording shared by the Build-and-Train workspace and its tests (ADR-139). */
import { groupOf } from './Chart';

export const GENERATE_HELP = 'Create a fresh set of points with the same pattern and data settings.';
export const PLACE_HELP = 'Click anywhere on the chart to see how your network classifies a new point.';
export const ESTIMATE_NOTE =
  'This is the network’s estimate for the selected group, not a guarantee that the prediction is correct.';

/** "Group B — estimated probability 99%": the predicted group and the network's probability for it. */
export const estimate = (p: number): string =>
  `Group ${groupOf(p)} — estimated probability ${Math.round(Math.max(p, 1 - p) * 100)}%`;
