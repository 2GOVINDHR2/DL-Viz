/** Wording shared by the Build-and-Train workspace and its tests (ADR-139, ADR-140). */
import { groupOf } from './Chart';
import { countWord } from './feedback';

export const GENERATE_HELP = 'Create fresh points with the same pattern and data settings.';
export const EXAMPLES_HELP =
  'Draw 40 new points from the same pattern and noise and test the network on them.';
export const PLACE_HELP = 'Click anywhere on the chart to see how your network classifies a point there.';
export const ESTIMATE_NOTE =
  'The probability is the network’s own estimate for that group — not its accuracy, and not a guarantee.';
export const MANUAL_NOTE = 'A point you place has no true group, so it is never marked right or wrong.';

/** "Group B — estimated probability 99%": the predicted group and the network's probability for it. */
export const estimate = (p: number): string =>
  `Group ${groupOf(p)} — estimated probability ${Math.round(Math.max(p, 1 - p) * 100)}%`;

/**
 * The result on a round of generated examples, e.g. "The network classified 38 of the 40 new examples correctly. Two
 * were classified incorrectly." `who` names the network ("The network", "After epoch 12, the network", …).
 */
export function examplesSummary(who: string, wrong: number, total: number): string {
  const head = `${who} classified ${total - wrong} of the ${total} new examples correctly.`;
  if (wrong === 0) return `${head} None was classified incorrectly.`;
  return `${head} ${countWord(wrong)} ${wrong === 1 ? 'was' : 'were'} classified incorrectly (dashed rings).`;
}

/**
 * The result on the held-out test points, e.g. "The network classified 29 of the 30 test points correctly. One was
 * classified incorrectly." Computed from the shown network's predictions, never from the training message.
 */
export function testSetSummary(who: string, wrong: number, total: number): string {
  const head = `${who} classified ${total - wrong} of the ${total} test points correctly.`;
  if (wrong === 0) return `${head} None was classified incorrectly.`;
  return `${head} ${countWord(wrong)} ${wrong === 1 ? 'was' : 'were'} classified incorrectly (dashed rings).`;
}
