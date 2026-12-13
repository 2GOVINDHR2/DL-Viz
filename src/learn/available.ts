/**
 * The stripped learning interface (ADR-115): the only pages a learner can reach while the UI is being redesigned.
 *
 * - Home, the Orientation (shown as Experiment 0), Level 1 Experiment 01, Pages 2.1 (ADR-116), 2.2 (ADR-118) and 2.3 (ADR-119), and
 *   the Learning phase's first stage (ADR-120).
 * - Everything else (the levels overview, the level pages, Level 1 Experiments 02–04, the assessment and every
 *   Level 2–4 experiment) answers with "not available". Their code stays in the repository, unreachable, for the
 *   audit after the redesign; the complete application is backed up in the DL-viz-temp repository.
 *
 * The Training Lab (ADR-129) is no longer a destination (ADR-141): its address answers "not available"; the
 * Build experiment and Stage 3 keep the pieces they share with it.
 *
 * To bring a page back, add it here: this is the one switch the router, the navigation and the pager read.
 */
import type { Route } from './router';

/** Level 1 experiments that can be opened. */
export const AVAILABLE_EXPERIMENTS: ReadonlySet<string> = new Set(['01']);

export function isAvailable(route: Route): boolean {
  switch (route.page) {
    case 'home':
    case 'orientation':
    case 'page21':
    case 'page22':
    case 'page23':
    case 'learning':
    case 'buildNetwork':
      return true;
    case 'experiment':
      return route.level === 1 && AVAILABLE_EXPERIMENTS.has(route.id);
    case 'notFound':
      return true; // its own page, "Page not found"
    default:
      return false;
  }
}
