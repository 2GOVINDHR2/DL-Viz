/**
 * The stripped learning interface (ADR-115), as the browser tests see it. It mirrors `src/learn/available.ts`:
 * the learning pages a learner can reach, and, for every spec that tests one page only, the page it tests.
 *
 * A spec or a test whose page is not reachable does not run: the page answers "not available", so its test would only
 * wait for elements that cannot appear. Nothing is deleted. When a page is added back to `src/learn/available.ts`
 * and to `REACHABLE` here, its tests run again unchanged.
 */

/** Learning pages a learner can reach (hash routes, as the tests open them). */
export const REACHABLE: readonly string[] = [
  '/#/',
  '/#/level-1/orientation',
  '/#/level-1/experiment-01',
  // Page 2.1 · From a Neuron to a Network (ADR-116), passage by passage.
  ...Array.from({ length: 16 }, (_, i) => `/#/page-2-1/${i + 1}`),
  // Page 2.2 · Understanding Network Architecture (ADR-118).
  ...Array.from({ length: 7 }, (_, i) => `/#/page-2-2/${i + 1}`),
  // Page 2.3 · From Inputs to Predictions (ADR-119).
  ...Array.from({ length: 9 }, (_, i) => `/#/page-2-3/${i + 1}`),
  // Learning phase · How Neural Networks Learn, Stage 1 (ADR-120).
  ...Array.from({ length: 5 }, (_, i) => `/#/learning/how-networks-learn/stage-1/${i + 1}`),
  // Stage 2 (ADR-121).
  ...Array.from({ length: 9 }, (_, i) => `/#/learning/how-networks-learn/stage-2/${i + 1}`),
  // Stage 3 (ADR-129). The Training Lab is no longer a destination (ADR-141).
  ...Array.from({ length: 6 }, (_, i) => `/#/learning/how-networks-learn/stage-3/${i + 1}`),
  // The final experiment (ADR-136).
  '/#/learning/build-a-network',
];

/** Whether a learning page can be reached in this version. */
export const reachable = (url: string): boolean => REACHABLE.includes(url);

/** The page each single-page spec tests. */
export const SPEC_PAGE: Readonly<Record<string, string>> = {
  'level1-exp02.spec.ts': '/#/level-1/experiment-02',
  'level1-exp03.spec.ts': '/#/level-1/experiment-03',
  'level1-exp03-layout.spec.ts': '/#/level-1/experiment-03',
  'level1-exp03-stage4.spec.ts': '/#/level-1/experiment-03',
  'level1-exp03-stage5.spec.ts': '/#/level-1/experiment-03',
  'level1-exp03-stage6.spec.ts': '/#/level-1/experiment-03',
  'level1-exp04.spec.ts': '/#/level-1/experiment-04',
  'level2.spec.ts': '/#/level-2',
  'level2-challenge.spec.ts': '/#/level-2/experiment-05',
  'level2-exp03.spec.ts': '/#/level-2/experiment-03',
  'level2-exp04.spec.ts': '/#/level-2/experiment-04',
  'level2-exp05.spec.ts': '/#/level-2/experiment-05',
  'level3-exp01.spec.ts': '/#/level-3/experiment-01',
  'level3-exp02.spec.ts': '/#/level-3/experiment-02',
  'level3-exp03.spec.ts': '/#/level-3/experiment-03',
  'level3-exp04.spec.ts': '/#/level-3/experiment-04',
  'level4-exp01.spec.ts': '/#/level-4/experiment-01',
  'level4-exp02.spec.ts': '/#/level-4/experiment-02',
  'level4-exp03.spec.ts': '/#/level-4/experiment-03',
  'level4-exp04.spec.ts': '/#/level-4/experiment-04',
  'level4-exp05.spec.ts': '/#/level-4/experiment-05',
  'level4-exp06.spec.ts': '/#/level-4/experiment-06',
};

/** Single-page specs whose page is not reachable: not run (playwright.config.ts `testIgnore`). */
export const NOT_RUN_SPECS: string[] = Object.entries(SPEC_PAGE)
  .filter(([, url]) => !reachable(url))
  .map(([file]) => `**/${file}`);

/** The reason given wherever a test of an unreachable page does not run. */
export const NOT_REACHABLE = 'page not reachable in the stripped interface (ADR-115, src/learn/available.ts)';
