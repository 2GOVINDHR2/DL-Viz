/**
 * A hash router for the learning interface. Routes are `#/…`, so the static build works from any sub-path and the
 * existing entry points keep their URLs: the workbench (`?mode=novice|expert` or `#/workbench`) and Study Mode
 * (`#study`).
 */
import { useEffect, useRef, useState } from 'react';

export type Route =
  | { page: 'home' }
  | { page: 'levels' }
  | { page: 'level'; level: 1 | 2 | 3 | 4 }
  | { page: 'orientation' }
  | { page: 'experiment'; level: 1 | 2 | 3 | 4; id: string }
  | { page: 'assessment' }
  | { page: 'page21'; passage: number }
  | { page: 'page22'; passage: number }
  | { page: 'page23'; passage: number }
  | { page: 'learning'; stage: 1 | 2 | 3; passage: number }
  | { page: 'trainingLab' }
  | { page: 'buildNetwork' }
  | { page: 'notFound'; path: string };

export function parseRoute(hash: string): Route {
  const path = hash.replace(/^#/, '').replace(/\/+$/, '') || '/';
  if (path === '/' || path === '') return { page: 'home' };
  if (path === '/levels') return { page: 'levels' };
  if (path === '/level-1') return { page: 'level', level: 1 };
  if (path === '/level-1/orientation') return { page: 'orientation' };
  if (path === '/level-1/assessment') return { page: 'assessment' };
  if (path === '/level-2') return { page: 'level', level: 2 };
  if (path === '/level-3') return { page: 'level', level: 3 };
  if (path === '/level-4') return { page: 'level', level: 4 };
  // Page 2.1 · From a Neuron to a Network (ADR-116): /page-2-1 opens passage 1; /page-2-1/N opens passage N.
  const p21 = /^\/page-2-1(?:\/(\d{1,2}))?$/.exec(path);
  if (p21) {
    const n = p21[1] === undefined ? 1 : Number(p21[1]);
    if (n >= 1 && n <= PAGE21_PASSAGES) return { page: 'page21', passage: n };
    return { page: 'notFound', path };
  }
  // Page 2.2 · Understanding Network Architecture (ADR-118): /page-2-2 opens passage 1; /page-2-2/N opens passage N.
  const p22 = /^\/page-2-2(?:\/(\d{1,2}))?$/.exec(path);
  if (p22) {
    const n = p22[1] === undefined ? 1 : Number(p22[1]);
    if (n >= 1 && n <= PAGE22_PASSAGES) return { page: 'page22', passage: n };
    return { page: 'notFound', path };
  }
  // Page 2.3 · From Inputs to Predictions (ADR-119): /page-2-3 opens passage 1; /page-2-3/N opens passage N.
  const p23 = /^\/page-2-3(?:\/(\d{1,2}))?$/.exec(path);
  if (p23) {
    const n = p23[1] === undefined ? 1 : Number(p23[1]);
    if (n >= 1 && n <= PAGE23_PASSAGES) return { page: 'page23', passage: n };
    return { page: 'notFound', path };
  }
  // Learning phase · How Neural Networks Learn (ADR-120, ADR-121). Stages 1 and 2 exist:
  // /learning/how-networks-learn opens Stage 1; /stage-N opens that stage's first passage.
  const lr = /^\/learning\/how-networks-learn(?:\/stage-([123])(?:\/(\d{1,2}))?)?$/.exec(path);
  if (lr) {
    const stage = lr[1] === '3' ? 3 : lr[1] === '2' ? 2 : 1;
    const n = lr[2] === undefined ? 1 : Number(lr[2]);
    const max =
      stage === 3
        ? LEARNING_STAGE3_PASSAGES
        : stage === 2
          ? LEARNING_STAGE2_PASSAGES
          : LEARNING_STAGE1_PASSAGES;
    if (n >= 1 && n <= max) return { page: 'learning', stage, passage: n };
    return { page: 'notFound', path };
  }
  // The Training Lab (ADR-129): open-ended training, outside the stages.
  if (path === '/learning/training-lab') return { page: 'trainingLab' };
  // The final experiment: build and train your own neural network (ADR-136).
  if (path === '/learning/build-a-network') return { page: 'buildNetwork' };
  const m = /^\/level-([1234])\/experiment-(\d\d)$/.exec(path);
  if (m) return { page: 'experiment', level: Number(m[1]) as 1 | 2 | 3 | 4, id: m[2] };
  return { page: 'notFound', path };
}

/** Number of passages of Page 2.1. */
export const PAGE21_PASSAGES = 16;
/** Number of passages of Page 2.2. */
export const PAGE22_PASSAGES = 7;
/** Number of passages of Page 2.3. */
export const PAGE23_PASSAGES = 9;
/** Number of passages of the Learning phase's Stage 1. */
export const LEARNING_STAGE1_PASSAGES = 5;
/** Number of passages of the Learning phase's Stage 2. */
export const LEARNING_STAGE2_PASSAGES = 9;
/** Number of passages of the Learning phase's Stage 3. */
export const LEARNING_STAGE3_PASSAGES = 6;

export const href = {
  home: '#/',
  levels: '#/levels',
  level1: '#/level-1',
  orientation: '#/level-1/orientation',
  assessment: '#/level-1/assessment',
  experiment: (id: string) => `#/level-1/experiment-${id}`,
  level2: '#/level-2',
  level2Experiment: (id: string) => `#/level-2/experiment-${id}`,
  level3: '#/level-3',
  level3Experiment: (id: string) => `#/level-3/experiment-${id}`,
  level4: '#/level-4',
  level4Experiment: (id: string) => `#/level-4/experiment-${id}`,
  /** The full workbench (Levels 2+ and expert inspection). A real navigation: it is a separate application. */
  workbench: '?mode=novice',
  page21: (n = 1) => `#/page-2-1/${n}`,
  page22: (n = 1) => `#/page-2-2/${n}`,
  page23: (n = 1) => `#/page-2-3/${n}`,
  learning: (n = 1) => `#/learning/how-networks-learn/stage-1/${n}`,
  learning2: (n = 1) => `#/learning/how-networks-learn/stage-2/${n}`,
  learning3: (n = 1) => `#/learning/how-networks-learn/stage-3/${n}`,
  trainingLab: '#/learning/training-lab',
  buildNetwork: '#/learning/build-a-network',
};

/**
 * The current route. `onLeave` runs when the route is about to change, before the new page renders, so a page can
 * release shared state that the next page must not see (ADR-095).
 */
export function useRoute(onLeave?: (from: Route, to: Route) => void): Route {
  const [route, setRoute] = useState(() => {
    const h = globalThis.location?.hash ?? '';
    return parseRoute(h.startsWith('#/') ? h : '');
  });
  const current = useRef(route);
  const leave = useRef(onLeave);
  leave.current = onLeave;
  useEffect(() => {
    const f = (): void => {
      const h = window.location.hash;
      // In-page anchors (`#primer`) are not routes: the page stays where it is.
      if (h && !h.startsWith('#/')) return;
      const next = parseRoute(h);
      leave.current?.(current.current, next);
      current.current = next;
      setRoute(next);
      window.scrollTo({ top: 0 });
    };
    window.addEventListener('hashchange', f);
    return () => window.removeEventListener('hashchange', f);
  }, []);
  return route;
}
