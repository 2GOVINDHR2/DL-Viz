/**
 * Page 2.3 · From Inputs to Predictions (ADR-119): nine passages in three sections, in the shared passage shell.
 * Section 1 follows information through a 4–2–2–1 network to a prediction and names forward propagation; Section 2
 * shows why neurons need bias and why networks need nonlinear activations, and introduces four activation functions;
 * Section 3 is a short closing activity.
 */
import { PassagePage, type Passage } from '../passages/PassagePage';
import '../page22/page22.css';
import { href, PAGE23_PASSAGES } from '../router';
import './page23.css';
import { P1, P2, P3, P4, P5, P6, P7, P8, P9 } from './passages';

export const SECTIONS = [
  'From Network Computations to Prediction',
  'Why Do Neurons Perform These Computations?',
  'Putting It All Together',
];

export const PASSAGES: Passage[] = [
  { title: 'A network with two hidden layers', group: 1, Body: P1 },
  { title: 'Follow the computation', group: 1, Body: P2 },
  { title: 'From a score to a decision region', group: 1, Body: P3 },
  { title: 'Forward propagation', group: 1, Body: P4 },
  { title: 'Why do neurons need bias?', group: 2, Body: P5 },
  { title: 'Straight boundaries and beyond', group: 2, Body: P6 },
  { title: 'Why do we need activation functions?', group: 2, Body: P7 },
  { title: 'Common activation functions', group: 2, Body: P8 },
  { title: 'Putting it all together', group: 3, Body: P9 },
];

export function Page23({ passage }: { passage: number }) {
  if (PASSAGES.length !== PAGE23_PASSAGES) throw new Error('Page 2.3 must have 9 passages');
  return (
    <PassagePage
      passage={passage}
      name="How a Neural Network Makes Predictions"
      pageId="page-2-3"
      groupWord="Section"
      groups={SECTIONS}
      passages={PASSAGES}
      hrefFor={href.page23}
    />
  );
}
