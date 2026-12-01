/**
 * Page 2.1 · From a Neuron to a Network (ADR-116): sixteen passages in three components, one passage at a time, in the
 * shared passage shell (`PassagePage`).
 *
 * Gate: Passage 13 asks the learner to inspect H1, H2 and H3 before moving on (ADR-117).
 */
import { PassagePage, type Passage } from '../passages/PassagePage';
import { href, PAGE21_PASSAGES } from '../router';
import { P01, P02, P03, P04 } from './component1';
import { P05, P06, P07, P08, P09, P10, P11 } from './component2';
import { P12, P13, P14, P15, P16 } from './component3';

export type { PassageProps } from '../passages/PassagePage';

/** Passages that ask for an interaction before moving on, and what the learner is told. */
export const GATES: Record<number, string> = {
  13: 'Inspect H1, H2 and H3 to continue.',
};

export const PASSAGES: Passage[] = [
  { title: 'Can we identify a suspicious email?', group: 1, Body: P01 },
  { title: 'What makes an email suspicious?', group: 1, Body: P02 },
  { title: 'Is one characteristic enough?', group: 1, Body: P03 },
  { title: 'How can a computer make this decision?', group: 1, Body: P04 },
  { title: 'Meet the artificial neuron', group: 2, Body: P05 },
  { title: 'Give the neuron an email', group: 2, Body: P06 },
  { title: 'How does the neuron process information?', group: 2, Body: P07 },
  { title: 'What does the output mean?', group: 2, Body: P08 },
  { title: 'Experiment with the neuron', group: 2, Body: P09 },
  { title: 'Test the neuron on other emails', group: 2, Body: P10 },
  { title: 'Discover the limits of a single neuron', group: 2, Body: P11 },
  { title: 'Beyond one neuron', group: 3, Body: P12 },
  { title: 'Different neurons, different computations', group: 3, Body: P13 },
  { title: 'How does information flow through the network?', group: 3, Body: P14 },
  { title: 'How is a network organized?', group: 3, Body: P15 },
  { title: 'Follow the complete network', group: 3, Body: P16 },
];

export const COMPONENTS = [
  'Introducing the problem',
  'Understanding a single neuron',
  'Multiple neurons working together',
];

export function Page21({ passage }: { passage: number }) {
  if (PASSAGES.length !== PAGE21_PASSAGES) throw new Error('Page 2.1 must have 16 passages');
  return (
    <PassagePage
      passage={passage}
      name="Page 2.1 · From a Neuron to a Network"
      pageId="page-2-1"
      groupWord="Component"
      groups={COMPONENTS}
      passages={PASSAGES}
      gates={GATES}
      hrefFor={href.page21}
    />
  );
}
