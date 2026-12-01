/**
 * Page 2.2 · Understanding Network Architecture (ADR-118): seven passages in six sections, in the shared passage
 * shell (`PassagePage`). XOR runs through the page: the problem, why one neuron fails, how a hidden layer solves it,
 * width and depth, and a final comparison.
 *
 * Gate: Passage 1 asks the learner to inspect all three layers before moving on.
 */
import { PassagePage, type Passage } from '../passages/PassagePage';
import { href, PAGE22_PASSAGES } from '../router';
import { P1, P2, P3, P4, P5, P6, P7 } from './passages';
import './page22.css';

export const SECTIONS = [
  'Revisiting the Network',
  'A Different Classification Problem',
  'Why One Neuron Fails',
  'Introducing a Hidden Layer',
  'Understanding Width and Depth',
  'Putting It Together',
];

export const PASSAGES: Passage[] = [
  { title: 'A network has layers', group: 1, Body: P1 },
  { title: 'Meet the XOR problem', group: 2, Body: P2 },
  { title: 'Can one neuron solve XOR?', group: 3, Body: P3 },
  { title: 'What if we use more neurons?', group: 4, Body: P4 },
  { title: 'What makes a network wider?', group: 5, Body: P5 },
  { title: 'What makes a network deeper?', group: 5, Body: P6 },
  { title: 'Why does architecture matter?', group: 6, Body: P7 },
];

export const GATES: Record<number, string> = {
  1: 'Inspect all three layers to continue.',
};

export function Page22({ passage }: { passage: number }) {
  if (PASSAGES.length !== PAGE22_PASSAGES) throw new Error('Page 2.2 must have 7 passages');
  return (
    <PassagePage
      passage={passage}
      name="Page 2.2 · Understanding Network Architecture"
      pageId="page-2-2"
      groupWord="Section"
      groups={SECTIONS}
      passages={PASSAGES}
      gates={GATES}
      hrefFor={href.page22}
    />
  );
}
