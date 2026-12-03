/**
 * Learning phase · How Neural Networks Learn · Stage 3: Weight Updates and Observing Learning (ADR-132, refined in ADR-133). Six slides
 * in three sections, on Stage 2's network (2–2–2–1), the three houses and MSE:
 *
 * 1–2  Updating network parameters (`s3-params.tsx`): changing a weight changes the predictions and the loss; the
 *      gradient-descent update of a weight and of a bias, as an interactive equation.
 * 3    The previous version of slide 2 (ADR-132), kept beside it for comparison (`s3-prev.tsx`, ADR-134).
 * 4–5  Understanding learning rates (`s3-lr.tsx`): the network trained at three engine-chosen learning rates, compared
 *      on one loss chart; gradient descent on an illustrative one-dimensional loss landscape (ADR-133).
 * 6    Watching a network learn (`s3-cycle.tsx`): one complete learning iteration — forward pass, loss,
 *      backpropagation, gradient descent, forward pass again — animated, with every equation selectable.
 *
 * Every number is the engine's (`s3-runs.ts` → `train.ts`, the engine's own training loop; `gradients.ts`, its
 * probes). Stage 3 never changes the network shared with Stages 1 and 2: every update works on a copy.
 */
import { PassagePage, type Passage } from '../passages/PassagePage';
import '../page22/page22.css';
import '../page23/page23.css';
import { href, LEARNING_STAGE3_PASSAGES } from '../router';
import { S5Cycle } from './s3-cycle';
import { S3Rates, S4Landscape } from './s3-lr';
import { S1Why, S2Update } from './s3-params';
import { S2UpdatePrev } from './s3-prev';
import { StageBar } from './StageBar';
import './learning.css';

export const SECTIONS = [
  'Updating network parameters',
  'Understanding learning rates',
  'Watching a network learn',
];

export const PASSAGES: Passage[] = [
  { title: 'Why do parameters need updating?', group: 1, Body: S1Why },
  { title: 'How does gradient descent update parameters?', group: 1, Body: S2Update },
  {
    title: 'How does gradient descent update parameters? (previous version)',
    group: 1,
    Body: S2UpdatePrev,
  },
  { title: 'How does learning rate affect parameter updates?', group: 2, Body: S3Rates },
  { title: 'Exploring the learning-rate landscape', group: 2, Body: S4Landscape },
  { title: 'Inside a complete learning iteration', group: 3, Body: S5Cycle },
];

export function LearningStage3({ passage }: { passage: number }) {
  if (PASSAGES.length !== LEARNING_STAGE3_PASSAGES) throw new Error('Stage 3 must have 6 passages');
  return (
    <div className="lr" data-page="learning-stage-3">
      <StageBar current={3} />
      <PassagePage
        passage={passage}
        name="Learning · How Neural Networks Learn · Stage 3: Weight Updates and Observing Learning"
        pageId="learning-stage-3-passages"
        groupWord="Stage 3 · Section"
        groups={SECTIONS}
        passages={PASSAGES}
        hrefFor={href.learning3}
      />
    </div>
  );
}
