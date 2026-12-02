/**
 * Learning phase · How Neural Networks Learn · Stage 3: Weight Updates and Observing Learning (ADR-131). Six slides in
 * three sections, on Stage 2's network (2–2–2–1), the three houses and MSE:
 *
 * 1–2  Updating network parameters (`s3-updating.tsx`): why parameters need updating; the gradient-descent update.
 * 3–4  Understanding learning rates (`s3-rates.tsx`): one update at three rates; three trainings compared.
 * 5–6  Watching a network learn (`s3-watch.tsx`): training shown on the network; the outcomes compared.
 *
 * Every number is the engine's (`s3-runs.ts` → `train.ts`, the engine's own training loop; `gradients.ts`, its
 * probes). Stage 3 never changes the network shared with Stages 1 and 2: every run owns a copy of its parameters.
 */
import { PassagePage, type Passage } from '../passages/PassagePage';
import '../page22/page22.css';
import '../page23/page23.css';
import { href, LEARNING_STAGE3_PASSAGES } from '../router';
import { S3Effect, S4Matter } from './s3-rates';
import { S1Why, S2Rule } from './s3-updating';
import { S5Watch, S6Compare } from './s3-watch';
import { StageBar } from './StageBar';
import './learning.css';

export const SECTIONS = [
  'Updating network parameters',
  'Understanding learning rates',
  'Watching a network learn',
];

export const PASSAGES: Passage[] = [
  { title: 'Why do parameters need updating?', group: 1, Body: S1Why },
  { title: 'How does gradient descent update parameters?', group: 1, Body: S2Rule },
  { title: 'The effect of learning rate', group: 2, Body: S3Effect },
  { title: 'Why does choosing the learning rate matter?', group: 2, Body: S4Matter },
  { title: 'Watch the network learn', group: 3, Body: S5Watch },
  { title: 'Compare learning outcomes', group: 3, Body: S6Compare },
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
