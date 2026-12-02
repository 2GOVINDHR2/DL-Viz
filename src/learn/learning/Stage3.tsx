/**
 * Learning phase · How Neural Networks Learn · Stage 3: Weight Updates and Observing Learning (ADR-129). Fourteen
 * slides in five sections, on the same network (2–2–2–1), houses and loss as Stage 2:
 *
 * 1–3   Section 1 (`s3-section1.tsx`): one weight changed by hand; the gradient's sign and ΔL ≈ ∂L/∂w·Δw; the rule.
 * 4–7   Section 2 (`s3-section2.tsx`): all fifteen parameters; the gradient vector; one complete step; before/after.
 * 8–10  Section 3 (`s3-section3.tsx`): three learning rates compared; what they show; live learning-rate changes.
 * 11    Section 4 (`s3-section4.tsx`): repeated training of the complete network, phase by phase.
 * 12–14 Section 5 (`s3-section5.tsx`): loss, parameters and predictions over one run.
 *
 * Every number is the engine's (`train.ts` runs the engine's training loop; `gradients.ts` its probes). Stage 3 never
 * changes the network shared with Stages 1 and 2: every run owns a copy of its parameters.
 */
import { PassagePage, type Passage } from '../passages/PassagePage';
import '../page22/page22.css';
import '../page23/page23.css';
import { href, LEARNING_STAGE3_PASSAGES } from '../router';
import { S1Grad, S1Rule, S1Try } from './s3-section1';
import { S2After, S2All, S2Step, S2Vector } from './s3-section2';
import { S3Behaviour, S3Compare, S3Live } from './s3-section3';
import { S4Train } from './s3-section4';
import { S5Loss, S5Params, S5Preds } from './s3-section5';
import { StageBar } from './StageBar';
import './learning.css';

export const SECTIONS = [
  'From gradients to weight updates',
  'Understanding gradient descent',
  'Experimenting with learning rates',
  'Training the complete network',
  'Observing learning',
];

export const PASSAGES: Passage[] = [
  { title: 'Changing one weight', group: 1, Body: S1Try },
  { title: 'What the gradient says', group: 1, Body: S1Grad },
  { title: 'Deriving the update rule', group: 1, Body: S1Rule },
  { title: 'From one weight to all parameters', group: 2, Body: S2All },
  { title: 'The gradient vector', group: 2, Body: S2Vector },
  { title: 'One complete gradient-descent step', group: 2, Body: S2Step },
  { title: 'After the update', group: 2, Body: S2After },
  { title: 'Three learning rates, one start', group: 3, Body: S3Compare },
  { title: 'What the learning rate does', group: 3, Body: S3Behaviour },
  { title: 'Changing the learning rate while training', group: 3, Body: S3Live },
  { title: 'Training the complete network', group: 4, Body: S4Train },
  { title: 'Loss reduction', group: 5, Body: S5Loss },
  { title: 'Parameter evolution', group: 5, Body: S5Params },
  { title: 'Prediction improvement', group: 5, Body: S5Preds },
];

export function LearningStage3({ passage }: { passage: number }) {
  if (PASSAGES.length !== LEARNING_STAGE3_PASSAGES) throw new Error('Stage 3 must have 14 passages');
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
