/**
 * The trace explorer's words in Level 1 Experiment 04 (ADR-108). Part 2 has introduced gradients and
 * backpropagation on a real step, so the record can name them; every explanation describes what the recorded step
 * does, and the step's inputs, formula and result are shown from the record itself.
 */
import type { Instruction } from '../../../core/npm/ir';
import { LEVEL1_WORDING, type TraceWording } from '../../trace/wording';

const KINDS: Record<string, string> = {
  INIT_PARAM: 'set a starting value',
  EPOCH_BEGIN: 'begin an epoch (shuffle the examples)',
  BATCH_BEGIN: 'begin a batch',
  LOAD_INPUT: 'load one example',
  MATMUL: 'multiply inputs by weights and add them up',
  ADD_BIAS: 'add the bias',
  ACTIVATE: 'apply the activation',
  FORWARD_LAYER_END: 'finish this layer (forward)',
  COMPUTE_LOSS: 'measure the loss',
  GRAD_INIT: 'start backpropagation at the loss',
  GRAD_ACTIVATE: 'pass the gradient back through the activation',
  GRAD_BIAS: 'gradient of each bias',
  GRAD_MATMUL_W: 'gradient of each weight',
  GRAD_MATMUL_X: 'pass the gradient back to the previous layer',
  BACKWARD_LAYER_END: 'finish this layer (backward)',
  LOSS_REDUCE: 'average the loss over the batch',
  GRAD_ACCUMULATE: 'average the gradients over the batch',
  COMPUTE_UPDATE: 'work out the step: − learning rate × gradient',
  APPLY_UPDATE: 'update the parameter',
  BATCH_END: 'end the batch',
  EVAL_BEGIN: 'begin checking every example',
  EVAL_END: 'finish the check (loss and accuracy)',
  EPOCH_END: 'end the epoch',
};

const layerName = (cur: Instruction): string => {
  const l = cur.path.layer;
  return l ? `layer ${l.slice(1)}` : 'the network';
};

export function explainStep(cur: Instruction): { what: string; why: string; next: string } | null {
  const where = layerName(cur);
  const param = String(cur.meta.param ?? '');
  const isBias = param.endsWith('.b');
  switch (cur.kind) {
    case 'INIT_PARAM':
      return {
        what: `Before training, ${param} gets its starting value from the seeded random generator.`,
        why: 'Training needs somewhere to start; a fixed seed makes every run with the same settings identical.',
        next: 'Used by the first forward pass.',
      };
    case 'LOAD_INPUT':
      return {
        what: 'An example enters the network: its two input values and its correct answer (target) are loaded.',
        why: 'Every forward pass starts from one example.',
        next: 'The inputs go to the first layer’s multiplication.',
      };
    case 'MATMUL':
      return {
        what: `Each neuron in ${where} multiplies every incoming value by its connection weight, and adds the products.`,
        why: 'The weights decide how strongly each incoming value influences the neuron.',
        next: 'The bias is added to each sum.',
      };
    case 'ADD_BIAS':
      return {
        what: `Each neuron in ${where} adds its bias to its weighted sum.`,
        why: 'The bias shifts the neuron’s value, whatever its inputs are.',
        next: 'The activation is applied.',
      };
    case 'ACTIVATE':
      return {
        what: `The activation (${String(cur.meta.fn)}) transforms each neuron’s value in ${where}.`,
        why: 'This nonlinear step is what lets the network learn a pattern like XOR.',
        next: 'The result is passed to the next layer, or, at the output, it is the prediction.',
      };
    case 'FORWARD_LAYER_END':
      return {
        what: `${where} has finished its forward calculation.`,
        why: 'Bookkeeping.',
        next: 'The next layer, or the loss.',
      };
    case 'COMPUTE_LOSS':
      return {
        what: 'The prediction is compared with the target using cross-entropy.',
        why: 'The loss measures how far the prediction is from the correct answer.',
        next: 'Backpropagation starts from this loss.',
      };
    case 'GRAD_INIT':
      return {
        what: 'Backpropagation starts: how the loss would change if the prediction changed a little.',
        why: 'To find each parameter’s gradient, the engine works backwards from the loss.',
        next: 'The gradient passes back through the output layer.',
      };
    case 'GRAD_ACTIVATE':
      return {
        what: `The gradient passes back through ${where}’s activation.`,
        why: 'The error has to pass back through every step the values went through on the way forward.',
        next: `The gradients of ${where}’s biases and weights.`,
      };
    case 'GRAD_BIAS':
      return {
        what: `The gradient of each bias in ${where}: how the loss would change if that bias increased a little.`,
        why: 'Each bias needs its own gradient to know which way to move.',
        next: 'Averaged over the batch, then used in the update.',
      };
    case 'GRAD_MATMUL_W':
      return {
        what: `The gradient of each weight in ${where}: the value that came in along the connection times the gradient arriving at the neuron.`,
        why: 'A weight that carried a larger value had a larger effect on the error.',
        next: 'Averaged over the batch, then used in the update.',
      };
    case 'GRAD_MATMUL_X':
      return {
        what: `The gradient is passed back from ${where} to the previous layer’s outputs.`,
        why: 'The earlier layer’s weights also affected the error, so they need their gradients too.',
        next: 'The previous layer’s backward steps.',
      };
    case 'BACKWARD_LAYER_END':
      return {
        what: `${where} has finished its backward calculation.`,
        why: 'Bookkeeping.',
        next: 'The previous layer, or the next example.',
      };
    case 'LOSS_REDUCE':
      return {
        what: 'The losses of the batch’s examples are averaged.',
        why: 'One number for the batch; it is what the training chart shows per epoch, averaged again.',
        next: 'The update stage.',
      };
    case 'GRAD_ACCUMULATE':
      return {
        what: `The gradients of ${param} from the batch’s examples are averaged.`,
        why: 'There is one update per batch, so it uses the batch’s average gradient.',
        next: 'The step is worked out from it.',
      };
    case 'COMPUTE_UPDATE':
      return {
        what: `The step for ${param}: − learning rate (${String(cur.meta.lr)}) × the average gradient.`,
        why: 'Moving against the gradient lowers the loss; the learning rate sets how far.',
        next: `Added to ${param}.`,
      };
    case 'APPLY_UPDATE':
      return {
        what: `${param} takes its new value: old value + step. ${isBias ? 'These are biases.' : 'These are connection weights.'}`,
        why: 'This is where training changes the network.',
        next: 'The new values are used by the next batch’s forward pass.',
      };
    case 'EVAL_END':
      return {
        what: 'After the epoch, every example has been checked with the new parameters: the epoch’s loss and accuracy.',
        why: 'This is the point plotted on the training chart.',
        next: 'The next epoch.',
      };
    default:
      return {
        what: KINDS[cur.kind] ? `Bookkeeping: ${KINDS[cur.kind]}.` : 'Bookkeeping.',
        why: 'The record marks where epochs, batches and checks begin and end.',
        next: 'The next recorded step.',
      };
  }
}

export const EXP04_WORDING: TraceWording = {
  ...LEVEL1_WORDING,
  phases: {
    ...LEVEL1_WORDING.phases,
    backward: { tag: 'backward', label: 'Backward: backpropagation finds each parameter’s gradient' },
  },
  phaseExplain: {
    ...LEVEL1_WORDING.phaseExplain,
    forward:
      'Forward pass: information moves from the inputs through the hidden layers to produce a prediction.',
    backward:
      'Backward pass: the network uses the prediction error to calculate how its parameters contributed to that error. These calculations (backpropagation) give each parameter its gradient, which determines how it should change.',
    update:
      'Each parameter is updated once for the whole batch: step = − learning rate × the batch’s average gradient.',
  },
  signalColumn: 'Gradient at each neuron',
  signalExplain:
    'Worked out in the backward pass: how the loss would change if each neuron’s value increased a little. Each weight’s gradient comes from these.',
  updatesNote:
    'First four values of each. The step is − learning rate × the batch’s average gradient, so the loss goes down.',
  kind: (k: string) => KINDS[k] ?? LEVEL1_WORDING.kind(k),
  detailLabels: { stages: 'Epochs and stages', layers: 'Layers', operations: 'Individual calculations' },
  stepWords: { operation: 'Calculation', sample: 'Example', phase: 'Stage' },
  positionLabel: 'Position in the training record',
  explain: explainStep,
};
