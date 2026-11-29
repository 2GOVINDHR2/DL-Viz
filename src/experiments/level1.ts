/**
 * Level 1 — Beginner: Neural Network Foundations (ADR-084).
 *
 * The four experiments as data: what each teaches, the terms its primer introduces, its guided tour, its
 * exploration challenges and its fixed knowledge-check questions. Questions whose answer depends on the learner's
 * current settings are built by the experiment from engine results (see src/learn/level1/*), never written here
 * with a default answer.
 *
 * Every default setting is fixed here, identical for every learner and every session, so a study can give all
 * participants the same starting point (task §14). Nothing in Level 1 is randomised.
 *
 * This file adds to the curriculum in registry.ts. It does not replace or edit it: Level 1 reuses that file's
 * machinery (the `points` dataset with editable inputs, `initialParams`), its AND truth table and its XOR
 * configuration. The ten registry experiments remain the Levels 2+ material and the basis of the report's claims.
 */
import type { TrainConfig } from '../core/engine/session';
import type { Activation } from '../core/layers/model';
import { experimentById } from './registry';

export type Level1Id = '01' | '02' | '03' | '04';

export interface PrimerTerm {
  term: string;
  meaning: string;
  /** Colour role, when the term has one on screen. */
  role?: 'input' | 'weight' | 'bias' | 'correct' | 'incorrect';
}

export interface TourStep {
  /** `data-tour` id of the element to highlight. */
  target: string;
  title: string;
  text: string;
  /** What the learner should do, when the step asks for an action. */
  doThis?: string;
  /** Signal that completes the step (src/learn/signals.ts); the tour advances on it. */
  waitFor?: string;
}

export interface Challenge {
  id: string;
  title: string;
  prompt: string;
  /** What to look for afterwards. */
  notice: string;
  /** Signal that marks the challenge as tried (or, with `hints`, as explored). */
  doneOn?: string;
  /**
   * Optional guided mode (Level 1 Experiment 01): three hints revealed one at a time (direction, concept,
   * reasoning). With hints, the status reads Not explored / In progress / Explored, `notice` is the discovery shown
   * with the explanation, and `doneOn` must be a signal for the intended interaction itself, not for any slider move.
   */
  hints?: [string, string, string];
  /** Signal that marks a guided challenge as in progress: the learner has started on the relevant control. */
  startedOn?: string;
  /** A question to think about, shown once the challenge is explored. */
  reflection?: string;
}

export interface QuestionOption {
  text: string;
  correct?: boolean;
  /** Why this answer is right or wrong. It must stay true whatever the learner has set. */
  feedback: string;
}

export interface Question {
  id: string;
  kind: 'choice' | 'predict' | 'scenario' | 'challenge';
  prompt: string;
  options: QuestionOption[];
}

/**
 * The shape every lesson experiment shares, whatever its level (Level 2 reuses it: ADR-087). `Level1Experiment`
 * narrows the id to Level 1's four.
 */
export type LessonExperiment = Omit<Level1Experiment, 'id'> & { id: string };

export interface Level1Experiment {
  id: Level1Id;
  title: string;
  short: string;
  description: string;
  minutes: string;
  concept: string;
  objectives: string[];
  outcomes: string[];
  /** Headings over the two lists; the shared ones ("In this experiment you will", …) when omitted. */
  objectivesHeading?: string;
  outcomesHeading?: string;
  primer: { intro: string; terms: PrimerTerm[] };
  tour: TourStep[];
  challenges: Challenge[];
  questions: Question[];
}

/** The AND truth table, taken from experiment 1 of the curriculum (the single neuron). */
export const AND_TABLE = (() => {
  const d = experimentById('single-neuron').dataset;
  if (d.kind !== 'points') throw new Error('single-neuron dataset changed shape');
  return { xs: d.xs, ys: d.ys.map((y) => y[0]) };
})();

export type GateName = 'AND' | 'OR' | 'NOT' | 'XOR';
export const GATES: Record<GateName, { inputs: 1 | 2; xs: number[][]; ys: number[]; description: string }> = {
  AND: {
    inputs: 2,
    xs: AND_TABLE.xs,
    ys: AND_TABLE.ys,
    description: 'outputs 1 only when both inputs are 1',
  },
  OR: {
    inputs: 2,
    xs: AND_TABLE.xs,
    ys: [0, 1, 1, 1],
    description: 'outputs 1 when at least one input is 1',
  },
  NOT: { inputs: 1, xs: [[0], [1]], ys: [1, 0], description: 'outputs the opposite of its one input' },
  XOR: {
    inputs: 2,
    xs: AND_TABLE.xs,
    ys: [0, 1, 1, 0],
    description: 'outputs 1 when exactly one input is 1',
  },
};

/** Experiment 01's starting settings. */
export const EXP01_DEFAULTS = {
  x: [1, 0.5],
  w: [0.8, -0.4],
  b: 0.1,
  activation: 'sigmoid' as 'step' | Activation,
};

/** Experiment 02's starting settings: a perceptron that does not yet implement any gate. */
export const EXP02_DEFAULTS = { gate: 'AND' as GateName, w: [0.5, 0.5], b: 0 };

/** Experiment 03: a fixed 2-2-1 network that separates XOR only when its hidden layer is non-linear. */
export const EXP03_XOR_NET = {
  hidden: { W: [1, 1, 1, 1], b: [0, -1] },
  output: { W: [1, -2], b: [-0.5] },
};

/**
 * Experiment 04's starting configuration: experiment 7's XOR network (4 tanh hidden units, sigmoid output,
 * cross-entropy, learning rate 1, seed 3, 150 epochs), with mini-batches of 2 so an epoch visibly has more than one
 * batch. With these settings all 10 of seeds 1–10 reach 100 % on XOR (checked by tests/unit/level1-engine.test.ts).
 */
export const EXP04_DEFAULTS: TrainConfig = (() => {
  const base = experimentById('xor-mlp').config;
  return { ...base, batchSize: 2, boundaryGrid: 32 };
})();

export const EXP04_LIMITS = {
  hiddenLayers: [1, 2, 3],
  units: [1, 2, 3, 4, 6, 8],
  activations: ['tanh', 'relu', 'sigmoid'] as Activation[],
  learningRates: [0.1, 1, 10],
  batchSizes: [1, 2, 4],
  epochs: [50, 150, 300],
};

export const LEVEL1 = {
  title: 'Level 1 — Beginner: Neural Network Foundations',
  tagline:
    'Discover how artificial neurons work, how neural networks make decisions, and why multiple layers and nonlinear transformations are important.',
  minutes: '45–65 minutes',
  understand: [
    'what an artificial neuron computes from its inputs, weights and bias',
    'how a single neuron can make a yes-or-no decision, and where that stops working',
    'why a network needs a nonlinear step between its layers',
    'how a network learns from examples, and how to inspect a real record of that learning',
  ],
};

export const LEVEL1_EXPERIMENTS: Level1Experiment[] = [
  {
    id: '01',
    title: 'Inside a Neuron',
    short: 'See how a neuron combines its inputs and then responds.',
    description:
      'An artificial neuron takes a few numbers in and gives one number out. Change the inputs, the weights and the bias, and watch each step of the calculation change.',
    minutes: '10–15 min',
    concept: 'Weighted sum and activation',
    objectivesHeading: 'What you will learn',
    objectives: [
      'How a neuron combines multiple inputs using weights and a bias to calculate a value.',
      'How changing an input, weight, or bias affects the neuron’s calculation.',
      'How activation functions such as Step and Sigmoid transform the calculated value into an output.',
    ],
    outcomesHeading: 'By the end, you should understand',
    outcomes: [
      'How weights influence the contribution of each input.',
      'Why a neuron uses a bias and how it affects the calculation.',
      'How activation functions influence the neuron’s output.',
    ],
    primer: {
      intro: 'Four words to start. Each one appears in the diagram below.',
      terms: [
        {
          term: 'Input',
          meaning: 'A number the neuron receives, such as a measurement or a value from another neuron.',
          role: 'input',
        },
        {
          term: 'Weight',
          meaning:
            'A value that determines how strongly an input influences the neuron’s calculation. The neuron multiplies each input by its corresponding weight.',
          role: 'weight',
        },
        {
          term: 'Bias',
          meaning:
            'An additional value added to the weighted inputs before the activation function is applied. It allows the neuron to adjust its calculation independently of the input values.',
          role: 'bias',
        },
        {
          term: 'Activation function',
          meaning: 'A mathematical rule that transforms the weighted sum into the neuron’s final output.',
        },
      ],
    },
    tour: [
      {
        target: 'neuron-diagram',
        title: 'One neuron, left to right',
        text: 'Inputs on the left are multiplied by their weights and added up with the bias in the combine step. The activation function turns that sum into the output on the right. Point at or tap any part to see what it does.',
      },
      {
        target: 'control-x1',
        title: 'Change an input',
        text: 'The weighted sum z changes with it. How much it changes depends on that input’s weight.',
        doThis: 'Move the slider for input x₁.',
        waitFor: 'input-changed',
      },
      {
        target: 'control-w1',
        title: 'Switch a connection off',
        text: 'A weight of 0 means the input no longer counts at all. The connection turns grey and dotted.',
        doThis: 'Set weight w₁ to 0.',
        waitFor: 'weight-zero',
      },
      {
        target: 'control-b',
        title: 'Shift with the bias',
        text: 'The bias moves z up or down by the same amount, whatever the inputs are.',
        doThis: 'Change the bias.',
        waitFor: 'bias-changed',
      },
      {
        target: 'activation-picker',
        title: 'Choose how the neuron responds',
        text: 'The same z can give a different output. Step gives only 0 or 1; Sigmoid gives a value in between. Watch the marker move on the graph.',
        doThis: 'Choose Step.',
        waitFor: 'activation:step',
      },
      {
        target: 'breakdown',
        title: 'Every number, step by step',
        text: 'The calculation shows each multiplication and addition the engine performed, then the activation, with your current values.',
        doThis: 'Open “Show the calculation”.',
        waitFor: 'breakdown-open',
      },
    ],
    challenges: [
      {
        id: 'raise',
        title: 'Raise one input',
        prompt: 'Increase x₂ while its weight is negative.',
        notice: 'Increasing an input with a negative weight decreases the weighted sum.',
        startedOn: 'x2-changed',
        doneOn: 'x2-raised-negative-weight',
        hints: [
          'Look at the sign of the weight connected to x₂.',
          'A negative weight means that increasing its input makes its contribution to the weighted sum more negative.',
          'Calculate how x₂ × w₂ changes when x₂ increases. What happens to the total weighted sum?',
        ],
        reflection: 'Did increasing the input increase or decrease the weighted sum?',
      },
      {
        id: 'zero',
        title: 'Silence a connection',
        prompt: 'Set a weight to 0, then move its input.',
        notice:
          'An input with a zero weight contributes nothing to the weighted sum, regardless of its value.',
        startedOn: 'weight-zero',
        doneOn: 'zero-weight-input-moved',
        hints: [
          'Look at how the input contributes to the weighted sum.',
          'Every input is multiplied by its corresponding weight.',
          'What happens to a multiplication result when one of its values is zero?',
        ],
        reflection: 'When you moved the input, did the weighted sum change at all?',
      },
      {
        id: 'flip',
        title: 'Flip a weight',
        prompt: 'Make a positive weight negative.',
        notice: 'Changing the sign of a weight reverses how its input influences the weighted sum.',
        startedOn: 'weight-changed',
        doneOn: 'weight-flipped',
        hints: [
          'Compare the contribution of the same input before and after changing the weight.',
          'A positive weight and a negative weight influence the weighted sum in opposite directions.',
          'Calculate the input-weight product using both signs and compare the results.',
        ],
        reflection: 'Before the flip, did this input push the weighted sum up or down? And after?',
      },
      {
        id: 'bias',
        title: 'Push with the bias',
        prompt: 'With Step selected, change only the bias until the output changes from 0 to 1.',
        notice: 'The bias shifts the weighted sum and can change whether the neuron activates.',
        startedOn: 'step-bias-changed',
        doneOn: 'step-bias-0-to-1',
        hints: [
          'Keep the inputs and weights unchanged. Only the bias should change.',
          'The bias is added to the weighted sum before the activation function is applied.',
          'For the Step function used here, the output changes when the weighted sum reaches or exceeds zero.',
        ],
        reflection: 'What was the weighted sum z at the moment the output changed from 0 to 1?',
      },
      {
        id: 'compare',
        title: 'Step against Sigmoid',
        prompt: 'Make z negative, then switch between Step and Sigmoid.',
        notice: 'Different activation functions can produce different outputs from the same weighted sum.',
        startedOn: 'z-negative',
        doneOn: 'activation:compare',
        hints: [
          'Observe the output while keeping the weighted sum negative.',
          'Different activation functions handle negative inputs differently.',
          'Step gives exactly 0 for any negative weighted sum. Sigmoid gives a value greater than 0 but less than 0.5.',
        ],
        reflection:
          'With the same negative z, why does Sigmoid give a small positive number while Step gives 0?',
      },
    ],
    questions: [
      {
        id: 'n-stages',
        kind: 'choice',
        prompt: 'A neuron works in two stages. What does the first stage produce?',
        options: [
          {
            text: 'The weighted sum z: each input times its weight, added up, plus the bias',
            correct: true,
            feedback:
              'Right. The neuron first combines its inputs into z, and only then applies the activation function.',
          },
          {
            text: 'The output a',
            feedback:
              'Not yet. The output comes from the second stage, when the activation function is applied to z.',
          },
          {
            text: 'A new set of weights',
            feedback: 'No. Working out an output never changes the weights. The weights stay exactly as set.',
          },
        ],
      },
      {
        id: 'n-zero',
        kind: 'scenario',
        prompt: 'You set weight w₁ to 0. Then you change input x₁ from 0 to 5. What happens to z?',
        options: [
          {
            text: 'Nothing: z stays the same',
            correct: true,
            feedback: 'Right. x₁ is multiplied by w₁ = 0, so it adds 0 to z whatever its value.',
          },
          {
            text: 'z goes up by 5',
            feedback: 'That would be true if w₁ were 1. With w₁ = 0, x₁ contributes 0 × x₁ = 0.',
          },
          {
            text: 'z becomes 0',
            feedback: 'No. Only x₁’s contribution becomes 0. The other input and the bias still count.',
          },
        ],
      },
      {
        id: 'n-step',
        kind: 'choice',
        prompt: 'Which activation function can only give 0 or 1?',
        options: [
          {
            text: 'Step',
            correct: true,
            feedback: 'Right. Step outputs 1 when z is at least 0 and 0 otherwise.',
          },
          {
            text: 'Sigmoid',
            feedback:
              'Sigmoid gives any value between 0 and 1, such as 0.73. It never reaches exactly 0 or 1.',
          },
          {
            text: 'Both of them',
            feedback:
              'Only Step. Sigmoid can come very close to 0 or 1, but its output is always strictly between them.',
          },
        ],
      },
    ],
  },
  {
    id: '02',
    title: 'Perceptrons and Logic Gates',
    short: 'Use one neuron to make yes-or-no decisions.',
    description:
      'A perceptron is a neuron that answers yes (1) or no (0). Set its weights and bias by hand so that it behaves like the logic gates AND, OR and NOT. Then try XOR.',
    minutes: '10–15 min',
    concept: 'Decision boundary',
    objectivesHeading: 'What you will learn',
    objectives: [
      'How a perceptron uses weights, bias, and a threshold to make a binary decision.',
      'How to adjust weights and bias to reproduce the behaviour of AND, OR, and NOT gates.',
      'How a decision boundary separates inputs that produce different outputs.',
    ],
    outcomesHeading: 'By the end, you should understand',
    outcomes: [
      'How weights and bias affect a perceptron’s decisions.',
      'What a decision boundary represents.',
      'Why a single perceptron cannot correctly represent XOR.',
    ],
    primer: {
      intro: 'The neuron from Experiment 01, used to make a yes-or-no decision.',
      terms: [
        {
          term: 'Perceptron',
          meaning:
            'A perceptron is a simple artificial neuron that makes a yes-or-no decision. It combines its inputs using weights and a bias, then produces an output of either 0 or 1 based on a threshold.',
        },
        {
          term: 'Threshold',
          meaning:
            'The threshold determines when the perceptron’s output changes from 0 to 1. In this experiment, the output is 1 when the weighted sum reaches or exceeds zero; otherwise, it is 0.',
          role: 'bias',
        },
        {
          term: 'Class',
          meaning:
            'A class represents the category assigned to an input. In this experiment, there are two possible classes: 0 and 1.',
        },
        {
          term: 'Truth table',
          meaning:
            'A truth table lists every possible combination of inputs and the expected output for a particular logic gate.',
          role: 'input',
        },
      ],
    },
    tour: [
      {
        target: 'gate-picker',
        title: 'Pick a target',
        text: 'Each gate has a truth table: the answers the perceptron should give. Start with AND.',
      },
      {
        target: 'truth-table',
        title: 'Check every row',
        text: 'Each row shows what the perceptron outputs for one input combination, and whether that matches the gate’s target. Choose a row to see its calculation.',
      },
      {
        target: 'boundary',
        title: 'The decision boundary',
        text: 'The line is where the weighted sum z reaches 0. Inputs in the shaded region give output 1. Changing a weight or the bias moves the line.',
        doThis: 'Change the bias and watch the line move.',
        waitFor: 'bias-changed',
      },
      {
        target: 'perceptron-controls',
        title: 'Make it an AND gate',
        text: 'Find weights and a bias that get all four rows right.',
        doThis: 'Get every row of AND correct.',
        waitFor: 'all-correct:AND',
      },
      {
        target: 'gate-picker',
        title: 'Now try XOR',
        text: 'XOR produces 1 when the two inputs are different. Try to get all four rows right.',
        doThis: 'Choose XOR.',
        waitFor: 'gate:XOR',
      },
    ],
    challenges: [
      {
        id: 'or',
        title: 'Build OR',
        prompt: 'Find settings that make all four OR rows correct.',
        notice:
          'The bias can shift the decision boundary so that more input combinations produce an output of 1.',
        startedOn: 'gate:OR',
        doneOn: 'built:OR',
        hints: [
          'Compare the OR truth table with the AND truth table.',
          'Both gates can use the same positive weights. What happens if you change the bias?',
          'Try weights of 0.5 and 0.5, then adjust the bias so that all combinations except (0,0) produce 1.',
        ],
        reflection: 'How did changing the bias affect which inputs produced 1?',
      },
      {
        id: 'not',
        title: 'Build NOT',
        prompt: 'NOT has one input. Make 0 become 1 and 1 become 0.',
        notice: 'A negative weight allows the perceptron to reverse the influence of its input.',
        startedOn: 'gate:NOT',
        doneOn: 'built:NOT',
        hints: [
          'Think about what should happen when the input increases.',
          'The output must decrease as the input increases. Consider using a negative weight.',
          'Try a negative weight and adjust the bias so that input 0 produces 1 and input 1 produces 0.',
        ],
        reflection: 'Why did a negative weight help reverse the output?',
      },
      {
        id: 'rotate',
        title: 'Turn the line',
        prompt: 'Keep the bias fixed and change only one weight.',
        notice: 'Changing weights can change the orientation of the decision boundary.',
        startedOn: 'weight-changed',
        doneOn: 'line-turned',
        hints: [
          'Observe the decision boundary before changing the weight.',
          'The weights determine how the inputs contribute to the weighted sum.',
          'Changing a weight changes the relationship between the two input dimensions, which can change the orientation of the decision boundary.',
        ],
        reflection: 'What changed when you adjusted the weight?',
      },
      {
        id: 'xor',
        title: 'Fight XOR',
        prompt: 'Try at least five different settings for XOR.',
        notice:
          'A single perceptron cannot correctly represent XOR because the required separation cannot be achieved with one straight decision boundary.',
        startedOn: 'gate:XOR',
        doneOn: 'xor-attempts',
        hints: [
          'Observe which points need to be classified as 1 and which need to be classified as 0.',
          'Consider whether one straight line can separate these two groups.',
          'Try drawing a line that separates both positive examples from both negative examples. Notice why one straight line cannot satisfy all four combinations.',
        ],
        reflection: 'Why could you not find a setting that correctly classified all four combinations?',
      },
    ],
    questions: [
      {
        id: 'p-rule',
        kind: 'choice',
        prompt: 'In this experiment, when does the perceptron output 1?',
        options: [
          {
            text: 'When its weighted sum z is at least 0',
            correct: true,
            feedback:
              'Right. That is the threshold rule: the output is 1 when z ≥ 0 (including z exactly 0), and 0 when z < 0. The decision boundary is the line where z = 0.',
          },
          {
            text: 'When both inputs are 1',
            feedback:
              'Not quite. That is what the AND gate expects, not the perceptron’s rule. The perceptron outputs 1 whenever its weighted sum z is at least 0; it behaves like AND only when its weights and bias are set that way.',
          },
          {
            text: 'When its weights are positive',
            feedback:
              'Not quite. The weights only decide how z is formed. The output is 1 whenever z itself is at least 0, whatever the signs of the weights.',
          },
        ],
      },
      {
        id: 'p-bias',
        kind: 'scenario',
        prompt:
          'You make the bias much more negative and leave the weights alone. What happens to the region that outputs 1?',
        options: [
          {
            text: 'It grows',
            feedback:
              'Not quite. The bias is added to every weighted sum, so a more negative bias lowers z for every input. Fewer inputs then reach z ≥ 0, so the output-1 region shrinks.',
          },
          {
            text: 'It shrinks: every z drops by the same amount, so fewer inputs reach the threshold',
            correct: true,
            feedback:
              'Right. Lowering the bias lowers z for every input by the same amount, so fewer inputs reach z ≥ 0. The boundary slides; with the weights unchanged, it does not turn.',
          },
          {
            text: 'It turns around',
            feedback:
              'Not quite. The bias shifts the boundary without changing its direction; turning it takes a change of the weights. A more negative bias lowers every z, so the output-1 region shrinks.',
          },
        ],
      },
      {
        id: 'p-xor',
        kind: 'choice',
        prompt: 'Why can no setting of one perceptron get all four XOR rows right?',
        options: [
          {
            text: 'Its decision boundary is one straight line, and no straight line puts (0,1) and (1,0) on one side with (0,0) and (1,1) on the other',
            correct: true,
            feedback:
              'Right. A single perceptron separates its two classes with one straight line, and XOR’s two classes sit on opposite corners of the square. Experiment 03 shows what it takes.',
          },
          {
            text: 'The weights would need to be very large',
            feedback:
              'Not quite. Larger weights only make the same kind of straight line steeper or flatter. The problem is that XOR’s 1s, (0,1) and (1,0), and its 0s, (0,0) and (1,1), cannot be split by any one straight line.',
          },
          {
            text: 'XOR has too few examples',
            feedback:
              'Not quite. Four examples are enough for AND and OR. The problem is how XOR’s two classes are arranged: no single straight line separates (0,1) and (1,0) from (0,0) and (1,1).',
          },
        ],
      },
    ],
  },
  {
    id: '03',
    title: 'Linear vs Nonlinear Transformations',
    short: 'Find out why stacking layers is not enough on its own.',
    description:
      'A layer of neurons moves, stretches and turns its inputs. Here you watch what one layer, then two, does to a set of points. Then you add one small nonlinear step and solve XOR.',
    minutes: '10–15 min',
    concept: 'Nonlinearity',
    objectivesHeading: 'What you will learn',
    objectives: [
      'How a layer changes the position and arrangement of points.',
      'Why combining two linear or affine layers produces the same result as one equivalent layer.',
      'How a nonlinear activation changes the arrangement of points and allows a network to separate XOR.',
    ],
    outcomesHeading: 'By the end, you should understand',
    outcomes: [
      'Why adding more linear layers alone does not make a network more powerful.',
      'What a nonlinear activation does to the values inside a network.',
      'How a network with a nonlinear hidden layer can solve XOR.',
    ],
    primer: {
      intro: 'Three ideas. You will see each one happen to real points.',
      terms: [
        {
          term: 'Linear transformation',
          meaning:
            'A transformation that changes the position, orientation, or scale of points using operations such as stretching, rotating, and shifting. Straight lines remain straight, and parallel lines remain parallel.',
          role: 'weight',
        },
        {
          term: 'Nonlinear transformation',
          meaning:
            'A transformation that can change the arrangement of points in ways that a linear transformation cannot. ReLU is one example: it changes negative values to zero while leaving positive values unchanged.',
          role: 'bias',
        },
        {
          term: 'Linearly separable',
          meaning:
            'Two groups of points are linearly separable when a single straight line can divide them without placing points from one group on the wrong side.',
          role: 'input',
        },
      ],
    },
    tour: [
      {
        target: 'transform-presets',
        title: 'One linear layer',
        text: 'Each preset sets the layer’s weights and biases. The engine moves every point and every grid line.',
        doThis: 'Pick a preset.',
        waitFor: 'transform-preset',
      },
      {
        target: 'two-layers',
        title: 'Two layers in a row',
        text: 'The middle picture is after layer 1, the next one after layer 2. The grid lines are still straight and evenly spaced.',
        doThis: 'Press “Find the single layer that does the same”.',
        waitFor: 'layers-combined',
      },
      {
        target: 'xor-linear',
        title: 'XOR with one straight line',
        text: 'This is the problem from Experiment 02 again.',
        doThis: 'Move a weight or the bias.',
        waitFor: 'xor-linear-changed',
      },
      {
        target: 'nonlinear-toggle',
        title: 'Add a nonlinear step',
        text: 'The same network, the same weights. Only the hidden layer’s activation changes.',
        doThis: 'Switch ReLU on.',
        waitFor: 'nonlinear:on',
      },
    ],
    challenges: [
      {
        id: 'flatten',
        title: 'Squash the plane',
        prompt: 'In Part 1, open the weight controls and make both rows of weights equal.',
        notice:
          'The points collapse onto a line, losing information about their original two-dimensional arrangement.',
        startedOn: 'transform-custom',
        doneOn: 'plane-squashed',
        hints: [
          'Look at the two rows of weights in the controls.',
          'Each row determines how the original inputs contribute to a new coordinate.',
          'Try making the corresponding weights in both rows equal and observe what happens to the point arrangement.',
        ],
        reflection: 'Why did the points collapse onto a line?',
      },
      {
        id: 'compose',
        title: 'Compose two layers',
        prompt: 'In Part 2, choose two different transformations and combine them.',
        notice: 'Two linear or affine layers can be represented by one equivalent layer.',
        startedOn: 'layer-preset-changed',
        doneOn: 'layers-combined-different',
        hints: [
          'Observe the output of Layer 1 before changing Layer 2.',
          'Layer 2 receives the already transformed points.',
          'Try finding one transformation that produces the same final result as both layers combined.',
        ],
        reflection: 'Why could one layer reproduce the combined result?',
      },
      {
        id: 'hidden',
        title: 'Look inside',
        prompt:
          'In Part 4, enable ReLU and observe where the four XOR points move. Point at a point in either graph to find it in the other.',
        notice: 'The nonlinear activation changes the representation of the points.',
        startedOn: 'nonlinear:on',
        doneOn: 'hidden-inspected',
        hints: [
          'Compare the hidden-space graph before and after enabling ReLU.',
          'ReLU treats negative and positive values differently.',
          'Look for points that move to zero and observe how the overall arrangement changes.',
        ],
        reflection: 'What changed when ReLU was enabled?',
      },
      {
        id: 'break',
        title: 'Break the solution',
        prompt: 'With ReLU enabled, change a hidden bias.',
        notice: 'The hidden representation and final classification depend on the hidden neurons’ biases.',
        startedOn: 'hidden-changed-relu',
        doneOn: 'xor-solution-broken',
        hints: [
          'Observe the positions of the hidden-space points before changing the bias.',
          'A bias changes the value produced by a hidden neuron.',
          'Observe how changing it moves the hidden-space points and affects the output neuron’s classification.',
        ],
        reflection: 'How did changing the hidden bias affect the final classification?',
      },
    ],
    questions: [
      {
        id: 'l-compose',
        kind: 'choice',
        prompt: 'Two linear layers, one after the other, with no activation between them, can do…',
        options: [
          {
            text: 'exactly what one linear layer can do, and nothing more',
            correct: true,
            feedback:
              'Right. Combining two layers of weights and biases gives just another set of weights and biases. In Part 2, one equivalent layer produced the same picture as both layers together.',
          },
          {
            text: 'twice as much as one layer',
            feedback:
              'Not quite. The two layers combine into one set of weights and biases, so together they can only stretch, turn, shear and shift, like one layer. Part 2 found that single equivalent layer.',
          },
          {
            text: 'anything, if the layers are wide enough',
            feedback:
              'Not quite. Width does not help either: without a nonlinear step between them, the layers still combine into one linear (affine) layer, as Part 2 showed.',
          },
        ],
      },
      {
        id: 'l-grid',
        kind: 'scenario',
        prompt: 'You apply any linear layer to a square grid. What happens to the grid lines?',
        options: [
          {
            text: 'They stay straight, and parallel lines stay parallel',
            correct: true,
            feedback:
              'Right, for every choice of weights and biases. In Part 1 every preset moved, stretched or slanted the grid, but never bent it.',
          },
          {
            text: 'They can bend into curves',
            feedback:
              'Not quite. A layer of weights and biases only stretches, turns, shears and shifts, so straight lines stay straight, as every preset in Part 1 showed. Bending needs a nonlinear step such as ReLU.',
          },
          {
            text: 'They always stay exactly the same',
            feedback:
              'Not quite. The grid does change: it can be stretched, turned, sheared and shifted, as in Part 1. What stays the same is that lines remain straight and parallel lines remain parallel.',
          },
        ],
      },
      {
        id: 'l-fix',
        kind: 'choice',
        prompt: 'Which change lets a network separate XOR?',
        options: [
          {
            text: 'Adding a nonlinear activation between the layers',
            correct: true,
            feedback:
              'Right. In Part 4, ReLU changed where the hidden layer put the four points, so the output neuron’s one straight line could split them.',
          },
          {
            text: 'Adding more linear layers',
            feedback:
              'Not quite. However many linear layers you stack, they act as one (Part 2), and one straight line cannot split XOR (Part 3). A nonlinear activation between the layers is what helps.',
          },
          {
            text: 'Using larger weights',
            feedback:
              'Not quite. Larger weights in a linear network still give one straight boundary, which cannot split XOR (Part 3). A nonlinear activation between the layers is what helps.',
          },
        ],
      },
    ],
  },
  {
    id: '04',
    title: 'Multilayer Perceptron: From Architecture to Training Trace',
    short: 'Build a network, train it for real, and inspect what happened.',
    description:
      'Neurons connected in layers form a network. Build one, let it learn XOR from examples, and then step through the record of that training, forwards and backwards, down to single calculations.',
    minutes: '20–30 min',
    concept: 'Training and the execution trace',
    objectivesHeading: 'What you will learn',
    objectives: [
      'How neurons are connected to form a network.',
      'How a network uses examples to make predictions.',
      'How the network measures its prediction errors.',
      'How training adjusts the numbers inside the network.',
      'How to inspect the actual calculations performed during training.',
    ],
    outcomesHeading: 'By the end, you should understand',
    outcomes: [
      'What happens when information passes through a network.',
      'Why weights and biases need to change during training.',
      'What loss, learning rate, batch, and epoch mean.',
      'How a real training run can be inspected from its overall progress down to individual operations.',
    ],
    primer: {
      intro: 'Four ideas, each shown in the network below.',
      terms: [
        {
          term: 'Layer',
          meaning:
            'A layer is a group of neurons that process information together. The output of one layer becomes the input to the next layer.',
          role: 'input',
        },
        {
          term: 'Parameters',
          meaning:
            'Parameters are the weights and biases inside a network. They are the numbers that determine how the network processes information. Training changes these numbers to improve predictions.',
          role: 'bias',
        },
        {
          term: 'Training',
          meaning:
            'Training is the process of showing a network examples, checking its predictions against the correct answers, and adjusting its parameters so that future predictions become more accurate.',
        },
        {
          term: 'Prediction',
          meaning: 'A prediction is the answer produced by the network for a given input.',
        },
      ],
    },
    tour: [
      {
        target: 'key-network',
        title: 'One network, start to finish',
        text: 'Inputs (blue) flow through the hidden layer (purple) to the output (grey). The amber connections carry the weights.',
      },
      {
        target: 'architecture',
        title: 'The network you will train',
        text: 'Choose a layer to see what it does, or a connection to see its weight.',
        doThis: 'Choose a connection.',
        waitFor: 'edge-picked',
      },
      {
        target: 'learning-loop',
        title: 'One learning step, for real',
        text: 'The engine runs one real training step on (0, 1). Step through it.',
        doThis: 'Press “Next step” until the end of the loop.',
        waitFor: 'loop-complete',
      },
      {
        target: 'train-button',
        title: 'Train it for real',
        text: 'The engine trains on all four examples, epoch after epoch, and records every calculation.',
        doThis: 'Press “Train the network”.',
        waitFor: 'trained',
      },
      {
        target: 'trace-epochs',
        title: 'The record, one epoch at a time',
        text: 'Each bar is one epoch, a pass through all four examples. Its height is that epoch’s loss.',
        doThis: 'Select an epoch.',
        waitFor: 'epoch-selected',
      },
      {
        target: 'trace-stepper',
        title: 'Move through the run',
        text: 'Step forwards or backwards. Every value you see is read from the record at that point.',
        doThis: 'Press Next.',
        waitFor: 'stepped',
      },
    ],
    challenges: [
      {
        id: 'tiny',
        title: 'Too small a network',
        prompt:
          'Objective: train a network with one hidden neuron and compare it with the recommended network. Why: to see whether the network’s size limits what it can learn.',
        notice:
          'Network architecture and capacity can affect which patterns a network can learn. Compare the two rows of “Runs so far”: the result is whatever the engine recorded, not a rule.',
        startedOn: 'arch:units-1',
        doneOn: 'small-compared',
        hints: [
          'Open “Change the network” in Part 1 and choose 1 neuron, then train. Also train the recommended network.',
          'One hidden neuron can only build one new value from the two inputs. XOR needs the network to combine the inputs in more than one way.',
          'Compare the final loss and the number correct in “Runs so far”. If the small network does worse, think about why one hidden value may not be enough to separate the XOR examples.',
        ],
        reflection: 'Did one hidden neuron learn XOR as well as four? What might limit it?',
      },
      {
        id: 'lr',
        title: 'Too large a step',
        prompt:
          'Objective: train with learning rate 10 and look at the loss curve. Why: to see what overly large updates do.',
        notice: 'Excessively large parameter updates can make training unstable.',
        startedOn: 'train:lr-10',
        doneOn: 'trained:lr-10',
        hints: [
          'In Part 3, set the learning rate to 10, then train in Part 4.',
          'The learning rate multiplies every step. A large rate means large jumps in every weight and bias.',
          'Compare the loss curve with the recommended run. Look for a curve that jumps, rises, or flattens high instead of falling steadily.',
        ],
        reflection: 'Why does a larger learning rate not make the network learn faster here?',
      },
      {
        id: 'batch',
        title: 'One example at a time',
        prompt:
          'Objective: train with batch size 1 and open one epoch in the record. Why: to see how batch size changes the number of updates.',
        notice:
          'Each example causes an individual parameter update: four updates per epoch instead of one or two.',
        startedOn: 'trained:batch-1',
        doneOn: 'batch1-epoch-opened',
        hints: [
          'Set the batch size to 1 in Part 3, train, then select an epoch bar in the record.',
          'There is one parameter update per batch.',
          'Count the batches inside the epoch. With batch size 1, how many updates happen before the epoch ends? Compare with batch size 4.',
        ],
        reflection: 'How many updates did one epoch contain, and why?',
      },
      {
        id: 'compare',
        title: 'Watch a weight change',
        prompt:
          'Objective: in “Follow one weight”, choose a connection and go to its next update. Why: to see training change a real number.',
        notice:
          'Training changes the network’s parameters: the record shows the exact value before and after.',
        startedOn: 'weight-followed',
        doneOn: 'weight-update-seen',
        hints: [
          'After training, find “Follow one weight through an update” in Part 4 and choose a connection.',
          'Each update moves a weight by − learning rate × its average gradient.',
          'Check that “after” equals “before” plus the step, and notice which way the weight moved.',
        ],
        reflection: 'Which way did the weight move, and what decided that direction?',
      },
      {
        id: 'ops',
        title: 'Down to the operations',
        prompt:
          'Objective: set the detail to “Individual calculations” and step to one forward or backward calculation. Why: to see what a network really does.',
        notice:
          'The network’s behaviour is produced by a sequence of individual calculations, not by an unexplained black box.',
        startedOn: 'detail:operation',
        doneOn: 'op-inspected',
        hints: [
          'In the record, choose “Individual calculations”, set the step size to “Calculation”, and press Next a few times.',
          'Forward calculations multiply, add a bias and apply an activation; backward ones work out gradients.',
          'Read “What is happening” and “Where this happens in your network” for one step, and match its inputs to its result.',
        ],
        reflection: 'Which calculation did you inspect, and what did it use as its inputs?',
      },
    ],
    questions: [
      {
        id: 'm-epoch',
        kind: 'choice',
        prompt: 'What is an epoch?',
        options: [
          {
            text: 'One complete pass through all the training examples',
            correct: true,
            feedback: 'Right. Within one epoch every training example is used once (four XOR examples here).',
          },
          {
            text: 'One group of examples processed together',
            feedback:
              'Not quite: that is a batch. An epoch is one complete pass through all the training examples, and it can contain several batches.',
          },
          {
            text: 'One adjustment of the parameters',
            feedback:
              'Not quite: that is an update, and there is one per batch. An epoch is one complete pass through all the training examples, so it can contain several updates.',
          },
        ],
      },
      {
        id: 'm-lr',
        kind: 'scenario',
        prompt:
          'Two runs are identical except for the learning rate. With 1 the loss falls steadily; with 10 it jumps up and then stays high. What is the best explanation?',
        options: [
          {
            text: 'With 10 each update is so large that the network overshoots instead of settling',
            correct: true,
            feedback:
              'Right. The learning rate sets the size of every update. Too large, and the parameters jump past good values (as in Part 3’s comparison).',
          },
          {
            text: 'With 10 the network processes ten times as many examples',
            feedback:
              'Not quite: the number of examples per update is the batch size. The learning rate only sets how large each update is, and too large an update overshoots.',
          },
          {
            text: 'A larger learning rate always learns faster, so this must be a bug',
            feedback:
              'Not quite: a larger learning rate is not automatically better. Each update gets larger, and past a point the network overshoots, which is what this curve shows.',
          },
        ],
      },
      {
        id: 'm-loss',
        kind: 'scenario',
        prompt:
          'For an example whose correct answer is 0, network A predicts 0.9 and network B predicts 0.1. Which has the larger loss for this example?',
        options: [
          {
            text: 'Network A, which predicts 0.9',
            correct: true,
            feedback:
              'Right. 0.9 is further from the target 0, and the loss measures how far the prediction is from the correct answer.',
          },
          {
            text: 'Network B, which predicts 0.1',
            feedback:
              'Not quite: 0.1 is closer to the correct answer 0, so its loss is smaller. Network A, at 0.9, is further away and has the larger loss.',
          },
          {
            text: 'They are equal, because both are 0.1 away from 0 or 1',
            feedback:
              'Not quite: the loss compares the prediction with this example’s correct answer, 0. Network B is 0.1 away from it and network A is 0.9 away, so A’s loss is larger.',
          },
        ],
      },
      {
        id: 'm-curve',
        kind: 'scenario',
        prompt:
          'A training chart shows the loss after each epoch: it starts at 0.69, falls quickly over the first 40 epochs, then flattens out near 0.01. What does this tell you?',
        options: [
          {
            text: 'The network’s predictions improved quickly at first, then it was already close to the correct answers',
            correct: true,
            feedback:
              'Right. A falling loss means predictions moved closer to the targets; once it is near 0, there is little left to improve.',
          },
          {
            text: 'Training stopped working after epoch 40',
            feedback:
              'Not quite: the loss is near 0.01, so the predictions are already very close to the correct answers. A flat curve near zero means little is left to improve, not that training broke.',
          },
          {
            text: 'The loss going down means the network is getting worse',
            feedback:
              'Not quite: a smaller loss means the predictions are closer to the correct answers. This curve shows the network improving and then settling.',
          },
        ],
      },
      {
        id: 'm-loop',
        kind: 'choice',
        prompt: 'Which order describes one step of training?',
        options: [
          {
            text: 'Predict → measure the loss → work out the gradients (backward) → update the parameters',
            correct: true,
            feedback:
              'Right. The forward pass gives a prediction, the loss measures its error, backpropagation finds each parameter’s gradient, and the update changes the parameters, as in Part 2’s step.',
          },
          {
            text: 'Update the parameters → predict → measure the loss',
            feedback:
              'Not quite: the network needs a prediction and its loss first, to know how to change. The order is predict, measure the loss, work out the gradients, then update.',
          },
          {
            text: 'Measure the loss → predict → update the parameters',
            feedback:
              'Not quite: the loss compares a prediction with the correct answer, so the prediction must come first. The order is predict, measure the loss, work out the gradients, then update.',
          },
        ],
      },
    ],
  },
];

/** The consolidated assessment at the end of Level 1: fixed questions, one or two per experiment. */
export const LEVEL1_ASSESSMENT: (Question & { from: Level1Id })[] = [
  {
    from: '01',
    id: 'a-neuron',
    kind: 'predict',
    prompt: 'A neuron has inputs 2 and 3, weights 1 and 0, and bias −1. What is its weighted sum z?',
    options: [
      { text: '1', correct: true, feedback: 'Right: 2 × 1 + 3 × 0 − 1 = 1.' },
      { text: '4', feedback: 'That forgets that x₂’s weight is 0: 3 × 0 adds nothing.' },
      { text: '5', feedback: 'That adds the inputs without their weights and without the bias.' },
    ],
  },
  {
    from: '01',
    id: 'a-relu',
    kind: 'choice',
    prompt: 'What does ReLU output when z is −2?',
    options: [
      { text: '0', correct: true, feedback: 'Right. ReLU sets every negative z to 0.' },
      { text: '−2', feedback: 'That is what a linear (identity) activation would give.' },
      { text: '2', feedback: 'ReLU does not flip the sign. It replaces negative values with 0.' },
    ],
  },
  {
    from: '02',
    id: 'a-boundary',
    kind: 'choice',
    prompt: 'What is a perceptron’s decision boundary?',
    options: [
      {
        text: 'The line of inputs where its weighted sum plus bias is exactly at the threshold',
        correct: true,
        feedback: 'Right. On one side it outputs 1, on the other 0.',
      },
      {
        text: 'The largest input it accepts',
        feedback: 'No. It is a line through the input space, not a limit.',
      },
      {
        text: 'The set of inputs it gets wrong',
        feedback: 'No. The boundary exists whether or not the answers are right.',
      },
    ],
  },
  {
    from: '02',
    id: 'a-separable',
    kind: 'scenario',
    prompt: 'Which of these gates can a single perceptron NOT implement?',
    options: [
      { text: 'XOR', correct: true, feedback: 'Right. XOR’s classes are not linearly separable.' },
      { text: 'AND', feedback: 'AND is linearly separable: one line puts (1,1) alone on one side.' },
      { text: 'NOT', feedback: 'NOT is one input with a negative weight. It is easy for a perceptron.' },
    ],
  },
  {
    from: '03',
    id: 'a-linear',
    kind: 'choice',
    prompt: 'Why do networks put a nonlinear activation between layers?',
    options: [
      {
        text: 'Without it, any stack of layers acts like a single linear layer',
        correct: true,
        feedback: 'Right. The nonlinear step is what lets more layers represent more.',
      },
      {
        text: 'It makes training faster',
        feedback: 'That is not its main purpose. Its purpose is expressive power.',
      },
      { text: 'It keeps the weights small', feedback: 'No. Activations act on values, not on weights.' },
    ],
  },
  {
    from: '04',
    id: 'a-batch',
    kind: 'predict',
    prompt: 'There are 8 training examples and the batch size is 4. How many batches are in one epoch?',
    options: [
      {
        text: '2',
        correct: true,
        feedback: 'Right: 8 examples in groups of 4 make 2 batches, and so 2 updates per epoch.',
      },
      { text: '4', feedback: 'That is the size of each batch, not the number of batches.' },
      { text: '32', feedback: 'That multiplies instead of dividing.' },
    ],
  },
  {
    from: '04',
    id: 'a-training',
    kind: 'choice',
    prompt: 'Which sentence describes training?',
    options: [
      {
        text: 'Adjusting the parameters, using examples, so that predictions improve',
        correct: true,
        feedback: 'Right. That is the loop you watched in Experiment 04.',
      },
      {
        text: 'Choosing the number of layers',
        feedback: 'That is designing the architecture, which happens before training.',
      },
      {
        text: 'Running the network on one input to see its answer',
        feedback: 'That is a prediction (the forward pass). Training also compares and adjusts.',
      },
    ],
  },
  {
    from: '04',
    id: 'a-trace',
    kind: 'choice',
    prompt: 'What is the training trace you explored in Experiment 04?',
    options: [
      {
        text: 'A record of every operation the engine performed during that run, which you can step through in both directions',
        correct: true,
        feedback: 'Right. Every value you inspected was read from that record.',
      },
      {
        text: 'An animation showing roughly what a network does',
        feedback:
          'No. Nothing in it is drawn by hand. Each step is a recorded operation with its real values.',
      },
      {
        text: 'A summary of the final accuracy only',
        feedback: 'It holds much more: every forward and backward step and every update, for every example.',
      },
    ],
  },
];

export const level1ById = (id: string): Level1Experiment | undefined =>
  LEVEL1_EXPERIMENTS.find((e) => e.id === id);

/**
 * When each technical term may first appear in Level 1 (task §1: "introduce each term at the moment it becomes
 * necessary"). `tests/unit/level1-vocabulary.test.ts` renders every Level 1 experiment and fails if a page uses a
 * term scheduled for a later experiment. Terms marked 'later' belong to Levels 2+ and never appear in Level 1.
 */
export const LEVEL1_TERMS: { label: string; pattern: RegExp; from: Level1Id | 'later' }[] = [
  { label: 'perceptron', pattern: /\bperceptrons?\b/i, from: '02' },
  { label: 'threshold', pattern: /\bthreshold\b/i, from: '02' },
  { label: 'decision boundary', pattern: /\bdecision boundar/i, from: '02' },
  { label: 'truth table', pattern: /\btruth tables?\b/i, from: '02' },
  { label: 'linearly separable', pattern: /\blinear(ly)? separab/i, from: '02' },
  { label: 'affine', pattern: /\baffine\b/i, from: '03' },
  { label: 'layer', pattern: /\blayers?\b/i, from: '03' },
  { label: 'hidden layer', pattern: /\bhidden\b/i, from: '03' },
  { label: 'nonlinear', pattern: /\bnon-?linear/i, from: '03' },
  { label: 'training', pattern: /\btrain(ing|ed|s)?\b/i, from: '04' },
  { label: 'loss', pattern: /\bloss(es)?\b/i, from: '04' },
  { label: 'learning rate', pattern: /\blearning rates?\b/i, from: '04' },
  { label: 'epoch', pattern: /\bepochs?\b/i, from: '04' },
  { label: 'batch', pattern: /\bbatch(es)?\b/i, from: '04' },
  { label: 'parameter', pattern: /\bparameters?\b/i, from: '04' },
  { label: 'trace', pattern: /\btraces?\b/i, from: '04' },
  { label: 'cross-entropy', pattern: /\bcross-entropy\b/i, from: '04' },
  { label: 'gradient', pattern: /\bgradients?\b/i, from: '04' },
  { label: 'derivative', pattern: /\bderivatives?\b/i, from: 'later' },
  { label: 'back-propagation', pattern: /\bback-?propagat/i, from: '04' },
  { label: 'chain rule', pattern: /\bchain rule\b/i, from: 'later' },
  { label: 'tensor', pattern: /\btensors?\b/i, from: 'later' },
  { label: 'softmax', pattern: /\bsoftmax\b/i, from: 'later' },
  { label: 'convolution', pattern: /\bconvol/i, from: 'later' },
  { label: 'granularity', pattern: /\bgranularit/i, from: 'later' },
  { label: 'optimiser', pattern: /\boptimi[sz]er\b/i, from: 'later' },
];
