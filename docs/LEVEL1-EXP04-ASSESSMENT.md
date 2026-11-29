# Level 1, Experiment 04: assessment map (ADR-108)

This document is for a pre-test and post-test study around Experiment 04 (Multilayer Perceptron: From Architecture to Training Trace). It maps every learning objective to:
- the parts of the experiment that teach it;
- the knowledge-check questions in the app that test it (ids from `src/experiments/level1.ts`);
- an **equivalent variant** with the same outcome and different wording and numbers, for use in a separate pre-test or post-test.

The app collects nothing:
- There is no account and no backend.
- The optional reflection stays on the page unless the learner copies it.
- The System Usability Scale (SUS) belongs to the study as a whole, after the application, not to this experiment.

The questions test understanding rather than interface labels: no question names a button or panel.

## Objectives, where they are taught, and the questions

| # | Learning outcome | Taught in | In-app question | Kind |
|---|---|---|---|---|
| O1 | What input, hidden and output layers do; what connections carry | Key Ideas (illustration), Part 1 | — (variant V1) | recall |
| O2 | What weights and biases are; counting parameters | Part 1 (one neuron, parameter arithmetic) | — (variants V2a, V2b) | application |
| O3 | Prediction versus target; what loss measures | Part 2 (one real step, loss demo) | `m-loss` | interpretation |
| O4 | How training changes parameters (gradient, update) | Part 2 (steps 5–6), Part 4 (follow one weight) | `m-loop` | application |
| O5 | What the learning rate controls | Part 2 (real steps), Part 3 (loss curves) | `m-lr` | interpretation |
| O6 | Epoch versus batch; updates per epoch | Part 2 (epoch, batch), Part 3 (flow) | `m-epoch`, `m-live-batches` | recall, application |
| O7 | Reading a loss curve | Part 3, Part 4 (progress chart) | `m-curve`, `m-live-run` | interpretation |
| O8 | Forward and backward passes; what a training trace records | Part 4 (three levels, explained calculations) | — (variant V8) | interpretation |
| O9 | Connecting a recorded calculation to a neuron or parameter | Part 4 (linked network, weight follower) | — (variant V9) | application |

## Equivalent variants (same outcome, different surface)

Each variant has one correct answer (✓). The distractors are common misconceptions.

**V1 (O1).** In a network with 3 inputs, one hidden layer of 5 neurons and 1 output, which layer produces the network’s final answer?
- (✓) The output layer.
- The hidden layer, because it does the work.
- The input layer, because the answer depends on the inputs.

**V2a (O2).** A hidden layer receives 3 inputs and has 5 neurons. How many parameters (weights and biases) does it have?
- (✓) 5 × (3 + 1) = 20.
- 15: one weight per connection only.
- 8: one per neuron and one per input.

**V2b (O2).** What does a neuron’s bias do?
- (✓) It shifts the neuron’s calculated value, whatever the inputs are.
- It decides how strongly one particular input counts.
- It is the neuron’s final output.

**V3 (O3, variant of `m-loss`).** The correct answer for an example is 1. Network A predicts 0.2 and network B predicts 0.7. Which has the smaller loss for this example?
- (✓) Network B.
- Network A.
- They are equal.

**V4 (O4, variant of `m-loop`).** Put one training step in order: (a) update the parameters, (b) measure the loss, (c) make a prediction, (d) work out the gradients.
- (✓) c, b, d, a.
- a, c, b, d.
- b, c, d, a.

**V5 (O5, variant of `m-lr`).** You double the learning rate. What changes in each update?
- (✓) Each parameter moves twice as far for the same gradient.
- Twice as many examples are used per update.
- The network gets twice as many neurons.

**V6 (O6, variant of `m-epoch` and `m-live-batches`).** A dataset has 8 examples and the batch size is 2. How many parameter updates happen in one epoch?
- (✓) 4.
- 8.
- 2.

**V7 (O7, variant of `m-curve`).** A loss curve falls for 20 epochs, then rises steadily for the rest of the run. What is the most reasonable reading?
- (✓) Training stopped improving the predictions and then made them worse. A learning rate that is too large is one possible cause.
- The network has finished learning, because the curve changed direction.
- Rising loss means the predictions are getting closer to the correct answers.

**V8 (O8).** During the backward pass of one example, what is being calculated?
- (✓) How each parameter contributed to the prediction error: its gradient.
- The network’s prediction for the next example.
- New random starting values for the weights.

**V9 (O9).** A recorded step reads “gradient of each weight in layer 2”. Which part of the network does it concern?
- (✓) The connections (weights) into layer 2.
- The inputs of the network.
- The biases of layer 1.

## Qualitative prompts

At the end of Part 4 the page offers two optional, private questions:
- “What part of training is still unclear to you?”
- “Which visualization helped you understand how a network learns?”

The answers are not saved or sent. The learner can copy them for a study’s own collection form.
