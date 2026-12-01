# Future Work

Things worth building that are out of scope for this project (see B3 non-goals).

- Recurrent and attention-based architectures (explicit non-goal).
- GPU execution via WebGPU for larger CNNs.
- An R port of `analysis/analysis.py` for reviewers who prefer R.
- A delayed retention test (e.g. two weeks) in addition to the immediate post-test.
- Editing convolutional architectures in the Structure View (P5 edits cover dense hidden layers only; ADR-019).
- **Lower peak memory for CNNs:** the remaining allocator high-water mark comes from the per-example tensors the trace records (ADR-035). Options are float32 storage for cached trace tensors, or streaming generation with a smaller cache; both must preserve the float64 evidence.
- **Activation-function exploration (planned curriculum addition, ADR-119):** a later page, after gradient-based parameter updates have been taught. Learners try Step, ReLU, Sigmoid and Tanh in a small network and observe its actual outputs and its decision boundary, generated from the network over a grid. Page 2.3 deliberately introduces the four functions without this experiment.
- **How Neural Networks Learn, Stages 2 and 3 (planned, ADR-120):** both extend Stage 1's experiment (`src/learn/learning/experiment.ts`): the same three houses, the same neuron (price = w · area + b) and the same shared parameter state.
  - **Stage 2, gradients and backpropagation:** how w and b influence the predictions and the MSE; gradients as sensitivities; the chain rule; the backward pass through the computational graph; numerical gradients from the network's actual values. The engine run already records the backward instructions, in `probe`'s `backward` field.
  - **Stage 3, weight updates and observing learning:** learning rate, gradient descent, and updates written through `setParams`. Repeated predictions and loss calculations show the network improving.
