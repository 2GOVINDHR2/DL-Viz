# Final Curriculum Experiment — Build and Train Your Own Neural Network

The experiment is at `#/learning/build-a-network`, linked as "Build" in the main navigation. The decision record is ADR-136 in `docs/DECISIONS.md`. Screenshots are in `reports/final-experiment/{light,dark}/`.

## What the learner does

1. **Chooses a pattern.** The options are Two groups, XOR, Circles and Two moons. The points appear at once:
   - group A as blue circles, group B as orange squares;
   - a one-line description of the pattern below.
2. **Builds the network.**
   - Controls: "Add a layer", "−" / "+" neurons per layer, and "Remove" for a layer.
   - Zero hidden layers is allowed.
   - A small diagram redraws immediately.
   - At a limit the button looks disabled. Pressing it explains why, in plain words.
3. **Trains it.**
   - One Train button. It becomes Stop while running and Continue after a stop.
   - "Start a new experiment" gives a fresh network.
4. **Watches the boundary.**
   - The large chart shows the network's predicted regions, stronger where it is more certain, with the boundary line between them.
   - It is visible before training: the random network's first guess.
   - It updates while training. Points on the wrong side are ringed in red.
   - One sentence under the chart says what is happening and how training ended.
5. **Experiments again.**
   - Changing the dataset or the network always starts a fresh network with new random connections and a new initial boundary.
   - "More training options" (collapsed) offers Smaller / Balanced / Larger adjustments, and Continue training after a stop.

The page uses none of these terms: epoch, optimiser, batch, learning rate, initialisation. A test checks this.

## Engine use

- **Training.** Everything runs on the engine's own `TrainingSession`:
  - the network is tanh hidden layers and a sigmoid output, with binary cross-entropy and Adam;
  - each update is a full-batch pass of real per-example forward and backward passes.
- **Boundary.** It is the engine's `predict` over a grid, contoured at ½.
- **No mocks.** Nothing is simulated or precomputed.
- **Engine change.** The only addition is a seeded `moons()` generator in `core/engine/datasets.ts`.

## Limits and responsiveness

| Hidden layers | Weights + biases | ms per update (engine) |
|---|---|---|
| [4] | 17 | ~2.5 |
| [8,8] | 105 | ~4 |
| [16,16,16] | 609 | ~15 |
| [32,32,32,32] | 3297 | ~25 |
| [32 × 5] | 4353 | ~42 |

- **Limits.** At most 5 hidden layers, 32 neurons per layer, and 3400 weights and biases in total.
- **Pacing.** Training is time-sliced in animation frames:
  - 1 update per frame at first, so the boundary can be watched forming;
  - then more per frame, within a 12 ms budget;
  - costly grid redraws get their own frame.
- **Measured with the largest allowed network (4 × 32), in the browser:**
  - median frame about 20 ms;
  - occasional frames up to about 70–100 ms, probably garbage-collection pauses in the engine;
  - Stop responds within one frame.

## Stopping rule

| Outcome | Condition | What the page says |
|---|---|---|
| Learned | All points correct for 30 consecutive updates | "The network has learned to separate these groups." |
| Stopped improving | 250 updates with no 1 % loss drop and no fewer wrong points | "The network has stopped improving…", or "is still struggling with N points" when 3 or fewer remain, plus a hint (add a layer, or more neurons) |
| Safety limit | 4000 updates | "The network is still struggling to separate some of the points, though it was still improving…", with Continue training |

The rule never stops at a fixed count while progress continues. A unit test feeds it steadily improving results, and only the safety limit ends that run.

## Results from real runs (balanced adjustment size, seed 1)

| Network | Two groups | XOR | Circles | Two moons |
|---|---|---|---|---|
| no hidden layer | learned | stopped (59 wrong) | stopped (45 wrong) | stopped (17 wrong) |
| [2] | learned | learned | stopped (16 wrong) | stopped (18 wrong) |
| [4] | learned | learned | learned | learned |
| [8,8] | learned | learned | learned | learned |
| [32 × 4] | learned | learned | learned | learned |

The contrast the experiment is built around holds: the dataset sets the pattern, and the architecture sets what shapes the boundary can take.

- **Larger** adjustments learn faster: XOR [4] in 45 updates against 97 with Smaller.
- **Smaller** adjustments can stall: circles [4] stopped with 1 point left.

## Tests (actual results)

**New unit tests: `tests/unit/final-experiment.test.ts`, 18 passed.** They cover:
- datasets: balanced groups, inside the drawn square, patterns as named, moons seeded;
- the parameter count and limits;
- that the engine's parameter shapes equal the built network;
- that a fresh seed gives a fresh network;
- that updates lower the loss;
- that the grid agrees with the point predictions;
- that the step size changes training and resumes the same network;
- each outcome in the table above;
- the stopping rule itself.

**New e2e tests: `tests/e2e/final-experiment.spec.ts`, 9 passed (Chromium).**
- At every stage the page is compared with an independent engine replay (same dataset, network, seed and update count).
- The misclassified points must match exactly. The boundary must match within 2 segments, because browser and Node floating-point maths can differ in the last digits.
- Stages covered:
  - the initial page;
  - dataset switches and builder changes;
  - XOR with no hidden layer (stops improving), then one hidden layer (learns);
  - circles and moons with 2 neurons (stuck), then 8 (learned);
  - stop, continue and a new experiment.
- Also covered:
  - the options: collapsed by default, Larger beats Smaller, and continue after stopping;
  - responsiveness with the largest network;
  - axe in light and dark with no violations;
  - side-by-side layout without overflow at 1920, 1440, 1366, 1280 and 1024 px.

**Updated:** the `tests/e2e/stripped.ts` reachable list and the nav assertion in `stripped-ui.spec.ts`.

**Regression:**
- eslint, tsc and prettier clean;
- vitest 95 files, 1276 tests, all passed;
- full Chromium Playwright: 207 passed, 7 skipped, 1 failed. The failure was the Stage 1 check that the navigation fits on one row at 1024 px; the new nav link had wrapped it. Fixed by labelling the link "Build" (full title on hover) and spacing the links slightly closer below 1200 px.
- After the fix, every spec that measures the navigation (Stage 1, Stage 3, page 2.3, orientation and Experiment 01 layout, Experiment 03 layout, stripped UI), plus a11y and this experiment's spec, was rerun: 75 passed, 2 skipped (stripped pages).

## Limitations

- The points are fixed per dataset: the generators are seeded. Only the network's starting connections change between experiments.
- The largest networks train at roughly 40 updates per second. That is slower to watch, but they reach their outcome in well under a minute.
- The measure is training points only. There is no held-out test set, since generalisation is outside this experiment's scope.
