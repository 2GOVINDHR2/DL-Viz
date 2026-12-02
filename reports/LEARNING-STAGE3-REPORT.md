# Stage 3 · Weight Updates and Observing Learning, and the Training Lab — report

Decision record: ADR-129.
- Slides: `#/learning/how-networks-learn/stage-3/1` to `/14`.
- Lab: `#/learning/training-lab`.
- Screenshots: 1440 px wide, in `reports/learning-stage3/light` and `/dark`.

## 1. Repository audit

| Question | Finding |
|---|---|
| Does the engine support gradient-descent updates? | **Yes.** `TrainingSession.runBatch` (`src/core/engine/session.ts`) runs, for each example, a forward pass, the loss and a backward pass, averages the gradients and applies the optimiser. SGD is Δ = −η·g. It records each parameter's value before, gradient, step and value after. Stages 1–2 used it only through `probe`, at η = 0. |
| Are weights and biases both trainable? | **Yes.** Every `L{k}.W` and `L{k}.b` is updated; weight decay, when set, applies to weights only. The 2–2–2–1 network has 15 parameters: 10 weights and 5 biases (H1, H2, G1, G2, Out). |
| Are gradients recalculated after every update? | **Yes.** Each batch runs a new forward and backward pass from the current parameters. |
| Can training repeat over many iterations? | **Yes.** It repeats epochs; with batch size = dataset size, one epoch = one iteration. |
| Can runs keep independent states? | **Yes.** Each session owns its parameters, optimiser state and random-number state. |
| Can runs start from identical conditions? | **Yes.** `initialParams` sets the starting values exactly, and random starts are fixed by a seed. |
| Can the learning rate change without a separate computation path? | **Yes.** A session can resume from its own `checkpoint()` with a new configuration (the same mechanism the trace explorer uses). |
| What can be reused? | The Stage 2 network (`START_NETS.n2221`), the houses, `traceHouse`/`traceAll` (engine probes), the `LayeredNet` drawing, Stage 2's `forwardMath`, the passage shell, `Guide`, `Closing`, and Level 3's `RunsChart` (several series, colour and dash, log axis, a table of every value). |
| What was missing? | A thin, isolated wrapper that steps the engine and records each iteration in the network's own shape (`train.ts`). The engine itself was not changed. |

## 2. Engine capabilities and extensions

**`src/learn/learning/train.ts`**
- **`Trainer`:** one engine session per run.
  - `step()`: one full-batch iteration, returning the engine's record (parameters before and after, gradients, predictions, loss before and after).
  - `run(n)`, `params()`, `predictions()`.
  - `setLr()`: resumes from the run's checkpoint with a new rate.
  - `diverged`: set when a value stops being finite.
- **Data:** `housesData()` (all three houses, or one) and `engineData()` (the engine's generators, two inputs and one target).
- **Starting points:** `randomStart()` (the engine's initialiser for a seed).
- **Helpers:** `paramRefs()`, `valueOf()`, `withParam()` (trying a value on a copy) and `compareRates()`.

**`src/learn/learning/lab.ts`:** the lab's datasets, starting points and presets that are known to train well.

**`RunsChart` (Level 3) gained optional props.** The defaults are unchanged, so the Level 3 pages look the same.
- `start0`: iteration 0 is the start.
- `marks`: points where the learning rate changed.
- `wide`
- `fit`: a linear axis spanning the data, for parameter trajectories.
- Log axes now show at most about six labelled decades, with 1e±k labels.

**Isolation.** Stage 3 never changes the network shared with Stages 1–2: every run owns a copy, and a browser test confirms the shared network is unchanged after using the lab. Finished experiments are computed once per session and kept: the comparison, the extra runs, the one-step runs and the reference run.

## 3. The sections

| # | Slide | What it does |
|---|---|---|
| **Section 1** | | **From gradients to weight updates** (100 m² house, as in Stage 2) |
| 1 | Changing one weight | w G1→Out: choose 84, 87, 89, 91, 93 or 96 (no slider). Original and modified w, ŷ and L side by side, plus Δŷ = Δw·a_G1. The network shows the modified copy. A plot of L at every value tried. |
| 2 | What the gradient says | Two weights, ∂L/∂w = +3.253 (G1→Out) and −92.961 (A→H2). For each: the loss along the weight from 33 engine runs, the tangent, and a table of predicted ΔL ≈ ∂L/∂w·Δw against the engine's actual ΔL for six changes. A sign rule for each. |
| 3 | Deriving the update rule | Four lines revealed one at a time: w_new = w_old + Δw → ΔL ≈ ∂L/∂w·Δw → Δw = −η∂L/∂w ⇒ ΔL ≈ −η(∂L/∂w)² ≤ 0 → the boxed rule. A table of symbols. A worked example at η = 0.0001: predicted ΔL −0.001058, engine −0.001058. |
| **Section 2** | | **Understanding gradient descent** |
| 4 | From one weight to all parameters | θ_new = θ_old − η∇θL; θ and ∇θL, all 15 values in one table; why biases are trained (∂z/∂b = 1). |
| 5 | The gradient vector | The network and a 15-row table (value, ∂L/∂θ, θ − η∂L/∂θ), linked both ways: a connection selects a weight, a neuron selects a bias, a row selects the network element. |
| 6 | One complete step | Seven phases: initial parameters, forward, loss, backpropagation, updates, new forward, new loss and gradients. Start, pause, resume, back, next phase, restart. L goes from 10.078 to 0.053, and every gradient shrinks. |
| 7 | After the update | Before and after for all 15 parameters, ŷ and L, at η = 0.0001 (L falls) and η = 0.0005 (the same direction, too long a step: L rises to 121.3), with why. |
| **Section 3** | | **Experimenting with learning rates** (three houses from here on) |
| 8 | Three learning rates, one start | "Run the three experiments" runs them one after another (η = 0.00002, 0.0002, 0.0004; 200 iterations; the same start, data, loss and model). The loss curves on a log axis. Inspect an iteration: each run's L and ŷ. A collapsed "Weight trajectory" panel: choose one parameter (on the network), see its value in each run and a table at the start, the chosen iteration and the last. |
| 9 | What the learning rate does | From the runs' own numbers: mean step size, L at the start and after 200, iterations where L rose (0, 0, 103), largest L, and a reading generated from those numbers. Short explanations of a small rate, a large rate (overshoot, oscillation), divergence, and zero gradient (local minimum, saddle point, plateau). Two more engine runs: η = 0.002 (L jumps to 1411.5 and settles at 205.56, the targets' variance; ‖∇L‖ = 0.0008; every house predicted 61.67, a plateau) and Stage 1's neuron at η = 0.00005 (L 19 → 2.6×10¹² in 40 iterations, divergence). |
| 10 | Changing the learning rate while training | One run: Start, Pause, Resume, Step, Reset; five rates to choose from at any time. Rate changes are marked on the loss chart and listed. A collapsed trajectory and the parameter table. The network shows the current parameters and the last update's numbers. |
| **Section 4** | | **Training the complete network** |
| 11 | Training the complete network | One run (three houses, η = 0.0002), each iteration in five phases: forward (house picker, layer equations), loss (each house's ℓ, then L), backpropagation (∂ℓ/∂ŷ per house; the selected parameter's gradient as the mean of the three), updates (all 15), next iteration (L before → after). Start, pause, resume, next phase, finish iteration, run 10 more. Earlier and later iterations can be inspected without losing the run. A loss chart with the inspected iteration marked. |
| **Section 5** | | **Observing learning** (one reference run, η = 0.0002, iterations 0–600; continued to 1000 for one fact) |
| 12 | Loss reduction | The loss curve and a table at 0, 1, 10, 50, 100, 300 and 600. What the run shows: L fell on 600 of 600 iterations; how unevenly (the fastest 50 iterations against the slowest); "not always": the same run continued past 600 rises again from about iteration 960 (959 in Chromium; 966 in Node.js — see the correction below). Why a low training loss is not generalisation. |
| 13 | Parameter evolution | A selected parameter (network) at chosen iterations: value, gradient, −η·gradient. A fitted trajectory. The sum of 600 updates equals the total change. How its gradient's size changed (computed). The three parameters that moved most. |
| 14 | Prediction improvement | Bars of predictions against targets at a chosen iteration; a table of y, ŷ at 0, ŷ at k, (ŷ − y)² and L. For one house: θ → ŷ → (ŷ − y)². The five-step chain. The Stage 3 closing, with a link to the Training Lab. |

## 4. The learning-rate comparison and live experiments

- **Same conditions.** The three runs differ only in η; a unit test checks that their first records are identical.
- **Chosen from engine sweeps.** Over 200 iterations:
  - 0.00002: 11.174 → 4.371, never rising;
  - 0.0002: → 1.927, never rising;
  - 0.0004: → 20.632, rising on 103 iterations.
- **No claims from the rate.** The slides never call a run "divergent" because of its rate. The three runs do not diverge, and the slide says so: divergence is shown by a run that genuinely diverges (Stage 1's neuron), and the flat region by a run that genuinely reaches one.
- **Live changes.** A change resumes the run's own engine session, so finished iterations are unchanged. A test checks that a live change gives exactly the values of a separate run with the same changes.

## 5. Training the complete network

Slide 11 runs the engine one iteration at a time; each phase shows that iteration's computations.
- **Per-house values** (forward values, ℓ, ∂ℓ/∂ŷ, the per-house gradients) come from an engine probe of the iteration's starting parameters.
- **Means and updates** come from the iteration record.
- **The network** shows the forward pass of the parameters it draws (before or after the update) and the three-house loss.
- **Inspecting** an earlier iteration does not stop or reset the run.
- **Difference from Section 2:** Section 2 shows one step on one house; Section 4 shows repetition on the dataset.

## 6. Observing learning

One reference run serves all three slides, so loss, parameters and predictions describe the same training.
- **Iterations 0–600:** L falls at every iteration (11.174 → 0.342) and every house's prediction moves closer to its target.
- **Continued to 1000:** the same η starts to overshoot from about iteration 960 (959 in Chromium, where the slide computes it; 966 in Node.js). The loss slide reports this, so "loss reduction" is not presented as always smooth.

## 7. The Training Lab

- **Where it sits.** A separate route and page with its own entry in the main navigation ("Training Lab"). It is not a passage or section of Stage 3, has no guided sequence, and the stage bar is shown only for orientation.
- **Choices.**
  - Data: houses (3), XOR (4), two clusters (40), noisy XOR (40), circles (60).
  - Start: Stage 2's values, or the engine's random initialiser with seed 1, 2 or 3.
  - Nine learning rates, which can be changed during a run.
  - Train/Pause/Resume, Step, +100 iterations, Reset, and a speed of 1, 5 or 20 iterations per tick.
  - "Keep this run" keeps up to four loss curves for comparison.
- **Displays:** the loss chart (with rate-change marks and kept runs), a trajectory of the selected parameter, the network with its current parameters, the last update's numbers, a 15-row table of values, latest gradients and changes, and the predictions for the first 10 examples.
- **Settings that train well.** These are checked by a unit test, because many combinations do not learn within 1000 iterations (XOR from seed 1, for instance, stays on a plateau at L ≈ 0.25):
  - houses · Stage 2 · 0.0002;
  - two clusters · seed 1 · 0.5;
  - XOR · seed 2 · 0.5;
  - noisy XOR · seed 2 · 0.5;
  - circles · seed 3 · 0.5.

## 8. Mathematical validation (unit tests)

**`learning-stage3-train.test.ts` (8 tests)**
- **Iteration against probes:** an iteration's predictions, loss and gradients equal an independent engine probe of its starting parameters (the gradients are the mean of the per-house probe gradients).
- **Exact updates:** every parameter's update is exactly before + (−η·gradient).
- **Fresh gradients:** the next iteration starts from the updated parameters, and its gradients equal a probe of them (and differ from the previous ones).
- **Learning-rate changes:** a change affects only later updates, and equals a fresh run from that point.
- **Isolation:** identical runs give identical histories; the shared network is never changed.
- **One house:** the step at η = 0.0001 lowers the loss; at 0.0005 it raises it.
- **Datasets:** the engine datasets have two inputs and a 0/1 target.

**`learning-stage3-claims.test.ts` (13 tests)**
- **Section 3:** the small and moderate rates never rise, and the moderate ends lowest; the large rate rises and ends above its start.
- **The flat region:** ‖∇‖ < 0.01, every prediction within 0.1 of the mean target, and L > 200.
- **Divergence:** the neuron's loss exceeds 10⁹ after 40 iterations.
- **The reference run:** it never rises in the first 600 iterations and rises again before 1000; the sum of the updates equals the total change for all 15 parameters; every house's prediction improves.
- **Lab presets:** all five train well, without diverging.

**Results:** typecheck, lint and format pass; 1242 unit tests passed in 94 files.

## 9. Browser tests and manual validation

**`tests/e2e/learning-stage3.spec.ts`: 18 tests, all passed.**
- **Navigation:** 14 passages, `/15` is not found, and the Training Lab is reached from the main navigation and is not a passage.
- **Slides 1–3:** each slide's numbers are compared with an independent engine computation in the test (`traceHouse` of the modified copy, the gradient table for both signs, the worked example).
- **Slides 5–7:** the gradient table against a `Trainer` step; selection both ways (connection → row, row → connection, row → neuron, neuron → row).
- **Slide 6:** the phases, start/pause/resume (the paused phase holds for 3.2 s) and restart; the new parameters, loss and gradients.
- **Slide 7:** both rates.
- **Slides 8–9:** loss at iteration 50 for each run, the trajectory table, the count of rises, the reading, and the two extra runs.
- **Slide 10:** a rate change after 3 iterations equals a `Trainer` with the same change; the change is listed; reset.
- **Slide 11:** loss, the mean gradient and an update at iteration 1; 12 iterations run; inspecting iteration 11 keeps the run; play/pause.
- **Slides 12–14:** loss checkpoints, the "rose again" fact, a parameter at 100, the sum of updates, the predictions at 600, and the link to the lab.
- **Training Lab:**
  - the XOR preset, 100 iterations, a rate change, then 100 more, equal to a `Trainer` with the same changes (loss, the four predictions and all 15 parameters);
  - kept run, dataset switch and reset;
  - the shared network unchanged afterwards (Stage 3's slide 1 still shows the original loss).
- **Accessibility:** axe (WCAG 2.1 AA) on all 14 slides and the lab after interaction, in light and dark themes.
- **Layout:** no overflow or clipped control at 1920, 1440, 1366, 1280 and 1024 px.

**Updated specs:** Stage 1's navigation now expects Stage 3 as a link; Stage 2's last slide links to Stage 3; the stripped-UI navigation includes "Training Lab".

**Full Chromium suite:** 203 passed, 7 skipped, 0 failed (9.3 min).

**Manual check** (screenshots of every slide and the lab, in light and dark themes, read one by one). Problems found and fixed:
- **Slide 2:** Δw values had too many decimals (−0.060000).
- **Slide 4:** the θ and ∇θL columns were misaligned (now one table).
- **Slide 6:** "∂L/∂w = ∂L/∂z·a · ∂L/∂b = ∂L/∂z" read as one product (now two equations).
- **Slide 9:**
  - the uppercase labels turned η and θ into Η and Θ (now words);
  - the divergence chart's 12 decades of labels overlapped (`RunsChart` now thins them).
- **Slide 11:** the network showed one house's ℓ as "L", and the updated weights beside the old forward values (it now shows the forward pass of the drawn parameters and the three-house L).
- **Slide 13:**
  - the trajectory was a flat line on an axis starting at 0 (`fit`);
  - the text claimed the gradient always shrinks (it is now computed: for w G1→Out it changes sign and grows before it shrinks).
- **Section 5:** I first assumed the reference run kept falling. Running it to 1000 iterations showed it rising again from about iteration 960; the slides now show iterations 0–600 and report the rise.
- **Lab:** my first trial (XOR from seed 1) sits on a plateau; verified presets were added.
- **Labels:** parameter names in titles read "G1-Out" (now "w G1→Out").

## 10. Limitations

- **Page length.** Most slides scroll at 1440×900. The network and the main control are at the top; tables and collapsed panels are below.
- **Overlapping labels.** The weight labels of the two crossing connections between the hidden layers overlap on the network drawings (also in Stage 2).
- **Formulas** are monospaced text with sub- and superscripts, not typeset mathematics.
- **Main-thread runs.** Training runs on the main thread: the networks are tiny, and the comparison runs one after another, yielding to the page between runs. The lab caps a run at 1000 iterations, and every chart's table lists every value.
- **Generalisation** is explained, not demonstrated: the experiment has no held-out house.
- **Section 4's slide** runs at most 400 iterations; Section 3's live run at most 600.
- **"Local minimum" and "saddle point"** are defined, but not shown in a run: the flat region is identified as a plateau (∇ ≈ 0 with a high L), not classified further, and the slide says the gradient alone cannot tell these apart.

## Correction (ADR-130)

This report first gave iteration 966 as the first rise of the reference run, and 34 rises. Those figures came from running the engine in Node.js. The slide computes the run in the learner's browser, and in Chromium the first rise is at iteration **959**, with 40 rises.

The cause is the platform's `Math.exp`, which differs in the last bit between Node.js and Chromium for about 10% of inputs (measured on 200,000 values). Up to iteration 600 the two agree to every digit shown. Near iteration 960 the run is on an unstable edge, where such differences grow.

The slide's text, its checkpoints and its new chart of iterations 600–1000 all come from the same stored history, so they agree with each other. The unit test checks only that a rise occurs between iterations 600 and 1000, which holds on both platforms.
