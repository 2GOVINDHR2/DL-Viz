# Stage 3 redesign: Weight Updates and Observing Learning (ADR-131)

Stage 3 now has six slides in three sections instead of fourteen in five. The Training Lab, the engine, `train.ts` and Stages 1–2 are unchanged. Screenshots of every slide in both themes are in `reports/learning-stage3-redesign/{light,dark}/`.

## 1. How the 14 slides were replaced

- The old slide modules, `s3-section1.tsx` to `s3-section5.tsx` (about 3,400 lines), were deleted. None of their components was carried over.
- The new stage was built from the six learning objectives. Each slide has:
  - one question;
  - one network-centred visual;
  - at most one equation;
  - a short reading computed from the engine's numbers.
- Long tables are collapsed by default. Every choice is a predefined button; there are no sliders.
- `Stage3.tsx` now lists three sections and six passages, and the router allows six (`/stage-3/7` is "not found").

## 2. The six-slide curriculum

| # | Section | Slide | What the learner does / sees |
|---|---|---|---|
| 1 | Updating network parameters | Why do parameters need updating? | Sets w G1→Out (starting value 90) to 84, 88, 89, 91 or 96, or back to the original. The network, all three predictions (bars against targets and the original) and the MSE update. Some values lower L and some raise it. |
| 2 | Updating network parameters | How does gradient descent update parameters? | The boxed rule w_new = w_old − η ∂L/∂w, with its parts labelled. A loss curve for w R→H1 shows the tangent (the gradient) and the update step. The rule is substituted with the engine's numbers. "Before / Apply the update to all 15 parameters" shows the network with each connection's change; the table gives predictions and L before and after. |
| 3 | Understanding learning rates | The effect of learning rate | One update from the same start at small, suitable and too-large η. The loss along −∇θL (engine probes) shows the same direction with three step lengths: short, useful, and past the low point. Also shown: L after each update and the network after the selected update. |
| 4 | Understanding learning rates | Why does choosing the learning rate matter? | Three independent 200-iteration runs on one log-scale chart. A table gives start→end L and the number of rises for each run, with a reading computed from each run's own losses. The terms *too slow*, *overshooting*, *oscillation* and *divergence* are defined; the last is marked "not reached in these runs". A collapsed panel shows the network each run ends with. |
| 5 | Watching a network learn | Watch the network learn | Pick a rate and press Start, Pause, Resume or Reset. The engine runs one iteration per tick, up to 200. The network, prediction bars (against the start) and the loss curve update live. Each rate keeps its own run. Selecting a connection or neuron (optional) shows its latest update as an equation. |
| 6 | Watching a network learn | Compare learning outcomes | Pick a run to see its final network, the three loss curves, the targets with predictions at the start and after 200 iterations, the loss, and a reading. Also shown: which rate ended lowest (computed) and that this depends on the model, data and start. Then three takeaways and the Training Lab link. |

## 3. Reused engine and visualisation components

- **Engine:**
  - `Trainer` (the engine's `TrainingSession`: forward pass, MSE, backward pass, full-batch SGD on all 15 parameters).
  - `paramRefs`, `valueOf`, `withParam` and `housesData` from `train.ts`; `traceAll` from `gradients.ts`; `START_NETS.n2221` and `HOUSES`.
- **Visualisation:**
  - `LiveNet` (signed weights, activation shading, change labels, selection), `ParamInspector`, `Tex` (KaTeX) and `Change` from `s3viz.tsx`.
  - `Choices`, `useTicker`, `fx` and `lrText` from `s3common.tsx`; `HousePicker`; `RunsChart`; `Disclosure`; `Closing`.
- **New and small:**
  - `s3-runs.ts` (computations only; no UI);
  - `s3-ui.tsx` (`PredBars`, `RateChoice`, `StepCurve`);
  - the three slide modules (about 1,230 lines in total, including the runs module).
- **Shared-component change:** `RunsChart` gained an optional `colors` prop, so each rate keeps its colour (blue, green, red) everywhere. Its default is unchanged.

## 4. Removed components

- `s3-section1.tsx` to `s3-section5.tsx`, which held all 14 old slides and their bespoke widgets:
  - seven-phase step animation;
  - gradient-vector table;
  - trajectories;
  - mid-run learning-rate change;
  - first-order prediction inspector;
  - iteration scrubber;
  - parameter-evolution and prediction-improvement slides.
- `NeuronInspector` and `GradInspector` (in `s3viz.tsx`), which only the old slides used.
- The old 20-test Stage 3 e2e spec and the old claims unit tests. Both were rewritten for the new slides.

## 5. How the network visualisation works

- `LiveNet` draws the 2–2–2–1 network from the parameters it is given:
  - **Weights:** colour and line style give the sign (solid blue for positive, dashed orange for negative); thickness gives the size.
  - **Neurons:** shading gives the activation for the selected house.
  - **Biases** are printed under each neuron, and the **loss** node shows the MSE.
- **Change mode** (slides 2 and 3): each connection is labelled with its change between two parameter sets, and connections morph to their new thickness.
- **Live training** (slide 5): the network is redrawn from the run's current parameters after every engine iteration. Selection is optional: a connection selects its weight, a neuron its bias, and `ParamInspector` shows the latest update (value, gradient, η, Δ, new value) for that parameter.
- Every value comes from the engine's run or from `traceAll` on the current parameters. The visualisation computes nothing of its own.

## 6. How the learning-rate comparisons are calculated

- **One update (slide 3):** `new Trainer(NET, DATA, η).step()` for each rate. This is the engine's own iteration record (`before`, `grads`, `after`, `loss`, `lossAfter`).
  - The curve is `evaluate(θ − α∇θL)` for 46 values of α from 0 to 1.15 × the large rate, using the gradient at the start.
  - At α = η this point is exactly the update at that rate (a unit test checks bit-for-bit equality).
- **Runs (slides 4 and 6):** `comparison()` builds three `Trainer`s with identical start, data, model and loss, and runs each for 200 iterations. It is computed once, after the slide first paints, and shared by slides 4 and 6.
- **Slide 5:** creates its own three `Trainer`s, one per rate, stepped one iteration per tick. They are independent of each other and of slides 4 and 6. A unit test checks that a fresh run reproduces the stored run exactly.
- **Readings** come from each run's own loss sequence, never from the size of η:
  - `rises` is the number of iterations where L went up;
  - the end is compared with the start;
  - "fell at every iteration" / "overshot: rose on N iterations and ended above its start" / "oscillated…";
  - "…, but slowly" is added only when the small run ends above the suitable one.
- Slide 6's "lowest loss" rate is likewise computed (it is the one with the smallest end L).

## 7. Mathematical validation

Engine values used by the slides, checked in unit tests and again in the browser:

| Quantity | Value |
|---|---|
| Starting MSE | 11.174 (predictions 48.17 / 64.10 / 77.43 against targets 45 / 60 / 80) |
| Slide 1 (MSE when w G1→Out is set to …) | 84 → 20.918 · 88 → 10.245 · 89 → 10.188 · 91 → 13.206 · 96 → 39.026 |
| Slide 2: w R→H1 | ∂L/∂w = 182.057; −0.2000 − 0.0002 × 182.057 = −0.2364. That change alone gives L 6.677; updating all 15 parameters gives L 6.621. Every parameter moves by exactly −η·∂L/∂θ (bit-for-bit). |
| Slide 3: L after one update | small 9.722 · suitable 6.621 · large 27.898 (the lowest point along the direction is near α = 0.00015, L ≈ 5.563) |
| Slides 4–6: L after 200 iterations | small 11.174 → 4.371 (0 rises) · suitable → 1.927 (0 rises) · large → 20.632 (103 rises in Chromium, highest L 408.3) |
| Slide 6: predictions after 200 iterations at the large rate | 39.50 / 58.31 / 74.64 |

- Each stored state in the loss history agrees with a fresh engine evaluation of that state to 1e-9.

## 8. Regression results

- Lint, Prettier and the TypeScript build: clean.
- Unit tests (Vitest): 1,242 passed. The Stage 3 files have 21 tests.
- Stage 3 e2e (`learning-stage3.spec.ts`, Chromium): 14 / 14 passed. This includes:
  - navigation;
  - the six slides' values against independent engine runs;
  - slide 5's Start / Pause / Resume / Reset and per-rate independence;
  - slide 6's comparison and lab link;
  - the Training Lab;
  - axe in light and dark themes after interaction;
  - layout at 1920, 1440, 1366, 1280 and 1024 px.
- Full Chromium e2e suite (206 tests, 4 workers): 199 passed, 0 failed, 7 skipped (the suite's own conditional skips), 5.7 min.

## 9. Limitations

- Values that come out of 200 iterations at the large rate can differ in the last digits between Node and Chromium, because `Math.exp` can differ in the last bit. The rise count is 103 in Chromium. E2E checks of those values use a 0.2 % tolerance (and ±5 for the rise count); single-update values are checked exactly.
- The comparison runs take a moment to compute. Slides 4 and 6 show "Running three trainings…" for that time.
- Divergence (an unlimited rise) is defined but not demonstrated: with these three rates, the too-large run oscillates but stays bounded. A larger rate would diverge, but that would add a fourth option the brief did not ask for.
- The rates are tuned to this network, data and start. The slide says so; they do not transfer to other models.
- Slide 5 animates at about 11 iterations per second, so a full run takes about 18 seconds. There is no speed control, because the brief asked for Start / Pause / Resume / Reset only.
