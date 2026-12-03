# Learning · Stage 3 — refinement report (ADR-133)

A focused refinement of the five-slide Stage 3 (ADR-132): passages 1–4 changed as specified, and passage 5 was not modified.

**Added afterwards, on request (ADR-134):** a comparison passage. The previous version of "How does gradient descent update parameters?" now sits directly after the refined one, as passage 3 of 6. The later passages therefore move up by one: below, "passage 3, 4, 5" mean the pages now at **4, 5, 6**. See section 8.

- **Screenshots** (1440×900): `reports/learning-stage3-v2/light/` and `reports/learning-stage3-v2/dark/`.

  | Files | What they show |
  |---|---|
  | 1a–1c | passage 1: start; after a weight change with a house tooltip; after another value with a bar tooltip |
  | 2a–2c | passage 2: before; the weight update applied; the bias update applied |
  | 3a–3b | passage 3: small rate; large rate |
  | 4a–4d | passage 4: start; suitable run; large-rate oscillation; another start reaching the local minimum |
  | 5 | passage 5, as a regression check |
  | 2p-a, 2p-b | the previous version of passage 2 (now passage 3): before; after applying the update |

## 1. Changes made to each passage

### Passage 1 — Why do parameters need updating?
Kept: selecting a connection on the network, the four weight values and "Original", the network recalculation, the flow line and the key takeaway.
- **Conditional loss box.**
  - Shows L before → after with the difference.
  - The engine's numbers set the state:
    - green when L fell: "Loss decreased — predictions improved overall.";
    - red when it rose: "Loss increased — predictions became worse overall.";
    - neutral when unchanged, or before any change.
  - The colour transition takes 0.4 s and is turned off under reduced motion.
- **Graph.**
  - Title "Predicted vs Actual House Prices"; groups House 1/2/3 with "100 m² · 2 rooms" and so on; y-axis "House price (₹ lakh)".
  - Legend for each bar type: prediction with the original weight (dashed outline, shown after a change), prediction now, actual price.
- **Hover and focus.**
  - A bar shows the house, its description and that bar's value.
  - A house group shows the prediction(s), the actual price and the absolute error.
  - The hovered or focused group or bar is highlighted.
  - Groups and bars are keyboard-focusable and show the same tooltips.
  - Values come from the latest engine evaluation.
- **Teaching text.** "Each group represents one house… prediction error." plus one sentence that the MSE combines all three houses, so one prediction can improve while another gets worse.

### Passage 2 — How does gradient descent update parameters?
Kept: the interactive update equation, the weight/bias choice and the numerical update.
- **Introduction.** Four compact steps (weights and biases → predictions; loss measures error; gradients say how L changes; gradient descent adjusts). Then: "Backpropagation calculates gradients. Gradient descent uses those gradients to update weights and biases."
- **Why subtract.** One sentence, plus the positive → decrease / negative → increase table. The row matching the selected parameter's gradient is marked.
- **Factor explanations.** Each answers its question with numbers:
  - θ_old: the starting value;
  - η: controls the update size;
  - ∂L/∂θ: how the loss changes with the parameter, as ⅓ of the three houses' backprop gradients, with its sign interpreted;
  - η·∂L/∂θ: the amount of change and its direction;
  - θ_new: the resulting value.

  The bias rule is shown with the reason biases are updated.
- **Network.** The equation and explanation now sit above a full-width network: about 1.2 times its earlier drawn size, and the labels are larger in proportion. Unselected connections fade only to 62 %, so every weight and bias stays readable. The selected parameter stays highlighted.
- **Automatic results.** "Apply the update" animates the parameter from its old value to the engine's new value over 0.9 s (instant under reduced motion). Then, with no further action:
  - grouped bars appear (before, after, actual), replacing the table;
  - the coloured loss box appears;
  - a note gives the full fifteen-parameter step (11.174 → 6.621).
- **House selection removed.** The network shows weights and biases; the predictions show all three houses.

### Passage 3 — How does learning rate affect parameter updates?
- **No network.** One prominent loss-per-iteration chart: log axis, labelled axes, the selected run emphasised.
- **Three engine runs.** Small, Suitable and Large, each 200 iterations from the same start. The rates were chosen from an engine sweep (see 4).
- **Beside the chart:** η, initial L, L after 200, the number of rising iterations, the first update size ‖Δθ‖, and a reading computed from the runs. For the small run, the reading includes when the suitable run reached the same loss.
- **Points stated:** η controls update size; the gradient sets direction; the loss is recalculated after each update.

### Passage 4 — Exploring the learning-rate landscape (new)
- **Introduction.**
  - Causal chain: Learning rate → controls update size → weight changes → network computation changes → predictions change → loss is recalculated.
  - The one-parameter-slice explanation (L = L(w₁,…,wₙ) → L(w)); its minimum is not necessarily the network's.
  - "Illustrative" labelling, both in the text and as a badge on the chart.
- **Graph (dominant).**
  - The curve L(w), with the global and local minima marked.
  - The start, every position reached, an arrow for each update, and the current point.
  - The latest update's Δw as an arrow with its value.
- **Controls.**
  - Four "Try" presets: small η, suitable η, large η, another start.
  - A log slider for η (0.005–0.5) plus η presets; four start positions.
  - Start / Pause / Resume, Step, Reset, and inspection of the previous and next update.
- **Update panel:** current w and L(w), dL/dw, η, Δw = −η·dL/dw, new w and new L, plus the substituted equation.
- **Reading after a run.** Computed from the trajectory (moving, settled, or crossings of the minimum), with the teaching message the specification gives for each behaviour, and which minimum the run ended in.
- **Fixed curve.** "Changing η does not change this curve — only the path the weight takes along it."

### Passage 5 — Inside a complete learning iteration
Not modified (see 5).

## 2. Components reused, modified, added

| | Components |
|---|---|
| **Reused unchanged** | `Trainer`, `traceAll`, `valueOf`/`withParam`/`paramRefs`; `evaluate`, `firstUpdate`, `houseGrad`, `choicesFor`, `trainRun`, `lossHistory`, `behaviour`, `lrAt`/`posOf` (`s3-runs.ts`); `UpdateEquation`, `LrSlider`, `Tex`, `Change`, `Choices`, `HousePicker` (slide 1); `LayeredNet` |
| **Modified (opt-in, defaults unchanged)** | `UpdateExplain` (optional `notes`; slide 5 passes none); `LiveNet` (optional `big`) |
| **Modified (Stage 3 only)** | `s3-runs.ts`: added `P3_RATES`, `updateSizes`, `reachedAt`; `Stage3.tsx`: slide 4 title and components |
| **Added** | `HouseBars`, `LossBox`, `LossChart` (`s3-ui.tsx`); `S3Rates`, `p3Runs`, `p3Reading`, `S4Landscape`, `Landscape` (`s3-lr.tsx`); `s3-landscape.ts` (the illustrative maths) |
| **Removed** | `PredBars`, `StepCurve`, `S3Rate`, `S4Experiment`; `S3_PARAM`, `S3_RANGE`, `S4_RANGE`, `singleUpdate`, `paramCurve`; 20 unused CSS rules |

`RunsChart` (Level 3 and Training Lab) is unchanged. A dedicated `LossChart` was written because `RunsChart`'s fixed 560-wide viewBox makes its text oversized at full width.

## 3. Passage 4's landscape: construction and validation
- **Function.** L(w) = ¼w⁴ − w² + 0.3w + 2, so L′(w) = w³ − 2w + 0.3 and L″(w) = 3w² − 2.
  - The quartic gives two basins; the +0.3w term tilts them so one minimum is clearly lower. The +2 keeps L positive.
  - Plotted on w ∈ [−2.5, 2.5].
- **Critical points.** Roots of L′ were found by bisection in brackets where L′ changes sign, and verified with |L′| < 1e-12 and the sign of L″.

  | Point | w | L | L″ |
  |---|---|---|---|
  | Global minimum | −1.48397 | 0.56503 | +4.61 |
  | Ridge (local maximum) | 0.15175 | 2.02263 | −1.93 |
  | Local minimum | 1.33222 | 1.41234 | +3.32 |

  A dense scan (step 0.001) confirms no point on the range is lower than the global minimum.
- **Updates.** wₖ₊₁ = wₖ − η L′(wₖ), with L′ re-evaluated at each new position. The run stops after 100 updates or when |Δw| < 1e-4.
- **Derivative check.** L′ and L″ were checked against central differences across the range.
- **Bounded trajectories.** For every one of the slider's 201 η values (0.005–0.5, log) and all four starts, every position stays finite and inside the range (max |w| = 2.17). Nothing diverges, so divergence is never shown or claimed.
- **Behaviours** (checked in unit tests):

  | Run | What it does |
  |---|---|
  | Small η = 0.01, start −2.2 | still moving after 100 updates; largest step 0.059 |
  | Suitable η = 0.1, start −2.2 | settles at the global minimum in 12 updates, without crossing it |
  | Large η = 0.45, start −0.6 | jumps across the global minimum 99 times; still oscillating after 100 updates |
  | η = 0.1, start 2.2 | settles in the local minimum (L 1.412 > 0.565) |

  Large η from −2.2 jumps over the ridge into the other basin, and large η from 0.6 overshoots 11 times before settling. The page reports these honestly from the trajectory.
- **Separation.** `s3-landscape.ts` imports nothing from the engine. The page labels the landscape as illustrative in the text and on the chart.

## 4. Engine computations in passages 1–3
- **Passage 1.** Each chosen weight → `withParam` → `evaluate` (engine `traceAll` on the three houses). This gives the predictions, the MSE and the box state. Bars and tooltips read those values.
- **Passage 2.**
  - θ_old, ∂L/∂θ and θ_new come from the engine's first iteration (`Trainer.step()` at η = 0.0002).
  - The per-house gradients come from `traceAll`.
  - The predictions and loss after the update come from `evaluate` on the updated network:
    - A→H1: L 11.174 → 9.817;
    - b H1: L 11.174 → 9.995;
    - all 15 parameters: L 11.174 → 6.621.
  - The animation interpolates only the displayed parameter. The results appear when it reaches the engine's value.
- **Passage 3.**
  - Rates chosen from a sweep of 12 rates (0.000005–0.001) over 100 and 200 iterations:

    | η | Loss after 200 | Rises | Peak |
    |---|---|---|---|
    | 0.00001 | 4.847 | 0 | — |
    | 0.0002 | 1.927 | 0 | — |
    | 0.0004 | 20.632 | 103 | 408.26 |

  - The slow run's loss (4.847) is reached by the suitable run well within its first 50 iterations.
  - First update sizes ‖Δθ‖: 0.0028, 0.0557, 0.1115. They are exactly proportional to η, as the tests check.

## 5. Passage 5 preserved
`git diff` shows no change to `s3-cycle.tsx`. The two shared components it uses gained only optional props, and passage 5 passes neither: `UpdateExplain` (`notes`) and `LiveNet` (`big`). All its browser assertions (animation, phases, forward values, backprop equations, bias gradient, update, second pass, verdict, replay) pass unchanged. The Training Lab, `train.ts`, `gradients.ts` and Stages 1–2 also have no diff.

## 6. Tests executed and results
All of these were actually run.

- **Full regression** (after all four passages were refined, before the last cosmetic Δw-arrowhead change and before the comparison passage):

  | Check | Result |
  |---|---|
  | ESLint | 0 problems |
  | Typecheck | 0 errors |
  | Prettier | one file flagged (`s3-lr.tsx`, the arrowhead edit made during the run); formatted afterwards |
  | Vitest | 1254 / 1254 passed (94 files) |
  | Chromium e2e | 197 passed, 1 failed, 7 skipped (205) |

  The one failure is `level1-exp01.spec.ts:47` ("on a device with touch › the parts of the neuron explain themselves…"). No Level 1 file was changed. Run alone, it passes. It failed again only when run alongside the Stage 3 spec, so it is a timing-sensitive touch test under load, not a regression from this work.
- **After the arrowhead edit:** rebuilt, and the Stage 3 e2e passed 13 / 13.
- **After the comparison passage was added** (six passages): typecheck 0 errors, ESLint 0 problems, build OK. The Stage 3 e2e (now 14 tests, including the new passage-3 test) plus the stripped-routes spec: 17 / 17 passed. This covers axe (WCAG 2.1 AA) in light and dark and the five desktop widths, all on six passages.
- **Unit** (`learning-stage3-claims` + `learning-stage3-train`): 33 / 33 passed.
- **Screenshots:** light and dark, 1440×900, with no console errors in either theme.
- **Not re-run:** the full Chromium suite after the comparison passage was added.

## 7. Remaining limitations
- **Passage 2 network.** It shows weights and biases but no per-house activations, because house selection was removed as specified. The activations remain visible on passages 1 and 5.
- **Passage 2 bias update.** The bias update changes predictions only slightly (≈0.2 lakh per house). This is real engine behaviour, and the bars show it faithfully.
- **Passage 3.** The "fell at every iteration, slowly" reading compares the slow run with the suitable run. It is a statement about these three runs, not a general threshold for η.
- **Passage 4 large-η oscillation.** The positions cluster tightly around the minimum, so the trajectory is dense at the bottom of the curve. The update panel and the Δw arrow give the exact numbers.
- **Testing scope.** Desktop only (1024 px and wider), as before. Checked visually and by automated tests, not with learners.

## 8. Comparison passage (ADR-134)
- **Where.** Section 1, passage 3: "How does gradient descent update parameters? (previous version)", right after the refined passage 2.
- **What.** The ADR-132 slide 2 component, unchanged (`s3-prev.tsx`): the update rules, the weight/bias choice, the selectable equation and its explanation, the house selector, the network with Before / Apply, the before/after table, and the full-step note.

  Two differences:
  - its names are prefixed `s32p-`, so they don't collide with passage 2's on the page;
  - a callout at the top says it is the previous version, kept for comparison.
- **Same numbers.** Both versions use the same engine values, so they show identical numbers (for example A→H1: L 11.174 → 9.817).
- **Removing it later.** Delete `s3-prev.tsx` and its entry in `Stage3.tsx`, set `LEARNING_STAGE3_PASSAGES` back to 5, and revert the spec's renumbering.
