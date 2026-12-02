# Learning · Stage 3 — final implementation report (ADR-132)

Stage 3 now follows the final specification: five slides in three sections, on Stage 2's 2–2–2–1 network, the three houses and MSE. Every number comes from the engine.

Screenshots (1440×900):
- `reports/learning-stage3-final/light/`
- `reports/learning-stage3-final/dark/`

They cover slide states 1a–1b, 2a–2b, 3a–3b and 4, plus slide 5's beats 5a–5f.

## 1. Curriculum and navigation

| Section | Slide | Title |
|---|---|---|
| 1 Updating network parameters | 1 | Why do parameters need updating? |
| | 2 | How does gradient descent update parameters? |
| 2 Understanding learning rates | 3 | How does learning rate affect parameter updates? |
| | 4 | Experimenting with learning rates |
| 3 Watching a network learn | 5 | Inside a complete learning iteration |

- **Navigation.** The stage bar shows Stage 3 as current. The progress bar has five segments in three section groups. Previous/Next end at 5. `/stage-3/6` shows "not found".
- **Training Lab.** It remains a separate route, reached from the main navigation, with no passage bar.

## 2. Reused components
- **Engine:** `Trainer`, `paramRefs`, `valueOf`, `withParam`, `housesData` (`train.ts`); `traceAll` (`gradients.ts`); `START_NETS`, `HOUSES`.
- **Stage 2 (slide 5's backpropagation):** `backChains`, `InteractiveEquation`, `selectionMarks`, `DerivationPanel`.
- **Stage 3 and shared:**
  - `LiveNet`, `Tex`, `Change`, `tn`/`tp`/`texName` (`s3viz.tsx`);
  - `Choices`, `fx`, `paramMarks` (`s3common.tsx`);
  - `PredBars` and `StepCurve` (`s3-ui.tsx`);
  - `HousePicker`, `RunsChart`, `PassagePage`, `StageBar`.

## 3. New components
- `s3-params.tsx` (slides 1–2):
  - `S1Why`, `S2Update`;
  - `downstream(p)`, the path from a parameter to the loss.
- `s3-lr.tsx` (slides 3–4): `S3Rate`, `S4Experiment`.
- `s3-cycle.tsx` (slide 5):
  - `S5Cycle`, the beat timeline (`BEATS`, `PHASES`);
  - `NeuronEquation` and `NeuronExplain`;
  - `LossEquation`;
  - `biasChain` (∂L/∂b = ∂L/∂z × 1).
- `s3-ui.tsx`:
  - `UpdateEquation`, the selectable new/old/η/gradient/step factors;
  - `UpdateExplain`;
  - `LrSlider` (logarithmic, 200 positions).
- `s3-runs.ts` (rewritten), with helpers for each slide:
  - `choicesFor`, `singleUpdate`, `paramCurve`;
  - `trainRun`, `behaviour`;
  - `lrAt`/`posOf`.
- **Opt-in props** (defaults unchanged):
  - `LiveNet`: `flowOnly`, `reveal`, `focus`, `backward`;
  - `LayeredNet`: `flowOnly`;
  - the chain-term kind `bias` (explained in `derive.tsx`).

## 4. Removed components
- The six-slide modules `s3-updating.tsx`, `s3-rates.tsx` and `s3-watch.tsx`.
- `RateChoice` and `RATE_COLOR`, the predefined-rate buttons. Sliders replace them where the specification asks.
- `ParamInspector` and its CSS (`s3-insp*`), which are now unused.
- The old rate, takeaway and points styles.

## 5. Each slide's interaction
1. **Changing a weight.**
   - Select a connection (on the network, by click or keyboard). The default is w G1→Out.
   - Set its weight to one of four values, or return to "Original".
   - The engine recomputes the network, the three predictions (beside the original ones as dashed outlines) and L, shown as "before → after (difference)" with "falls" or "rises".
   - A four-step flow (parameter → computation → predictions → loss) lights up.
   - Key takeaway: "A network learns by finding parameter values that produce predictions with lower loss."
2. **The update equation.**
   - Both update rules are shown. Choose w A→H1 or b H1, on the buttons or the network.
   - Every factor of the update equation is selectable. The network highlights the parameter (and the loss, for the gradient), and the panel explains the factor with its numbers. The gradient appears as ⅓ of the three houses' backprop gradients.
   - "Apply the update" reveals the new value, the updated network, the predictions and L. A note gives the full 15-parameter step.
   - The two roles are stated: backpropagation calculates ∂L/∂θ; gradient descent uses it.
3. **The learning-rate slider.**
   - η runs from 0.00001 to 0.001 for w R→H1.
   - The gradient at w_old is labelled fixed. The step Δw, the landing point on the engine-probed loss curve (with tangent and step arrow), the substituted equation, L, the network and the predictions follow η.
   - The gradient at w_new is recalculated.
   - A reading derived from the losses: short step, useful step, past the lowest point, or too far.
   - A "try small/moderate/large" note.
4. **Learning-rate experiments.**
   - Run A starts with a slider (η from 0.000001 to 0.01) and "Train 200 iterations".
   - Once every slot has run, "Add a run" opens B, then C.
   - Trained runs are locked and kept. Each can be removed.
   - One log-scale loss chart with a colour and legend entry per run, and a summary table: run, η, initial L, L after 200, and what the curve did (computed).
   - No network, parameter table or dashboard.
5. **A complete iteration.** See item 6.

## 6. Slide 5 in detail
- **Controls.**
  - Start / Pause / Resume; Replay; Step back/forward; phase buttons A–D.
  - A status line and timeline name the phase and beat.
  - Any click on the network or the equations pauses the animation.
  - Holds at the end of A, B, C and D let the learner read before continuing.
- **A · Forward propagation.**
  - The layers first, then neuron by neuron (H1, H2, G1, G2, Out). Each beat has five sub-steps: weights, values travelling on the incoming edges only, products, sum with bias, activation.
  - `NeuronEquation`'s factors (each w·a term, b, z, σ, a) are selectable, and the animation auto-selects the factor being explained.
  - Then the loss over the three houses. Each house's term is selectable.
- **B · Backpropagation.**
  - Four stages from the loss towards the inputs: loss → output, output → second hidden layer, second → first hidden layer, weight and bias gradients. The network shows backward flow and ∂z labels.
  - Step chips and Stage 2's interactive equation and derivation panel (chain rule, substitution, result, engine) work for any selected weight.
  - A selected neuron shows its bias chain ∂L/∂b = ∂L/∂z × 1.
  - A mean panel shows ⅓ of the three houses' gradients, which equals the update's gradient.
- **C · Gradient descent.**
  - The update rule, then the selected parameter's update equation (selectable factors).
  - Then all fifteen parameters updated at once, with change labels on the network.
- **D · Forward pass again.**
  - The same neuron-by-neuron pass with the updated parameters, then the new loss with ΔL.
  - A before/after table (predictions and L).
  - A verdict computed from the two losses (it would say the loss rose if it had). Nothing is fabricated: at η = 0.0002 the engine's L goes 11.174 → 6.621.
  - The boxed cycle: Forward pass → Loss → Backpropagation → Gradient descent → Forward pass again.

## 7. Numeric validation (engine values the slides show)
- **Starting loss:** L₀ = 11.174.
- **Slide 1:** w G1→Out choices are 89, 89.5, 90.5, 91. Every weight's four choices include some that lower L and some that raise it, and the original network object is never modified.
- **Slide 2 (η = 0.0002):**
  - w A→H1: ∂L/∂w = 85.608 = ⅓(132.549 + 186.316 − 62.043); new value 1.4 − 0.0002 × 85.608 = 1.38288. With only this weight changed, L becomes 9.817.
  - b H1: ∂L/∂b = 78.696.
  - The full step gives L 11.174 → 6.621.
  - The update rule is checked bit-exact for all 15 parameters.
- **Slide 3 (w R→H1):**
  - ∂L/∂w = 182.057 at every η.
  - The loss's minimum along this weight is near w = −0.25.
  - η = 0.00079: w = −0.3438, L = 23.933 (too far); the recalculated gradient is −412.035.
  - η = 0.00001: L falls a little; η = 0.0002 falls further; η = 0.001 raises L.
- **Slide 4 (200 iterations):**

  | η | L after 200 | What the losses show |
  |---|---|---|
  | 0.0001 | 2.861 | falls at every iteration |
  | 0.00025 | 12.408 | rises on 75 iterations and ends above its start |
  | 0.001 | 68.277 | rises on 107 iterations; no divergence |

  Runs are reproducible, and runs at different rates share no state.
- **Slide 5:**
  - Every neuron's z and a match the textbook formula (1e-9).
  - Every backprop equation's total equals the engine's value.
  - Each bias chain equals the engine's ∂L/∂b.
  - The house mean equals `Trainer.step().grads` for all 15 parameters.
  - The second forward pass equals `traceAll` on the updated network, and its L equals `lossAfter`.

## 8. Automated tests
- **`tests/unit/learning-stage3-claims.test.ts`** (14 tests, rewritten): the numeric claims above, one block per slide, plus the Training Lab presets. With `learning-stage3-train.test.ts`: 27 pass.
- **`tests/e2e/learning-stage3.spec.ts`** (13 tests, rewritten): 13 pass.
  - Navigation.
  - Slides 1–5: each value in the page is compared with an independent engine computation made in the test. This includes slide 5's play/pause, phase navigation, neuron and connection selection, a bias selection, the update and the second pass.
  - The Training Lab.
  - axe (WCAG 2.1 AA) on every slide after interaction, light and dark.
  - No overflow or clipped controls at 1920, 1440, 1366, 1280 and 1024 px.
- **Full regression:**
  - lint 0 problems; typecheck 0 errors; prettier clean; build OK;
  - unit 1248 / 1248 (94 files);
  - Chromium e2e 198 passed, 0 failed, 0 flaky.

  That full e2e run was before the final dead-code removal (`ParamInspector`, `s3-insp` CSS). After it, typecheck, lint, the build and the Stage 3 e2e (13/13) were re-run.

## 9. Manual UI and theme validation
- I reviewed screenshots of every slide state in light and dark at 1440×900 (`reports/learning-stage3-final/`). No console errors in either theme.
- Slide 5 was viewed at the start of the animation, at the end of A, at B stages 1 and 4 (backprop equation + derivation), at C after the update, and at D's comparison.
- Checked: readable contrast on the network, equations and chart in dark mode; the slide 3 step arrow turns red when L rises; slide 4's three runs in distinct colours with matching legend and table dots.

## 10. Limitations (incomplete or known)
- **Desktop only.** Layout is tested from 1024 px up. Narrower widths are not designed for, per the specification.
- **Slide 4 chart.** It scales to the full content width, so its axis labels are large at 1440 px. It is legible, but the type is bigger than elsewhere on the page.
- **Slide 2.** It offers one weight (A→H1) and one bias (H1), as the specification's example. Other parameters are not selectable there (they are on slides 1, 3 and 5).
- **Slide 4 runs are not divergent.** Even at η = 0.01 this model's loss stays bounded (about 205), so the "diverged" reading exists but is never shown with this network. That is correct behaviour, not a missing feature.
- **Slide 5 timing.** The animation timing (3.5–5 s per beat, five sub-steps per neuron) was checked visually and by e2e, not with learners.
- **Not re-run.** The full Chromium regression was not repeated after the final unused-code removal; the reasons are in item 8.
