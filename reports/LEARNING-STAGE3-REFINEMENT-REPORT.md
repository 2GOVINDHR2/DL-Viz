# Stage 3 refinement: the network as the teaching surface — report

Decision record: ADR-130.

Screenshots of every slide after interaction, at 1440 px wide, are in `reports/learning-stage3-refined/light` and `/dark`. Slide 11 is captured at viewport height to show what is in view.

**Unchanged:** the 14 slides and their order, the engine (`TrainingSession`, `Trainer`), every run and its numbers, and the Training Lab.

## 1. The shared visual model

**`src/learn/learning/s3viz.tsx`** is used by all 14 slides.

**`LiveNet`: the network**
- **Weights** are drawn by sign and size:
  - positive: solid, blue;
  - negative: dashed, orange;
  - near zero (|w| < 0.005): dotted, grey;
  - size: line thickness on a log scale.
- **Sign is never colour alone:** the line pattern differs too, and a legend sits under every network.
- **Activations** shade the hidden neurons (σ from 0 to 1).
- **Forward values** can be revealed layer by layer, with values travelling along the connections.
- **Gradients** travel backwards from the loss (gradient-coloured packets); connections are then labelled with ∇ and neurons with ∂L/∂b.
- **After an update**, connections are labelled with their signed change and morph from the old value to the new one (thickness and colour transition; none with reduced motion).
- **Selection:** a connection selects its weight; a neuron selects its bias and its computation.

**Inspectors:** one compact typeset panel for the selected element.
- `ParamInspector`: θ, ∂L/∂θ, η, Δθ = −η∂L/∂θ with the numbers, the new θ, and the direction (↓ or ↑).
- `NeuronInspector`: z_j = Σ w·a + b, with every term substituted, then a = σ(z) (or ŷ = z for the output).
- `GradInspector`: ∂L/∂w = ∂L/∂z·a and ∂L/∂b = ∂L/∂z. For three houses it shows each house's gradient, then their mean.

**Selection and synchronisation:** iteration, run, parameter and house drive the network, the equations, the inspector and the tables from one state. Slides 12–14 share it, so a choice made on one slide carries over to the next.

## 2. Changes to each slide

| # | What changed |
|---|---|
| 1 | Choosing a value plays the change through the network, step by step (the weight, then Out's weighted input with its Δz noted on the neuron, the prediction, the loss). Each step is typeset beside it: Δw, Δz = Δw·a_G1, Δŷ, L before → after. The original/modified table stays. Points on the loss plot are selectable buttons. |
| 2 | The loss curve (engine runs) shows the tangent, the step Δw, the predicted point, the actual point and the gap between them. Predicted ΔL, actual ΔL and the gap are typeset. Choosing between the positive-gradient and negative-gradient weight is kept; the full predicted/actual table (with a gap column) is in a panel that starts open. |
| 3 | The four derivation lines and ΔL ≈ −η(∂L/∂w)² ≤ 0 are typeset. A zoomed loss curve (±4 steps) lights each line's operation in turn: the step, the tangent, the direction −η∂L/∂w, the new point. The worked example is typeset (predicted −0.001058, actual −0.001058). The symbol table is collapsed. |
| 4 | Five parameter groups (input→H weights, H biases, H→G weights, G biases, output weights and bias) light their connections or neurons. θ, ∇θL and the bias derivation (∂z/∂b = 1 ⇒ ∂L/∂b = ∂L/∂z) are typeset. The selected group's table is shown; all 15 are in a panel. |
| 5 | A selected connection or neuron opens the parameter inspector (plus the neuron's computation for a bias). "Show the update" morphs the whole network to its updated values, labelled by change. The 15-row table (selection linked both ways) is in a panel. |
| 6 | The seven phases animate on the network (sub-steps 1.1 s apart): forward values layer by layer, the loss highlighted, gradients travelling back with ∇ labels, the connections changing, the new forward pass, the new loss and gradients. Each phase's equation and inspector are beside the network; the table, in a panel, follows the phase. L 10.078 → 0.053 (from the engine). |
| 7 | The two updates side by side: each network after its update, labelled by change; ŷ and L before → after; the selected parameter's step. A new curve shows the loss along −∇θL from 41 engine runs: it is lowest near η = 0.0001 (L = 0.053) and reaches 121.3 at η = 0.0005, so the longer step passed the low point. The text says these are two actual updates, not a rule. |
| 8 | A run selector emphasises its loss curve and subdues the other two. The iteration can be clicked on the chart or chosen with buttons. That run's network at that iteration is shown, with the selected parameter's value, gradient, update and next value. The all-runs table stays; the trajectory is collapsed and now uses the same network. |
| 9 | "Inspect an update" offers six real updates. Each shows L before → after, the first-order prediction −η‖∇L‖² against the actual ΔL (overshoot as a number: −31.07 predicted, +16.72 actual at the large rate's first rise), the selected parameter's step, and the network after the update. The flat region shows ‖∇L‖² = 0.000001 and ŷ = 61.67 three times. The divergence shows |Δw| growing. The caution that ∇L ≈ 0 cannot tell minimum, saddle and plateau apart is kept. |
| 10 | After a learning-rate change: iteration, old → new η, ‖Δθ‖ and the selected parameter's step size before and after (typeset). A per-iteration update-size chart marks the changes. The network shows the current parameters with signed weights and morphs as training runs. |
| 11 | Network-first. Controls above the network; the house picker; each phase animated as on slide 6, for the three-house run. The side panel holds the phase's equation: forward (z, a, and the selected neuron's computation); loss (ℓ₁, ℓ₂, ℓ₃ and their mean); backpropagation (∂ℓ/∂ŷ per house, ∂L/∂a_H = Σ_G …, the selected gradient as a mean); update (the inspector); next iteration (L before → after, the new gradient). A clickable loss chart selects any stored iteration. All 15 parameters and the per-house forward passes are in panels. The network shows the forward pass of the parameters it draws, and the three-house L. |
| 12 | A clickable loss chart; checkpoint and "compare with" choices; the network at the chosen iteration; predictions for all three houses at two iterations. The facts are kept (L fell on 600 of 600; uneven; the rise later; training loss is not generalisation). New collapsed chart of iterations 600–1000 with the first rise marked. The checkpoint table is collapsed. |
| 13 | Initial, intermediate and final states (iterations 0, 100, 600) and checkpoints. The selected parameter is highlighted on the network. The inspector shows the previous value, value, gradient, update and next value. A clickable fitted trajectory. The sum of the updates equals the total change. The gradient-size sentence is computed (it notes a sign change after the first update when there is one). The parameter's place in its neuron's computation is typeset. The checkpoint table is collapsed. |
| 14 | Initial, intermediate and final states and checkpoints. The house picker drives the network's forward values and the highlighted bar. The chain θ⁽⁰⁾ → θ⁽ᵏ⁾ → ŷ → (ŷ − y)² → L is typeset with the selected house's numbers. The house table is in an open panel. The Stage 3 conclusion and the Training Lab link are kept. |

## 3. Network visualisation

- **Signed weights** throughout Stage 3: sign by colour and pattern, size by thickness. The legend is on every network.
- **No more overlapping labels** on crossing connections (`labelSpread`): a crossing connection's label sits at 20% of its length, near its source; a straight one at 42%. The two crossing labels between hidden layers, which overlapped before, are now apart.
- **Activation shading, forward and backward packets, change labels and transitions,** as described in section 1.
- **Unchanged elsewhere:** all of this is opt-in on the shared `LayeredNet`, so other pages look exactly as before.

## 4. Mathematical rendering

- **KaTeX throughout.** Every Stage 3 equation is typeset with KaTeX, which was already a project dependency and already loaded. This covers fractions, partial derivatives, subscripts and superscripts, sums, vectors and θ, Greek letters, boxed results, aligned multi-line derivations, braces and arrows.
- **Overflow:** a display equation wider than its column scrolls sideways and becomes focusable (axe requires this for scrollable regions).
- **Plain text remains** only in table cells and short labels.

## 5. Iteration and parameter inspection

**Iteration selection:**
- by clicking a chart (slides 8, 11, 12, 13), or with buttons (every slide that has iterations);
- every selected iteration is a stored engine record: the network, the equations, the inspector and the tables read that record.

**Parameter selection:**
- a connection (weight) or a neuron (bias) on any network, or a table row;
- the inspector shows its value, gradient, update and new value at the current iteration.

## 6. Layout

**The two-column layout** (`s3-stage`): the network or chart (primary), beside the phase, equation and inspector. It stacks below 1100 px.

**Main actions are above the network** on slides 6, 10 and 11.

**Panels:**
- full tables and extended calculations are in collapsed panels;
- open by default: slide 2's predicted/actual table and slide 14's house table, because they carry the comparison.

**Duplicates removed:**
- slide 4's two parallel vector columns;
- slide 5's always-visible 15-row table;
- slide 6's table;
- slide 11's table and the long per-house text.

## 7. Components reused and created

**Reused:**
- the engine, `Trainer`, `traceHouse` and `traceAll`;
- `LayeredNet`, `RunsChart` and `ParamTable`;
- `Choices`, `Disclosure`, `Guide`, `Closing` and `HousePicker`;
- `forwardMath` (Stage 2);
- KaTeX.

**Extended (opt-in):**
- `LayeredNet`: `edgeWeight`, `weightScale`, `labelSpread`, `flowReverse` and `nodeFill`;
- `RunsChart`: `onPick`, `emphasis` and `offset`.

**New:**
- `s3viz.tsx`: `Tex`, `LiveNet`, the three inspectors and `Change`;
- slide 7's along-the-step curve;
- slide 9's point inspector;
- Section 5's shared selection.

## 8. Automated tests

| Check | Result |
|---|---|
| Typecheck, lint, format, build | Pass |
| Unit tests | 1242 passed (94 files). The Stage 3 engine and claims tests are unchanged. |
| `learning-stage3.spec.ts` | 20 passed. |
| Full Chromium suite | 204 passed, 7 skipped, 1 failed (9.9 min). The failure is Experiment 01's touch-device test (`level1-exp01.spec.ts`, "on a device with touch"): a hover/touch explanation showed the previous part's text within its 5 s timeout. It passed 5 of 5 when re-run on its own. No file it uses changed in this work (Level 1, `viz` and the shared components are untouched), so I take it to be timing under full-suite load, not a regression; it is not fixed here. |

**What `learning-stage3.spec.ts` covers:**
- **Kept:** every earlier check of values against independent engine runs.
- **Updated for typeset formulas:** formula text is now checked by its numbers, or by the line's accessible label.
- **Updated for panels:** tables are opened before their rows are used.
- **New interaction tests:**
  - **slide 1:** signed weights; the chain's numbers; selecting a tested value from the plot;
  - **slide 7:** both outcomes and the along-step curve;
  - **slide 11:** the network shows the selected iteration's ŷ for two houses; change labels equal after − before;
  - **slides 12–14:** a chart click changes the selection; the shared iteration carries to slides 13 and 14;
  - **slide 9:** an inspected update's L before and after equals an independent run, and the reading says "overshot"; the flat region gives the mean target.
- **Accessibility:** axe (WCAG 2.1 AA) on all 14 slides and the lab, in light and dark themes, after interaction.
- **Layout:** no overflow or clipped control at 1920, 1440, 1366, 1280 and 1024 px.

**Defects these tests found, now fixed:**
- the inspector reused the network's `data-neuron` attribute;
- the near-zero threshold was relative, which drew w = −1.1 as zero;
- an overflowing equation was not focusable;
- slide 4's row buttons had no accessible name.

## 9. Manual validation

All 14 slides were captured after interaction at 1440×900 in both themes, and at 1024×768 in the light theme, and read one by one.

**Problems found and fixed:**
- the controls on slide 11 sat below the fold;
- slide 11's loss box clipped "ℓ 10.078";
- change labels near input R collided;
- slide 9's typeset lines ran together (a missing TeX line break);
- the update-size chart on slide 10 was full-width and oversized;
- the step label on slide 2 sat on the curve;
- tiny values rounded to 0.000 on slide 9 (decimals now adapt to the value's size);
- slide 7 showed "G1-Out" instead of "w G1→Out";
- two controls shared the name `s514-house` on slide 14.

**Checked and correct:**
- in dark theme, KaTeX takes the theme's text colour; the sign colours, dashes and activation shading stay distinct; focus and selection rings are visible;
- group highlighting on slide 4 is verified by `data-lit`;
- the screenshot looked wrong only because it was taken mid-transition.

**Keyboard:** every connection, neuron, chart point on slide 1 and table row is a button with a name. Chart clicking is pointer-only; the same iterations are available as buttons.

## 10. Limitations

- **Page height:** at 1440×900 the network, the main controls and the equation are in view on the slides that have them above the fold (6, 10, 11), but the stage bar and title take about 470 px, so the lower parts of most slides still need a scroll. Shrinking the shared stage header was outside this task.
- **Chart picking:** clicking a chart selects the nearest iteration for the pointer only; keyboard users choose from the iteration buttons, which cover the checkpoints rather than every iteration.
- **Animation pace:** packets and phases follow fixed timings (1.1 s per step). With reduced motion, the packets jump straight to their destination and the transitions are off.
- **Comparison width:** slide 7's two networks are smaller (230 px tall) to fit side by side.
- **Floating point across engines:** the reference run's first rise after iteration 600 depends on the JavaScript engine (959 in Chromium, 966 in Node.js; see ADR-130). Everything the page shows is computed in the learner's browser and is consistent within the page.
