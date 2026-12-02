# Stage 2 · Backpropagation through a deeper network (Sections 4 and 5 merged) — report

Decision record: ADR-127. Slides: `#/learning/how-networks-learn/stage-2/8` (Section 4) and `/9` (Section 5). Screenshots: 1440 px wide, light and dark, in `reports/learning-stage2-backprop-merge/`.

## 1. What changed in Section 4

- **One slide instead of two.** The former Section 4 (paths) and Section 5 (backward pass) are now one slide with nine steps, listed in the step guide beside the network:
  1. Forward pass
  2. One path: H1 → G1
  3. A → H1: path through G1
  4. A → H1: path through G2
  5. A → H1: both paths
  6. Backward 1: loss → output
  7. Backward 2: output → G1, G2
  8. Backward 3: G1, G2 → H1, H2
  9. Backward 4: all ten weight gradients
- **Each step is built around its equation.** Under the network there is a one-line lead, the chain-rule equation, and the derivation panel directly under the equation. There are no cards or essays. The old `TermDetail` prose explanation, the component panel, the strips and the comparison table are removed.
- **Forward refresher (step 1).** Each layer appears with its equation and the engine's values: inputs; z and σ(z) for H1 and H2, then for G1 and G2; ŷ; L. The controls are Play, Pause/Resume, Next layer and Replay. Next is enabled once the loss is reached.
- **Backward pass (steps 6–9).**
  - Each stage reveals its equations one at a time ("Calculate the next (k of n)"). Next stays disabled until all of a stage's equations are calculated.
  - Calculated gradients stay on the network: ∂L/∂ŷ and ∂L/∂z are written under the neurons, ∇ values on the connections, and backward edges are dashed.
  - They are also listed as chips (`∂L/∂a_G1 = 571.417`). Any chip reopens its equation.

## 2. Selecting a factor: the derivation panel

Any fraction bar in the equation can be selected. The panel below the equation then shows, as equations:

| Part | Example: ∂a_G1/∂z_G1 (100 m² house) |
|---|---|
| Original operation | a_G1 = σ(z_G1), σ(z) = 1/(1 + e^−z) |
| Differentiate | dσ/dz = e^−z/(1 + e^−z)² = σ(z)(1 − σ(z)) → a_G1(1 − a_G1) |
| Substitute | a_G1 = σ(0.050) = 0.512: 0.512 × (1 − 0.512) |
| Result | ∂a_G1/∂z_G1 = 0.250 |
| Contribution | 6.349 × 90.000 **× 0.250** × 0.475 = 67.817; incoming 571.417 × this 0.250 = 142.766 |

**Factor kinds** (each checked in the browser and on screenshots in both themes):

| Kind | Original operation | Derivative | Substitution |
|---|---|---|---|
| Loss | L = (ŷ − y)² | 2(ŷ − y) | 2 × (48.175 − 45) = 6.349 |
| Output weight | ŷ = w·a_G1 + w·a_G2 + b | w_G→Out | e.g. 90.000 |
| Sigmoid | a = σ(z) | a(1 − a) | 0.512 × (1 − 0.512) |
| Between layers | z_G = w·a_H1 + w·a_H2 + b | w_H→G | e.g. −3.000 |
| Weight | z_j = Σ w·a_i + b | a_i (or the input x_i) | e.g. 0.475 |
| Earlier gradient | its own equation (e.g. ∂L/∂z_G2 = ∂L/∂a_G2 · ∂a_G2/∂z_G2) | — | 63.491 × 0.208 = 13.181 |

- **Earlier gradients.** The "Open its equation" button jumps to that gradient's step.
- **Incoming factors.** The factors before the selected one are dotted in the equation, and the selected factor is boxed in the Contribution line.
- **Result or path.** Selecting the result on the left, or a path label, shows the chain rule, the substituted products, the result and the engine's value.
- **The network.** It lights the selected factor's neuron or connection (focus ring) and keeps the equation's route lit.

## 3. Single and multiple paths

- **One path (step 2).** H1 → G1 has one path of four factors: 6.349 × 90.000 × 0.250 × 0.475 = 67.817. The engine gives 67.817.
- **Two paths (steps 3–5).** A → H1 has two paths:
  - Step 3: path 1 (through G1) is lit, and path 2 is half-lit in the network and muted in the equation.
  - Step 4: the reverse.
  - Step 5: both paths are added. 142.410 + (−9.861) = 132.549, and the engine gives 132.549. The panel shows both expanded products and "Why +" (each row is a separate route to the loss).
- **The same idea in the backward pass (step 8).** ∂L/∂a_H1 is written as a sum over G1 and G2: (142.766 × 4.000) + (13.181 × −3.000) = 531.524. Each term's contribution is shown when it is selected.

## 4. The ten weight gradients

- **Step 9** calculates them layer by layer, from the output back: G→Out, then H→G, then inputs→H. Each uses ∂L/∂w_i→j = ∂L/∂z_j · ∂z_j/∂w_i→j, where ∂L/∂z_j is the gradient from the earlier stage.
- **They persist.** All ten stay as ∇ labels on the connections and as chips (19 calculated gradients in total). They remain after Back/Next and can be inspected from a chip or by selecting the connection on the network.
- **Hand-over.** A closing line says that no weight has changed. The state (house, completed) carries over to Section 5.

## 5. Section 5 (tracing one weight's gradient)

- It reuses the final state: the network with every forward value and gradient, from the engine if opened directly.
- Selecting any weight shows its paths, the path products, their sum and the engine's value. Paths can be selected one at a time, with the other half-lit, or all together.
- **The change:** the selected factor is now explained by the same derivation panel, directly under the equation, in place of the five-part prose explanation.
- It keeps the closing question ("Now that we know how each weight affects the loss, how can we use these gradients to improve the network's predictions?") and the Stage 3 preview, which is not linked.

## 6. Tests and manual validation

**Unit:** `tests/unit/learning-stage2-backprop.test.ts` has 3 new tests.
- The 19 steps come in order, in stages 1/2/3/4, and the weight steps are exactly the ten weights, grouped layer by layer.
- For every house, every step's equation evaluated from its own factors equals its total and the engine's gradient (to 1e-9).
- Every reused gradient factor equals the value calculated in an earlier step.

**Browser:** `tests/e2e/learning-stage2.spec.ts`.
- **Slide 8:**
  - Forward values for every layer against the engine, plus replay, pause (the layer holds for 3 s) and resume.
  - All four factor kinds of the one-path equation in the panel: all five parts, results, contributions and the dotted incoming factors.
  - The sigmoid substitution; the result against the engine.
  - Two paths: lit and half-lit states, muted rows, path products and the sum against the engine.
  - Every one of the 19 backward equations against the engine.
  - A reused gradient and "Open its equation"; the H1 sum.
  - Next disabled until each stage is complete.
  - All ten ∇ labels; selecting a weight on the network; persistence after Back.
- **Slide 9:**
  - All ten weights, with paths, products and the engine.
  - Every factor of path 2 in the derivation panel (its kind, result and contribution).
  - The result; the closing question; Stage 3 not linked.
- **Also updated:** navigation (nine passages; /10 is not found), "no slide changes a parameter", axe in light and dark themes, and layout at 1920, 1440, 1366, 1280 and 1024 px.

**Manual check.** Screenshots of steps 1–9 with every factor kind, the sum, a reused gradient, the H1 sum and all ten weights, plus Section 5, in light and dark themes. I read each panel to confirm the calculation can be followed from the original operation to the number. One redundancy found this way was fixed: in step 5, the separate sum line repeated the panel's result, so it now appears only while another factor is selected.

**Results**

| Check | Result |
|---|---|
| Typecheck, lint, format, build | Pass |
| Unit tests | 1221 passed (92 files) |
| `learning-stage2.spec.ts` | 18 tests: all passed. 17 in the first full run; the slide 8 test after two fixes to the test itself (see below), then re-run |
| Full Chromium suite | 185 passed, 7 skipped, 0 failed (9.4 min) |

The two fixes were to the test, not the app: Replay already starts playback, so the test no longer presses Play after it; and the test now reads ∂L/∂a_G1 from the right layer of the engine trace.

## 7. Limitations

- **Page length.** The network, the controls and the equation fit at 1440×900, but in the later stages the panel is below the fold at 1280×800 and needs a scroll.
- **Edge labels overlap.** In step 9 the ∇ labels of H1→G2 and H2→G1 overlap where the two connections cross. Every value can still be read from its chip or the panel.
- **Formulas.** They are written in monospaced text with sub- and superscripts, not typeset mathematics.
- **Unused CSS.** Styles of the removed panels (`lr-role`, `lr-strip`, `lr-term-*`, `lr-s5-card`) are still in `learning.css`. They are no longer used by any component.
