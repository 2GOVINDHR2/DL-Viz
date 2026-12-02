# Stage 2 · Section 4 · final step: inspecting the ten weight gradients — report

Decision record: ADR-128. Slide: `#/learning/how-networks-learn/stage-2/8`, step 9 ("Backward 4: all ten weight gradients"). Screenshots: 1440 px wide, in `reports/learning-stage2-final-inspection/light` and `/dark`. They cover:
- the state right after completion;
- G1 → Out (a factor);
- H2 → G1 (the sigmoid);
- A → H1 (both paths, path 2, a factor in path 2, switching to path 1);
- R → H2 (selected on the network, its weight factor);
- opening the backward step, then returning.

## 1. How the final step was redesigned

The step works as before until the tenth gradient is calculated. Then the same step turns into an inspection state. It keeps the network, the forward values, the dashed backward pass, the ∂L/∂z notes and all ten ∇ labels.

**What appears, top to bottom:**
1. **One lead line:** "All ten calculated. Select a weight for its complete chain rule, a path, then any factor."
2. **The ten weight gradients by layer:** Input → H, H → G, G → Out.
3. **The nine intermediate gradients,** in a "Backward pass" row.
4. **The backward-pass form** of the selected weight, e.g. ∂L/∂w_A→H1 = ∂L/∂z_H1 · ∂z_H1/∂w_A→H1 = 132.549 × 1.000 = 132.549, with "Open that step".
5. **The path buttons,** each with its product.
6. **The complete chain-rule equation.**
7. **The derivation panel.**
8. **The contribution line:** path 1 + path 2 = total · engine, shown while a factor is selected.
9. **A one-line closing** that points to Section 5.

On completion, the weight just calculated (G2 → Out) opens straight away, so the step is usable at once.

## 2. Inspecting all ten gradients

- **Selecting a weight.** Each weight is a button in the layer list, and its connection on the network does the same. The selected one is pressed, and inspected ones get a ✓.
- **What it updates:**
  - the network: the weight's connection is selected and its route is lit;
  - the equation: the full `weightChain`;
  - the backward-pass form, the paths and the panel (its result and the engine's value).
- **Values.** Every value is the engine's, from `traceHouse`. Changing weights does not recalculate the pass: "Calculate the next" stays at 10 of 10.

## 3. Selecting individual factors

Every fraction bar in the equation is selectable. Selecting one:
- marks it in the equation, with the factors before it dotted;
- rings its neuron or connection in the network;
- fills the panel with Original operation → Differentiate → Substitute → Result → Contribution;
- marks its path's term in the contribution line.

The whole equation stays visible. A selected factor stays selected until another is chosen; switching paths or weights does not reset the completed pass.

## 4. Single-path and multiple-path weights

- **H → G and G → Out (one path each).** The label reads "One path", with a single route button, e.g. H2 → G1 → Out → L = 64.269. There is no extra path or sum.
- **Input → H (two paths each).** For example, A → H1 = 142.410 (through G1) + (−9.861) (through G2) = 132.549; the engine gives 132.549.
  - Path 1 or path 2 can be selected alone. The other is half-lit in the network and muted in the equation.
  - "Both paths" lights both. In the panel, the result shows each product, the sum and the engine.
  - Selecting a factor in the muted path switches to that path.
  - All path products come from `weightChain` on the engine's forward values; the unit tests check that they add up to the engine's gradient.

## 5. Components reused

| Component | Role |
|---|---|
| `InteractiveEquation` | the equation, factor selection, muted rows, dotted incoming factors |
| `DerivationPanel` | the derivations, results, contributions and engine line |
| `weightChain` and `rowMarks` | the path-by-path chain rule and its network marks (same as Section 5) |
| `backChains` | the backward-pass form and the gradient values |
| `LayeredNet` | the network's lit, half-lit and focus levels, and selecting a connection |

The only new UI is the layer-grouped weight list, the path buttons and the contribution line.

## 6. Tests and manual validation

**Browser (slide 8 test):**
- **All ten weights:** the pressed state; rows and factor counts equal to `weightChain`; the result and the engine; the backward form; path counts and products; the weight's neuron lit.
- **Selection:** selecting H2 → G1 on the network.
- **A → H1 path by path:**
  - path 2: pressed, path 1 muted, G2 lit, G1 half-lit, the path result;
  - a between-layer factor: its derivation, its substitution (the weight −3.000), its contribution, the marked term and the sum;
  - all 12 factors stay visible;
  - selecting a factor in path 1 switches the path while the weight stays selected;
  - "Both paths": the sum and the engine.
- **Navigation:** opening the backward step and coming back; Back/Next keeps all ten, with no recalculation.

**Other checks:** the full Stage 2 spec passes (18 tests, including axe in light and dark themes and layout at 1920, 1440, 1366, 1280 and 1024 px). Unit tests: 1221 passed. Typecheck, lint, format and build pass. Full Chromium suite on this build: 185 passed, 7 skipped, 0 failed.

**Manual:** I selected and inspected representative weights from all three layers in light and dark themes: G1 → Out, H2 → G1, A → H1 path by path, and R → H2 from the network. In each case the network, equation, panel and contribution line agreed.

**Fixed during the manual check:**
- the weight chips had no border;
- the selected path button did not look pressed (also in Section 5);
- for single-path weights, the sum line repeated the value ("= 3.253 = 3.253").

## 7. Limitations

- **Page length.** The inspection state adds two rows of chips and a path row, so the derivation panel is below the fold at 1440×900 and needs a scroll.
- **"Both paths" highlighting.** With both paths shown, selecting a factor rings only that factor; its path is not separately emphasised in the network. Selecting a path does that.
- **Overlapping labels.** The ∇ labels of H1 → G2 and H2 → G1 still overlap where the two connections cross.
- **Naming.** The second input is named R (rooms) in this network, not B.
