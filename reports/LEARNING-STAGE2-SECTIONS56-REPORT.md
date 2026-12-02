# Stage 2 · Sections 5–6 (Backpropagation; Tracing one weight's gradient) — implementation report

Decision record: ADR-125. Screenshots (1440×900): `reports/learning-stage2-sections56/`.

## 1. Section 5: Backpropagation, step by step (`/stage-2/9`)

**The forward pass**
- Layers appear in order: inputs, first hidden layer, second hidden layer, output, loss.
- At first only the inputs show values. Each step lights the layer and its incoming connections, sends the previous layer's outputs along them as moving values, and writes the calculation in the side panel. For example: z_H1 = 1.400 × 1.000 + (−0.200) × 2.000 + (−1.100) = −0.100 → a_H1 = σ(z_H1) = 0.475.
- Controls:
  - **Play** advances one layer every 2.6 s.
  - **Pause** and **Resume**.
  - **Next layer** steps by hand.
  - **Replay** starts again from the inputs.
- The backward pass becomes available once the loss has been computed.

**Why go backwards**
- **What it explains:**
  - forward computes the prediction, and the loss measures its error;
  - backpropagation asks the reverse question, so it starts at the loss;
  - the definition of backpropagation;
  - ∂ and why the derivative is "partial";
  - the numerator and the denominator;
  - variable vs value vs derivative vs gradient.
- **Legend:** forward is solid with values above; backward is dashed purple with gradients below and on the connections.

**Four backward stages**
- Each stage is a set of calculation cards, revealed with "Calculate the next". Each card shows the formula with numbers, e.g. ∂L/∂z_G1 = ∂L/∂a_G1 × a_G1(1 − a_G1) = 571.417 × 0.512 × (1 − 0.512) = 142.766.
- The selected card opens its derivation, in this order:
  - what is calculated;
  - why it is needed;
  - the relationship (the original function);
  - the differentiation, step by step;
  - the substitution;
  - what the result means;
  - how it is used next.

1. **∂L/∂ŷ.**
   - Symbols defined.
   - L = (ŷ − y)², with u = ŷ − y; the power rule gives 2u.
   - Inner derivative 1, chain rule, then 2(ŷ − y) with the numbers.
   - The sign interpreted.
2. **G1 and G2.**
   - ∂L/∂a_G = ∂L/∂ŷ × w(G→Out): why the weight is the local derivative, and why it multiplies.
   - ∂L/∂z_G = ∂L/∂a_G × a(1 − a): z vs a, then the sigmoid derivative in four steps, from (1 + e^(−z))^(−1) to a(1 − a).
3. **H1 and H2.**
   - For each H neuron: the route via G1 and the route via G2, each ∂L/∂z_G × w(H→G), shown before their Σ.
   - Why each route is separate, why it is multiplied by its weight, why the routes are added, and why the sigmoid is applied after the sum.
   - Linked to Section 4's two paths.
4. **The ten weight gradients.**
   - First the rule, derived from z_j = Σ w·a + b: ∂z_j/∂w(i→j) = a_i, so ∂L/∂w = ∂L/∂z_j × a_i. Then the ten weights in three groups:
     - Group 1: A→H1, A→H2, R→H1, R→H2;
     - Group 2: H1→G1, H1→G2, H2→G1, H2→G2;
     - Group 3: G1→Out, G2→Out.
   - Each one highlights the weight, its source and its destination, and writes ∇ on the connection.
   - "Finish this group" reveals the rest of a group at once.

**Persistence**
- ∂L/∂ŷ and every ∂L/∂z stay under their neurons, and every computed ∇ stays on its connection. Backward connections stay dashed.
- Earlier stages' results stay as "Earlier results" buttons. Any card can be reopened at any time without changing progress.

## 2. Section 6: Tracing one weight's gradient (`/stage-2/10`)

- **Starting state:** the finished network, with forward values above, ∂L/∂z below and all ten ∇ labels. Nothing is replayed.
- **Weights:** select any of the ten. A → H1 is selected to start, but nothing is required.
- **Paths:** the weight's paths come from `weightChain`, one button per path plus "All paths together".
  - The selected path is lit, the others half-lit, and their equation rows muted.
  - Selecting a term in another path switches to that path.
- **Terms:** any symbol, fraction bar or path in the equation can be selected. A term opens Section 4's five-part explanation, plus "Its part in the path": the path's factors and their product.
- **Side panel:**
  - the weight, its source and destination, and why it has one or two paths;
  - each path's contribution, their sum, and the engine's backward-pass gradient;
  - a line saying whether they agree exactly or differ by a stated rounding error;
  - a counter of weights inspected (out of 10).
- **Conclusion:**
  - backpropagation has calculated the gradients, and the weights have not changed;
  - the question "Now that we know how each weight affects the loss, how can we use these gradients to improve the network's predictions?";
  - the "Next in this experiment" card for Stage 3 · Weight Updates and Observing Learning, "not available yet", with no link.

## 3. How the final state carries over

- `backprop.ts` holds only the selected house and whether Section 5 was completed.
- Both slides compute everything from the engine for that house, so Section 6 shows exactly the network Section 5 finished with. On arrival from Section 5 it says "as Section 5 left it".
- Opened directly, Section 6 computes the same state itself.
- Changing the house on either slide changes it on both.
- Neither slide changes a parameter.

## 4. Removing Section 7 and the new navigation

- The "Putting it together" component, its section name and its passage are deleted.
- `LEARNING_STAGE2_PASSAGES` is now 10, and `stripped.ts` lists 10 addresses. `/stage-2/11` answers "not found".
- The progress bar has 6 sections and 10 segments.
- Stage 2's last slide has Next disabled, and Stage 3 is not linked. Stage 1 → Stage 2 links are unchanged.
- **Slide count:** you expected eight slides after the removal. Stage 2 had 11, after the earlier split of Sections 1–2 into five slides, so it now has 10.

## 5. Files

| File | Change |
|---|---|
| `src/learn/learning/section5.tsx` | **New.** The forward pass, the backward stages, `buildItems` with every derivation |
| `src/learn/learning/section6.tsx` | **New.** Gradient inspection and the Stage 3 transition |
| `src/learn/learning/backprop.ts` | **New.** The house and completion handed from Section 5 to Section 6 |
| `src/learn/learning/Stage2.tsx` | Old Slides 9–11 removed; the new ones wired in; 6 sections, 10 passages |
| `src/learn/learning/section4.tsx` | `TermDetail` exported, with an optional extra part |
| `src/learn/learning/learning.css` | Styles for the new slides; the muted equation row now uses colour, not opacity (WCAG contrast) |
| `src/learn/router.ts`, `tests/e2e/stripped.ts` | 10 passages |
| `tests/unit/learning-stage2-section5.test.ts` | **New.** 4 tests |
| `tests/e2e/learning-stage2.spec.ts` | Slides 9 and 10 rewritten; the Slide 11 test removed; navigation, accessibility and layout updated |
| `docs/DECISIONS.md` | ADR-125 |

## 6. Mathematical validation

**Unit tests, for all three houses.** Every relationship a card displays holds for the engine's own numbers:
- ∂L/∂ŷ = 2(ŷ − y);
- ∂L/∂a_G = ∂L/∂ŷ × w(G→Out);
- ∂L/∂z = ∂L/∂a × a(1 − a) for G and H;
- ∂L/∂a_H = Σ ∂L/∂z_G × w(H→G);
- all ten ∂L/∂w = ∂L/∂z_j × a_i;
- the forward z = Σ w·a + b, ŷ and L.

Computing traces leaves the network's parameters unchanged. Section 4's tests also still check every weight's chain-rule total against the engine, and the earlier Stage 2 tests check the engine against a hand-written backward pass and finite differences.

**Browser tests**
- **Slide 9 (the 140 m² house):**
  - **Forward pass:**
    - nothing beyond the inputs at first;
    - Play advances on its own, Pause holds (still stage 2 after 3 s), and Resume continues;
    - Next layer, and Replay back to the inputs;
    - each layer's value and z.
  - **Backward pass:**
    - every card value equals the engine;
    - the route contributions add up to ∂L/∂a_H;
    - notes persist under the neurons, and the dashed connections go 0 → 1 → … → 11.
  - **Weights:** an earlier result reopens without loss; the groups appear in order; all ten ∇ labels and cards equal the engine.
  - **Hand-over:** Next leads to Section 6 with the same house and values.
- **Slide 10:**
  - Opened directly, it shows all ten ∇ labels from the engine.
  - **All ten weights selected:** path counts, each path's product, the sum and the engine's value all match.
  - **A → H1:** a single path is lit with the other half-lit and its row muted; every term of path 2 is inspected with its explanation and contribution; "All paths" restores both.
  - The question and the Stage 3 card are present, with no link and Next disabled.
- **No parameter changes:** after interacting with Slides 7 and 10, the networks still compute their starting values.

## 7. Test results

| Check | Result |
|---|---|
| Typecheck, lint, format, build | Pass |
| Unit tests | 1217 passed (91 files) |
| `learning-stage2.spec.ts` | 19 passed: every slide, axe on all 10 slides in light and dark themes, and layout at 1920, 1440, 1366, 1280 and 1024 px |
| Full browser suite (Chromium) | 186 passed, 7 skipped (Level 3/4 layout, unreachable), 0 failed |

**Found and fixed during testing**
- The muted equation row failed WCAG contrast. This affected Section 4 too, but its axe step never reached that state.
- Slide 9's controls sat below the window at 1280×800.

## 8. Limitations

- **Slide 9 is long:** Stage 4's ten cards and the derivation panel make the page scroll on smaller desktops. The network and the step controls stay together at the top.
- **One house at a time:** both slides follow a single house, as in Sections 3–4. The dataset's MSE gradient (the mean over the three houses), shown on the removed Section 7, is left for Stage 3.
- **Overlapping labels:** the ∇ labels on the crossing connections H1→G2 and H2→G1 sit close together. The diagram is shared with the other slides.
- **Shared state is per session:** the house and completion last until the page is reloaded, as with the other Stage 2 state.
