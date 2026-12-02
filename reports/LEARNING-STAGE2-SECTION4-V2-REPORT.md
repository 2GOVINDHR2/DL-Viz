# Stage 2 · Section 4: redesigned gradient explanations — report

Decision record: ADR-126. Slide: `#/learning/how-networks-learn/stage-2/8`. Screenshots (1440×900): `reports/learning-stage2-section4-v2/`. These cover step 1, path 1 and path 2 in light and dark themes, and the sum.

## 1. Files inspected

- `src/learn/learning/section4.tsx`: the six steps, `TermDetail`, the `Multiply` panel and the sum panel.
- `src/learn/learning/chain.ts`: `weightChain` terms with `kind`, `at`, `from` and `nums`; `rowMarks`.
- `src/learn/learning/equation.tsx`: `InteractiveEquation`, `EquationExplain`, `selectionMarks`.
- `src/learn/learning/gradients.ts`: `traceHouse` and the engine's backward instructions (dyhat, dz, dIn, dw).
- `src/learn/learning/netdraw.tsx` and `src/learn/page22/viz.tsx`: the network and its lit, half-lit and focus levels.
- `src/learn/learning/section6.tsx`: uses `TermDetail`.
- `learning.css`, and `tests/unit/learning-stage2*.test.ts` and `tests/e2e/learning-stage2.spec.ts`.

**Data flow.**
- **Forward values** (activations a, pre-activations z, ŷ, L) come from the engine trace for the 100 m² house.
- **Weights** come from `useNet('n2221')`.
- **Each local derivative** is a `weightChain` term built from those values.
- **Path contributions** are row products, and the total is their sum.
- **The engine's gradients** are `t.back[…]`.

Nothing new is computed besides running products of those terms.

## 2. Files modified

| File | Change |
|---|---|
| `src/learn/learning/section4.tsx` | New `propagate`, `ComponentPanel` and `Strip`. The slide uses them in place of `TermDetail` and `Multiply`. Shorter step texts; a shorter sum panel. `TermDetail` is kept and exported for Section 6. |
| `src/learn/learning/equation.tsx` | Optional `termClass` prop (marks individual factors). Unused elsewhere, so other slides are unchanged. |
| `src/learn/learning/learning.css` | Styles for the panel, the role table, the strips, the dotted incoming factors and the legend |
| `tests/unit/learning-stage2-section4.test.ts` | One new test (incoming gradients and path shares) |
| `tests/e2e/learning-stage2.spec.ts` | The Slide 8 test checks the new panel, roles, dotted factors, strips and share notes |
| `docs/DECISIONS.md` | ADR-126 |

## 3. Components

- **Reused:** the network (`NetDrawing`/`LayeredNet`, with its lit, half-lit and focus levels), `InteractiveEquation` (every fraction bar, symbol and path is already selectable inside the equation), `EquationExplain` (when a symbol, path or the result is selected), `Guide`, `weightChain`, `rowMarks`, `selectionMarks` and the engine trace.
- **Introduced:**
  - `propagate`, which turns a path into running gradients;
  - `ComponentPanel`;
  - `Strip`, the per-path backpropagation list.

## 4. Selecting a factor

Selecting any factor in the equation, or its row in a strip:
- marks it solid in the equation, and marks the factors before it dotted (the incoming gradient);
- rings its neuron or connection in the network, keeping its path lit and the other path half-lit;
- fills the panel.

The full equation, every revealed value and the step all stay as they are. Selecting another factor never resets anything, and Back and Next keep everything revealed.

**The panel, in five short parts:**
- **Identity:** e.g. ∂a_G2/∂z_G2 · Neuron G2 · Sigmoid derivative · Path 2 (through G2).
- **Measures:** one sentence saying what changes and what is held fixed.
- **Formula:** the relationship, then the derivative, then one line on why it applies here.
  - Sigmoid: a = σ(z) = 1/(1 + e^(−z)) → dσ/dz = e^(−z)/(1 + e^(−z))² = σ(z)(1 − σ(z)) → a(1 − a).
  - Loss: L = (ŷ − y)² → 2(ŷ − y) · 1.
  - Weighted sums: ∂z_j/∂a_i = w(i→j) and ∂z_j/∂w(i→j) = a_i (or the input x_i).
  - Output: ∂ŷ/∂a_G = w(G→Out).
- **Numbers:** the substitution from the trace, e.g. 0.512 × (1 − 0.512) = 0.250.
- **In backprop:** a three-row table — incoming gradient (dotted), × local derivative (solid), = propagated gradient — then one line on what the step converts and the engine's value.

## 5. Incoming gradients and local derivatives

- **The incoming gradient** for a factor is the product of the factors before it along the path, so 1 at the loss.
- **The strips:** under the equation, each path is listed step by step from the loss to the weight, for example:
  - ∂L/∂ŷ = ∂L/∂L × local = 1.000 × 6.349 = 6.349
  - ∂L/∂a_G1 = ∂L/∂ŷ × local = 6.349 × 90.000 = 571.417
  - ∂L/∂z_G1 = ∂L/∂a_G1 × local = 571.417 × 0.250 = 142.766
  - … then to H1 and the weight.
- **∂L/∂a vs ∂L/∂z** are always named separately. The sigmoid step says the incoming gradient is with respect to the activation, and the result is with respect to the pre-activation.
- **Path shares:** from H1 on, the running product is only that path's share. It is labelled "(this path)", including where it is the next step's incoming gradient. The panel then gives the engine's full ∂L/∂a_H1, ∂L/∂z_H1 or ∂L/∂w (the sum over both paths), so a share is never shown as the total.

## 6. The two paths

- **Separate rows:** each path keeps its own equation row of selectable factors and its own strip.
- **Highlighting:** selecting a factor in path 1 lights the G1 route; in path 2, the G2 route. In step 4, path 1 stays visible: half-lit in the network and muted in the equation, but still selectable.
- **The sum panel (step 5):**
  - multiply within a path, add across paths;
  - ∂L/∂w = ∂L/∂w|G1 + ∂L/∂w|G2;
  - 142.410 + (−9.861) = 132.549;
  - the engine's backward pass, also 132.549.

## 7. What stays the same

- The six guided steps: titles, order, Back/Next, the reveal one term at a time, and what each step lights.
- The step 6 comparison table (one path vs two; one product vs a sum of two; the two gradients) and the recap sentence.
- The network drawing.
- Sections 1–3 and 5–6, including Section 6's `TermDetail`.

## 8. Mathematical validation

**Unit tests, for all three houses**
- Running products along both paths of A → H1 equal the engine's ∂L/∂ŷ, ∂L/∂a_G and ∂L/∂z_G.
- At H1 (∂L/∂a_H1, ∂L/∂z_H1) and at the weight, the two paths' shares add up to the engine's values. A single share is shown to differ from the total.
- The existing Section 4 tests still check:
  - every term's value from its own numbers (sigmoid a(1 − a) with a = σ(z); weights; inputs);
  - each path product;
  - the sum against the engine for all 10 weights and 3 houses;
  - that rounding the terms would change the total.

**Browser tests**
- The panel's parts.
- **The loss factor:** incoming 1.000 and propagated ∂L/∂ŷ.
- **G1's sigmoid:** two dotted factors, incoming = the engine's ∂L/∂a_G1, propagated = the engine's ∂L/∂z_G1, and the engine line.
- **Strip values:** every value in path 1's strip equals its running product. Selecting a strip row selects its factor.
- **The share note at H1:** the share and the engine's full ∂L/∂a_H1.
- Every earlier check of the six steps, highlighting, revisiting, sums and the comparison.

## 9. Test results

| Check | Result |
|---|---|
| Typecheck, lint, format, build | Pass |
| Unit tests | 1218 passed (91 files) |
| `learning-stage2.spec.ts` (after the last change) | 19 passed, including axe in light and dark themes and layout at 1920, 1440, 1366, 1280 and 1024 px |
| Full browser suite (Chromium) | 186 passed, 7 skipped, 0 failed. Run on the build before the last change, which only added the "(this path)" labels to incoming gradients. |

## 10. Limitations

- **Page length:** the panel, the strip and the equation together make the page scroll on smaller desktops. The network, the step controls and the equation stay together at the top.
- **Formula text:** the panel's formulas are written in monospaced text with sub- and superscripts, as elsewhere in Stage 2, not typeset mathematics.
- **Explanation styles differ:** Section 6 still uses the earlier five-part prose explanation (`TermDetail`). The brief kept Section 6 out of scope, so the two sections now explain terms differently.
