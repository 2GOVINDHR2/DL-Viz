# Stage 2 · Section 4 (A deeper network: 2–2–2–1) — implementation report

Decision record: ADR-124. Slide: `#/learning/how-networks-learn/stage-2/8` ("Paths through a 2–2–2–1 network", originally Slide 6). Screenshots of each step (1440×900): `reports/learning-stage2-section4/`.

## 1. Files

| File | Change |
|---|---|
| `src/learn/learning/section4.tsx` | **New.** The guided slide, the five-part term explanations, and the "why multiply" and "why add" panels |
| `src/learn/learning/netdraw.tsx` | **New.** The network drawing helpers, moved out of `Stage2.tsx` unchanged, plus `soft` and `focus` pass-through |
| `src/learn/learning/chain.ts` | Each term also records `kind`, `at`, `from` and its full-precision `nums` (additive) |
| `src/learn/learning/equation.tsx` | Optional `rowClass` (subdued row) and `rowMore` (which rows still have terms to come). A negative path product in a sum is shown in parentheses. |
| `src/learn/page22/viz.tsx`, `page22.css` | `LayeredNet`: optional `soft` (half-lit) and `focus` (singled-out) levels, with an opacity transition |
| `src/learn/learning/Stage2.tsx`, `learning.css` | The old Slide 6 removed; the new one wired in; styles |
| `tests/unit/learning-stage2-section4.test.ts` | **New.** 4 tests |
| `tests/e2e/learning-stage2.spec.ts` | The Slide 8 test rewritten; the accessibility and layout steps for this slide updated |
| `docs/DECISIONS.md` | ADR-124 |

## 2. The slide: six guided steps

The steps are under the learner's control: Back, Next, and "Reveal the next term". Weights cannot be chosen freely; the guide chooses them, and "Reveal all" was removed. There is no quiz or extra exercise. Everything is for the 100 m² house.

1. **One path: H1 → G1.**
   - The path H1 → G1 → Out → L is lit and the rest is faded but legible.
   - The equation shows its four terms with their values.
   - "Why the terms multiply" follows a change of 0.001 in the weight step by step to the loss.
   - The total, 67.817, is shown next to the engine's value.
2. **A first-layer weight: A → H1.**
   - A → H1 → H1 is lit, and H1's two outgoing connections to G1 and G2 are half-lit.
   - The explanation: H1 feeds both G1 and G2, so there are two routes. Neither route is highlighted yet.
3. **Path 1, through G1.**
   - Only A → H1 → G1 → Out → L is lit.
   - The six terms appear one at a time, from the loss backwards. Each opens its explanation as it appears, with its number.
   - Next stays disabled until all six are revealed. Then path 1's contribution (142.410) and its "why multiply" panel appear.
4. **Path 2, through G2.**
   - Path 2 is lit while path 1 stays half-lit, in the network and as a subdued equation row.
   - Its terms are revealed the same way, giving a contribution of −9.861. A note says which three terms the two paths share.
5. **Both paths together.**
   - Both paths are lit.
   - "Why the two paths add" separates multiplication within a path from addition across paths, with ΔL ≈ 142.410·Δw + (−9.861)·Δw.
   - Then: path 1 + path 2 = 132.549, and the engine's backward pass gives 132.549.
6. **Compare and recap.**
   - The comparison table: one path vs two; one product (4 terms) vs a sum of two (6 terms each); 67.817 vs 142.410 + (−9.861).
   - Why the number of paths depends on the connections.
   - The recap sentence, as specified.

## 3. Equation explanations

Each revealed term is explained in five parts, generated from that term's own engine numbers:

- **What is differentiated** (numerator and denominator), with notation notes: ∂ as a partial derivative and why "partial"; z vs a; subscripts; the weight notation; a derivative is a rate, not the quantity.
- **What it tells us.**
- **Where the formula comes from**: the power rule for the squared loss; the linear output sum; the sigmoid derivation from 1/(1 + e^(−z)) to a(1 − a); the weighted sum.
- **With the numbers**: the substitution and result. For example, 0.512 × (1 − 0.512) = 0.250.
- **What it means here, and why the path needs this term.**

Values show three decimals throughout this slide. Every product and sum uses unrounded values.

## 4. Revisiting terms

- Every revealed term stays in the equation and can be selected at any step, including path 1's terms during step 4.
- Selecting a term shows its explanation in the side panel and rings its step in the network. The term's path stays lit, and an earlier path stays half-lit.
- Selecting never changes how many terms are revealed or which step is current.
- Back and Next keep everything already revealed.

## 5. Mathematical checks

**Unit tests**
- **Path structure:** H1 → G1 has one path of kinds [loss, out, sigmoid, weight]. A → H1 has two paths of six terms, through G1 and G2, at the right neurons.
- **Every term's value against its own numbers,** for all 10 weights and all 3 houses:
  - 2(ŷ − y) with ŷ equal to the engine's prediction;
  - a(1 − a) with a = σ(z);
  - the weight;
  - the input or activation.
- **Products and sums:** each path's product is exactly the product of its terms, and the total is the sum over paths. The total equals the engine's backward-pass ∂L/∂w within 1e-10, for every weight and house.
- **Full precision is needed:** multiplying the terms rounded to three decimals would give a different total, which is why the slide computes from unrounded values.

**Browser test.** It walks all six steps and checks:
- the highlight states (lit, half-lit, faded) at each step;
- each new term's explanation and value;
- revisiting terms in steps 3 and 4 without losing any;
- the focus ring and the focused connection;
- the path contributions, the sum against the engine, and the final table and recap;
- Back keeping everything;
- no connection-selection or reveal-all controls.

## 6. Test results

| Check | Result |
|---|---|
| Typecheck, lint, format, build | Pass |
| Unit tests | 1213 passed |
| Full browser suite (Chromium) | 187 passed, 7 skipped (Level 3/4 layout, unreachable), 0 failed. This run was before two final display fixes. |
| `learning-stage2.spec.ts` + `learning-stage1.spec.ts` after those fixes | 33 passed |

The final display fixes were: a negative contribution in a sum shown in parentheses, and no focus rings when the whole result is selected.

The Stage 2 spec covers:
- axe (WCAG 2.1 AA) on every slide in light and dark themes;
- layout at 1920, 1440, 1366, 1280 and 1024 px, with this slide in its widest state (both paths, 12 terms). From 1280 px up, the equation fits without scrolling.

## 7. Limitations

- **One house:** the slide uses only the 100 m² house; there is no house picker, matching the original slide.
- **Long page:** the explanation panel is long, so on smaller desktops the page scrolls below the network and equation.
- **Overlapping labels:** the weight labels "−3" on the two crossing connections H1 → G2 and H2 → G1 sit close together. This predates the change; the diagram is shared.
