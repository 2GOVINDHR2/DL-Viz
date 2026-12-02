# Stage 2 · Sections 1–2 redesign — implementation report

Decision record: ADR-123. Screenshots (1440×900): `reports/learning-stage2-sections12/`.

Stage 2 now has 11 slides:

| Address | Slide | Status |
|---|---|---|
| `/1` | 1 · Nudging one parameter | redesigned |
| `/2` | 2A · From parameter changes to rate of change | new |
| `/3` | 2B · Understanding the gradient visually | new |
| `/4` | 3A · An interactive photo editor | new |
| `/5` | 3B · A mathematical chain of effects | redesigned |
| `/6` | 4 · The chain rule, step by step | unchanged |
| `/7`–`/11` | 5–9 | unchanged |

No slide changes the network's parameters. There is no gradient descent, learning rate or training.

## 1. Summary of the changes

**Slide 1 — Nudging one parameter**
- **Controls.** Choose w or b. Nudge it down or up as often as you like; nudges add up (0.400 → 0.401 → 0.402 …). Choose the step size (w: 0.0001, 0.001 or 0.01; b: 0.1, 0.5 or 1). Reset the selected parameter, or reset both. The control always shows the parameter, its original value, its current value with the change, and the size of the next step. The other parameter is shown as "held fixed".
- **Results (right side, always visible, update on every nudge):**
  - Before and after parameter values, with the changed one marked.
  - A prominent MSE card: original → current (large), the signed change and its size, and "▼ Loss decreased" (green) or "▲ Loss increased" (red). The text and arrow say it as well as the colour.
  - A prediction table: house, actual, before, after and change. Changed rows are highlighted, and new values flash briefly.
  - A sentence built from the actual result: which way the predictions moved, which houses got closer to or farther from their actual price, and by how much the loss changed. For example, w +0.001 brings the 100 m² and 140 m² houses closer and moves the 210 m² house farther away; overall the loss falls by 0.122.
- **Guide:** choose, nudge once, nudge again (the changes add up), restore.

**Slide 2A — From parameter changes to rate of change**
- **Layout:** controls on the left (w only, b held fixed, plus a "Use the example: w = 0.401" button). On the right, four steps revealed one at a time; earlier steps shrink to a one-line summary.
- **The four steps:**
  1. **Change w:** w_old = 0.400 → w_new = 0.401, and why.
  2. **Δ and ΔMSE:** what Δ means; ΔMSE = MSE_new − MSE_old = 18.8779 − 19.0000 = −0.1221, so the loss decreased.
  3. **Δw and the ratio:** Δw = 0.001; why we divide; ΔMSE/Δw = −0.1221 / 0.001 = −122.1, stated as an estimate over a finite interval.
  4. **The gradient:**
     - ∂MSE/∂w, with each symbol explained, and the difference between Δ/Δ and ∂/∂.
     - A compact per-house table of 2(ŷ − y) × area = ∂ℓ/∂w, taken from the engine's backward pass.
     - Their mean: (−1000 − 1120 + 1680)/3 = −146.667.
     - Why −122.1 and −146.667 differ, what the sign and size mean, and the bias gradient ∂MSE/∂b = −3.333.
- **Precision:** MSE values are shown to four decimals, so ΔMSE and the ratio are consistent: −0.1221 and −122.1, rather than −0.122 and −122.

**Slide 2B — Understanding the gradient visually**
- **The graph:** a large graph of MSE against w (bias held fixed), with the current point and its tangent. Underneath is a ∂MSE/∂w readout labelled "slope of the tangent". Selecting it, hovering over it or focusing it highlights the tangent (solid and thicker).
- **Controls:** the same controls and the same state as Slide 1, so a change on either slide shows on the other. A line says what is varying and what is held fixed. Nudging b redraws the curve for the new b.
- **Three guided signs:**
  - negative at 0.400;
  - about zero at 0.403 (∂MSE/∂w = 0.733, shown as "≈ 0 (0.733)");
  - positive at 0.404.

  Each sign has its own explanation. The zero explanation adds that a zero gradient is not always a minimum in general, but here the curve is a single convex bowl. Once zero has been reached, the slide also shows the exact zero, w ≈ 0.40299.
- **Closing** leads into Section 2.

**Slide 3A — An interactive photo editor**
- **The pipeline:** Original → Brightness → After brightness → Contrast → Final image, three pictures in a row, with brightness and contrast controls beneath. Each control has repeated ± nudges, a step of 5, 10 or 25, and a reset.
- **Propagation:**
  - Changing brightness updates the middle picture at once, cross-faded. The final picture follows 260 ms later, and the arrows light up in order.
  - Changing contrast updates only the final picture.
- **Text:** a short explanation for the operation just used, a four-step guide ending with "change brightness again and watch the final picture change", and the conclusion sentence word for word.
- **No scoring:** the slide says that brighter or more contrasted is not automatically better.

**Slide 3B — A mathematical chain of effects**
- **The chain:** a short bridge from the photo editor, then three boxes (Input x, Intermediate a = 2x, Final output L = a²) joined by "× 2" and "square" arrows. Each box shows its equation with numbers.
- **Controls:** repeated ± nudges of x (step 0.01, 0.1 or 1) and a reset.
- **Propagation:** a change appears in x at once, then in a, then in L, each box lighting as it updates.
- **Changes:** Δx, Δa and ΔL from the original (3.01 gives +0.01, +0.02 and +0.2404), and a sentence describing them.
- **x is an input:** that it is an input, not a network weight, is part of the explanation.
- **Closing** leads into Slide 4. The chain rule itself is not shown here.

## 2. Files

**Created**

| File | Purpose |
|---|---|
| `src/learn/learning/section1.tsx` | Slides 1, 2A, 2B; the parameter controls; the loss graph |
| `src/learn/learning/section2.tsx` | Slides 3A, 3B |
| `src/learn/learning/nudge.ts` | The shared trial copy of w and b (cumulative nudges, steps, resets) |
| `src/learn/learning/Nudger.tsx` | The nudge control used on all five slides |
| `src/learn/learning/photo.ts` | The generated photograph; brightness, contrast, and the pipeline |
| `src/learn/learning/guide.tsx`, `math.tsx` | The guided-steps list (moved out of `Stage2.tsx`); fractions and equation lines |
| `tests/unit/learning-stage2-sections12.test.ts` | 13 unit tests |

**Modified**

| File | Change |
|---|---|
| `src/learn/learning/Stage2.tsx` | Old Slides 1–3 removed; 11 passages |
| `src/learn/learning/gradients.ts` | `neuronLayers`, `neuronDataset`, `lossCurve`, `zeroGradientW`, `signOf` |
| `src/learn/learning/learning.css` | Styles for the new slides; the Stage 2 type scale |
| `src/learn/router.ts`, `tests/e2e/stripped.ts` | 11 passages |
| `tests/e2e/learning-stage2.spec.ts` | New tests for Slides 1–5; old Slides 4–9 renumbered to 6–11 |
| `docs/DECISIONS.md` | ADR-123 |

## 3. How the graph and the tangent come from the engine

- **The curve:** `lossCurve(b, lo, hi)` samples 81 weights and runs the engine (`runNetwork`) at each one, with b fixed at the current trial bias. Those MSEs are the points of the curve.
- **The current point:** the trial weight and its MSE from `runNetwork`.
- **The tangent:**
  - Its slope is `neuronGradients({w, b}).dw`: the mean of the engine's per-house backward-pass gradients.
  - It is drawn through the point: from (w − h, MSE − g·h) to (w + h, MSE + g·h).
  - The SVG carries those four numbers, so the tests check the slope and the point directly.
- **The flat point:** `zeroGradientW(b)` bisects on the sign of the engine's gradient.
- **The plotted range:** centred on that flat point and widened to keep the current weight in view.

## 4. Mathematical validation

**Unit tests**
- **Per-house gradients (Slide 2A):** −1000, −1120 and 1680 (= 2(ŷ − y)·area, and 2(ŷ − y) for b). Their mean is −146.667, and −3.333 for b. They agree with `neuronGradients` and `runNetwork` at four parameter settings.
- **The worked example:** 19 → 18.8779, ΔMSE = −0.1221, ΔMSE/Δw = −122.1.
- **The curve:** convex quadratic (constant, positive second differences at three biases). The engine gradient equals the curve's central-difference slope at four weights.
- **The flat point:** equals Σ area·(y − b) / Σ area², and is a minimum.
- **The signs:** negative at 0.400, zero at 0.403, positive at 0.404.
- **The trial state:**
  - Nudges add up: 0.403, then 0.393 with a 0.01 step.
  - Reset one and reset all work; the example sets w = 0.401.
  - The network's own parameters are never written.
- **The photo:** brightness and contrast are checked on exact pixels, including clamping and alpha. The order matters: final = contrast(brightness(original)), not contrast(original) and not the reverse.
- **The chain:** 3 → 6 → 36, and 3.01 → 6.02 → 36.2404.

**Browser tests** check the same numbers on screen, after real clicks:
- Every prediction and MSE after 1, 2 and 3 nudges, and after a step change, a bias nudge, reset b and reset all.
- Slide 2A's equations, word for word.
- Slide 2B's point, tangent slope and sign at each nudge, against the engine and a finite difference. The curve has 81 points and is convex. Changing b on 2B shows on Slide 1.
- Slide 3A's canvases pixel for pixel: intermediate = brightness(original, 20); final = edit(original, 20, 25). After another brightness change, final = edit(original, 10, 25). After both resets, final = original.
- Slide 3B's staged values (a lights up before L), cumulative and reversed nudges, a step of 1, and reset.
- Stage 1 still shows the network's ₹40 lakh prediction afterwards.

## 5. Test results

| Check | Result |
|---|---|
| Typecheck, lint, format, build | Pass |
| Unit tests | 1209 passed (89 files), including 24 for Stage 2 |
| `learning-stage2.spec.ts` | 20 passed: Slides 1, 2A, 2B, 3A and 3B; Slides 6–11 unchanged in behaviour; no parameter changes; axe on all 11 slides in light and dark themes; layout at 1920, 1440, 1366, 1280 and 1024 px |
| Full browser suite (Chromium) | 187 passed, 7 skipped (Level 3/4 layout, unreachable), 0 failed |

**Problems found and fixed along the way**
- **Photo editor, stale value:** a delayed brightness update carried a stale contrast value, so resetting both quickly left the final picture wrong. The pixel test caught it.
- **Photo editor, redraw loop:** the pictures redrew on every render. They now redraw once per change.

**Typography and equation audit**
- I scanned all 11 slides, after their interactions, in both themes, for any container clipping its content vertically. None was found.
- Equation crops at 2× zoom (Slides 4, 6, 9 and 10) show superscripts, subscripts and fraction bars intact.
- Changes:
  - one type scale for lede, body, hints, notes, diagram labels and calculations;
  - superscripts and subscripts on a zero line-height;
  - the chain diagram's "a = 2x" and "L = a²" labels enlarged from 12 to 17 px.

## 6. Limitations

- **The photograph is generated** (`photo.ts`, a seeded landscape), not a real photo. No image file or licence was needed. It looks like a dim lakeside at dusk, not like a camera image.
- **"About zero" on Slide 2B:** with 0.001 steps the closest weight to the minimum is 0.403, where ∂MSE/∂w = 0.733. Anything with |∂MSE/∂w| < 2 is shown as "≈ 0", together with the exact zero, 0.40299.
- **Slide 2A's starting point:** it uses the network's original weight as w_old and the current trial bias as the fixed b. With the original bias it reproduces 19.0000 → 18.8779. If b was nudged on Slide 1, the same steps run at that b, with all numbers recomputed.
- **Shared trial state:** it lasts for the session, as the Stage 1 parameters do. Leaving Stage 2 does not reset it.
- **Number formats on Slides 5–9** (e.g. 142.8 next to 13.181) were left as they were, since those slides were out of scope.
