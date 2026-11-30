# Level 1 · Experiment 03 — Stage 5 Implementation Report

**The Part 4 story and Part 2's composition**

| | |
|---|---|
| **Commits** | `77e138e` (implementation) and this report |
| **Decision record** | ADR-112 in `docs/DECISIONS.md` |
| **Plan** | Stage 1 audit, section E, Stage 5 (C1, C2, C5, R1) |
| **Stage 6** | Not started; waiting for approval. |

## 1. What was built

### Part 4 — "Walk through it in three steps" (C5)

A panel above the two graphs with three step buttons and one explanation. Each step sets the real network, so the graphs, score, output panel and calculation all follow. The texts come from two engine runs at the learner's own hidden biases, one with no activation and one with ReLU, so they stay true when the biases are changed.

| Step | What it does | What it says at the default biases (from the engine) |
|---|---|---|
| **1 · No activation** | Sets no activation. | "The hidden layer places the four examples at (0, 0) → (0, −1), (0, 1) → (1, 0), (1, 0) → (1, 0), (1, 1) → (2, 1). Without an activation, the hidden layer only moves the points along one straight line, with the two 1s between the two 0s, so no straight line can split them. (0, 1) and (1, 0) land on the same spot. The output neuron gets 3 of 4 right." |
| **2 · Apply ReLU** | Sets ReLU, and **(0, 0) slides up from (0, −1) to (0, 0)** in the hidden-space graph. | "ReLU turns every negative hidden value into 0 and leaves the others as they are. (0, 0) moves from (0, −1) to (0, 0); the other three stay where they were. Watch the hidden-space graph: each moving point slides from its old position to its new one (the positions in between are drawn only to show the movement)." |
| **3 · The output neuron's line** | Keeps ReLU and highlights the line in the hidden-space graph, with its explanation. | "Its straight line, z = 0, now has (0, 1) and (1, 0) on the output-1 (shaded) side and (0, 0) and (1, 1) on the output-0 side: 4 of 4 correct. That is XOR: after ReLU, one straight line is enough." |

How the walk-through behaves:
- **Other biases.** With different biases the texts report what actually happens. With no negative hidden values, step 2 says "no point moves". When ReLU doesn't fix XOR, step 3 names the examples on the wrong side.
- **The movement.** Points move over 0.9 s, between two engine results; only the start and the end are calculated.
  - **Reduced motion:** with the operating system's reduce-motion setting on, the points appear at their new places at once.
  - **Phones:** step 2 first brings the hidden-space graph into view, then plays.
- **One set of axes.** During the walk the hidden-space graph uses a frame that fits both activations, so the movement doesn't change the scale. Outside the walk the frame is the one approved in Stage 2.
- **Leaving the walk.** Using any other Part 4 control ends it.

### Part 4 on narrow screens — the linked line (R1)
Below 1000 px the two graphs are stacked, so the linked hover between them can't be seen. Each graph card therefore shows the followed example's whole path, e.g. "Followed: input (0, 0) → hidden (0, −1) → output 1 ✕". The line is hidden on desktops, where the graphs sit side by side.

### Part 2 — what connects the plots, and the overlay (C3)
- **Plot headers.** Each plot now opens with how it was reached, plus that layer's two equations:
  - Plot ① opens with "Start: no layer yet".
  - Plot ② opens with "① → Layer 1 (Turn) → ②", followed by "x′ = (x₁ × 0.866) + (x₂ × −0.500) + 0.000" and the y′ equation.
  - Plot ③ opens the same way, with Layer 2.
  - The headers share one height, so the three plots line up.
- **The overlay.** After "Find the single layer", a checkbox lays the single layer's result over ③ as dashed rings and a dashed grid. A key derived from the engine's comparison says: "Every ring sits exactly on a Layer 2 point, and every dashed line on a grid line." Choosing a new layer clears the overlay.

### Part 1 — the one affine sentence (C2)
The Shift preset, the only preset with non-zero biases, adds: "Strictly, adding a bias makes a layer an affine transformation; we keep saying “linear layer”, as most people do." No other new terminology.

## 2. Files changed

| File | Change |
|---|---|
| `src/learn/level1/Experiment03.tsx` | `walkSteps`, `useTween`, the walk panel, the walk frame (`xorNetRun(s, frameFrom)`), the linked line, `LayerLink`, the overlay, the Shift sentence. |
| `src/learn/viz/TransformPlot.tsx` | Opt-in `overlay` (dashed rings). Pages that don't use it are unchanged. |
| `src/learn/learn.css` | Stage 5 styles: walk panel, steady text height, linked line, Part 2 headers, overlay control. |
| `tests/unit/level1-exp03-stage5.test.ts` | New (22 tests). |
| `tests/e2e/level1-exp03-stage5.spec.ts` | New (9 tests). |
| `scripts/exp03-stage5-shots.ts` | New screenshot script. |
| `reports/screenshots/exp03-stage5/` | 10 screenshots (5 views × 2 widths). |
| `docs/DECISIONS.md` | ADR-112. |

## 3. Tests

### Unit: `tests/unit/level1-exp03-stage5.test.ts` (22 tests)
- **Default biases.** Step 1 places every example where the engine puts it and gives the engine's score. Step 2 names exactly (0, 0), from (0, −1) to (0, 0). Step 3 puts each example on the side given by the engine's output, giving 4 of 4.
- **No negative hidden value** (biases 0.5 / 0.5): step 2 says no point moves, word for word.
- **16 bias settings:** a point is named as moving exactly when the engine moved it. The score matches, and every example on the wrong side is named.
- **Shared frame:** during the walk it contains both the no-activation and the ReLU points; outside the walk it is not widened.
- **Affine sentence:** only on Shift, the only preset with non-zero biases.

### Browser: `tests/e2e/level1-exp03-stage5.spec.ts` (9 tests, Chromium)

| Test | What it checks |
|---|---|
| Step-through | Step 1 sets no activation and states the positions and 3 of 4, and the frame reaches −1. Step 2 sets ReLU. Sampling (0, 0)'s position every 70 ms finds positions strictly between start and end, and the end is above the start. Step 3 says 4 of 4 and "That is XOR", and the line chip and the graph are marked. |
| Reduced motion | The point is at its new place within 60 ms and doesn't move afterwards. |
| Leaving the walk | A bias change un-presses all steps, resets the text, and the frame returns to its usual size. |
| Phone (390 × 844, touch) | The linked line on both cards and its path text. Tapping a point updates it. Step 2 brings the hidden graph on screen, and the line follows the new hidden position. |
| Desktop | The linked line is hidden. |
| Part 2 links | The Turn equations in the ② header. Choosing Shift for Layer 2 updates ③'s header. |
| Part 2 overlay | 8 rings, each within 0.5 px of a Layer 2 point, with the "exactly" key. A new layer clears it. |
| Part 1 | The affine sentence appears with Shift and disappears with Turn. |
| Accessibility | axe (WCAG 2.1 AA) of the walk at step 3 with the overlay on, in light and dark themes: no violations. |

**Earlier stages.** Their tests pass unchanged: Experiment 01 and the Experiment 03 tests from Stages 2, 3 and 4. Including those, 42 browser tests pass across the Experiment 01 and 03 specs.

## 4. Screenshots
Files are in `reports/screenshots/exp03-stage5/`, each at 1440 and 390:

| File | Shows |
|---|---|
| `part1-shift` | The Shift preset with its sentence. |
| `part2-overlay` | Layer headers with equations; the overlay on ③. |
| `part4-step1` | Step 1. |
| `part4-step2-moving` | The screen mid-movement: on the phone, (0, 0) caught halfway with its trail ring. |
| `part4-step3` | Step 3, with the line explained and highlighted. |

## 5. Full regression results
This is one clean run on `77e138e`, with no source changes during the run.

| Check | Result |
|---|---|
| Lint (`eslint --max-warnings=0`), Prettier, type check | Pass |
| Unit tests | **1057 / 1057** pass (77 files; includes the 22 new Stage 5 tests) |
| Gradient checks | 54 / 54 pass |
| Repeatability (determinism) | 18 / 18 pass |
| Production build | OK |
| Browser tests, full suite (Chromium) | **227 / 227** pass (218 existing tests plus 9 new Stage 5 tests). No failures or flakes. |

What the browser suite covers:
- Experiments 01 and 02, unchanged.
- Every Experiment 03 spec, for Stages 2–5.
- The site-wide layout spec across Levels 1–4 at five widths.
- The accessibility spec in light and dark themes.
- The capability inventory: the new controls (`walk:1–3`, `overlay`) are additions, and nothing was removed or renamed.
- The control audit, every Level 1–4 experiment spec, and the performance and study-mode checks.

## 6. Remaining limitations
- **Phone text heights.** The walk text needs 176–282 px depending on the step. A fixed reservation that large would leave a big empty box, so on phones it reserves less. Pressing a step button can therefore move the graphs below by a few lines. It never happens while a slider is being used.
- **Equivalent-layer decimals.** Part 2's single-layer equation still shows four decimals (e.g. 1.3856) when the Turn preset is involved. That is the existing exact-precision rule (`precisionFor`), not new behaviour.
- **Animation scope.** Only the change of activation animates, inside the walk. A bias change shows trails (Stage 4) without movement, so the graph never animates while a slider is dragged.
- **Engine wording.** The engine-related wording ("Live engine calculation", "The engine ran both versions…") is Stage 6.
