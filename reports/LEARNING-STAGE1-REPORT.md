# Learning · How Neural Networks Learn · Stage 1: Loss and Prediction Error — implementation report

Address: `#/learning/how-networks-learn/stage-1/1` … `/5`. You reach it from Home ("Learning · How Neural Networks Learn") or the navigation ("Learning").

Decision record: ADR-120 in `docs/DECISIONS.md`. Stages 2 and 3 are recorded in `docs/FUTURE-WORK.md`. Screenshots (1280×800): `reports/learning-stage1/`.

## Audit before building

**Reused:**
- the passage shell (`src/learn/passages/PassagePage.tsx`): one slide at a time, progress bar, previous and next, keys, kept state;
- Page 2.2's network diagram (`LayeredNet`) and the curriculum pages' styles;
- the shared `ValueSlider` (drag, keys, exact-value field);
- the engine (`probe`).

**What the audit found about the engine:**
- Its MSE loss is the mean of (ŷ − y)², reported for each example.
- It also records each example's backward instructions, which Stage 2 will use.

Pages 2.1–2.3 and the engine are unchanged. The only shared changes are the navigation link names (section 2).

## 1. Stage 1: the five slides

A **stage bar** sits above the slides. It shows "Learning · How Neural Networks Learn", with Stage 1 marked as current, and Stages 2 and 3 marked "not yet available" (they are not links). The house-price example runs through every slide.

1. **A prediction is not always correct.**
   - The network turns a 100 m² house into a prediction of ₹40 lakh, run by the engine, shown beside the actual price of ₹45 lakh.
   - "How well did the network perform?" Three answers, each with feedback.
   - Then: "To understand how well a network performs, we need a way to measure how far its predictions are from the actual values."
   - No formula on this slide.
2. **Measuring prediction error.**
   - A number line with the actual price fixed at 45 and a movable prediction (marker, distance bracket). The prediction is set with the slider, its exact-value field, or "Try 40 / 45 / 50", and can be reset to the network's prediction.
   - It shows the signed error (45 − ŷ, with its sign), the absolute error, and whether the network under- or over-estimates, or is exact.
   - 40 → +5, 50 → −5, absolute error 5 for both.
   - Key takeaway, as given in the spec.
3. **From prediction error to loss.**
   - Why signed errors are not enough: +5 and −5 add up to 0.
   - The formula L = (y − ŷ)², with what y, ŷ and L stand for.
   - The same prediction control as slide 2. A curve of squared error against the prediction marks the current point, and the slide shows the prediction, actual, absolute error and squared error, e.g. (45 − 40)² = 25.
   - A table of errors 1–5 and their squares (2 → 4, 4 → 16), and the three observations: never negative, symmetric, larger errors penalised disproportionately.
   - No gradients or derivatives.
4. **Mean squared error.**
   - The formula MSE = (1/n) × Σ (yᵢ − ŷᵢ)².
   - The three houses, each with its own slider, actual price, predicted price and squared error (in a table and as a bar). The MSE is shown as a calculation, (25 + 16 + 16) / 3 = 19 lakh², and as a line across the bars.
   - Why the sum is averaged, how to read MSE (lower or higher, the effect of a few large errors), and that its units are lakh², not lakh.
   - A reset back to the network's predictions, and a line giving the engine's MSE for the network's own predictions (19 lakh²).
5. **Loss functions, and what comes next.**
   - A table: MSE for regression, binary cross-entropy for binary classification, categorical cross-entropy for multiclass classification. Information only, no derivations.
   - The closing question, as given in the spec, and a "Next in this experiment" card: Stage 2 · Gradients and Backpropagation, same network, houses and predictions, not available yet.

## 2. Files created and modified

**Created**

| File | Purpose |
|---|---|
| `src/learn/learning/experiment.ts` | The experiment shared by all three stages: the houses, the network (price = w · area + b, starting at w = 0.4, b = 0), the engine run (`runNetwork`: predictions, per-house loss, MSE), the shared parameter state (`useParams`, `setParams`, `resetParams`), and the list of stages |
| `src/learn/learning/loss.ts` | `signedError`, `absoluteError`, `squaredError`, `mse`, `sumSquared` |
| `src/learn/learning/format.ts` | Number formatting for lakh and lakh² |
| `src/learn/learning/viz.tsx` | `PriceLine`, `LossCurve`, `SquaredBars` |
| `src/learn/learning/Stage1.tsx`, `learning.css` | The five slides, the stage bar, styles |
| `tests/unit/learning-stage1.test.ts` | 7 unit tests |
| `tests/e2e/learning-stage1.spec.ts` | 14 browser tests |

**Modified**

| File | Change |
|---|---|
| `src/learn/router.ts`, `available.ts`, `LearnApp.tsx`, `pages/Home.tsx` | Route, allow-list entry, page and Home button |
| `src/learn/Shell.tsx` | Navigation link and breadcrumb. With seven entries the header no longer fit on one row, so the curriculum links now read "Page 2.1", "Page 2.2", "Page 2.3" and "Learning", each with its full name as a tooltip. |
| `tests/e2e/stripped.ts`, `stripped-ui.spec.ts`, `page22.spec.ts`, `page23.spec.ts` | Reachable list, and the new link names |
| `docs/DECISIONS.md`, `docs/FUTURE-WORK.md` | ADR-120, and Stages 2 and 3 |

## 3. How the interactive loss calculations work

**The network's predictions and loss**
- These come from the engine: `runNetwork(params)` runs one `probe` of the neuron over the three houses, with MSE loss.
- It returns each prediction, each house's (ŷ − y)², and their mean.
- Slides 1–4 read the network's predictions from the shared parameter state, so a later stage that changes w or b changes what Stage 1 shows.

**The learner's predictions**
- Each slide keeps the predictions being tried in its own state, starting at the network's values.
- On every change, `loss.ts` recomputes the signed, absolute and squared errors and the MSE, and the slide redraws:
  - the numbers;
  - the number line (marker position and distance);
  - the curve point;
  - the bars and the MSE line.

  Nothing on these slides is a fixed number; even the starting 40, 56 and 84 come from the network.
- Resetting a slide puts the network's predictions back.

**Consistency.** Unit tests compare `loss.ts` with the engine's MSE at the starting parameters and at three others.

## 4. Tests performed and results

| Check | Result |
|---|---|
| Lint, format, typecheck, build | Pass |
| Unit tests (1105), including 7 for Stage 1; gradient check (54), parity (18), determinism (8) | All pass |
| `tests/e2e/learning-stage1.spec.ts` + `stripped-ui.spec.ts` | 14 + 3 passed |
| Full active browser suite (Chromium) | 156 passed, 7 skipped, 2 failed: a temporary screenshot script (since removed) and Level 1 Experiment 01's touch test, which fails intermittently on the commits before this one too (it then passed 4 times out of 4). After Stage 2 (ADR-121), the full suite gives 175 passed, 7 skipped, 0 failed. |

**Unit tests**
- **Houses and network:** the houses and network are as specified. The engine's predictions equal w · area + b, which gives 40, 56 and 84.
- **Engine against `loss.ts`:** the engine's per-house loss is (ŷ − y)², [25, 16, 16]. MSE = 19, equal to `loss.ts`. They also agree at three other parameter settings.
- **Shared parameter state:** it starts at w = 0.4, b = 0, can be set, and resets.
- **Signed and absolute error:**
  - 45 vs 40 → +5 and 5;
  - 45 vs 50 → −5 and 5;
  - exact → 0;
  - +5 and −5 cancel.
- **Squared error:**
  - (45 − 40)² = 25, and 50 also gives 25;
  - never negative over 0–90;
  - symmetric;
  - 2 → 4, 4 → 16, so doubling the error quadruples it.
- **MSE:**
  - (25 + 16 + 16) / 3 = 19, with a sum of 57;
  - repeating the three examples doubles the sum but not the MSE;
  - one large error raises it a lot;
  - an empty list is refused.

**Browser tests**
- **Stage bar and navigation:**
  - Stage 1 is current; Stages 2 and 3 say "not yet available" and are not links;
  - the Home button and the navigation link work;
  - the Stage 2 address answers "not found".
- **Slide 1:** the engine's prediction against the actual price, the feedback on each answer, the conclusion; no loss formula.
- **Slide 2:** at 40, 50, 45, 32.5, 61, 20 and 70, by typed value and by mouse drag:
  - the value, slider and exact-value field agree;
  - the signed and absolute errors equal `loss.ts`;
  - the under/over/exact text is right;
  - the marker's position matches the prediction;
  - the distance label shows the absolute error.

  Also: reset to the network's 40, and no squared error on this slide.
- **Slide 3:** at 40, 50, 43, 41, 47.5 and 20:
  - the squared error, (45 − ŷ)², in the values and on the curve;
  - the squares 1–25.

  Also: reset, and no gradients.
- **Slide 4:** after changing each house's prediction in turn, then resetting:
  - each squared error in the table and the bars;
  - the MSE calculation and the MSE line;
  - the engine's MSE of 19;
  - the units shown.
- **Slide 5:** the three loss functions, the closing question, and the Stage 2 card with no link. Next is disabled on the last slide.
- **Accessibility:** axe (WCAG 2.1 AA) on all 5 slides after interaction, in light and dark themes, finds no violations.
- **Layout at 1920, 1440, 1366, 1280 and 1024 px wide:** no overflow, no clipped control, full width, and a one-row navigation bar.
- **At 1280×800,** measured from the top of the page, these are on screen together:
  - slide 1: the facts and the question;
  - slide 2: the number line, slider and values;
  - slide 3: the curve, slider and values;
  - slide 4: the table, MSE and bars.

## 5. Known limitations and open points

- **Not built yet:**
  - **Stages 2 and 3:** they are only named in the stage bar and recorded in `docs/FUTURE-WORK.md`. The experiment module is ready for them (shared parameters, the engine run with backward records), but nothing about gradients, backpropagation or updates exists yet.
  - **Saving parameters between visits:** the shared parameter state lasts for the session (until the page is reloaded), and is not saved. That was not asked for, and saving progress is out of scope.
- **Design choices to review:**
  - **The network itself:** a single linear neuron is the simplest network that makes the spec's figures (40, 56, 84) come from real computation. If Stage 2 needs a hidden layer, the network in `experiment.ts` would change (and Stage 1 would show its predictions); its interface would stay.
  - **Navigation names:** the shorter labels ("Page 2.1", "Page 2.2", "Page 2.3", "Learning") change how the earlier pages are named in the navigation bar. Their full names remain as tooltips and in each page's breadcrumb.
- **Testing:** Chromium only; mobile not optimised or tested, as asked.
