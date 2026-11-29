# Level 1 · Experiment 03 — Stage 3 Implementation Report

**Slider visibility and control layout**
Commit: `a4eedab` (implementation), plus this report. Decision record: ADR-110 in `docs/DECISIONS.md`. Stage 4, the full interactive visualization system, has not been started and waits for approval.

**Principle applied:** a learner can change a value and see what it changes without searching for the control or scrolling away from the graph.

## 1. Files changed

| File | Change |
|---|---|
| `src/learn/level1/Experiment03.tsx` | Part 1, Part 3 and Part 4 layouts are restructured. The controls are always visible and grouped with their graphs, and each one says which axis it moves. |
| `src/learn/learn.css` | New Stage 3 layout rules (`.lv-p1-work`, `.lv-p3-work`, `.lv-p4-work`, `.lv-p4-controls`) and the opt-in filled track (`.lv-sliders-fill`). Everything is scoped to these classes. |
| `src/learn/components/ui.tsx` | `ValueSlider` sets a `--lv-fill` percentage on its range input. This has no visible effect unless a parent opts in with `.lv-sliders-fill`, so it is backward-compatible. |
| `tests/e2e/level1-exp03-layout.spec.ts` | New: 11 layout and interaction tests. |
| `tests/e2e/level1-exp03.spec.ts` | Removed the three clicks that used to open the now-removed collapsed sections. Nothing else changed. |
| `scripts/exp03-layout-shots.ts` | New: before/after screenshots and measured distances at five widths. |
| `reports/capability-removed.json` | Records the removed "Change the hidden biases" collapsible section (ADR-110). Its sliders are still there, with the same `data-control` ids. |
| `reports/screenshots/exp03-stage3/` | 30 screenshots (3 parts × 5 widths × before/after) and two measurement files. |
| `docs/DECISIONS.md` | ADR-110. |

**Unchanged:**
- parameter names, state and its updates;
- slider ranges and steps: Part 1 −2…2 step 0.1; Part 3 −5…5 step 0.1; Part 4 −2…2 step 0.1;
- every engine probe and graph calculation;
- the guided-exploration signals;
- Experiments 01 and 02.

No mock values and no new computation paths were added. The only new code that measures anything is layout: the site header's and the "After" graph's pixel heights, used for the phone sticky layout.

## 2. Layout changes by part

### Part 1 — One linear layer
- **Before:** the six sliders were hidden in a collapsed "Set the weights and biases yourself" section, about one screen below the transformed graph.
- **After:** all six sliders are always visible, grouped by the coordinate they produce:
  - **"x′: the new horizontal position ↔, moves points left or right"**: weight x₁ → x′, weight x₂ → x′ and bias x′. Marked with a coloured left bar.
  - **"y′: the new vertical position ↕, moves points up or down"**: weight x₁ → y′, weight x₂ → y′ and bias y′. Marked with a coloured top bar.
- **Placement by width:**

  | Width | Layout |
  |---|---|
  | ≥ 1000 px | Before \| After \| controls, side by side. |
  | 600–999 px | Before and After side by side, with the two coordinate groups directly beneath them. |
  | < 600 px | Stacked. On phones at least 700 px tall, the "After" graph sticks just below the site header while the sliders scroll under it. A spacer as tall as the graph ends the group, so the last sliders are never left under it. |

- Each slider shows its current value in an editable number field beside the label.

### Part 3 — XOR with one straight line
- **Desktop:** the graph column is narrower (1.25 : 1 instead of 1.6 : 1), so the controls sit closer and the panel has less empty space. The sliders are beside the graph, 0–49 px from it.
- **Mobile:** the legend moved below the group, so the three sliders come directly after the graph.
- **Sticky summary:** not added. On phones the graph and its three sliders are already adjacent, so a sticky copy would add complexity for little gain.
- Score, best score, feedback and the "4 of 4 is impossible" note are unchanged and update as before. Tests check that the boundary redraws, the feedback appears and the score updates.

### Part 4 — Nonlinear hidden layer (highest priority)
- **Before:** the hidden-bias sliders were in a collapsed "Change the hidden biases" section, below the output panel and the calculation (371–729 px to the collapsed heading; about 1,310 px to the sliders once opened, per the Stage 1 audit).
- **After:** a **"Hidden layer settings"** panel holds the activation selector and both hidden-bias sliders. Its position depends on width:

  | Width | Position |
  |---|---|
  | ≥ 1000 px | Beside the hidden-space graph: input graph \| hidden graph \| settings. |
  | 600–999 px | Directly under both graphs, with the activation choice on the left and both bias sliders at the top right. |
  | < 600 px | Between the input graph and the hidden-space graph, so it touches both. |

- Each slider states what it changes:
  - "Changes hidden 1: moves points left or right ↔ in the hidden-space graph";
  - "Changes hidden 2: moves points up or down ↕";
  - under ReLU each adds "(a value below 0 stays at 0)".
- The panel explains that each hidden neuron's result is one coordinate of a point in the hidden-space graph.
- The approved hidden-space explanation now follows the group directly, prefixed "In the hidden-space graph:". This keeps the graphs and controls compact.
- Both graphs use the same 320 viewBox, so their labels stay legible in the narrower columns.

## 3. Shared control styling
`ValueSlider` and `.lv-sliders-lg` were inspected first. `.lv-sliders-lg`, used by Experiments 01–04, already provides:
- a 22 px thumb with a ring;
- a 6 px track;
- a 44 px touch hit area;
- hover and active enlargement;
- a 3 px focus ring;
- reduced-motion handling;
- a filled-track colour in Firefox.

Stage 3 adds two things, both opt-in through `.lv-sliders-fill` and used only by Experiment 03 Parts 1, 3 and 4:
- **A filled track in Chromium and Safari.** The track is coloured up to the value in the control's colour (purple for weights, orange for biases), from a `--lv-fill` percentage that `ValueSlider` now always sets. Other pages don't use the class, so they look unchanged.
- **A larger, more readable number field:** 40 px tall, 1 rem, semibold, 7 characters wide.

Keyboard and touch behaviour are unchanged: arrow keys step by the slider's step, and `aria-valuetext` gives the formatted value.

## 4. Before/after screenshots
Files are in `reports/screenshots/exp03-stage3/`, named `<before|after>-<part1|part3|part4>-<1440|1024|768|390|320>.png`. Each shows the whole part at that width, with the sticky site header unpinned for the capture.

Measured distance from each part's graph to its **farthest** slider (`*-measure.json`; 0 means beside it):

| Width | Part 1 before | Part 1 after | Part 3 before | Part 3 after | Part 4 before | Part 4 after |
|---|---|---|---|---|---|---|
| 1440 | hidden (0/6 visible) | 293 px | 49 px | 49 px | hidden (0/3 visible) | 45 px |
| 1024 | hidden | 294 px | 49 px | 49 px | hidden | 126 px |
| 768 | hidden | 345 px | 336 px | 348 px | hidden | 321 px |
| 390 | hidden | 594 px\* | 336 px | 348 px | hidden | 497 px\*\* |
| 320 | hidden | 669 px\* | 336 px | 348 px | hidden | 564 px\*\* |

\* On phones the "After" graph is sticky, so every Part 1 slider can be on screen together with it (tested).
\*\* On phones the settings panel touches both graphs. The farthest item is the activation selector, which sits next to the input graph. Both bias sliders are directly above the hidden-space graph.

The nearest control is within 120 px of its graph at every width.

## 5. Slider interaction test results
New file `tests/e2e/level1-exp03-layout.spec.ts`, 11 tests, all passing in Chromium:

| Test | What it checks |
|---|---|
| Controls visible by default | Every Part 1, 3 and 4 slider and number field is visible and not inside a collapsible section. The old section titles are gone. The default values are shown (0.8, 0, −1). |
| Part 1 relationships | Each fieldset holds the right three controls. Bias x′ = 0.5 moves every point right and none vertically, and bias y′ = 0.5 moves every point up and none sideways, measured on the plotted points. The engine's equation matches. |
| Part 4 relationships | Hidden bias 1 moves every hidden-space point right only; hidden bias 2 moves them up only (linear activation). The output panel shows hidden 1 = 1.50, hidden 2 = 0.50. |
| Keyboard and continuous drag | One ArrowRight press is one step (−0.5 → −0.4, `aria-valuetext` "−0.40"). A 10-step mouse drag of hidden bias 1 shows at least 5 distinct values on the way and ends at 2. The number field, the output panel (hidden 1 = 3.00) and the track fill (100 %) all follow. |
| Part 3 updates | Changing w₁ redraws the boundary and shows the feedback and score. |
| Layout at 1440, 1024, 768, 390 and 320 px (5 tests) | No horizontal overflow. From 600 px up, every control is within 600 px of its graph. The nearest control is within 120 px at every width. No number field is clipped or narrower than 48 px. Every slider is at least 44 px tall. |
| Phone sticky graph | At 390 × 844 the last Part 1 slider and the "After" graph are on screen together, the graph is below the sticky header, and the slider is not covered. Keyboard changes move the plotted points. At the end of the group no slider is left under the graph. |

The existing Experiment 03 spec (6 tests, including the Stage 2 threshold test) passes unchanged, apart from the removed clicks that opened the collapsed sections.

## 6. Responsive and accessibility results
- **Responsive:** no horizontal overflow at any of the five widths, either on the page or in the screenshot script. Number fields are never clipped.
- **Accessibility:**
  - `tests/e2e/a11y.spec.ts` passes for the Experiment 03 page in the layout below, and so do the other specs run with it (capabilities, layout, controls, Level 1, Experiments 01 and 02).
  - The control groups carry accessible names: "The layer’s weights and biases", "The classifier’s weights and bias", and "Hidden layer settings" via `aria-labelledby`.
  - Each fieldset legend names its coordinate and direction. The arrows are `aria-hidden`, and the words carry the meaning.
  - Reading order follows the visual order.
- **Capability inventory:** passes with one ADR-110 entry for the removed collapsible section. Every control keeps its `data-control` id and label.

## 7. Full regression results
This is one clean run on the committed code (`a4eedab`).

| Check | Result |
|---|---|
| Lint (`eslint --max-warnings=0`) | Pass |
| Formatting (Prettier) | Pass |
| Type check (`tsc -b`) | Pass |
| Unit tests | 1007 / 1007 pass (75 files) |
| Gradient checks | 54 / 54 pass |
| Repeatability (determinism) | 18 / 18 pass |
| Production build | OK |
| Browser tests, full suite (Chromium) | **207 / 207 pass**: the 196 existing tests plus 11 new ones. No flakes in this run. |

What the browser suite covers, beyond the new Experiment 03 layout tests:

- **Experiment 03 calculations:**
  - Part 1 equations;
  - Part 2's equivalent layer;
  - Part 3's score and feedback;
  - Part 4's output neuron and calculation;
  - the Stage 2 threshold and hidden-space checks.
- **Experiments 01 and 02:** their own specs pass unchanged, including the Experiment 01 touch, hover and keyboard test that was flaky once in Stage 2.
- **Site-wide checks:**
  - layout: no overflow or clipping at five widths, across Levels 1–4;
  - accessibility: every Level 1 page in light and dark themes;
  - capability inventory, with one ADR-110 entry;
  - control audit;
  - Levels 1–4 experiment specs.
- **Performance and study-mode checks:** also pass.

## 8. Remaining limitations
- **The site header takes about 200 px on phones** (it wraps and is sticky). That is site-wide and outside this stage's scope. Because of it:
  - on short phones (under 700 px tall) the Part 1 graph is not sticky, and the sliders follow it as an ordinary stacked list;
  - on taller phones the sticky graph leaves room for about two sliders at a time beneath it.
- **Part 1 on desktop:** the six-slider column is taller than the graphs. The farthest slider is about 290 px below the "After" graph, within the 600 px limit and on screen together with it at 900 px tall.
- **Part 4 at 1024 px:** the settings column is narrow, so the activation buttons stack vertically and the existing "Live engine calculation" badge wraps onto two lines.
- **Stage 4 work not started:** highlighting the affected points while dragging, and animated transitions.
