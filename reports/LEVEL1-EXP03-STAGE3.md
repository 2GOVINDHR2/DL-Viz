# Level 1 · Experiment 03 — Stage 3 Implementation Report

**Slider visibility and control layout**, revised for requirement 9 (layout and usability)

| | |
|---|---|
| **Commits** | `a4eedab`: first version. `3185e94`: first report. `a28e96c`: revision for requirement 9 and this report. |
| **Decision record** | ADR-110 in `docs/DECISIONS.md` |
| **Stage 4** | Not started; waiting for approval. |

**Principle:** a learner can change a value and see what it changes without searching for the control or scrolling away from the graph.

**Priority used for every layout decision:**
1. graph readability;
2. control discoverability and accessibility;
3. immediate visual feedback;
4. efficient use of space.

## 0. What requirement 9 changed

The first Stage 3 version put Part 1's and Part 4's controls in a third column beside the two graphs. That shrank the graphs, which breaks requirement 9A:

| Viewport | Graph size before Stage 3 | First version | Revised (final) |
|---|---|---|---|
| 1440 × 900 | 512 px | 335–356 px | **410 px** |
| 1024 × 768 | 434 px | 281–299 px | **340 px** |

The revision does the following:
- **Graphs first.** Part 1's and Part 4's graphs are back at full column width.
- **Controls directly beneath.** Each part's controls sit right under its graph when there isn't room beside it.
- **Height capped to the screen.** A graph is never taller than what fits on one screen with its controls beneath it.
- **Validated in the browser.** Everything is checked in Chromium with real screenshots and real input at all five sizes.

## 1. Files changed

| File | Change |
|---|---|
| `src/learn/level1/Experiment03.tsx` | Part 1, 3 and 4 layouts rebuilt. The controls are always visible, grouped and labelled with the graph and direction they affect. A new `useStickyGraph` hook is used on phones. |
| `src/learn/learn.css` | Stage 3 layout rules, all scoped to `.lv-p1-*`, `.lv-p3-work`, `.lv-p4-*` and `.lv-sticky-work`. It also adds the graph-size rule, and the opt-in filled slider track (`.lv-sliders-fill`). |
| `src/learn/components/ui.tsx` | `ValueSlider` sets a `--lv-fill` percentage on its range input. It is drawn only inside `.lv-sliders-fill`, so other pages look unchanged. |
| `tests/e2e/level1-exp03-layout.spec.ts` | New: 11 browser tests covering layout, size, adjacency, feedback and interaction. |
| `tests/e2e/level1-exp03.spec.ts` | The clicks that opened the now-removed collapsed sections are gone. Nothing else changed. |
| `scripts/exp03-layout-shots.ts` | New. Captures section screenshots, the learner's on-screen view after a slider change, and measurements, at five screen sizes. |
| `reports/capability-removed.json` | One ADR-110 entry: the "Change the hidden biases" collapsible section. Its sliders keep their `data-control` ids. |
| `reports/screenshots/exp03-stage3/` | 30 section screenshots (before and after), 15 "interaction" screenshots, and two measurement files. |
| `docs/DECISIONS.md` | ADR-110. |

**Unchanged:**
- parameter names, state and updates;
- slider ranges and steps (Part 1 and Part 4: −2…2 in steps of 0.1; Part 3: −5…5 in steps of 0.1);
- engine probes and graph calculations;
- guided-exploration signals;
- Experiments 01 and 02.

There are no mock values and no new computation paths. The only new measurements are layout pixels: the site header's height and the graph's height, used by the phone sticky layout.

## 2. Layout changes by part

### Part 1 — One linear layer
**Before:** the six sliders were hidden in a collapsed "Set the weights and biases yourself" section, about a screen below the transformed graph.

**After:** all six sliders are always visible. They are arranged as two rows that read like the equations above them:

| Row | Label | Sliders |
|---|---|---|
| **x′** (coloured left bar) | "the new horizontal position ↔ · moves points left or right in the “After” graph" | weight x₁ → x′, weight x₂ → x′, bias x′ |
| **y′** (coloured top bar) | "the new vertical position ↕ · moves points up or down in the “After” graph" | weight x₁ → y′, weight x₂ → y′, bias y′ |

| Width | Layout |
|---|---|
| ≥ 760 px | The Before and After graphs sit side by side. The two rows sit directly beneath, each with its three sliders in a row. |
| 600–759 px | The same graphs; the two rows sit side by side with one slider per line. |
| < 600 px (phones) | Before, After, then the controls. On phones at least 700 px tall, the "After" graph sticks just below the site header while the sliders scroll beneath it. A spacer as tall as the graph ends the group, so no slider is ever left hidden under it. |

At 768 px, side by side gives graphs of 310 px. That is the same size phones get, and the only small text in these graphs is the axis ticks, which render larger here than on phones. Stacking would have lost the at-a-glance before/after comparison, which is what this part is about.

### Part 3 — XOR with one straight line
- **Desktop:** the graph sits beside its three sliders. The graph column is the wider one (1.25 : 1), giving 574 px at 1440 and 488 px at 1024.
- **Tablet:** when stacked, the graph's height is capped (464 px at 768 × 1024), so all three sliders fit beneath it on one screen.
- **Phones:** the graph comes first and sticks under the header on tall phones while the sliders are used.
- The legend now follows the group.
- Score, best score, feedback and the "4 of 4 is impossible" note update exactly as before.

### Part 4 — Nonlinear hidden layer (highest priority)
**Before:** the hidden-bias sliders were in a collapsed "Change the hidden biases" section, below the output panel and the calculation. The heading was 166–811 px from the hidden-space graph, and the sliders about 1,310 px once opened (Stage 1 audit).

**After:** a **"Hidden layer settings"** panel holds the activation choice (with a one-line explanation), hidden bias 1 and hidden bias 2.
- Each slider says what it moves: "Changes hidden 1: moves points left or right ↔ in the hidden-space graph" and "Changes hidden 2: … up or down ↕".
- Under ReLU each adds "(a value below 0 stays at 0)".

| Width | Layout |
|---|---|
| ≥ 1000 px | The input graph and hidden-space graph side by side at full width (410 px at 1440 × 900), with the panel directly beneath both. |
| < 1000 px | One column: input graph, panel, hidden-space graph. The panel touches both graphs. The bias sliders are its last item, directly above the hidden-space graph they move. Graphs are 534 px at 768 × 1024 and full width on phones. |

The approved hidden-space explanation follows the group, prefixed "In the hidden-space graph:".

### Graph size rule
From 600 px wide, Part 1's and Part 4's graphs are as wide as their column allows, at most `100vh − 490 px` tall and at least 340 px where the column has room. Stacked Part 3 is at most `100vh − 560 px`. The graphs are kept readable and are not shrunk to fit controls.

## 3. Shared control styling
`ValueSlider` and `.lv-sliders-lg` were inspected first. `.lv-sliders-lg` already provides a 22 px thumb with a ring, a 6 px track, a 44 px touch area, hover and active enlargement, a focus ring, and reduced-motion handling.

Stage 3 adds two things, opt-in through `.lv-sliders-fill` and used only by Experiment 03 Parts 1, 3 and 4:
- **A filled track** in the control's colour, up to the current value (purple for weights, orange for biases).
- **A larger number field:** 40 px tall, 1 rem, semibold.

Keyboard behaviour (arrow keys step by 0.1), `aria-valuetext` and touch behaviour are unchanged.

## 4. Screenshots
All files are in `reports/screenshots/exp03-stage3/`:
- **Section screenshots:** `before-<part>-<width>.png` and `after-<part>-<width>.png`, for parts `part1`, `part3` and `part4` at 1440, 1024, 768, 390 and 320 px. Each shows the whole part, with the site header unpinned for the capture.
- **Interaction screenshots:** `after-interact-<part>-<width>.png` is exactly what the screen showed after a slider was changed with the keyboard. The page is scrolled as a learner would scroll it: the graph or the control, whichever is higher, just under the header, then just far enough to bring the control up.
- **Measurements:** `before-measure.json` and `after-measure.json`.

"Before" is the Stage 2 version of the page (commit `c6f5ae0`), built and served separately.

## 5. Rendered-experience validation at the five viewports (requirement 9D)

| Viewport | Part | Graph (before → after) | Controls visible (before → after) | Nearest / farthest control | Control and graph on screen together when used |
|---|---|---|---|---|---|
| 1440 × 900 | 1 | 512 → **410 px** | 0/6 → **6/6** | 96 / 333 px | ✓ |
| | 3 | 642 → **574 px** | 3/3 → 3/3 | 49 / 49 px | ✓ |
| | 4 | 512 → **410 px** | 1/3 → **3/3** | 192 / 247 px | ✓ |
| 1024 × 768 | 1 | 434 → **340 px** | 0/6 → **6/6** | 96 / 317 px | ✓ |
| | 3 | 546 → **488 px** | 3/3 → 3/3 | 49 / 49 px | ✓ |
| | 4 | 434 → **340 px** | 1/3 → **3/3** | 169 / 212 px | ✓ |
| 768 × 1024 | 1 | 686 → **310 px** (side by side) | 0/6 → **6/6** | 96 / 295 px | ✓ |
| | 3 | 686 → **464 px** | 3/3 → 3/3 | 101 / 348 px | ✗ → ✓ |
| | 4 | 686 → **534 px** | 1/3 → **3/3** | 165 / 205 px | ✓ |
| 390 × 844 | 1 | 308 → 308 px | 0/6 → **6/6** | 121 / 758 px (sticky graph) | ✓ |
| | 3 | 308 → 308 px | 3/3 → 3/3 | 0 / 33 px (sticky graph) | ✗ → ✓ |
| | 4 | 308 → 308 px | 1/3 → **3/3** | 119 / 488 px | ✓ |
| 320 × 568 | 1 | 238 → 238 px | 0/6 → **6/6** | 147 / 809 px | ✗ (see limitations) |
| | 3 | 238 → 238 px | 3/3 → 3/3 | 101 / 348 px | ✗ (see limitations) |
| | 4 | 238 → 238 px | 1/3 → **3/3** | 142 / 555 px | ✗ (see limitations) |

How to read the table:
- **"Controls visible"** counts controls shown without opening anything.
- **"Nearest / farthest"** is the distance from the graph's card to each whole control (label, number and slider).
- **"On screen together"** means the whole control, including its value, and at least half of the graph are on screen after the change.
- **Horizontal overflow** was 0 at every viewport, both before and after.

The seven checks from requirement 9D, asserted in `tests/e2e/level1-exp03-layout.spec.ts` at each viewport:

| Check | Result |
|---|---|
| 1. Graph large and readable | Square, at least 340 px on desktop, at least 300 px on tablets and 390 px phones, full width (238 px) on a 320 px phone. Section screenshots inspected at every size. |
| 2. Every important control discoverable | All 11 sliders and number fields, plus the activation choice, are visible with nothing to open. |
| 3. Controls next to their graph | From 600 px up, every control is within 600 px of its graph; the farthest at desktop widths is 333 px. The nearest control is within 200 px at every size. |
| 4. Values readable, not clipped | Every number field shows its full value and is at least 48 px wide. |
| 5. Sliders easy to operate | Every slider is at least 44 px tall (touch target) with a 22 px thumb. Keyboard steps and dragging are tested. |
| 6. No horizontal overflow | 0 px at all five sizes. |
| 7. Immediate visible effect | One arrow-key press on the part's slider changes the graph's drawing at once. The whole control, including its value, and at least half of the graph are on screen together. This holds at every size except 320 × 568, where only the change itself is asserted. |

## 6. Slider interaction and other test results
New file `tests/e2e/level1-exp03-layout.spec.ts`, 11 tests, all passing in Chromium:

| Test | What it checks |
|---|---|
| Controls visible by default | Every Part 1, 3 and 4 slider and number field is shown and not inside a collapsible section. The old section titles are gone. The defaults are shown (0.8, 0, −1). |
| Part 1 relationships | Each row holds its three controls. Bias x′ = 0.5 moves every plotted point right and none vertically; bias y′ = 0.5 moves every point up and none sideways. The engine's equation matches. |
| Part 4 relationships | Hidden bias 1 moves every hidden-space point right only; hidden bias 2 moves them up only. The output panel shows hidden 1 = 1.50 and hidden 2 = 0.50. |
| Keyboard and continuous drag | One ArrowRight press is one step (−0.5 → −0.4, `aria-valuetext` "−0.40"). A 10-step mouse drag passes through at least 5 values and ends at 2. The number field, output panel and track fill (100 %) follow. |
| Part 3 updates | Changing w₁ redraws the boundary and shows the feedback and score. |
| Five viewport tests | The seven checks in section 5, at 1440×900, 1024×768, 768×1024, 390×844 and 320×568. |
| Phone sticky graph | At 390 × 844 the last Part 1 slider and the "After" graph are on screen together, the graph is below the header, and the slider is not covered. The change moves the points, and the end of the group leaves no slider under the graph. |

The existing Experiment 03 spec (6 tests, including Stage 2's threshold test) passes.

## 7. Responsive and accessibility results
- **Responsive:** see section 5. There is no horizontal overflow and no clipped values at any size.
- **Accessibility:** `tests/e2e/a11y.spec.ts` audits the Experiment 03 page in light and dark themes and passes.
  - The control groups have accessible names: "The layer’s weights and biases", "The classifier’s weights and bias", and "Hidden layer settings".
  - Each row legend names its coordinate and direction in words; the arrows are `aria-hidden`.
  - Reading order matches the visual order at every width: in Part 4, the input graph, then the settings, then the hidden graph.
- **Capability inventory:** passes with one ADR-110 entry. Every control keeps its `data-control` id and label.

## 8. Full regression results
This is one clean run on the final code (`a28e96c`), with no source changes during the run.

| Check | Result |
|---|---|
| Lint (`eslint --max-warnings=0`) | Pass |
| Formatting (Prettier) | Pass |
| Type check (`tsc -b`) | Pass |
| Unit tests | 1007 / 1007 pass (75 files) |
| Gradient checks | 54 / 54 pass |
| Repeatability (determinism) | 18 / 18 pass |
| Production build | OK |
| Browser tests, full suite (Chromium) | **207 / 207 pass**: 196 existing tests plus 11 Stage 3 tests. No flakes. |

The browser suite covers:
- **Experiment 03 calculations:** Parts 1–4 and Stage 2's threshold and hidden-space checks.
- **Experiments 01 and 02:** their own specs, unchanged.
- **Site-wide checks:**
  - the layout spec: no overflow or clipping across Levels 1–4 at five widths;
  - accessibility, in light and dark themes;
  - the capability inventory;
  - the control audit;
  - every Level 1–4 experiment spec;
  - performance and study-mode checks.

## 9. Remaining limitations
- **The site header on small phones.** The site's sticky header is about 200 px tall on phones (its navigation wraps).
  - On a 320 × 568 phone that leaves 368 px, too little for a graph and its control together. Each control still sits directly beneath its graph, and every change is still visible after a short scroll.
  - Fixing this means changing the header site-wide (for example, unpinning or compacting it on short screens). That would change every page, including Experiments 01 and 02, so it was left out of Stage 3. It is recommended as a separate change.
- **Phones shorter than 700 px:** the graphs don't stick, for the same reason.
- **Desktop trade-off:** Part 1's and Part 4's graphs are capped by screen height (410 px at 1440 × 900, 340 px at 1024 × 768). Before Stage 3 they were 512 and 434 px. This is the trade-off for keeping a graph and its controls on one screen, and the graphs are still readable at these sizes. Taller screens get larger graphs: 600 px of graph at 1440 × 1090.
- **Part 1 on desktop:** the second row of sliders (y′) sits about 300 px below the "After" graph, near the bottom of a 900 px screen.
- **Existing limitation, not changed here:** Part 1's "After" graph has a fixed range of −3…3. Some presets put a point at x′ ≈ 2.9, half outside the frame. Hidden-space framing was fixed in Stage 2. This one belongs to the Stage 4 visualization work.
- **Stage 4 work not started:** highlighting the points a slider affects, and animated transitions.
