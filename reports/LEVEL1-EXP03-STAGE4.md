# Level 1 · Experiment 03 — Stage 4 Implementation Report

**Every visualisation answers the three questions**

| | |
|---|---|
| **Commit** | `0250478` (implementation), `b835fff` (accessibility fix), and this report |
| **Decision record** | ADR-111 in `docs/DECISIONS.md` |
| **Plan** | Stage 1 audit, section E, Stage 4 (items D1–D3, C3, F1–F3) |
| **Stage 5** | Not started; waiting for approval. |

## 1. The standard

| Question | What it requires |
|---|---|
| **A. What am I looking at?** | Every visible element is named in words, with an explanation on demand. |
| **B. What can I interact with?** | A visible affordance, reachable by mouse, touch and keyboard. Never hover-only. |
| **C. What changed?** | Immediate visual feedback in the graph, plus one sentence derived from the engine's results before and after the change. |

**Engine values only.** Every number and every note comes from engine runs. The faint "before" marks are the engine's previous results, kept from just before the change. Nothing is interpolated or typed in by hand.

## 2. What each visualisation now does

| Visualisation | A. What am I looking at? | B. What can I interact with? | C. What changed? |
|---|---|---|---|
| **Part 1, Before and After graphs** | Each point is named, e.g. "Circle point 5, at (0.70, 0.90)". A hint says the points can be chosen. The After graph shows the original grid faintly, with a one-line key. | Click, tap or Tab and Enter choose a point to follow; it is ringed in both graphs. The layer box writes out that point's calculation, e.g. "x′ = (0.70 × 1.00) + (0.90 × 0.80) + 0.00 = 0.70 + 0.72 + 0.00 = 1.42". | A "What changed" note derived from the engine's points before and after. Example: "Every point moved by the same amount, 0.30 to the right … The highlighted point moved from (1.42, 0.90) to (1.72, 0.90)." Faint rings and dotted lines show where every point was. |
| **Part 2, the three plots (four after "Find the single layer")** | Point names and plot titles. | Choose a point in any plot; it is ringed in all of them. | A note traces the point: "(1.30, 0.50) → Layer 1 → (0.88, 1.08) → Layer 2 → (−0.88, 1.08)". After a new layer choice it adds "It now ends at … instead of …", and the affected plots show where the points were. |
| **Part 3, XOR with one line** | The existing legend, plus a fixed key: "After a change, a dashed grey line shows where the boundary was." | Sliders, by mouse, touch and keyboard (the points are not choosable in this part). | The old boundary stays visible, dashed. The feedback adds which points changed side, whether that is right or wrong for XOR, and the score. Example: "(0, 1) is now on the output-0 side (XOR expects 1 ✕); (1, 0) …. Score: 3 → 1 of 4." If nothing flipped, it says so. |
| **Part 4, input-space graph** | Part chips: The four points, Decision boundary, Shading, Rings and marks. Pointing at, tapping or Tab-and-Enter on a chip explains it and emphasises that part in the graph. | Chips; points (click, tap, Tab and Enter) to follow an example in both graphs and in the output panel. | The boundary before the change, dashed. |
| **Part 4, hidden-space graph** | Part chips: Axes, The four points, Output neuron's line, Shading, Rings and marks. The caption now says what the axes are: "Across: hidden neuron 1's output (hidden 1). Up: hidden neuron 2's output (hidden 2)." (D3) | As above. | Old positions as faint rings with trails, plus the old line. A note names the control, which examples moved in hidden space (from → to), which outputs changed, and the score, e.g. "Hidden bias 1 changed. In hidden space, (0, 0) moved from (0, −1) to (0.3, −1); …". Under ReLU, if nothing moved, it explains that the neuron's values below 0 stay at 0. |

**How the "before" state is kept.** It is taken just before the learner's current change. A continuous drag of one slider counts as one change, measured from where the drag started. A different control, a new choice, or a pause of more than 1.5 s starts a new one.

## 3. Shared pieces (all opt-in)

| File | What it adds | Effect on other pages |
|---|---|---|
| `src/learn/components/explain.tsx` (new) | `useExplainable` (hover, focus and pinned state) and `ExplainParts` (button row plus explanation strip), extracted from Experiment 01's neuron diagram. | Experiment 01 now uses it with the same markup, class names, `data-control` ids and wording. Its 5 browser tests pass unmodified. |
| `src/learn/changes.ts` (new) | `useChangeBaseline`: the state before the current change. | New; used only by Experiment 03. |
| `src/learn/viz/TransformPlot.tsx` | Opt-in `onPick`, `onHover`, `selected`, `trails`, `ghost`, `pointName`. | None: without these props the markup is the same (non-pickable points render through a fragment). |
| `src/learn/viz/DecisionBoundary.tsx` | Opt-in `previous` (old boundary and old positions) and `explaining` (emphasis). | None: the axis labels only get the extra class when `explaining` is passed. |
| `src/learn/level1/exp03/notes.ts` (new) | `moveNote`, `followNote`, `flipNote`, `xorChangeNote`, plus the `short` / `pt` / `pt2` formatters (moved from `Experiment03.tsx`). | New. |

Other files changed:
- `Experiment03.tsx`: wires all of this into Parts 1–4. It adds `pointCalc` and the exports `layerPoints` and `EXP03_POINTS` for the tests.
- `learn.css`: Stage 4 styles.
- `NeuronExplainer.tsx`: now uses the shared hook.

## 4. Layout under requirement 9

Nothing new pushes a graph or a slider while it is being used:
- **Keys under the graphs are always shown,** so their height never changes. Part 1's key fits on one line, and its graph cards use slightly tighter padding (16 px).
- **Part 4's change note** sits inside the settings panel beneath the graphs on desktop, and beneath the hidden-space graph below 1000 px. It never sits between a slider and its graph.
- **The chips** sit under each Part 4 graph, inside its card.

The Stage 3 browser checks still pass unchanged at all five sizes: graph size, adjacency, control and graph on screen together, number fields, 44 px sliders, and no overflow. Measured graph sizes are unchanged, except that Part 1's graphs grew slightly on tablets and phones thanks to the tighter padding (326 px at 768, 324 px at 390).

## 5. Tests

### Unit: `tests/unit/level1-exp03-stage4.test.ts` (new, 28 tests)

Every note is checked against engine rows:
- **Part 1, `moveNote`:**
  - a bias change is reported as a shift, with the right amount and direction;
  - an x′-row weight is reported as sideways-only, with the distance range read from the engine and no vertical movement;
  - a y′-row weight is reported as up-or-down-only;
  - a new preset is reported as moving points both ways;
  - no change gives "No point moved."
- **Part 1, `pointCalc`:** for every preset and three points, the written operands add up to the written result, which equals the engine's output, with no scientific notation (18 cases).
- **Part 2, `followNote`:** the path matches the engine's points at each stage; "now ends at … instead of …"; "did not change".
- **Part 3, `flipNote`:** exactly the points that flipped are named, with the score before and after; a small move reports no change of side.
- **Part 4, `xorChangeNote`:**
  - with no activation, every example moves along hidden 1, each named from → to;
  - under ReLU, a bias whose values all stay below 0 moves nothing, and the note explains why;
  - switching ReLU on at the default biases moves (0, 0) only; the outputs and score match the engine.

### Browser: `tests/e2e/level1-exp03-stage4.spec.ts` (new, 11 tests, Chromium)

| Part | A | B | C |
|---|---|---|---|
| 1 | Point names, hint, key, the ringed point's two calculation lines (exact text) | Keyboard (Tab and Enter) and click choose a point in both graphs; touch at 390 × 844 | Bias x′ = 0.3 gives the exact shift note and 8 trails; a y′ weight gives "only up or down" |
| 2 | The follow note names the point | Space on a point in plot ③, a click in plot ①; rings in all plots | A new Layer 2 gives "now ends at … instead of …", trails in plot ③ and none in plot ② |
| 3 | Legend and key | Keyboard on the bias slider | b = −1.5 names (0, 1) and (1, 0) with ✕ and "Score: 3 → 1 of 4"; the old boundary is drawn |
| 4 | The Axes chip explains the axes, the figure is marked as explaining them, and the caption names them; hovering the boundary chip explains it | Keyboard to a chip and Enter; keyboard to a point and Enter updates the output panel; touch on a chip and a point at 390 × 844 | Hidden bias 1 = 0.3 lists all four moves (from → to), with 4 trails; a following ReLU switch is measured from the setting just before it; on a phone the note sits under the hidden-space graph |

### Updated: `tests/e2e/level1-exp03-layout.spec.ts`
- **Point-finding helper fixed.** It now finds each point's marker through `data-point`.
- **A test that checked nothing.** The earlier selector found no markers in the Part 4 decision chart, so the Part 4 direction check passed without measuring anything.
- **Guards added.** The test now asserts that 8 (Part 1) and 4 (Part 4) markers were measured. It uses bias values that keep the hidden-space frame fixed, so a move on screen is a move of the point and not a change of scale.

## 6. Screenshots

Files are in `reports/screenshots/exp03-stage4/`: `part1`–`part4`, each at `1440` and `390`. Every screenshot shows a part after a real interaction:

| Part | Interaction shown |
|---|---|
| Part 1 | Point 8 followed, then bias x′ = 0.3: the note, trails and worked calculation. |
| Part 2 | Point 6 followed, then Layer 2 = Mirror: path note and trails. |
| Part 3 | b = −1.5: the dashed old boundary and the flip note. |
| Part 4 | The Axes chip explained, (0, 0) followed, hidden bias 1 = 0.3: the note, trails, the dashed old boundary and the output panel for (0, 0). |

## 7. Full regression results
| Check | Result |
|---|---|
| Lint (`eslint --max-warnings=0`), Prettier, type check | Pass |
| Unit tests | **1035 / 1035** pass (76 files; includes the 28 new Stage 4 tests) |
| Gradient checks | 54 / 54 pass |
| Repeatability (determinism) | 18 / 18 pass |
| Production build | OK |
| Browser tests, full suite (Chromium), final run on `b835fff` | **218 / 218 pass**: the 207 existing tests plus 11 new Stage 4 tests |

**One defect found and fixed during the run.**
- **What failed.** The first full run passed 217 of 218. The accessibility audit (axe, WCAG 2.1 AA) of the Experiment 03 page reported `nested-interactive`.
- **Cause.** With pickable points, `TransformPlot`'s SVG still had `role="img"`, so it contained buttons inside an image.
- **Fix.** It now uses `role="group"` when its points are pickable, as `DecisionBoundary` already did, and keeps `role="img"` otherwise.
- **Result.** After the fix the accessibility spec passes in both themes, and the full suite was rerun: 218 / 218.

**What the browser suite covers:**
- Experiments 01 and 02, unchanged. This includes Experiment 01's hover, click, keyboard and touch test on the refactored explainer.
- Every Experiment 03 spec: Stage 2 threshold, Stage 3 layout at five sizes, and Stage 4 A/B/C.
- The site-wide layout spec across Levels 1–4.
- Accessibility in light and dark themes.
- The capability inventory: the new part chips are additions; nothing was removed or renamed.
- The control audit, every Level 1–4 experiment spec, and the performance and study-mode checks.

## 8. Remaining limitations
- **Long change notes.** Part 4's note can be long when all four examples move. It is complete and accurate, but it is a paragraph rather than one line. Stage 5's guided steps are the planned place to make the Part 4 story shorter and staged.
- **No animation.** The "before" marks are static, so points do not animate from old to new. Animation between two engine results is Stage 5 (C5), with reduced motion respected.
- **Part 1's "After" frame is fixed at −3…3.** The followed point can sit at the edge for some settings, e.g. (2.86, 1.20) after shear plus bias. This is recorded since Stage 3 and is not changed here.
- **Part 3's points are not choosable.** The part's only interaction is its sliders, as planned. Dragging the line itself (C4) was not in Stage 4.
- **Experiment 02** keeps its own change logic. Moving it onto `useChangeBaseline` and the note pattern is possible later, but was out of scope.
- **Small phones (320 × 568):** the limitation reported in Stage 3 still applies there.
