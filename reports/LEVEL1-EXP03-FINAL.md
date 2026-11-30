# Level 1 · Experiment 03 — Final Validation (Stage 7)

**Linear vs Nonlinear Transformations: the revamp, validated**

| | |
|---|---|
| **Decision record** | ADR-114 in `docs/DECISIONS.md` |
| **Stages** | 1–7 of the plan in `reports/LEVEL1-EXP03-AUDIT.md` |
| **Earlier stage reports** | `reports/LEVEL1-EXP03-STAGE2.md` … `STAGE6.md` |

## 1. What the revamp delivered

| Stage | Commit(s) | Delivered |
|---|---|---|
| 1 · Audit | `dfef68b` | The problem inventory (P0–P3), a mathematical check of every part, and the staged plan. The reported "4 of 4 at bias 0.50" was reproduced: it came from rounding at the threshold. |
| 2 · Correctness | `a1b5712`, `c6f5ae0` | **M1:** exact-precision calculations, with operands that add up and never in scientific notation. **M2:** the hidden-space explanation derived from the data. **M3:** a frame that keeps every hidden point in view. **M4:** best score moved to an effect. Shared formatting (ADR-109). |
| 3 · Controls next to what they change | `a4eedab`, `3185e94`, `a28e96c`, `ba0cf69` | Every slider visible, with nothing to open. Graphs come first and keep a readable size; controls sit beside or directly beneath them; graph heights are capped to the screen; on phones the graph stays pinned while its sliders are dragged. Measured at five sizes (ADR-110). |
| 4 · The three questions | `0250478`, `b835fff`, `689d4fd` | Points can be chosen and followed, with their worked calculations; graph parts are explained; "what changed" notes come from engine rows; the earlier positions and boundary stay faintly visible. Experiment 01's explainer moved to a shared, opt-in hook (ADR-111). |
| 5 · The Part 4 story and Part 2 composition | `77e138e`, `b470ec5` | A three-step walk-through, with the point moving between its two calculated positions (reduced motion respected); layer links with equations; the single-layer overlay; one affine sentence; a linked line on narrow screens (ADR-112). |
| 6 · Learner-facing language | `667618e`, `1206f3b` | "Calculated from your settings", with "How this was computed" one click away; Experiment 03's wording rewritten; an inventory of 154 engine phrases in Levels 1–4 for approval, level by level (ADR-113). |
| 7 · Validation | `6abc994` and this report | The three-question review below, screenshots in both themes at five sizes, axe and overflow at every size and theme, a clean-build full regression, and the standard written into `docs/DESIGN-SCOPE.md` (ADR-114). |

## 2. Three-question review of every visualisation

The standard: **A**, what am I looking at? **B**, what can I interact with? **C**, what changed? "Tested" names the test that checks each claim.

### Part 1 · "Before" graph (the original points)
- **A ✓** The title names the coordinates (x₁, x₂). Each point has a name in words ("Circle point 5, at (0.70, 0.90)"). A hint says points can be chosen. *Tested:* `level1-exp03-stage4.spec` Part 1 A.
- **B ✓** Click, tap, or Tab and Enter choose the point to follow; it gets a ring here and in "After". Pointing at a point highlights it in both graphs. *Tested:* Stage 4 Part 1 B (keyboard, click), touch at 390 px.
- **C ✓** It never changes: the original points are the reference. The ringed point's calculation updates below.

### Part 1 · "After" graph (the transformed points)
- **A ✓**
  - Axes x′, y′. The original grid is shown faintly, with a one-line key.
  - The label reads "Calculated from your settings", and "How this was computed" gives the provenance.
  - The two rows of sliders are named by the coordinate and the direction they move points ("x′: the new horizontal position ↔ · moves points left or right in the “After” graph").
  - *Tested:* Stage 3 layout spec; Stage 6 spec.
- **B ✓**
  - Points can be chosen, as in "Before".
  - Six sliders and their number fields sit directly beneath the graph on desktop. On tall phones the graph stays pinned while they are dragged.
  - *Tested:* Stage 3 at five sizes; phone sticky test.
- **C ✓**
  - A note derived from the engine's points: "Every point moved by the same amount, 0.30 to the right … The highlighted point moved from (1.42, 0.90) to (1.72, 0.90)".
  - Faint rings and dotted lines show where every point was.
  - The ringed point's own calculation is written out, and it adds up.
  - *Tested:* `level1-exp03-stage4.test` (`moveNote`, `pointCalc` for every preset); Stage 4 Part 1 C; Stage 3 relationship test (x′ row moves only sideways, y′ row only up or down).

### Part 2 · plots ① → ② → ③ (and ④)
- **A ✓**
  - Each plot opens with how it was reached and that layer's two equations ("① → Layer 1 (Turn) → ②", "x′ = (x₁ × 0.866) + (x₂ × −0.500) + 0.000").
  - Points are named.
  - *Tested:* `level1-exp03-stage5.spec` Part 2 links.
- **B ✓**
  - Choose a point in any plot; it is ringed in all of them.
  - "Find the single layer" adds ④ and a checkbox lays its result over ③.
  - *Tested:* Stage 4 Part 2 A, B (Space, click); Stage 5 overlay.
- **C ✓**
  - The follow note traces the point ("(1.30, 0.50) → Layer 1 → (0.88, 1.08) → Layer 2 → (−0.88, 1.08)"). After a new layer choice it adds "now ends at … instead of …", with trails in the plots that changed.
  - The overlay key says the rings sit exactly on the Layer 2 points, as the engine's comparison shows (ring centres within 0.5 px).
  - *Tested:* `followNote` unit tests; Stage 4 Part 2 C; Stage 5 overlay.

### Part 3 · XOR with one straight line
- **A ✓**
  - The legend names every mark: shading, boundary, targets, correct and incorrect rings.
  - A fixed key explains the dashed earlier boundary.
  - *Tested:* Stage 4 Part 3.
- **B ✓**
  - Three sliders beside the graph on desktop, directly beneath it on tablets.
  - The graph is pinned on tall phones; keyboard steps work.
  - The points are deliberately not choosable: the part is about the line.
  - *Tested:* Stage 3 layout; Stage 4 keyboard.
- **C ✓**
  - The earlier boundary stays visible, dashed.
  - The note names exactly the points that changed side, with ✓ or ✕ and the score: "(0, 1) is now on the output-0 side (XOR expects 1 ✕) … Score: 3 → 1 of 4".
  - The approved sentence about one line not being enough is kept.
  - *Tested:* `flipNote` unit tests against engine rows; Stage 4 Part 3 C.

### Part 4 · input-space graph (the network's decision)
- **A ✓**
  - Part chips: The four points, Decision boundary, Shading, Rings and marks. Each is explained on hover, focus or tap, and emphasised in the graph.
  - The label reads "Calculated from your settings".
  - *Tested:* Stage 4 Part 4 A.
- **B ✓**
  - The chips, and points that can be chosen to follow an example in both graphs and the output panel.
  - The walk-through steps.
  - The settings panel, directly beneath on desktop, between the graphs below 1000 px.
  - *Tested:* Stage 4 Part 4 B, touch; Stage 3 layout.
- **C ✓**
  - The earlier boundary is dashed, and the score updates.
  - The walk-through's step 3 lists each side of the line from the engine's outputs.
  - *Tested:* Stage 4 Part 4 C; `walkSteps` unit tests.

### Part 4 · hidden-space graph (where the hidden layer puts the points)
- **A ✓**
  - Part chips: Axes, The four points, Output neuron's line, Shading, Rings and marks.
  - The caption says what the axes are ("Across: hidden neuron 1’s output (hidden 1). Up: hidden neuron 2’s output (hidden 2)").
  - Each bias slider says which way it moves points ("moves points left or right ↔ in the hidden-space graph").
  - *Tested:* Stage 4 Part 4 A; Stage 3 relationship test.
- **B ✓**
  - Points can be chosen.
  - Both bias sliders and the activation choice are in the settings panel next to the graph at every size.
  - The three-step walk-through.
  - *Tested:* Stage 3, 4 and 5 specs.
- **C ✓**
  - Each example moves from → to, with faint marks of the earlier positions, the earlier line, and a note naming the control, the moves, any changed outputs and the score. Under ReLU, if nothing moved, it says why.
  - In the walk-through, (0, 0) visibly slides from (0, −1) to (0, 0) between the two calculated positions, on one shared set of axes; with reduced motion it appears there at once.
  - *Tested:* `xorChangeNote` and `walkSteps` unit tests; Stage 4 Part 4 C; Stage 5 step-through with sampled positions, and reduced motion.

### Part 4 · output panel and "Show the calculation"
- **A ✓** It names the followed example, the output rule, its inputs from the hidden layer, its weights and bias, z, and the output against XOR.
- **B ✓** It follows the example chosen in either graph. "Show the calculation" opens the full written calculation.
- **C ✓**
  - Values update at once, with the precision each one needs.
  - At the threshold it says which side of 0 z falls on ("z = −0.001 is slightly below 0 (by 0.001), so the output is 0").
  - *Tested:* `level1-exp03-stage2.test` (operands add up over 60 settings; decision text matches the engine); Stage 2 browser test at 0.499.

**All 8 visualisations answer A, B and C.**

### Checklist (`docs/DESIGN-SCOPE.md`, the interaction standard)

| # | Item | Status in Experiment 03 |
|---|---|---|
| 1 | Every element named in words | ✓ Legends, captions, part chips, point names. |
| 2 | Reachable by mouse, touch and keyboard; visibly marked | ✓ Tested by keyboard and touch in every part. Focus rings; axe passes in both themes at all five sizes. |
| 3 | State-derived explanations, tested against data | ✓ Every note function has unit tests against engine rows. |
| 4 | Controls within one screen; graph not shrunk | ✓ At every size except 320 × 568 (§4). |
| 5 | Numbers add up at the precision shown | ✓ `precisionFor` in every written calculation; tested. |
| 6 | Animation only between two calculated results; reduced motion | ✓ |
| 7 | What a number is, always visible; how, one click away | ✓ |

## 3. Responsive and accessibility validation

### Screenshots
40 screenshots in `reports/screenshots/exp03-final/`, named `<light|dark>-<part1..part4>-<width>.png`:
- every part at 1440 × 900, 1024 × 768, 768 × 1024, 390 × 844 and 320 × 568;
- in both the light and the dark theme.

### Automated checks at every size and theme (`final-checks.json`)

| Theme | 1440 × 900 | 1024 × 768 | 768 × 1024 | 390 × 844 | 320 × 568 |
|---|---|---|---|---|---|
| Light: horizontal overflow | 0 | 0 | 0 | 0 | 0 |
| Light: axe violations (WCAG 2.1 AA) | none | none | none | none | none |
| Dark: horizontal overflow | 0 | 0 | 0 | 0 | 0 |
| Dark: axe violations (WCAG 2.1 AA) | none | none | none | none | none |

These add to the existing accessibility spec (both themes, default state) and the Stage 5 audit (walk-through at step 3 with the overlay on, both themes).

### Dark theme, visual review
- Graphs, chips, slider fills, the walk-through panel and the "Calculated from your settings" label are all legible.
- The faint "before" marks and dashed lines stay distinguishable on the dark background.
- See, for example, `dark-part4-1440.png`, `dark-part1-390.png` and `dark-part2-1024.png`.

## 4. Accepted deviations

| # | Deviation | Why accepted | Follow-up |
|---|---|---|---|
| 1 | On a 320 × 568 phone a graph and its control cannot be on screen together. | The site header is pinned and about 200 px tall on phones, leaving 368 px. The controls still sit directly under each graph, and every change is visible after a short scroll. | A site-wide change to unpin or compact the header on short screens would affect every page, so it needs its own approval. |
| 2 | Part 1's "After" graph has a fixed range (−3…3), so some settings put a point at the edge, e.g. (2.86, 1.20). | Fitting the frame would rescale the grid while dragging, hiding the very change being shown. Part 4's hidden graph grows in whole steps for this reason (Stage 2). | The same whole-step growth could be applied to Part 1 if wanted. |
| 3 | On phones the walk-through text can grow by a few lines between steps. | Reserving the longest text (282 px at 320 px) would leave a large empty box. It happens only when a step button is pressed, never during a drag. | — |
| 4 | Part 2's single-layer equation shows four decimals with the Turn preset (e.g. 1.3856). | That is the exact-precision rule: the numbers are exact at that precision. | — |
| 5 | Part 3's points cannot be chosen, and the line cannot be dragged directly. | The part's interaction is its three sliders. Dragging the line (audit C4, P2) was not in any stage. | Possible later enhancement. |
| 6 | Other experiments still use the developer wording. | By design: Stage 6 changed Experiment 03 only and inventoried the rest. | Roll-out level by level, each after approval (`reports/ENGINE-PHRASE-INVENTORY.md`). |
| 7 | Experiment 02 keeps its own change logic. | Outside the scope of Experiment 03. | It could adopt `useChangeBaseline` and the note pattern later. |

## 5. Clean-build full regression
The run started by deleting `dist`, then built from scratch; no source changed during it.

| Check | Result |
|---|---|
| Lint (`eslint --max-warnings=0`) | Pass |
| Prettier | Pass |
| Type check (`tsc -b`) | Pass |
| Unit tests | **1061 / 1061** pass (78 files) |
| Gradient checks | 54 / 54 pass |
| Repeatability (determinism) | 18 / 18 pass |
| Parity | 8 / 8 pass |
| Production build, from clean | OK |
| Browser tests, full suite (Chromium) | **229 / 229** pass, with no failures or flakes |

The browser suite covers:
- every Level 1–4 page;
- the 6 Experiment 03 specs: original, Stage 2 threshold, Stage 3 layout, Stage 4 three questions, Stage 5 walk-through and overlay, Stage 6 language;
- Experiments 01 and 02, unchanged;
- the site-wide layout spec at five widths;
- the accessibility spec in both themes;
- the capability inventory and the control audit;
- the performance and study-mode checks.

**Growth across the revamp**, measured from the Stage 1 baseline:

| | Before Stage 2 | Now |
|---|---|---|
| Unit tests | 1007 | 1061 |
| Browser tests | 196 | 229 |

## 6. Files of this stage

| File | Change |
|---|---|
| `scripts/exp03-final-shots.ts` | New. Screenshots in both themes at five sizes, with axe and overflow checks. |
| `reports/screenshots/exp03-final/` | New: 40 screenshots plus `final-checks.json`. |
| `docs/DESIGN-SCOPE.md` | New section: the interaction standard and its checklist. |
| `docs/DECISIONS.md` | ADR-114. |
| `reports/LEVEL1-EXP03-FINAL.md` | This report. |

**No source change in Stage 7.** The experiment is as committed in Stage 6.
