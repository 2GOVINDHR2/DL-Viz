# Level 1, Experiment 03 (Linear vs Nonlinear Transformations): Stage 1 audit and revamp plan

Audited at commit `5392363` (branch `claude/exciting-heisenberg-weq2n6`), 2026-11-29. Every finding below was checked against the running code: the engine through `npx tsx` and the built page through Playwright, at the commit named. Screenshots were not taken on trust. **No redesign has started. This document waits for approval.**

---

## A. Existing architecture

### A.1 Files

| Role | File | Notes |
|---|---|---|
| Page (all four parts, the network run and the live question) | `src/learn/level1/Experiment03.tsx` (1,144 lines) | `Part1`–`Part4`, `PRESETS`, `transformed`, `equivalentLayer`, `xorNetRun`, `xorQuestions`, `XorCalculation`, `OUTPUT_RULE` |
| Content: introduction, objectives, primer, tour, explore, questions | `src/experiments/level1.ts` (object `id: '03'`; `EXP03_XOR_NET`) | Part 4's fixed weights: hidden W all 1, hidden b (0, −1), output W (1, −2), output b −0.5 |
| Page frame: introduction, Key Ideas, Explore, Check, pager | `src/learn/components/ExperimentLayout.tsx` | Shared by every lesson in Levels 1–4. Opt-in: `intro`, `explain`, objective headings |
| Explore activities (hints, progress, reflection) | `src/learn/components/ExplorationChallenges.tsx` | Guided mode when a challenge has `hints` (ADR-105) |
| Knowledge check | `src/learn/components/KnowledgeCheck.tsx` | A live question resets when its wording changes |
| Sliders, segmented choices, disclosures, badges, tooltips | `src/learn/components/ui.tsx` (`ValueSlider`, `Segmented`, `Disclosure`, `EngineBadge`, `Term`) | Shared by all levels |
| Formula (KaTeX) | `src/learn/components/MathNote.tsx` | Part 2 only |
| Coordinate plots (Parts 1 and 2) | `src/learn/viz/TransformPlot.tsx` | Used **only** by Experiment 03 |
| Decision-boundary plots (Parts 3 and 4) | `src/learn/viz/DecisionBoundary.tsx` (+ `contour.ts`) | Shared by L1 Exp02/03/04, L2 Exp05 and L3 Exp04. Opt-in `annotate`, `onPick`, `onHover`, `selected` |
| Engine runs | `src/learn/engine/probe.ts` (`probe`, `probeGrid`, `stepRule`) | Real `TraceStore.generate` runs with learning rate 0, cached by specification |
| Perceptron rows (Part 3) | `src/learn/level1/Experiment02.tsx` (`perceptronRows`) | Shared with Experiment 02 |
| Number formatting | `src/learn/format.ts` (`fmt`); `src/learn/level1/exp01/calc.tsx` (`digitsFor`, `plus`) | `digitsFor` is **not used** in Part 4 (see M1) |
| Styles | `src/learn/learn.css` (`lv-p3-*`, `lv-tp-*`, `lv-db-*`, `lv-sliders-lg`) | |

### A.2 Component hierarchy

```
Experiment03  (state: xor = {activation, hiddenBias})
└─ ExperimentLayout(intro, liveQuestions = xorQuestions(xor), explain)
   ├─ ConceptPrimer (3 cards)
   ├─ Part1   state: preset, W[4], b[2], change          → transformed(…,1) → TransformPlot ×2
   ├─ Part2   state: p1, p2, combined                    → equivalentLayer(p1,p2) → TransformPlot ×3–4, MathNote
   ├─ Part3   state: w[2], b, best, moved                → perceptronRows(XOR) + probeGrid → DecisionBoundary
   ├─ Part4   props: xor; state: hover, picked           → xorNetRun(xor) → DecisionBoundary ×2,
   │                                                       output-neuron panel, XorCalculation, bias sliders
   ├─ ExplorationChallenges (4 guided activities)
   └─ KnowledgeCheck (3 fixed + 1 live)
```

### A.3 State and calculation flow

All state is local React state, and every derived value is recomputed with `useMemo` from engine probes, so nothing is stored twice:
- **Part 1:** `(W, b)` go to `transformed`. One probe of 8 points plus 50 grid-line samples gives the plotted coordinates and the example point.
- **Part 2:** `(p1, p2)` go to a two-layer probe. A basis probe on (0, 0), (1, 0) and (0, 1) gives the equivalent layer, which is run again; the largest difference is checked against `PRECISION = 1e-9`.
- **Part 3:** `(w, b)` go to `perceptronRows`, which reads the per-row z and products from engine probes, and `probeGrid` gives the shading.
- **Part 4:** `xor` goes to `xorNetRun`. One probe gives the hidden z, the hidden a and the output z. The single-input probes `productsOf` give each product. `probeGrid` gives the input-space region, and a second `probeGrid` gives the hidden-space line.

The score, the two graphs, the output panel, "Show the calculation" and the live question all read this one result. **There is no second calculation path, and none of the state can go stale.**

### A.4 Engine and trace integration

Experiment 03 uses **probes, not training traces**: each probe is a real `TraceStore.generate` run at learning rate 0. The page shows only `EngineBadge` with the step count of the probe behind the visible plot (Parts 1 and 4), plus raw engine wording in a few sentences (see L-section). No trace explorer is used here.

### A.5 Tests that exist

| Test | What it covers |
|---|---|
| `tests/unit/level1-exp03.test.ts` (13) | Engine equations per preset; every preset pair's equivalence (< 10⁻⁹); W₁W₂ and b₁W₂ + b₂; XOR sweep of 9,261 settings (best 3 of 4); Part 4 by hand (4/4 ReLU, 3/4 none); ReLU rule; products; live question; approved wording; explore data |
| `tests/unit/level1-engine.test.ts`, `level1-vocabulary.test.ts` | Engine regression; Level 1 vocabulary |
| `tests/e2e/level1-exp03.spec.ts` (5), `level1.spec.ts` | Presets, squash, equivalence, Part 3 expectation, Part 4 linking and calculation, breaking the solution |
| `tests/e2e/a11y.spec.ts`, `layout.spec.ts` (II), `capabilities.spec.ts` | WCAG automated checks, overflow at 5 widths, capability inventory |

**Missing coverage, found by this audit:**
1. **Displayed-calculation consistency:** that the numbers written in the calculation add up to the shown result (M1).
2. **Hidden-space points outside the plot** (M3).
3. **Continuous slider dragging** (only typed values are tested).
4. **Keyboard and touch on graph points:** focus and Enter are covered only for Experiment 02's chart.
5. **Mobile layout of the linked Part 4 graphs** beyond "no overflow".
6. **The Part 4 explanation text against the data** (M2).

---

## D. Mathematical verification

### D.1 Part 4: the reported "4 of 4 with hidden bias 1 = 0.50"

**Reproduced with the actual implementation** (`xorNetRun`, ReLU, output rule "1 when z ≥ 0"):

| Hidden biases | (0,0) z → out | (0,1) | (1,0) | (1,1) z → out | Correct |
|---|---|---|---|---|---|
| (0, −1), the default | −0.5 → 0 ✓ | 0.5 → 1 ✓ | 0.5 → 1 ✓ | −0.5 → 0 ✓ | **4/4** |
| **(0.5, −1)** | **0 → 1 ✕** | 1 → 1 ✓ | 1 → 1 ✓ | **0 → 1 ✕** | **2/4** |
| (0.4, −1) | −0.1 → 0 ✓ | 0.9 ✓ | 0.9 ✓ | −0.1 → 0 ✓ | 4/4 |
| (0.6, −1) | 0.1 → 1 ✕ | 1.1 ✓ | 1.1 ✓ | 0.1 → 1 ✕ | 2/4 |

The hand calculation in the brief is right. The implementation agrees with it: at exactly 0.5 it reports **2 of 4**.

**In the built page**, the same answer appears everywhere when the bias is set to 0.5 by arrow keys or by typing:
- the score reads "2 of 4";
- the output panel for (0, 0) shows z = 0.00, output 1, ✕;
- the live question's correct option is 2.

**Not a stale state, a binding error, a synchronisation error or an engine bug**, because every view reads one engine result.

**The cause of the screenshot: displayed values are rounded to two decimals, at the decision threshold.** The number field accepts any precision. With hidden bias 1 typed as **0.499**, the page shows:
- score "4 of 4 correct" (which is true: z = −0.001 for (0,0) and (1,1));
- the calculation "hidden 1: z = … + 0.50 = 0.50";
- then "z = (0.50 × 1) + (0.00 × −2) + (−0.5) = 0.50 + (0.00) + (−0.5) = **−1.0e-3**".

The displayed operands add up to 0, which would give output 1 and ✕, yet the result is −0.001 and the score is 4 of 4. A learner checking by hand reaches the opposite conclusion. The result also falls into e-notation.

This is **defect M1, priority P0**. Part 4 formats with a fixed two decimals (`fmt(v)`, `fmt(v, 1)`), while Experiments 01 and 02 already use `digitsFor`, which widens to four decimals when a value needs it.

### D.2 Other checks (all pass unless noted)

- **Part 1.** The engine computes x′ = (x₁ × W[0]) + (x₂ × W[2]) + b[0] and y′ = (x₁ × W[1]) + (x₂ × W[3]) + b[1]. The equations displayed under the plots, and the controls grouped by output row, use exactly that layout (unit test). Grid lines and points come from the same probe. Each preset does what its description says, with stretch ×1.6/×0.6, a 30° turn, shear 0.8, mirror x′ = −x₁ and shift (0.8, −0.6) (unit test).
- **Part 2.** For all 36 preset pairs, the equivalent layer matches the two-layer picture on all points and grid samples to < 10⁻⁹. Its weights equal W₁W₂ and its biases equal b₁W₂ + b₂ in the engine's row-vector form (unit test). The comparison uses an absolute tolerance of 10⁻⁹ and shows "match within numerical precision", never raw e-notation.
- **Part 3.** A sweep of 21³ weight and bias settings reaches at most 3 of 4 (unit test). The region is shaded where z ≥ 0, consistent with z = 0 → 1.
- **Part 4.**
  - Hidden sums, ReLU (negative → 0, else unchanged), the products and the output z are all checked against the engine (unit test).
  - The two graphs are synchronised by construction.
  - **Defect M2:** the hidden-space caption says "(1, 1) moves away from the line of the others". The data say otherwise: with and without ReLU, (1, 1) is at (2, 1). The point that moves is **(0, 0), from (0, −1) to (0, 0)**. The error was introduced in ADR-107.
  - **Defect M3:** the hidden-space plot is fixed to −0.6 … 2.4. With hidden bias 1 = 2, three of the four points are drawn outside the plot, with no indication.

---

## B. Problem inventory

Priorities: **P0** = wrong or misleading for the learner; **P1** = blocks understanding or interaction; **P2** = improves clarity; **P3** = polish.

### 1. Pedagogical clarity

| # | Location | Current behaviour | Why it is a problem | Recommendation | P |
|---|---|---|---|---|---|
| C1 | Part 1, first view | General equation, six presets, feedback note, two plots, live equations, then the sliders (collapsed) | Too many layers before the learner touches anything. The plots come after a block of text | Order: plots + presets first, then the live equation directly under the "after" plot, then the explanation of weights and biases on demand | P2 |
| C2 | Linear vs affine | Explained in a `Term` tooltip in Part 1 and in the Part 2 mathematical disclosure | Beginners never open the tooltip; "affine" appears unannounced in Part 2 ("linear or affine") | One sentence where the Shift preset is first used: "Strictly, adding a bias makes this an *affine* transformation; we keep saying ‘linear layer’, as most people do." No further terminology | P2 |
| C3 | Part 2 | Three plots in a row with small "These enter Layer 1" notes | The *composition* idea (output of layer 1 becomes input of layer 2) is not shown, only stated | Arrows between plots labelled with each layer's equation. Pick one point and follow it through all three plots | P1 |
| C4 | Part 3 | Correct framing and expectation (ADR-107) | The only interaction is sliders, and the reason no line works is left to the text | Let the learner tilt and slide the boundary line directly (drag), with the best score so far. Optional: "show why" overlays the two diagonals | P2 |
| C5 | Part 4 | Two graphs, output panel, calculation, biases: five things at once | The key story (ReLU moves (0, 0) and makes the points separable) is buried | A three-step guided comparison in place: "1 · No activation" → "2 · Apply ReLU (watch (0, 0) move)" → "3 · The output line now separates them", animating each point from its linear to its ReLU position | P1 |

### 2. Component discoverability

| # | Location | Current | Problem | Recommendation | P |
|---|---|---|---|---|---|
| D1 | Part 4 graph points | Hover and click work (ADR-107); one grey sentence says so | No visual affordance: a pointer cursor appears only on hover | Experiment 01's pattern: a visible "Parts" button row plus an explanation strip; dashed outline and "tap a point" hint on first view; focus ring | P1 |
| D2 | Parts 1–2 plots | Static | The learner cannot ask "where did *this* point go?" | Selectable points in `TransformPlot` (shared with the Part 1 → Part 2 follow-through), with the point's own calculation | P1 |
| D3 | Hidden-space axes | "hidden 1 →", "hidden 2 ↑" | Nothing says these are the two hidden neurons' outputs | Axis labels "hidden neuron 1 output" and "… 2 output", with an explanation on hover or tap (A of the standard) | P2 |
| D4 | Part 1 rows of weights | Two fieldsets inside a collapsed disclosure | Squash-the-plane (Explore 1) depends on finding them | See S1 | P1 |

### 3. Slider and control usability

| Control | Changes | Affects (calculation → visualisation) | Continuous? | Value visible? | Position | Issue |
|---|---|---|---|---|---|---|
| Part 1 preset (Segmented) | W, b | `transformed` → "after" plot, live equations, feedback | n/a (discrete) | ✓ | Above the plots | OK |
| Part 1 `p1:w0…w3`, `p1:b0…b1` (6 sliders, ±2, 0.1) | W[i], b[j] | same | ✓ (input events) | ✓ field + "was" | **Collapsed disclosure below the live equations**: about one screen from the "after" plot | **S1 (P1)**: the plot is off-screen while dragging |
| Part 2 Layer 1 / Layer 2 (Segmented) | presets | `equivalentLayer` → plots 2–4 | n/a | ✓ | Above the plots | OK |
| Part 2 "Find the single layer" | shows plot 4 + equation | | n/a | | Below the plots | OK |
| Part 3 `p3:w0`, `p3:w1`, `p3:b` (±5, 0.1) | w, b | `perceptronRows` + grid → chart, score, feedback | ✓ | ✓ | Beside the chart (desktop); below it on phones | S2 (P2): on phones the chart scrolls away; add a sticky compact chart or put the controls above it |
| Part 4 activation (Segmented) | activation | `xorNetRun` → all Part 4 views | n/a | ✓ | Above the graphs | OK |
| Part 4 `p4:b0`, `p4:b1` (±2, 0.1) | hidden biases | `xorNetRun` → both graphs, score, panel, calculation, live question | ✓ | ✓ (but see M1) | **Collapsed, 1,310 px below the hidden-space graph** (measured at 1280 px) | **S3 (P0/P1)**: the learner cannot see the effect while dragging; Explore 4 depends on it |

**Visibility recommendation:**
- *Visible by default:* the Part 1 presets, the **two rows of weights and the two biases** (compact, beside the "after" plot), the Part 3 sliders, the Part 4 activation choice and the **two hidden biases** (beside the hidden-space graph).
- *Advanced (collapsed):* the formula and the "how the equivalent layer was found" detail, the engine provenance (see L), and "Show the calculation".

### 4. Visualisation interaction (per visualisation)

| Visualisation | What the learner sees | Interactive now | Hard to understand | Controls | Changes visible? | Meaningful addition |
|---|---|---|---|---|---|---|
| P1 Before plot | 8 points (2 classes), grid | none | Why two classes? (they matter later) | — | static | Selectable point, mirrored in the After plot (D2) |
| P1 After plot | transformed points and grid | none | Which point went where | presets, 6 sliders | yes, but sliders off-screen (S1) | Same selection; faint "ghost" of the original grid to compare |
| P2 plots 1–3 | the stages | none | Composition not visible (C3) | 2 presets | yes | Follow one point; arrows with layer equations |
| P2 plot 4 | equivalent result | none | — | button | yes | Overlay on plot 3 (toggle) to *see* they coincide |
| P3 chart | XOR points, region, line | none (sliders only) | Why no line works | 3 sliders | yes | Drag the line (C4) |
| P4 input-space chart | region from the 2-2-1 net | hover/click points | Non-straight boundary unexplained | activation, biases | yes | "Shaded = network says 1" legend is there; add one sentence on why the boundary bends |
| P4 hidden-space chart | 4 points, output line | hover/click points | Axes (D3); points can leave the plot (M3) | activation, biases | yes, but biases far away (S3) | Animate linear → ReLU positions (C5); auto-fit or clamp with an edge marker (M3) |
| P4 output panel + calculation | numbers for one point | follows selection | Rounding (M1) | — | yes | Use digit-aware formatting; highlight the changed number after each interaction |

### 5. Visual feedback and synchronisation

| # | Location | Current | Problem | Recommendation | P |
|---|---|---|---|---|---|
| F1 | Part 4 after a bias change | Values update instantly | Nothing points out *what* changed (which point crossed the line) | The "C" of the standard: a change note like Experiment 02's ("(0, 0) is now classified 1 ✕ because its z rose to 0.00"), from the before/after rows | P1 |
| F2 | Part 1 sliders | Feedback names the weight or bias | Good (ADR-107). Missing a visual cue on the plot | Briefly highlight the moved grid lines or points | P3 |
| F3 | Part 3 | Feedback after the first change | Repeats the same sentence every time | Mention which point changed side, as in Experiment 02 | P2 |

### 6. Learner-facing language

| # | Where | Text | Shared? | Recommendation | P |
|---|---|---|---|---|---|
| L1 | Exp03 P1, P4; Exp01; Exp02; Exp04 (`EngineBadge text="Live engine calculation"`) | "Live engine calculation · 653 steps recorded" | `EngineBadge` in `ui.tsx`, used **90 times in 27 files** in Levels 1–4; explained by the site footer (`Shell.tsx`) | Split it in two: a learner line saying what the numbers *are* ("Calculated from your settings"), plus an optional "How this was computed" disclosure keeping the engine provenance and step count. This is a shared-component change, so make it opt-in per experiment, then roll out level by level | P1 |
| L2 | Exp03 P1 | "The layer the engine is running now:" | Exp03 only | "Your layer’s equations:" | P2 |
| L3 | Exp03 P2 | "The engine ran both versions on all 8 points and every grid line." | Exp03 only | "Both versions put all 8 points and every grid line in the same final positions." (Provenance goes into the disclosure) | P2 |
| L4 | Exp03 live question feedback | "The engine’s run with these settings: …" | Exp03 only | "With these settings: …" | P2 |
| L5 | Exp03 error notes | "The engine could not run this setting." | Pattern in many experiments | "This setting cannot be calculated: …" | P3 |
| L6 | Across Levels 2–4 | "computed by the engine", "the engine’s value", "A real recorded run" (TraceExplorer header) | Many files | Same split as L1. Inventory per file in Stage 6 | P2 |

The provenance itself (real computation, not illustration) is a core value of the project and must stay available. The aim is to separate *what it means* (always visible) from *how it was computed* (optional).

### 7. Mathematical correctness

| # | Location | Current | Problem | Recommendation | P |
|---|---|---|---|---|---|
| M1 | Part 4 output panel and `XorCalculation` | Fixed two decimals (`fmt`) | Operands that do not add up to the shown result at the threshold; e-notation; a hand check contradicts the score (D.1) | Use `digitsFor` (as in Experiments 01 and 02) over every value of the line; never show e-notation; when \|z\| < 0.005, say so: "z is very slightly below 0 (−0.001), so the output is 0". Add a unit test that the displayed operands add up to the displayed result | **P0** |
| M2 | Part 4 hidden-space caption | "(1, 1) moves away from the line of the others" | Factually wrong; it is (0, 0) that moves | Correct the sentence, and derive it from the data (compare the linear and ReLU rows) with a test | **P0** |
| M3 | Part 4 hidden-space plot | Fixed frame −0.6 … 2.4 | Points vanish for larger biases (verified at b₁ = 2) | Fit the frame to the points (with a minimum frame), or clamp with an edge marker as `ActivationGraph` does | P1 |
| M4 | Part 3 | `if (correct > best) setBest(correct)` during render | React anti-pattern (works, but double-renders) | Move to an effect or derive from history | P3 |

### 8. Responsive design and accessibility

| # | Location | Current | Problem | Recommendation | P |
|---|---|---|---|---|---|
| R1 | Part 4 at ≤ 860 px | The two graphs stack, then the panel, calculation and sliders | The linked hover cannot be seen (the other graph is off-screen) | On narrow screens, show the selected point's two positions side by side in a compact row | P2 |
| R2 | SVG points as buttons | `role=button` and `tabIndex` on `<g>` | Works with keyboard (tested in Experiment 02 only); focus ring is subtle | Shared focus style; e2e keyboard test for Experiment 03 | P2 |
| R3 | Long page | About 4 screens per part at 1280 px | Learners lose their place | An in-page part navigator (Parts 1–4), like the section list at the top | P3 |

---

## C. Reusable design patterns

### C.1 The interaction standard (proposed for Levels 1–4)

Every interactive visualisation answers three questions:
- **A. What am I looking at?** A legend in words, an axis meaning, and on-demand explanations of each element.
- **B. What can I interact with?** A visible affordance: a list of explainable parts (buttons), a hint on first view, cursor and focus styles. Never hover-only.
- **C. What changed?** Immediate visual feedback plus a one-line explanation derived from the before and after state of the real computation.

Proposed checklist for every new or revised visualisation, in a new section of `docs/DESIGN-SCOPE.md`:
1. Every visual element is named in words.
2. Every interactive element is reachable by mouse, touch and keyboard, and visibly marked.
3. Every change produces a state-derived explanation that the tests compare with the data.
4. Controls are within one screen of what they change.
5. Displayed numbers add up at the precision shown.

### C.2 What exists and can be reused

| Need | Existing | Reuse as is? |
|---|---|---|
| Explain parts on hover, focus or tap, with a parts button row and an explanation strip | `NeuronExplainer` (Exp01): local state, `hit()` handler factory, `PART_TEXT`, `.lv-n1-parts`, `.lv-n1-explain` | **Generalise.** Extract a hook `useExplainable<P>()` (hover, pinned, handlers, keyboard) and a small `ExplainStrip` component. Exp01 keeps its look and gets refactored onto the hook |
| Selectable and linked points on a decision chart | `DecisionBoundary` `onPick`, `onHover`, `selected`, `annotate`, stacked labels | Yes (opt-in). Add a frame that fits the points (M3) as an opt-in |
| Selectable points on coordinate plots | — (`TransformPlot` is static) | **New**, inside `TransformPlot` (used only here): `selected`, `onPick`, `onHover`, ghost grid |
| Change explanation from before/after | Exp02's `flipped` diff and `CHANGE_TEXT` | Extract `useChangeNote(rows, key)` to share across Exp02, Exp03 and later |
| Digit-aware calculation lines | `digitsFor`, `plus`, `combineLines` (`exp01/calc.tsx`) | Yes. Move to `src/learn/format.ts` (shared) |
| Large sliders | `.lv-sliders-lg` + `ValueSlider` | Yes |
| Progressive hints, progress, reflection, explanation | `ExplorationChallenges` guided mode | Yes |
| Off-scale marker | `ActivationGraph` edge pin | Pattern to copy for M3 |
| Engine provenance | `EngineBadge` | Extend with an opt-in learner label plus a provenance disclosure (L1) |

---

## E. Staged implementation proposal

Each stage ends with its own tests, commit and push. Stages 2–5 touch Experiment 03 only, except where a shared pattern is extracted (always opt-in, with other users unchanged).

### Stage 2: correctness fixes (P0) and shared formatting

- **Scope:** M1, M2, M3, M4.
- **Files:**
  - `Experiment03.tsx`;
  - `format.ts` (move `digitsFor` and `plus` there, re-exported from `exp01/calc.tsx`);
  - `DecisionBoundary.tsx` (an opt-in frame that fits the points, or an edge marker).
- **Behaviour:**
  - every Part 4 line shows enough digits to add up;
  - no e-notation;
  - a threshold note when \|z\| < 0.005;
  - the caption is derived from the data;
  - points never leave the hidden-space plot.
- **Dependencies:** none.
- **Acceptance:**
  - at b₁ = 0.499 the calculation reads "0.499 … = −0.001" and the panel explains the near-zero case;
  - at b₁ = 2 all points are visible;
  - the caption names (0, 0) as the point that moves.
- **Tests:**
  - a unit test that the displayed operands add up to the displayed result, over a sweep of biases including ±0.001 around the thresholds;
  - a unit test that the caption matches the rows;
  - e2e at b₁ = 0.499 and 2.

### Stage 3: controls next to what they change (S1–S3, D4)

- **Scope:**
  - Part 1 rows of weights visible beside the "after" plot;
  - Part 4 hidden biases beside the hidden-space graph;
  - Part 3 controls first on phones.
- **Files:** `Experiment03.tsx`, `learn.css` (`lv-p3-*`).
- **Behaviour:** no control is more than one screen from its visualisation at 1280 and 390 px.
- **Acceptance:** a measured distance in e2e (as in this audit): < 600 px at 1280 px, and visible together at 390 px or adjacent via a compact sticky view.
- **Tests:** e2e distance checks; layout II; the capability inventory (record moved controls; none removed).

### Stage 4: the three-question standard in every visualisation (D1–D3, C3, F1–F3)

- **Scope:**
  - extract `useExplainable` from `NeuronExplainer` (Exp01 behaviour unchanged);
  - selectable points in `TransformPlot` (Parts 1–2: follow one point through both layers);
  - parts lists and explanation strips for the Part 4 graphs, with axis meanings;
  - change notes for Parts 1, 3 and 4 derived from before/after rows.
- **Files:** `exp01/NeuronExplainer.tsx` → `components/useExplainable.ts` + `ExplainStrip.tsx`; `TransformPlot.tsx`; `Experiment03.tsx`; possibly `useChangeNote` shared with Exp02.
- **Acceptance:** for every visualisation, an e2e test checks A (a named element), B (keyboard and touch reach a point or part) and C (a change produces the state-derived note).
- **Tests:** Exp01 e2e unchanged and passing; new Exp03 e2e; unit tests for the change notes against rows.

### Stage 5: the Part 4 story and Part 2 composition (C1, C2, C5, R1)

- **Scope:**
  - guided three-step comparison in Part 4, with points animating between their linear and ReLU positions (reduced-motion respected);
  - Part 2 arrows with layer equations;
  - the overlay toggle (plot 4 on plot 3);
  - the one-sentence affine note at the Shift preset;
  - the compact linked view on narrow screens.
- **Files:** `Experiment03.tsx`, `TransformPlot.tsx`, `learn.css`.
- **Acceptance:** each step's text is derived from the engine rows; the overlay shows coincidence visually; no new terminology beyond "affine" once.
- **Tests:** unit tests for the step texts against the rows; e2e step-through; a11y; layout.

### Stage 6: learner-facing language (L1–L6), first in Experiment 03, then rolled out

- **Scope:**
  - `EngineBadge` gets an opt-in learner label plus a "How this was computed" disclosure (provenance, step count);
  - the Exp03 sentences L2–L5;
  - an inventory of every engine phrase in Levels 1–4 with proposed replacements;
  - the roll-out to other experiments, one level per commit, each only after approval.
- **Files:** `components/ui.tsx`, `Experiment03.tsx`, then per level.
- **Acceptance:**
  - no developer phrasing in Exp03's always-visible text;
  - provenance still reachable;
  - the vocabulary test's "every page marks engine values" adjusted to accept the new label.
- **Tests:** vocabulary tests; capability inventory (renames recorded); e2e.

### Stage 7: validation

- **Scope:**
  - full regression from a clean build;
  - a three-question review per visualisation, written up;
  - screenshots at 1440, 1024, 768, 390 and 320 px, in both themes;
  - an ADR (ADR-109).
- **Acceptance:** all suites pass; the report lists any accepted deviations.

---

## F. Risks and regression considerations

- **Shared components:**
  - `DecisionBoundary` (5 users), `ExperimentLayout`, `ExplorationChallenges`, `KnowledgeCheck`, `ValueSlider`, `EngineBadge` (27 files) and `format.ts` (everywhere);
  - every change must be opt-in or proven identical for other users;
  - the e2e and unit suites of Levels 1–4 are the guard.
- **Experiment 01's neuron diagram:** extracting `useExplainable` must leave its behaviour and its e2e (hover, click, keyboard, touch) unchanged.
- **Experiment 02 depends on Experiment 03's shared pieces:** `perceptronRows` is used by Part 3, and `digitsFor` and `plus` are used by Exp01 and Exp02. Moving them needs re-exports.
- **Capability inventory:** moved or renamed controls must be recorded in `reports/capability-removed.json` with the ADR. Data-control names should stay stable (`p1:w0…`, `p4:b0…`) so tests and the inventory keep working.
- **Vocabulary tests:** Level 1's term order still applies. No new technical terms except "affine" (already introduced at Exp03).
- **Performance:** Part 4 runs 1 network probe, 8 single-input probes and 2 grid probes per change. All are cached and cheap today; animation must not trigger new probes per frame (interpolate between two computed states).
- **Determinism and provenance:** all displayed values must keep coming from probes. Animations and overlays may interpolate only *between* engine results, and say so.

---

## Completion of Stage 1

| Criterion | Status |
|---|---|
| Implementation inspected | done (A) |
| Files and dependencies identified | done (A.1–A.4) |
| Numerical inconsistency investigated | done (D.1: reproduced; rounding at the threshold, not the engine) |
| Sliders and visualisations audited | done (B.3–B.5) |
| Learner-facing language reviewed | done (B.6) |
| Reusable patterns from Experiment 01 identified | done (C.2) |
| Prioritised plan | done (E) |
| Existing and missing tests documented | done (A.5) |

**Waiting for approval before Stage 2.**
