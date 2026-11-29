# Level 1 · Experiment 03 — Stage 2 Implementation Report

**Mathematical correctness and shared formatting (M1–M4 only)**
Commit: `a1b5712` (implementation), plus this report. Decision record: ADR-109 in `docs/DECISIONS.md`.
Stage 3 has not been started and waits for approval.

## 1. Files changed

| File | Change |
|---|---|
| `src/learn/format.ts` | Shared formatting: `digitsFor` and `plus` moved here unchanged; new `precisionFor`, `fixed`, `plusFixed`, `thresholdWords`. |
| `src/learn/level1/exp01/calc.tsx` | Re-exports `digitsFor`/`plus` from `format.ts`. Exp01 and Exp02 imports are unchanged. |
| `src/learn/level1/Experiment03.tsx` | M1 (digit-aware calculation, output panel and feedback), M2 (`hiddenStory`), M3 (`hiddenFrame`), M4 (best score in `useEffect`). |
| `tests/unit/level1-exp03-stage2.test.ts` | New: hand-written cases plus generated sweeps over many bias settings. |
| `tests/e2e/level1-exp03.spec.ts` | Two expectations updated for the new wording; one new Stage 2 test. |
| `docs/DECISIONS.md` | ADR-109. |

The neural-network computation was not modified. No reproducible engine defect was found, and every value shown still comes from the engine probe. No dependencies were added and there was no layout redesign. `DecisionBoundary` and the other shared components were not changed. Only the frame Exp03 passes to them changed.

## 2. Defects resolved

| ID | Defect (from the Stage 1 audit) | Resolution |
|---|---|---|
| M1 | With hidden bias 1 = 0.499, the panel showed "0.50" and "z = −1.0e-3". The written sum didn't add up, and 4/4 looked impossible next to the 2/4 the engine gives at exactly 0.50. | Each row's calculation finds the fewest decimals (2–6) that show every operand exactly, so the sum is reproducible from what is printed. Scientific notation is never used. A plain-language threshold sentence says which side of 0 z is on and gives the output, which always matches the engine's step rule. |
| M2 | The hidden-space caption said the same thing regardless of the biases, and could name points that did not move. | `hiddenStory(setting)` compares the ReLU hidden values with the linear ones. It names exactly the points that moved (from → to), the points that share a spot, and whether a line can now separate the classes. |
| M3 | Some hidden-bias settings pushed points outside the fixed hidden-space plot. | `hiddenFrame(points)` starts from the default view (−0.6 … 2.4) and grows only when needed, in whole-unit steps, with a 0.4 margin. The frame stays square, so proportions stay readable. It never zooms in past the default, and it doesn't re-zoom on small slider moves. The defaults look exactly as before. |
| M4 | Part 3's best score was updated during render. | Moved to `useEffect(() => setBest(b => Math.max(b, correct)), [correct])`. |

## 3. Formatting approach and examples

- **`precisionFor(values, min = 2, max = 6)`** returns the fewest decimals d (from 2 to 6) at which every value is shown exactly (within 1e-6), plus an `exact` flag. When no d up to 6 is exact, the result line uses "≈" instead of "=".
- **`fixed(v, d)`** uses fixed-point notation, a real minus sign "−", and never prints "−0" or e-notation.
- **`plusFixed(v, d)`** writes "+ 0.499" for a positive term and "+ (−0.500)" for a negative one.
- **`thresholdWords(z, d)`** returns the side of the threshold, the output and the sentence. Step outputs 1 when z ≥ 0.

Examples:

| Setting | Shown |
|---|---|
| Defaults (biases 0 / −1) | `z = (x₁ × 1) + (x₂ × 1) + (−1.00)` … two decimals, as before. Point (0, 0) gives "z = −0.50 is below 0, so the output is 0". |
| Hidden bias 1 = 0.499, point (0, 0) | `hidden 1: z = (x₁ × 1) + (x₂ × 1) + 0.499 = 0.000 + 0.000 + 0.499 = 0.499`<br>`z = (0.499 × 1) + (0.000 × −2) + (−0.500) = 0.499 + 0.000 + (−0.500) = −0.001`<br>"z = −0.001 is slightly below 0 (by 0.001), so the output is 0". The score is 4 of 4, which agrees with the engine. |
| Hidden bias 1 = 0.5, point (0, 0) | "z is exactly 0, which counts as reaching the threshold, so the output is 1". The score is 2 of 4, which agrees with the engine. |
| Floating-point residue below the display precision | "z is a tiny amount below 0 (less than 0.000001 away, from rounding in the computer’s arithmetic), so the output is 0". |

The output panel shows `output-z` at the same precision. When |z| < 0.01 it adds a threshold note under the value.

## 4. Tests added or modified

**Unit: `tests/unit/level1-exp03-stage2.test.ts` (new)**
- **Shared formatting:**
  - `digitsFor`/`plus` are the same functions through both import paths and behave as before;
  - `precisionFor` cases;
  - `fixed` never contains "e";
  - `thresholdWords` for exact 0, just below, just above, below display precision, and far from 0, both positive and negative.
- **M1:**
  - the exact 0.499 lines and decision;
  - the 0.5 exact-zero case;
  - a sweep of 60 settings (both activations, varied biases). In every row the printed operands add up to the printed result, there is no e-notation, and the decision text's output equals the engine's output.
- **M2:**
  - at the default biases it names "(0, 0) moves from (0, −1) to (0, 0)", says (0, 1) and (1, 0) share a spot, and never says that (1, 1) moves;
  - across 30 ReLU settings, exactly the moved points are named.
- **M3:**
  - the default view is unchanged;
  - across 48 settings every point is inside with the margin, and the frame is square and never smaller than the default;
  - a stability test: the frame stays put within a step and grows by exactly one unit per step.

**E2E: `tests/e2e/level1-exp03.spec.ts`**
- Updated the expectations to "+ (−0.50)" and "… so the output is 0".
- New test: "Stage 2: near the threshold…". Typing 0.499 gives 4/4, output-z "−0.001", the threshold note, and the calculation substring "= 0.499 + 0.000 + (−0.500) = −0.001". The page contains no "e-", and the hidden story names "(0, 0) from (0.499, −1) to (0.499, 0)". At hidden bias 2, every point's marker is inside the hidden-space SVG.

## 5. Results

| Check | Result |
|---|---|
| Lint, Prettier, typecheck | Pass |
| Unit tests | 1007 / 1007 pass (75 files) |
| Gradient checks | 54 / 54 pass |
| Determinism | 18 / 18 pass |
| Production build | OK |
| E2E, full suite (chromium) | 195 / 196 on the first full run. See below. |
| E2E, Exp01 + Exp02 + Exp03 specs rerun | 17 / 17 pass |

**The one full-suite failure was a timing flake, not a Stage 2 defect.** `level1-exp01.spec.ts:47` ("the parts of the neuron explain themselves on hover, click, keyboard and touch") failed once under full-suite load, after 5.6 s instead of its usual ~0.7 s. It passed 3/3 times when run alone with `--repeat-each=3`, and again inside the full Exp01–03 run.

The only Stage 2 change Exp01 sees is the `digitsFor`/`plus` re-export. A unit test checks that those are the same functions, with the same output, as before. No code was changed to make the test pass.

## 6. Regression

- **Exp01/Exp02:** their formatting is byte-identical, since they use the same functions through the re-export, and their unit and E2E tests pass.
- **Exp03:** the engine math is unchanged. Defaults render as before: two decimals, the same hidden-space view, and the same scores (2/4 linear, 4/4 ReLU at the defaults).
- **Levels 1–4:** unit and E2E suites pass, apart from the flake above, which passes when rerun. The layout and a11y specs pass.

## 7. Remaining limitations

- Precision is capped at 6 decimals. A value that needs more is shown with "≈" on the result line rather than "=". In those rare cases the operands are then not literally reproducible from the page, though the decision text is still correct.
- The hidden-space frame grows in whole-unit steps. Very large biases make a correspondingly larger plot with smaller-looking points. Readability holds across the slider ranges tested (48 settings), but no upper zoom cap or edge arrows were added.
- `hiddenStory` describes the moves in words only. The plot does not animate a point from its old position to its new one.
- The other Stage 1 audit items (interaction, wording, pedagogy) are deliberately untouched, waiting for Stage 3 approval.
