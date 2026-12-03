# Learning · Stage 3 — gradient trace and learning-rate experiment (ADR-135)

Screenshots (1440×900): `reports/learning-stage3-v3/light/` and `reports/learning-stage3-v3/dark/`.

| Files | What they show |
|---|---|
| g1–g3 | The gradient trace: a weight on House 1; House 2 with a factor selected; the bias. |
| r1–r4 | The learning-rate experiment: before training; while training; the small rate; the large rate with the earlier runs faded. |

## 0. Which implementations were changed, and how they were identified

Targets were identified by title and by inspecting their code and UI, not by passage number.

| Title | Implementation | Changed? |
|---|---|---|
| How does gradient descent update parameters? (current) | `S2Update`, `s3-params.tsx`: the only one whose explanation panel is titled "∂L/∂θ: how the loss changes with this parameter" (its `s2Notes`) | **Yes** |
| How does gradient descent update parameters? (previous version, backup) | `S2UpdatePrev`, `s3-prev.tsx`: the shared panel's default title "The gradient, from backpropagation", house selector, before/after table | No (no diff) |
| How does learning rate affect parameter updates? | `S3Rates`, `s3-lr.tsx`, plus `LossChart` in `s3-ui.tsx`, used only by `S3Rates` | **Yes** |
| Exploring the learning-rate landscape | `S4Landscape`, `s3-lr.tsx` | No (see the note below) |

**A conflict in the request.** The first specification in the message asked for the landscape passage to be redesigned too. The later "Strict scope restrictions" say "Passage 4 — do not modify under any circumstances". The targeting rule names only the two titles above. I followed the stricter, later instruction, and the landscape is unchanged. If you do want it redesigned, that is a separate change.

**Not changed (verified with `git diff`):**
- `s3-prev.tsx` (the backup);
- `s3-cycle.tsx` (passage 6 "Inside a complete learning iteration", formerly 5);
- `s3-landscape.ts`, and the landscape code in `s3-lr.tsx`;
- Stages 1–2 and the Training Lab;
- the engine: `train.ts` and `gradients.ts`;
- `s3viz.tsx`;
- the shared Stage 2 modules: `chain.ts`, `derive.tsx`, `equation.tsx`;
- `UpdateEquation` / `UpdateExplain`.

## 1. "How does gradient descent update parameters?" — where the gradient comes from

**Structure.**
- Nothing on the passage was redesigned. When the learner selects ∂L/∂θ in the update equation, one block appears under the explanation panel: "Where the three numbers come from".
1. **Three house buttons**, each labelled with that house's contribution ∂Lᵢ/∂θ: for w A→H1, 132.549, 186.316 and −62.043.
2. **For the chosen house:**
   - a one-sentence orientation;
   - the chain rule over every path from the parameter to that house's loss Lᵢ = (ŷᵢ − yᵢ)². For A→H1 there are two paths, through G1 and through G2, each with six local derivatives and the engine's forward values substituted.
3. **Every factor is selectable.** The derivation panel shows, for the selected factor:
   - the operation it comes from;
   - the differentiation;
   - the substitution with that house's forward values;
   - its result, and its contribution to the path.

   Selecting the whole result shows both paths multiplied out and added, beside the engine's back-propagated value.
4. **"The three houses averaged":** L = ⅓(L₁ + L₂ + L₃), so ∂L/∂θ = ⅓(…) = the gradient in the update, with the chosen house's term boxed.
5. **The network below:**
   - shows the chosen house's forward values (inputs, activations, prediction);
   - highlights what the selected factor refers to, or every path when the whole result is selected.

**Why each element exists.**
- **House buttons:** the three numbers are per-house quantities; choosing one is how you trace one.
- **Chain rule:** shows how a number is produced from network values.
- **Derivation panel:** shows where each factor comes from.
- **Mean:** connects the three contributions to the single gradient in the update.
- **Network highlighting:** shows which neurons and connections are involved.

**Reuse.** The chain rule, the interactive equation and the derivation panel are Stage 2's backpropagation components, used unchanged. For a bias, `paramChain` builds the same paths with the last factor ∂z/∂b = 1 instead of ∂z/∂w.

**Correctness.** Unit tests check, for all 15 parameters on all three houses, that the chain's total equals the engine's back-propagated gradient (to 1e-9). They also check that the three-house mean equals `Trainer.step()`'s gradient. The browser test compares each house's value, the derivation's result, the engine line and the first factor 2(ŷ − y) with an independent computation.

## 2. "How does learning rate affect parameter updates?" — a guided experiment

**Removed:**
- the statistics panel (η, initial loss, loss after 200, rises, first update size);
- the three-point list;
- the separate reading card;
- the always-on three-curve dashboard.

**Structure.**
1. **One lede sentence.** The same network, same start and same houses, at one learning rate at a time.
2. **The causal chain, in one line:** Learning rate η → size of each update → weights and biases change → predictions change → loss is recalculated. One sentence follows it: the gradient sets direction, η scales the distance, and the graph is loss against iteration, not against η.
3. **Controls.**
   - Three scenario buttons, "1 · Small η = 0.00001", "2 · Suitable η = 0.0002" and "3 · Large η = 0.0004". They select which experiment to look at.
   - One **Train 200 iterations** button. It runs the engine's own `Trainer` live from the same starting parameters, two iterations per frame (all at once under reduced motion). The curve is drawn as it trains, and a status line shows the iteration and current L.
4. **One chart** with fixed axes, so the curve grows without the axes moving. Runs already trained stay on it, faded, for comparison.
5. **One reading under the chart**, after a run. It is computed from that run, never from its label: the update size this η produced (the first ‖Δθ‖, and how many times larger than at the smallest η), and what the recalculated loss did.
   - **Small:** "Each update moved the parameters only a little (‖Δθ‖ = 0.0028), so each recalculated loss was only slightly lower. The loss fell at every iteration, but after 200 it is still 4.847; at η = 0.0002 it was that low after 10 iterations."
   - **Suitable:** about 20× larger updates, still in the gradient's direction; 11.174 → 1.927, without a single rise.
   - **Large:** about 40× larger updates, too far. The loss climbed to 408.3 by iteration 4, then rose and fell on alternating iterations. After 200 it is 20.632, above its start.

**Why each element exists.**
- **Causal chain:** the passage's core concept; it tells learners what the graph does and does not show.
- **Scenario buttons:** the experiment is a comparison.
- **Train:** learners see the losses produced one update at a time.
- **Faded earlier runs:** comparison without a second chart.
- **Reading:** connects η to update size, and update size to the curve's shape.

**No network or tables.** As specified, the passage has no network, parameter table or per-iteration table.

**Engine evidence for the rates.** I swept 14 rates (0.000005 to 0.001) for 200 iterations from the same start:

| η | Loss after 10 / 50 / 200 | What it does |
|---|---|---|
| 0.00001 | 6.812 / 5.378 / 4.847 | falls at every iteration, slowly; first ‖Δθ‖ 0.0028 |
| 0.0002 | 4.844 / 3.577 / 1.927 | falls at every iteration, fastest of the steady rates (0.00025 already rises on 75 iterations); first ‖Δθ‖ 0.0557 |
| 0.0004 | 21.158 / 23.724 / 20.632 | rises on 103 iterations; peak 408.26 at iteration 4; direction changes on 191 of 199 iterations (alternating); ends above its start; first ‖Δθ‖ 0.1115 |

No rate in the sweep diverges, so divergence is never claimed. The labels and readings are computed:
- "slow" applies only if another steady run got lower;
- "alternating" applies only if the loss changes direction on at least 75 % of iterations.

Unit tests check both.

## 3. Components

| | Components |
|---|---|
| **Reused unchanged** | `weightChain`, `InteractiveEquation`, `DerivationPanel`, `selectionMarks`, `chainMarks` (Stage 2); `Trainer`; `houseGrad`, `evaluate`, `trainRun`, `behaviour`, `updateSizes`, `reachedAt`, `P3_RATES` (`s3-runs.ts`); `LiveNet`, `Tex` |
| **Added** | `s3-gradtrace.tsx` (`GradTrace`, `paramChain`), used only by `S2Update`; CSS `.s3-gtrace*`, `.s3-p3*` |
| **Modified** | `S2Update`: shows `GradTrace` when ∂L/∂θ is selected; the network then shows the chosen house's values and highlights; one clause added to the ∂L/∂θ note. `S3Rates`: rewritten as above. `p3Runs`/`p3Reading`: new reading text and an alternation count. `LossChart`: optional fixed axes (`iters`, `range`, `start`), defaults unchanged, used only by `S3Rates` |
| **Removed** | The rate passage's statistics panel (`s33-facts`), points list (`s33-points`) and message line (`s33-message`) |

## 4. Tests executed and results
All of these were actually run, on the final code.

**Full regression**

| Check | Result |
|---|---|
| ESLint | 0 problems |
| Typecheck | 0 errors |
| Prettier | clean |
| Production build | OK |
| Vitest | 1258 / 1258 passed (94 files) |
| Chromium e2e | 199 passed, 0 failed, 7 skipped (206) |

The Level 1 touch test that failed under load in the previous run passed this time.

**Stage 3 unit tests** (`learning-stage3-claims` + `learning-stage3-train`): 37 / 37. New since the last report:
- every parameter's chain rule on every house equals the engine's gradient;
- the three-house mean equals the update's gradient;
- a bias chain ends in ∂z/∂b = 1;
- the large run's loss really alternates, and the readings say "alternating" only for it.

**Stage 3 e2e:** 14 / 14.
- **Passage 2:**
  - house contributions, derivation results, engine values and the first factor 2(ŷ − y) for all three houses, for the weight and the bias;
  - the mean.
- **The learning-rate passage:**
  - no network, statistics panel or second chart; the causal chain is shown; nothing is drawn before training;
  - each scenario trained live: 201 points drawn, the reading's kind, update size and losses against an independent `Trainer` run, no "diverge";
  - earlier runs kept and faded; "alternating" for the large run.
- **Also covered:**
  - the backup passage, the landscape and the complete iteration (unchanged tests, passing);
  - axe (WCAG 2.1 AA) in light and dark after interaction;
  - no overflow at 1920 / 1440 / 1366 / 1280 / 1024 px.

**Screenshots:** light and dark, no console or page errors.

## 5. Remaining limitations
- **Size of the trace.** It is complete but tall: two six-factor paths, the derivation panel and the mean. It appears only while ∂L/∂θ is selected.
- **House selection.** The trace's house buttons reintroduce a house choice on that passage. It is confined to the gradient explanation and controls only the trace and the network's displayed values; the predictions still show all three houses.
- **The first iteration only.** The trace uses the starting network, the same one the update uses. After "Apply the update" it is not shown, because the explanation moves to the new value.
- **Live training.** The run is the real engine loop, but it is fast: about 1.7 s for 200 iterations at 60 fps. The learner sees the curve form, not each iteration individually.
- **Shared y-axis.** The y-axis covers all three runs from the start, so the small and suitable curves sit low on it, because the large run reaches 408.
- **The landscape passage** was deliberately not modified (see section 0).
- **Testing scope.** Desktop only (1024 px and wider). Checked visually in both themes and by automated tests, not with learners.
