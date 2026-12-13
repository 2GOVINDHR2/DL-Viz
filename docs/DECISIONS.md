# Architecture Decision Records

Append-only. Each entry: context / options / decision / consequence.

## ADR-001 — 2026-10-12 — Working branch name
- **Context:** The build plan asks for branch `dl-vizlab-v2`. The execution environment restricts pushes to the designated branch `claude/new-session-bnlb4r`.
- **Options:** (a) push to `dl-vizlab-v2` anyway; (b) work on the designated branch.
- **Decision:** (b). `main` is left untouched, which is the substantive requirement.
- **Consequence:** All references to `dl-vizlab-v2` in the plan map to `claude/new-session-bnlb4r`. A human may rename the branch at any time.

## ADR-002 — 2026-10-12 — Inherited source is absent; full rewrite
- **Context:** The repository contains configuration and prose only (see `docs/AUDIT.md`).
- **Options:** (a) reconstruct the legacy design from its documentation; (b) build to the B3 architecture directly.
- **Decision:** (b). Legacy docs archived under `docs/legacy/`; their defect list becomes regression requirements.
- **Consequence:** No salvageable UI; the P4 vertical slice is built from scratch.

## ADR-003 — 2026-10-12 — ESLint replaces oxlint
- **Context:** B3 requires a lint rule banning `Math.random` in `src/core/**`.
- **Decision:** ESLint flat config with `no-restricted-properties` (Math.random) and `no-restricted-globals` (crypto) scoped to `src/core/**`, plus `no-explicit-any` there.
- **Consequence:** One linter; CI runs `eslint --max-warnings=0`.

## ADR-004 — 2026-10-12 — Numeric precision
- **Context:** The engine must be provably correct; TF.js (the parity oracle) computes in float32.
- **Options:** float32 to match TF.js bit-for-bit-ish; float64 for gradcheck precision.
- **Decision:** `Float64Array` throughout the engine. Finite-difference gradchecks then reach ~1e-9 relative error, making real bugs unambiguous. Parity against TF.js uses a documented tolerance that accounts for float32 accumulation.
- **Consequence:** Parity tolerances are relative (see `docs/VALIDATION-REPORT.md`); determinism is exact.

## ADR-005 — 2026-10-12 — Per-sample execution with gradient accumulation
- **Context:** The NPM must expose `sample` as a granularity level, yet mini-batch training is standard.
- **Options:** (a) batched tensor ops, with "sample" as a view-only slice; (b) a forward/loss/backward pass per sample, with gradients averaged at batch end.
- **Decision:** (b). Each sample is a real unit of execution; `GRAD_ACCUMULATE` (an added instruction, see ADR-010) averages the per-sample gradients.
- **Consequence:** Mathematically identical to batched training, which is proven twice: directly (`tests/unit/session.test.ts`) and against TF.js batched training (`tests/parity`). Costs B small ops instead of one large op, which is irrelevant at teaching scale.

## ADR-006 — 2026-10-12 — Loss reductions follow Keras/TF.js
- **Decision:** MSE and BCE are averaged over every element; categorical cross-entropy is summed over classes and averaged over rows. Batch loss is the mean of per-sample losses.
- **Consequence:** Legacy defect D1 (mean loss with an un-scaled gradient) cannot recur, because the reduction and its gradient live in one registered rule that is gradchecked on multi-output tensors.

## ADR-007 — 2026-10-12 — Activation/loss pairing is validated
- **Decision:** `cce` requires a softmax output and is computed fused on the logits; the displayed softmax is recorded off the gradient path. `bce` requires a sigmoid output and uses probability form with ε = 1e-7 clipping (as Keras/TF.js). Mis-pairings throw at session construction.
- **Consequence:** The softmax Jacobian is applied exactly once; a test asserts ∂L/∂z = (p − y)/N.

## ADR-008 — 2026-10-12 — Initialiser defaults
- **Decision:** He-uniform for ReLU layers, Glorot-uniform otherwise, zeros for biases; Keras fan conventions. He-normal is plain (not truncated) normal.

## ADR-009 — 2026-10-12 — TF.js parity tolerance
- **Context:** Our engine is float64 with per-sample accumulation; TF.js is float32 batched.
- **Decision:** Agreement criterion |ours − tf| ≤ 1e-4 + 1e-3·|tf| on every batch loss and every parameter after every step, for ≥ 100 steps. Observed maxima are ~1e-7 absolute, three orders of magnitude inside the bound.
- **Consequence:** A wrong gradient anywhere moves parameters by O(η·|g|) per step and fails immediately.

## ADR-010 — 2026-10-12 — Two instruction kinds added to the brief's list
- **Context:** The brief's instruction list has no kind for the gradient through a flatten, nor for averaging per-sample gradients over a batch.
- **Options:** (a) fold them silently into neighbouring instructions; (b) add `GRAD_FLATTEN` and `GRAD_ACCUMULATE`.
- **Decision:** (b). Folding would leave values in the trace that no instruction produces, breaking dataflow completeness, which the independent verifier relies on.
- **Consequence:** 30 built-in kinds. Every one is emitted, schema-validated and explained.

## ADR-011 — 2026-10-12 — Memory bounding by batch-level checkpoints and LRU recomputation
- **Context:** Full traces of CNN runs reach hundreds of MiB.
- **Options:** (a) store everything; (b) store epoch checkpoints only; (c) batch-level checkpoints + LRU cache of materialised segments.
- **Decision:** (c). Batch checkpoints are nearly free (immutable tensors are shared by reference) and bound recomputation to one batch.
- **Consequence:** Measured: 1–6 % of full-trace memory resident at 1–5 % budgets, ~1–2.5 ms per random jump, microseconds per sequential back-step (NPM-SPEC §9).

## ADR-012 — 2026-10-12 — Explanations are generated, deterministic and offline
- **Context:** B3 forbids network calls; P5 asks for this to be stated as a decision.
- **Decision:** Explanations are pure functions of an instruction and the values it references (registration point 3). No LLM, no templates per experiment.
- **Consequence:** Every explanation is faithful by construction: the substituted formula ends with the instruction's own result, which a test checks. The cost is less conversational prose; the gain is that a learner can never be told something the computation did not do.

## ADR-013 — 2026-10-12 — Extension layers via `{ type: 'extension', kind }`
- **Context:** Adding an operation that is a new layer needs a way to appear in a model configuration without editing the built-in layer union.
- **Decision:** A layer registry (`registerLayer`) consulted for `type: 'extension'` configs, counted as part of registration point 2 in NPM-SPEC §7.
- **Consequence:** The LayerNorm tutorial adds a working layer without touching any existing file.

## ADR-014 — 2026-10-12 — Analysis pipeline in Python
- **Context:** The brief allows R and/or Python. R is not available in the build environment, so an R pipeline could not be validated here.
- **Decision:** Python (scipy, statsmodels, matplotlib) with pinned versions in `analysis/requirements.txt`; CI runs the hand-worked unit tests and the n = 30/60/120 validation.
- **Consequence:** One validated pipeline. An R port is listed in FUTURE-WORK for reviewers who prefer R.

## ADR-015 — 2026-10-12 — Export file set
- **Context:** P8 lists five CSVs; raw telemetry events and open-ended feedback also need exporting.
- **Decision:** `telemetry.csv` holds the per-participant summary (analysis-ready); raw events go to `telemetry_events.csv`; open-ended answers to `feedback.csv`. A `SIMULATED` marker file in an export directory forces watermarking and is never written by Study Mode.
- **Consequence:** The five named files are exactly as specified and tidy; nothing is lost. Defined in `docs/DATA-DICTIONARY.md`.

## ADR-016 — 2026-10-12 — Primary-test selection rule
- **Decision:** ANCOVA is primary only if residual normality (Shapiro–Wilk), homogeneity of residual variance (Levene) and homogeneity of regression slopes all have p ≥ .05; otherwise Kruskal–Wallis on gain scores with Dunn/Holm is primary. Both are always reported, labelled primary/sensitivity. The rule is fixed in code before data exist.
- **Consequence:** No analyst discretion after seeing outcomes. Shapiro–Wilk is very sensitive at large n; this conservatism is accepted and noted in LIMITATIONS.

## ADR-017 — 2026-10-13 — View B shows only what has happened up to the cursor
- **Context:** The whole run is generated before navigation starts, so View B could show the final loss curve from the outset.
- **Decision:** View B draws epochs whose `EPOCH_END` is at or before the cursor, and the decision boundary from the most recent `EVAL_END` at or before it. The x-axis is fixed to the full run so charts grow rather than rescale.
- **Consequence:** View B stays consistent with Views A and C (all three show the state at the cursor), and stepping back visibly "un-trains" the network.

## ADR-018 — 2026-10-13 — Gradient magnitude per layer as a heatmap
- **Context:** The gradient-magnitude-over-epochs view must scale to deep stacks (the vanishing-gradient experiment), and one line per layer exceeds a safe categorical palette beyond 3–4 series.
- **Decision:** Layers × epochs heatmap, single-hue sequential scale on log₁₀ of the mean weight-gradient norm, values in per-cell tooltips and in a table view. Loss and accuracy are separate charts, never one chart with two y-axes.
- **Consequence:** Any depth fits; vanishing gradients read as a pale top row under a dark bottom row.

## ADR-019 — 2026-10-13 — Architectural edits are limited to dense hidden layers, learning rate and epochs
- **Decision:** The Structure View edits hidden-layer count, width and activation, the learning rate and the epoch count. The output layer and loss are fixed so the activation/loss pairing (ADR-007) cannot be broken from the UI. Applying an edit regenerates the trace and resets the cursor.
- **Consequence:** Edits are always valid configurations; CNN architecture editing is deferred (FUTURE-WORK).

## ADR-020 — 2026-10-13 — Completion and prerequisites
- **Context:** P6 requires enforced prerequisite ordering, which needs a definition of "completed".
- **Decision:** An experiment is completed when every self-check question has been answered correctly; its successors unlock then. Progress (completion, walkthrough position, answers) is kept in `localStorage`, guarded so the app works without storage. There is no instructor bypass in the UI; Study Mode (P8) controls access separately.
- **Consequence:** Order is enforced without a server. Clearing site data resets progress.

## ADR-021 — 2026-10-13 — Experiment panels draw formula curves from their definitions
- **Context:** Some experiments need visuals the trace does not hold: the shape of an activation or loss function, and the loss surface of a two-parameter model.
- **Decision:** Panels draw these from their mathematical definitions (and, for the surface, from the dataset recorded in the trace header, in closed form). Everything about the run — the current z, ŷ, y, the parameter path — comes from the trace. The learning-rate comparison trains four real runs in the worker.
- **Consequence:** No fabricated values; the panels label which parts are formula curves.

## ADR-022 — 2026-10-13 — Learning-rate verdicts are relative and use the weight path
- **Context:** A fixed threshold on loss reduction mislabelled a too-small rate as good, and on a convex problem the evaluation loss can fall monotonically even while the parameters overshoot.
- **Decision:** `lrVerdict` labels a run divergent if its loss grows or becomes non-finite; too large if more than 30 % of consecutive weight changes flip sign; too small if its final loss is at least 10× the best run's; good otherwise. Tested on D2's four rates.

## ADR-023 — 2026-10-13 — CNNs get their own View A; kernels also appear in View C
- **Context:** A node-and-edge diagram of a 28×28 → 4×26×26 convolution has 676 output units per channel and shared weights, so drawing edges hides exactly what convolution is about (one small kernel slid everywhere).
- **Decision:** When the model contains a `conv2d` layer, View A is a dedicated convolution view (`src/views/execution/ConvView.tsx`): input image with the receptive field, every kernel as a value grid, the sliding-window dot product recomputed from the trace's input and kernel and shown beside the trace's own `u`, per-channel feature maps (furthest computed stage in the forward pass, ∂ℓ/∂z in the backward pass), pooled maps and class probabilities. View C shows kernel thumbnails on conv layer cards. Dense-only models keep the node-and-edge view.
- **Consequence:** Weight sharing is visible directly. The dense layer after flattening is summarised by the probabilities rather than drawn edge by edge (432 × 3 edges).

## ADR-024 — 2026-10-13 — Bundled data assets are code-split and registered in the worker
- **Decision:** Large datasets are TypeScript modules imported dynamically by the worker only when a `DatasetSpec` of kind `asset` names them, then registered with `registerAsset`. The core engine knows only the registry, not the files.
- **Consequence:** The reduced MNIST (1.9 MB) costs nothing for learners who never open the CNN experiment; the app stays fully offline. `src/core` remains free of I/O.

## ADR-025 — 2026-10-13 — Held-out test split, recorded in EVAL_END
- **Context:** Accuracy on training images says nothing about generalisation; MNIST ships with an official test split.
- **Decision:** `Dataset.test` is optional. When present, `EVAL_END` additionally records `testLoss`, `testAccuracy` and `meta.testN`; View B plots the test series beside the training series and lists both in its table. The 2-D synthetic datasets have no test split yet (O13, FUTURE-WORK).
- **Consequence:** No new instruction kind; existing traces remain valid (the fields are optional in the schema).

## ADR-026 — 2026-10-13 — Study Mode is a separate entry in the same build, local-first, exported as one ZIP
- **Context:** The study must run on lab machines with no server, never record identifying data, and leave the researcher one action to collect the data.
- **Decision:** Study Mode lives at `#study` in the same static build, loaded as its own chunk. All records are kept in `localStorage` on the study machine (saved on every stage change and at most 0.5 s after an interaction) and leave it only through the researcher's **Export** button, which writes one ZIP (a dependency-free stored ZIP writer, checked against Python's `zipfile`) of the CSV files in `docs/DATA-DICTIONARY.md`. Participant codes come from `crypto.getRandomValues`; item and option orders from the seeded PRNG with a cryptographic seed. No network request is made by Study Mode.
- **Consequence:** Nothing to install or host; data never leave the machine unless exported. A cleared browser profile loses unexported data, so the researcher screen tells the researcher to export after each session block and warns when storage is blocked.

## ADR-027 — 2026-10-13 — The C1 slides are generated from the tool, not authored separately
- **Context:** The protocol holds content constant across conditions; hand-written slides would drift from the tool's content.
- **Decision:** `scripts/gen-slides.ts` opens every experiment in the built app, performs each walkthrough step's "Show me" action and captures the main view, the explanation and any panel. C1 renders each experiment's own objective, walkthrough text, those screenshots, and the self-check questions with their correct answers. C2's sheet points to the same CNN pages because Playground cannot show convolution.
- **Consequence:** C1 = C3's guided content minus interactivity. Regenerate with `npm run slides` whenever an experiment or view changes. C1 sees self-check answers (C3 learners get the same feedback after answering); this is reported.

## ADR-028 — 2026-10-13 — Telemetry by wrapping store actions; definitions fixed in the data dictionary
- **Decision:** In C3 the tool's store actions are wrapped so each user action records an event (`src/study/instrument.ts`); panel switches are detected from pointer and focus moves between labelled panels. Recording is off everywhere except the C3 intervention stage. Event details hold only enumerated values and numbers. Automatic steps while *Run* plays are not counted as steps.
- **Consequence:** No telemetry code inside the views; the summary features are computed at export from the raw events, which are exported too, so any feature can be recomputed differently later.

## ADR-029 — 2026-10-13 — Withdrawal deletes data but keeps the allocation row
- **Decision:** Withdrawing deletes demographics, responses, durations, questionnaires, telemetry and feedback at once; the participant row keeps `condition`, `assignment`, `stratum` and the flags so the CONSORT diagram can show withdrawals per arm. Declining consent leaves a row with `consented = 0` only.
- **Consequence:** Withdrawals are counted per arm without retaining any of the participant's answers.

## ADR-030 — 2026-10-13 — One set of figure builders for in-app and batch export; PDF through Chromium's printer
- **Context:** P9 requires SVG and PDF from every view, vector with embedded fonts, greyscale and high-contrast modes, captions, a CSV beside every figure, and a batch export of the standard set from any trace. A browser-side PDF library would add a dependency and, without embedding a font file, would fall back to the standard PDF fonts (not embedded).
- **Decision:** `src/export/figures.ts` builds every figure (architecture, forward/backward snapshot, loss curve, gradient magnitude by layer, decision-boundary evolution, convolution feature maps) as a standalone SVG plus the CSV of exactly the numbers it draws, from a trace source alone. Snapshots reuse the app's own Neural Execution View, rendered with `react-dom/server`. In the app the builders run inside the worker next to the full trace (`op: 'figures'`, loaded on first use); SVG and CSV download directly and **PDF goes through the browser's print-to-PDF** of a figure-only page sized to the figure, which keeps it vector and embeds the fonts. `scripts/export-figures.ts` (`npm run figures:batch`) produces the same set from any trace file or experiment, with PDFs printed by headless Chromium. Print modes are parameters of the builders, not a filter: greyscale and high contrast contain no hue (tested); sign is carried by dash patterns on edges and a diagonal stroke on negative cells.
- **Deviation:** in-app PDF needs one click in the print dialog rather than a direct download; the batch tool writes PDFs directly.
- **Consequence:** One code path; every figure is traceable to its CSV; no new runtime dependency.

## ADR-031 — 2026-10-13 — The Neural Execution View grows with the network and scrolls
- **Context:** Exporting D1's eight-layer network showed that View A placed ten columns in a fixed 760-unit drawing, so headings, bias labels and neurons overlapped (in the app too).
- **Decision:** The drawing is at least 150 units per column and 74 per neuron row; beyond the default size the SVG keeps a minimum on-screen width and the panel scrolls horizontally. With more than four columns, the activation name moves to a second heading line.
- **Consequence:** Deep networks stay legible at 1280×720; small networks are unchanged.

## ADR-032 — 2026-10-19 — Concept inventory: two items retired, one added, clusters as the reporting unit (Fix Round 1, A3/A4)
- **Context:** Every item was checked against what each condition teaches (`docs/INVENTORY-COVERAGE.md`).
  - CI18 (overfitting) is taught only by C2's Playground loss task.
  - TR05 (symmetric initialisation) is taught in no condition.
  - TR04 (batch size) is taught by C3's mini-batch explanations only.
  - Eleven concepts over 20 items left four concepts with a single item, so per-concept gains would be noise.
- **Decision:**
  - **CI18 is retired rather than taught.** Teaching it would need a new generalisation experiment (synthetic held-out splits) *and* two more overfitting items to form a reportable cluster, lengthening the tests beyond the protocol's 20 items. The brief also bars new features in this round.
  - **TR05 is retired.** Retired items keep their IDs, carry `"retired": true` with a reason, and are neither administered nor scored. The pipeline drops responses to them from any older export.
  - **TR04 is kept** and its content added cheaply: one sentence in the gradient-descent walkthrough (so C1 and C3 receive it) and one batch-size step in C2's Playground task.
  - **CI21 is added** (weight sharing; computational, with a `check` field verified in `tests/unit/inventory.test.ts`). It gives the convolutional cluster three items and keeps the pre-test at 20 items.
  - Each item carries a `cluster` (fundamentals 7, optimisation 5, backpropagation 5, convolutional 3). Clusters and Bloom levels are the primary reporting units (Tables 9–10, Figures 5–6). Per-concept results are an exploratory appendix (Table 17) with item counts.
- **Consequence:** 20 core and 4 transfer items. Overfitting and initialisation are not measured; this is stated in LIMITATIONS, and the retired items remain in the file for a future curriculum.

## ADR-033 — 2026-10-19 — How option-shuffle uniformity is tested (Fix Round 1, A2)
- **Context:** All 25 items store the correct option first, so validity depends on the per-participant shuffle. A first test with 2 000 simulated participants and a per-item χ² at the 0.1 % level failed for one item (χ² = 17.2). Three other seed sets gave a mean χ² of 2.4–2.8 (expectation 3), so this was the multiple-testing tail, not bias.
- **Decision:** 20 000 simulated participants. Each item's χ²(3) is tested against 18.11 (Bonferroni over 24 items at family-wise α = .01), and the pooled χ²(72) against 102.82 (α = .01). The seed base was kept, not changed until a test passed. Scoring is also tested through the display-to-canonical mapping that the UI uses: always correct gives 100 %, a fixed distractor gives 0 %, and always clicking the first position gives about 25 %.
- **Consequence:** A biased shuffle, or a mapping bug in the UI's display-to-canonical function, fails CI.

## ADR-034 — 2026-10-19 — Palette re-stepped to ΔE ≥ 15 under protanopia and deuteranopia (Fix Round 1, B7)
- **Context:** Several pairs cleared the earlier ΔE ≥ 8 target only narrowly under simulated deuteranopia:
  - series 2–3: 9.2 (light), 9.4 (dark);
  - forward vs backward mode: 9.3 (dark);
  - backward vs update mode: 10.1 (light) and 10.3 (dark).
- **Method:** grid search over HSL candidates, maximising the worst ΔE (OKLab × 100, Machado et al. 2009) under protanopia and deuteranopia against the colours each must differ from. Constraints:
  - normal-vision ΔE ≥ 20;
  - chart series inside the validator's OKLCH lightness band and chroma floor (light 0.43–0.77, dark 0.48–0.67);
  - UI state colours at text contrast ≥ 4.5:1.

  Every series palette was then re-run through the dataviz validator.
- **Decision:**

  | Token | Light | Dark |
  |---|---|---|
  | Series 2 | #eb6834 → **#863103** (burnt orange) | #d95926 → **#995c00** (amber-brown) |
  | Series 3 | unchanged | #199e70 → **#13ae8a** |
  | Backward mode | #b3005e → **#631d39** (wine) | #ff7ab8 → **#d2656a** (coral) |

  Forward stays blue and update amber in both themes. All 13 meaningful pairs now reach ΔE ≥ 15 under both deficiencies; the worst is 16.1 (`reports/cvd.json`).
- **Trade-offs:**
  - Within the dark lightness band, no single slot change reached 15. Changing slots 2 and 3 together reaches 16.1, at the cost of a darker, less saturated orange on dark backgrounds.
  - Crimson candidates scored highest for light series 3 but were rejected because red is reserved for status/error meaning.
  - The light series-3 green keeps its 2.74:1 graphic contrast (relief by table views and dash patterns, as before).
  - The wine backward colour falls below the validator's chart lightness band. That band applies to chart palettes; mode colours are UI text and border colours, whose binding constraint (≥ 4.5:1) is met.
- **Consequence:** The non-colour cues stay: dashes, labels, icons and border patterns. C1 screenshots and example figures were regenerated with the new palette.

## ADR-035 — 2026-10-19 — CNN peak memory: in-place batch-gradient accumulation (Fix Round 1, C3)
- **Context:** Live memory at the CNN experiment is ~81 MB, but the tab's peak resident set was 537–538 MB (three runs, headless Chromium, `tests/e2e/perf-cnn.spec.ts`), above the ~500 MB budget. The brief proposed reusing scratch buffers in the convolution kernels' im2col/scatter paths. Inspection showed:
  - **The convolution kernels have no scratch buffers.** They are direct loops, and every allocation in them is an output tensor that the trace records and must keep immutable. Trace content alone is 729 MB over the run, the churn floor.
  - **The only per-example allocation outside the trace is batch-gradient accumulation.** `add(prev, g)` allocated a new parameter-sized tensor per example per parameter: about 75 MB over the run, roughly 10 % of the churn.
- **Decision:** Accumulate each parameter's batch sum in place in a private buffer. The first example's gradient (a trace tensor) is copied, never mutated, and additions keep their order. Every trace hash, determinism record and parity record is byte-for-byte unchanged, and gradcheck, parity and determinism suites pass.
- **Measured:**

  | | Peak tab RSS (three runs) | Generation |
  |---|---|---|
  | Before | 537–538 MB | 6.0–6.5 s |
  | After | 519–532 MB | ~6.0 s |

  Live memory is unchanged (81 MB).
- **Consequence:** A small, real reduction is kept. The peak is still about 5 % above the budget, because the remaining churn is the trace content itself. Reaching the budget needs a different route (e.g. float32 storage for cached trace tensors, or a smaller cache budget during generation). Both trade against the float64 exactness the evidence rests on, so neither was attempted in a correction round.

## ADR-036 — 2026-10-19 — SUS interpretation: two labelled schemes, nearest Bangor anchor (Fix Round 1 Supplement, S2)
- **Context:** The supplement supplied the Bangor, Kortum & Miller (2009) adjective means, reproduced in a peer-reviewed table that cites the primary source:

  | Adjective | Mean SUS score |
  |---|---|
  | Worst imaginable | 12.5 |
  | Awful | 20.3 |
  | Poor | 35.7 |
  | OK | 50.9 |
  | Good | 71.4 |
  | Excellent | 85.5 |
  | Best imaginable | 90.0 |

  These are means of the scores given by people who chose each adjective, not band boundaries. The base paper used the SUS Analysis Toolkit (Blattgerste, Behrends & Pfeiffer), whose adjective scale is described as following Sauro's 2018 interpretation of Bangor's data.
- **Decision:** `analysis/stats.py` keeps two separate, labelled schemes:
  - `sus_adjective`: the nearest Bangor anchor, reported as "nearest anchor", never as a band.
  - `sus_grade`: the Sauro & Lewis curved grading scale (A+ … F), cited separately.

  DATA-DICTIONARY and the T11 note say which is which.
- **Why not the toolkit's Sauro (2018) adjective ranges:** matching the predecessor's toolkit would be the most comparable choice. But the range values themselves could not be reached from this environment, and the brief warns that secondary sources misreport them, so they could not be verified. Nearest-anchor uses only the verified anchors.
- **Comparability:** the base paper's reported mean (72.42) has "Good" (71.4) as its nearest anchor, and grade C+ on the curved scale. Any toolkit range that puts the low 70s in "Good" gives the same label, so the headline comparison is unlikely to depend on the choice.
- **Consequence:**
  - If the team obtains the toolkit's ranges from the primary source, they can add them as a third, labelled scheme without changing the other two.
  - The anchors still need the Table 3 spot-check recorded in KNOWN-GAPS.

## ADR-037 — 2026-10-19 — TR04 (batch size) kept, with real instructional coverage (Fix Round 1 Supplement, S4.1)
- **Context:** Fix Round 1 (ADR-032) kept TR04 with one walkthrough sentence. The review pointed out that one sentence measures whether a participant read it, not understanding.
- **Decision:** Implement coverage rather than retire the item.
  - Batch size is a real, editable parameter of experiment 5 (*Try it*: B = 50, 10, 5).
  - Two walkthrough steps were added. The first ("Use batches of 5 (η = 0.3)") reconfigures the run through a new `edit` walkthrough action and explains N/B updates per epoch and the noisier average gradient. The second jumps to the end of epoch 1, so the ten short, wobbly steps can be compared with B = 50's single straight step.
  - Self-check `gd3` tests the same idea in a different form from the inventory item.
  - C1 receives the same steps as slides (regenerated), and C2 keeps its Playground batch-size step.
- **Why not retire:** TR04 is the only transfer item on the optimisation cluster's mini-batch idea. The engine already shows the effect directly, because `GRAD_ACCUMULATE` averages per-example gradients and the update count is visible. Retiring it would have left three transfer items.
- **Evidence the step shows what it says:** `tests/unit/experiments.test.ts` asserts the effect. B = 5 gives 10 updates per epoch against 1. Over three epochs, path length ÷ displacement is 1.39 against 1.03, and the mean cosine between consecutive steps is −0.17 against 0.95.
- **Consequence:** TR04 has coverage in all three conditions. If its item statistics from the pilot are still poor, retirement stays available under the existing pilot rule.

## ADR-038 — 2026-10-19 — Generated documents are checked in CI; measurements stay inputs (Fix Round 1 Supplement, S5)
- **Context:** TRACE-STATISTICS and the engine performance table had silently gone stale. While building the check, a second instance turned up: commit 8ec8b29 updated `reports/perf-*.json` from a full, parallel e2e run *after* VALIDATION-REPORT was generated. That left the committed report saying 527 MB peak while the committed input said 679 MB, a contended measurement.
- **Decision:**
  - New CI job `generated`. It re-runs every deterministic producer of a committed file, then fails if `git status --porcelain` is non-empty:
    - the unit, gradcheck, parity and determinism suites (which write `reports/*.json`);
    - `measure-mnist-fit`;
    - `npm run report` (VALIDATION-REPORT, TRACE-STATISTICS, the NPM-SPEC generated sections);
    - `npm run schema`;
    - `analysis/validate.py` (RESULTS-SKELETON);
    - `analysis/inventory_review.py`.
  - To make that possible:
    - The date is removed from the generated headers; git records when.
    - Trace generation times move out of the computed document into `reports/trace-timing.json`, written only by `gen-trace-stats --measure` (now part of `npm run measure`).
    - Matplotlib output no longer embeds a creation date, and SVG ids use a fixed salt.

    Two consecutive local regenerations are byte-identical.
- **Measurements are inputs, not regenerated in CI:** frame rate, memory and timings depend on the machine, so they are taken by `npm run measure` (perf specs alone, one worker) and committed. The documents built from them are still regenerated and compared, so an input committed without its document now fails CI.
- **Re-measurement:** `npm run measure` was re-run and its output committed. Peak tab RSS over four solo runs this round was 525, 526, 531 and 543 MB, and the committed run is the canonical `npm run measure` one (543 MB). Together with Fix Round 1's 519–532 MB, the documented range is now 519–543 MB (5–9 % over the ~500 MB budget). The 679 MB reading is discarded as contention, and KNOWN-GAPS and DEFINITION-OF-DONE are updated. ADR-035's table is left as recorded at the time.

## ADR-039 — 2026-10-19 — Two paths, one engine: a novice path by default and the workbench as expert mode (Fix Round 2)
- **Context:** Human testing found the three-view workbench overwhelming for the study population (DESIGN-SCOPE). In a fixed 30-minute intervention against TensorFlow Playground, a more capable tool that teaches less is the worst outcome. A cockpit is also extraneous cognitive load, which contradicts the paper's own frame.
- **Decision:**
  - A purpose-built novice screen per experiment becomes the default. The existing workbench stays complete as expert mode.
  - Both are presentation layers over the unchanged NPM, trace and engine. `setMode` keeps the cursor and the trace, so switching preserves the position in both directions.
  - Mode is stored in `localStorage` (try/catch; default novice), and `?mode=` in the URL overrides it.
  - Study Mode pins the C3 starting path with `c3StartMode` (default novice), not remembered on the device. Switches are logged.
- **Framing:** this is the *expertise reversal effect* (Kalyuga et al., 2003) made concrete. Scaffolding that helps novices hinders proficient learners, so the scaffolding is the default and the depth is one click away. Swaminathan et al. (2025) name adaptive pathways accounting for this effect as CS-OLabs' future work; this is a first instance of it (PAPER-NOTES §4a).
- **Sequencing:** only experiments 1, 5 and 6 are rebuilt by 30 October.
  - Those three are first contact, the most controls, and the centrepiece; three screens are enough to show the approach and expose its problems.
  - The other seven show the workbench filtered by their declared surface, with a note.
  - Not attempted before the review, per the brief.

## ADR-040 — 2026-10-19 — Illumination is a declared contract; verbosity means something at every step (Fix Round 2, §3.1–3.2)
- **Context:** Highlighting was decided inside each view, case by case. Whole-network events lit nothing, the CNN view lit no stage, and bias updates lit the weights. The Simple/Detailed toggle changed output for only the 5 instruction kinds that carry a `detail` sentence.
- **Decision:**
  - **Illumination.** `illumination(header, exec)` (`src/views/illumination.ts`) derives what lights from the visual mapping and nesting path alone. Every view renders exactly that set, marking lit elements with `data-lit`, and a unit test checks every instruction of each experiment's first batch, update and epoch end. The CNN view gained per-stage frames and a loss line so every target exists.
  - **Verbosity.** Simple shows the plain sentence, with *Show the maths* and *Show this step's numbers* as in-place reveals. Detailed shows the instruction, the formulas and every change. Under principle 3 the toggle is a global default, never a gate.
- **Consequence:** e2e tests that read the instruction name switch to Detailed first. C1's explanation images were captured with formulas visible and stay as they are until C1 is regenerated (ADR-043).

## ADR-041 — 2026-10-19 — Declared surface, step sizes unlocked by the curriculum, vocabulary gated by test (Fix Round 2, §2.2–2.3, §3.3)
- **Decision:**
  - Each experiment declares `surface.granularities` (novice step sizes), an optional novice starting level (`start`), and `surface.architectureEditor`.
  - Only declared controls render, in either mode for the editor. The layer editor is declared for experiments 3, 6, 7 and D1 only, so "add hidden layer" can no longer break the single neuron.
  - Step sizes unlock as in the brief's table (`src/experiments/surface.ts`), and the keyboard cannot select an undeclared one.
  - Expert mode always offers all six, with technical names and the learner label as secondary text.
  - `src/experiments/vocabulary.ts` maps terms to the experiment that introduces them; a test renders each purpose-built screen and its narration and fails on early terms.
- **Judgement calls:**
  - *epoch* is introduced by experiment 5, because its batch-size step and self-check already use the word. Epoch *stepping* still unlocks at 7, per the table.
  - Experiment 6 starts its novice screen at *forward / backward / update* steps (`start: 'phase'`), but keeps `operation` as the expert default its walkthrough relies on.
  - Experiment 1's second view is the decision line (drawn from the engine's current parameters) rather than the network diagram, whose mode labels say "forward" and "backward" before experiment 3 teaches them.

## ADR-042 — 2026-10-19 — Predict, then reveal: one click, outcome from the run, telemetry only (Fix Round 2, §2.4)
- **Decision:** One prediction per rebuilt screen, at the moment that matters:
  - **Experiment 1:** what raising the bias does to all four outputs.
  - **Experiment 5:** each new learning rate's effect on the final loss, and each batch size's steps per pass.
  - **Experiment 6:** whether this example pushes the followed weight up or down.
- **Behaviour:**
  - A prediction can be revised until its outcome is observed.
  - Experiment 5 runs a new setting only after its prediction, so the prediction always precedes the observation.
  - Outcomes are read from the trace: outputs, final losses, per-epoch update counts, per-example gradients. The reveal explains them in the learner's current vocabulary.
- **Telemetry, not inventory:**
  - `predict`, `reveal`, `deeper` and `mode` events are logged, and ten summary features are added: mode switches, deeper opens, predictions made/revised/resolved/correct, early and late accuracy, step sizes offered and used.
  - The simulator draws them from a separate random stream, so every previously simulated value is unchanged.
  - The concept inventory is frozen and gains nothing.
- **Learning-rate classification** (`compareLoss`): "blows up" if the loss is non-finite or more than 10× the first pass; "about the same" within 10 % + 0.005; otherwise lower or higher. A unit test pins the four shipped rates.

## ADR-043 — 2026-10-19 — Study consequences: C3 starts novice; C1 regeneration deferred, parity flagged (Fix Round 2, Part 4)
- **Decision:**
  - `c3StartMode` defaults to `novice`.
  - C1 is **not** regenerated in this round: the brief schedules C1 regeneration and coverage re-verification for November–December, and C1 must mirror the novice screens, two of which do not exist yet.
  - The generators that capture the workbench (`gen-slides`, `gen-palette-sheet`) now request `?mode=expert` explicitly.
- **Risk, stated:**
  - Until C1 is regenerated, C1 and C3 do not present the same sequence for experiments 1, 5 and 6. STUDY-PROTOCOL §5a and LIMITATIONS say it must be done before any participant session.
  - Inventory coverage was re-verified item by item for the novice path (INVENTORY-COVERAGE, Fix Round 2 section).
  - CI11 (the update with numbers) had lost its numeric source on novice experiment 5. Its narration now states each update with the engine's numbers, rather than the redesign orphaning the item.
- **Timing:** per-experiment minimum-path estimates from a stated model, labelled as estimates for the pilot to confirm (STUDY-PROTOCOL §5a). The time limits were already configuration values.

## ADR-044 — 2026-10-19 — Control audit by observable behaviour; the NaN/∞ finding is reported, not changed (Fix Round 2, §3.4)
- **Decision:**
  - Every interactive control is tested for an observable change (`tests/e2e/controls.spec.ts`, inventory in `docs/CONTROL-AUDIT.md`: 214 controls).
  - Step and breakpoint controls are compared with the engine's own navigator on a trace generated in the test, rather than with hand-written positions.
- **Findings:** seven defects. Six are fixed; the seventh, the NaN/∞ breakpoint being unreachable from any shipped control, is reported only. Reaching it would need a new divergent setting, which is a feature, so the audit instead asserts that it does not fire in the reachable configurations, and a future change in either direction is noticed.
- **Content correction:** experiment 5's walkthrough promised "the NaN breakpoint will eventually stop the run" at η = 1.1. The loss grows more than a million-fold in 40 epochs but stays finite, so the text now says what the run shows, and a unit test keeps the claim true. That walkthrough text also feeds C1 at run time.

## ADR-045 — 2026-10-19 — Carried-over checks (Fix Round 2, Part 7)
- **7.1 Palette summary.** `figures/palette-summary.pdf` (2 pages, 1.0 MB, `scripts/gen-palette-summary.ts`) is the reviewable one: tokens read from the stylesheet, ΔE from `reports/cvd.json`, one capture per view in both themes, as rendered and with deuteranopia simulated. The 93-page sheet stays as the exhaustive backup (PAPER-NOTES §6). No palette token changed in this round, so neither needed regenerating for a palette change; the summary was generated for the first time.
- **7.2 Memory protocol.** Fix Round 1's runs and the supplement's runs used the same protocol: one test running, nothing in parallel.
  - The three Fix Round 1 "after" runs (519–532 MB) executed `tests/e2e/perf-cnn.spec.ts` alone: one spec file, one test, so one worker.
  - The supplement's runs used the same spec with `--workers=1`, alone or within `npm run measure`, whose steps run one after another.
  - The range 519–543 MB therefore covers seven runs under one protocol. Only the 679 MB reading (whole suite in parallel) was contaminated, and it stays excluded. The stale "456–544 MB" in PAPER-NOTES §4 is corrected.
- **7.3 SUS convention.** PAPER-NOTES §5a now has the manuscript sentence: nearest Bangor anchor plus the Sauro & Lewis grade, versus the base paper's Blattgerste toolkit (Sauro 2018). Adjective labels are not comparable across the two studies; the numeric scores are.
- **7.4 Rounding.** Confirmed serialisation-only. `_finite` rounds while writing `results.json` and does not modify the in-memory results (new unit test). The F2 rounding is applied to the coordinates passed to the plotting call, never to `R.results`. The only downstream reader of `results.json` (`validate.py`) uses preformatted strings and counts.

## ADR-046 — 2026-10-20 — A parameter editor that follows the current model (Fix Round 2b, defect 1)
- **Decision:** the editor lists `buildModel(config.model).params` for the configuration now trained, not the experiment's own, so any parameter an architecture edit creates is listed and editable.
  - Values are read from the trace's INIT_PARAM instructions and written as `initialParams`.
  - All architecture mutations live in `src/experiments/architecture.ts`, which is shared by the editor, the tests and the fuzzer.
- **Which starting values survive an edit:** a learner's value survives an edit only for a layer before the first one whose shape changed, with an identical shape and unchanged inputs. A value that no longer fits is dropped; its parameter gets a seeded start again.
- **Where it is offered:** experiments 1, 2, 3, 6, 7 and D1. It is declared off for 4, 5, 8 and D2, whose parameters are set by the experiment's own controls.

## ADR-047 — 2026-10-20 — The inspector is bound to the selection and shows provenance (Fix Round 2b, defect 2)
- **Decision:** every value in the inspector is computed for the selected element from the state at the cursor, and tagged with its element id.
  - Element ids: `x[i]`, `L.unit[j]`, `L.W[i,j]`, `L.map[c](r,q)`.
  - The panel lists the instructions that produced the element and those that used it. The window is the current example up to the cursor, and, for a weight, from its current version to the cursor.
- **Why provenance rather than a description:** the panel then answers "where did this number come from" with the trace itself, and invariant C can check it: every listed instruction must be a producer, or read a producer, and none may lie beyond the cursor.

## ADR-048 — 2026-10-20 — What "reset experiment" restores (Fix Round 2b, defect 3)
- **Restored:**
  - the experiment's own configuration and seed (the run is regenerated only if something was edited, otherwise the cursor returns to the start);
  - the starting step size and suggested breakpoints;
  - no selection;
  - the walkthrough at step 1 (its hidden or shown state is kept);
  - the experiment's predictions cleared.
- **Kept:** self-check answers. They are learner progress, so clearing them would lock later experiments again; the learner did not ask for that.
- The control is called "Reset experiment". The existing "⏮ Reset", which only moved the cursor, is renamed "⏮ Start", so the two are not confused.
- Invariant D checks that a re-run after reset has the same trace hash as the initial run.

## ADR-049 — 2026-10-20 — Declared controls, and invariants written as properties (Fix Round 2b, A–E)
- **Decision:** every experiment's control surface is declared as data. Workbench screens derive it from the surface and the *current* configuration; purpose-built novice screens list theirs in the registry. Every control carries `data-control`.
- **The invariants:** checks over the live store state (`tests/support/invariants.ts`), so the property tests and the fuzzer share them.
- **The fuzzer:**
  - draws only actions the current screen offers (an undeclared control is not a UI action);
  - records the actions as data;
  - replays kept failures exactly.
- **Its run is capped at 3 epochs per experiment,** so that 2,000 sequences fit in about 15 minutes. The full-length runs are covered by the deterministic A–D tests.
- **Where it runs:** its own CI job; it is not part of `npm test`.

## ADR-050 — 2026-10-20 — Static renders read the current store state (test harness)
- **Problem:** zustand v5 serves `getInitialState()` as the server snapshot, so `renderToStaticMarkup` showed every screen as it was at store creation, whatever the test had set.
- **Consequence:** the screen-text half of the Fix Round 2 vocabulary test had rendered screens with no run. Its narration half was unaffected.
- **Decision:** the stores expose their api, and `renderCurrentState()` makes static renders read the current state. The application never calls it; tests and figure scripts do. The vocabulary test now calls it and still passes.

## ADR-051 — 2026-10-20 — Cold review: an unprimed reviewer, and responses per point (Fix Round 2b)
- **Decision:** the reviewer agent received only `docs/NOVICE-DESIGN.md` (written for this purpose) and screenshots taken by `scripts/cold-review-shots.ts`. It was told not to read the code or run the app.
- **Responses:** every one of its 220 points has a response in `docs/COLD-REVIEW.md` (first published as 218; corrected in Fix Round 2c).
- **What was fixed:** in this round, only clear defects and small wording changes. New views, navigator behaviour and content changes that touch C1 or the validation evidence are logged as KG-R2b-1 to KG-R2b-7.
- **The larger change for the team:** top problem 3 ("step buttons don't do what their labels say") is a design question, not a bug. The proposal is a navigator option that passes set-up and control instructions on the Guided path; the trace is unchanged.

## ADR-052 — 2026-10-21 — D2: the label follows the run, and the overshoot is shown where it happens (Fix Round 2c, item 1)
- **Problem:** D2 called its η = 0.95 run "oscillating", and its self-check described a loss that "zig-zags". The run's loss falls every epoch.
- **Why the label changed rather than the rate:**
  - With full-batch gradient descent on this quadratic loss, the squared error along each direction shrinks by (1 − ηλ)² every step. So at every stable rate the loss falls monotonically.
  - This was measured for η = 0.02 to 0.95; at η ≥ 1.0 the loss grows. No learning-rate setting could make the curve match the old label.
  - What does oscillate is the bias: −3.2, 1.0, −2.8, 0.66 … around its optimum, −0.97.
- **Decision:**
  - D2 adds experiment 5's loss surface with the main run's path, and its second walkthrough step runs eight epochs so that the swing is on screen.
  - The text and the verdict say what the run does: the steps overshoot, the bias swings across the valley, and the loss falls more slowly than at 0.3.
  - Self-check lr1 now describes that pattern.
- **Consequences:**
  - C1 slides were regenerated.
  - `docs/INVENTORY-COVERAGE.md` records that CI15's "jumps up and down" cue is no longer taught by any condition (it was only ever taught by the false label). Its keyed reasoning, that a growing loss means the rate is too large, is still taught at η = 1.1. The inventory is unchanged.
- **The same audit for every narration string** (`docs/NARRATION-AUDIT.md`): 152 strings read and 55 run claims checked by `tests/unit/claims.test.ts`. It found 6 more defects of the same class, all fixed.

## ADR-053 — 2026-10-21 — Novice stepping is semantic; expert stepping is NPM-SPEC §5.3 (Fix Round 2c, item 2)
- **Problem:** on the novice path, a "one layer" or "one calculation" press often landed on set-up or control instructions (cold review, top problem 3).
- **Decision:** a presentation-layer filter (`src/experiments/semanticStep.ts`). At step size g, a step goes to the end of the next §5.2 unit that is a *stop* for g:

  | Step size | Stop |
  |---|---|
  | operation | forward or backward phase, not LOAD_INPUT or a *_LAYER_END marker |
  | layer | `path.layer` ≠ null, forward or backward phase |
  | phase | forward, backward or update |
  | sample | `path.sample` ≠ null |
  | batch | `path.batch` ≠ null |
  | epoch | `path.epoch` ≠ null |

  *Back* returns to the end of the previous stop.
- **Interstitial units are narrated, not hidden.** Set-up, control, LOAD_INPUT, COMPUTE_LOSS, LOSS_REDUCE, GRAD_INIT (below phase), evaluation, and the update (below phase) are passed without stopping. The step reports the exact range passed. The screen says it in one short sentence ("On the way: …"), and a click lists every passed instruction.
- **Judgement calls:**
  - The update phase is interstitial at every step size *below* phase, as the brief lists. It is a stop at phase, because "forward / backward / update" names it.
  - Initialisation is interstitial everywhere: "one layer" should not mean "set up a layer".
  - Breakpoints still stop a step where they fire, as in expert mode.
- **What does not change:**
  - Expert mode keeps §5.3 exactly.
  - Walkthrough *Show me* actions step exactly in both modes, so C1, which is generated in expert mode, and C3 land on the same positions.
  - The store runs the loop through the engine's existing `advance` and `range` requests, so there is no engine, IR, protocol or trace change.
- **Tests:**
  - `tests/unit/semantic-step.test.ts`: every step lands on a stop; passed range plus stop unit equals exactly what was executed; *Back* undoes the step; the store's loop equals the pure function; expert mode equals `stepForward`.
  - The e2e novice audits now use the semantic oracle with the experiment's breakpoints.
  - The vocabulary test covers every passed phrase.

## ADR-054 — 2026-10-21 — Every test assertion must fail when its behaviour is broken (Fix Round 2c, item 3)
- **Problem:** three silent passes so far: two stale generated reports, and the vocabulary test that checked empty screens (ADR-050). A passing test only means something if its assertions can fail.
- **Decision:** mutation discipline per assertion, generated into `docs/TEST-MUTATION-AUDIT.md`.
- **e2e suite (all 228 assertions):**
  - **Mechanical mutants**, `scripts/mutation/e2e-mutants.ts`. Two per assertion: blank the page before it, or delete the interaction before it. Line numbers are preserved, and a kill counts only when the test fails at the assertion itself.
  - **Targeted mutants**, `scripts/mutation/targeted.json`. A hand-written break of the app or the test input, for every assertion the mechanical ones cannot reach: negative assertions, downloads, shared helpers.
  - **Result:** 186 live by mechanical mutants and 40 live by targeted ones. 2 are hollow, both fixed:
    - a length check on a trace the test generated itself, now deleted (the check it claimed is two lines below);
    - a count compared with the same registry loop, now compared with the audited constant 31.
  - **One equivalent mutant** was found and replaced: the greyscale `pos`/`neg` ink tokens are never read by the figure code.
- **Unit suite, the server-render tests (96 tests):**
  - **Blank-render mutant:** 51 fail; the 45 that pass render nothing or are negative halves of parametrised tests with a failing positive half.
  - **Stale-snapshot mutant** (the ADR-050 defect restored): the three vocabulary screen tests passed again, so they were still hollow against the very defect that prompted this round. Each now asserts the cursor it rendered at.
- **Screenshot generators:** they had no content assertions. `gen-slides.ts` now fails when a *Show me* action leaves the screen unchanged. This is the D2 failure mode, and the check is verified by mutation.
- **Not yet done:** the other 400 unit `expect` statements and 22 in the numerical suites have not had the per-assertion treatment. They compare against independent oracles, so they are at lower risk.

## ADR-055 — 2026-10-29 — Learner parameters: typed, exact, never clamped, in the presentation layer (Fix Round 3, A3)
- **Decision:** every learner parameter is declared in the experiment definition (`editable`) and handled by one module, `src/experiments/params.ts`, which gives its current value, what a typed entry means, and how a valid value is applied. One component, `ParamField`, renders it.
- **Typed exact entry everywhere.** A numeric parameter is a text field, applied on Enter or on leaving the field:
  - **Valid:** used exactly as typed.
  - **Divergent but valid:** accepted (a learning rate of 50 trains, and the run reaches the NaN/∞ or instability breakpoints).
  - **Invalid:** refused only when the engine cannot run it (not a number; a non-integer count; a count outside what the engine or a browser can hold; a cross-entropy target outside 0–1; a convolution that leaves a layer with no size). The message names the valid range, the run is left as it was, and the field is marked `aria-invalid`, with the message as its description.
- **Drag** stays where it was (starting weights), bound to the same state; former presets stay as suggestions attached to the field.
- **Where values go:**
  - **Training configuration:** learning rate, batch, epochs, seed, depth, width, convolution.
  - **Dataset:** an example's inputs or target. The dataset is rewritten as explicit points (`DatasetSpec` kind `points`, which the engine already accepts).
  - **Starting values:** the initialisation scale, as `initialParams` computed from the seeded draw.
  - **Panel probes:** the loss calculator's ŷ and y, and D2's compared rates. These change a panel, not the run.
- **No engine, IR, trace-format or schema change.** Nothing in Part A needed one.
- **Progressive disclosure is kept.** New parameters sit behind each experiment's own disclosure:
  - on the workbench, *More settings* (closed in novice mode, open in expert mode);
  - on a purpose-built novice screen, a *Going deeper* section, whose open state now lives in the store so tests can render it and reset closes it.

## ADR-056 — 2026-10-29 — Experiment 5: a typed learning rate goes through the prediction (Fix Round 3, A4 row 5)
- **Decision:** the typed learning rate and batch size on the gradient-descent novice screen stage the value exactly as the preset buttons do, so the learner is asked to predict before the run changes. The batch-size field appears where the batch-size control already appeared, after the first learning-rate prediction.
- **Why:** predict-then-reveal is the screen’s pedagogy (ADR-042). A typed value that skipped it would make typing the way around the prediction.

## ADR-057 — 2026-10-29 — The epoch limit is an instruction budget (Fix Round 3, A3)
- **Decision:** a typed epoch count is accepted up to one million instructions of trace: ⌊10⁶ ÷ the current run's instructions per epoch⌋. The message says that longer runs would not fit in a browser session.
- **Why a limit at all:** the engine would run any count, but the browser holds the trace's checkpoints and generates it in a worker. 10⁶ is about ten times the largest run measured in the browser. The scale run (B3.1, 860,804 instructions) shows the format holds there; it took 6 s to generate in Node.
- **Why not clamp:** an over-limit entry is refused with the limit named. It is never replaced by the limit.

## ADR-058 — 2026-10-29 — No seed field where the seed cannot change the run (Fix Round 3, A4)
- **Decision:** experiments 2, 5 and D2 have no seed field. Every parameter is given and nothing is shuffled, so two seeds give byte-identical instruction streams; `tests/unit/parameters.test.ts` checks this for each.
- **Seven experiments do get one:** 1, 3, 4, 6, 7, 8 and D1, where the seed changes the trace (measured).
- **Why:** a control that changes nothing violates the declared-surface rule in spirit, and would teach that the seed is decorative.

## ADR-059 — 2026-10-29 — Ranges that come from the data or the loss (Fix Round 3, A3)
- **Batch size:** from 1 to the number of training examples. The engine runs a larger batch as one batch, so a larger entry would silently mean "all of them"; it is refused with the size named. Bundled assets list their size (`mnist-012`: 1,500, checked by a unit test).
- **Target with cross-entropy:** 0 to 1, because the loss takes the logarithm of the prediction and of its complement and compares them with a probability. With squared error, any target is accepted.
- **Loss-calculator probes:** ŷ and y from 0 to 1, the range in which both losses are defined.

## ADR-060 — 2026-10-29 — Two silent edits removed (Fix Round 3, A3)
- **Width:** the structure editor's width field clamped any entry into 1–32 without saying so: typing 50 trained 32 units. `setHiddenWidth` now throws a `RangeError`, and the field refuses the entry with the range.
- **Starting values:** the starting-value editor reverted a non-numeric entry without a message. It now keeps the entry, shows why it was refused, and marks the field invalid.
- **Also made typed:** the structure editor's learning-rate and epoch selects, which offered fixed values only, are now typed fields with the former values as suggestions.

## ADR-061 — 2026-10-29 — GNN 101 is a column of the task analysis (Fix Round 3, B2.1)
- **Context:** the brief asks for GNN 101 "as a row to the task analysis". In TASK-ANALYSIS the tools are columns and the learner questions are rows.
- **Decision:** a column, coded from the paper's abstract and project description.
- **Not added there:** Transformer Explainer and AnimatedLLM. Both explain the inference of a pre-trained transformer, so every training question is ✗ for them by construction, and the remaining questions concern architectures they do not show. They are columns of COMPARISON-MATRIX.
- **Finding:** none of the three systems was cited anywhere in the repository before this round. The brief's "wrong or outdated citations" were omissions, not errors.

## ADR-062 — 2026-11-04 — The learner reads meanings, not identifiers (Fix Round 4, A1)
- **Problem:** the interface showed the instruction set's identifiers as if they were language: `MATMUL`, `GRAD_INIT`, `#17`, `L1.W` as a heading, `L1.unit[1]`.
- **Decision:** one naming module, `src/explain/names.ts`, gives every screen:
  - a kind's meaning (the registry's summary, NPM-SPEC §4.1);
  - a short label for running text ("the start of back-propagation");
  - parameter titles ("weights into the output layer");
  - element names ("neuron 1 of the output layer");
  - a translation of core sentences that name parameters.
- **Guided path:** meanings and plain names only. Walkthrough strings carry expert-only `[[KIND]]` markers, which the guided path drops. The position read-out names the place in the run's hierarchy (pass · batch · example · phase · layer), not an instruction number.
- **Expert mode:** the meaning leads and the identifier follows as secondary monospace (`code.ident`). There the identifier is part of what is being demonstrated.
- **Parameters:** the words are the heading, and `L1.W` is secondary (absent on the guided path).
- **Enforced by** `tests/unit/identifiers.test.ts`: every guided screen, at several positions, after real steps, with every section open and a selection made, in text, tooltips and accessible names. Four mutants, all killed.
- **Core unchanged:** breakpoint reasons still name `L3.b`; the guided path translates them at display time.

## ADR-063 — 2026-11-04 — Experiment 1 asks two predictions, and the second waits for the run (Fix Round 4, B1–B2)
- **The bias prediction stays and is relabelled "Prediction about the bias".** What it predicts is a property of the forward computation, so resolving it as soon as the bias is raised is correct. Its feedback now sits beside the table that demonstrates it.
- **A second prediction, "Prediction about learning"** (how many of the four examples the neuron will get right once it has learned), is asked before *Let it learn* and resolved only when the run reaches its end. `finalCorrectAt` is null at every earlier cursor; this is checked at every cursor of the run, with 2 mutants killed. This is A4 applied to prediction: the trace holds the trained weights from the start, and the screen does not show them early.
- **A third self-check question** (what learning does to w₂ from the starting settings) is answerable only from the run. It is locked until the run has reached its end with the experiment's own settings, and it is part of the unlock condition.
  - **Why, though it is a pedagogical choice:** the meta-study the design rests on found that *engagement* with a visualisation, not its presence, predicts benefit. Two questions about the forward sum let a learner clear the gate without engaging with the training the experiment is named for.
  - **Its answer is checked against the run** (`tests/unit/training-prediction.test.ts`).
  - **It is not a concept-inventory item;** the inventory stays frozen.

## ADR-064 — 2026-11-04 — Experiment 1's guided screen: the computation made legible (Fix Round 4, C1–C9)
- **C1:** a table row drives the diagram (hover, or pin with a click or the keyboard). Its weights are read back from the pass's own rows: u at (1, 0) is w₁, u at (0, 1) is w₂, and z − u is b. So every product shown is the trace's arithmetic, even for the last pass of learning.
- **C2:** the neuron is drawn as two stages, "sum + b" and "σ squashes it to", each with its value.
- **C3:** the table is scored ("Correct on 2 of 4"), and wrong rows say "✗ wrong" in words as well as by tint.
- **C4:** before and after learning: all three values and both scores.
- **C5:** a caption explains the edge encoding.
- **C6:** a worked example of the (1, 1) computation comes first and is put away with one click.
- **C7:** "Show me settings that work" (w₁ = w₂ = 4, b = −6) is delivered through the before-and-after, with a one-sentence reason.
- **C8:** the last six settings tried are listed with their scores (store state, cleared on load and reset).
- **C9:** the start narration refers to the training run; one line distinguishes *Next* from *Let it learn*.

## ADR-065 — 2026-11-04 — The trace as a view (Fix Round 4, D1–D3, D5–D7)
- **D1:** a scrollable list of every instruction. Each row shows the number, the meaning (truncated, full text as a tooltip), the kind, the layer, the phase and the epoch. The cursor row is `aria-current` and is kept in view; a click jumps.
  - It is virtual: a row's position is known from its id, and contents come from cached `range` requests (no engine change).
  - It is exported through the figure path as `trace` (SVG with the cursor marked ▶ and in bold, plus a CSV of the same rows).
  - Its highlighted row matches the engine's cursor at all six granularities, forwards and backwards (3 mutants killed).
- **D2:** filters by kind, layer, phase and epoch, and the first gradient below or above a magnitude (NPM-SPEC §10.1).
- **D3:** slider landmarks: epoch ticks, the current example as a band, and its phase changes.
- **D5:** each step's touched elements flash briefly; the flash is off under reduced motion.
- **D7:** hover and focus states on everything a click selects.
- **D6:** the export panel moved to the top of the right column, for every experiment, because the layout is shared.
- **Scope:** D1–D5 and D7 are declared on experiment 1's surface only (`surface.traceView`), as the brief scopes Part D. The components are generic, and enabling them elsewhere is a one-line change per experiment.

## ADR-066 — 2026-11-04 — Two points of a run, compared (Fix Round 4, D4)
- **Decision:**
  - **Pin:** the learner pins the state at instruction A (the engine already returns it with every move).
  - **Compare:** moving to B, the panel states for every parameter how many elements differ and the largest change (element, A → B), and for every layer whether its activations differ, naming the example each point is on.
  - **Navigate:** *Go back to A* and *Unpin* complete it. A new run and a reset clear the pin.
- **Why it is complete rather than partial:** the comparison is a pure function of the two reconstructed states, so it reports what the trace holds and nothing it does not.
- **How it is checked:** against the update instructions themselves.
- **A mutant survived, then was killed.** "Report the first changed element as the largest" survived the first run, because in the first update the first element is the largest. The test now checks every weight update of the run, so both elements are exercised, and the mutant is killed.

## ADR-067 — 2026-11-04 — Mutation runs build without typechecking (Fix Round 4, verification)
- **Finding:** an e2e mutant (the diagram ignores hovering) appeared to survive. It left a variable unused, so `npm run build` (`tsc -b && vite build`) failed at `tsc`, and the preview served the previous, correct bundle.
- **Decision:** a mutant of application code is built with `vite build` alone, as `scripts/mutation/targeted.ts` already does. The mutant was re-run that way and killed at its own line.
- **Effect on earlier mutants:** the CSS-only mutants of invariant I cannot fail `tsc`, so they are unaffected.

## ADR-068 — 2026-11-04 — A generated capability inventory guards against silent loss (Fix Round 5, Part 0)
- **Decision:** `tests/e2e/capabilities.spec.ts` reads every screen of the running build and writes the inventory (`reports/capability-inventory.json`, `docs/CAPABILITY-INVENTORY.md`). It covers every experiment in both modes, as opened and part-way through the run, with every disclosure open. It records panels, controls with their accessible names, disclosures, headings, captions and legends.
- **How it is enforced:** without `CAPTURE=1` the same test fails if a baseline entry is missing, unless `reports/capability-removed.json` lists it with the ADR that removed it. A capability can be removed deliberately; it cannot disappear silently.
- **Mutation check:** removing experiment 1's "Show me settings that work" failed the test, naming exactly that control.
- **Why generated rather than written:** a hand-written inventory records what its author remembers; a generated one records what the build renders.

## ADR-069 — 2026-11-04 — One display-formatting layer for numbers (Fix Round 5, 1.3)
- **Decision:** `src/explain/format.ts` decides how a number reads, by reader, and every surface that renders a number goes through `num` or `tex`:
  - **The guided path:** below 10⁻⁶ it says "essentially zero"; to 10⁻³ plain decimals with two significant digits; to 10⁴ four significant digits; then 12,346, then "3.21 million", "45 billion". It never uses scientific notation, and writes negatives with a true minus sign.
  - **Expert mode:** unchanged (four significant digits, scientific notation outside [10⁻³, 10⁴)).
- **How the reader is set:** `App` calls `setReader` once per render from the mode. Exports call `expertNum`, which ignores it.
- **Parameter fields:** a field shows its value rounded to five significant digits, still parseable, so applying it unchanged is a no-op. The full value is in its title, and beside it while it is focused.
- **Found while doing it:** the first version swapped the field's text for the full value on focus. That re-render reset the selection, so typing appended to the old value (`-1.3616238975098902-0.824624`) and the field rejected it. The e2e parameter audit caught it. The edit buffer now always holds the rounded text.
- **Not changed:** values. Only their display changes; the engine, the trace and every export are as before.

## ADR-070 — 2026-11-04 — Learner glosses and meanings, not identifiers (Fix Round 5, 1.1, 1.2, 1.5)
- **`learnerGloss`:** every built-in instruction kind gains a field saying what the step does as a beginner would put it ("How far off was this guess?"). It is additive: no instruction, result, trace or schema changes, and an extension kind may omit it.
- **Specific where the instruction says more:** `learnerGloss(header, ins)` adds which training example, how many examples a pass covers, and (for a model with more than one layer) which layer.
- **Where it shows:** the guided path shows the gloss; expert mode keeps the specification's meaning with the kind beside it.
- **The guided check is wider:** it now also catches bare layer identifiers ("L1 weights", "L1/L2") and scientific notation. The leaks it found (distribution titles, heat-map rows, kernel headings) became meanings.
- **"What changed"** omits zero changes. On the guided path it collapses changes below 10⁻⁴ into "the parameters barely moved" and says where a step back landed.
- **Vocabulary:** glosses avoid terms the curriculum has not reached. "Batch" became "group of examples", "layer" became "neurons" and "backwards" became "back through the network", because the gloss can appear before those terms are taught.

## ADR-071 — 2026-11-04 — The canvas draws only what the experiment declares (Fix Round 5, 1.4)
- **Decision:** `surface.annotations` lists what the network canvas may write: node value, bias, error signal, weight-change overlay. Experiments 1–5 omit the error signal, so they draw no gradients; experiment 4's ∂ℓ/∂z is gone.
- **Where it moved:** an experiment 6 walkthrough step teaches that the output's error signal is ŷ − y for a sigmoid output with cross-entropy. A test checks that identity against the trace.
- **Enforcement:** invariant A now fails on any `data-annotation` drawn but not declared. The vocabulary list treats ∂ as introduced with the update rule in experiment 5. Mutant (annotations ignored) killed.

## ADR-072 — 2026-11-04 — Reconstruction verified by seeded sampling (Fix Round 5, 3.5)
- **Decision:** `scripts/measure-reconstruction.ts`. For each configuration (every curriculum experiment plus two variants) it trains to completion and draws 834 positions with a seeded generator. At each position it compares bit for bit:
  - the state reconstructed from the trace file alone;
  - the state reconstructed from checkpoints, at a one-byte cache budget;
  - a fresh execution read at the moment it emits that position.
- **The reference.** One execution per configuration serves every position: the state at a position is read when that instruction is emitted, before anything after it is computed. Re-running from the seed for each position would cost the same answer 834 times over.
- **The CNN trace exceeds JavaScript's longest string,** so the file format is exercised in chunks of 5,000 instructions, each a complete trace file.
- **Result:** 12 configurations, 10,008 positions, 16,440,773 values, all bit-identical (VALIDATION-REPORT §6). Perturbing one value by one ulp makes 0 of 36 positions match.
- **Determinism, scoped:** NPM-SPEC §8 now states what is established (same engine and platform) and what is not (across JavaScript engines, because `Math.exp`, `tanh` and `log` are not required to be correctly rounded).

## ADR-073 — 2026-11-04 — Seven guided screens from one template (Fix Round 5, Part 4)
- **Decision:** experiment 5's guided screen is generalised into `src/ui/novice/Guided.tsx`. Experiments 2, 3, 4, 7, 8, D1 and D2 each supply only what differs (`src/ui/novice/screens.tsx`):
  - the question;
  - the key parameter and its presets;
  - the prediction, and how two finished runs decide it;
  - what to watch;
  - the bridge.
- **Every screen has items 2 and 5–9 of the brief's list.** Items 1, 3 and 4 apply where the experiment has a parameter or diagram worth them.
- **Why a template, not seven copies:** the nine elements are the same on every screen, so building them once means they cannot drift apart. A defect fixed in one is fixed in all.
- **Outcomes are computed, never scripted:**
  - final loss, compared within 10 %;
  - share right;
  - all four XOR points right;
  - the first pass's first-to-last gradient ratio.
- **Replacing the novice workbench:** the screens replace it on these experiments, so 389 novice-workbench capabilities left the guided path. Each is listed in `reports/capability-removed.json` under this ADR.
  - **365** are in expert mode with the same label; the screen's last Going-deeper item opens expert mode.
  - **24** are novice-only workbench affordances ("More controls", the structure expanders) whose expert counterparts are labelled differently.
- **Experiment 6** already had its own guided screen, so it is not rebuilt.

## ADR-074 — 2026-11-04 — Diagnostic questions asked of the trace (Fix Round 5, 3.1–3.2)
- **Decision:** five questions as pure functions over instructions (`src/views/trace/diagnose.ts`, NPM-SPEC §10.2), offered in the expert trace view as "Ask the trace". Each answer links to the instructions that justify it.
- **The trace view in more places.** It is declared for every experiment in expert mode. A convolutional run reads only the rows in view rather than its whole trace (125,791 instructions with feature maps took the heap past 1.5 GB), so its filters and questions are not offered. Guided screens offer it as "Show every step as a list": plain descriptions only, with no numbers, kinds or filters.
- **Testing:** each answer is checked against brute force on a real trace.
  - **A defect it found:** the dead-ReLU query took dense responses ([1, units]) for feature maps and reported nothing.
  - **A finding:** none of 36 ReLU configurations kills a neuron on its own, so the test makes one dead with a starting bias of −50.

## ADR-075 — 2026-11-04 — Wording follows the curriculum (Fix Round 5, Part 4 verification)
- **Finding:** the vocabulary test, applied to the new screens, found terms before their experiment:
  - "back-propagation" and "gradient" in experiment 2's self-check;
  - "loss" and "gradients" in experiment 3's;
  - "parameter" and "output layer" on one-layer models.
- **Decision:**
  - **The self-checks are reworded** with the same questions and the same correct answers. The concept inventory is not touched.
  - **A one-layer model names "the neuron"** (or "the output neurons"), not "the output layer".
- **Inventory:** 31 renamed entries are listed under this ADR.

## ADR-076 — 2026-11-04 — The loss calculator agrees with its chart (Fix Round 5, 6.4.1)
- **Decision:** the calculator moves out of the chart's figure. By default it is bound to the current example's ŷ and y, titled "The current example, in numbers".
- **Trying other values:** "Try other values" detaches it. It is then titled "What if the prediction were different?", computes the learner's typed values, and shows the live ones beside them for contrast.
- **The chart's fixed 0–4 axis keeps its frame;** a loss above it is drawn as an edge marker carrying its true value (5.2).

## ADR-077 — 2026-11-04 — Hover lights the computation (Fix Round 5, 5.1)
- **Decision:** hovering or focusing a neuron keeps bright what it reads and what it feeds, and dims the rest:
  - **what it reads:** the previous layer's neurons and the weights it multiplies them by;
  - **what it feeds:** the next layer's neurons and the weights to them.

  A short label at the element says its value and how many inputs fed it. A weight lights the two neurons it joins. Click-to-pin and the inspector are unchanged.
- **Source of the dependencies.** It is the dense layer's MATMUL dataflow (operands: the previous layer's responses and this layer's weights) drawn on the canvas, computed from the layer structure (`involvement`). It does not walk the operand references instruction by instruction. For dense layers the two are the same graph.
- **Tests:** unit tests for `involvement`; an e2e test hovers a hidden neuron of experiment 3 (4 neurons and 3 weights lit, a label, cleared on leave).

## ADR-078 — 2026-11-04 — One question per experiment needs the run (Fix Round 5, 5.3)
- **Decision:** experiments 2–5 each gain an `afterRun` question, as experiment 1 has. Unlocking requires every question, so these are in the unlock condition.
- **The questions:**
  - **experiment 2:** where the saturated weight ends (4 → 4.01);
  - **experiment 3:** how far the error falls (0.16 → under 0.01);
  - **experiment 4:** the share right at the end (97.5 %);
  - **experiment 5:** where the line ends (w ≈ 2.04, b ≈ −0.97).
- **Each correct answer is checked against the run** (`tests/unit/run-questions.test.ts`), so a configuration change that falsifies one fails a test.
- **The cap on questions.** The rule "at most three questions" becomes "at most three from the material, plus at most one needing the run". Replacing an existing question instead would have removed a checked concept.

## ADR-079 — 2026-11-05 — A question about the run stays open once the run has been watched (Fix Round 5 follow-up)
- **Report:** experiment 1's third question "is not reacting to any button presses".
- **Cause:**
  - It opened only while the current settings were exactly the starting ones and the run was at its end.
  - Experiment 1 invites changing every setting (and "Show me settings that work" changes them).
  - So a learner who had tried anything else saw disabled answers, with only a small grey note asking them to reset.
- **Decision:**
  - Once the starting settings have been run to their end in this session, the question stays open, whatever changes afterwards (`ranOwn`, per experiment).
  - While it is locked, a visible note says why and offers one button, "Run it with the starting settings", which resets the experiment and runs it to the end.
  - The answers are disabled one by one rather than through the fieldset, so that button can be pressed.
- **Unchanged:** the gate still requires having watched the starting run (Fix Round 4, B2; Fix Round 5, 5.3). Running other settings to the end does not open it.
- **Applies to:** every `afterRun` question (experiments 1 to 5).
- **Tests:** `tests/unit/after-run-lock.test.ts` (the old rule fails it); the e2e self-check audit; capability inventory; axe.

## ADR-080 — 2026-11-12 — Level 1 is a new interface beside the workbench, which stays (Level 1 rebuild)
- **Context:** the Level 1 task rebuilds the beginner interface. It also forbids removing existing capability, and `capabilities.spec.ts` enforces that. The workbench (`src/ui/`, `src/views/`) carries 2,090 inventoried capabilities, the `perf` measurements behind the paper's frame-rate figures, and the only interface to the Levels 2+ experiments. Rebuilding all of it in this round would mean deleting capability or delaying Level 1.
- **Decision:**
  - The new learning interface lives in `src/learn/` and is the default entry (`/`, hash routes `#/levels`, `#/level-1/…`).
  - The workbench is carried across unchanged and loads on demand at `?mode=novice|expert` (its existing URLs) or `#/workbench`, with its own stylesheet.
  - Study Mode keeps `#study`.
  - The two interfaces share no state. Level 1 styles are prefixed `lv-`, so the stylesheets cannot collide.
- **Consequences:**
  - Every workbench e2e spec keeps working; three specs that opened `/` now open `/#/workbench`.
  - The 18 UI-facing unit tests still test the workbench they were written for, unchanged.
  - Their properties (vocabulary, values from the engine, nothing from the future) are tested again for Level 1 in `tests/unit/level1-*.test.ts`.
  - The workbench's own redesign belongs to Levels 2+.

## ADR-081 — 2026-11-12 — Step is the threshold rule applied to the engine's z, never an engine activation
- **Context:** Experiments 01 and 02 need Step, the classic perceptron activation. The engine's activations are linear, sigmoid, tanh, ReLU and softmax. Step has zero gradient almost everywhere, so the core never needed it, and adding it would change the core and the instruction set.
- **Decision:** for Step, the model's unit is linear: the engine computes u, z and the recorded trace. The interface applies `stepRule(z) = z ≥ 0 ? 1 : 0` (`src/learn/engine/probe.ts`). It is the only arithmetic Level 1 applies to an engine value. Every screen that uses it says so: the Step caption, the calculation breakdown, and Experiment 02's record note.
- **Rejected:** a registered extension op. That would put a non-trainable op into the trace format for a teaching convenience.

## ADR-082 — 2026-11-12 — Experiments 01–03 read every value from engine probes
- **Context:** Experiments 01–03 do not train, but the task requires every number to come from the engine.
- **Decision:**
  - A *probe* (`src/learn/engine/probe.ts`) is a real engine run: `TraceStore.generate` with the learner's parameters as `initialParams`, one epoch, one batch, learning rate 0. Δ = −0·g leaves every parameter as set, which the tests check.
  - Values are read back from the recorded instructions: MATMUL for u, ADD_BIAS for z, ACTIVATE for a, COMPUTE_LOSS for the loss, EVAL_END for the decision grid.
  - A probe refuses to run with a missing or non-finite parameter, so it can never fall back to random values.
- **Details:**
  - Experiment 01's per-input products come from two extra probe examples, (x₁, 0) and (0, x₂), whose weighted sums are each input's contribution.
  - Decision regions come from the engine's evaluation grid. The probe places two frame examples so that the engine's padded grid is exactly the requested rectangle (`probeGrid`). Feeding grid points as examples cost 71 ms at 32×32; the evaluation grid costs 0.8 ms at 48×48.
  - The single layer equivalent to two linear layers (Experiment 03, Part 2) is read off the network's engine outputs for (0,0), (1,0) and (0,1), then run by the engine. The two agree to rounding, which a test checks to 10⁻¹².
- **Threading:** probes are tiny and synchronous, so they run on the main thread, cached (LRU, 96 entries). Training (Experiment 04) runs in the worker.
- **Tests:** `tests/unit/level1-engine.test.ts` checks probes against `TrainingSession.predict`, an independent path in the engine, for every activation.

## ADR-083 — 2026-11-12 — The Level 1 palette: meaning by hue and lightness, graphics only
- **Context:** the task prescribes blue inputs, purple weights, orange bias, green correct, red incorrect and grey inactive. Red/green is the classic colour-vision-deficiency failure. Purple and blue also collapse under protanopia. With text contrast (4.5:1) also required, no red and green that read as red and green stayed apart for protanopes: a search of OKLCH space within each hue band found none.
- **Decision:**
  - Semantic colours are used only for graphics (strokes, fills, chips, markers), which need 3:1 (WCAG 1.4.11). Values and labels are printed in the body text colour (4.5:1).
  - Correct and incorrect differ in lightness as well as hue: light theme `#2f9e7a` / `#a8231a`, dark theme `#7be0b0` / `#d9443b`.
  - Purple is darker than blue in the light theme and lighter in the dark theme.
  - Every state also has a non-colour cue: ✓/✕, solid/dashed rings, filled circle and open square, dashed negative weights, dotted zero weights.
- **Tests:**
  - `tests/unit/level1-palette.test.ts`: contrast, ΔE ≥ 15 for six meaning pairs under normal vision, protanopia and deuteranopia (the same method and threshold as `cvd.test.ts`), a lightness gap ≥ 0.1 for correct/incorrect, and agreement between `learn.css` and `tokens.ts`.
  - The test caught two values below 3:1 (orange and grey on the page background). Both were darkened.
- **Unchanged:** `cvd.test.ts` and `contrast.test.ts`, which test the workbench palette.

## ADR-084 — 2026-11-12 — Level 1 is data in `src/experiments/level1.ts`; the registry is untouched
- **Decision:**
  - The four Level 1 experiments are defined as data in `src/experiments/level1.ts`: objectives, primer terms (2–4), the tour, challenges, the fixed questions, and the vocabulary schedule `LEVEL1_TERMS`.
  - The ten registry experiments are not edited or removed. Level 1 *draws on* them: AND from experiment 1's `points` dataset, and Experiment 04's defaults from experiment 7's XOR configuration with batches of 2.
- **Determinism for the study:** every default is a constant in that file and nothing is randomised. Experiment 04 uses a fixed seed (3), and for each of seeds 1–10 its defaults reach 100 % on XOR, which a test checks. Every participant sees the same content and the same runs.
- **Feedback stays true:** questions whose answer depends on the settings are built from engine results at the current settings: the ReLU and Step outputs, the perceptron's answer, the XOR count, the batch count, the run's loss trend. Every other question's feedback is written to hold for any settings. This fixes the defect where self-check feedback described the default run.

## ADR-085 — 2026-11-12 — Experiment 04's explorer is a view over the existing trace system
- **Decision:**
  - Training uses the existing worker (`src/ui/engine.worker.ts` through `src/ui/engineClient.ts`) and `EngineHost` requests: `generate`, `epochSummaries`, `advance`, `jump`, `range`, `paramHistory`, `compareRuns`.
  - The explorer's hierarchy groups one epoch's instructions with the NPM's own `unitKey`, so a node and a navigator step of the same granularity cover the same instructions (tested with `unitBounds`).
  - Stepping uses `advance`, which keeps the two-segment bound. Only the selected epoch is read whole, capped at 6,000 instructions; the largest Level 1 network uses far fewer, which is tested.
- **Progressive disclosure:**
  - Epochs appear as a timeline. One epoch opens into batches, examples and stages.
  - The "Layers" and "Operations" detail levels add the two deepest levels, and offer the matching step sizes.
- **Separation:**
  - The architecture and training settings live in the component; `toConfig` makes the `TrainConfig`.
  - The run store holds only engine replies.
  - A record whose settings no longer match the controls is labelled as belonging to its run.
- **Tests:** `tests/unit/level1-explorer.test.ts` runs the same `EngineHost` in-process.

## ADR-086 — 2026-11-12 — The capability inventory gains the Level 1 screens by appending
- **Context:** `reports/capability-inventory.json` is the pre-removal baseline. 472 of its entries were removed deliberately under ADR-070 to ADR-076 and are listed in `capability-removed.json`. A full `CAPTURE=1` would drop them from the baseline and erase that record.
- **Decision:** `CAPTURE=append` adds screens that are new to the baseline and leaves every existing entry as it was. The ten Level 1 screens (480 capabilities, including Experiment 04 after a real run at each level of detail) were added this way. Result: 2,570 capabilities over 30 screens, none lost.

## ADR-087 — 2026-11-16 — Level 2 reuses Level 1's pages through a level descriptor (Level 2, Stage 2)
- **Context:** Level 1's experiment layout, router and status were written for Level 1 alone (docs/LEVEL-2-ARCHITECTURE.md §1).
- **Decision:**
  - `src/learn/curriculum.ts` describes a level: its experiments, which are open, where each lives, and its status keys.
  - `ExperimentLayout` takes a level and defaults to Level 1, so Level 1's four pages are unchanged.
  - The router gains `#/level-2` and `#/level-2/experiment-NN`; Level 1's URLs are unchanged.
  - Level 2's session-status keys are prefixed (`l2:01`); Level 1 keeps its plain ids.
  - `LessonExperiment` is the shared experiment type, and `Level1Experiment` narrows its id.
  - Level 2's content is data in `src/experiments/level2.ts`, with its own vocabulary schedule `LEVEL2_TERMS`.
- **Opening experiments stage by stage:** an experiment not yet built is listed on the landing page as "in preparation" and is not linked. The last open experiment's "next" leads back to the Level 2 overview.
- **Learning levels page (decision D5):** Level 2 has its own card; the workbench link remains for Level 3+ material and expert inspection.

## ADR-088 — 2026-11-16 — Expressions run on the engine's tape, with no NPM record (decision D3)
- **Decision:** `src/learn/engine/expr.ts` builds expressions on a real `Tape` from `src/core/autodiff` and reads the values back. Every value comes from a registered engine op (`sub`, `square`, `sum`, `mean`, `mseLoss`, `sigmoid`, `bceLoss`): the same code a training run executes.
- **No trace:** such evaluations are not training runs, so they produce no NPM trace, and the screens say "computed by the engine's … operation", never "recorded run".
- **NPM is unchanged:** it remains the record of training runs.
- **Used by:** Experiment 02 (loss functions). Experiments 04 and 05 will use the same reader for their expression graphs, and the same tape's `backward` for gradients.

## ADR-089 — 2026-11-16 — Matrices are shown in the textbook layout (decision D1)
- **Context:** the engine computes row-wise (`u = a·W`, W of shape [inputs × neurons]; NPM-SPEC §5). The Level 2 specification writes z = W a + b.
- **Decision:** Experiment 01's matrix view shows W one row per neuron (`textbookRows`, a transposition of the engine's weights) and says in one sentence that the engine stores it the other way round. Only the layout changes: every z and a shown is the engine's recorded value.
- **Test:** the textbook rows times a, plus b, reproduce each recorded z (`tests/unit/level2-math.test.ts`).

## ADR-090 — 2026-11-16 — One trace explorer for both levels, with per-level wording (Level 2, Stage 3; decision D3)
- **Move.** `store`, `hierarchy`, `engine`, `TraceExplorer` and `TrainingOverview` moved from `src/learn/level1/exp04/` to `src/learn/trace/`. This was committed on its own (`97dc402`), with only import paths changed.
- **Wording.** `src/learn/trace/wording.ts` holds the words the explorer uses: phase labels and explanations, the batch-update label, the ∂L/∂z column and its note, the update table, and the plain words for each instruction kind.
  - `LEVEL1_WORDING` is the original text, unchanged, and is the default of a React context, so Level 1 passes nothing.
  - `LEVEL2_WORDING` names gradients ("Gradient ∂L/∂z", "w ← w − η·g").
  - Nothing was replaced globally.
- **Other parameters:**
  - the store's `train` takes a dataset (default XOR);
  - the store gains `read(from, to)`, capped at the one-epoch read limit;
  - the batch count comes from the trace header's example count, not a fixed 4;
  - the run summary reads the input size from the header, and says "output" instead of "hidden" for a one-layer model.
  - For Level 1's XOR network all of these give the same values.
- **The NPM trace format and the engine are unchanged.**
- **Evidence that Level 1 is unchanged:**
  - Level 1's Experiment 04 page, and the explorer plus training overview at six cursor positions of a real run, were server-rendered from the pre-refactor commit and from the refactored code.
  - The 335,979-byte outputs differ only in the measured generation time printed in the run summary (13 ms against 14 ms).
- **A test defect found and fixed.**
  - Level 1's vocabulary test made server renders read the store's current state by assigning `getInitialState` on the zustand hook.
  - Zustand 5 reads the internal API object instead, so the explorer rendered empty and that part of the test checked nothing.
  - The store now exposes `renderCurrentRunState()`. The test uses it and asserts that the explorer actually rendered, and it passes.

## ADR-091 — 2026-11-16 — Experiment 03: engine demonstrations, then a real recorded run (Level 2, Stage 3)
- **Demonstrations (Parts A–D):** labelled "Demonstration computed by the engine · not a training run".
  - Values and derivatives come from the engine's tape and its backward pass (`withGradient` in `src/learn/engine/expr.ts`), by the ops' registered gradient rules; no difference quotient is used.
  - Steps use `computeUpdate`, the engine's own optimiser function, which `TrainingSession` calls, and its tensor `add`.
  - Part B's rise-over-run table divides two engine values to show what a derivative means. It is labelled "worked out here from engine values", and the exact derivative beside it is the engine's.
  - Part C's path of k steps equals k epochs of real full-batch training, to 10⁻¹² (tested).
- **Real training (Part E):** the one-input sigmoid neuron on four examples (decision D4), x = (−2, −1, 0.5, 2), y = (0, 1, 0, 1).
  - It starts from w = −1.5, b = 1 and uses BCE with full batches, trained in the worker through the shared store.
  - The data are not separable, so the loss has a finite minimum, near w ≈ 0.602, b ≈ 0.086, loss ≈ 0.6038 (tested).
  - The step-by-step view (`oneUpdate`) reads the starting values, the four forward passes, losses and per-example gradients, the averaged gradient, −η·g, the update, and the next epoch's forward pass from the recorded instructions, each keeping its instruction id.
  - The trace's own counts show 4 examples processed and 1 update per epoch.
  - A separate real run with batch size 1 shows 4 updates.
- **Learning rates.** 0.1, 1 and 10 on the real run were chosen from a recorded sweep, and the tests check each:
  - 0.1 falls every epoch but stays above the minimum after 50 epochs;
  - 1 falls every epoch and reaches the minimum;
  - 10 rises in at least 10 of 50 epochs and stays far from the minimum.
  - Part D's parabola uses η = 0.1, 0.45, 0.9 and 1.05: slow, fast, oscillating-but-converging, and diverging. The tests check each against xₖ − 1 = (1 − 2η)ᵏ(x₀ − 1).
- **Experiment 02 chart cap (decision D2).** `FunctionChart` marks a capped axis with a dashed line and "axis capped at 5". Points above the cap are not drawn at a false height: the curve breaks, and a current value above it is marked ▲ with its exact value. Experiment 02's comparison says the cap is for readability, not a limit of the loss. In Experiment 02 no value exceeds the cap, because p stays in [0.01, 0.99] and BCE ≤ −ln 0.01 ≈ 4.61.

## ADR-092 — 2026-11-16 — Experiment 04: backpropagation on recorded gradients (Level 2, Stage 4)
- **Gate first.** `tests/unit/level2-backprop-gate.test.ts` (G1–G7, see LEVEL-2-STAGES.md) showed that the existing engine and NPM already record every value the experiment needs. No engine or NPM change was made.
- **Part A (chain rule, y = σ(x²)):** both local rates and the whole dy/dx come from the engine's backward pass on its tape (`withGradient`). The page multiplies the two local rates, labels that product as worked out here, and shows it beside the engine's own dy/dx.
- **Part B (one neuron, BCE):** a learning-rate-0 probe records `GRAD_INIT`, `GRAD_ACTIVATE`, `GRAD_BIAS` and `GRAD_MATMUL_W`. The page shows those recorded values with their instruction ids. σ′(z) comes from the sigmoid op's registered backward rule (`sigmoidLocal`).
- **Part C (decision D4: 2-2-1 sigmoid, XOR, one update per example):**
  - A real run in the worker, through the shared trace store, starting from fixed weights (`L2_EXP04_DEFAULTS`).
  - The learner steps through one example's recorded instructions, replays it (a jump to `BATCH_BEGIN`), runs to the end of its backward pass, and only then can apply the update (a jump to `BATCH_END`). Navigation is the engine's own `advance`/`jump`, so replay re-reads the record and cannot change a value.
  - The diagram and the inspector read the reconstructed state at the cursor (`reconstructState`). A value appears only once its instruction has run.
  - The inspector shows a parameter's gradient as the recorded incoming gradient ∂L/∂z times its recorded input (x, a¹, or 1 for a bias), beside the recorded gradient. For hidden parameters it also shows ∂L/∂a¹ (recorded), σ′(z¹) from the op rule, and the output weight and ∂L/∂z² it came from.
  - The one multiplication done in the page, incoming × local, is labelled as such. Tests show it equals the recorded gradient for all 9 parameters on all 4 examples, and that the recorded gradients equal an independent hand backpropagation within 10⁻¹².
- **The shared explorer is used unchanged,** with `LEVEL2_WORDING`.
- **XOR convergence is not a goal** and the page says so.
- **The probe gained `backward`,** the example's backward-phase instructions. It already read the whole trace, so the change only keeps instructions it used to skip.

## ADR-093 — 2026-11-17 — Stage 4 review: Experiment 04 corrections and stronger tests
A review of Experiment 04 as the learner meets it found six defects. The engine and NPM were not changed.

1. **The hidden-layer explanation was wrong after the update.** It read w² from the current parameters. Once the example's update had been applied, that is the *new* w², so "w² × ∂L/∂z² gives ∂L/∂a¹" no longer held: at example 4 of epoch 1, 0.6471 × 0.7551 is not the 0.8606 shown. `decompose` now reads the value before the update (`updates['L2.W'].before`) once that update exists. A unit test checks the identity at every position from the end of the backward pass to the end of the example, for all 4 examples, and fails on the old code.
2. **Experiment 04's explorer described per-example updates as batch averages.** `LEVEL2_WORDING` (Experiment 03's full batch) says "one update for the whole batch" and "average the gradients over the batch". Experiment 04 now uses `LEVEL2_PER_EXAMPLE_WORDING`:
   - "one update for this example", "nothing to average", "Example k of 4", "Loss of this example";
   - `TraceWording` gained two optional fields, `batchLabel` and `batchLoss`. When they are absent the explorer prints its original text, so Level 1 and Experiment 03 render exactly as before.
3. **"Next example" from the last example of an epoch landed on the end-of-epoch check** (`EVAL_BEGIN`), where the status line still said "example 1 of 4". Next and the new **Previous example** now land on the next or previous example's `BATCH_BEGIN`, read from the record, across epoch boundaries. The status line names positions between examples, and the start of the record, as what they are.
4. **The explorer's Start was overridden.** Part C jumped to the first example whenever the cursor was −1, so the shared explorer's "⏮ Start" bounced straight back. The jump now happens once per run.
5. **Example bounds could come from another epoch's view.** The current example's instructions were filtered by batch number only. After a move into another epoch, the old epoch's view applied until the new one loaded. They are now taken only from a view of the cursor's own epoch.
6. **Arriving from another experiment's trained run** (found by the full regression after fix 4): React ran Experiment 04's mount effect before the previous page's cleanup had released the shared store. Part C therefore started that experiment's run and recorded its run number. After the release, Experiment 04's own run had the same number, so it never auto-started; the page could also briefly show the other run.
   - **Fix:** Part C shows and starts only a run of its own network configuration, and auto-starts once per trace header, which is unique per training.
   - **Test:** an e2e test (train Experiment 03, then open Experiment 04) and a targeted mutant that reinstates the run-number logic; it is killed.

Also clarified:
- **After the update,** the diagram notes that the weights drawn are the new values, while a and the gradients are this example's pass.
- **At `BATCH_END`** the headline says the update has been applied.

**Tests strengthened (surviving no-action mutants of the inherited audit, `reports/mutation-e2e.json`).** In each case the assertion now depends on the action before it:
- `a11y.spec` novice loop: it waits for *this* experiment's screen (`data-screen`), at cursor −1, and checks that Next moves the cursor.
- `controls.spec` Simple/Detailed: it starts from Detailed, so choosing Simple must remove the maths.
- `controls.spec` mode memory: after each reload, the remembered mode must show *and* be back at the start of the run, for both modes.

`scripts/mutation/e2e-mutants.ts` gained `--grep` and `--out`, so an audit of some specs no longer overwrites the full report.

## ADR-094 — 2026-11-26 — Experiment 05: automatic differentiation read from the engine (Level 2, Stage 5)
- **Gate first.** `tests/unit/level2-graph-gate.test.ts` (report `reports/level2-graph-gate.json`) was committed before any Experiment 05 page code. It checks the two graph readers in `src/learn/engine/graph.ts` against independent values:
  - expression gradients against hand derivatives, `withGradient` and central finite differences (worst gap 1.5 × 10⁻¹¹ on (x₁ + x₂)·x₃; 1.1 × 10⁻⁹ relative on 60 random expressions with shared values);
  - accumulation: contributions sum to exactly `backward`'s gradient at all 297 shared and unshared nodes;
  - a recorded example's graph: every forward and backward result is recomputed by hand from the values at the ends of its edges.
  - No engine or NPM change was needed.
- **`graph.ts` reads; it does not differentiate.**
  - `expressionGraph` runs an expression on a real `Tape`. Nodes are the tape's entries.
  - The reverse pass is `backward`'s own `onStep` report: the incoming gradient, and each input's contribution with its argument position.
  - Final gradients are `backward`'s returned map, including its accumulation.
  - `exampleGraph` takes one training example's instructions and links them by `operands[].ref`, following layer-end markers to the value they repeat.
- **Parts A–C:** one expression, (x₁ + x₂)·x₃ or σ((x₁ + x₂)·x₃).
  - The stepper shows the forward pass, the seed ∂f/∂f = 1, and the reverse steps in the engine's order.
  - A node's gradient appears only after every contribution to it has arrived, and it is always `backward`'s value; partial sums are never shown.
  - The narration names each local derivative from engine values: the other input for ×, 1 for +, and the sigmoid's own rule for σ.
  - The finite difference is two engine evaluations divided here, labelled so, with h = 1 to 0.001.
- **Part D:** f = x·y + x. Both contributions arriving at x are listed in the engine's order, then the gradient `backward` returns.
- **Part E (decision D2):**
  - The forward-mode column is an illustration, labelled "the engine has no forward mode".
  - The counts are the engine's: a built model's parameter values, and the GRAD_INIT and gradient values of one probe run's backward pass, for 2-2-1, 2-3-1 and 2-16-16-1.
- **Part F:** one epoch of Experiment 04's network, recorded on the main thread (148 instructions).
  - Nodes are the example's steps plus the parameter values it reads, which come from `INIT_PARAM` or the previous example's `APPLY_UPDATE`.
  - Edges are the record's operand references; a node's "Uses" and "Used by" lists navigate them.
  - Rows are the recorded phases: forward left to right, backward right to left.
- **Experiment 05 is open; no experiment remains in preparation.** The final challenge is Stage 6.

## ADR-095 — 2026-11-26 — The final challenge, and the review of Level 2 as a whole (Level 2, Stage 6)
- **Scope, as instructed:** the integrated final challenge inside Experiment 05. Configure a small MLP, run real training, and inspect prediction, loss, backpropagation, gradients and parameter updates through the engine and its record.
  - The Level 2 assessment page (`#/level-2/assessment`) in the Stage 1 plan was not built. It is reported as open in the Level 2 review.
- **Gate first** (`tests/unit/level2-challenge-gate.test.ts`, `reports/level2-challenge-gate.json`, committed before the page):
  - all 81 offered configurations train with finite values, and every epoch stays within the explorer's read limit (largest 1,404 of 6,000);
  - for batch sizes 1, 8 and 40, at the start, middle and end of the run, `readBatch` matches a forward pass, loss, backpropagation, batch mean and update computed by hand from the recorded starting values (worst gap 4.4 × 10⁻¹⁶).
  - No engine or NPM change.
- **The network (decision D4):** 2-h-1 on registry experiment 3's two Gaussian clusters (40 points), with seed 5, 20 epochs, BCE and SGD.
  - The learner chooses h ∈ {2, 3, 4}, a tanh, sigmoid or ReLU hidden layer, η ∈ {0.05, 0.5, 2} and batch size ∈ {1, 8, 40}.
  - The default is 2-3-1, tanh, η = 0.5, batch 8. It is trained in the worker through the shared store.
- **Only its own run is shown.** Part G shows a run only if its configuration is the one trained there (see ADR-093, defect 6). Changing a setting after training says so, and does not relabel the old run.
- **"One update, taken apart"** reads the record (`readBatch`):
  1. the prediction (the example's last ACTIVATE), with its dataset number;
  2. the loss (COMPUTE_LOSS) and the batch's mean loss;
  3. the backward steps;
  4. this example's gradient beside the batch mean ḡ (GRAD_ACCUMULATE);
  5. the update: before (read through the APPLY_UPDATE operand, from INIT_PARAM or the previous update), Δ (COMPUTE_UPDATE) and after.
  - Each stage links to its instruction in the shared explorer.
  - Two checks are computed on the page and labelled "checked here": the mean of the recorded example gradients equals ḡ, and before + Δ equals after.
- **Before and after:** each epoch's recorded check (EVAL_END) gives the loss per epoch, and the decision maps of epoch 1 and a chosen later epoch over the recorded dataset.
- **Review of Level 2 as a whole: found and fixed.**
  - The stated time (85–110 min) no longer matched the experiments (95–125 min).
  - The challenge said "1 updates per epoch".
  - Part F's ℓ is now tied to the L used elsewhere.
  - The engine's weight order in update tables is now explained.
  - A test exposed that the example selector's effect was invisible in the values, so the prediction card now names its dataset example.
  - The capability inventory now covers Level 2 (763 capabilities, ADR-086 append).
- **A crash in Level 1, caused by the shared store, found by the full regression and fixed at its source.**
  - **What happened:** after the challenge's run (40 examples), opening Level 1's Experiment 04 crashed it (`EpochsAndBatches`: "Cannot read properties of undefined"). React renders the next page before the previous page's cleanup releases the shared trace store, so Level 1 rendered once against the challenge's run and read a first-epoch order with example indices up to 39, where Level 1 has 4 examples.
  - **Why it was not seen before:** Experiments 03 and 04 have 4 examples, so the same one-render window did no harm.
  - **Fix:** `useRoute` takes an `onLeave` callback that runs in the `hashchange` handler before the new route is set. `LearnApp` uses it to release the store when leaving an experiment page. No Level 1 file changed, and Level 1 behaves as before: its page already released the store on unmount, and now that happens before the next page renders rather than after.
  - **Test:** an e2e test (challenge, then Level 1's Experiment 04 trains: "The record of run 1", no page error), killed by a targeted mutant that disables the release.

## ADR-096 — 2026-11-26 — Level 2 Stage 6 completed: forward propagation in the final challenge
- **The gap.** The overnight brief lists forward propagation as its own item. Part G's first stage showed only x → ŷ.
- **The change.** The stage, renamed "Forward pass and prediction", now lists the example's recorded forward steps, each with its instruction id, symbolic form and values: weighted sum, bias and activation for each layer. The prediction follows.
  - The values are the recorded results (`readBatch` now also returns `forward`).
- **The rename** is recorded in `reports/capability-removed.json` under this ADR.
- **Tests:**
  - The Stage 6 gate checks that every example has exactly the six forward steps, that the last one's value is the prediction, and that the hidden weighted sum equals the hand calculation.
  - A new e2e test checks the six listed steps and that the last value is the ŷ shown.

## ADR-097 — 2026-11-26 — Level 3 curriculum: Training Strategies and Generalization
- **Four experiments:** learning rate, momentum, Adam, and overfitting with L2 regularisation, in the order the update rule grows. See `docs/LEVEL-3-ARCHITECTURE.md`.
- **Experiments 01–03 share one task, network and set of starting weights,** so every difference shown comes from the training strategy.
- **Left out:**
  - learning-rate schedules: the engine has one constant η, and no experiment needs one;
  - dropout, batch normalisation, augmentation, and automated early stopping: not supported and not needed. Experiment 04 marks where early stopping would stop by reading the recorded curves.
- **The interface reuses** the level descriptor, layout, explorer and component patterns of Levels 1 and 2. Level 3 has its own vocabulary schedule.

## ADR-098 — 2026-11-26 — Engine extensions for Level 3: Adam, L2 weight decay, held-out split
- **Adam** (`optim.ts`):
  - The rule is m ← β₁m + (1−β₁)g, v ← β₂v + (1−β₂)g², m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ), Δ = −η·m̂/(√v̂ + ε).
  - The optimiser state becomes `Tensor | AdamState | null`; checkpoints carry it, and the store's byte count includes m and v.
  - It is recorded in `OPTIMIZER_STATE` (results m, v, mHat, vHat; meta optimizer, β₁, β₂, ε, t; operands: the incoming gradient and the previous m and v). `COMPUTE_UPDATE` reads mHat and vHat.
- **L2 weight decay** (`optimizer.weightDecay`):
  - The penalty (λ/2)·‖W‖² adds λ·w to each weight's mean gradient, never to a bias. The optimiser receives ḡ + λ·w.
  - It is recorded in `GRAD_ACCUMULATE` (extra results `decay`, `regularized`; the parameter as an operand with role "parameter (weight decay)"; meta `weightDecay`).
- **Held-out split** for the synthetic datasets (`test: { n, seed }`): it must use a different seed from the training data. `compareRuns` returns `testLosses`.
- **`validateOptimizer`:** η ≥ 0 (probes use 0), λ ≥ 0, μ, β₁, β₂ ∈ [0, 1), ε > 0.
- **Why no new kind:** `OPTIMIZER_STATE` already means "the optimiser's state for this parameter", and the regularised gradient is a property of the accumulated gradient. The grammar and every existing trace are unchanged.
  - The workbench's explainers and views still describe only SGD and momentum. The workbench offers no Adam configuration.
- **Gate** (`tests/unit/level3-optim-gate.test.ts`, `reports/level3-optim-gate.json`):

  | Check | Result |
  |---|---|
  | Adam vs a hand loop with its own gradients, 12 updates | 6.7 × 10⁻¹⁶ |
  | Adam vs TF.js `tf.train.adam`, 30 updates | 8.7 × 10⁻⁶ (TF.js computes in float32) |
  | Momentum, 12 updates | 2.8 × 10⁻¹⁶ |
  | Weight decay, 12 updates by hand; regularised gradient vs finite difference of the penalised loss | 1.7 × 10⁻¹⁰; biases untouched |
  | Replay, including segments rebuilt from Adam checkpoints | identical |
  | Held-out loss vs hand evaluation of the final parameters | 10⁻⁹; `compareRuns` equals the record |
  | Grammar | conforms for every new configuration |

## ADR-099 — 2026-11-27 — Level 3 interface: four experiments on the shared learning shell
- **Structure.** Level 3 is a third `LevelDescriptor` (`LEVEL_3`, status key `l3:`). It has its own routes (`#/level-3`, `#/level-3/experiment-NN`), landing page and Levels-page card. Every experiment uses `ExperimentLayout` (primer, tour, challenges, knowledge check), as Levels 1 and 2 do.
- **Shared pieces** (`src/learn/level3/common`):
  - `readUpdateSeries` reads one parameter value's updates from a record, including weight-decay and optimiser-state results.
  - `useCompare` runs `compareRuns` in its own engine client.
  - `RunsChart` draws several loss curves with a table for each.
  - `useOwnRun`: a page shows the shared trace store's run only if its configuration is one the page itself trains.
  - `RecordedRun` and `level3Wording` adapt the explorer wording to the optimiser.
- **Engine values only.** Every number shown is recorded, trained by the engine (`compareRuns`), or labelled as derived. A "checked here" mark is a recomputation from recorded values, not a replacement for them.
- **Navigating away releases the store** (`useRoute(onLeave)`), so a large Level 3 record does not stay in memory.
- **Vocabulary.** `LEVEL3_TERMS` schedules terms by experiment; `tests/unit/level3-vocabulary.test.ts` renders every open page.

## ADR-100 — 2026-11-27 — Level 4 curriculum and engine plan: Deep Learning Architectures
- **Six experiments,** in the brief's order: convolution, CNN training, vanilla RNN, BPTT, LSTM and GRU, autoencoder. Level 5 and Transformers are out of scope. Audit and plan: `reports/LEVEL4-AUDIT.md`.
- **CNN experiments use the existing engine:** `conv2d`, pooling and flatten, the `bars` dataset, and engine probes. The only engine change for them is an optional `shape` on the `points` dataset, so a probe can run a convolution on an image.
- **Recurrent experiments are built from existing ops as extension layers** (`registerLayer`). The new engine pieces are each gated before any screen uses them:
  - a time-step selector, `oneMinus` and `stopGradient`;
  - NPM mappings for elementwise add and multiply;
  - an explicit `GRAD_SUM` instruction wherever a value's gradient is the sum of several contributions (a shared weight across time steps, a hidden state feeding several gates);
  - `step` and `gate` metadata on every recurrent instruction.
- **Existing traces stay byte-identical.** `GRAD_SUM` appears only when a value is used more than once, which never happens in a feed-forward network.

## ADR-101 — 2026-11-27 — Level 4 interface, Experiments 01–02, and the explorer for CNNs
- **Structure.** `LEVEL_4` (status key `l4:`), routes `#/level-4` and `#/level-4/experiment-NN`, a landing page and a Levels-page card. The old "Beyond Level 3" card is now a plain link to the workbench. Pages use `ExperimentLayout` as Levels 1–3 do.
- **Experiment 01 trains nothing.** Every feature map and pooled map is an engine probe (`src/learn/level4/common/probes.ts`), read from the recorded `CONV2D` / `POOL`. The kernels are chosen by hand and labelled so. The products, their sum, the size formula and the pooling explanation are labelled "worked out here" and checked against the engine's value.
- **Experiment 02 trains a two-convolution CNN on 36 bar images** with plain gradient descent. One image's forward pass, the kernels at an epoch, and a kernel weight's updates are read from the record (`cnnRecord.ts`, and `readUpdateSeries` from Level 3).
- **`MatrixGrid`** (class `lv-mgrid`) is an accessible table of numbers, shaded by sign and size. It was first written with the class name `lv-matrix`, which the explorer and Level 2 already use; it was renamed before any commit, so no Level 1–3 style changed.
- **Explorer fixes for non-dense networks.** Dense networks keep their exact text.
  - The network summary had read "1 → ? → ? → … (hidden)"; it now describes the layers.
  - An image example's label listed all 64 pixel values; it now gives a count.
  - The parameter inspector had called a 4×1×3×3 kernel tensor "rows: inputs (4), columns: neurons (1)". It now describes kernels and shows one k-wide row per kernel row.
- **Level 4 wording.** `level4Wording()` adds plain descriptions of `CONV2D`, `POOL`, `FLATTEN` and their gradients; the explorer had shown the raw kind names.

## ADR-102 — 2026-11-27 — Recurrent engine support: RNN, LSTM, GRU, BPTT in the NPM trace
- **Ops** (`autodiff/ops.ts`, each gradchecked):
  - `timeStep` takes x[:, t] from [N, T, F];
  - `oneMinus` computes 1 − a;
  - `stopGradient` is the identity forward with no gradient backward. It is checked as one factor of a product, plus a tape test showing it blocks the gradient.
- **Layers** (`layers/recurrent.ts`) are extension layers `rnn`, `lstm` and `gru`, with options `hidden` and, for `rnn` only, `window`.
  - They are built only from engine ops, one time step after another, so backpropagation through time is the tape's ordinary backward pass.
  - Parameter roles: W multiplies the input, U the previous hidden state, b is the bias. Gates are suffixed: LSTM f, i, g, o; GRU z, r, n.
  - h₀ = c₀ = 0. The step-1 terms that would multiply them are omitted rather than computed, giving identical values with no constant in the trace. The GRU's reset gate therefore first appears at step 2.
- **Truncation.** With window k, only the last k time steps' operations receive a gradient. The hidden state entering step t passes through `STOP_GRADIENT` when t ≤ T − k + 1. Window T is full BPTT.
- **NPM additions** (`kinds.ts`). New kinds:
  - `SELECT_STEP`, `GRAD_SELECT_STEP`, `ADD` (its gradient passes through, so no backward instruction), `MULTIPLY`, `GRAD_MULTIPLY`, `ONE_MINUS`, `GRAD_ONE_MINUS` and `STOP_GRADIENT`;
  - **`GRAD_SUM`.** When a value's gradient has several contributions, the emitter records them all and emits `GRAD_SUM`. Its operands are the contributions, and its result is their sum, added in the tape's order, so it equals the tape's gradient bit for bit.
    - **For a parameter** (`meta.param`, `meta.uses`), it is the per-example shared-weight accumulation across time steps. `GRAD_ACCUMULATE` then averages the examples' `GRAD_SUM`s.
    - **For a hidden state,** it is the sum of its uses: in an LSTM, four gates.
- **Time steps.** `EntryMeta.step` and `gate` are copied into every recurrent instruction's meta, forward and backward. Symbolic forms show the step. The nest path (Epoch → Batch → Sample → Phase → Layer) is unchanged; the time step is queryable metadata within the layer.
- **Grammar unchanged.** New kinds fall into the forward and backward categories. Feed-forward traces are byte-identical, checked by the trace-hash determinism tests.
- **Data.** `sequence` (seeded values in [−1, 1], shape [n, T, 1]; task `sum` or `first`, with classes balanced) and `barsAutoencode` (bar images flattened, targets equal to the inputs).
- **Explainers and learner glosses** cover every new kind (`src/explain/sequence.ts`), and the committed `schema.json` is regenerated.
- **Gate results** (`tests/unit/level4-recurrent-gate.test.ts`, `reports/level4-recurrent-gate.json`):
  - forward passes recomputed by hand at every step and gate, to 1e-12;
  - per-example gradients against TF.js `tf.grads` of the same cells: RNN 3.8e-8, LSTM 1.9e-8, GRU 2.6e-8 (float32);
  - `GRAD_SUM` equal to the tape's gradient exactly;
  - one recorded value referenced by every time step's use of a weight;
  - window 1 gives exactly the last-step contribution;
  - identical regeneration and checkpoint replay, and grammar conformance.
  - Gradcheck also covers whole RNN, LSTM and GRU layers.

## ADR-103 — 2026-11-27 — Level 4 Experiments 03–06: recurrent, BPTT, gated and autoencoder pages
- **Readers, not recomputation.** `rnnRecord` (forward and backward steps), `gatedRecord` (LSTM and GRU steps), `aeRecord` (latent codes) and `bpttProbes` (gradient sizes and truncation reach) read values from recorded instructions by `meta.step`, `meta.gate`, kind and operand references.
  - A page recomputes a relation only to show "checked here" beside the recorded value. Examples: hₜ = tanh(zₜ), ∂ℓ/∂zₜ = ∂ℓ/∂hₜ ⊙ (1 − hₜ²), cₜ = f ⊙ cₜ₋₁ + i ⊙ g, U's sum, and MSE.
- **Experiment 04's Part E uses engine probes** with U = s·I. The page reports what the record shows: vanishing for small U or saturated tanh, explosion for a large U with small inputs. It does not claim either always happens.
  - **Gradient clipping is not implemented in the engine,** and the page says so rather than imitating it.
- **Experiment 05.** One record exists at a time (the shared store), so Part C retrains as a GRU and says so. Part D offers three seeds because the ranking changes with the seed, and no architecture is declared better.
- **Experiment 06.** The latent space is plotted with the classes marked "for you". Distances within and between classes are measured on the page, not assumed. A larger code was not always better (4 numbers 0.051 against 3 numbers 0.029), so the text says so.
- **Determinism across JavaScript engines.** The engine is deterministic within one runtime: same seed, same trace, checked by the determinism and replay tests. However, `Math.tanh`, `Math.exp` and `Math.log` differ in the last bit between Node's V8 (12.4) and Chromium's V8 (153).
  - A training run near an unstable point amplifies the difference. Experiment 05's plain recurrent comparison ends at 0.120 in Node and 0.869 in Chromium.
  - Tests therefore assert such runs only in the runtime that produced them, or not at all, and the page claims no fixed outcome.
- **The explorer's parameter picker names recurrent roles:** input weights W, recurrent weights U, biases b, and the gate for LSTM and GRU.

## ADR-104 — 2026-11-29 — Level 1 Orientation: approved AI, ML and DL definitions
- **Wording.** The three definitions are the approved text, verbatim (`tests/unit/orientation.test.ts` checks each word). Each is split into its meaning and its example ("For example, …"), which sits in a shaded block below. The central idea is in bold: AI, *perform tasks that are typically associated with human intelligence*; ML, *learn patterns from examples*; DL, *neural networks made up of multiple layers to learn complex patterns*.
- **Diagram kept.** The nested regions are unchanged. Each definition's left edge takes its region's colour and line style (grey AI, blue ML, dashed purple DL), so text and picture point at each other. The DL label now reads "multiple layers", matching the definition.
- **Guarding the subset reading.** A one-sentence caption under the diagram says that some AI follows rules written by people instead of learning from examples, and that some machine learning does not use deep neural networks. Without it, the nesting could be read as "all AI is ML". No other theory, quiz or objective was added. Neurons, weights, activations, loss and training are left to Experiments 01–05.
- **Scope.** Only `Orientation.tsx` and new `lv-or-*` rules at the end of `learn.css` changed. The term headings keep their previous 1.1rem size (the new rule needed `.lv-root` specificity to override the shared h2 size).

## ADR-105 — 2026-11-29 — Level 1 Experiment 01 (Inside a Neuron) refined for beginners
- **Engine and trace unchanged.** The same probe (`neuronProbe`: the learner's inputs, then (x₁, 0) and (0, x₂)) re-runs on every change of an input, weight, bias or activation. It is cached by its exact specification, so a cache hit is the engine's own result for identical settings, never a stale one. The diagram, the two stage results, the graph, "Show the calculation" and the explore explanations all read that one run. The badge now reads "Live engine calculation · N steps recorded", where N is that run's record length.
  - The written calculation (`src/learn/level1/exp01/calc.tsx`) only formats engine values: each product is the engine's weighted sum of a single-input run, and z and a are the engine's.
  - Step is still the step rule applied to the engine's z (ADR-081), and the page says so wherever Step's output is shown.
- **Beginner notation.** z = (x₁ × w₁) + (x₂ × w₂) + b and a = f(z). Sigmoid is written f(z) = 1 / (1 + e^(−z)) and Step as "1 when z ≥ 0, and 0 when z < 0". The Σ-notation MathNote was removed. Values show two decimals, or four when a typed value needs them. A Sigmoid output too small for three decimals reads 0.000 with "very close to 0, but not exactly 0" instead of e-notation, and Step's output is a whole number.
- **Step and Sigmoid only.** ReLU and Tanh were removed from the picker, the tour, the live question and the explore activity (Activity 5 is now "Step against Sigmoid"). They are mentioned once, in an optional disclosure that points to Experiment 03. The engine keeps them, and `ActivationGraph` still supports them.
- **Diagram.** It is a new component, `NeuronExplainer`, because Level 2 Experiment 01 keeps the plain `NeuronDiagram`.
  - Labels are larger, and a narrower layout below 600 px keeps them readable on phones.
  - Every part explains itself on hover, keyboard focus or click/tap. A row of part buttons does the same, so no explanation needs hover. Explanations use the brief's text.
  - The two stage cards beneath ("Before activation: weighted sum z" and "After activation: neuron output a") replace the separate result card. They carry the live combine calculation and a = f(z) with the selected rule.
  - On phones the controls follow the diagram, before the graph.
- **Shared components: opt-in only.**
  - `ExperimentLayout` gained `intro` (replaces the lede), `explain` (challenge explanations) and per-experiment objective headings.
  - `Challenge` gained `hints`, `startedOn` and `reflection`. A challenge without hints renders exactly as before ("Not tried yet" / "Tried").
  - The larger sliders (22 px thumb, 44 px hit area, hover/active/focus states) are scoped by `.lv-sliders-lg`. All `lv-n1-*` styles are Experiment 01's.
  - `ActivationGraph` (used only here) pins a z beyond its ±10 window to the edge and says so. That case is reachable now, because the ranges are −5 to 5 and z can reach ±30.
- **Exploration progress means the intended interaction.**
  - Raise one input: x₂ increases while w₂ < 0.
  - Silence a connection: an input moves while its weight is 0.
  - Flip a weight: + to −, tracked through 0 by each weight's last non-zero sign.
  - Push with the bias: a bias change under Step takes the output from 0 to 1.
  - Step against Sigmoid: the activation is switched while z < 0.
  - Each has a separate "started" signal for "In progress".
- **Vocabulary.** The brief requires "threshold" (Step) and "nonlinear" (why activation functions are needed) in Experiment 01, although Level 1 otherwise introduces them in Experiments 02 and 03. The vocabulary test allows exactly those two words on Experiment 01, and says why.

## ADR-106 — 2026-11-29 — Level 1 Experiment 02 (Perceptrons and Logic Gates) refined
- **Threshold convention, end to end.** Output 1 when z ≥ 0, so z = 0 gives 1. This holds in the step rule, the grid shading (the region is drawn where the grid value reaches level 0), the table, the row explanations and the live question. It is tested at z = 0 exactly.
- **Engine values only.**
  - Each row's z comes from the probe over the gate's inputs.
  - Each row's products x × w come from a second probe of single-input runs, as in Experiment 01.
  - The shading comes from the engine's evaluation grid.
  - The table, graph, score, row explanations, change feedback, explore explanations and live question all read these runs.
- **The decision boundary chart.** `DecisionBoundary` gained opt-in `annotate` (point labels, region labels placed clear of the points and inside the plot, point tooltips, larger axis names), `onPick`/`selected` (points as buttons that open their truth-table row) and `onHover`. Other pages are unchanged. The legend says in words which encoding is the target (shape) and which is the prediction (shading and ring).
- **Feedback for each change.** The note matches the change: bias, one weight, or both weights in a row (or the one-setting button). It also lists which input combinations changed output. It does not appear before the first change.
- **NOT is one-dimensional.** The existing number line is kept, with a single input x and one weight w. The controls say there is no x₂ or w₂, and the table has one input column. Gate choice keeps the settings; it never sets weights. Only "Show me one setting that works" does, and that does not count as building the gate (`built:<gate>` fires only for slider-made solutions).
- **XOR.** The attempt counter and best score are kept. Opening XOR counts the setting on screen as attempt 1. The approved explanation, and the statement that 3 of 4 is the expected result, appear only after five different settings.
- **Exploration.**
  - Build OR: explored on OR built by hand.
  - Build NOT: explored on NOT built by hand.
  - Turn the line: explored when one weight changes with the bias fixed, the boundary's direction changes, and the boundary is in view.
  - Fight XOR: explored after five settings; 4 of 4 is never required.
- **Knowledge check.** Every wrong option's feedback now also says why the right answer is right. The live prediction states the rule, the settings and the input, and its feedback works the calculation step by step.
- **Ranges.** Weights and bias are −5 to 5 in steps of 0.1, with the large sliders of ADR-105.

## ADR-107 — 2026-11-29 — Level 1 Experiment 03 (Linear vs Nonlinear Transformations) refined
- **The network was checked first.** Part 4 has hidden weights all 1, hidden biases (0, −1), output weights (1, −2) and output bias −0.5. So hidden = (s, s − 1) with s = x₁ + x₂, and z = hidden 1 − 2 × hidden 2 − 0.5.
  - **With ReLU:** the hidden points are (0, 0), (1, 0), (1, 0) and (2, 1), giving z = −0.5, 0.5, 0.5 and −0.5, so 4 of 4.
  - **Without an activation:** z = −(x₁ + x₂) + 1.5, so (0, 0) gives 1 and the network gets 3 of 4.
  - `tests/unit/level1-exp03.test.ts` asserts every one of these values from the engine.
- **Equations are the engine's layout.** A layer computes x′ = (x₁ × W[0]) + (x₂ × W[2]) + b[0] and y′ = (x₁ × W[1]) + (x₂ × W[3]) + b[1]. Part 1 shows the general rule and the live equations; Part 1's controls are grouped by output row.
- **The formula behind Part 2** is now written in the engine's row-vector form: f(x) = (x W₁ + b₁) W₂ + b₂ = x (W₁W₂) + (b₁W₂ + b₂). The old column form, with W₂W₁, described the transpose. The unit test checks that the equivalent layer equals W₁W₂ and b₁W₂ + b₂.
- **Part 2's match.** The equivalent layer is compared on all points and grid lines. A difference below 10⁻⁹ is reported as "match within numerical precision", and no raw e-notation is shown.
- **Preset descriptions** state the actual numbers: ×1.6 / ×0.6 stretch, 30° turn, sideways shear of 0.8 × height, mirror across the vertical axis, and a shift of (0.8, −0.6). A unit test checks each one.
- **Affine versus linear.** The pages say "linear" in the accessible text. The distinction is made in the Part 1 term tooltip, in Part 2's main text ("linear or affine") and in the mathematical explanation.
- **Part 3** states that 4 of 4 is impossible. After the first change it shows the approved feedback, and "Try once more" is gone.
- **Part 4.**
  - The approved explanations are shown for each activation, with the ReLU rule.
  - Both graphs label points by their original input and highlight the same example on hover or choice. When ReLU puts (0, 1) and (1, 0) on one spot, their labels are stacked.
  - An output-neuron panel and "Show the calculation" use the engine's hidden values, pre-activation sums and products.
- **Exploration.**
  - Squash the plane: explored when the two weight rows become proportional, so the points lie on a line.
  - Compose two layers: explored when two different presets are combined.
  - Look inside: explored when, with ReLU on, a point is inspected or the calculation opened.
  - Break the solution: explored when, with ReLU on, a hidden-bias change changes the number classified correctly.
- **`TransformPlot`** (used only here) got darker axes, tick labels, named axes, a visible title, and clip ids from `useId`, since titles can repeat.
- **Shared helper.** A negative value added as a term is written "+ (−0.70)" in Experiments 01–03 (`plus` in `exp01/calc.tsx`).

## ADR-108 — 2026-11-29 — Level 1 Experiment 04 (Multilayer Perceptron) redesigned beginner-first
- **Audit first: the engine is sound.** The page's default is 2 → 4 → 1 (tanh hidden, sigmoid output), cross-entropy, SGD with learning rate 1, batch size 2, 150 epochs and seed 3, which is 17 parameters.
  - **The default learns.** On the engine the loss goes from 0.680 to 0.0094, with 4 of 4 correct. All of seeds 1–10 reach 4 of 4.
  - **The reported 50% run.** It matches settings changed from the default (83 parameters = 2 → 6 → 8 → 1, at learning rate 10). Learning rate 10 saturates the sigmoid output for every architecture tried: the loss sticks at 8.059 = −ln(10⁻⁷) ÷ 2, meaning two confident wrong answers clipped at 10⁻⁷, so 2 of 4. Only the step size causes this; there is no gradient, loss or update bug.
  - **Batches and shuffling.** Updates per epoch equal 4 ÷ batch size, every update changes every parameter, and the order is shuffled each epoch.
  - **The record** holds the forward and backward passes and every update. `tests/unit/level1-exp04.test.ts` asserts all of these facts.
- **Order of the page.** The page shows a concrete picture first, then the idea in plain words, then the term, then the real calculation, then experimenting:
  - **Key Ideas:** an illustrated, colour-coded network with a stepped flow, and a real untrained prediction for (0, 1). The engine gives 0.63; the brief's 0.38 was illustrative, and the page shows the real value.
  - **Part 1:** the recommended network explained layer by layer, each connection's real starting weight, one hidden neuron's calculation, and the parameter arithmetic per layer. "Change the network" offers the options, the activations explained, and the note that the output always uses Sigmoid.
  - **Part 2:** one genuine training step on (0, 1) at the learner's learning rate (`oneStep` records it through `TraceStore.generate`): prediction, comparison, cross-entropy loss, backward pass and update before → step → after, then the new prediction. "Gradient", "backpropagation" and "gradient descent" are introduced at that point. Then:
    - the loss demo, showing squared error and cross-entropy as different engine-computed losses;
    - real full-batch steps at learning rates 0.1, 1 and 10;
    - an epoch, played out;
    - batches and their update counts.
  - **Part 3:** the three-run learning-rate comparison (same seed, loss, data and batch size), with each curve explained from its recorded values; the settings with descriptions and recommended values; the epoch flow (batch → update → … → epoch complete).
  - **Part 4:** the progress chart explained, then the trained network's four predictions, then the record introduced at three levels (epoch; batch and example; individual calculations).
- **Learning-rate steps use the full batch.** A single-example step raised the average loss at every learning rate, which would have contradicted "suitable", so the comparison uses real full-batch steps. From an average loss of 0.718: 0.1 gives 0.680 after 20 steps, 1 gives 0.602, and 10 gives 7.838.
- **The final result is exact.** The per-epoch evaluation records no per-example predictions. The final predictions are therefore an engine probe with the parameters from the record's last updates, and their mean cross-entropy equals the recorded final loss (tested to 10⁻¹⁰).
- **Shared explorer: opt-in only.** `TraceWording` gained optional `detailLabels`, `stepWords`, `positionLabel` and `explain`, and `TraceExplorer` gained an optional `aside` slot. Experiment 04 passes `EXP04_WORDING`:
  - learner labels: "Individual calculations", "Position in the training record";
  - the gradient named;
  - for each calculation, "What is happening / Why / Inputs / Calculation / Result / Used next", read from the record, with the raw instruction under "Advanced";
  - `TraceNetwork` beside the detail panel, highlighting the layer, neurons, connections or biases of the current step.

  Other pages keep their wording, and Levels 2–4 are unchanged.
- **Colours** (Experiment 04 only): inputs blue, hidden purple, output light grey, weights and biases amber, loss red, correct green. Experiments 01–03 keep purple for weights.
- **Vocabulary.** "Gradient" and "backpropagation" are now introduced at Experiment 04 in `LEVEL1_TERMS`, as the brief asks. "Chain rule" and "derivative" remain later terms.
- **Exploration.** Each activity completes on its intended result, not on a control:
  - Too small a network: both a 1-neuron and the recommended network have been trained.
  - Too large a step: a run at learning rate 10 has been trained.
  - One example at a time: with a batch-size-1 run, an epoch has been opened.
  - Watch a weight change: the followed weight's update has been reached.
  - Down to the operations: at the individual-calculation level, a forward, backward or update step has been reached.
- **Assessment.** The fixed questions cover epoch, learning rate (as a curve scenario), loss, reading a loss curve and the training loop. The live questions cover updates per epoch and the learner's own run.
  - Every distractor's feedback explains the right answer.
  - `docs/LEVEL1-EXP04-ASSESSMENT.md` maps objectives to questions and gives equivalent variants for a separate pre-test and post-test.
  - The optional reflection is not stored or sent.

## ADR-109 — 2026-11-29 — Level 1 Experiment 03, Stage 2: correctness fixes M1–M4 (audit: reports/LEVEL1-EXP03-AUDIT.md)
- **M1, the written calculation adds up.** Part 4's output panel, "Show the calculation", the live question's feedback and the explore explanations now print each example's numbers at one precision: the fewest decimals, from 2 to 6, at which every number of that example's calculation is exact (`precisionFor`).
  - The operands shown therefore reproduce the results shown. If 6 decimals are not enough, the line uses "≈" and says the values are rounded.
  - Numbers are printed with `fixed`, never in scientific notation.
  - The decision sentence comes from `thresholdWords`, which states the side of 0 and the output for the rule "1 when z ≥ 0":
    - exactly 0 reaches the threshold;
    - |z| < 0.01 reads "slightly below/above 0 (by …)";
    - a value too small to show is called "a tiny amount below/above 0".
  - The output panel adds that note whenever |z| < 0.01.
  - The audit's case, hidden bias 1 = 0.499, now reads "0.499 + 0.000 + (−0.500) = −0.001 … slightly below 0 (by 0.001), so the output is 0". It used to read "0.50 + (0.00) + (−0.5) = −1.0e-3" next to "4 of 4".
  - The engine and its results are unchanged: this was a presentation defect.
- **Shared formatting.** `digitsFor` and `plus` moved to `src/learn/format.ts` unchanged and are re-exported from `level1/exp01/calc.tsx`, so Experiments 01 and 02 behave exactly as before (tested). `precisionFor`, `fixed`, `plusFixed` and `thresholdWords` are new in `format.ts`. Part 1's live equations also use `precisionFor`; the default display is unchanged at two decimals.
- **M2, the explanation follows the data.** `hiddenStory` compares the engine's hidden points with and without ReLU and names exactly the examples that moved, with both positions. At the default biases: "ReLU moves (0, 0) from (0, −1) to (0, 0)". It also names the examples that share a spot, and whether the output line separates the classes. Without an activation, it states the order of the classes along the line. The incorrect "(1, 1) moves away" is gone. Tests cover 30 ReLU bias settings.
- **M3, no point leaves the hidden-space plot.** `hiddenFrame` keeps the default view (−0.6 … 2.4). When a hidden point would come within 0.4 of an edge, the view grows outward in whole steps, only as far as needed, and stays square so the output line keeps its true slope. Within a step it does not change, so small bias changes do not re-zoom. This is done in Experiment 03's own grid request; `DecisionBoundary` is unchanged for every other page. Tested for 48 bias and activation settings, and in the browser at hidden bias 1 = 2.
- **M4.** Part 3's best score moved from a state update during render into an effect; its behaviour is unchanged.

## ADR-110 — 2026-11-29 — Level 1 Experiment 03, Stage 3: slider visibility and control layout
- **Principle.** A learner can change a value and see what it changes without searching for the control or scrolling away from the graph.
  - Layout only: no parameter, range, step, state, engine probe or graph calculation changed.
  - Layout decisions follow the brief's priority: graph readability, then control discoverability and accessibility, then immediate feedback, then use of space.
- **Revision within Stage 3 (requirement 9, "preserve visualization readability").** The first version put the controls in a third column beside the graphs. That squeezed Part 1's and Part 4's graphs to about 280–385 px; before Stage 3 they were 434–512 px.
  - It was replaced by full-width graphs with their controls directly beneath them.
  - Part 3 keeps its side-by-side layout, where the graph stays the wider column (574 px at 1440).
- **Part 1.** The six sliders are always visible; the collapsed "Set the weights and biases yourself" section is gone.
  - Before | After graphs sit side by side at full width.
  - Beneath them are two rows that read like their equations, each labelled with its coordinate, direction and graph:
    - x′ = weight x₁ → x′ | weight x₂ → x′ | bias x′, with a left bar and "↔ · moves points left or right in the “After” graph";
    - y′ = weight x₁ → y′ | weight x₂ → y′ | bias y′, with a top bar and "↕ · moves points up or down".
  - At 600–759 px the two rows sit side by side, one slider per line.
- **Part 3.** The graph sits beside its sliders (1.25 : 1); the legend follows the group.
  - Stacked tablets: the graph's height is capped, so all three sliders fit beneath it on one screen.
- **Part 4.** A "Hidden layer settings" panel holds the activation choice and its short explanation, hidden bias 1 and hidden bias 2.
  - Each slider says what it moves: "moves points left or right ↔ in the hidden-space graph", plus "(a value below 0 stays at 0)" under ReLU.
  - From 1000 px: the input and hidden-space graphs sit side by side at full width, with the panel directly beneath both.
  - Below 1000 px: one column in DOM order, input graph, panel, hidden-space graph. The panel touches both graphs, and its bias sliders are its last item, directly above the graph they move.
  - At 768 px, side by side would have made these labelled graphs 310 px; stacked they are 534 px.
  - The collapsed "Change the hidden biases" section is gone (capability-removed entry: the same data-controls).
  - The approved hidden-space explanation follows the group, prefixed "In the hidden-space graph:".
  - Both graphs use the 320 viewBox.
- **Graph size rule (≥ 600 px wide).** Parts 1 and 4: each graph is as wide as its column allows, at most `100vh − 490px` and at least 340 px where the column has room. A graph and its controls therefore fit on one screen without shrinking it: 410 px at 1440×900 and 340 px at 1024×768. At 768×1024, Part 4 is 534 px and Part 1 is 310 px per graph, kept side by side for the before/after comparison and carrying no small labels. Part 3 stacked: at most `100vh − 560px` (464 px at 768×1024).
- **Phones (< 600 px).** One column, each graph first and its controls straight after.
  - On phones at least 700 px tall, Part 1's "After" graph and Part 3's graph stick just below the sticky site header while their sliders scroll beneath.
  - A spacer of the graph's height ends each group, so no slider is ever left under its graph.
  - `useStickyGraph` measures the header's and the graph's heights with a ResizeObserver.
- **Shared slider styling (opt-in).** `ValueSlider` sets a `--lv-fill` percentage on its range input.
  - Only inside a `.lv-sliders-fill` group does it draw the track up to the value in the control's role colour, and show a larger number field (40 px tall, 1rem, semibold).
  - Other pages keep `.lv-sliders-lg`, which already gives a 22 px thumb, 6 px track, 44 px hit area and focus ring, and look unchanged.
- **Validated in the browser.** `tests/e2e/level1-exp03-layout.spec.ts` and `scripts/exp03-layout-shots.ts` run at 1440×900, 1024×768, 768×1024, 390×844 and 320×568. They check:
  - graph size;
  - that every control is visible, and within 600 px of its graph from 600 px up;
  - that one arrow key visibly changes the graph while the whole control, value included, and at least half of the graph are on screen together (every screen except 320×568, where the site's 200 px header leaves 368 px);
  - number fields that are not clipped, 44 px sliders, and no horizontal overflow.
  - Screenshots, including the learner's view after a slider change, are in `reports/screenshots/exp03-stage3/`. The report is `reports/LEVEL1-EXP03-STAGE3.md`.

## ADR-111 — 2026-11-29 — Level 1 Experiment 03, Stage 4: every visualisation answers the three questions
- **The standard (Stage 1 audit, C.1).** Every visualisation must answer three questions:
  - **A. What am I looking at?** Named elements, explained in words.
  - **B. What can I interact with?** A visible affordance, reachable by mouse, touch and keyboard, never hover-only.
  - **C. What changed?** Immediate visual feedback, plus a sentence derived from the engine's state before and after the change.
  - Scope D1–D3, C3 (the follow-one-point part) and F1–F3. Stage 5 work (Part 4's guided steps and animation, Part 2's arrows and overlay) is not included.
- **Shared, opt-in pieces.**
  - `components/explain.tsx`: `useExplainable` (the part pointed at wins over the one chosen) and `ExplainParts` (a row of part buttons plus an explanation strip; class names are parameters).
    - Extracted from Experiment 01's neuron diagram, which now uses it. Its markup, classes, `data-control` ids, wording and behaviour are unchanged, and Experiment 01's own tests pass unmodified.
  - `changes.ts`: `useChangeBaseline` keeps the engine's state from just before the learner's current change.
    - A drag of one slider counts as one change, measured from where it started.
    - A different control, a new choice, or a pause of more than 1.5 s starts a new change.
  - `TransformPlot` gains opt-in props:
    - `onPick` / `onHover` / `selected`: points become buttons, with a 14 px hit area, a focus ring, Enter or Space, and a name in words.
    - `trails`: each point's position before the last change, as a faint ring and a dotted line.
    - `ghost`: a faint dashed grid underneath.
    - Without these props, the markup is unchanged; non-pickable points render through a fragment.
  - `DecisionBoundary` gains opt-in props:
    - `previous`: the boundary before the change as a dashed line (drawn only when the frame is the same) and each point's old position with a trail.
    - `explaining`: the explained part is emphasised. Axis labels get a class only when this prop is passed.
    - Pages that don't pass these props are unchanged.
- **Experiment 03.**
  - **Part 1.**
    - **A:** every point is named ("Circle point 5, at (0.70, 0.90)"). The "After" graph shows the original grid faintly, with a one-line key.
    - **B:** click, tap or Tab and Enter choose the point to follow; it is ringed in both graphs. The layer box writes out that point's own calculation, e.g. "x′ = (0.70 × 1.00) + (0.90 × 0.80) + 0.00 = 0.70 + 0.72 + 0.00 = 1.42". The products come from engine runs with one input at a time; the result comes from the engine run with both inputs; precision is set by `precisionFor`.
    - **C:** "What changed" comes from the engine's points before and after (`moveNote`). It classifies the change as a shift (with amount and direction), a sideways-only or up-or-down-only change (with the range of distances), or a change of shape, and gives where the ringed point went. Faint rings show the old positions.
  - **Part 2.** One point is followed through every plot; any plot's points can be chosen.
    - A note traces its path: "(1.30, 0.50) → Layer 1 → (0.88, 1.08) → Layer 2 → (−0.88, 1.08)".
    - After a new layer choice, the note says where the point now ends instead, and the affected plots show the old positions.
  - **Part 3.**
    - The boundary before the change stays visible as a dashed grey line, with a fixed key under the graph.
    - The feedback adds "What changed" from the engine's rows (`flipNote`): which points changed side, whether that is right or wrong for XOR, and the score before and after. Otherwise it says no point changed side.
    - The approved sentence is kept.
  - **Part 4.**
    - **A:** each graph has part chips:
      - input graph: The four points, Decision boundary, Shading, Rings and marks;
      - hidden graph: Axes, The four points, Output neuron's line, Shading, Rings and marks.
      - Pointing at, tapping or Tab-and-Enter on a chip explains that part and emphasises it in the graph.
      - D3: the hidden graph's caption names its axes ("Across: hidden neuron 1's output (hidden 1). Up: hidden neuron 2's output (hidden 2)"). Longer axis labels would collide with the region label, so the labels stay short.
    - **B:** points keep their existing pick, hover and keyboard behaviour, with a hint in the chip strip.
    - **C:** `xorChangeNote` names the control, which examples moved in hidden space (from → to), which outputs changed, and the score. Under ReLU, if nothing moved, it says the neuron's values below 0 stay at 0. The input graph shows the old boundary dashed, and the hidden graph shows the old positions and old line.
- **Layout (requirement 9).** Nothing new may push a graph or a slider while it is being used:
  - The keys under the graphs are always shown, so their height is fixed.
  - Part 1's key is shortened to one line, and its graph cards are slightly tighter (padding 16 px).
  - Part 4's note sits inside the settings panel beneath the graphs on desktop, and beneath the hidden-space graph below 1000 px. There is one copy per layout, hidden by CSS.
  - The Stage 3 measurements still hold: graph sizes, distances, and the graph and its control on screen together at every size except 320×568.
- **Positions in notes** use two decimals (`pt2`). They are for reading off a graph, not operands of a sum. Written calculations keep `precisionFor`, so their operands add up.
- **Tests.**
  - `tests/unit/level1-exp03-stage4.test.ts` (28 tests): every note against engine rows; the followed point's calculation adds up and matches the engine for every preset.
  - `tests/e2e/level1-exp03-stage4.spec.ts` (11 tests): A, B and C for Parts 1–4, including touch at 390 px.
  - `level1-exp03-layout.spec.ts`: its point-centre helper now finds markers through `data-point`. The earlier selector found no markers in the Part 4 chart, so that check had passed without checking anything. It now asserts that 8 (Part 1) and 4 (Part 4) markers were measured, and uses bias values that keep the hidden-space frame fixed.
  - Screenshots are in `reports/screenshots/exp03-stage4/`; the report is `reports/LEVEL1-EXP03-STAGE4.md`.

## ADR-112 — 2026-11-30 — Level 1 Experiment 03, Stage 5: the Part 4 story and Part 2's composition
- **Scope (Stage 1 audit, items C1, C2, C5, R1).**
  - Part 4: a guided three-step comparison with the points moving between their two calculated positions.
  - Part 2: what connects the plots, plus an overlay of the single layer on Layer 2.
  - Part 1: one affine sentence.
  - A compact linked line for narrow screens.
- **Part 4 walk-through ("Walk through it in three steps").**
  - **Where it sits:** above the graphs, as three step buttons and an `aria-live` text.
  - **What the steps do:** each step sets the real activation, so every view follows: graphs, output panel, calculation and questions.
    - Step 1: no activation.
    - Step 2: ReLU.
    - Step 3: ReLU, with "Output neuron’s line" explained and emphasised.
  - **Where the texts come from (`walkSteps`):** two engine runs at the learner's hidden biases, one with no activation and one with ReLU. Nothing is assumed about the result.
    - Step 1 places every example and reuses `hiddenStory`.
    - Step 2 names exactly the points ReLU moves ("(0, 0) moves from (0, −1) to (0, 0); the other three stay where they were"), or says that no hidden value is negative.
    - Step 3 lists each side of the line, gives the score, and says "That is XOR" or which examples are on the wrong side.
  - **Using any other Part 4 control ends the walk.**
- **The movement.**
  - `useTween` draws the points from the first engine result to the second over 0.9 s (eased). Only the two ends are calculated; the step text says the positions in between are drawn only to show the movement. No probe runs per frame.
  - With `prefers-reduced-motion: reduce` it does not animate: the points appear at their new places at once.
  - On a narrow screen, step 2 first scrolls the hidden-space graph into view (instantly under reduced motion), then plays.
- **One frame during the walk.**
  - While walking, the hidden-space frame also fits the other activation's points (`xorNetRun(s, frameFrom)`), so both share one set of axes and the movement does not change scale.
  - Outside the walk the frame is Stage 2's (ADR-109), and its default view is unchanged.
- **Linked line (R1).** Below 1000 px, where the two graphs are stacked, each graph card shows the followed example's whole path: "Followed: input (0, 1) → hidden (1, 0) → output 1 ✓". It is hidden from 1000 px, where the graphs sit side by side.
- **Part 2 (C3).**
  - Plots ② and ③ open with what connects them to the previous plot ("① → Layer 1 (Turn) → ②") and that layer's two equations (`layerEquations`, broken after the first term so a narrow card never splits a bracket). Plot ① opens with "Start: no layer yet". The three headers have one height.
  - After "Find the single layer", a checkbox lays the single layer's result over ③: dashed rings (`TransformPlot` opt-in `overlay`) and its grid dashed (`ghost`). A key derived from `maxDiff` says that every ring sits exactly on a Layer 2 point, or by how much they differ.
  - A new layer choice clears the overlay.
- **Part 1 (C2).** The Shift preset, the only preset with non-zero biases, adds one sentence: "Strictly, adding a bias makes a layer an affine transformation; we keep saying “linear layer”, as most people do." No other new terms.
- **Layout (requirement 9).**
  - The walk text keeps a steady height on desktops and tablets (6.6em, enough for every step), so changing step does not move the graphs.
  - On phones the reserved height is 11em. Longer texts can grow it, but only when a step button is pressed, never while a slider is dragged.
  - The Stage 3 and Stage 4 layout checks pass unchanged.
- **Tests.**
  - Unit, `tests/unit/level1-exp03-stage5.test.ts`: the walk texts against the engine rows at the defaults and at 16 bias settings (moved points, sides, score, wrong side); the no-negative case; the shared frame; the single affine sentence.
  - Browser, `tests/e2e/level1-exp03-stage5.spec.ts`:
    - the step-through, with sampled positions strictly between start and end during step 2;
    - reduced motion;
    - leaving the walk;
    - the phone linked line and scroll into view;
    - Part 2 links and the overlay coincidence (ring centres within 0.5 px of the points);
    - the affine sentence;
    - an axe audit of the new states in both themes.
  - Screenshots are in `reports/screenshots/exp03-stage5/`; the report is `reports/LEVEL1-EXP03-STAGE5.md`.

## ADR-113 — 2026-11-30 — Level 1 Experiment 03, Stage 6: the learner reads what the numbers are; the provenance is one click away
- **Principle (Stage 1 audit, L1–L6).** The always-visible text says what a number is ("Calculated from your settings"). How it was computed (DL-VizLab's own engine, read back from its record, the step count) stays available on demand. The provenance is a core value of the project and is never removed.
- **`EngineBadge` gains two opt-in props.**
  - `learner` (the plain label) and an optional `how` sentence.
  - With `learner`, it renders the label plus a native `<details>` "How this was computed". The disclosure holds the provenance and "N steps recorded", and is keyboard, mouse and touch operable.
  - The wrapper is a `div` (displayed inline), because a `<details>` may not sit inside a `<span>`.
  - Without `learner`, the markup is byte-for-byte what it was. A unit test compares it with the output captured before this change.
  - None of the 27 files that use the badge change, except Experiment 03.
- **Experiment 03 wording.**
  - L1: both "Live engine calculation · N steps recorded" badges become "Calculated from your settings" with "How this was computed".
  - L2: "The layer the engine is running now:" becomes "Your layer’s equations:".
  - L3: "The engine ran both versions on all 8 points and every grid line." becomes "Both versions put all 8 points and every grid line in the same final positions." The provenance moves into "How it was found" ("both versions were calculated by the engine on all 8 points and every grid line, and compared").
  - L4: the live question's "The engine’s run with these settings:" becomes "With these settings:".
  - L5: the four "The engine could not run this setting." become "This setting cannot be calculated."
  - Also: the Part 1 hint "The engine moves every point…" becomes "The layer moves every point…" (level data), and "as the engine stores it" becomes "as the computer stores it" (mathematical explanation).
- **Vocabulary tests.** Level 1's "every page marks engine values" also accepts "Calculated from your settings". The provenance sentence still contains "computed by the engine", so the rule's intent holds.
- **Inventory (L6).**
  - `scripts/engine-phrase-inventory.ts` writes `reports/ENGINE-PHRASE-INVENTORY.md`.
  - It lists 154 learner-visible engine phrases in Levels 1–4 and the shared components: 25 in Level 1, 58 in Level 2, 18 in Level 3, 42 in Level 4, 11 shared.
  - Each has a classification (badge, header, error title, prose, keep because the computation is the topic, keep as provenance, review) and a proposed replacement.
  - Nothing outside Experiment 03 is changed. The roll-out goes shared components first (opt-in), then Level 1, 2, 3, 4, one commit per level, each only after approval.
- **Tests.**
  - `tests/unit/level1-exp03-stage6.test.ts`: no developer phrasing in Experiment 03's visible text (closed disclosures aside); the label and the provenance present; the plan's sentences; the unchanged badge markup.
  - `tests/e2e/level1-exp03-stage6.spec.ts`: "How this was computed" opens by keyboard and shows the provenance and steps; no developer phrasing in the rendered page's visible text; Experiment 01 keeps its label.

## ADR-114 — 2026-11-30 — Level 1 Experiment 03, Stage 7: validation, and the interaction standard written down
- **Review.** Every Experiment 03 visualisation was reviewed against the three-question standard, with the test that checks each claim: Part 1's Before and After graphs, Part 2's plots, Part 3's chart, Part 4's input-space and hidden-space graphs, and the output panel. All answer A (what am I looking at), B (what can I interact with) and C (what changed). The write-up is `reports/LEVEL1-EXP03-FINAL.md`.
- **Screenshots and checks.** `scripts/exp03-final-shots.ts` captures every part at 1440 × 900, 1024 × 768, 768 × 1024, 390 × 844 and 320 × 568, in light and dark (40 screenshots), and at each of the ten sizes and themes runs axe (WCAG 2.1 AA) and a horizontal-overflow check. Result: no violations and no overflow anywhere (`reports/screenshots/exp03-final/final-checks.json`).
- **The standard is written down.** `docs/DESIGN-SCOPE.md` now holds the interaction standard and a seven-item checklist for every new or revised visualisation:
  - named elements;
  - mouse, touch and keyboard;
  - state-derived and tested explanations;
  - controls within one screen, without shrinking the graph;
  - numbers that add up;
  - animation only between calculated results, respecting reduced motion;
  - what a number is, always visible, with how one click away.
- **Accepted deviations** are listed with reasons in the final report:
  - the 320 × 568 phone, because of the site header;
  - Part 1's fixed "After" frame;
  - the walk-through text growing on phones;
  - four decimals in the Turn equivalent layer;
  - Part 3's line cannot be dragged;
  - the wording roll-out to other levels is pending approval;
  - Experiment 02's own change logic.
- **No source change in this stage.** The full regression ran from a clean build (the `dist` folder deleted first).

## ADR-115 — 2026-11-30 — The learning interface stripped to the Orientation and Experiment 01, ahead of a UI redesign
- **Decision (requested).**
  - The level system is removed from the home page and the navigation.
  - Only the Orientation (shown as Experiment 0) and Level 1 Experiment 01 stay reachable.
  - Every other learning page is made inaccessible: the levels overview, the level pages, Level 1 Experiments 02–04, the Level 1 assessment, and all Level 2–4 experiments.
  - After the redesign, an audit decides which recurring UI elements to keep and removes the rest.
- **Backup.** The complete application, at `0454081`, is in the private repository `2GOVINDHR2/DL-viz-temp` (branches `main` and `claude/exciting-heisenberg-weq2n6`).
- **One switch.**
  - `src/learn/available.ts` holds the allow-list (`AVAILABLE_EXPERIMENTS`, `isAvailable`). The router, the navigation, the breadcrumbs and the experiment pager all read it.
  - A page outside it answers "This page is not available" (title "Not available · DL-VizLab"), with links to the Orientation, Experiment 01 and Home. An unknown address is still "Page not found".
  - Bringing a page back means adding it to the list.
- **Code kept, not reachable.** The hidden pages' code stays in the repository for the audit. Unit tests that render those components directly keep passing, so the code doesn't rot before the audit.
- **What the learner sees.**
  - The navigation: Home · Orientation · Experiment 01 · Theme.
  - Home: "Start with the Orientation →" and "Experiment 01 · Inside a Neuron".
  - The Orientation's kicker: "Experiment 0 · Orientation"; its pager goes back to Home.
  - Experiment 01's kicker: "Experiment 01". Its pager: back to the Orientation, "Home →" onwards (`LEVEL_1.open` is the allow-list, and `after` is Home).
  - Breadcrumbs: Home › Orientation and Home › Experiment 01; no levels anywhere.
- **Tests follow the allow-list (`tests/e2e/stripped.ts`).**
  - `REACHABLE` mirrors the allow-list.
  - The 22 single-page specs of hidden pages are not run (`testIgnore`), and the tests of hidden pages inside mixed specs (`level1`, `a11y`, `layout`) skip with the stated reason.
  - Both come back by themselves when a page is added back. No test file was deleted.
  - The Level 1 path test now walks Home → Orientation → Experiment 01 → Home.
  - New `stripped-ui.spec.ts`: the navigation has exactly three links and no level wording; the reachable pages link only to each other; all 24 hidden addresses answer "not available"; an unknown address is still "not found".
- **Capability inventory.** 2278 entries of the hidden pages, plus two relabelled controls, are recorded in `reports/capability-removed.json` under ADR-115:
  - Home's "Start learning: Level 1 →" now reads "Start with the Orientation →";
  - Experiment 01's "Next: 02 …" now reads "Home →".
- **Not changed.** The separate workbench application (`?mode=novice|expert`, `#/workbench`) and Study Mode (`#study`) still open at their own addresses. Nothing in the learning interface links to them any more. Whether to block them is an open question for the owner.

## ADR-116 — 2026-11-30 — Page 2.1 · From a Neuron to a Network: sixteen passages, one at a time, every number from the engine
- **Decision (requested).** A new page, `#/page-2-1/N` (N = 1…16), teaches the step from one neuron to a 4–3–1 network through one email-classification scenario. It is reachable from Home and the navigation ("Neuron to Network") and is on the ADR-115 allow-list.
- **Navigation.**
  - One passage at a time, with a progress bar of 16 segments grouped by component, previous and next buttons, the arrow keys, and a horizontal touch swipe (at least 60 px).
  - Arrow keys are left to sliders, inputs and radio groups. Swipes are ignored on sliders and diagrams.
  - The passage is in the address. A visited passage stays mounted but hidden, so going back finds it as the learner left it.
- **The scenario (`src/learn/page21/data.ts`).**
  - Four binary characteristics: suspicious links, unusual wording, sender reputation (unknown = 1), email formatting.
  - The main email is (1,1,1,0), suspicious; seven others complete a set of eight.
  - Input, score, predicted classification and actual classification are always shown apart. The predicted label is `score ≥ THRESHOLD`, with `THRESHOLD = 0.5` configured in one place and adjustable in Passage 8. No passage assumes 0.5.
- **Computation (`compute.ts`).**
  - Every value shown comes from the engine's `probe` on a dense sigmoid model. This includes the weighted sum before bias, z and the activation.
  - A contribution is a probe with only that input switched on.
  - The network's output neuron is probed on the hidden layer's actual outputs (`run.L1.a`). Nothing is re-derived by hand in the page.
- **Single-neuron limit (Passage 11), proved, without XOR.**
  - Suspicious {bank-pin (0,1,0,0), supplier (0,0,0,1)} and legitimate {newsletter (0,1,0,1), meeting (0,0,0,0)} have equal sums of inputs, so no weights and bias separate all eight.
  - The best one neuron can do is 7 of 8, for example w=(0.5,0.5,0,−0.5), b=−0.5. A 200,000-point seeded search never beats 7.
  - The page's fixed neuron w=(2,1,1.5,0.5), b=−2 gets 6 of 8.
- **Network (Passages 12–16).**
  - Hidden neurons: H1 w=(4,0,1,0), b=−2; H2 w=(0,4,0,4), b=−2; H3 w=(0,4,0,4), b=−6.
  - Output neuron: w=(6,5,−6), b=−3.5.
  - The network classifies all eight emails correctly. Tests check the hidden values, that the output consumes them, the predictions, distinct hidden outputs, and determinism.
- **Visual language.**
  - New and page-local (`page21.css`, `viz.tsx`); no figure from the existing experiments is reused.
  - Diagrams switch to a vertical layout at 640 px and below.
  - Values travel as packets, which are turned off under reduced motion.
  - Label colours have their own AA tokens in both themes.
- **Tests.**
  - `tests/unit/page21-math.test.ts` (12).
  - `tests/e2e/page21.spec.ts` (22): navigation, keys, swipe, kept state, every passage's interaction, displayed values against `neuronTrace`/`networkTrace`, reduced motion, and axe on all 16 passages in light and dark.
  - The stripped-UI spec now expects four navigation links.

## ADR-117 — 2026-12-01 — Page 2.1: targeted fixes (desktop layout, threshold, sliders, challenge, reversibility, guided inspection, full network pass)
- **Scope (requested).** Corrections to the existing Page 2.1 only. All 16 passages, the three components, the content and the engine-backed computation are unchanged. No other page, engine code or dependency was changed.
- **Desktop first.**
  - The page uses the window's width up to 1560 px (`.lv-main:has(.p21)`), not the site's 1180 px reading column.
  - Experiments are laid out in columns:
    - Passage 8: scale and slider beside the explanation and prediction.
    - Passage 9: diagram, result and controls side by side.
    - Passage 11: challenge on top, table beside the controls.
    - Passages 13 and 16: network beside the calculations (Passage 13's neuron picker and Passage 15's layer picker sit beside their diagrams).
    - Passage 16: one row of stage navigation above the diagram, playback controls above the stage panel.
  - The page kicker, which repeated the breadcrumb, is visually hidden.
  - Sliders are one compact row each (name, track, value), under "Weights" and "Bias" headings.
  - At 1280×800, each experiment's diagram, controls and result are on screen together. Narrower windows (below 1200, 860 and 760 px) fall back to fewer columns, without overflow.
  - Mobile was not worked on further.
- **Passage 8: one threshold.**
  - The passage's threshold is one value: the slider's, starting at the configured `THRESHOLD`. From it come:
    - the sentence;
    - the scale's line, its label and the caption;
    - "at or above / below";
    - the predicted label.
  - The actual label never depends on it.
  - "Back to the page's threshold" restores the configured value.
  - Thresholds are written with two decimals everywhere (`num.threshold`).
  - The scale's labels are anchored inside the figure, so nothing is cut off at 0.05 or 0.95.
- **Sliders (Passages 9, 11).**
  - The reported bias-drag fault could not be reproduced in Chromium. Mouse drags move every weight and bias slider continuously.
  - What was fixed:
    - The bias slider sat at, or past, the bottom of a laptop window. It is now on screen beside the diagram.
    - Range inputs have `touch-action: none`, so a pen or touch drag on a touch laptop is never taken for a page gesture.
  - Tests drag all ten sliders with the mouse and step them with the keys.
- **Passage 11: the challenge.**
  - "Challenge: can any setting get all eight right?" is a task card at the top, with "Correct now: N of 8", "best so far" and a ✓/✕ mark per email, updated on every change.
  - "Restore the original single-neuron experiment" resets the whole experiment, not one slider: weights, bias, selected email, counts, change note and explanation.
- **Passage 12: reversible.** "← Back to the single neuron" returns from the network to the single neuron; "Add more neurons" goes forward again.
- **Passage 13: guided inspection.**
  - H1, then H2, then H3: the next neuron is marked in the list and in the diagram, and inspected neurons are marked ✓.
  - The selected neuron's four incoming connections are highlighted and labelled "input × weight". Its inputs, weights, bias, contributions, sum, z and output are shown.
  - Inspected neurons can be revisited.
- **Navigation gate.**
  - Until all three hidden neurons are inspected, Next, →, swipe and the progress bar cannot go past Passage 13. The page says why: "Inspect H1, H2 and H3 to continue."
  - A jump from earlier lands on Passage 13.
  - Going back is never blocked. Typing a later passage's address directly is not blocked.
- **Passage 16: the full forward pass, five stages, all from `networkTrace`.**
  1. Input values, with the 12 connections that carry them highlighted.
  2. The inputs travel, as numbered packets, to H1, H2 and H3. Then each hidden neuron's contributions, sum, bias, z and sigmoid output, one neuron per tab, with "input × weight" on its connections, plus a table of all three.
  3. The hidden outputs travel to Out with their values. Each connection reads "carries …", and a table shows each hidden neuron's output beside what Out received (`run.L1.a`, the same numbers).
  4. Out's computation: "hidden output × weight" on each connection, then sum, bias, z and score.
  5. The score on the scale against `THRESHOLD`, with the predicted and actual labels apart and whether they match.
- **Passage 16 controls.**
  - A stage's numbers appear once its values have arrived (instantly under reduced motion).
  - Controls: Previous stage, Step forward, the stage list (any stage reached), Play/Pause/Resume, Inspect (pauses; any neuron or connection, with the values of the stage reached), Replay, and Restart example.
  - Restart returns to stage 1 of the same email and clears playback, the inspector, selections and the reached stages; animations start again.
- **Tests.** `tests/e2e/page21.spec.ts` has 31 tests. They now cover:
  - Passage 8's single threshold across all its displays, typed, dragged and reset, and its labels staying inside the figure;
  - the slider drags;
  - the challenge and the restore;
  - Passage 12 there and back;
  - the guided inspection and the gate;
  - Passage 16 stage by stage on all 8 emails against the trace, including the hand-over `output.x = hidden outputs`;
  - back, stage list, inspect, restart, replay, pause and resume;
  - reduced motion;
  - axe in both themes;
  - layout at 1920, 1440, 1366, 1280 and 1024 px (no overflow, no clipped control, full width), and on-screen experiments at 1280×800 (Passages 8, 9, 11, 13, 15, and every stage of 16, measured from the top of the page).

## ADR-118 — 2026-12-01 — Page 2.2 · Understanding Network Architecture: XOR from one neuron to a hidden layer
- **Decision (requested).** A new page, `#/page-2-2/N` (N = 1…7): seven passages in six sections. It is reachable from Home ("Page 2.2 · Understanding Network Architecture"), from the navigation ("Network Architecture"), and from the last passage of Page 2.1, and it is on the ADR-115 allow-list. XOR is the central problem.
- **Shared shell.** Page 2.1's passage shell moved to `src/learn/passages/PassagePage.tsx`, unchanged in behaviour (progress bar by group, previous and next, keys, swipe, kept state, gates). Page 2.1 and Page 2.2 are both configurations of it. Page 2.2 gates Passage 1 until all three layers have been inspected.
- **Computation (`src/learn/page22/compute.ts`).**
  - Neurons and networks run on the engine's `probe`, as in Page 2.1, with the sigmoid activation and a threshold of 0.5.
  - Single illustrative neuron: score = sigmoid(A + B − 0.5). It is wrong on (1, 1).
  - The 2–2–1 XOR network:
    - H1 = sigmoid(6A + 6B − 3);
    - H2 = sigmoid(−6A − 6B + 9);
    - Out = sigmoid(8·H1 + 8·H2 − 12), with its inputs the hidden outputs of the same forward pass.
    - Scores: (0,0) 0.026, (0,1) 0.962, (1,0) 0.962, (1,1) 0.026. This is XOR on all four rows.
  - Passage 7's shaded regions are the engine's scores on a 40 × 40 grid.
  - Passage 3's straight line is plain geometry:
    - each point's side comes from the sign of the cross product;
    - each side gets the class that separates more points correctly;
    - a point on the line counts as not separated.
- **Proved (unit tests).**
  - For any weights and bias, z(0,1) + z(1,0) = z(0,0) + z(1,1), so no single neuron separates XOR.
  - A 200,000-neuron search tops out at 3 of 4.
  - The line counter never reaches 4 over 50,000 random lines.
  - The network matches a by-hand calculation at every step, consumes the hidden outputs, predicts XOR with a margin above 0.4, and is deterministic.
- **Passages.**
  1. Page 2.1's 4–3–1 network: select each layer (✓ inspected), then the conclusion; the passage is gated.
  2. The XOR truth table with Inspect per row, and input switches, both driving the same A and B. The illustrative neuron's score, predicted output and expected XOR output are shown apart. Instructions and progress are shown prominently, and the conclusion appears once all four rows are inspected.
  3. The four points on the A–B plane, with a straight line moved by its handles, by the line itself, or with the arrow keys. Each side is shaded, each point marked ✓/✕, with the count and the best so far. "Reveal why" (after a move) names the decision boundary; "Continue" gives the limitation.
  4. The 2–2–1 network on any input:
     - inspect H1 and H2 (next/inspected marks, "input × weight" on the connections, the calculation);
     - send their outputs as labelled packets;
     - Out's calculation, predicted against expected;
     - all four rows from the network.
  5. Width: two against four hidden neurons, with the added neurons marked. No accuracy is claimed.
  6. Depth: one against two hidden layers, with the added layer and its connections marked, and an illustrated flow through each stage. No performance is claimed.
  7. Architecture A against B, side by side: diagram, the engine's predicted regions, a results table (3 of 4 against 4 of 4), a focus switch, the takeaway, and the question that leads to Page 2.3.
- **Layout.**
  - Desktop first: the window's width up to 1560 px.
  - Passage 2 has three columns (controls, neuron, output). The other passages have two (figure beside its controls and results), and Passage 7 has two cards.
  - Figures are capped to the window's height. At 1280×800, every passage's main figure and its result are on screen together, measured from the top of the page.
- **Tests.**
  - `tests/unit/page22-math.test.ts` (11).
  - `tests/e2e/page22.spec.ts` (18): navigation and the gate; every passage against `compute.ts`; reduced motion; axe in light and dark; layout at five desktop sizes.
  - `stripped.ts` lists the 7 passages; the navigation test expects five links.

## ADR-119 — 2026-12-01 — Page 2.3 · From Inputs to Predictions: forward propagation, bias and activation functions
- **Decision (requested).**
  - A new page, `#/page-2-3/N` (N = 1…9), in the shared passage shell (ADR-118). It is reachable from Home ("Page 2.3 · From Inputs to Predictions") and the navigation ("Inputs to Predictions"), and is on the ADR-115 allow-list.
  - The spec's two main passages and closing activity are three sections of 4, 4 and 1 passages.
  - No gate.
  - Pages 2.1 and 2.2 are unchanged.
- **Computation (`src/learn/page23/compute.ts`).**
  - `runNet`: one engine `probe` forward pass gives each layer's u, z and a. Each neuron's contributions come from engine runs of that layer alone, on its actual inputs, one input at a time, and layer k's inputs are layer k − 1's outputs of the same pass.
  - `scoreGrid`: the network's score over an n × n grid, one engine pass for all cells.
  - `composeLinear`: the single affine map a network with linear hidden layers computes, checked against the engine's z.
  - `activationValues`: the engine's sigmoid, tanh and ReLU (one neuron, weight 1, bias 0). Step is not an engine activation, so it is defined here (z ≥ 0 → 1) and used only for its graph.
- **Networks (`data.ts`, all fixed and set by hand).**
  - **4–2–2–1 email network** (sigmoid, threshold 0.5) on Page 2.1's L, W, S, F:
    - H1 = σ(6L + 6W + S + 6F − 3);
    - H2 = σ(6L − 6W − 6F + 9);
    - G1 = σ(8H1 + 8H2 − 12);
    - G2 = σ(−8H1 − 8H2 + 12);
    - Out = σ(5G1 − 5G2).

    All eight emails are classified correctly, each with a margin above 0.45. It encodes "suspicious when there are suspicious links, or exactly one of unusual wording and unusual formatting".
  - **Bias neuron:** w = (1, 1), z = x₁ + x₂ + b. Its boundary is x₁ + x₂ = −b. Without bias it gets 4 of 8; with b = −2.5, 8 of 8.
  - **Activation comparison, one 2–2–1 network:** H1 = 10A + 10B − 5, H2 = −4A − 4B + 6, Out = σ(10H1 + 10H2 − 14.5).
    - With sigmoid hidden units it computes XOR.
    - With linear hidden units it collapses to z = 60A + 60B − 4.5: one line, 3 of 4.
    - Only the hidden activation differs between the two.
- **Two-dimensional slice.** Passage 3 plots wording (W) against formatting (F), with links (L) and sender (S) held at fixed values the learner picks (0 or 1).
  - Only the emails on that slice are drawn, and the page says the plot is a slice of a four-dimensional space.
  - Selecting an email elsewhere moves the slice to it.
  - L = 0, S = 0 shows the XOR-like pattern of four emails.
- **Passages.**
  1. The network and its four layers.
  2. The forward pass in seven stages:
     - inputs enter;
     - hidden layer 1 computes, with values travelling as labelled packets;
     - its outputs become hidden layer 2's inputs;
     - hidden layer 2 computes;
     - its outputs reach Out;
     - Out's score;
     - the threshold gives the prediction.

     Every computed neuron can be inspected (incoming values, contributions, bias, pre-activation, activation, output). Controls: Back, Next, Replay (plays in order) and Restart.
  3. The slice, with engine regions, selectable points, the network's values per layer, inspection, and the region agreeing with the prediction.
  4. Forward propagation is named and defined here, after the experience. Output score, prediction and actual label are shown on three separate cards, and the forward pass can be replayed.
  5. Bias: without bias the boundary goes through the origin; with bias, a slider shifts it. The weights are fixed and the boundary line is drawn from w·x + b = 0.
  6. Linear and nonlinear relationships, in four steps:
     - a separable set;
     - XOR with one line;
     - XOR with a small network's curved regions;
     - a line, a plane (a labelled illustration) and a hyperplane.
  7. Linear only against sigmoid hidden activations: the same weights, engine regions, the collapsed equation, results, and no accuracy claim.
  8. Step, ReLU, Sigmoid and Tanh: each with its formula, a graph from computed values, its range and its typical use. Step's zero-or-undefined derivative is noted. No comparison experiment: it is recorded in `docs/FUTURE-WORK.md`.
  9. Closing activity: a small network on any XOR input with Out's computation, and three questions (bias, activation, forward propagation) whose feedback cites the network's own numbers.
- **Shared styling.** With six pages, the navigation had to fit:
  - on passage pages the header spans the page's 1560 px width;
  - below 1200 px the navigation links sit closer.
- **Tests.**
  - `tests/unit/page23-math.test.ts` (14).
  - `tests/e2e/page23.spec.ts` (19): every passage against `compute.ts`, reduced motion, axe in light and dark, and desktop layout at five sizes, including on-screen checks at 1280×800.

## ADR-120 — 2026-12-01 — Learning phase · How Neural Networks Learn · Stage 1: Loss and Prediction Error
- **Decision (requested).** A new **Learning** phase begins with one experiment, "How Neural Networks Learn", in three stages: loss and prediction error, gradients and backpropagation, and weight updates. Only Stage 1 is built.
  - Address: `#/learning/how-networks-learn/stage-1/N` (N = 1…5).
  - Reachable from Home ("Learning · How Neural Networks Learn") and the navigation ("Learning"), and on the ADR-115 allow-list.
  - Stage 2 and 3 addresses answer "not found" until those stages exist.
- **One experiment for all three stages (`src/learn/learning/experiment.ts`).**
  - The same dataset: three houses, (100 m², ₹45 lakh), (140 m², ₹60 lakh), (210 m², ₹80 lakh).
  - The same network: a single neuron with no activation, price = w · area + b. It starts at w = 0.4 lakh per m², b = 0, and so predicts 40, 56 and 84 lakh, the spec's figures.
  - The same parameter state: one session-wide store (`useParams`, `setParams`, `resetParams`). Stage 1 only reads it; Stage 3 will write it.
  - The network's predictions and its loss are run on the engine (`probe`, MSE loss: the mean of (ŷ − y)²). The same run records the backward instructions Stage 2 will read.
  - Nothing in Stage 1 has to be rebuilt for Stages 2 and 3.
- **Learner's predictions (`loss.ts`).** The predictions the learner tries are scored with:
  - signed error e = y − ŷ;
  - absolute error |e|;
  - squared error L = (y − ŷ)²;
  - MSE = (1/n) Σ (yᵢ − ŷᵢ)².

  These are plain functions, and the unit tests check them against the engine's MSE wherever both apply.
- **Slides (one integrated slide per section, in the shared passage shell, under a stage bar).** The stage bar shows Stage 1 as current, and Stages 2 and 3 as "not yet available", not as links.
  1. The network's prediction (₹40 lakh, from the engine) against the actual price (₹45 lakh) for a 100 m² house. "How well did the network perform?", then the need to measure error. No formula yet.
  2. A number line with the actual price fixed and a movable prediction (slider, exact value, and "Try 40 / 45 / 50"), with the distance shown. Signed error and absolute error, and whether the network under- or over-estimates. No squared error yet.
  3. Why signed errors can cancel (+5 and −5). Squared error L = (y − ŷ)² is introduced, shown against the prediction as a curve with the current point marked. Also shown: absolute and squared error, errors 1–5 squared, and the three observations. No gradients.
  4. The three houses, with a slider each and a way back to the network's predictions. Each squared error is shown in a table and as a bar, and the MSE as a line across the bars. MSE = (25 + 16 + 16) / 3 = 19 lakh² at the start. The slide shows the sum and why it is averaged, how to read MSE, its squared units, and the engine's MSE for the network's own predictions.
  5. MSE, binary and categorical cross-entropy, and the task each suits (information only). The closing question, and Stage 2 named as next and not yet available.
- **Navigation.** With seven entries the header no longer fit on one row. The curriculum pages' links are now "Page 2.1", "Page 2.2", "Page 2.3" and "Learning", each with its full name as a tooltip. The header fits on one row from 1024 px.
- **Tests.**
  - `tests/unit/learning-stage1.test.ts` (7).
  - `tests/e2e/learning-stage1.spec.ts` (14).
  - The stripped-UI, Page 2.2 and Page 2.3 specs were updated for the new link names.

## ADR-121 — 2026-12-01 — Learning phase · How Neural Networks Learn · Stage 2: Gradients and Backpropagation
- **Decision (requested).** Stage 2 of the experiment: what a gradient is, the chain rule, and backpropagation. No gradient descent, weight updates, learning rate or training loop (Stage 3).
  - Address: `#/learning/how-networks-learn/stage-2/N` (N = 1…9), on the ADR-115 allow-list. Stage 1's last slide and the stage bar now link to it; Stage 3 stays "not yet available".
- **Same experiment.** The same three houses (now with their number of bedrooms: 2, 3, 4) and the same loss (MSE).
  - Section 1 uses Stage 1's neuron (w = 0.4, b = 0) from the shared parameter state.
  - Sections 3–7 use networks with hidden layers (`experiment.ts`): a 2–2–1 and a 2–2–2–1 network, inputs A = area ÷ 100 and R = rooms, sigmoid hidden neurons, a linear output. Their parameters were set by hand and live in a second shared store (`useNet`, `setNet`) that Stage 3 will write. Stage 2 never writes either store: nudges and "tries" are computed on copies.
- **Gradients come from the engine (`gradients.ts`).** One `probe` run per network returns each house's forward values and the backward instructions; `traceAll` reads ∂ℓ/∂ŷ, ∂ℓ/∂z, ∂ℓ/∂b, ∂ℓ/∂W and ∂ℓ/∂(input) from them. `datasetGradients` averages the per-house gradients into ∂MSE/∂w (what Stage 3 will use). `neuronGradients` does the same for Stage 1's neuron (∂MSE/∂w = −146.667, ∂MSE/∂b = −3.333).
- **The chain rule written out (`chain.ts`).** For a weight, `weightChain` lists every path to the loss and, along each, every local derivative: the expression it comes from, the forward values it uses, its formula, the formula with values substituted, its number, and the graph elements it belongs to. The gradient is the sum over paths of each path's product. Unit tests check that this equals the engine's gradient for every weight of both networks and every house, and that both match finite differences.
- **The interactive equation (`equation.tsx`).** The written equation is the control: each symbol (∂L, ∂a, ∂z…) and each fraction bar (one local derivative) is a button inside it. A selection is a key (`sym:`, `term:row:index`, `row:`, `lhs`) that `selectionMarks` turns into node ids and connections, which `LayeredNet` highlights (everything else fades). `EquationExplain` shows what was selected.
- **`LayeredNet` (Page 2.2) gained optional props**, all off by default so Pages 2.2 and Stage 1 are unchanged: selectable connections (a rotated rectangle as the press target), a highlight set, backward-drawn connections (dashed, reversed arrow), notes under nodes, nodes drawn as boxes (the loss), and a maximum spacing between neurons.
- **Slides.** 1 nudge w or b; 2 the gradient (manual rates vs the engine's gradients); 3 analogy and x → a → L; 4 the interactive chain rule (12 × 2 = 24) with four guided steps; 5 a 2–2–1 weight's forward path and a tried change; 6 one path for a second-layer weight, two for a first-layer weight, terms revealed one by one; 7 backpropagation in four backward steps with the calculations; 8 any weight's gradient as an interactive equation, against the engine's; 9 forward pass, MSE, backward pass, ∂MSE/∂w for any weight, the conclusion, and Stage 3 named.
- **Tests.** `tests/unit/learning-stage2.test.ts`, `tests/e2e/learning-stage2.spec.ts`; Stage 1's spec follows the new links.

## ADR-122 — 2026-12-02 — Desktop proportions for the Orientation and Experiment 01
- **Decision (requested).** The Orientation and Level 1 Experiment 01 were the only reachable pages still in the 1180 px reading column, one long narrow scroll. They now have the curriculum pages' desktop proportions.
- **Width.** Both pages (marked `lv-desktop`) use the window's width up to 1560 px, with the header and footer widened to match, as for Pages 2.1–2.3 and the Learning phase (ADR-117).
- **Orientation.** The nested diagram sits beside the three definitions, now side by side (AI | ML | DL). "How this lab works" is set in two columns. The whole page, including the link to Experiment 01, fits 1440×900.
- **Experiment 01** (`ExperimentLayout` `wide`, used only by Experiment 01; the unreachable experiments keep the old layout):
  - header: the introduction beside the objectives;
  - Key ideas: the four words in a 2 × 2 block beside the try-it panel;
  - the neuron: diagram (with its two stage results) | activation graph and choice | sliders, in three columns. It fits one screen at 1920×1080, 1440×900 and 1280×800. A height media query (768–860 px tall) sets it tighter; at 1366×768 the bottom of the stage cards is about 20 px below the window;
  - Explore: the five challenges in one row; the knowledge check: three questions per row.
  - The page is about 3,900 px tall at 1440 px wide, down from 5,800.
- **Below 1000 px** nothing changes: the narrow layouts and the phone layout are as before.
- **Tests.** `tests/e2e/desktop-orientation-exp01.spec.ts` (10). One step of `level1-exp01.spec.ts` now scrolls the activation picker into view before choosing Sigmoid, since on the wide layout it can sit under the sticky header.

## ADR-123 — 2026-12-02 — Stage 2, Sections 1–2 redesigned: nudging, rate of change, the gradient's picture, a chain of effects
- **Decision (requested).** Stage 2's first two sections are rebuilt as five slides; Stage 2 now has 11 passages: 1 Nudging one parameter · 2A From parameter changes to rate of change · 2B Understanding the gradient visually · 3A An interactive photo editor · 3B A mathematical chain of effects · 4 The chain rule, step by step (unchanged) · 5–9 unchanged. Addresses `#/learning/how-networks-learn/stage-2/1` … `/11`; the old Slides 4–9 moved to 6–11 with their content untouched.
- **Shared trial parameters (`nudge.ts`).** Slides 1, 2A and 2B change one copy of Stage 1's neuron (w, b): cumulative nudges, a chosen step (w: 0.0001/0.001/0.01; b: 0.1/0.5/1), reset one, reset all. The network's own parameters (`experiment.ts`) are only read, as the original values; Stage 2 still trains nothing. One control (`Nudger.tsx`) serves w, b, brightness, contrast and x.
- **Engine as the source of truth.** Predictions and MSE: `runNetwork`. Per-house gradients for Slide 2A: `neuronDataset`, which writes the neuron as a one-layer network and reads the same engine backward trace as the hidden-layer slides (`traceAll`); its mean equals `neuronGradients`. Slide 2B's curve: `lossCurve` (one engine run per sampled weight, b held fixed); the tangent's slope is the engine's ∂MSE/∂w; the exact flat point is found by bisection on the sign of the engine's gradient (`zeroGradientW`). The curve is a convex quadratic in w (tests check constant positive second differences).
- **Slide 2A** derives, in four revealed steps: Δw, ΔMSE (four decimals: 19.0000 → 18.8779, −0.1221), ΔMSE/Δw = −122.1, then ∂MSE/∂w = mean of the three houses' ∂ℓ/∂w = 2(ŷ − y)·area = (−1000 − 1120 + 1680)/3 = −146.667, why the two differ, the sign, and ∂MSE/∂b = −3.333. The finite difference compares (w_old, b) with (w_new, b) for the current trial b, so the bias is held fixed; with the original b it reproduces the worked example.
- **"About zero."** With steps of 0.001 from 0.400 the nearest weight to the minimum (0.40299 at b = 0) is 0.403, where ∂MSE/∂w = 0.733. |∂MSE/∂w| < 2 is shown as "≈ 0", alongside the exact zero found from the engine.
- **Slide 3A** uses one generated, slightly underexposed landscape (`photo.ts`, seeded noise; no image file or dependency). Brightness adds to every channel; contrast scales around 128; the final image is contrast(brightness(original)). Each picture is a canvas of exactly those pixels, cross-faded; the final picture follows the intermediate one after 260 ms (immediately with reduced motion). No score: the slide says so.
- **Slide 3B** keeps x → a → L (a = 2x, L = a²) from `introChain`, with cumulative nudges (0.01/0.1/1), reset, Δx/Δa/ΔL from the original, and the new value shown arriving at x, then a, then L.
- **Typography (all Stage 2 slides).** One type scale for lede, body, hints, notes, diagram labels and calculations; sub- and superscripts on a zero line-height; the chain diagram's labels (L = a²) enlarged. A scan of every slide in light and dark themes found no container clipping its content vertically.
- **Tests.** `tests/unit/learning-stage2-sections12.test.ts` (13); `tests/e2e/learning-stage2.spec.ts` rewritten for Slides 1–5 and renumbered for 6–11 (20).

## ADR-124 — 2026-12-02 — Stage 2, Section 4 redesigned: following a weight's paths one at a time
- **Decision (requested).** Slide 8 of Stage 2 ("Paths through a 2–2–2–1 network", originally Slide 6) becomes a guided sequence of six steps under learner control (Back, Next, and "Reveal the next term"): (1) H1 → G1 and its single path; (2) A → H1, whose H1 feeds both G1 and G2; (3) path 1 through G1, terms revealed from the loss backwards; (4) path 2 through G2, with path 1 kept half-lit; (5) both paths and why they add; (6) a comparison of the two kinds of weight and the recap. Free connection selection and "Reveal all" are gone: the weights are chosen by the guide. Nothing else in Stage 2 changes.
- **Explanations from the terms' own data.** `weightChain` (`chain.ts`) now also records, for each term, its kind (loss, output sum, sigmoid, weighted sum, the weight's own input), the neurons it concerns, and the full-precision numbers it is built from. `section4.tsx` turns these into a five-part explanation (what is differentiated and its notation; what it tells us; where the formula comes from; the numbers; what it means here and why the path needs it). Selecting any revealed term, at any step, shows its explanation and singles out its step in the network; it never resets the reveal.
- **Multiplication and addition explained with numbers.** Under each completed path, a change of 0.001 in the weight is followed step by step (each local derivative rescales it) to show why the terms multiply. In step 5 the two path contributions are shown, then their sum, then the engine's backward-pass gradient. Every product and sum uses full-precision values; only the display is rounded (three decimals throughout this slide).
- **Three highlight levels in `LayeredNet`** (optional props; other slides unchanged): lit, half-lit (`soft`, a path already followed) and focused (`focus`, the selected term's step), with an opacity transition. `InteractiveEquation` gained `rowClass` (a subdued row) and `rowMore` (which rows still have terms to come). The network drawing helpers moved from `Stage2.tsx` to `netdraw.tsx`.
- **Tests.** `tests/unit/learning-stage2-section4.test.ts` (4): path structure, every term's value from its own numbers, products and sums against the engine for every weight and house, and that rounded terms would not give the same total. The Slide 8 browser test follows all six steps, checks highlights, revisiting and the sum against the engine.

## ADR-125 — 2026-12-02 — Stage 2, Sections 5–6 redesigned; Section 7 removed
- **Decision (requested).** Stage 2 now has 10 slides and 6 sections. Slide 9 (Section 5, Backpropagation) and Slide 10 (Section 6, Tracing one weight’s gradient) are rebuilt; the former Slide 11, "Putting it together" (Section 7), is removed: its route answers "not found", and its content belongs to Stage 3. Stage 3 stays "not yet available" and is not linked.
- **Section 5 (`section5.tsx`).**
  - The forward pass, layer by layer: inputs, H, G, output, loss. Values appear only as each layer is reached, with packets carrying the previous layer's outputs and the weighted sums and activations written out. Play advances one layer every 2.6 s; Pause, Resume, Replay and "Next layer" are available.
  - "Why go backwards": the purpose of backpropagation, ∂ and partial derivatives, variable vs value vs derivative vs gradient, and the two visual codes (solid and above for forward; dashed purple and below for backward).
  - Four backward stages as calculation cards, revealed one at a time:
    1. ∂L/∂ŷ.
    2. ∂L/∂a and ∂L/∂z for G1 and G2.
    3. For H1 and H2: each route via G1 and G2, their Σ, then the sigmoid.
    4. The weight rule, derived from z_j = Σ w·a + b, then all ten weight gradients in three groups (input → H, H → G, G → Out), with "Finish this group".
  - Each card's derivation (`buildItems`) states what is calculated, why, the relationship, the differentiation steps, the numbers, the meaning, and how the result is used next. Gradients stay on the network (∂L/∂z under neurons, ∇ on connections, backward connections dashed). Any card, including earlier stages', can be reopened without changing progress.
  - All values are the engine's backward pass for the house; route contributions are engine ∂L/∂z × weight, and unit tests check every displayed relationship.
- **Section 6 (`section6.tsx`).** Starts from Section 5's final state, shared through `backprop.ts` (the house and whether the pass was completed): the network with all forward values, ∂L/∂z and ten ∇ labels, nothing replayed. If opened directly, the same state is computed from the engine.
  - Select any weight (A → H1 to start) to see its paths from `weightChain`. Select one path (the others stay half-lit and their equation rows muted) or all of them.
  - Select any term for Section 4's five-part explanation (`TermDetail`), plus its place in the path.
  - Path contributions, their sum and the engine's gradient are shown side by side.
  - It ends with the transition to Stage 3 and its question.
- **Shared changes.**
  - A muted equation row now uses the muted text colour instead of opacity, so it keeps WCAG contrast.
  - `TermDetail` (Section 4) is exported and takes an optional extra part.
- **Tests.**
  - `tests/unit/learning-stage2-section5.test.ts` (4).
  - Slides 9 and 10 rewritten in `learning-stage2.spec.ts`: forward pacing and controls, every value, persistence, revisiting, the ten gradients, the hand-over to Section 6, all ten weights inspected, paths, terms, totals, and no parameter changes.
  - Navigation updated to 10 slides.

## ADR-126 — 2026-12-02 — Section 4's explanation system: the equation at the centre, compact component panels
- **Decision (requested).** On Slide 8 (Section 4), the prose-heavy explanation (`TermDetail`) is replaced by a compact component panel, and the backward propagation of the gradient is shown factor by factor. The six guided steps, the network, revealing, revisiting, the comparison table and the recap are unchanged. Section 6 keeps using `TermDetail`.
- **Component panel (`ComponentPanel`, `section4.tsx`).** Five short parts for the selected factor:
  - identity: the derivative, where it sits (neuron or connection), the operation (squared-error loss, linear output, sigmoid derivative, weighted sum with respect to an activation, weighted sum with respect to a weight);
  - what it measures;
  - its formula: the relationship, then the derivative, with one line on why it applies here;
  - its numbers;
  - its role in backprop: incoming gradient × local derivative = propagated gradient, then the engine's value.
- **Incoming gradients (`propagate`).** Along a path, the gradient arriving at a factor is the product of the factors before it (1 at the loss). The incoming factors are marked dotted in the equation (`InteractiveEquation` `termClass`, optional), and the selected factor stays solid, so the roles are not shown by colour alone.
  - At the loss, the output and G, the running products are the engine's full ∂L/∂ŷ, ∂L/∂a_G and ∂L/∂z_G.
  - From the branch at H1 on, they are only that path's share. The panel labels them "this path" and shows the engine's full value (the sum over both paths), so ∂L/∂a and ∂L/∂z, and share and total, are never confused.
- **Backprop strips.** Under the equation, each path is listed step by step: ∂L/∂(next) = ∂L/∂(previous) × local = numbers = result. Each row selects its factor. These strips replace the forward "change of 0.001" panel.
- **Two paths.** The sum panel is shortened to: multiply within a path, add across paths; the symbolic sum of the G1 and G2 contributions; the numbers; and the engine.
- **Tests.**
  - Unit: running products equal the engine at G; the two paths' shares add up to the engine at H1 and at the weight; and a single share differs from the total.
  - Browser: the panel's parts and the roles (incoming, local, propagated) against the engine; dotted factors; strip values and selection; the share note at H1.

## ADR-127 — 2026-12-02 — Sections 4 and 5 merged: backpropagation as a sequence of equations, each factor derived below the equation
- **Decision (requested).** The paths slide (Section 4) and the backpropagation slide (Section 5) become one slide, Section 4 "Backpropagation through a deeper network" (passage 8). The inspection slide becomes Section 5 "Tracing one weight's gradient" (passage 9). Stage 2 now has nine passages in five sections.
- **One equation, one panel.** Each step shows one chain-rule equation (`InteractiveEquation`) with a derivation panel immediately below it (`DerivationPanel`, `derive.tsx`). The panel replaces `TermDetail`, `ComponentPanel` and the strips.
  - For a selected factor, it shows Original operation → Differentiate → Substitute → Result → Contribution, written as equations.
  - For the result or a path, it shows Chain rule → Substitute → Result → Engine.
  - Factors that are gradients calculated earlier (`kind: 'grad'`) show their own equation and can be opened.
- **Steps (`section4.tsx`).**
  - A: the forward pass, layer by layer (play, pause, resume, replay, next layer).
  - B: one path, H1 → G1.
  - C: A → H1, path 1 lit and path 2 subdued, then the reverse, then both summed.
  - D: the backward pass in four stages. These are ∂L/∂ŷ; then ∂L/∂a_G and ∂L/∂z_G; then ∂L/∂a_H, a sum over G1 and G2, and ∂L/∂z_H; then the ten weight gradients, layer by layer.
  - Each stage reveals one equation at a time ("Calculate the next"), and Next waits for all of them. The calculated gradients stay on the network and in a list of chips, and any of them can be reopened. In the last stage, a weight can also be selected on the network.
- **Engine.** `backChains` (`chain.ts`) builds the backward steps from `factors`, which `weightChain` now also uses. Every step carries the engine's value from `traceHouse`.
- **Section 5 (`section5.tsx`, formerly `section6.tsx`).** Unchanged in behaviour, except that the selected factor is explained by the same `DerivationPanel`.
- **Tests.**
  - Unit: `tests/unit/learning-stage2-backprop.test.ts`. It checks step order and stages; that every equation equals the engine for all houses; and that reused gradients are the earlier steps' values.
  - Browser: slides 8 and 9 rewritten; navigation updated to nine passages; the accessibility and layout loops updated.

## ADR-128 — 2026-12-02 — Section 4's final step: inspecting the ten weight gradients
- **Decision (requested).** The last step of Section 4 ("Backward 4: all ten weight gradients") used to end as a completion screen. It now becomes an inspection state once the tenth gradient is calculated. Nothing is recalculated: everything comes from the same `traceHouse` and `backChains` results already in use.
- **Weights.**
  - The ten weight gradients are listed by layer: Input → H (4), H → G (4), G → Out (2). Each shows the engine's value.
  - A weight is selected from that list (`bp-w:<from>-<to>`) or from its connection on the network. The current weight is pressed, and weights already inspected are ticked.
  - The nine intermediate gradients (∂L/∂ŷ, ∂L/∂a, ∂L/∂z) stay in a "Backward pass" row and still open their own equations.
- **Equation.**
  - A selected weight shows its complete chain rule, path by path, from `weightChain`: the same builder as Section 5, with no new calculation.
  - A line above it gives the weight's backward-pass form (∂L/∂z_j · ∂z_j/∂w = numbers = value), with "Open that step" to return to the guided equation.
- **Paths.**
  - The path buttons show each route and its product. Selecting one lights it, half-lights the other path in the network and mutes its row in the equation. "Both paths" lights both.
  - Selecting a factor in the other path switches to it.
  - While a factor is selected, a line under the panel shows the path contributions, their sum and the engine's value, with the current path marked.
- **Factors.** Each is explained by the existing `DerivationPanel`, and the whole equation stays visible. Changing the factor, the path or the weight never resets the others or the completed pass.
- **Section 5.** Unchanged except that its selected path button is now marked as pressed. It remains the unrestricted exploration; Section 4's closing line points to it.
- **Tests.**
  - The slide 8 browser test covers the final state:
    - all ten weights, checked against `weightChain` and the engine (rows, factors, result, backward form, path products, highlighting);
    - selecting a weight on the network;
    - A → H1 path by path (highlighting, muted row, factor derivation, contribution marker, sum), switching paths by factor, and "Both paths";
    - opening the backward step and returning;
    - Back and Next without recalculation.

## ADR-129 — 2026-12-02 — Stage 3: Weight Updates and Observing Learning; the Training Lab
- **Decision (requested).** Stage 3 of "How Neural Networks Learn" is built: 14 passages in 5 sections, on Stage 2's 2–2–2–1 network, houses and loss. A separate Training Lab page (`#/learning/training-lab`, its own entry in the main navigation) is outside the stages.
- **Engine.**
  - Training uses the engine's own loop, `TrainingSession`, through `train.ts` (`Trainer`). Nothing is re-implemented.
  - One iteration = one full-batch engine batch:
    - a forward pass and the loss L = mean (ŷ − y)²;
    - a backward pass for each example, with the mean gradient;
    - SGD on all 15 parameters (10 weights and 5 biases): Δ = −η·g.
  - Each iteration records the parameters before, the predictions, the loss, the gradients, the parameters after and the loss after, all read from the engine's batch record.
- **Learning-rate changes.** These resume the engine from the run's own checkpoint with the new rate, so they apply to later updates only.
- **State isolation.**
  - Each run owns its session and its copy of the starting parameters.
  - Stage 3 never calls `setNet`: the network shared with Stages 1 and 2 is unchanged.
  - The controlled comparison (Section 3), the extra runs, the one-step runs (Section 2) and the reference run (Section 5) are computed once per session and kept. They are not recomputed on revisit.
- **Starting parameters.** Random starts (Training Lab) come from the engine's initialiser for a seed (`randomStart`).
- **Data.**
  - Sections 1–2 continue Stage 2's single house (100 m²).
  - From Section 3, training uses all three houses.
  - The Training Lab adds the engine's own generators: XOR, two clusters, noisy XOR and circles.
- **Learning rates.** These were chosen from engine sweeps, and each claim the slides make about a run is a unit test:
  - η 0.00002, 0.0002 and 0.0004 are slow, steady and overshooting;
  - 0.002 lands on a flat region (L = 205.56, the variance of the targets; ∇ ≈ 0);
  - Stage 1's neuron at 0.00005 diverges;
  - the 0.0002 reference run falls on every one of its first 600 iterations and starts to rise again near iteration 960 (959 in Chromium, 966 in Node.js; see ADR-130).
  - The slides state behaviour from each run's own numbers, never from its rate.
- **Shared code.**
  - `s3common.tsx`: the network with weights and biases, the two-way-linked parameter table, the ticker and the choices.
  - `RunsChart` (Level 3) gained optional `start0`, `marks`, `wide` and `fit`, and thinned log-axis ticks. Its default behaviour is unchanged.
  - `forwardMath` is exported from Section 4 of Stage 2.
  - Stage 2's last slide now links to Stage 3; the stage bar marks Stage 3 as built.
- **Tests.**
  - `learning-stage3-train.test.ts` (8): the engine iteration against probes, exact −η·g updates, recalculated gradients, learning-rate changes, isolation, the one-house overshoot and the datasets.
  - `learning-stage3-claims.test.ts` (13): every claim above, and the lab presets.
  - `learning-stage3.spec.ts` (18): every slide's values against independent engine runs, navigation, the lab, axe in light and dark themes, and layout at five widths.
  - Stage 1, Stage 2 and stripped-UI tests updated for the new links and navigation.

## ADR-130 — 2026-12-02 — Stage 3 refined: the network as the teaching surface
- **Decision (requested).**
  - The 14 Stage 3 slides keep their curriculum, engine runs and numbers. What changes is how they are presented: the network is the primary visual, equations are typeset, and full tables move into collapsed panels.
  - The engine, `train.ts`, the runs, the datasets and the Training Lab are unchanged.
- **Shared visual model (`s3viz.tsx`).**
  - `Tex`: KaTeX, the project's existing renderer, inline or display. A display equation that overflows its column becomes a focusable, labelled region.
  - `LiveNet`: the 2–2–2–1 network with:
    - signed weights (sign by colour and pattern; magnitude by thickness);
    - activation shading;
    - forward values revealed layer by layer, with packets travelling forwards;
    - gradients travelling backwards (gradient-coloured packets, ∇ labels);
    - change labels after an update, with connections morphing to their new values;
    - a selected weight (its connection) or bias (its neuron).
  - `ParamInspector` (value, gradient, η, Δ, new value), `NeuronInspector` (weighted sum, bias, pre-activation, activation) and `GradInspector` (∂L/∂w = ∂L/∂z·a, ∂L/∂b = ∂L/∂z; the mean over houses when there are three).
- **Opt-in additions to shared components.** Their defaults are unchanged, so Pages 2.2–2.3, Stages 1–2, Level 3 and the Training Lab are unaffected.
  - `LayeredNet`: `edgeWeight`, `weightScale`, `labelSpread` (crossing connections' labels sit near their source, so they no longer overlap), `flowReverse` and `nodeFill`.
  - `RunsChart`: `onPick` (pointer selection; the same choices exist as buttons), `emphasis` (one run emphasised, the others subdued, with a dot at the marker) and `offset`.
- **Slides.**
  - Slide 11: the five phases animate on the network, with the equation and inspector beside it. The loss chart selects any stored iteration; the table and the per-house calculations are collapsed.
  - Slides 12–14 share one selection (iteration, parameter, house), so they read as one run. Slide 12's chart is clickable, and a new collapsed chart shows iterations 600–1000.
  - Slide 8: run and iteration selection, showing that run's network and parameter update.
  - Slide 9: real updates can be inspected (first-order prediction against actual ΔL, the parameter's step, the network).
  - Slide 10: the step size before and after a learning-rate change, and a per-iteration update-size chart.
  - Slides 4–7: parameter groups, the update shown on the network, the seven-phase step animated, two updates side by side, and the loss along the step's direction (engine runs).
  - Slides 1–3: the change traced step by step through the network; the tangent, step, prediction and gap on the loss curve; each derivation line lit on a zoomed curve.
- **Correctness findings.**
  - The reference run's first rise after 600 is at iteration 959 in Chromium and 966 in Node.js (`Math.exp` differs in the last bit; the run is on an unstable edge there). The page computes it in the browser and says so; ADR-129's report is corrected.
  - The near-zero weight threshold is absolute (|w| < 0.005), not relative to the largest weight.
- **Tests.**
  - `learning-stage3.spec.ts`: 20 tests. The existing ones were updated for typeset formulas and collapsed panels.
  - New tests cover signed weights, the change chain on slide 1, the two outcomes and along-step curve on slide 7, the network matching the selected iteration and house on slide 11, the update phase's change labels, the shared selection across slides 12–14, chart picking, and the update inspection on slide 9.

## ADR-131 — 2026-12-02 — Stage 3 redesigned: six slides in three sections
- **Decision (requested).** The 14-slide Stage 3 (ADR-129, ADR-130) is replaced, not refined. The new stage starts from six learning objectives:
  - **Updating network parameters:** 1 Why do parameters need updating? 2 How does gradient descent update parameters?
  - **Understanding learning rates:** 3 The effect of learning rate. 4 Why does choosing the learning rate matter?
  - **Watching a network learn:** 5 Watch the network learn. 6 Compare learning outcomes.
- **Scope.**
  - Model: Stage 2's 2–2–2–1 network from its starting parameters, the three houses, MSE. Nothing else.
  - Three predefined learning rates, chosen from engine sweeps so that each shows its behaviour on this model: small η = 0.00002 (falls at every iteration, slowly), suitable η = 0.0002 (falls at every iteration, furthest), too large η = 0.0004 (overshoots: rises on about 100 of 200 iterations and ends above its start).
  - No sliders: every choice is a button. Equations are KaTeX.
  - The Training Lab, `train.ts`, the engine, and Stages 1–2 are unchanged.
- **New modules.**
  - `s3-runs.ts` (no CSS, tested directly): the network, data and rates; `evaluate` (engine forward pass + MSE); `firstUpdate` (the engine's first iteration at a rate); `along` (θ − α∇θL); `directionCurve`, `paramCurve` (engine probes); `comparison` (three independent 200-iteration `Trainer` runs, computed once); `lossHistory`, `paramsAt`; `behaviour` (rises, end, and a reading computed from the run's own losses, never from η).
  - `s3-ui.tsx`: `PredBars` (predictions against targets, optionally against a reference), `RateChoice`, `RATE_COLOR`, `StepCurve` (a loss curve with update arrows).
  - `s3-updating.tsx` (slides 1–2), `s3-rates.tsx` (3–4), `s3-watch.tsx` (5–6).
- **Removed.** `s3-section1.tsx` … `s3-section5.tsx` (all 14 old slides), and `NeuronInspector` and `GradInspector` from `s3viz.tsx`, which only they used.
- **Reused.** `Trainer`, `paramRefs`, `valueOf`, `withParam`, `housesData` (`train.ts`); `traceAll` (`gradients.ts`); `START_NETS`, `HOUSES` (`experiment.ts`); `LiveNet`, `ParamInspector`, `Tex`, `Change` (`s3viz.tsx`); `Choices`, `useTicker`, `fx`, `lrText` (`s3common.tsx`); `HousePicker`; `RunsChart`; `Disclosure`; `Closing`.
- **Shared-component change.** `RunsChart` gained an optional `colors` prop (replaces its palette when given). Its default is unchanged.
- **Tests.**
  - `learning-stage3-claims.test.ts` rewritten: every slide's claim computed through `s3-runs.ts` (with `learning-stage3-train.test.ts`: 21 tests).
  - `learning-stage3.spec.ts` rewritten (14 tests): navigation (six passages, `/stage-3/7` not found, no sliders), each slide's numbers against independent engine runs in the test, slide 5's Start/Pause/Resume/Reset and its independent per-rate runs, slide 6's comparison and lab link, the Training Lab, axe in both themes, layout at five widths.
  - Values from 200-iteration runs are compared with a 0.2 % relative tolerance (the large rate's rise count within 5) because Node's and Chromium's `Math.exp` can differ in the last bit; single-update values are compared exactly.

## ADR-132 — 2026-12-02 — Stage 3 final: five slides in three sections
- **Decision (requested, final).** The six-slide Stage 3 (ADR-131) is replaced by the final specification. There are five slides; there is no sixth.
  - **Updating network parameters:** 1 Why do parameters need updating? 2 How does gradient descent update parameters?
  - **Understanding learning rates:** 3 How does learning rate affect parameter updates? 4 Experimenting with learning rates.
  - **Watching a network learn:** 5 Inside a complete learning iteration.
- **Scope.**
  - Model: Stage 2's 2–2–2–1 network from its starting parameters, the three houses, and MSE. Nothing new.
  - `train.ts`, `gradients.ts`, the engine, Stages 1–2 and the Training Lab are unchanged in behaviour.
  - Sliders appear only where the learning rate is the experiment (slides 3 and 4). They are logarithmic, 200 positions, with values at two significant figures.
- **Slides.**
  1. A selected connection (picked on the network) is set to one of four values around its own, chosen from its gradient's scale. The network, the three predictions (against the original) and L are recomputed by the engine.
  2. `w_new = w_old − η ∂L/∂w` and `b_new = b_old − η ∂L/∂b`, for w A→H1 and b H1.
     - Every factor is selectable: the network highlights what it refers to, and the panel explains it. The gradient is shown as ⅓ of the three houses' backprop gradients.
     - "Apply" shows the new value, the network after it, the predictions and L. A note gives the full fifteen-parameter step.
     - Roles: backpropagation calculates, gradient descent updates.
  3. One update of w R→H1 with η on a slider.
     - The gradient at w_old is fixed; the step, the landing point on the engine-probed loss curve, the network, the predictions and L follow η.
     - The gradient at w_new is recalculated by the engine.
     - The reading (short, useful, past the low point, too far) comes from the computed losses.
  4. Up to three runs (A, B, C), each with its own η, slider, train and remove controls, colour and legend entry.
     - A run is an independent `Trainer` of 200 iterations from the same start.
     - Display: one log-scale loss chart and a summary (η, initial L, L after 200, a reading computed from the run's losses).
     - Excluded: network, parameter table, dashboard. "Diverged" appears only if the engine reports divergence.
  5. One full iteration as 20 beats in four phases. Start, Pause/Resume, Replay, step back/forward and phase buttons drive it.
     - A: each neuron's z = Σw·a + b and a = σ(z), with the values travelling and every factor selectable, then the loss over the three houses.
     - B: four backward stages from the loss to the inputs. Stage 2's interactive equation and derivation panel are used for any selected weight. A bias uses ∂L/∂b = ∂L/∂z × 1. The mean over the houses is the update's gradient.
     - C: the update rule for the selected parameter, then every parameter updated, with change labels on the network.
     - D: the forward pass again with the updated parameters, the new loss, a before/after table, a verdict computed from the two losses, and the boxed cycle.
- **Modules.**
  - `s3-runs.ts`: rewritten for the five slides.
  - `s3-params.tsx` (slides 1–2), `s3-lr.tsx` (slides 3–4), `s3-cycle.tsx` (slide 5): new.
  - `s3-ui.tsx`: added `UpdateEquation`, `UpdateExplain`, `LrSlider`.
- **Removed.**
  - `s3-updating.tsx`, `s3-rates.tsx`, `s3-watch.tsx`.
  - `RateChoice` and `RATE_COLOR`, and `ParamInspector` with its CSS.
- **Shared-component changes (opt-in, defaults unchanged).**
  - `LayeredNet` gained `flowOnly`.
  - `LiveNet` gained `flowOnly`, `reveal`, `focus` and `backward`.
  - The chain-term kind gained `bias`, which `derive.tsx` explains (∂z/∂b = 1).
- **Tests.**
  - `learning-stage3-claims.test.ts` rewritten (14 tests; 27 with `learning-stage3-train.test.ts`).
  - `learning-stage3.spec.ts` rewritten (13 tests): navigation; slides 1–5 against independent engine computations in the test; the Training Lab; axe in both themes; layout at five widths.

## ADR-133 — 2026-12-03 — Stage 3 refined: clearer comparisons, a legible update, engine-chosen rates and a loss landscape
- **Decision (requested).** A focused refinement of ADR-132's five slides, not a redesign.
  - Slides 1–4 change as specified. Slide 4 is renamed "Exploring the learning-rate landscape".
  - Slide 5, the Training Lab, the engine, `train.ts`, `gradients.ts` and Stages 1–2 are unchanged: no diff in `s3-cycle.tsx`, `TrainingLab.tsx`, `train.ts`, `gradients.ts`, `Stage1.tsx` or `Stage2.tsx`.
- **Shared pieces (`s3-ui.tsx`).**
  - `HouseBars`: "Predicted vs Actual House Prices" as grouped bars, one group per house, with a y-axis in ₹ lakh and a legend. Hovering or focusing a bar shows its value; hovering or focusing a house shows the prediction, actual price and absolute error. The house groups and bars are focusable. Values are passed in from the engine, so the tooltips always show the latest computation. Replaces `PredBars`.
  - `LossBox`: L before → after with the difference, coloured green, red or neutral from `b < a`, `b > a` or no change. The colour transition is turned off under reduced motion.
  - `LossChart`: loss per iteration on a log axis, with axis labels and an emphasised run. Written for these slides because `RunsChart`'s fixed viewBox makes its text oversized at full width; `RunsChart` is unchanged.
  - `UpdateExplain`: gained an optional `notes` override (slide 2's wording). Slide 5 passes none, so its text is unchanged.
  - `LiveNet` gained an opt-in `big` (larger maximum size; dimmed elements stay readable at 62 % opacity). Default unchanged.
- **Slide 1.** The bars (original prediction when changed, current prediction, actual price) with hover and focus inspection. A two-sentence reading guide. The loss box coloured by the engine's result.
- **Slide 2.**
  - A four-step introduction ending "Backpropagation calculates gradients. Gradient descent uses those gradients to update weights and biases."
  - Why the gradient is subtracted: a sentence and a positive/negative table, with the selected parameter's row marked.
  - Each factor's explanation answers its question (starting value, update size, how L changes, amount of change, resulting value). Biases are explained as part of the computation.
  - The equation and explanation sit above a full-width network (420 high, about 1.2× the earlier labels). The house picker is removed: the network shows weights and biases, and the predictions cover all three houses.
  - "Apply the update" animates the parameter from its old to the engine's new value (900 ms, instant under reduced motion). The before/after/actual bars and the coloured loss box then appear automatically. The table is removed.
- **Slide 3.** No network. Three runs of 200 iterations from the starting parameters at rates chosen from an engine sweep of 0.000005–0.001:

  | η | Loss after 200 | What the losses show |
  |---|---|---|
  | 0.00001 | 4.847 | falls at every iteration, slowly |
  | 0.0002 | 1.927 | falls at every iteration, furthest |
  | 0.0004 | 20.632 | rises on 103 iterations, peaks at 408 and ends above its start |

  - One loss chart (selected run emphasised), with η, initial and final L, rises, the first update size ‖Δθ‖ from the engine's before/after records, and a reading computed from the runs.
  - For the slow run, the reading adds the iteration at which the suitable run reached the same loss.
  - Divergence is never claimed: none of the runs diverges.
- **Slide 4.** An illustrative landscape, kept out of the engine (`s3-landscape.ts`): L(w) = ¼w⁴ − w² + 0.3w + 2, L′(w) = w³ − 2w + 0.3.
  - **Critical points** (bisection, |L′| < 1e-12):
    - global minimum w = −1.4840, L = 0.5650;
    - ridge w = 0.1517;
    - local minimum w = 1.3322, L = 1.4123.
  - **Updates:** w ← w − η L′(w), recalculated at every position, at most 100 updates. A run counts as settled when |Δw| < 1e-4.
  - **Validated** for every slider position (η 0.005–0.5, log, 201 positions) × the four starts (−2.2, −0.6, 0.6, 2.2): |w| ≤ 2.17 inside the plotted [−2.5, 2.5], so nothing diverges.
  - **Behaviours:**
    - η 0.01 from −2.2: still moving after 100 updates.
    - η 0.1 from −2.2: settles at the global minimum in 12 updates.
    - η 0.45 from −0.6: oscillates across the minimum, 99 crossings.
    - η 0.1 from 2.2: settles in the local minimum.
  - **Controls:** four "Try" presets, a slider, η presets, start buttons, Start/Pause/Resume, Step, Reset, and inspection of any update.
  - **The relationship is explicit:** a causal chain (learning rate → update size → weight → computation → predictions → loss) and the statement that the curve does not change with η.
- **Removed.** `PredBars`, `StepCurve`, `S3Rate`, `S4Experiment`; `S3_PARAM`, `S3_RANGE`, `S4_RANGE`, `singleUpdate`, `paramCurve`; 20 unused CSS rules.
- **Tests.**
  - `learning-stage3-claims.test.ts`: slide 3's runs, readings and update sizes; slide 4's derivative, critical points, update rule, the boundedness grid and the four behaviours (33 tests with `learning-stage3-train.test.ts`).
  - `learning-stage3.spec.ts`: slides 1–4 rewritten. Bar values and tooltips against the engine, by hover and by keyboard focus; the box states. Slide 2's factors, apply, automatic bars and loss box, and no house picker. Slide 3's runs against independent `Trainer` runs. Slide 4's every update against the formula written out in the test, plus play/pause/resume/step/reset, the four behaviours and the curve unchanged by η. Slide 5, the Training Lab, axe in both themes and layout at five widths are kept.

## ADR-134 — Stage 3: the previous slide 2 kept beside the refined one, for comparison

**Context.** After ADR-133 refined slide 2 ("How does gradient descent update parameters?"), the user asked for the
previous implementation to be shown as another passage, so the two can be compared.

**Decision.** A sixth passage, placed directly after slide 2 (Section 1, passage 3): "How does gradient descent update
parameters? (previous version)". `s3-prev.tsx` holds the ADR-132 `S2Update` unchanged except that:

- its names are prefixed `s32p-` (every slide stays mounted, so they must not collide with slide 2's `s32-`);
- a callout at the top says it is the previous version, kept for comparison.

It still uses the same engine values (`firstUpdate`, `evaluate`), so both versions show the same numbers
(A→H1: L 11.174 → 9.817; full step 11.174 → 6.621). The later passages move to 4 (learning rates), 5 (landscape) and
6 (complete iteration), with their content unchanged. `LEARNING_STAGE3_PASSAGES` is now 6.

**Tests.** The Stage 3 e2e has a new test for passage 3 (note, table, both parameters applied against an independent
engine computation, house selector present, Before resets). Navigation, accessibility and layout loops cover six
passages. `stripped.ts` lists six Stage 3 routes.

## ADR-135 — Stage 3: the gradient traced house by house; the learning-rate passage as a guided experiment

**Targets, identified by title and content (not position).**

- "How does gradient descent update parameters?" — the current implementation is `S2Update` (`s3-params.tsx`): it alone has the explanation panel titled "∂L/∂θ: how the loss changes with this parameter" (`s2Notes`). The backup copy `S2UpdatePrev` (`s3-prev.tsx`, ADR-134) uses the shared panel's default title and is untouched.
- "How does learning rate affect parameter updates?" — `S3Rates` (`s3-lr.tsx`).
- "Exploring the learning-rate landscape" is **not** modified. The request's first specification asked for its redesign, but its later scope section says "Passage 4 — do not modify under any circumstances". The stricter, later instruction was followed.

**1. The gradient, traced (`s3-gradtrace.tsx`, used only by `S2Update`).**

When the ∂L/∂θ factor is selected, a compact block under the explanation shows where the three numbers come from:

- **House choice.** One button per house, each with its contribution ∂Lᵢ/∂θ.
- **Chain rule.** For the chosen house, every path from the parameter to Lᵢ = (ŷᵢ − yᵢ)², with each local derivative. It uses Stage 2's `weightChain`, `InteractiveEquation` and `DerivationPanel`, the backpropagation slide's own approach. For a bias, the same paths, whose last factor is ∂z/∂b = 1.
- **Engine check.** The derivation panel shows the result and the engine's back-propagated value side by side.
- **Mean.** ∂L/∂θ = ⅓(…) with the chosen house's term boxed.
- **Network.** Shows that house's forward values (`trace`), and highlights the selected factor's neurons and connections, or every path when the whole equation is selected.

Shared components are unchanged; the backup copy and slide 5 are unaffected. Unit tests check every parameter's chain on every house against the engine (1e-9), and the mean against `Trainer.step()`.

**2. The learning-rate experiment.** The statistics panel, the points list and the first-update-size figure are gone.

- **Causal chain.** One line: η → size of each update → weights and biases change → predictions change → loss is recalculated. Then one sentence: the gradient sets direction, η scales it, and the graph is loss against iteration, not against η.
- **Controls.**
  - Three scenario buttons, one learning rate at a time.
  - One Train button. It runs the engine's own `Trainer` live (2 iterations per frame; all at once under reduced motion) from the same start, and draws the curve as it trains.
- **Chart.** Fixed axes; earlier runs stay faded for comparison.
- **Reading.** One under the chart, computed from the run: the update size η produced (the first ‖Δθ‖, in proportion to the smallest rate's) and what the recalculated loss did.

Rates are unchanged (0.00001 / 0.0002 / 0.0004), confirmed by a new 14-rate sweep:

| η | Loss after 200 | Rises | Direction changes | First ‖Δθ‖ |
|---|---|---|---|---|
| 0.00001 | 4.847 | 0 | 0 | 0.0028 |
| 0.0002 | 1.927 | 0 | 0 | 0.0557 |
| 0.0004 | 20.632 (peak 408.26 at iteration 4) | — | 191 of 199 | 0.1115 |

"Alternating" is said only when the loss reverses direction on at least 75 % of iterations; no run diverges. `LossChart` (used only here) gained optional fixed axes.

## ADR-136: The final experiment — build and train your own neural network

**Route.** `#/learning/build-a-network` (page `buildNetwork`, nav link "Build" (full title on hover), after the Training Lab; the nav links sit slightly closer below 1200 px so the nine links keep to one row at 1024 px). The code is in `src/learn/final/` (`net.ts` model, `BuildNetwork.tsx` page, `final.css`). No other experiment, stage, the Training Lab or shared component changed behaviour. The only engine change is an added generator, `moons()` in `core/engine/datasets.ts`; no existing generator or protocol was touched.

**Flow.** Choose a pattern → build the network → train → watch the boundary → experiment again. The decision boundary is the large primary panel.

**The model (`net.ts`), all on the engine's `TrainingSession`.**
- **Network.** 2 inputs → the learner's hidden layers (tanh) → 1 sigmoid output. Binary cross-entropy, Adam, full batch, no shuffling.
- **Update.** One update = one pass over every point with the engine's per-example forward and backward passes, then one parameter step.
- **Boundary.** The regions and the boundary are `session.predict` over a grid covering the data's square (44² cells; 32² above 1200 parameters). The line is `contourSegments(grid, 0.5)`. The initial boundary is shown before training.
- **Fresh networks.** Any change to the dataset or architecture, and "Start a new experiment", create a new session with a new seed: fresh random connections and a fresh boundary. No predictions carry over.

**Datasets.** 120 points each, from the engine's seeded generators: two groups `gaussians(…, 3)`, XOR `xorClusters(…, 0.25)`, circles `circles`, two moons `moons(…, 0.1)` (new).

**Limits (from profiling the engine at 120–160 points).**

| Hidden layers | Params | ms per update |
|---|---|---|
| [8,8] | 105 | ~4 |
| [16,16,16] | 609 | ~15 |
| [32×4] | 3297 | ~25 |
| [32×5] | 4353 | ~42 |

So: at most 5 layers, 32 neurons per layer, and 3400 weights and biases in total. Four full layers fit; a fifth layer on top of them is refused. Each refusal shows a plain-language reason.

**Training controls.** One Train button, plus Stop / Continue and Start a new experiment. Training runs in `requestAnimationFrame`:
- 1 update per frame for the first 150 updates, so the boundary can be watched forming; then 3 per frame up to update 600; after that, as many as fit in 12 ms.
- A costly grid redraw gets a frame of its own.
- Measured with the largest allowed network: median frame about 20 ms, and Stop answers within one frame.

**Stopping rule (`Stopper`), from real results.**
- **Learned:** every point on the correct side for 30 consecutive updates.
- **Stopped improving:** 250 updates in which neither the loss fell by 1 % nor the number of wrong points went down.
- **Safety limit:** 4000 updates; the message says it was still improving and offers to continue.

Engine runs at the balanced step size:

| Network | Linear | XOR | Circles | Moons |
|---|---|---|---|---|
| none | learned 33 | stuck 300 (59 wrong) | stuck 327 (45) | stuck 617 (17) |
| [2] | learned | learned 104 | stuck 391 (16) | stuck 333 (18) |
| [4] | learned 38 | learned 65 | learned 250 | learned 246 |
| [8,8] | learned 30 | learned 43 | learned 60 | learned 141 |
| [32×4] | learned 31 | learned 37 | learned 48 | learned 61 |

**More training options** (collapsed by default):
- Adjustment size: Smaller / Balanced / Larger (Adam step 0.01 / 0.03 / 0.1). A change applies from the next update, resuming the same network from its checkpoint.
- "Continue training" after the network stopped improving or hit the limit.
- Nothing else is exposed: no epochs, optimisers, batches or initialisation.

**Interpretation.**
- Group A points are circles and group B squares, in two distinct colours; points on the wrong side get a red ring.
- Region colour strength follows the network's certainty.
- A compact legend, and one status sentence that reflects the actual outcome. For a stalled network without hidden layers it also says it can only draw a straight boundary.

**Tests.**
- Unit, `tests/unit/final-experiment.test.ts` (18 tests): datasets; limits; that the engine's parameter shapes match the built network; seeds; step sizes; the outcomes in the table above; and the stopping rule itself.
- e2e, `tests/e2e/final-experiment.spec.ts` (9 tests): compares the page's misclassified points (exact) and boundary (within 2 segments) with an independent engine replay at the same seed and update count, after dataset changes, builder changes, training, stop/continue and reset. Also covers options, responsiveness with the largest network, axe in light and dark, and layout from 1024 to 1920 px.

## ADR-137: The final experiment redesigned — an open workspace on two slides

**Context.** ADR-136 built the experiment as one long page. The redesign asks for an open-ended workspace: choose a pattern, build a network, see its untrained boundary, train it, understand the result, and try again. The decision boundary and the network diagram are the two main visuals. Scope stays the same: only this experiment and the engine support it needs.

**Two slides.**
- **Slide 1, "Choose a pattern":** five cards in one row at desktop widths (Two groups, XOR, Circles, Two moons, Spiral).
  - Each card's preview is drawn from that dataset's actual training points.
  - Cards have gentle depth and lift on hover (perspective plus `translateY`/`rotateX`). The preview's points are not distorted.
  - Reduced motion turns the transforms and the slide transition off.
- **Slide 2, the workspace:**
  - The boundary chart (largest) and the "Your network" panel sit side by side, with no tabs.
  - A compact pattern bar has "Change pattern". Choosing the same pattern again keeps the experiment; a different one starts afresh.

**Spiral.** `twoSpirals(n, seed, turns = 1.5, noise = 0.03)` in `src/core/engine/datasets.ts`.
- 160 points, seed 9, radius at most 1.2 plus noise. The existing `spiral()` generator is untouched.
- Validated with the stopping rule below; "new" means wrong among 40 unseen points:

| Network | Result |
|---|---|
| none | stopped improving, 46 wrong |
| [4] | stopped improving, 10–23 wrong |
| [8] | seed 1 learned (830 updates); seeds 2–3 stopped at 9 wrong |
| [16] | learned, ~550 updates |
| [8,8] | learned, ~300 updates |
| [16,16] | learned, ~200 updates |
| [16,16,16] | learned, ~130 updates; 0–1 new points wrong |

**Architecture changes create a fresh network.**
- Every change builds a new `TrainingSession` with the next seed and shows that network's real initial predictions, labelled "Before training".
- Nothing trains automatically. The diagram and the chart always come from the same model.
- Limits are unchanged (5 layers, 32 neurons, 3400 weights and biases), with plain-language reasons.

**Training sessions and stopping.**
- Train, Pause, and Resume training continue the same run.
- After a run ends, "Continue training" runs another bounded session on the same network. "Start over" makes the same structure from new random connections.
- `Stopper` (`STOP` in `net.ts`):
  - **Learned:** every point correct for 30 updates.
  - **Stopped improving:** no 1 % loss gain and no fewer wrong points for **400** updates. This was 250; 400 avoids stopping spiral networks that are still slowly improving.
  - **Safety limit:** **3000** updates *per session*. This was 4000 overall. The message says the network was still improving.
- A continued session on a network that already gets every point right uses `settles: false`, so it doesn't "learn" instantly. Its message says nothing about further improvement.

**Feedback (`src/learn/final/feedback.ts`).** Each message describes the result, explains it, and gives at most one suggestion with its reason. The decision stays with the learner. Diagnoses are chosen only from evidence:
- **learned;**
- **safety limit, still improving:** "went from X to Y";
- **mostly ambiguous points:** at least 4 of a point's 5 nearest neighbours are in the other group. The message says this is a property of the data;
- **close:** at most max(3, 5 %) wrong;
- **no hidden layer:** it can only draw a straight line;
- **very few neurons:** suggest a few more, with the reason;
- **otherwise stalled:** suggest another layer or Start over.

**Comparison.**
- When a network is replaced after training, the trained one is kept as the previous attempt (structure, boundary and wrong points).
- After the new one trains, the side-by-side view opens automatically (a switch below 1200 px). It shows both attempts on the same points and scale, with the architecture change, points now correct (green ring), points newly wrong, and a verdict: better / similar / worse, using a margin of max(2, 3 %).
- The message accepts that a bigger network may not help. Nothing is chosen automatically.

**Using the trained network.**
- "Test with your own points": click, or use the keyboard (arrows plus Enter), to place up to 12 diamonds showing the predicted group and how sure it is (`predictAt`).
- "Try new points": 40 unseen points from the same generator (seed + 1000 + round), as hollow markers, with a count of how many are correct.
- Neither ever becomes training data or triggers training.

**Discoverability.**
- Each control carries a short, permanent explanation (train row, builder, options).
- A one-time hint appears next to the control at first use: neurons, layers, continue, start over, test points, new points.
- There are no pop-ups or modal tours.

**Unchanged.** tanh hidden layers, a sigmoid output, binary cross-entropy, full-batch Adam (0.01 / 0.03 / 0.1), and the real `TrainingSession`. No other experiment, stage, the Training Lab or shared component behaviour changed.

**Tests.**
- `tests/unit/final-experiment.test.ts` (32): datasets, Spiral shape and validation, unseen points, ambiguity, `predictAt`, the stopping rule including `settles: false`, every feedback branch, and comparison.
- `tests/e2e/final-experiment.spec.ts` (12): every boundary, wrong count, comparison count, test-point probability and unseen count is checked against an independent engine replay with the same seed. Also covers responsiveness with the largest network, axe in light and dark on both slides, and layout from 1024 to 1920 px.

## ADR-138: The Build and Train workspace — data settings, activations, learning rate, live network, inspection, comparison

**Context.** Slide 2 of the final experiment (ADR-137) becomes a full workspace. Slide 1, the five datasets, the builder limits, other experiments and the Training Lab are unchanged. Everything shown is computed by the engine.

**Layout (desktop first).**
- The network panel is on the left and is the largest area. The decision boundary and the loss graph are stacked on the right: grid `minmax(0,1fr) minmax(360px,450px)`.
- The page widens to 1560 px for this slide only.
- At 1100 px and below it becomes one column. The results panel then puts the chart on the left, with the tools and loss graph beside it. There is no horizontal scrolling down to 760 px.
- No metric cards.

**Data settings (`net.ts`).** A data configuration is `{dataset, noise, trainPct, arrangement}`, and `dataKey` identifies it. Samples, noise and split each use their own seeded stream.
- **Split:**
  - slider from 50 to 90 % training, default 80;
  - stratified per group with a seeded shuffle;
  - at least 5 test points per group, with a note when the test set is small;
  - the engine's `Dataset` holds only the training rows, with the test rows in `test`, so test points never affect an update;
  - test points are drawn hollow.
- **Noise:**
  - None / Low / Moderate / High = 0, 0.15, 0.3 and 0.5 × the pattern's gap (linear 2.4, XOR 1.1, circles 0.7, moons 0.5, spiral 0.4);
  - Gaussian noise added to the coordinates; labels never change.
- **New arrangement:** fresh samples of the same pattern (`seed + 7919·arrangement`), with the current noise and its own split.
- Any data change keeps the trained model as a snapshot and starts a fresh untrained one.

**Activations and learning rate.**
- Each hidden layer has its own activation: Sigmoid (default), Tanh or ReLU. The output is fixed at sigmoid.
- The engine's initialisation is heUniform for ReLU and glorotUniform otherwise.
- A one-line description is shown for each activation in use.
- Learning-rate slider: 0.003, 0.01, 0.03 (default), 0.1, 0.3. Below it: "The learning rate controls how large each parameter adjustment is during learning."
- Any change keeps the trained model and creates a fresh one.
- Range chosen from sweeps with the stopping rule. Defaults are sigmoid [4] at 0.03 unless stated.

| Configuration | Result |
|---|---|
| sigmoid [4] | learns linear (~40 epochs), XOR (~230), circles (~210); stops improving on moons (15 wrong) and spiral |
| sigmoid [8] or tanh [4] | learns moons |
| relu [4] | can stop on XOR and moons, depending on the start (inactive neurons) |
| lr 0.003 | slow; plateaus (circles [8] stuck at loss 0.65) |
| lr 0.3 | fast; occasionally stuck with [8,8] |
| spiral: sigmoid [16,16]; tanh [16] or relu [16] | learns |
| moderate/high noise with [8,8] | test loss rises while training loss falls (overfitting) |

**Training.**
- Controls: Train / Pause / Resume / Continue training, Step (exactly one epoch), Stop and Start over.
- With full-batch updates, one epoch is one update. `Experiment.history` records training and test loss from epoch 0 (the untrained network). Test loss is evaluated without updating.
- The loss graph's x-axis is real epochs. It thins to at most 360 drawn points and adds no smoothing.
- Speed changes only the presentation:
  - **Slow:** one epoch every 700 ms, with a forward-then-update sweep through the network;
  - **Normal:** 1–3 epochs per frame, then the frame budget;
  - **Fast:** the frame budget from the start, with fewer redraws.
- The stopping rule (`Stopper`) and bounded sessions are unchanged from ADR-137. Stop is a fourth outcome with its own message.

**Live network (`LiveNet.tsx`).**
- Connections are drawn on a canvas:
  - colour shows the weight's sign and width its size;
  - opacity is scaled down for dense networks;
  - the connections the last update changed most (`highlightCount` = 3–24, about 1/7 of the connections) are dashed.
- Neurons are SVG. Their fill is the actual activation of the followed point (`Experiment.trace`, read from the engine's tape).
- Redraws are throttled during training and nothing is interpolated. Reduced motion skips the sweep.

**Inspection (`Inspector.tsx`).**
- Click or keyboard on a neuron (roving tabindex, arrows, Enter, Escape), or click near a connection.
- A small card (at most 310 px) appears beside the element with substituted numbers:
  - z: the three largest terms w·a (each opens its connection), the remaining terms as one sum, plus b;
  - a = activation(z); for the output, the percentage for group B;
  - the last update's ∂L/∂b and Δb.
- A connection shows w, its term w·a, its contribution to z, and the last update's ∂L/∂w and Δw (from the engine's `BatchRecord`).
- No tables.

**Comparison (`Snapshots`).**
- A trained model is kept per data configuration (at most 4). Untrained models are never kept.
- "Compare with previous model" is offered only after the current model finishes training, and only when a different trained model exists for exactly the same data. It is never opened automatically.
- A model on other data is never presented as an architecture comparison.
- The view shows both boundaries on identical points, side by side from 720 px, with a switch below that. It also shows:
  - training points now correct, or "no training point changed between correct and wrong";
  - the learner's points and the generated examples on both charts, each predicted by its own model, with disagreements ringed.

**Testing tools.**
- **Own points:** click, keyboard, or exact x/y entry (clamped to the drawn square). The page shows the predicted group and confidence, says there is no right answer, and never adds the point to training.
- **Generate new examples:** 40 points from the same generator and noise, from a seed range no arrangement uses. They are balanced, independent of any model, and marked correct or incorrect.

**Feedback.** Evidence-based branches in this order:
1. stopped;
2. learned (with an overfitting note when test loss rose);
3. safety limit;
4. overlapping groups (try less noise);
5. overfitting;
6. jumpy loss at a large learning rate (try a smaller one);
7. plateau at a tiny learning rate (try a larger one);
8. inactive ReLU neurons;
9. close;
10. no hidden layer;
11. few neurons;
12. stalled (another layer or Start over).

A bigger network is suggested only when the network is small.

## ADR-139: Build and Train refined — controls, inline comparison, testing kept apart from training, exact history, the execution trace

**Context.** A refinement of the ADR-138 workspace, not a redesign. Slide 1, the datasets, the curriculum, other experiments and the Training Lab are unchanged. Everything shown is still computed by the engine.

**Shared components touched (dependencies checked).**
- `core/engine/protocol.ts` gains two additive ops, `query` and `ask`. The core host throws for them, and the app worker answers them (`views/trace/scan.ts`). No existing op changed.
- `learn/trace/engine.ts` (`inProcessEngine`, used by tests) answers the same two ops. The level experiments that use it never send them.
- `views/trace/scan.ts` is new. It reuses `query.ts` and `diagnose.ts` unchanged.
- Everything else is in `src/learn/final`, which only the Build page imports.

**Layout.**
- Desktop-first at every width: grid `minmax(0,1.45fr) minmax(330px,1fr)`. The network is on the left; the boundary sits above the loss graph on the right; the training controls are above both.
- It no longer collapses to one column. This was validated at 1024, 1280, 1366, 1440 and 1920 with no horizontal scrolling.
- The execution trace is a section directly beneath the workspace.

**Controls.**
- One style for every control:
  - segmented buttons with `aria-pressed` (noise, speed, activation);
  - large custom range sliders: 10 px track with a filled part, 26 px thumb, labelled marks, native keyboard support (split, learning rate);
  - 34 px steppers.
- All controls have hover, focus-visible, active and disabled states.
- Learning rate:
  - an index slider over the five rates, which are about ×3 apart, so the slider is logarithmic;
  - the value shown is the engine's own (`exp.lr`);
  - the ends are labelled, with a short explanation;
  - changing it builds a new model and keeps the old one;
  - speed never touches it.
- Layer cards: layer number, remove, a neuron stepper, and a segmented activation choice (Sigmoid default, Tanh, ReLU). The output card says "Sigmoid (always)". "Add a layer" is the last card.
- "New arrangement" is now **Generate new data**: "Create a fresh set of points with the same pattern and data settings."

**Testing kept apart from training.**
- The training message (`feedback`) is set only when a session ends. Testing never changes it.
- Manual points and generated examples are derived from the shown state on every redraw, so stale predictions cannot survive a model change. Data changes clear them.
- The x/y inputs and the "Add point" button are removed. Points are placed by click, or with the keyboard cursor and Enter. Placing mode shows "Click anywhere on the chart to see how your network classifies a new point.", with Stop placing and Clear.
- A placed point shows "Predicted: Group B — estimated probability 99%" plus the note that this is an estimate, not a guarantee. It has no right or wrong mark.
- Generated examples report "The network classified N of the 40 new examples correctly (P% accuracy)". In a comparison, both models' counts are given.

**Comparison, inline.** It replaces the workspace grid in the same page:
- the header and trainbar stay; training is disabled with a reason;
- no second header;
- `scroll-margin-top` keeps it clear of the sticky site header.

It shows the identifiers of both models (structure, learning rate, epochs) and both boundaries side by side on the same scale, down to 1024 px. Points placed or generated appear on both, and disagreements are marked. "Back to workspace" returns with the points and examples kept. Availability is unchanged.

**Exact history (`net.ts`).**
- `Experiment` keeps checkpoints of the engine session (references to immutable tensors, optimiser state and RNG) under a 48 MB budget. When the budget is exceeded, the stride doubles and every other checkpoint is dropped.
- `at(epoch)` resumes from the nearest checkpoint and replays to that epoch. Replay is deterministic, so parameters and the last update are bit-identical to a run stopped there. An LRU cache holds 12 states.
- A read-only `ModelState` gives the network, calculations, grid, wrong points and predictions for any parameters.
- History controls: Previous epoch / Next epoch / "Epoch N of M" / Return to latest.
- The banner reads "Viewing an earlier training state — Epoch N". The loss graph shows a marker and the message is specific to the epoch.
- Train and Step are disabled while viewing; the model is never mutated.

**The execution trace (`TracePanel.tsx`).**
- **Recording.** On request, the worker records the run (`generate`) by training the same configuration on the same training rows from the same seed. Before anything is shown, the recorded final parameters are compared bit for bit with `exp.at(updates)`; a mismatch is reported and nothing is shown. Runs estimated above 6 M instructions are refused with the reason. Measured: XOR [4], 234 epochs = 567 k instructions, recorded in about 1.4 s.
- **Browsing.** The complete trace, 100 instructions per page. Queries by epoch, layer, stage, operation and text are scanned in the worker, segment by segment; the list shows up to 200 and the total is counted. There are predefined questions (largest loss, weight that changed most, plateau, tiny gradient, inactive ReLU) and free-form questions parsed by `interpret` into one of these, with "Understood as …" shown. Every answer lists the recorded instructions behind it.
- **Selecting an instruction.**
  - `jump` returns the engine's exact `ExecState`;
  - the workspace shows those parameters, plus the followed example's recorded z and a up to the layer reached, with later layers dimmed;
  - the instruction's layer and weights are highlighted;
  - the boundary, wrong points and loss marker match that state;
  - the position is given as epoch · example · stage · layer · step within the epoch · instruction of total;
  - the formula, a plain explanation and its recorded results are shown;
  - Previous/Next instruction and Return to latest are available.
- The trace and the network are always one state. Training more marks the recording as stale.

**Consequences.** History and trace views are exact, never interpolated. They cost a replay of at most one checkpoint stride (measured 20 ms for 4×32 at epoch 651). The trace is recorded only when asked for.

## ADR-140: Build section — exact feedback, a validated trace query system, continuous learning rate, compact architecture

**Context.** A targeted correction of the Build section (ADR-139), not a redesign. The engine, checkpoints and visualisations are unchanged.

**Decisions.**
- **Feedback.** The training message is decided by the exact count of wrong training points, never by how the session ended. It always gives held-out test points separately ("Test points (never trained on): 26 of 30 correct; four are on the wrong side"). Wrong training points get a solid ring; wrong test points and wrong new examples get a dashed ring, with a legend entry for each. Each round of new examples is a new seeded set, evaluated by the shown network and reported as "N of 40 correct. Two were classified incorrectly." Points the learner places show a predicted group and probability only. Once training stops, the boundary is drawn on a finer grid (96, or 64 for large networks), so near-boundary points are drawn on the side the network puts them.
- **Trace queries.** Every filter is optional, and filters combine by intersection. All filters set to "All" returns the whole trace. Results come 50 at a time (First / Previous / page number / Next / Last). The count separates visible rows, matching instructions and the run total. Changing a filter clears old results, and late replies are dropped. The free-form "Ask about the trace" input is removed. Questions state their rule and link every instruction they rest on, read in pages with the new additive `pick` op. Unit tests check every filter combination and each question against answers computed from `Experiment.at` (restored network states), not from the scanner.
- **Learning rate.** A continuous logarithmic slider over 0.003–0.3 with 1000 steps. The five rates are reference marks placed by log, and the slider position nearest each mark gives the mark exactly. A number field validates, clamps and rounds to three significant figures. A value is applied when the slider is released, or with Enter in the field. The value shown is exactly the optimiser's rate.
- **Architecture.** A layer strip (Input → Layer n → Output) with one editor for the selected layer: neuron count, activation, remove. The edited layer's column is highlighted in the network diagram.
- **Legends.** Connection colour shows the weight's sign and thickness its size; dashed marks the connections changed most. Neuron colour is the activation for the selected example, on a scale given for each activation. The loss chart is labelled Epoch / Loss (binary cross-entropy), has five ticks on each axis, a solid training curve, a dashed test curve and a marked latest point.

**Shared components touched.** `core/engine/protocol.ts` (additive `pick`, an `offset` on `query`), `core/engine/host.ts` (throws for trace ops, as before), `ui/engine.worker.ts`, `learn/trace/engine.ts`. Every unit test that imports these passes.

## ADR-141: Build refinement, and the home page and navigation rebuilt around the learning path

**Context.** A targeted refinement of the Build experiment (ADR-140) and a reconstruction of the home page and navigation. The mathematical architecture, the input features and the output activation are unchanged.

**Decisions.**
- **Training message vs. test results.** The training message describes the training set only ("All 160 training points are on the correct side of its boundary"), and generating new examples never changes it. The held-out test set has its own line, computed from the shown model ("The network classified 29 of the 30 test points correctly. One was classified incorrectly (dashed rings)."). Each round of new examples is evaluated by the current model and reported as soon as it is generated. Points the learner places show a predicted group and probability only.
- **Data settings** are open by default. The button closes and reopens them, and every setting is kept.
- **Noise** moves the same base sample. The base sample and the split do not depend on noise, and each point moves along one fixed seeded direction, scaled by the noise level. The chart's frame is the same at every level, so a change is seen as points moving (700 ms ease-out with fading trails; at once under reduced motion). A short note explains the effect and gives the mean displacement. A noise change is a fresh untrained model, trained on exactly these points.
- **Network colours.** Positive, negative and changed connections use more saturated, theme-specific colours. Every edge has a minimum opacity (0.35–0.65, depending on network size), so small weights stay visible. Changed connections are dashed and drawn wider. The selected neuron has a solid ring and the highlighted neuron a dashed one, so neither relies on colour alone.
- **Navigation** holds only the logo, Home and the theme selector. Every learning page is reached from the home page, whose four sections show the order of the path: Getting started → Understand neural networks (four numbered steps) → Understand how neural networks learn → Independent experimentation.
- **Names.** Pages are named by title only: Getting Started with Deep Learning, Inside a Neuron, From a Neuron to a Network, Understanding Network Architecture, How a Neural Network Makes Predictions, How Neural Networks Learn, Build and Train Your Own Neural Network. Page numbers are removed from titles, breadcrumbs, kickers, document titles and cross-references. Routes are unchanged.
- **Training Lab** is no longer a destination: it is removed from the allow-list (`available.ts`), so its address answers "not available". Its code and the pieces Stage 3 shares with it (`s3common.tsx`, `lab.ts`, `train.ts`) are kept; the Build experiment imports none of them.
- **Footer.** The two shared statements are removed, and nothing replaces them. Explanations inside experiments are unchanged.
