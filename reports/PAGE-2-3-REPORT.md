# Page 2.3 · From Inputs to Predictions: implementation report

Address: `#/page-2-3/1` … `#/page-2-3/9`. You reach it from Home ("Page 2.3 · From Inputs to Predictions") or from the navigation bar ("Inputs to Predictions").

Decision record: ADR-119 in `docs/DECISIONS.md`. The planned activation-function experiment is recorded in `docs/FUTURE-WORK.md`. Screenshots (1280×800): `reports/page23/`.

## Audit before building

**Shared pieces reused:**
- **Passage shell:** `src/learn/passages/PassagePage.tsx` (progress bar, previous and next, keys, swipe, kept state).
- **Network diagram:** Page 2.2's `LayeredNet` (values, connection highlighting, labelled travelling values, layer bands).
- **Formatting and display pieces:** Page 2.1's `num`, `LabelText`, `ScoreScale`, email data and `NeuronTrace` type.
- **Plot styling:** the shared colour tokens and Page 2.2's class colours.
- **Engine:** `probe`, the forward computation that Pages 2.1 and 2.2 also use.

**What the engine provides:** for every layer, the weighted sum before the bias (u), the pre-activation value (z) and the output (a). Its activations are linear, sigmoid, tanh, ReLU and softmax. It has no step function.

**Not modified:** Pages 2.1 and 2.2, and the engine. The only shared change is the navigation styling, needed for the sixth link (see section 2).

## 1. Passages and interactions

The spec's two main passages and closing activity are three sections:

| Section | Passages |
|---|---|
| 1 · From Network Computations to Prediction | 1–4 |
| 2 · Why Do Neurons Perform These Computations? | 5–8 |
| 3 · Putting It All Together | 9 |

**Section 1: From Network Computations to Prediction**

1. **A network with two hidden layers.** The 4–2–2–1 network on Page 2.1's four email characteristics (L, W, S, F). Selecting a layer highlights it and says what it does in this network. Layers are not re-defined.
2. **Follow the computation.** Choose any of the eight emails, then go through seven stages:
   1. the four inputs enter;
   2. hidden layer 1 computes (the inputs travel to it as labelled values);
   3. its outputs travel to hidden layer 2;
   4. hidden layer 2 computes;
   5. its outputs travel to the output neuron;
   6. the output neuron produces the score;
   7. the threshold gives the prediction, shown on the score scale beside the actual label.

   The current stage's layer is highlighted, and a layer's values appear once it has computed. Selecting any computed neuron shows its calculation: incoming values, weight × value contributions, sum, bias, pre-activation z, activation and output. Controls: Back, Next stage, a numbered stage list, Replay (plays every stage in order, with Pause) and Restart.
3. **From a score to a decision region.** A plot of the network's predicted regions, next to the network running on the selected email:
   - The plot is labelled as a **two-dimensional slice** of the four-dimensional input space. Wording (W) and formatting (F) are the axes; links (L) and sender (S) are held at fixed values, chosen with two 0/1 switches.
   - Only the emails that lie on the slice are drawn.
   - Selecting a point highlights it and runs that email through the network, showing each layer's values, an inspectable neuron, the score, the prediction and the actual label.
   - A sentence names the region the point lies in, which matches the prediction.
   - Choosing an email from the list moves the slice to that email's L and S values.
4. **Forward propagation.** The term is introduced only here, after the learner has followed the computation, with the spec's definition. Output score, Prediction and Actual label are shown on three separate cards for any email, and the forward pass can be replayed below.

**Section 2: Why Do Neurons Perform These Computations?**

5. **Why do neurons need bias?** One neuron with fixed weights (1, 1), on eight points.
   - **Without bias:** the boundary passes through the marked origin, and 4 of 8 points are correct.
   - **With bias:** a slider (−4 to 2) shifts the boundary, and its equation x₁ + x₂ = −b updates. At b = −2.5, 8 of 8 are correct.
   - The weights never change. The page says the boundary keeps its direction and only shifts, and makes no claim that bias adds nonlinearity.
6. **Straight boundaries and beyond.** Four steps:
   1. a dataset one straight line separates (8 of 8);
   2. XOR with one straight line (3 of 4, recalled from Page 2.2);
   3. XOR with a small network's curved, banded regions (4 of 4), with a note that the boundary is curved, not made of straight pieces;
   4. a line in 2-D, a plane in 3-D (a labelled illustration), and a hyperplane in higher dimensions (w·x + b = 0).
7. **Why do we need activation functions?** One 2–2–1 network with the same weights in both configurations. A switch compares:
   - **A:** no activation in the hidden layer;
   - **B:** sigmoid in the hidden layer.

   Each configuration shows the network's regions from the engine, a table of all four inputs, and the number correct. Configuration A also shows the single equation the whole network collapses to. A note says the comparison is about what each network can represent, not about accuracy.
8. **Common activation functions.** One card each for Step, ReLU, Sigmoid and Tanh, with its formula, a graph drawn from computed values, its output range and its typical use. Step's card notes its role in early perceptrons and why it is generally unsuitable for gradient-based training. No comparison experiment: it is recorded for later.

**Section 3: Putting It All Together**

9. **Closing activity.** A small network (Passage 7's sigmoid configuration) on any of the four XOR inputs, with the output neuron's calculation and its score, prediction and actual value. Three questions follow, on bias, activation functions and forward propagation. Each answer's feedback quotes the network's own numbers, and a short summary appears once all three are answered correctly.

## 2. Files created and modified

**Created**

| File | Purpose |
|---|---|
| `src/learn/page23/data.ts` | Fixed networks and data: the 4–2–2–1 email network, the slice definition, the bias neuron and points, the separable dataset, the XOR points, the activation-comparison network |
| `src/learn/page23/compute.ts` | `runNet`, `scoreGrid`, `composeLinear`, `activationValues`, `step`, `predict`, `correctCount` |
| `src/learn/page23/viz.tsx` | `RegionPlot` (regions, selectable points, boundary line, origin), `ActGraph`, `NeuronInspect`, `PlaneSketch` |
| `src/learn/page23/passages.tsx` | The nine passages, and the forward-pass component used by Passages 2 and 4 |
| `src/learn/page23/Page23.tsx`, `page23.css` | Page configuration and styles |
| `tests/unit/page23-math.test.ts` | 14 maths tests |
| `tests/e2e/page23.spec.ts` | 19 browser tests |

**Modified**

| File | Change |
|---|---|
| `src/learn/router.ts`, `available.ts`, `LearnApp.tsx`, `Shell.tsx`, `pages/Home.tsx` | Route, allow-list entry, page, navigation link, breadcrumb and Home button |
| `src/learn/learn.css`, `src/learn/page21/page21.css` | So the sixth navigation link fits: below 1200 px the links sit closer, and on passage pages the header spans the page's width |
| `tests/e2e/stripped.ts`, `stripped-ui.spec.ts` | The 9 passages are reachable, and the navigation has six links |
| `docs/DECISIONS.md`, `docs/FUTURE-WORK.md` | ADR-119, and the planned activation-function experiment |

## 3. How the computations and decision boundaries are generated

**Forward passes (`runNet`)**
- One engine `probe` of the whole network gives each layer's u, z and a.
- Each neuron's contributions come from engine runs of that layer alone, on its actual inputs, one input at a time.
- Each layer's inputs are the previous layer's outputs from the same pass.
- The prediction is `score ≥ 0.5`.

**Decision regions (`scoreGrid`)**
- The network is run on a 40 × 40 grid of the plane, in one engine pass, and each cell is shaded by its predicted class.
- Nothing is drawn by hand. The only lines drawn are the boundary w·x + b = 0 for the bias neuron and for the collapsed linear network, and the tests check both against the shading and the equations.

**Passage 3's slice**
- Each grid point is the input (L, W, S, F), with W and F varying and L and S held at the chosen values.
- The page says the plot is a slice of a four-dimensional space and draws only the emails on that slice.

**Linear collapse (`composeLinear`)**
- With linear hidden layers, the layers are multiplied out into one affine map (W ← Wₖ·W, b ← Wₖ·b + bₖ).
- For the page's network, the output's z = 60A + 60B − 4.5.
- The unit tests compare this with the engine's z at 200 random points. A second check uses a three-layer linear network.

**Activation functions (`activationValues`)**
- Sigmoid, tanh and ReLU are the engine's own activations, run on one neuron with weight 1 and bias 0.
- Step is not an engine activation, so it is defined as `z ≥ 0 → 1`, and tested to equal the sigmoid-threshold rule. It is used only for its graph.

**The networks (fixed, set by hand, all sigmoid unless noted)**

| Network | Parameters | Result |
|---|---|---|
| 4–2–2–1 email network | H1 = σ(6L + 6W + S + 6F − 3); H2 = σ(6L − 6W − 6F + 9); G1 = σ(8H1 + 8H2 − 12); G2 = σ(−8H1 − 8H2 + 12); Out = σ(5G1 − 5G2) | All 8 emails correct; every score at least 0.45 from the threshold |
| Bias neuron | z = x₁ + x₂ + b | Without bias: 4 of 8. With b = −2.5: 8 of 8 |
| Separable dataset | z = 4x₁ + 4x₂ − 5.6 | 8 of 8 |
| Activation comparison (2–2–1, same weights in both) | H1 = 10A + 10B − 5; H2 = −4A − 4B + 6; Out = σ(10H1 + 10H2 − 14.5) | Sigmoid hidden: XOR, 4 of 4. Linear hidden: z = 60A + 60B − 4.5, 3 of 4 |

## 4. Tests performed and results

| Check | Result |
|---|---|
| Lint, format, typecheck, build | Pass |
| Unit tests (1098), including 14 Page 2.3 maths tests; gradient check (54), parity (18), determinism (8) | All pass |
| `tests/e2e/page23.spec.ts` | 19 passed |
| Full active browser suite (Chromium) | 144 passed, 7 skipped (hidden pages, ADR-115), 0 failed. After a last Passage 4 change (one email picker), the Page 2.3 and stripped-UI specs were re-run on the final build: 22 passed. |

**Mathematical (unit tests)**
- **Network values:** every neuron of the 4–2–2–1 network matches a by-hand calculation to 12 decimal places (contributions, sum, bias, z, output), on all 8 emails.
- **Layer hand-over:** each layer consumes the previous layer's outputs.
- **Predictions:** all 8 emails are classified correctly, with margins.
- **Slice:** grid cells equal the network evaluated on the chosen slice, and the slice's regions are not a single line.
- **Bias:**
  - the boundary is exactly x₁ + x₂ = −b, checked at several biases with points on and either side of it;
  - the direction stays fixed;
  - 4 of 8 without bias, 8 of 8 with it.
- **Linear collapse:** the engine agrees with z = 60A + 60B − 4.5 at 200 points, and a three-layer linear network collapses too. The linear configuration gets 3 of 4.
- **Nonlinear configuration:**
  - it computes XOR;
  - the two configurations have identical weights;
  - its regions cross the same grid row more than once.
- **Activations:**
  - sigmoid, tanh and ReLU match their formulas over [−8, 8];
  - their ranges: step {0, 1}, ReLU [0, ∞), sigmoid (0, 1), tanh (−1, 1);
  - step(z) equals the sigmoid-threshold rule.

**Browser tests, each checked against `compute.ts`**
- **Navigation:** Home and navigation-bar links, 9 progress segments, sections, the last passage.
- **Passage 1:** the network's shape and each layer's role; "forward propagation" does not appear yet.
- **Passage 2, on all 8 emails:**
  - input values;
  - 8 travelling values at stage 2;
  - each layer's values appearing at its stage, and the hand-over text;
  - the score and prediction;
  - all 5 computed neurons inspected: contributions, bias, z and output.

  Also: back, restart (values cleared), replay through all 7 stages.
- **Passage 3, on all four slices:**
  - shaded cells equal the engine grid (1,600);
  - points equal the emails on the slice;
  - each point: per-layer values, score, prediction, inspection, and the region under the point agreeing with the prediction.

  Choosing an email moves the slice to it.
- **Passage 4:** the definition; the score, prediction and actual-label cards on all 8 emails; replay to the end.
- **Passage 5:**
  - bias off: the origin is marked, 4 of 8, and the line goes through the origin;
  - bias on: −2.5 gives 8 of 8;
  - typed values (−1, 1.5, −4) and a mouse drag: shaded cells, count and equation match, and both ends of the drawn line satisfy x₁ + x₂ = −b;
  - the page makes no nonlinearity claim.
- **Passage 6:** all four steps; the counts; the regions against the engine grid; the closing statement.
- **Passage 7:** both configurations' regions against the engine grid; the table and count; the collapsed equation; the no-accuracy-claim note.
- **Passage 8:** four cards with formulas and ranges. Every point of each drawn curve is checked against `activationValues`. The step derivative note and the "comes later" note are present.
- **Passage 9:** score and prediction on all four inputs; wrong-answer and right-answer feedback quoting computed numbers; the summary after 3 of 3.
- **Reduced motion:** values appear at once, and nothing travels.
- **Accessibility:** axe (WCAG 2.1 AA) on all 9 passages after interaction, in light and dark themes, finds no violations.
- **Desktop layout at 1920, 1440, 1366, 1280 and 1024 px wide:** no horizontal overflow, no clipped control, figure or table, full-width content, and the header on at most two rows.
- **At 1280×800,** measured from the top of the page:
  - Passages 1, 2, 3, 5, 6 and 7 have their diagram or plot on screen together with its main control or result (stage controls, slice sentence, count, collapse equation).

## 5. Known limitations

- **Testing coverage.** Testing ran only in Chromium (headless). Mobile was not optimised or tested, as asked. Screen readers were not tested beyond axe and keyboard access.
- **Passage 3's slice.** It shows a few emails per slice (one to four), because only emails with the chosen links and sender values lie on it. This is the correct consequence of plotting a slice, and the page says so.
- **Passage 6's plane** in 3-D is a labelled illustration, not computed data. It shows the idea of a flat boundary, and the 2-D line next to it is computed.
- **Below the window at 1280×800:**
  - the stage panel's lower part on Passage 2 when a neuron is inspected;
  - the forward pass on Passage 4 (below the definition and the three cards);
  - the questions on Passage 9;
  - the activation cards' text on Passage 8.
- **Fixed timing.** Values travel for 1.2 s, and Replay moves on every 2.4 s. Pause stops it.
- **Navigation at 1024 px.** The header takes two rows (brand above the links), 99 px high. From 1100 px up it fits on one row.
- **Future work.** The activation-function exploration experiment is planned, not built. See `docs/FUTURE-WORK.md`.
