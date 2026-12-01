# Learning · How Neural Networks Learn · Stage 2: Gradients and Backpropagation — implementation report

Address: `#/learning/how-networks-learn/stage-2/1` … `/9`. You reach it from Stage 1's last slide ("Continue to Stage 2 →") or from the stage bar on any Stage 1 slide.

Decision record: ADR-121 in `docs/DECISIONS.md`. Screenshots (1280×800, after the guided steps): `reports/learning-stage2/`.

Nothing in Stage 2 changes a parameter. There is no gradient descent, no learning rate, and no training loop. Every "nudge" or "try" runs on a copy of the parameters.

## 1. Summary of each section

The stage bar shows Stage 1 as a link, Stage 2 as current, and Stage 3 as "not yet available". The progress bar has seven sections across nine slides. Every slide has a guided list of steps (done steps ticked, the current one highlighted).

**Section 1 · Gradients on a single neuron**
- **Slide 1, Nudging one parameter.** Stage 1's neuron (price = w × area + b, w = 0.4, b = 0, MSE = 19).
  - Choose w or b, nudge it up or down (w by 0.001, b by 0.5), then restore it.
  - A table shows each house's prediction before and after the nudge, and both MSEs, all from the engine.
  - A sentence says whether the loss went up or down, and by how much. For example, w 0.4 → 0.401 takes the loss from 19 to 18.878.
  - The steps ask you to do this for one parameter, restore it, then do the other.
- **Slide 2, The gradient.**
  - The definition, word for word from the spec.
  - Two tables of hand-made rates, ΔMSE/Δw and ΔMSE/Δb, for smaller and smaller changes (each row is a new run of the network).
  - "Compute the gradients (one backward pass)" then shows the engine's ∂MSE/∂w = −146.667 and ∂MSE/∂b = −3.333.
  - A table compares the manual change with the computed gradient (how each is obtained, how many parameters at once, approximate vs exact).
  - What the sign and the size mean.

**Section 2 · The chain rule**
- **Slide 3, A chain of effects.**
  - The analogy: warehouse → regional centre → customer, where 3 × 2 = 6.
  - Then the chain x → a → L, with a = 2x and L = a². The graph shows x = 3, a = 6, L = 36.
  - A note that x is an input, not a weight.
  - "Nudge x to 3.01" shows L rising by about 24 times as much (L = 36.2404).
- **Slide 4, The chain rule, step by step.** The equation ∂L/∂x = ∂L/∂a × ∂a/∂x is the control itself (section 4). The four guided steps are the spec's:
  1. Select a.
  2. Select ∂L/∂a.
  3. "Now inspect how the output a depends on the original input x."
  4. "Combine both local derivatives…"

  Each derivative's number appears under its fraction once it has been inspected, and the result once ∂L/∂x has been selected. The slide ends: ∂L/∂x = 12 × 2 = 24.

**Section 3 · A 2–2–1 network**
- **Slide 5, Following a weight through a 2–2–1 network.**
  - Inputs A = area ÷ 100 and R = rooms; two sigmoid hidden neurons; a linear output ŷ; and the loss L = (ŷ − y)² drawn as a box.
  - Every neuron shows its value from the engine, and every connection its weight. Choose one of the three houses.
  - Select any connection. Its source, its destination and its forward path to the output and the loss stay lit, and everything else fades. The panel gives:
    - its source value;
    - its destination;
    - the forward path with values;
    - what it contributes (weight × source value, part of z).
  - "Try ±0.1" shows the new prediction and loss, from the engine, on a copy. "Restore" goes back.
  - The steps ask for one weight into a hidden neuron and one into the output.

**Section 4 · A deeper network: 2–2–2–1**
- **Slide 6, Paths through a 2–2–2–1 network.**
  - Select a second-layer weight: "One path to the loss: H1 → G1 → Out → L".
  - Then a first-layer weight: "2 paths to the loss: A → H1 → G1 → Out → L, and A → H1 → G2 → Out → L".
  - Its chain-rule equation appears, one row per path. Terms are revealed one by one from the loss backwards ("Reveal the next term (k of 6)", or "Reveal all"). The result stays "?" until the chain is complete.
  - Every revealed symbol and fraction bar is selectable and lights its step in the network.

**Section 5 · Backpropagation**
- **Slide 7, Backpropagation, step by step.**
  - The definition, word for word from the spec, and two labelled boxes: the forward pass (solid, values above the neurons) and the backward pass (dashed purple, gradients below the neurons).
  - Four guided backward steps, each drawing its connections as backward and writing its gradients under the neurons:
    1. Loss → output: ∂L/∂ŷ = 2(ŷ − y), with numbers.
    2. Output → second hidden layer: ∂L/∂a_G = ∂L/∂ŷ × w(G→Out), then ∂L/∂z_G = ∂L/∂a × a(1 − a), for G1 and G2.
    3. Second → first hidden layer: ∂L/∂a_H = Σ ∂L/∂z_G × w(H→G) over both G neurons, then × a(1 − a).
    4. Weight gradients: ∂L/∂w(i→j) = ∂L/∂z_j × value_i, as a table of all 10 weights.
  - Every calculation is shown with its numbers substituted.

**Section 6 · Tracing one weight's gradient**
- **Slide 8, Tracing one weight's gradient.**
  - Select any of the 10 weights in the 2–2–2–1 network (A → H1 to start), and any house.
  - Its full chain-rule equation appears: one row per path, each a product of local derivatives. The guided steps ask you to select every fraction bar (with a count, e.g. "5 of 12"), then the result.
  - The result shows the sum and says "The engine's backward pass gives ∂L/∂w = … : the same number".

**Section 7 · Putting it together**
- **Slide 9, Putting it together.**
  - "Run the forward pass" shows all three houses' predictions and losses, and the MSE (11.174 lakh²). The neurons' values appear only then.
  - "Run the backward pass" relabels every connection with its ∂MSE/∂w (∇).
  - Select a weight to see ∂MSE/∂w = (three per-house gradients) / 3, with its value marked "unchanged".
  - The conclusion is the spec's sentence. A card names Stage 3 · Updating Weights and Observing Learning as next and "not available yet" (not a link).

## 2. Files created and modified

**Created**

| File | Purpose |
|---|---|
| `src/learn/learning/gradients.ts` | Reads forward values and gradients from one engine run: `traceAll` / `traceHouse` (per house: z, a, ŷ, loss, ∂ℓ/∂ŷ, and per layer ∂ℓ/∂z, ∂ℓ/∂w, ∂ℓ/∂b, ∂ℓ/∂input); `datasetGradients` (MSE and its mean gradients, for Stage 3); `neuronGradients` (Stage 1's neuron) |
| `src/learn/learning/chain.ts` | The chain rule written out: `introChain` (x → a → L), `weightChain` (every path and local derivative for one weight), `weightInfo`, `allWeights`, `chainMarks`, `rowMarks` |
| `src/learn/learning/equation.tsx` | `InteractiveEquation` (symbols and fraction bars as buttons inside the equation), `EquationExplain`, `selectionMarks` |
| `src/learn/learning/Stage2.tsx` | The nine slides |
| `src/learn/learning/StageBar.tsx` | The stage bar, shared by both stages (built stages are links) |
| `tests/unit/learning-stage2.test.ts` | 11 unit tests |
| `tests/e2e/learning-stage2.spec.ts` | 18 browser tests |
| `reports/learning-stage2/*.png` | Screenshots |

**Modified**

| File | Change |
|---|---|
| `src/learn/learning/experiment.ts` | Bedrooms for each house; the 2–2–1 and 2–2–2–1 networks, their inputs and node names, and a shared network store (`useNet`, `getNet`, `setNet`, `resetNet`); Stage 2 marked built |
| `src/learn/learning/Stage1.tsx` | Uses the shared stage bar. Slide 5's "Next" card now links to Stage 2. `Closing` and `Formula` are exported for reuse. |
| `src/learn/learning/format.ts`, `learning.css` | Number formats (`f3`, `num`); Stage 2 styles |
| `src/learn/page22/viz.tsx`, `page22.css` | `LayeredNet` optional props (off by default; Page 2.2 is unchanged): selectable connections, highlight set, backward connections, notes under nodes, boxed nodes, neuron spacing |
| `src/learn/router.ts`, `LearnApp.tsx`, `Shell.tsx` | Stage 2 route (`LEARNING_STAGE2_PASSAGES = 9`, `href.learning2`), page, breadcrumb |
| `tests/e2e/stripped.ts` | The 9 Stage 2 addresses are reachable |
| `tests/e2e/learning-stage1.spec.ts` | Stage 2 is now a link; Stage 3's address is the one that is "not found" |
| `docs/DECISIONS.md`, `docs/FUTURE-WORK.md` | ADR-121; Stage 2 marked built, and what Stage 3 can use |

## 3. How the chain rule and the gradients are calculated

**The gradients are the engine's**
- `traceAll` runs the network once on DL-VizLab's engine (`probe`, MSE loss) and reads the backward instructions it records:
  - `GRAD_INIT`: ∂ℓ/∂ŷ = 2(ŷ − y);
  - `GRAD_ACTIVATE`: ∂ℓ/∂z;
  - `GRAD_BIAS`: ∂ℓ/∂b;
  - `GRAD_MATMUL_W`: ∂ℓ/∂W;
  - `GRAD_MATMUL_X`: ∂ℓ/∂(input), absent for the first layer, because the inputs are data.
- Per house the loss is ℓ = (ŷ − y)². The MSE is the mean of the three, so ∂MSE/∂w is the mean of the three per-house gradients (`datasetGradients`).
- Slides 2, 7, 8 and 9 show these numbers.

**The chain rule is written from the same run's forward values**
- For the weight i → j, `weightChain` finds every path of neurons from j to the output. Along each path, from the loss back, it writes:
  - ∂L/∂ŷ = 2(ŷ − y);
  - ∂ŷ/∂a = the weight into the output;
  - for each hidden neuron on the path, ∂a/∂z = a(1 − a) (sigmoid), and ∂z/∂a_prev = the weight between them;
  - finally ∂z_j/∂w = the value the weight multiplies.
- Each term carries:
  - the expression it differentiates;
  - the values it uses;
  - its formula;
  - the formula with numbers substituted;
  - its value;
  - the graph elements it belongs to.
- The gradient is the sum over paths of the product along each path. A first-layer weight in the 2–2–2–1 network has 2 paths of 6 terms; a second-layer weight has 1 path of 4.

**Checks (unit tests)**
- The engine's gradients equal a backward pass written by hand, for every ∂z, ∂b and ∂w of both networks.
- `weightChain`'s total equals the engine's ∂ℓ/∂w for every weight and every house.
- The MSE gradients match central finite differences.
- Stage 1's neuron gives −146.667 and −3.333 (exact, and matched by finite differences).

## 4. How the interactive equations connect to the graph

- **Inside the equation.** `InteractiveEquation` draws each fraction as three buttons: the numerator symbol, the fraction bar (the derivative) and the denominator symbol. The result ∂L/∂w on the left is a fraction too, and each path of a multi-path gradient has a "through G1" button. Nothing sits in a separate selection panel. A symbol that appears more than once (a in ∂L/∂a and ∂a/∂x) is pressed everywhere at once.
- **A selection is a key:**
  - `sym:a` (a symbol);
  - `term:row:index` (one local derivative);
  - `row:n` (one path);
  - `lhs` (the result).
- **Key → graph.** `selectionMarks(chain, key)` turns the key into node ids and connections ("from-to") from the chain's own terms:
  - a symbol → its node;
  - ∂a/∂z → that neuron;
  - ∂z/∂a_prev → that connection and neuron;
  - ∂L/∂ŷ → Out, the loss, and the Out → L connection;
  - the result → the whole set of paths.

  `LayeredNet` keeps those lit and fades everything else, and marks them `data-lit` so the tests can check them.
- **Key → explanation.** `EquationExplain` shows the same selection's facts:
  - for a symbol, what it is and its forward value;
  - for a derivative, the source expression, the value used, the derivative and the numeric result (e.g. "From L = a² · Value used a = 6 · Derivative 2a · Result 2 × 6 = 12");
  - for the result, the product or sum. On slide 8 it also gives the engine's own value for comparison.

## 5. Tests and results

| Check | Result |
|---|---|
| Lint, format, typecheck, build | Pass |
| Unit tests: 1196 across 88 files, including 11 for Stage 2 and 7 for Stage 1 | All pass |
| `learning-stage2.spec.ts` (18), `learning-stage1.spec.ts` (14), `stripped-ui.spec.ts`, `page22.spec.ts` | All pass |
| Full active browser suite (Chromium) | 175 passed, 7 skipped (Level 3 and 4 layout tests, not reachable in the stripped interface), 0 failed |

**Browser tests (Stage 2)**
- **Navigation:**
  - the stage bar (Stage 2 current, Stage 1 a working link, Stage 3 not a link);
  - 9 passages;
  - the breadcrumb;
  - passage 10 is "not found".
- **Slide 1:** after each nudge, every prediction and the MSE equal `runNetwork` with the nudged values. The direction text and restore work. All three guided steps get ticked. Stage 1 still shows the ₹40 lakh prediction afterwards (nothing was stored).
- **Slide 2:** each manual rate equals one computed from engine runs. The engine gradients are −146.667 and −3.333. The definition is word for word.
- **Slide 3:** x = 3, a = 6, L = 36; the nudge gives 36.2404.
- **Slide 4, the equation itself:**
  - Its controls are inside the equation (a appears twice).
  - Selecting a lights node a only.
  - ∂L/∂a gives "2 × 6 = 12" and lights a → L only; ∂a/∂x gives "2" and lights x → a only.
  - The result "12 × 2 = 24" lights the whole chain.
  - Numbers appear under the fractions only after inspection; all four guided steps get ticked.
- **Slide 5:**
  - Values equal `traceHouse`.
  - Selecting A → H1 lights A, H1, Out, L and their connections, and fades R, H2 and the other connections.
  - The tried change gives the engine's new prediction and loss, and the network's own value is unchanged.
  - Switching house updates the values.
- **Slide 6:**
  - H1 → G1 has one path; A → H1 has two (two equation rows).
  - Terms appear 2 → 4 → 12, and the result is "?" until the chain is complete, then equals the engine's ∂L/∂w.
  - Selecting ∂a_G2/∂z_G2 lights G2, not G1.
- **Slide 7:**
  - ∂L/∂ŷ, ∂L/∂a and ∂L/∂z for G1, G2, H1 and H2 equal the engine's values for the 140 m² house.
  - Backward connections grow 0 → 1 → 3 → 7 → 11, and the notes under the neurons match.
  - The weight table has 10 rows equal to the engine's ∂L/∂w.
- **Slide 8:** for A → H1, H2 → G1 and G2 → Out on the 210 m² house:
  - every local derivative's result equals `chain.ts`, and every graph element it names is lit;
  - the total equals the engine's gradient, and the slide says so.
- **Slide 9:**
  - Predictions, losses and MSE equal `datasetGradients`.
  - The backward pass relabels the connections with ∂MSE/∂w.
  - H1 → G2's averaged gradient is shown in full.
  - The conclusion is word for word, and the Stage 3 card has no link.
- **No weight updates:** after trying changes, running all backward steps and both passes, the networks still give their starting predictions and weights.
- **Accessibility:** axe (WCAG 2.1 AA) on all 9 slides after interaction, in light and dark themes, finds no violations.
- **Layout at 1920, 1440, 1366, 1280 and 1024 px wide:**
  - no page overflow and no clipped control, at full width;
  - from 1280 px up, every equation (including the 12-term first-layer gradient) fits without scrolling.
- **At 1280×800, on screen together:**
  - slide 4: the equation and the graph;
  - slides 5, 7 and 8: the network;
  - slide 7: the step button.

## 6. Limitations and open points

- **The networks:**
  - The hidden-layer networks' parameters were set by hand, to give plausible predictions (MSE 8.4 and 11.2 lakh²) and readable gradients. They were not trained, which suits Stage 3, where they will be.
  - Stage 1's single neuron cannot show a chain through hidden layers, so Sections 3–7 use the 2–2–1 and 2–2–2–1 networks on the same houses and loss. Section 1 stays on Stage 1's neuron.
- **Display:**
  - Numbers are rounded to 3 decimals (1 for values of 100 or more).
  - A product of rounded factors can differ from the shown result in its last digit; the result is always computed from unrounded values.
- **Selecting connections:**
  - Where two connections cross, their press areas overlap at the crossing point, so a click there selects the one drawn on top. Clicking elsewhere along the line, or using Tab and Enter, selects either.
- **Layout:**
  - On slide 9, after the backward pass, the gradient labels on the crossing first-layer connections sit close together.
  - Between 1024 and 1279 px, the 12-term equation scrolls sideways inside its own box.
- **Not in Stage 2, by design:**
  - Biases have gradients (slide 7 says ∂L/∂b = ∂L/∂z), but only the weights are traced and selectable.
  - Gradient descent, learning rate and updates belong to Stage 3. `datasetGradients`, `neuronGradients`, `setNet` and `setParams` are ready for it.
- **Testing:** Chromium only; mobile not optimised or tested, as for the earlier pages.
