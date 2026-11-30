# Page 2.1 · From a Neuron to a Network: implementation report

Address: `#/page-2-1/1` … `#/page-2-1/16`. It is reachable from Home ("Page 2.1 · From a Neuron to a Network") and from the navigation ("Neuron to Network"). Decision record: ADR-116 in `docs/DECISIONS.md`. Screenshots: `reports/page21/`.

## 1. Overview

**The page.**
- Sixteen passages, one on screen at a time, in three components:
  - the email problem (1–4);
  - one artificial neuron (5–11);
  - a 4–3–1 network (12–16).
- One scenario runs through the whole page. Is an email suspicious? The four characteristics are encoded as 0/1 inputs, with a set of eight emails.

**Where the numbers come from.**
- Every number on the page is computed by the DL-VizLab engine (`probe`). The page writes no number by hand: inputs, contributions, weighted sum, z, activation, score, hidden outputs, values carried on connections, final score, and the predicted label.
- The predicted label always comes from the configured threshold, never from a literal 0.5.

**The two mandatory requirements, proved by tests, not only drawn:**
- **Passage 11.** The eight emails are not linearly separable, and the proof is not XOR. A certificate shows it. A 200,000-point seeded search finds no neuron that beats 7 of 8, and an engine-run witness reaches 7 of 8.
- **Passages 12–16.** A genuine 4–3–1 forward pass. The output neuron is probed on the hidden layer's actual outputs. The network classifies all 8 emails correctly.

## 2. Passage-by-passage status

All 16 passages are implemented. "Tested" means an automated browser test drives the interaction and checks the result. Where values are shown, they are compared with the computation imported from `src/learn/page21/compute.ts`.

| # | Title (short) | What the learner does | Status |
|---|---|---|---|
| 1 | Can we identify a suspicious email? | Opens the highlighted email in an inbox, inspects its parts (sender, subject, body, link, layout), judges it, and sees the actual classification. No neural-network vocabulary. | Implemented, tested |
| 2 | What makes an email suspicious? | Selects the characteristics the email shows (L, W, S, F marked on the email), then gets feedback for each one. | Implemented, tested |
| 3 | One sign or several? | Picks the more suspicious of two emails (one sign versus three); both actual labels and signs are revealed, plus the takeaway. | Implemented, tested |
| 4 | Toward an artificial neuron | Continue: four characteristics converge on one unit that produces one output. | Implemented, tested |
| 5 | Meet the neuron | Selects the neuron (by click or keyboard) to read its role. | Implemented, tested |
| 6 | Inputs | The email's 0/1 inputs in a table and on the diagram. The learner inspects an input, then sends the inputs to the neuron as animated packets. | Implemented, tested |
| 7 | Inside the neuron | Five stages, stepped forward and back: inputs, contributions (w·x per input), weighted sum + bias = z, sigmoid, score. Every value comes from the engine. | Implemented, tested |
| 8 | Score and threshold | A threshold slider (0.05–0.95, starting at the configured value) and a score scale. The predicted label changes; the actual label never does. | Implemented, tested |
| 9 | Weights and bias | Sliders for the four weights and the bias (−4 to 4). The diagram, z, score and predicted label update together; Reset. | Implemented, tested |
| 10 | Other emails | The same fixed neuron runs on all 8 emails, with score, predicted and actual labels for each. Summary: right on 6 of 8. | Implemented, tested |
| 11 | Where one neuron fails | The learner tunes the weights against all 8 emails. A live count shows the best result so far; a trade-off note names which email broke ("Fixing Your Bank made Corner Bookshop incorrect."). The 7-of-8 witness can be reached. "Why?" gives the reason from the equal-sums certificate. | Implemented, tested |
| 12 | Add more neurons | The single neuron becomes the 4–3–1 network (15 connections). Selecting a neuron highlights its connections. | Implemented, tested |
| 13 | The hidden neurons | Picks H1, H2 or H3: each gets the same inputs, does its own calculation, and gives its own output. | Implemented, tested |
| 14 | Outputs become inputs | Inspects neurons and connections. Hidden outputs are computed, then travel to Out. A connection shows its value only once its source has computed it. | Implemented, tested (including keyboard selection of a connection) |
| 15 | Layers | Selects the input, hidden or output layer to read its role. | Implemented, tested |
| 16 | Follow the complete network | Any of the 8 emails; six stages (inputs, hidden computation, hidden outputs, sent to Out, final score, classification) with Step, a stage picker, Inspect and Replay. Ends on the question for Page 2.2. | Implemented, tested on all 8 emails |

## 3. New files

| File | Purpose |
|---|---|
| `src/learn/page21/data.ts` | Scenario: the four characteristics, eight emails, threshold, the single neuron's parameters, slider range, and the network's parameters |
| `src/learn/page21/compute.ts` | `neuronTrace`, `networkTrace` and `classify`, all on the engine's `probe` |
| `src/learn/page21/viz.tsx` | The page's own visual components: email view, feature tiles, prediction pair, score scale, neuron figure, network figure, value packets, narrow and reduced-motion hooks |
| `src/learn/page21/Page21.tsx` | The passage carousel: progress, previous and next, keys, swipe, address, state kept |
| `src/learn/page21/component1.tsx` | Passages 1–4 |
| `src/learn/page21/component2.tsx` | Passages 5–11 |
| `src/learn/page21/component3.tsx` | Passages 12–16 |
| `src/learn/page21/page21.css` | Page-local styles on the site's tokens; label colours with AA contrast in both themes; reduced-motion rules |
| `tests/unit/page21-math.test.ts` | 12 maths tests |
| `tests/e2e/page21.spec.ts` | 22 browser tests |
| `reports/page21/*.png` | Screenshots |

## 4. Modified files

| File | Change |
|---|---|
| `src/learn/router.ts` | Route `page21` with passage 1–16; `href.page21(n)` |
| `src/learn/available.ts` | Page 2.1 added to the ADR-115 allow-list |
| `src/learn/LearnApp.tsx` | Renders `Page21` |
| `src/learn/Shell.tsx` | Navigation link "Neuron to Network"; breadcrumb |
| `src/learn/pages/Home.tsx` | Button "Page 2.1 · From a Neuron to a Network" |
| `tests/e2e/stripped.ts`, `tests/e2e/stripped-ui.spec.ts` | The reachable list includes the 16 passages; the navigation has four links |
| `docs/DECISIONS.md` | ADR-116 |

No other curriculum, engine code or dependency was changed. No library or backend was added.

## 5. Computation architecture

```
data.ts  (inputs, parameters, THRESHOLD)
   │
compute.ts
   neuronTrace(x, w, b)
     probe(4→1 sigmoid model, x)
       → u (sum before bias), z, a = score
     contributions: probe(model, eᵢ·xᵢ) with only input i on
   networkTrace(x)
     probe(4→3 hidden) → hidden z, a
     probe(3→1 output, run.L1.a) → output z, score   ← consumes the actual hidden outputs
   classify(score, threshold = THRESHOLD)
   │
component*.tsx  → read the traces only; no arithmetic on displayed values
```

- **Weights.** Input-major (`W[i·units + j]`), the engine's own layout.
- **Rounding.** Values are rounded only for display:
  - inputs to 0 places;
  - parameters to 1;
  - sums and z to 2;
  - scores and hidden outputs to 3.
- **Threshold.** Comparisons use the unrounded score against the configured threshold.

## 6. Mathematical validation (`tests/unit/page21-math.test.ts`, 12/12)

**The scenario and the single neuron.**
- The scenario is consistent: 8 distinct emails, binary inputs, both classes present.
- `neuronTrace` equals a by-hand σ(Σwᵢxᵢ + b) to 1e-12.
- Each contribution equals wᵢxᵢ, and the contributions sum to u.
- `classify` uses the threshold and is inclusive at equality.
- Main email (1,1,1,0) with w=(2,1,1.5,0.5), b=−2: z=2.5, score 0.924, predicted suspicious, which is correct.

**Passage 11: no neuron separates all eight.**
- Certificate: suspicious {bank-pin (0,1,0,0), supplier (0,0,0,1)} and legitimate {newsletter (0,1,0,1), meeting (0,0,0,0)} have equal input sums.
- Hence for any w and b, z(bank-pin) + z(supplier) = z(newsletter) + z(meeting). Both suspicious z's > t and both legitimate z's < t together is impossible.
- Search: 200,000 seeded random neurons, best 7 of 8.
- Engine witness: w=(0.5,0.5,0,−0.5), b=−0.5 gets 7 of 8. The page's fixed neuron gets 6 of 8.

**The network.**
- The hidden values equal σ(W·x + b) by hand.
- The output's inputs are exactly the hidden outputs, and its score equals σ(v·h + c) by hand.
- The network predicts all 8 emails correctly.
- The three hidden outputs differ.
- Two runs are bit-identical (determinism).
- Main email: hidden (0.953, 0.881, 0.119), score 0.997.

**Browser.** `page21.spec.ts` compares every value the page shows with these same functions:
- Passage 7: contributions, z, activation and score;
- Passages 9–10: scores and labels;
- Passage 11: per-email correctness;
- Passages 13, 14 and 16: hidden outputs, carried values and final score, for all 8 emails.

## 7. Interaction and responsive results

**Navigation (tested).**
- Progress segments with `aria-current`.
- Previous is disabled on Passage 1 and Next on 16.
- The left and right arrow keys move between passages. They are left to sliders: a test checks that a slider moves and the passage does not.
- Touch swipe of at least 60 px moves next or previous; a 30 px swipe does not.
- The address follows the passage.
- A passage keeps its state when the learner comes back.

**Interactions (tested).** Every passage's controls, as listed in section 2: sliders (threshold, weights, bias), email switching, neuron, connection and layer inspection, and step, stage, inspect and replay in Passage 16.

**Reduced motion (tested).**
- Value packets are not animated, and fades and line-drawing are off.
- Passage 16's replay uses a shorter interval, and values arrive at once.

**Responsive.**
- Checked on all 16 passages at 1440, 1024, 768, 390 and 320 px: no horizontal overflow and no page errors.
- At 640 px and below, the neuron and network diagrams switch to a vertical layout. The wide table in Passage 11 scrolls inside its own box.

**Accessibility.**
- axe-core (WCAG 2.1 AA) finds no violations on any of the 16 passages, after interaction, in light and dark.
- Every control can be reached and used with the keyboard. Diagram nodes and connections are focusable buttons with descriptive labels.
- Live regions announce results.

**Fixed while testing:**
- In dark mode, the label colours (Suspicious/Legitimate) failed contrast. They now have their own AA colour tokens.
- The predicted/actual pair was an invalid definition list. The verdict is now outside the `<dl>`.
- Passage 16 read "threshold0.500". It now reads "threshold 0.500", and a test checks it.

## 8. Test results

| Check | Result |
|---|---|
| Lint (eslint, 0 warnings) | Pass |
| Format (prettier) | Pass |
| Typecheck | Pass |
| Unit (includes 12 Page 2.1 maths tests) | 1073 passed |
| Gradient check | 54 passed |
| Parity | 18 passed |
| Determinism | 8 passed |
| Build | Pass |
| `page21.spec.ts` | 22 passed |
| Full active browser suite (Chromium) | 98 passed, 7 skipped (hidden pages, ADR-115), 0 failed |
| `page21.spec.ts` + `stripped-ui.spec.ts`, re-run on the final build | 25 passed |

## 9. Known limitations

- **Swipe test.** It sends pointer events to the passage area. It is not a real finger on a device; tablet and phone behaviour was checked in emulation only.
- **Clicking a connection in tests.** A perfectly horizontal connection (H2→Out on desktop) has a zero-height box, which Playwright never treats as clickable. The test selects it with the keyboard instead. A real pointer can click it, because the hit area is a 14 px stroke.
- **Screen readers.** Diagrams are described through labelled buttons and live text. No test was run with an actual screen reader.
- **Full-page phone screenshots.** The sticky header appears mid-page in them. This comes from how the screenshots were captured, not from the page.
- **Hand-set parameters.** The network's parameters were chosen by hand and verified, not trained. Passage 13 says so ("These weights and biases were set by hand for this example. How a network finds its own is a later topic."); training belongs to a later page.
- **Fixed dataset.** The eight emails are fixed. The learner cannot add emails or change their characteristics.

## 10. Deviations from the specification, with justification

- **Threshold value.** The configured threshold is 0.5. The specification says not to assume 0.5. The page never hard-codes 0.5: everything reads `THRESHOLD` from `data.ts`, Passage 8 lets the learner move it, and tests check the labels against `classify` with that constant. 0.5 is only the configured value.
- **Sender reputation.** It is encoded as 1 when the sender is unknown or poor, so that 1 means "suspicious sign present" for all four characteristics. This keeps the inputs consistent. The page states the encoding.
- **Passage 11's dataset.** It is not XOR, as asked. It is a four-email sub-pattern inside four-dimensional inputs, with a mathematical proof, a search, and an engine witness.
- **Reused code.** No visualization from the existing experiments is reused. Only the engine (`probe`, model configuration, sigmoid) and the site's colour and spacing tokens are reused, and the engine outputs are validated by the unit tests above.
- **Open question from ADR-115.** The workbench (`?mode=…`) and Study Mode (`#study`) are still reachable at their own addresses, unchanged by this page.
