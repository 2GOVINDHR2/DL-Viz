# Page 2.2 · Understanding Network Architecture: implementation report

Address: `#/page-2-2/1` … `#/page-2-2/7`. You can reach it three ways:
- from Home ("Page 2.2 · Understanding Network Architecture");
- from the navigation bar ("Network Architecture");
- from the closing line of Page 2.1.

Decision record: ADR-118 in `docs/DECISIONS.md`. Screenshots (1280×800): `reports/page22/`.

## 1. Files and components

**Created**

| File | Purpose |
|---|---|
| `src/learn/passages/PassagePage.tsx` | The passage shell, moved out of Page 2.1 so both pages share it: progress bar grouped by section, Previous and Next buttons, arrow keys, swipe, kept state, gates |
| `src/learn/page22/data.ts` | The XOR truth table, the threshold (0.5), the illustrative single neuron, the 2–2–1 network's fixed parameters |
| `src/learn/page22/compute.ts` | `singleTrace`, `xorTrace`, `xorTable`, `singleTable`, `scoreGrid` (all on the engine's `probe`), `predict`, and the straight-line geometry (`side`, `lineResult`) |
| `src/learn/page22/viz.tsx` | `LayeredNet`, a small layered network diagram with values, connection labels, labelled travelling values, inspection marks and added-neuron marks. `XorPlot`, the input plane with the four points, a draggable and keyboard-movable line with shaded sides, or a network's shaded decision regions. `ClassMark`. |
| `src/learn/page22/passages.tsx` | The seven passages |
| `src/learn/page22/Page22.tsx`, `page22.css` | Page configuration (sections, passages, gate) and styles, on the site's colour tokens for both themes |
| `tests/unit/page22-math.test.ts` | 11 maths tests |
| `tests/e2e/page22.spec.ts` | 18 browser tests |

**Modified**

| File | Change |
|---|---|
| `src/learn/page21/Page21.tsx` | Now a configuration of the shared `PassagePage`. Its behaviour is unchanged, and Page 2.1's 31 browser tests still pass. |
| `src/learn/page21/component3.tsx` | The closing mention of Page 2.2 is now a link |
| `src/learn/router.ts`, `available.ts`, `LearnApp.tsx`, `Shell.tsx`, `pages/Home.tsx` | Route, allow-list entry, page, navigation link, breadcrumb and Home button |
| `tests/e2e/stripped.ts`, `stripped-ui.spec.ts` | The 7 passages are reachable, and the navigation has five links |
| `docs/DECISIONS.md` | ADR-118 |

## 2. The seven passages

**Section 1: Revisiting the Network**

**Passage 1. A network has layers.**
- Shows Page 2.1's 4–3–1 network, grouped into layer bands, with the prompt "Select each layer to see its role."
- Selecting a layer, in the diagram or with the buttons, highlights it, shows its one-line role, and marks it ✓ inspected.
- Once all three layers are inspected, the conclusion and the transition appear and Next unlocks. Before that, Next, the → key and the progress bar stay on this passage, and a message by the Next button says why.

**Section 2: A Different Classification Problem**

**Passage 2. Meet the XOR problem.**
- The three instructions appear in a prominent box, with live progress: "n of 4 rows inspected" and "A and B both changed".
- **Truth table mode:** an Inspect button on each row.
- **Input controls mode:** two switches for A and B.
- Both modes drive the same A and B, so switching modes keeps the combination, and the table highlights the current row.
- A single neuron with fixed parameters is shown with the inputs at its input nodes. Its score, its predicted output and the expected XOR output are shown separately. On (1, 1) they differ, and the page says so.
- Once all four rows are inspected, a completion line, the conclusion and the transition appear. Any row can still be revisited.

**Section 3: Why One Neuron Fails**

**Passage 3. Can one neuron solve XOR?**
- The four points on a labelled plane, Input A by Input B, from −0.5 to 1.5. Class 1 is drawn as blue squares and class 0 as orange circles.
- **Moving the line:** drag either handle to turn it, drag the line itself to move it, or move a focused handle with the arrow keys.
- **What updates as it moves:**
  - each side is shaded with the class it gives;
  - each point is marked ✓, ✕, or "✕ on the line";
  - "Correctly separated: k of 4", plus the best so far.
- "Reveal why" is enabled after the first move. It explains, in neuron terms, why the separation is a straight line, and only then introduces the term **decision boundary**. "Continue" then shows the limitation and why the best possible is 3 of 4, followed by the conclusion and the transition.

**Section 4: Introducing a Hidden Layer**

**Passage 4. What if we use more neurons?**
- A fixed 2–2–1 network on any of the four inputs.
- **Step 1, inspect the hidden neurons:** select H1, then H2. Each is marked next or ✓ inspected. The selected neuron's incoming connections are highlighted and labelled "input × weight", and its contributions, combined value, activation and output are shown.
- **Step 2, see how they work together:**
  - "Send H1 and H2's outputs to the output neuron" makes the two outputs travel as labelled packets to the output neuron.
  - The output neuron then shows that it received exactly those values, writes "hidden output × weight" on its connections, and gives its calculation and score.
  - The score's predicted output is compared with the expected XOR output.
- A table then runs the same network on all four inputs, followed by the conclusion and the transition.

**Section 5: Understanding Width and Depth**

**Passage 5. What makes a network wider?**
- Switch between 2 and 4 hidden neurons. The hidden layer is highlighted, and H3 and H4 are drawn as added neurons.
- The page shows the width count and the definition of width.
- It states plainly that wider is not automatically better, and shows no accuracy figures.

**Passage 6. What makes a network deeper?**
- Switch between one and two hidden layers. The added layer and its six connections are highlighted.
- "Show how information passes through" sends values stage by stage (input → hidden 1 → hidden 2 → output), and a stage list highlights each stage as it passes. These packets are illustrative and carry no numbers.
- The page shows the layer count, the definition of depth, and a note that deeper is not automatically better.
- It ends with the conclusion and transition for the width-and-depth section.

**Section 6: Putting It Together**

**Passage 7. Why does architecture matter?**
- **Architecture A** (single neuron) and **Architecture B** (2–2–1 network) side by side. Each has:
  - its diagram;
  - the input plane shaded by the engine's predictions on a 40 × 40 grid, with ✓ or ✕ on each point;
  - a results table;
  - a count: 3 of 4 for A, 4 of 4 for B.
- A focus switch highlights one architecture and gives a short explanation. When B is in focus, its hidden layer is highlighted.
- The final takeaway covers architecture, width, depth and hidden layers, followed by the question that leads to Page 2.3.

## 3. The XOR network: activation and fixed parameters

All neurons use the sigmoid activation, the same as Page 2.1. The predicted output is 1 when the score is at or above 0.5. The parameters were set by hand and are fixed; nothing on the page trains.

| Neuron | Weights | Bias | Role |
|---|---|---|---|
| H1 | A: 6, B: 6 | −3 | Near 1 when at least one input is 1 |
| H2 | A: −6, B: −6 | 9 | Near 1 unless both inputs are 1 |
| Out | H1: 8, H2: 8 | −12 | Near 1 only when H1 and H2 are both high |

The illustrative single neuron (Passage 2, and Architecture A in Passage 7) has weights (1, 1) and bias −0.5. That makes it an "A or B" neuron, so it is wrong on (1, 1).

## 4. Verification of the four XOR combinations

Each value comes from one engine forward pass. The unit tests check every value against a by-hand sigmoid calculation to 12 decimal places, and the browser tests check the page shows these same numbers.

| A | B | H1 | H2 | Out's inputs | Out's z | Score | Predicted | XOR | Match |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.047 | 1.000 | (0.047, 1.000) | −3.62 | 0.026 | 0 | 0 | ✓ |
| 0 | 1 | 0.953 | 0.953 | (0.953, 0.953) | 3.24 | 0.962 | 1 | 1 | ✓ |
| 1 | 0 | 0.953 | 0.953 | (0.953, 0.953) | 3.24 | 0.962 | 1 | 1 | ✓ |
| 1 | 1 | 1.000 | 0.047 | (1.000, 0.047) | −3.62 | 0.026 | 0 | 0 | ✓ |

- The output neuron's inputs equal the hidden outputs exactly (`output.x === hidden scores`, tested).
- Every score is more than 0.4 away from the threshold.
- The single neuron gets 3 of 4. No single neuron can do better:
  - **Certificate:** for any weights and bias, z(0,1) + z(1,0) = z(0,0) + z(1,1).
  - **Search:** 200,000 random neurons topped out at 3 of 4.
  - **Line counter:** over 50,000 random lines, the page's own straight-line counter never reached 4.

## 5. Tests performed

| Check | Result |
|---|---|
| Lint, format, typecheck, build | Pass |
| Unit tests (1084), including 11 Page 2.2 maths tests; gradient check (54), parity (18), determinism (8) | All pass |
| `tests/e2e/page22.spec.ts` | 18 passed |
| Full active browser suite (Chromium) | 125 passed, 7 skipped (hidden pages, ADR-115), 0 failed. Includes all of Page 2.1 (31) and Page 2.2 (18). A temporary measuring script of mine was picked up during the run and failed; it is not part of the suite and has been removed. |

**Mathematical**
- The truth table is XOR.
- The single neuron matches a by-hand calculation and is wrong only on (1, 1).
- The no-single-neuron proof: certificate, search, and line counter.
- The network's hidden and output values match a by-hand calculation.
- The output neuron consumes the hidden outputs.
- The network predicts XOR on all four rows.
- The hidden neurons compute different values.
- The network is deterministic.
- The shaded grids are the engine's scores at each cell centre.

**Navigation**
- 7 passages in 6 sections, reached from Home and from Page 2.1's link.
- The Passage 1 gate: Next is disabled with its message, and a jump to a later passage stays on Passage 1. After all three layers are inspected, Next works.
- The arrow keys, the progress bar and the address bar all work.

**Each passage, checked against `compute.ts`**
- **Passage 1:** each layer's role and inspected state, by button and by keyboard on the diagram. The conclusion appears only after all three are inspected.
- **Passage 2:**
  - Every row: the input nodes, the neuron's score, z, predicted and expected outputs, and the match state.
  - The progress count.
  - The completion message appears only after all four rows.
  - Revisiting a row.
  - Mode switching keeps the combination; the switches change A and B, and the table follows.
- **Passage 3:**
  - With the arrow keys, after each of 8 steps, the count and every point's ✓ or ✕ equal `lineResult` for the new line.
  - With 14 random mouse drags, the count is never 4.
  - A line cutting off (1, 1) reaches 3 of 4.
  - Dragging the line itself moves it.
  - "decision boundary" does not appear before "Reveal why". The reveal order is correct, and Reset works.
- **Passage 4:**
  - On all four inputs: each hidden neuron's calculation, connection labels, value and highlighted connections.
  - The next and inspected states.
  - Two labelled travelling values.
  - The output neuron receives the hidden outputs, its calculation and score are right, and predicted matches expected.
  - The four-row table.
- **Passage 5:** the network shape is 2–2–1, then 2–4–1; there are two added neurons, the hidden layer is highlighted, and no accuracy claim appears.
- **Passage 6:** 2–2–1, then 2–2–2–1; the added layer and its 6 highlighted connections; the flow through each stage; the stage list.
- **Passage 7:** both tables and counts, the number of shaded cells of each class against `scoreGrid` (1,600 per plot), each point's ✓ or ✕, the focus switch, the takeaway and the transition.

**Reduced motion, accessibility, layout**
- **Reduced motion:** values arrive at once, and nothing travels.
- **Accessibility:** axe (WCAG 2.1 AA) on all 7 passages after interaction, in light and dark themes, finds no violations.
- **Layout at 1920, 1440, 1366, 1280 and 1024 px wide:** no horizontal overflow, no control, figure or table outside its passage, and the page uses the full width.
- **At 1280×800,** measured from the top of the page, each passage's main figure is on screen together with its result:
  - Passage 1: the network and the role text.
  - Passage 2: the table, the neuron and the outcome.
  - Passage 3: the plot and the count.
  - Passage 4: the network and the H2 control.
  - Passages 5 and 6: the network and the count or the flow button.

## 6. Remaining issues and limitations

- **Testing coverage.** Testing ran only in Chromium (headless). Mobile was not optimised or tested, as asked. Screen readers were not tested beyond axe and keyboard access.
- **Below the window at 1280×800:**
  - Passage 4's step-2 results and four-row table, and Passage 7's second half, need scrolling. Each appears after the main figure, as the next thing to read.
  - Passage 3's explanations appear below the plot after "Reveal why".
- **Passage 3's handles.** They can be dragged close together, but never within 0.05 of each other, so the line stays defined. If they end up on top of each other, the one drawn last is the one picked up.
- **Passage 6's flow is illustrative.** It shows the order in which layers pass information, without numbers, because that network has no parameters. As asked, no extra computation was added there.
- **The Passage 1 gate** covers the page's own navigation. Typing a later passage's address opens it directly.
