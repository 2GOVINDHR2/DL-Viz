# Page 2.1: targeted fixes, completion report

Decision record: ADR-117 in `docs/DECISIONS.md`. Screenshots: `reports/page21-fixes/`.

**Passage numbers.**
- The challenge "Can any setting get all eight right?" is in Passage 11 (Discover the limits of a single neuron), so that is where it was moved and made prominent.
- The slider fixes apply to the shared sliders of Passages 9 and 11.
- The one-way switch from the single neuron to the network is in Passage 12 ("Add more neurons"). Passage 12 now has a way back, and Passage 11 has a full restore of its single-neuron experiment.

## 1. Files and components modified

| File | Change |
|---|---|
| `src/learn/page21/Page21.tsx` | Passages receive `setDone`. Navigation gate: forward moves past Passage 13 wait until it is done, with a message by the Next button. The page kicker, which repeated the breadcrumb, is now visually hidden, to save height. |
| `src/learn/page21/component2.tsx` | Passage 8 (one threshold), `ParamSliders` (compact rows), Passage 9 (three-area layout), Passage 11 (challenge card, restore) |
| `src/learn/page21/component3.tsx` | Passage 12 (back to the single neuron), Passage 13 (guided inspection; the picker sits beside the diagram), Passage 15 (layer picker and role beside the diagram), Passage 16 (five-stage pass, controls) |
| `src/learn/page21/viz.tsx` | `num.threshold`; `ScoreScale` (labels kept inside the figure, threshold data attributes); `NetworkFigure` (connection labels, active connections, labelled travelling values, next/inspected marks, incoming connections of a selected neuron highlighted, fixed-size arrowheads); `Packet` duration |
| `src/learn/page21/page21.css` | Desktop width; experiment grid; compact sliders; challenge card; guided-inspection marks; gate message; stage panel, tabs and number tables |
| `tests/e2e/page21.spec.ts` | Updated and new tests (section 4) |
| `docs/DECISIONS.md` | ADR-117 |

No other page, shared component, engine file or dependency was changed.

## 2. Changes to each affected passage

**Whole page (desktop layout).**
- Page 2.1 now uses the window's width, up to 1560 px, instead of the site's 1180 px reading column.
- Experiments sit in columns, so the diagram, controls and result are on screen together. At 1280×800 this holds for Passages 8, 9, 11, 13, 15 and every stage of Passage 16, and it is tested.
- Narrower desktop windows fall back to two columns, then one, without overflow or clipped controls.
- No mobile work was done.

**Passage 8 · What does the output mean?**
- There is one threshold value: the slider's, starting at the configured threshold. The sentence ("The threshold is now 0.85…"), the scale's line, its label, the caption, "at or above / below" and the predicted label all read that value.
- The actual classification is fixed.
- "Back to the page's threshold (0.50)" restores the configured value.
- The scale's labels are anchored inside the figure, so nothing runs off at 0.05 or 0.95.
- The scale and slider sit beside the explanation and the prediction.

**Passage 9 · Experiment with the neuron.**
- The diagram, the result (z, score scale, prediction) and the five sliders sit side by side.
- Each slider is one compact row (name, track, exact value) under "Weights" and "Bias" headings, so the bias slider is no longer at, or below, the bottom of the window.
- Each change recomputes the score, the scale and the prediction at once.

**Passage 11 · Discover the limits of a single neuron.**
- The challenge is a task card at the top: "Challenge: can any setting get all eight right?" It says what to find, and shows "Correct now: N of 8", "best so far", and a ✓/✕ per email, all updated on every change.
- The table of eight emails sits beside the sliders.
- "I've tried: show me the answer" reveals the explanation.
- "↺ Restore the original single-neuron experiment" puts back the weights, bias, selected email, counts and change note, and hides the explanation. It is disabled while nothing has changed.

**Passage 12 · Beyond one neuron.** "← Back to the single neuron" returns from the network to the original single neuron, and "Add more neurons" goes forward again. The switch is no longer one-way.

**Passage 13 · Different neurons, different computations.**
- A guided sequence: "Step 1 of 3: select H1", then H2, then H3.
- The next neuron is marked in the list ("← inspect next", dashed border) and in the diagram (dashed ring, "inspect next"). Inspected neurons read "✓ inspected"; the others read "not yet".
- Selecting a neuron highlights its four incoming connections, labelled "input × weight". It shows the inputs, weights, bias, each contribution, the sum, the bias addition, z and the sigmoid output.
- Outputs appear in the comparison bars as each neuron is inspected.
- Any inspected neuron can be selected again.
- Until all three are inspected, the Next button is disabled with "Inspect H1, H2 and H3 to continue.". The → key, swipes and the progress bar cannot move past the passage either; a jump from an earlier passage lands on Passage 13.

**Passage 15 · How is a network organized?** The layer buttons and the role text sit beside the diagram instead of above and below it. The content is unchanged.

**Passage 16 · Follow the complete network.**
- **Layout:** the email picker on one row, then one row of stage navigation (← Previous stage, the five stages, Step forward →), the diagram on the left, and on the right the playback controls above the stage's calculation panel.
- Five stages, every number from the same engine forward pass:
  1. **Input values.** The four inputs, in the diagram and a table, with the 12 connections carrying them highlighted.
  2. **Hidden neurons compute.**
   - The four values travel as numbered packets to H1, H2 and H3.
   - On arrival, tabs H1/H2/H3 each show that neuron's contributions, sum, bias, z and sigmoid output, with "input × weight" written on its four connections.
   - A table compares all three neurons: weighted sum, bias, z and output.
  3. **Hidden outputs travel to Out.**
   - Each hidden output travels to Out as a numbered packet. The connections then read "carries 0.953" and so on.
   - A table shows each neuron's computed output beside the value Out received: the same numbers, taken from the trace.
  4. **Out computes.** "hidden output × weight" on each connection, then Out's contributions, sum, bias, z and score.
  5. **Classification.** The score on the scale against the page's threshold, and the predicted and actual labels shown separately, with whether they match.

**Passage 16 controls.**
- Previous stage, Step forward, and the stage list (any stage reached so far).
- Play, Pause and Resume.
- Inspect: it pauses playback; select any neuron or connection to see its values for the stage reached.
- Replay.
- **⟲ Restart example:** back to stage 1 of the same email. It clears playback, the inspector, the selection and the stages reached, and restarts the animations.

Stages that move values show their numbers when the values arrive, and at once under reduced motion.

## 3. Execution-engine and state-management changes

**Execution engine.** None. `compute.ts` (`neuronTrace`, `networkTrace`, `classify`) and `data.ts` are unchanged. Every displayed number still comes from them.

**State management.**
- **Page.** It keeps a per-passage "done" flag, reported by gated passages, and refuses forward navigation past an unfinished gate (only Passage 13 is gated).
- **Passage 8.** Its local threshold state is the only threshold it uses.
- **Passage 11.** A `restore()` resets every piece of the experiment's state to its starting values.
- **Passage 12.** The network/single-neuron flag can be toggled both ways.
- **Passage 13.** It tracks the set of inspected neurons; the next neuron is derived from it.
- **Passage 16:**
  - the stage reached;
  - the selected hidden neuron;
  - the inspector and its selection;
  - play/pause;
  - an "arrived" flag tied to the travel time;
  - a run key that restarts the animations on Restart, Replay and email change.

## 4. Tests performed

| Check | Result |
|---|---|
| Lint, format, typecheck, build | Pass |
| Unit (1073, including the 12 Page 2.1 maths tests), gradient check (54), parity (18), determinism (8) | All pass |
| `tests/e2e/page21.spec.ts` | 31 passed |
| Full active browser suite (Chromium), final build | 107 passed, 7 skipped (hidden pages, ADR-115), 0 failed |

**Functional tests (browser).**
- **Navigation.** Progress bar, previous and next, arrow keys, swipe, kept state. A jump past Passage 13 lands on it.
- **Passage 8:**
  - One threshold drives the sentence, line position (x = 20 + 480·t), label, caption, side and prediction. Checked at the configured value, typed (0.95), dragged with the mouse (to 0.05) and after reset.
  - The actual label never changes.
  - No page overflow, and the labels stay inside the figure at both ends.
- **Sliders, Passages 9 and 11.** All ten weight and bias sliders are dragged with a real mouse. Every move increases the value, up to the maximum. The arrow keys step them. Passage 9's score afterwards matches `neuronTrace`.
- **Passage 11:**
  - The challenge is above the controls.
  - The count and ✓ marks update from 6 to 7 of 8.
  - The trade-off note appears.
  - Each email's correctness matches `classify(neuronTrace(...))`.
  - Restore puts back all parameters, counts, the selected email and the note.
- **Passage 12.** Network, then back to the single neuron (no network nodes, nothing dimmed), then network again.
- **Passage 13:**
  - Next is disabled with the message; →, the progress bar and Next do not leave the passage.
  - For H1, H2 and H3 in turn: the "next" state, then parameters, contributions, z and output against `networkTrace`, then the "input × weight" connection labels, then the "inspected" state.
  - Revisiting works, and Next is enabled after all three.
- **Passage 16, all eight emails, every stage against `networkTrace`:**
  - input values and 12 active connections;
  - 12 travelling packets;
  - each hidden neuron's contributions, z and output in its tab, in the diagram and in the table;
  - "carries" labels equal to the hidden outputs, and the hand-over table, with a check that `output.x` equals the hidden outputs exactly;
  - Out's contributions, z and score;
  - the scale at the configured threshold, and the predicted, actual and match labels.
- **Passage 16 controls:**
  - Previous stage and the stage list.
  - Inspect on Out and H3.
  - Restart: same email, stage 1, no inspector, no values or selection, later stages locked.
  - Replay advances, Pause holds the stage for 4.5 s, and Resume reaches stage 5 with the right score.
- **Reduced motion.** Passages 14 and 16 show values at once with no moving packets. Passage 13's ring does not pulse.
- **Accessibility.** axe (WCAG 2.1 AA) on all 16 passages after interaction, light and dark: no violations. This includes the guided Passage 13 and Passage 16 with the inspector open.
- **Desktop layout.**
  - At 1920×1080, 1440×900, 1366×768, 1280×800 and 1024×768, on all 16 passages: no horizontal overflow, no control outside its passage, and content as wide as the window allows.
  - At 1280×800, measured from the top of the page:
    - Passages 8, 9 and 11: scale, prediction, diagram and all five sliders are on screen together.
    - Passage 13: the diagram and the selected neuron's output.
    - Passage 15: the diagram and the layer's role.
    - Passage 16, each of the five stages: the diagram, the stage panel, Step forward and Restart.

## 5. Remaining issues and limitations

- **Bias slider.** The fault could not be reproduced: in Chromium all sliders drag continuously, before and after the changes. The likely causes were fixed:
  - the bias slider sat at the bottom edge of a laptop window, or below it;
  - touch and pen drags could be taken for page gestures.

  Testing ran only in Chromium (headless), so Firefox and Safari were not checked.
- **Passage 13 gate.** It covers the page's own navigation (Next, →, swipe, progress bar). Typing or bookmarking a later passage's address, or reloading on one, still opens it directly.
- **Smaller windows (1366×768).** Measured at 1366×768: Passages 8, 9, 11, 13 and 15 and Passage 16’s diagram all fit. One thing does not: Passage 16’s stage-2 panel ends 21 px below the window, so its last table row needs a short scroll. A browser's toolbars make the usable window smaller than the screen, so on a 768-px-high laptop screen some passages need a short scroll.
- **Mobile.** Not optimised or tested, as asked. The existing narrow-screen fallbacks are kept but were not reworked.
- **Passage 16 replay timing.** Values travel for 1.3 s, and each stage holds for 3.4 s before the next. These are fixed values, and Pause is the way to read longer.
- **A testing note.** Clicking during a passage's 240 ms entrance animation makes the test tool scroll the page while it retries the click. Learners never see this: keyboard presses and real clicks do not scroll. The layout tests therefore measure positions from the top of the page.
