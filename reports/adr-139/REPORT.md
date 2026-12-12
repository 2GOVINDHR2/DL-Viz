# Build and Train — UI/UX refinement, history and trace (ADR-139)

A refinement of the ADR-138 workspace. Slide 1, the datasets, the curriculum, other experiments and the Training Lab are unchanged. Every value on the page is computed by the engine. Nothing is mocked.

## What changed, by stage

1. **Audit.** Shared code touched: `core/engine/protocol.ts` (two additive ops, `query` and `ask`), `core/engine/host.ts` (throws for them), `ui/engine.worker.ts` (answers them) and `learn/trace/engine.ts` (the in-process test engine answers them). `views/trace/scan.ts` is new and reuses `query.ts` and `diagnose.ts` unchanged. Everything else is in `src/learn/final`, which only the Build page imports.
2. **UI/UX.**
   - The layout is desktop-first at every width: the network on the left, the boundary above the loss graph on the right, the training controls above and the trace beneath.
   - Learning rate: a large slider with marks for all five rates, the engine's value shown, the ends labelled and an explanation.
   - Each layer has a card with a neuron stepper, a segmented activation choice and a remove button.
   - Split and noise use the same large controls. Speed is segmented.
   - "Generate new data" carries its description.
   - The x/y inputs are removed. Placement is by click or keyboard, with a clear placing mode.
3. **State correctness.** The training message changes only when a session ends. Test points and generated examples are predictions of the state being shown and are recomputed whenever it changes. A point's percentage is "estimated probability" for its predicted group. Accuracy is reported only for generated examples, which have true labels.
4. **Comparison.** It opens inline in the same page, below the trainbar, with one header. It is clear of the sticky header. It shows both models' identifiers and both boundaries on the same scale. Test points and examples appear on both, disagreements are marked, and both models' example counts are given. "Back to workspace" keeps everything.
5. **History.** Previous / Next / Epoch N of M / Return to latest. Each state is restored exactly from engine checkpoints plus deterministic replay: bit-identical parameters, the last update, the boundary, wrong points, inspector values and the loss marker. Training is disabled while viewing, and the model is never changed.
6. **Trace.**
   - Recording, on request, by the worker. The result is checked bit for bit against the page's network before it is shown.
   - Browsing the complete trace; queries by epoch, layer, stage, operation and text; predefined questions; free-form questions with "Understood as …".
   - Opening any instruction shows the engine's exact state at that point: parameters, the example's values up to the layer reached, the layer and weights highlighted, the boundary, the loss marker, the formula with an explanation and its results, and the position within the epoch. Previous/Next instruction and Return to latest are available.
7. **Validation.** See below.

## Validation (actual results)

| Check | Result |
|---|---|
| `npm run lint` | passed (0 warnings) |
| `npm run typecheck` (`tsc -b`) | passed |
| `npm run format:check` | passed |
| `npx vitest run` | 1345 / 1346 on the first run. The one failure was `study.test.ts`, because matplotlib was missing after a container restart. After reinstalling `analysis/requirements.txt`, that file passes 22 / 22. `final-experiment.test.ts`: 88 / 88, including 9 new tests. |
| `npm run build` | passed |
| `final-experiment.spec.ts` (Chromium) | 14 / 14 (12 in the full run, 2 fixed tests rerun separately) |
| Full Chromium Playwright | 213 passed, 7 skipped, 0 failed (10.4 min) |

New browser tests:
- layout at 1024 / 1280 / 1366 / 1440 / 1920;
- the learning-rate slider: size, marks, keyboard, and speed never changing the rate;
- click and keyboard placement with the estimate wording, testing never changing the training message, and Clear;
- exact history with inspector values, training disabled, epoch 0, and return;
- the trace: recording, paging, a filtered query, opening an instruction with the exact state, stepping, a predefined question, a free-form question, return, and the stale recording;
- comparison: one header, not under the sticky header, identifiers, placing and generating on both charts, side by side at 1024, back with state kept, reopening;
- axe checks in light and dark, now also on the history, comparison and trace views.

## Screenshots

`1-workspace-untrained`, `2-trained-testing`, `3-history`, `4-trace` and `5-comparison`, each in light and dark, plus `6-width-1024` and `6-width-1920`. For full-page captures the sticky site header is set to static.

## Known limits

- A recording is refused above an estimated 6 million instructions. For example, a large network trained for many hundreds of epochs. The page says why and suggests a shorter run.
- Up to 200 matches of a query are listed. The total is always counted, and filters narrow the list.
- In the trace view, layers the example has not reached yet are dimmed. The inspector shows their values as 0 and says so.
