# ADR-140 — Build section: functional corrections, trace validation, UI refinement

Screenshots in this folder:
- `workspace-{1024,1280,1366,1440,1920}-light.png` and `workspace-{1024,1440}-dark.png`;
- `trace-query-*`, `trace-answer-*` and `history-*`, in light and dark.

## Files changed
- `src/views/trace/scan.ts`: paginated queries, `pickIds`, rule-based questions; the free-form interpreter is removed.
- `src/core/engine/protocol.ts`, `host.ts`, `src/ui/engine.worker.ts`, `src/learn/trace/engine.ts`: `query` offset and the `pick` op.
- `src/learn/final/`:
  - `TracePanel.tsx`: pagination, counts, empty state, no free-form ask;
  - `feedback.ts`: exact training count plus a separate test sentence;
  - `copy.ts`: wording;
  - `Chart.tsx`: separate rings and legend;
  - `BuildNetwork.tsx`: layer strip and editor, finer grid when idle, examples result, copy;
  - `LearningRate.tsx` (new): log slider and number field;
  - `NetKey.tsx` (new): network legend;
  - `LiveNet.tsx`: highlights the edited layer;
  - `LossChart.tsx`: axes, ticks, latest point;
  - `net.ts`: LR range helpers;
  - `final.css`.
- Tests:
  - new: `tests/unit/build-trace.test.ts`, `build-feedback.test.ts`, `build-controls.test.ts`;
  - updated: `final-experiment.test.ts`, `tests/e2e/final-experiment.spec.ts`.
- `docs/DECISIONS.md` (ADR-140).
