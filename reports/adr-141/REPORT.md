# ADR-141 — Build refinement and home page / navigation reconstruction

Screenshots in this folder:
- `home-{1024,1440}-{light,dark}.png`
- `build-1366-{light,dark}.png`
- `network-{light,dark}.png`
- `noise-moving-{light,dark}.png`
- `noise-high-{light,dark}.png`

## 1. Files modified

**Build**
- `src/learn/final/feedback.ts`
- `copy.ts`
- `BuildNetwork.tsx`
- `Chart.tsx`
- `net.ts`
- `LiveNet.tsx`
- `final.css`

**Home and navigation**
- `src/learn/Shell.tsx`
- `LearnApp.tsx`
- `available.ts`
- `curriculum.ts`
- `learn.css`
- `pages/Home.tsx`
- `pages/Orientation.tsx`
- `components/ExperimentLayout.tsx`
- `page21/{Page21,component2,component3}.tsx`
- `page22/{Page22,passages}.tsx`
- `page23/{Page23,passages}.tsx`
- `learning/{Stage1,Stage2,Stage3,StageBar}.tsx`

**Tests**
- `tests/unit/{build-feedback,final-experiment}.test.ts`
- `tests/e2e/{final-experiment,stripped-ui,level1,page22,page23,learning-stage2,learning-stage3}.spec.ts`
- `tests/e2e/stripped.ts`

**Docs**
- `docs/DECISIONS.md` (ADR-141)

## 2. Corrections

- **Training message.** It describes the training set only, and generating examples never changes it.
- **Held-out test set.** It has its own line, computed from the model currently shown (live, per epoch, trace or comparison view).
- **Generated examples.** Each round is evaluated immediately by the current model. Manual points show a predicted class and probability only.
- **Data settings.** Open by default. The button closes and reopens the panel, and the settings are kept.
- **Noise.**
  - The same base sample moves: same points, labels and split. Only the positions change, along fixed seeded directions.
  - The chart frame stays fixed, so the change is seen as movement: a 700 ms ease-out with fading trails, instant under reduced motion.
  - A note explains the effect and states the mean displacement.
  - A noise change creates a fresh model trained on exactly those points.
- **Network colours.**
  - More saturated, theme-specific colours for positive, negative and changed connections.
  - Every edge has a minimum opacity of 0.35–0.65.
  - Changed connections are dashed and wider.
  - The selected neuron has a solid ring and the highlighted neuron a dashed ring, so neither depends on colour alone.

## 3. Feedback cases verified (unit, `build-feedback.test.ts`)

| Case | Verified |
|---|---|
| All training correct | Yes |
| Exactly one training point wrong | Yes |
| Several training points wrong | Yes |
| All generated examples correct (round 0) | Yes |
| One generated example wrong (round 4) | Yes |
| Several generated examples wrong (round 3) | Yes |
| A new round gives a different result | Yes |
| Generating examples never changes the training message | Yes |
| Manual points: probability only | Yes |
| Rings on the chart | Yes |

The e2e checks the training message and the test-set line against the engine's predictions.

## 4. Noise cases

**Unit tests, every dataset**
- The base sample is stable.
- Labels and split are identical at every level.
- Bounds are identical at every level, and every point lies inside them.
- Each point moves in the same direction at every level.
- The spread grows with the level.

**E2e (circles)**
- The points animate (`data-moving`).
- Same count, groups and split.
- More than 80% of the points move.
- The model is reset (0 updates), and the engine trains on the noisy data.
- Setting noise back to none returns exactly the original positions.

## 5. Theme and colour checks

- Contrast was calculated at the minimum edge opacity (0.65) against the surface:
  - light: positive ≈3.3:1, negative ≈2.7:1;
  - dark: positive ≈3.9:1, negative ≈4.5:1.
- Positive and negative connections are also told apart by more than colour: weight size sets thickness, and changed connections are dashed.
- Screenshots were checked in light and dark.
- Axe (WCAG 2.1 AA) was run on the Build workspace in both themes, inside `final-experiment.spec.ts`.

## 6. Home page and navigation

- **Navigation:** logo, Home, Theme (System/Light/Dark).
- **Home page:** four sections on a connecting rail.
  1. Getting started.
  2. Understand neural networks: four numbered steps.
  3. Understand how neural networks learn: three stages named.
  4. Independent experimentation.
- **Names:** every page is named by its title. Breadcrumbs, kickers, document titles and cross-references are renamed. Routes are unchanged.
- **Training Lab:** removed from the allow-list, so its address answers "not available". Its code and the modules Stage 3 shares with it are kept.
- **Footer:** both statements are removed, and nothing replaces them.
- **Overflow:** none on the home page or Build at 1024, 1280, 1366, 1440 or 1920, in light or dark.

## 7. Build tests

| Check | Result |
|---|---|
| Unit: `final-experiment`, `build-*`, `orientation` | 125/125 passed |
| E2e: `final-experiment.spec.ts` (Chromium) | 1 failed on first run (a test still expected the old wording "learned the four-corner pattern"); assertion updated, then passed on rerun. The other tests passed |
| Typecheck | clean |
| ESLint | clean |
| Prettier | clean |
| Production build | succeeded |

## 8. Home page and navigation tests (Chromium)

- `stripped-ui`, `level1`, `page22`, `page23`, `learning-stage2`: 64 passed, 3 skipped. The skipped tests are for unreachable Level 1 experiments, skipped as before.
- New tests:
  - the navigation contents;
  - the four sections in order, with every entry link opening its page;
  - breadcrumbs and titles use the new names, with no page numbers;
  - the footer statements are gone;
  - the Training Lab is not available.
- `learning-stage3` and `page21`: passed, except the Training Lab test, which is skipped because the page is no longer reachable.
- Combined run of `final-experiment`, `learning-stage3` and `page21`: 57 passed, 1 failed (fixed and rerun: passed), 1 skipped.

## 9. Remaining issues

- No WebKit or Firefox runs; Chromium only.
- Pages that are no longer reachable (Level 1 Experiments 03–04, Levels 2–4) still mention "Experiment 01" in their text. They were left as they are.
