# Final Experiment Redesign — Build and Train Your Own Neural Network

The experiment is at `#/learning/build-a-network` ("Build" in the navigation). The decision record is ADR-137 in `docs/DECISIONS.md`. Screenshots are in `reports/final-experiment-v2/{light,dark}/`.

## The experience

1. **Choose a pattern (slide 1).**
   - Five cards in one row: Two groups, XOR, Circles, Two moons, Spiral.
   - Each preview is drawn from that dataset's real training points.
   - Cards lift gently on hover or focus; reduced motion removes this.
2. **Workspace (slide 2).**
   - The boundary chart and "Your network" sit side by side.
   - A pattern bar with "Change pattern" leads back to slide 1. Choosing the same pattern keeps your experiment.
3. **Build.**
   - Add or remove layers, and use − / + for neurons.
   - Every change makes a fresh, untrained network and shows its real initial predictions ("Before training"). Nothing trains on its own.
4. **Train.**
   - Train / Pause / Resume, with the boundary live throughout.
   - Each run ends for one of three reasons, each with its own message:
     - learned;
     - stopped improving;
     - reached the session limit while still improving.
5. **Understand.** A friendly message describes the result, explains why, and suggests one thing to try with its reason. Diagnoses come only from evidence:
   - a straight line can't separate the pattern (no hidden layer);
   - few neurons;
   - close;
   - points inside the other group;
   - still improving;
   - stalled.
6. **Experiment further.**
   - **Continue training:** the same network, in another bounded session.
   - **Start over:** the same structure from new random connections.
   - **Change the network:** a new one. The trained network is kept as the previous attempt. After the new one trains, the two are compared on the same points, showing points now correct (green ring), points newly wrong, and better / similar / worse. They are side by side at 1200 px and wider, with a switch below that.
   - **Test with your own points:** click, or arrows plus Enter. Shows the predicted group and how sure the network is.
   - **Try new points:** 40 unseen points from the same pattern. Neither kind ever trains the network.
   - **More training options** (collapsed): adjustment size only.

## Mathematical correctness

- The network is unchanged: tanh hidden layers, a sigmoid output, binary cross-entropy, full-batch Adam and the real `TrainingSession`.
- Every number shown on the page comes from that network:
  - boundary;
  - wrong count;
  - test-point probability;
  - unseen count;
  - points fixed in the comparison.
- The e2e tests compare each one with an independent engine replay at the same seed and update count. Misclassified points match exactly. The boundary matches within 2 contour segments, because of float noise between Node and Chromium.

**Spiral validation** (stopping rule; "new" = wrong among 40 unseen points):

| Network | Result |
|---|---|
| none | stopped improving, 46 wrong |
| [4] | stopped improving, 10–23 wrong |
| [8] | seed 1 learned; seeds 2–3 stopped at 9 wrong |
| [16] | learned, ~550 updates |
| [8,8] | learned, ~300 updates |
| [16,16,16] | learned, ~130 updates, 0–1 new points wrong |

The other patterns behave as in ADR-136: XOR needs a hidden layer; Circles and Moons need more than 2 neurons.

## Test results (all actually run)

- `npx vitest run`: 95 files, **1290 passed**, including 32 for this experiment.
- `npx playwright test tests/e2e/final-experiment.spec.ts --project=chromium`: **12 passed**.
- Full Chromium Playwright regression: **211 passed, 7 skipped** (the same skips as before), 0 failed, 10.4 min.
- `npx eslint .`, `npx tsc --noEmit -p .` and `npx prettier --check src tests docs`: clean.
- Screenshots were reviewed in light and dark: pattern cards, initial predictions, training, a stuck network, the comparison, and test and new points.

## Limitations

- Training is full-batch on 120–160 points. Larger datasets are out of scope.
- The ambiguity diagnosis uses a 5-nearest-neighbour rule. For these five seeded datasets it rarely applies, since few points sit inside the other group.
- Below 1200 px the comparison is a switch, not side by side.
- The boundary is drawn on a 44×44 grid (32×32 for networks above 1200 weights and biases), so very thin features can look slightly blocky.
