/**
 * Learning phase · How Neural Networks Learn · Stage 2 (ADR-121), in the built app. Every number is compared with the
 * engine (`gradients.ts`, `runNetwork`) or with the chain-rule terms built from its forward values (`chain.ts`); the
 * equation's selectable parts are checked against what they highlight in the graph.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { introChain, weightChain, weightInfo } from '../../src/learn/learning/chain';
import { HOUSES, START, START_NETS, runNetwork } from '../../src/learn/learning/experiment';
import { f3, lakh, num } from '../../src/learn/learning/format';
import { datasetGradients, neuronGradients, traceHouse } from '../../src/learn/learning/gradients';

const P = (n: number) => `/#/learning/how-networks-learn/stage-2/${n}`;
const passage = (page: Page, n: number) => page.locator(`[data-passage="${n}"]`);
/** Select a connection with the keyboard (crossing connections overlap where they cross, so a click in the middle
 *  of one can land on the other). */
const edge = (page: Page, n: number, id: string) =>
  passage(page, n).locator(`[data-control="edge:${id}"]`).press('Enter');
const N221 = START_NETS.n221;
const N2221 = START_NETS.n2221;

/** Whether a graph element (node id or "from-to") is highlighted. */
const lit = (page: Page, n: number, id: string) =>
  passage(page, n)
    .locator(id.includes('-') ? `g:has(> [data-edge="${id}"])` : `[data-neuron="${id}"]`)
    .first()
    .getAttribute('data-lit');

test('navigation: Stage 2 in the stage bar, its nine passages, Stage 1 as a link', async ({ page }) => {
  await page.goto(P(1));
  const bar = page.locator('[data-value="stage-bar"]');
  await expect(bar.locator('[data-stage="2"]')).toHaveAttribute('aria-current', 'step');
  await expect(bar.locator('[data-stage="3"]')).toContainText('not yet available');
  await expect(bar.locator('[data-stage="3"] a')).toHaveCount(0);
  await expect(page.locator('.p21-seg')).toHaveCount(9);
  await expect(page.locator('[data-value="passage-count"]')).toContainText('Stage 2 · Section 1');
  await expect(page.locator('main')).toContainText('Learning · How Neural Networks Learn · Stage 2');
  for (let n = 2; n <= 9; n++) {
    await page.locator('[data-control="p21-next"]').click();
    await expect(page.locator('[data-value="passage-count"]')).toContainText(`Passage ${n} of 9`);
  }
  await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
  await page.goto('/#/learning/how-networks-learn/stage-2/10');
  await expect(page.locator('main')).toContainText(/not found/i);
  await page.goto(P(1));
  await bar.locator('[data-control="stage-link:1"]').click();
  await expect(page).toHaveURL(/stage-1\/1$/);
});

test('1: nudging w or b re-runs the engine; the loss goes up or down; restore; parameters unchanged', async ({
  page,
}) => {
  await page.goto(P(1));
  const s = passage(page, 1);
  const check = async (w: number, b: number) => {
    const r = runNetwork({ w, b });
    for (let i = 0; i < 3; i++)
      await expect(s.locator(`[data-value="s1-pred-${i}"]`)).toHaveText(lakh(r.predictions[i]));
    await expect(s.locator('[data-value="s1-mse-after"]')).toHaveText(num(r.mse));
    return r.mse;
  };
  await expect(s.locator('[data-value="s1-mse-before"]')).toHaveText('19');
  await s.locator('[data-control="s1-up"]').click();
  const up = await check(0.401, 0);
  expect(up).toBeLessThan(19);
  await expect(s.locator('[data-value="s1-direction"]')).toContainText(
    'from 0.4 to 0.401 made the loss go down',
  );
  await s.locator('[data-control="s1-down"]').click();
  expect(await check(0.399, 0)).toBeGreaterThan(19);
  await expect(s.locator('[data-value="s1-direction"]')).toContainText('go up');
  await s.locator('[data-control="s1-restore"]').click();
  await check(0.4, 0);
  await expect(s.locator('[data-control="s1-restore"]')).toBeDisabled();
  await s.locator('[data-control="s1-param:b"]').click();
  await s.locator('[data-control="s1-up"]').click();
  expect(await check(0.4, 0.5)).toBeLessThan(19);
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(3);
  await expect(s.locator('[data-value="closing"]')).toBeVisible();
  // Nudges are only tried: Stage 1 still shows the network's own prediction.
  await page.goto('/#/learning/how-networks-learn/stage-1/1');
  await expect(page.locator('[data-value="s1-prediction"]')).toHaveText('₹40 lakh');
});

test('2: the manual rates approach the engine’s gradients; the definition; manual vs computed', async ({
  page,
}) => {
  await page.goto(P(2));
  const s = passage(page, 2);
  await expect(s.locator('[data-value="s2-definition"]')).toHaveText(
    'A gradient measures how sensitive the loss is to a particular parameter. It describes how the loss changes when that parameter changes slightly.',
  );
  for (const d of [0.001, 0.0001, 0.00001]) {
    const r = runNetwork({ w: START.w + d, b: START.b });
    await expect(s.locator(`[data-value="s2-ratio-w-${d}"]`)).toHaveText(f3((r.mse - 19) / d));
  }
  for (const d of [1, 0.1, 0.01]) {
    const r = runNetwork({ w: START.w, b: START.b + d });
    await expect(s.locator(`[data-value="s2-ratio-b-${d}"]`)).toHaveText(f3((r.mse - 19) / d));
  }
  await expect(s.locator('[data-value="s2-gradients"]')).toHaveCount(0);
  await s.locator('[data-control="s2-compute"]').click();
  const g = neuronGradients(START);
  expect(g.dw).toBeCloseTo(-146.6667, 3);
  await expect(s.locator('[data-value="s2-grad-w"]')).toHaveText(`∂MSE/∂w = ${f3(g.dw)}`);
  await expect(s.locator('[data-value="s2-grad-b"]')).toHaveText(`∂MSE/∂b = ${f3(g.db)}`);
  await expect(s.locator('[data-value="s2-compare"]')).toContainText('Manual change');
  await expect(s.locator('[data-value="s2-compare"]')).toContainText('Computed gradient');
});

test('3: the analogy and the chain x → a → L; x is an input; a nudge of x', async ({ page }) => {
  await page.goto(P(3));
  const s = passage(page, 3);
  await expect(s.locator('[data-value="s3-analogy"]')).toContainText('Warehouse');
  await expect(s.locator('[data-value="s3-input-note"]')).toContainText('x is an input here, not a weight');
  await expect(s.locator('[data-value="node-x"]')).toHaveText('3');
  await expect(s.locator('[data-value="node-a"]')).toHaveText('6');
  await expect(s.locator('[data-value="node-L"]')).toHaveText('36');
  await s.locator('[data-control="s3-nudge"]').click();
  await expect(s.locator('[data-value="s3-L"]')).toContainText(num(6.02 ** 2));
  await expect(s.locator('[data-value="s3-rate"]')).toContainText(num((6.02 ** 2 - 36) / 0.01));
});

test('4: the equation itself is the control; each part explains itself and lights up the graph', async ({
  page,
}) => {
  await page.goto(P(4));
  const s = passage(page, 4);
  const eq = s.locator('[data-equation="s4"]');
  const ex = s.locator('[data-value="s4-explain"]');
  const { chain } = introChain(3);
  // Every control sits inside the written equation.
  await expect(eq.locator('[data-control="s4-sym:a"]')).toHaveCount(2);
  await expect(eq.locator('[data-control="s4-term:0:0"]')).toHaveCount(1);
  await expect(eq.locator('[data-control="s4-lhs"]')).toHaveCount(1);
  await expect(s.locator('[data-value="s4-val-term:0:0"]')).toHaveText('?');

  await eq.locator('[data-control="s4-sym:a"]').first().click();
  await expect(ex).toHaveAttribute('data-kind', 'symbol');
  await expect(ex).toContainText('a = 2x = 2 × 3 = 6');
  await expect(eq.locator('[data-control="s4-sym:a"][aria-pressed="true"]')).toHaveCount(2);
  expect(await lit(page, 4, 'a')).toBe('true');
  expect(await lit(page, 4, 'x')).toBe('false');

  await eq.locator('[data-control="s4-term:0:0"]').click();
  await expect(ex).toHaveAttribute('data-kind', 'derivative');
  await expect(ex).toContainText('L = a²');
  await expect(ex).toContainText('a = 6');
  await expect(s.locator('[data-value="s4-term-result"]')).toHaveText('2 × 6 = 12');
  expect(await lit(page, 4, 'a-L')).toBe('true');
  expect(await lit(page, 4, 'x-a')).toBe('false');
  await expect(s.locator('[data-value="s4-val-term:0:0"]')).toHaveText(String(chain.rows[0].terms[0].value));

  await eq.locator('[data-control="s4-term:0:1"]').click();
  await expect(ex).toContainText('a = 2x');
  await expect(s.locator('[data-value="s4-term-result"]')).toHaveText('2');
  expect(await lit(page, 4, 'x-a')).toBe('true');
  expect(await lit(page, 4, 'a-L')).toBe('false');

  await expect(s.locator('[data-value="s4-val-lhs"]')).toHaveText('?');
  await eq.locator('[data-control="s4-lhs"]').click();
  await expect(s.locator('[data-value="s4-total"]')).toHaveText('12 × 2 = 24');
  await expect(s.locator('[data-value="s4-val-lhs"]')).toHaveText(String(chain.total));
  for (const id of ['x', 'a', 'L', 'x-a', 'a-L']) expect(await lit(page, 4, id)).toBe('true');
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(4);
  await expect(s.locator('[data-value="closing"]')).toContainText('12 × 2 = 24');
});

test('5: 2–2–1: a selected weight lights its forward path; values and a tried change come from the engine', async ({
  page,
}) => {
  await page.goto(P(5));
  const s = passage(page, 5);
  const t = traceHouse(N221, HOUSES[0]);
  await expect(s.locator('[data-value="node-H1"]')).toHaveText(f3(t.layers[0].a[0]));
  await expect(s.locator('[data-value="node-Out"]')).toHaveText(f3(t.yhat));
  await expect(s.locator('[data-value="node-L"]')).toHaveText(f3(t.loss));
  await edge(page, 5, 'A-H1');
  for (const id of ['A', 'H1', 'Out', 'L', 'A-H1', 'H1-Out', 'Out-L'])
    expect(await lit(page, 5, id), id).toBe('true');
  for (const id of ['R', 'H2', 'R-H1', 'H2-Out', 'A-H2']) expect(await lit(page, 5, id), id).toBe('false');
  await expect(s.locator('[data-value="s5-path"]')).toContainText(`A → H1 (a = ${f3(t.layers[0].a[0])})`);
  await s.locator('[data-control="s5-try:0.1"]').click();
  const tried = traceHouse([{ ...N221[0], w: [[1.5, -0.2], N221[0].w[1]] }, N221[1]], HOUSES[0]);
  await expect(s.locator('[data-value="s5-effect"]')).toContainText(
    `prediction ${f3(t.yhat)} → ${f3(tried.yhat)}`,
  );
  await expect(s.locator('[data-value="s5-effect"]')).toContainText(`loss ${f3(t.loss)} → ${f3(tried.loss)}`);
  // The tried change is not stored.
  await expect(s.locator('[data-value="node-Out"]')).toHaveText(f3(t.yhat));
  await edge(page, 5, 'H2-Out');
  expect(await lit(page, 5, 'A-H1')).toBe('false');
  expect(await lit(page, 5, 'H2-Out')).toBe('true');
  await s.locator('[data-control="s5-house:2"]').click();
  const t3 = traceHouse(N221, HOUSES[2]);
  await expect(s.locator('[data-value="node-Out"]')).toHaveText(f3(t3.yhat));
  await expect(s.locator('[data-value="closing"]')).toBeVisible();
});

test('6: 2–2–2–1: a second-layer weight has one path, a first-layer weight two; terms revealed one by one', async ({
  page,
}) => {
  await page.goto(P(6));
  const s = passage(page, 6);
  const t = traceHouse(N2221, HOUSES[0]);
  await edge(page, 6, 'H1-G1');
  await expect(s.locator('[data-value="s6-paths"]')).toHaveText('One path to the loss: H1 → G1 → Out → L.');
  await expect(s.locator('[data-equation="s6"] [data-row]')).toHaveCount(1);
  expect(await lit(page, 6, 'G2')).toBe('false');
  await edge(page, 6, 'A-H1');
  await expect(s.locator('[data-value="s6-paths"]')).toContainText(
    '2 paths to the loss: A → H1 → G1 → Out → L, and A → H1 → G2 → Out → L',
  );
  await expect(s.locator('[data-equation="s6"] [data-row]')).toHaveCount(2);
  expect(await lit(page, 6, 'G1')).toBe('true');
  expect(await lit(page, 6, 'G2')).toBe('true');
  await expect(s.locator('[data-equation="s6"] .eq-term')).toHaveCount(2);
  await s.locator('[data-control="s6-reveal"]').click();
  await expect(s.locator('[data-equation="s6"] .eq-term')).toHaveCount(4);
  await expect(s.locator('[data-value="s6-val-lhs"]')).toHaveText('?');
  await s.locator('[data-control="s6-reveal-all"]').click();
  await expect(s.locator('[data-equation="s6"] .eq-term')).toHaveCount(12);
  const c = weightChain('n2221', N2221, t, 'A', 'H1');
  await expect(s.locator('[data-value="s6-val-lhs"]')).toHaveText(f3(t.back[0].dw[0][0]));
  expect(c.total).toBeCloseTo(t.back[0].dw[0][0], 9);
  // Selecting the second path's ∂a_G2/∂z_G2 lights G2 only.
  await s.locator('[data-equation="s6"] [data-control="s6-term:1:2"]').click();
  expect(await lit(page, 6, 'G2')).toBe('true');
  expect(await lit(page, 6, 'G1')).toBe('false');
  await expect(s.locator('[data-value="s6-term-result"]')).toContainText(f3(c.rows[1].terms[2].value));
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(3);
});

test('7: backpropagation step by step; every number is the engine’s; backward is drawn apart from forward', async ({
  page,
}) => {
  await page.goto(P(7));
  const s = passage(page, 7);
  await expect(s.locator('[data-value="s7-definition"]')).toHaveText(
    'Backpropagation is the process of calculating gradients for the network’s parameters by propagating information about the loss backwards through the network using the chain rule.',
  );
  await expect(s.locator('[data-value="s7-forward"]')).toContainText('Forward pass');
  await expect(s.locator('[data-value="s7-backward"]')).toContainText('Backward pass');
  await s.locator('[data-control="s7-house:1"]').click();
  const t = traceHouse(N2221, HOUSES[1]);
  await expect(s.locator('[data-back]')).toHaveCount(0);
  await s.locator('[data-control="s7-step"]').click();
  await expect(s.locator('[data-value="s7-dyhat"]')).toHaveText(
    `∂L/∂ŷ = 2(ŷ − y) = 2 × (${f3(t.yhat)} − 60) = ${f3(t.dyhat)}`,
  );
  await expect(s.locator('[data-back]')).toHaveCount(1);
  await expect(s.locator('[data-value="note-Out"]')).toContainText(f3(t.dyhat));
  await s.locator('[data-control="s7-step"]').click();
  for (const [k, g] of ['G1', 'G2'].entries()) {
    await expect(s.locator(`[data-value="s7-${g}"]`)).toContainText(`= ${f3(t.back[2].dIn[k])}`);
    await expect(s.locator(`[data-value="s7-${g}"]`)).toContainText(`= ${f3(t.back[1].dz[k])}`);
    await expect(s.locator(`[data-value="note-${g}"]`)).toContainText(f3(t.back[1].dz[k]));
  }
  await expect(s.locator('[data-back]')).toHaveCount(3);
  await s.locator('[data-control="s7-step"]').click();
  for (const [k, h] of ['H1', 'H2'].entries()) {
    await expect(s.locator(`[data-value="s7-${h}"]`)).toContainText(`= ${f3(t.back[1].dIn[k])}`);
    await expect(s.locator(`[data-value="s7-${h}"]`)).toContainText(`= ${f3(t.back[0].dz[k])}`);
  }
  await expect(s.locator('[data-back]')).toHaveCount(7);
  await s.locator('[data-control="s7-step"]').click();
  await expect(s.locator('[data-back]')).toHaveCount(11); // every connection: 4 + 4 + 2 weights and Out → L
  const table = s.locator('[data-value="s7-weights"] tbody tr');
  await expect(table).toHaveCount(10);
  for (const [f, to] of [
    ['A', 'H1'],
    ['R', 'H2'],
    ['H2', 'G1'],
    ['G1', 'Out'],
  ]) {
    const wi = weightInfo('n2221', N2221, f, to);
    await expect(s.locator(`[data-value="s7-dw-${f}-${to}"]`)).toHaveText(
      f3(t.back[wi.layer].dw[wi.j][wi.i]),
    );
  }
  await expect(s.locator('[data-control="s7-step"]')).toBeDisabled();
});

test('8: one weight’s gradient: each local derivative, its graph step, and the total equal to the engine', async ({
  page,
}) => {
  await page.goto(P(8));
  const s = passage(page, 8);
  const eq = s.locator('[data-equation="s8"]');
  await s.locator('[data-control="s8-house:2"]').click();
  const t = traceHouse(N2221, HOUSES[2]);
  for (const [f, to] of [
    ['A', 'H1'],
    ['H2', 'G1'],
    ['G2', 'Out'],
  ] as const) {
    await edge(page, 8, `${f}-${to}`);
    const c = weightChain('n2221', N2221, t, f, to);
    const wi = weightInfo('n2221', N2221, f, to);
    const engine = t.back[wi.layer].dw[wi.j][wi.i];
    await expect(eq.locator('[data-row]')).toHaveCount(c.rows.length);
    for (const [ri, r] of c.rows.entries())
      for (const [ti, term] of r.terms.entries()) {
        await eq.locator(`[data-control="s8-term:${ri}:${ti}"]`).click();
        await expect(s.locator('[data-value="s8-term-result"]')).toContainText(f3(term.value));
        for (const m of term.marks) expect(await lit(page, 8, m), `${f}-${to} ${term.key} ${m}`).toBe('true');
      }
    await eq.locator('[data-control="s8-lhs"]').click();
    await expect(s.locator('[data-value="s8-total"]')).toContainText(`= ${f3(c.total)}`);
    await expect(s.locator('[data-value="s8-engine"]')).toContainText(`∂L/∂w = ${f3(engine)}`);
    expect(c.total).toBeCloseTo(engine, 9);
  }
  await expect(s.locator('[data-step][data-done="true"]')).toHaveCount(3);
});

test('9: forward pass, MSE, backward pass, gradients of the MSE; conclusion; Stage 3 not available', async ({
  page,
}) => {
  await page.goto(P(9));
  const s = passage(page, 9);
  const g = datasetGradients(N2221);
  await expect(s.locator('[data-value="node-Out"]')).toHaveCount(0);
  await expect(s.locator('[data-control="s9-backward"]')).toBeDisabled();
  await s.locator('[data-control="s9-forward"]').click();
  for (let i = 0; i < 3; i++) {
    await expect(s.locator(`[data-value="s9-pred-${i}"]`)).toHaveText(f3(g.traces[i].yhat));
    await expect(s.locator(`[data-value="s9-loss-${i}"]`)).toHaveText(f3(g.traces[i].loss));
  }
  await expect(s.locator('[data-value="s9-mse"]')).toHaveText(`${f3(g.mse)} lakh²`);
  await expect(s.locator('[data-value="edge-label-A-H1"]')).toHaveText('1.4');
  await s.locator('[data-control="s9-backward"]').click();
  await expect(s.locator('[data-value="edge-label-A-H1"]')).toHaveText(`∇ ${f3(g.dw[0][0][0])}`);
  await edge(page, 9, 'H1-G2');
  const wi = weightInfo('n2221', N2221, 'H1', 'G2');
  await expect(s.locator('[data-value="s9-grad"]')).toHaveText(
    `∂MSE/∂w = (${g.traces.map((t) => f3(t.back[1].dw[wi.j][wi.i])).join(' + ')}) / 3 = ${f3(g.dw[1][wi.j][wi.i])}`,
  );
  await expect(s.locator('[data-value="s9-weight"]')).toContainText('= −3 (unchanged)');
  await expect(s.locator('[data-value="closing"]')).toContainText(
    'We can now calculate how each weight influences the network’s loss. The next step is to use these gradients to update the weights and improve the network’s predictions.',
  );
  await expect(s.locator('[data-value="s9-next"]')).toContainText(
    'Stage 3 · Updating Weights and Observing Learning',
  );
  await expect(s.locator('[data-value="s9-next"]')).toContainText('not available yet');
  await expect(s.locator('[data-value="s9-next"] a')).toHaveCount(0);
});

test('no slide changes a parameter: after every interaction the networks still compute their starting values', async ({
  page,
}) => {
  await page.goto(P(5));
  await passage(page, 5).locator('[data-control="edge:A-H1"]').click();
  await passage(page, 5).locator('[data-control="s5-try:0.1"]').click();
  await page.goto(P(7));
  for (let i = 0; i < 4; i++) await passage(page, 7).locator('[data-control="s7-step"]').click();
  await page.goto(P(9));
  await passage(page, 9).locator('[data-control="s9-forward"]').click();
  await passage(page, 9).locator('[data-control="s9-backward"]').click();
  await page.locator('[data-control="passage:5"]').click();
  await passage(page, 5).locator('[data-control="s5-restore"]').click();
  await expect(passage(page, 5).locator('[data-value="node-Out"]')).toHaveText(
    f3(traceHouse(N221, HOUSES[0]).yhat),
  );
  await page.locator('[data-control="passage:8"]').click();
  await expect(passage(page, 8).locator('[data-value="node-Out"]')).toHaveText(
    f3(traceHouse(N2221, HOUSES[0]).yhat),
  );
  await expect(passage(page, 8).locator('[data-value="edge-label-A-H1"]')).toHaveText('1.4');
});

test('accessibility of every slide after interaction, both themes (axe, WCAG 2.1 AA)', async ({ page }) => {
  test.setTimeout(180_000);
  const act: Record<number, string[]> = {
    1: ['s1-up'],
    2: ['s2-compute'],
    3: ['s3-nudge'],
    4: ['s4-sym:a', 's4-term:0:0'],
    5: ['edge:A-H1', 's5-try:0.1'],
    6: ['edge:A-H1', 's6-reveal-all', 's6-term:1:2'],
    7: ['s7-step', 's7-step', 's7-step'],
    8: ['s8-term:0:2'],
    9: ['s9-forward', 's9-backward', 'edge:A-H1'],
  };
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    for (let n = 1; n <= 9; n++) {
      await page.goto(P(n));
      await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
      for (const c of act[n]) await passage(page, n).locator(`[data-control="${c}"]`).first().click();
      await page.waitForFunction(() =>
        document
          .getAnimations()
          .every((a) => a.playState !== 'running' || a.effect?.getTiming().iterations === Infinity),
      );
      const r = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
        .analyze();
      expect(
        r.violations.map((v) => `${v.id}: ${v.nodes.map((x) => x.target.join(' ')).join(' | ')}`),
        `slide ${n} (${scheme})`,
      ).toEqual([]);
    }
  }
});

test.describe('desktop layout', () => {
  for (const [w, h] of [
    [1920, 1080],
    [1440, 900],
    [1366, 768],
    [1280, 800],
    [1024, 768],
  ] as const) {
    test(`${w}×${h}: no slide overflows or clips a control; the page uses the width`, async ({ page }) => {
      await page.setViewportSize({ width: w, height: h });
      for (let n = 1; n <= 9; n++) {
        await page.goto(P(n));
        await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
        if (n === 6 || n === 8) {
          if (n === 6) {
            await passage(page, 6).locator('[data-control="edge:A-H1"]').click();
            await passage(page, 6).locator('[data-control="s6-reveal-all"]').click();
          }
        }
        const r = await page.evaluate((k) => {
          const sec = document.querySelector(`[data-passage="${k}"]`)!;
          const box = sec.getBoundingClientRect();
          const out: string[] = [];
          for (const el of sec.querySelectorAll<HTMLElement>('button, input, select, svg, table')) {
            if (el.closest('.eq, .lr-eq-wrap')) continue; // the equation scrolls inside its own box
            const b = el.getBoundingClientRect();
            if (b.width === 0 && b.height === 0) continue;
            if (b.left < box.left - 1 || b.right > box.right + 1)
              out.push(`${el.tagName}${el.dataset.control ? ':' + el.dataset.control : ''}`);
          }
          const eqs = [...sec.querySelectorAll<HTMLElement>('.eq')].map((e) => e.scrollWidth - e.clientWidth);
          return {
            overflow: document.documentElement.scrollWidth - window.innerWidth,
            width: box.width,
            clipped: out,
            eqScroll: Math.max(0, ...eqs),
          };
        }, n);
        expect(r.overflow, `slide ${n}`).toBeLessThanOrEqual(0);
        expect(r.clipped, `slide ${n}`).toEqual([]);
        expect(r.width, `slide ${n}`).toBeGreaterThanOrEqual(Math.min(w - 80, 1500));
        if (w >= 1280)
          expect(r.eqScroll, `slide ${n}: the equation fits without scrolling`).toBeLessThanOrEqual(1);
      }
    });
  }

  test('1280×800: the graph and the equation (or the calculation) are on screen together', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    const inView = async (sel: string) => {
      const [top, bottom] = await page
        .locator(sel)
        .first()
        .evaluate((el) => {
          const r = el.getBoundingClientRect();
          return [r.top + window.scrollY, r.bottom + window.scrollY];
        });
      expect(top, sel).toBeGreaterThanOrEqual(0);
      expect(bottom, sel).toBeLessThanOrEqual(800);
    };
    await page.goto(P(4));
    await inView('[data-passage="4"] [data-equation="s4"]');
    await inView('[data-passage="4"] [data-figure="layered-net"]');
    await page.goto(P(5));
    await inView('[data-passage="5"] [data-figure="layered-net"]');
    await page.goto(P(7));
    await inView('[data-passage="7"] [data-figure="layered-net"]');
    await inView('[data-passage="7"] [data-control="s7-step"]');
    await page.goto(P(8));
    await inView('[data-passage="8"] [data-figure="layered-net"]');
  });
});
