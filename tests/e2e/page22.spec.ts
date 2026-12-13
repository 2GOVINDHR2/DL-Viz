/**
 * Page 2.2 · Understanding Network Architecture (ADR-118), in the built app. Navigation and the Passage 1 gate, every
 * passage's interaction, and that every number shown is the computation's: expected values come from the same
 * `compute.ts` functions the page uses (engine forward passes and the line geometry).
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import {
  lineResult,
  predict,
  scoreGrid,
  singleTable,
  singleTrace,
  xorTable,
  xorTrace,
} from '../../src/learn/page22/compute';
import { XOR, XOR_NET, xorOf } from '../../src/learn/page22/data';

const P = (n: number) => `/#/page-2-2/${n}`;
const s3 = (v: number) => v.toFixed(3).replace('-', '−');
const s2 = (v: number) => v.toFixed(2).replace('-', '−');
const w1 = (v: number) => v.toFixed(1).replace('-', '−');
const passage = (page: Page, n: number) => page.locator(`[data-passage="${n}"]`);
const count = (page: Page) => page.locator('[data-value="passage-count"]');

test.describe('navigation and the Passage 1 gate', () => {
  test('seven passages in six sections; Passage 1 waits for all three layers', async ({ page }) => {
    await page.goto('/#/');
    await page.locator('[data-control="go-page-2-2"]').click();
    await expect(count(page)).toContainText('Section 1 · Revisiting the Network · Passage 1 of 7');
    await expect(page.locator('.p21-seg')).toHaveCount(7);
    await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
    await expect(page.locator('[data-value="p21-gate"]')).toHaveText('Inspect all three layers to continue.');
    await page.locator('[data-control="passage:5"]').click();
    await expect(count(page)).toContainText('Passage 1 of 7');
    for (const l of ['input', 'hidden', 'output'])
      await page.locator(`[data-control="p1-layer:${l}"]`).click();
    await page.locator('[data-control="p21-next"]').click();
    await expect(count(page)).toContainText(
      'Section 2 · A Different Classification Problem · Passage 2 of 7',
    );
    await page.keyboard.press('ArrowRight');
    await expect(count(page)).toContainText('Section 3 · Why One Neuron Fails · Passage 3 of 7');
    await page.keyboard.press('ArrowLeft');
    await expect(count(page)).toContainText('Passage 2 of 7');
    await page.locator('[data-control="passage:6"]').click();
    await expect(count(page)).toContainText('Section 5 · Understanding Width and Depth · Passage 6 of 7');
    await page.locator('[data-control="p21-prev"]').click();
    await expect(page).toHaveURL(/#\/page-2-2\/5$/);
  });

  test('From a Neuron to a Network leads to Understanding Network Architecture, and the breadcrumb names it', async ({
    page,
  }) => {
    await page.goto('/#/page-2-1/16');
    for (let k = 0; k < 4; k++) await page.locator('[data-control="p16-step"]').click();
    await page.locator('[data-passage="16"] [data-control="go-page-2-2"]').click();
    await expect(page.getByRole('heading', { level: 1, name: 'A network has layers' })).toBeVisible();
    await expect(page.getByRole('navigation', { name: 'Breadcrumb' })).toContainText(
      'Understanding Network Architecture',
    );
    await expect(page.locator('main')).not.toContainText(/Page 2\.\d/);
  });
});

test('1: each layer explains its role; the conclusion appears once all three are inspected', async ({
  page,
}) => {
  await page.goto(P(1));
  const p1 = passage(page, 1);
  await expect(p1.locator('[data-value="p1-task"]')).toContainText('Select each layer to see its role.');
  await expect(p1.locator('[data-value="closing"]')).toHaveCount(0);
  for (const [l, text] of [
    ['input', 'Receives the input features'],
    ['hidden', 'Processes information through its neurons'],
    ['output', 'Produces the final result'],
  ]) {
    await p1.locator(`[data-control="p1-layer:${l}"]`).click();
    await expect(p1.locator('[data-value="p1-role"]')).toContainText(text);
    await expect(p1.locator(`[data-layer="${l}"]`)).toHaveAttribute('aria-pressed', 'true');
    await expect(p1.locator(`[data-control="p1-layer:${l}"]`)).toHaveAttribute('data-state', 'inspected');
  }
  await expect(p1.locator('[data-value="p1-task"]')).toContainText('3 of 3 inspected');
  await expect(p1.locator('[data-value="closing"]')).toContainText(
    'The number of neurons and layers can vary depending on the problem a network needs to solve.',
  );
  await expect(p1.locator('[data-value="closing"]')).toContainText(
    'a problem that a single neuron cannot solve',
  );
  // The diagram's layers can be selected too, by keyboard.
  await p1.locator('[data-layer="input"]').focus();
  await page.keyboard.press('Enter');
  await expect(p1.locator('[data-value="p1-role"]')).toContainText('Receives the input features');
});

test.describe('2: the XOR problem', () => {
  const check = async (page: Page, a: number, b: number) => {
    const p2 = passage(page, 2);
    const t = singleTrace(a, b);
    await expect(p2.locator('[data-value="node-A"]')).toHaveText(String(a));
    await expect(p2.locator('[data-value="node-B"]')).toHaveText(String(b));
    await expect(p2.locator('[data-value="node-N"]')).toHaveText(s3(t.score));
    await expect(p2.locator('[data-value="p2-z"]')).toContainText(
      `= ${s2(t.z)}; score = sigmoid(z) = ${s3(t.score)}`,
    );
    await expect(p2.locator('[data-value="outcome"] [data-value="score"]')).toHaveText(s3(t.score));
    await expect(p2.locator('[data-value="outcome"] [data-value="predicted"]')).toHaveText(
      String(predict(t.score)),
    );
    await expect(p2.locator('[data-value="outcome"] [data-value="expected"]')).toHaveText(
      String(xorOf(a as 0, b as 0)),
    );
    await expect(p2.locator('[data-value="outcome"]')).toHaveAttribute(
      'data-correct',
      String(predict(t.score) === xorOf(a as 0, b as 0)),
    );
    await expect(p2.locator(`[data-row="${a}${b}"]`)).toHaveAttribute('aria-selected', 'true');
  };

  test('the table: inspect every row; the neuron’s output and the expected output stay apart', async ({
    page,
  }) => {
    await page.goto(P(2));
    const p2 = passage(page, 2);
    await expect(p2.locator('[data-value="p2-instructions"] li')).toHaveCount(3);
    await expect(p2.locator('[data-value="p2-instructions"]')).toContainText(
      'Select the Inspect button beside each row',
    );
    await expect(p2.locator('[data-value="p2-table"] tbody tr')).toHaveCount(4);
    for (const r of XOR)
      await expect(p2.locator(`[data-row="${r.a}${r.b}"] td`).nth(2)).toHaveText(String(r.y));
    await expect(p2.locator('[data-value="p2-complete"]')).toHaveCount(0);
    for (const [i, r] of XOR.entries()) {
      await p2.locator(`[data-control="p2-inspect:${r.a}${r.b}"]`).click();
      await check(page, r.a, r.b);
      await expect(p2.locator('[data-value="p2-instructions"]')).toContainText(
        `${i + 1} of 4 rows inspected`,
      );
      if (i < 3) await expect(p2.locator('[data-value="p2-complete"]')).toHaveCount(0);
    }
    await expect(p2.locator('[data-value="p2-complete"]')).toContainText('All four combinations inspected');
    await expect(p2.locator('[data-value="p2-complete"]')).toContainText(
      'XOR produces 1 when its inputs are different and 0 when they are identical.',
    );
    await expect(p2.locator('[data-value="p2-complete"]')).toContainText(
      'Can a single neuron represent this relationship?',
    );
    // (1, 1): the illustrative neuron's prediction differs from XOR, and the page says so.
    await expect(p2.locator('[data-value="outcome"]')).toContainText('differs from the expected output');
    // Revisit any row.
    await p2.locator('[data-control="p2-inspect:01"]').click();
    await check(page, 0, 1);
  });

  test('the switches: the combination carries over between modes, and the table follows', async ({
    page,
  }) => {
    await page.goto(P(2));
    const p2 = passage(page, 2);
    await p2.locator('[data-control="p2-inspect:10"]').click();
    await p2.locator('[data-control="p2-mode:toggles"]').click();
    await expect(p2.locator('[data-control="p2-toggle:A"]')).toHaveAttribute('aria-checked', 'true');
    await expect(p2.locator('[data-control="p2-toggle:B"]')).toHaveAttribute('aria-checked', 'false');
    await check(page, 1, 0);
    await p2.locator('[data-control="p2-toggle:B"]').click();
    await check(page, 1, 1);
    await p2.locator('[data-control="p2-toggle:A"]').click();
    await check(page, 0, 1);
    await expect(p2.locator('[data-value="p2-instructions"] li').nth(1)).toContainText(
      'A and B both changed',
    );
    await p2.locator('[data-control="p2-mode:table"]').click();
    await check(page, 0, 1);
    await expect(p2.locator('[data-control="p2-inspect:01"]')).toHaveAttribute('aria-pressed', 'true');
  });
});

test.describe('3: one straight line', () => {
  const L0 = [
    { x: -0.3, y: 0.15 },
    { x: 1.3, y: 0.55 },
  ] as const;
  const points = async (page: Page) => {
    const r = await passage(page, 3)
      .locator('[data-value="p3-points"] li')
      .evaluateAll((els) => els.map((e) => e.getAttribute('data-correct') === 'true'));
    return r;
  };

  test('the count and each point’s side come from the line; never 4 of 4; the term comes after', async ({
    page,
  }) => {
    await page.goto(P(3));
    const p3 = passage(page, 3);
    const r0 = lineResult(L0[0], L0[1]);
    await expect(p3.locator('[data-value="p3-count"]')).toContainText(
      `Correctly separated: ${r0.count} of 4`,
    );
    expect(await points(page)).toEqual(r0.correct);
    await expect(p3).not.toContainText(/decision boundary/i);
    await expect(p3.locator('[data-control="p3-reveal"]')).toBeDisabled();
    // The keyboard moves a handle by 0.05: the page's count follows the geometry exactly.
    await p3.locator('[data-control="p3-handle-p"]').focus();
    let p: { x: number; y: number } = { ...L0[0] };
    for (let k = 0; k < 8; k++) {
      await page.keyboard.press('ArrowUp');
      p = { x: p.x, y: +(p.y + 0.05).toFixed(4) };
      const r = lineResult(p, L0[1]);
      await expect(p3.locator('[data-value="p3-count"]')).toContainText(
        `Correctly separated: ${r.count} of 4`,
      );
      expect(await points(page)).toEqual(r.correct);
    }
    // Drag both handles and the line around: the count is never 4.
    const svg = (await p3.locator('[data-figure="xor-plot"]').boundingBox())!;
    const at = (x: number, y: number) => ({
      x: svg.x + ((48 + ((x + 0.5) / 2) * 304) * svg.width) / 400,
      y: svg.y + ((352 - ((y + 0.5) / 2) * 304) * svg.height) / 400,
    });
    const handle = async (w: 'p' | 'q') => {
      const b = (await p3.locator(`[data-control="p3-handle-${w}"]`).boundingBox())!;
      return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
    };
    let seed = 7;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31) * 1.8 - 0.4;
    for (let k = 0; k < 14; k++) {
      const w = k % 2 ? 'p' : 'q';
      const from = await handle(w);
      const to = at(rnd(), rnd());
      await page.mouse.move(from.x, from.y);
      await page.mouse.down();
      await page.mouse.move(to.x, to.y, { steps: 5 });
      await page.mouse.up();
      const txt = await p3.locator('[data-value="p3-count"]').textContent();
      const n = Number(/(\d) of 4/.exec(txt!)![1]);
      expect(n).toBeLessThanOrEqual(3);
      expect((await points(page)).filter(Boolean).length).toBe(n);
    }
    // A line that cuts off (1, 1) alone reaches the best possible: 3 of 4. (Reset first: after random drags the two
    // handles can sit on top of each other.)
    await p3.locator('[data-control="p3-reset"]').click();
    for (const [w, x, y] of [
      ['p', 0.3, 1.5],
      ['q', 1.5, 0.3],
    ] as const) {
      const from = await handle(w);
      const to = at(x, y);
      await page.mouse.move(from.x, from.y);
      await page.mouse.down();
      await page.mouse.move(to.x, to.y, { steps: 5 });
      await page.mouse.up();
    }
    await expect(p3.locator('[data-value="p3-count"]')).toContainText('Correctly separated: 3 of 4');
    await expect(p3.locator('[data-value="p3-count"]')).toContainText('best so far: 3 of 4');
    // Dragging the line itself moves it.
    const line = p3.locator('[data-value="line"]');
    const before = await line.getAttribute('y1');
    const lb = (await p3.locator('[data-control="p3-handle-p"]').boundingBox())!;
    const mid = { x: (lb.x + (await handle('q')).x) / 2 + 4, y: (lb.y + (await handle('q')).y) / 2 + 4 };
    await page.mouse.move(mid.x, mid.y);
    await page.mouse.down();
    await page.mouse.move(mid.x, mid.y + 30, { steps: 4 });
    await page.mouse.up();
    expect(await line.getAttribute('y1')).not.toBe(before);
    // Reveal: first the name, then the limitation and the conclusion.
    await p3.locator('[data-control="p3-reveal"]').click();
    await expect(p3.locator('[data-value="p3-why"]')).toContainText('called a decision boundary');
    await expect(p3.locator('[data-value="p3-limit"]')).toHaveCount(0);
    await p3.locator('[data-control="p3-continue"]').click();
    await expect(p3.locator('[data-value="p3-limit"]')).toContainText(
      'no matter how you position the straight line, you cannot separate all four XOR points correctly',
    );
    await expect(p3.locator('[data-value="closing"]')).toContainText(
      'A single neuron cannot represent every type of relationship.',
    );
    await expect(p3.locator('[data-value="closing"]')).toContainText('What if we combine multiple neurons');
    await p3.locator('[data-control="p3-reset"]').click();
    await expect(p3.locator('[data-value="p3-count"]')).toContainText(
      `Correctly separated: ${r0.count} of 4`,
    );
  });
});

test('4: inspect H1 and H2, then the output neuron consumes their outputs; all four inputs', async ({
  page,
}) => {
  await page.goto(P(4));
  const p4 = passage(page, 4);
  const fig = p4.locator('[data-figure="layered-net"]');
  await expect(fig).toHaveAttribute('data-layers', '2-2-1');
  for (const r of XOR) {
    await p4.locator(`[data-control="p4-input:${r.a}${r.b}"]`).click();
    const t = xorTrace(r.a, r.b);
    await expect(fig.locator('[data-value="node-A"]')).toHaveText(String(r.a));
    await expect(fig.locator('[data-value="node-B"]')).toHaveText(String(r.b));
    for (const [j, h] of (['H1', 'H2'] as const).entries()) {
      if (r.a === 0 && r.b === 0) {
        // H1 is next at first; once H1 is inspected, H2 is.
        await expect(p4.locator(`[data-control="p4-hidden:${h}"]`)).toHaveAttribute('data-state', 'next');
        if (j === 0) await expect(fig.locator(`[data-neuron="${h}"]`)).toHaveAttribute('data-mark', 'next');
      }
      await fig.locator(`[data-neuron="${h}"]`).click();
      const n = XOR_NET.hidden[j];
      for (let i = 0; i < 2; i++)
        await expect(p4.locator(`[data-value="calc-${h}-c${i}"]`)).toHaveText(
          `${'AB'[i]}: ${t.x[i]} × weight ${w1(n.w[i])} = ${s2(t.hidden[j].contributions[i])}`,
        );
      await expect(p4.locator(`[data-value="calc-${h}-z"]`)).toContainText(`= z = ${s2(t.hidden[j].z)}`);
      await expect(p4.locator(`[data-value="calc-${h}-out"]`)).toContainText(s3(t.hidden[j].score));
      await expect(fig.locator(`[data-value="node-${h}"]`)).toHaveText(s3(t.hidden[j].score));
      for (let i = 0; i < 2; i++)
        await expect(fig.locator(`[data-value="edge-label-${'AB'[i]}-${h}"]`)).toHaveText(
          `${t.x[i]} × ${w1(n.w[i])}`,
        );
      await expect(fig.locator(`[data-edge="A-${h}"]`)).toHaveClass(/p21-edge-active/);
      await expect(p4.locator(`[data-control="p4-hidden:${h}"]`)).toHaveAttribute('data-state', 'inspected');
    }
    await expect(p4.locator('[data-value="p4-task"]')).toContainText('Both inspected');
    await p4.locator('[data-control="p4-send"]').click();
    await expect(fig.locator('[data-packet]')).toHaveCount(2);
    await expect(p4.locator('[data-value="p4-handover"]')).toContainText(
      `H1 = ${s3(t.hidden[0].score)} and H2 = ${s3(t.hidden[1].score)}`,
      { timeout: 4000 },
    );
    expect(t.output.x).toEqual(t.hidden.map((h) => h.score));
    for (let k = 0; k < 2; k++) {
      await expect(p4.locator(`[data-value="calc-Out-c${k}"]`)).toHaveText(
        `H${k + 1}: ${s3(t.output.x[k])} × weight ${w1(XOR_NET.output.w[k])} = ${s3(t.output.contributions[k])}`,
      );
      await expect(fig.locator(`[data-value="edge-label-H${k + 1}-Out"]`)).toHaveText(
        `${s3(t.output.x[k])} × ${w1(XOR_NET.output.w[k])}`,
      );
    }
    await expect(p4.locator('[data-value="calc-Out-z"]')).toContainText(`= z = ${s2(t.output.z)}`);
    await expect(fig.locator('[data-value="node-Out"]')).toHaveText(`score ${s3(t.output.score)}`);
    const o = p4.locator('[data-value="outcome"]');
    await expect(o.locator('[data-value="score"]')).toHaveText(s3(t.output.score));
    await expect(o.locator('[data-value="predicted"]')).toHaveText(String(predict(t.output.score)));
    await expect(o.locator('[data-value="expected"]')).toHaveText(String(r.y));
    await expect(o).toHaveAttribute('data-correct', 'true');
  }
  const all = p4.locator('[data-value="p4-all"]');
  for (const r of xorTable()) {
    const row = all.locator(`[data-row="${r.a}${r.b}"]`);
    await expect(row).toContainText(
      `${s3(r.t.hidden[0].score)}${s3(r.t.hidden[1].score)}${s3(r.t.output.score)}${r.predicted}${r.y}✓`,
    );
  }
  await expect(p4.locator('[data-value="closing"]')).toContainText(
    'By combining the computations of multiple neurons, a network can represent relationships that a single neuron cannot.',
  );
});

test('5: width, two hidden neurons against four; structure only', async ({ page }) => {
  await page.goto(P(5));
  const p5 = passage(page, 5);
  const fig = p5.locator('[data-figure="layered-net"]');
  await expect(fig).toHaveAttribute('data-layers', '2-2-1');
  await expect(p5.locator('[data-value="p5-width"]')).toContainText('2 neurons');
  await p5.locator('[data-control="p5-width:4"]').click();
  await expect(fig).toHaveAttribute('data-layers', '2-4-1');
  await expect(fig.locator('.p22-added')).toHaveCount(2);
  await expect(fig.locator('[data-neuron="H4"]')).toHaveClass(/p22-added/);
  await expect(fig.locator('.p22-band-on')).toHaveAttribute('data-layer-index', '1');
  await expect(p5.locator('[data-value="p5-width"]')).toContainText('4 neurons');
  await expect(p5).toContainText('Width refers to the number of neurons in a layer.');
  await expect(p5).toContainText('Wider is not automatically better');
  await expect(p5).not.toContainText(/accuracy of \d|% correct|more accurate/i);
  await p5.locator('[data-control="p5-width:2"]').click();
  await expect(fig.locator('.p22-added')).toHaveCount(0);
});

test('6: depth, one hidden layer against two; information passes through every stage', async ({ page }) => {
  await page.goto(P(6));
  const p6 = passage(page, 6);
  const fig = p6.locator('[data-figure="layered-net"]');
  await expect(fig).toHaveAttribute('data-layers', '2-2-1');
  await p6.locator('[data-control="p6-depth:2"]').click();
  await expect(fig).toHaveAttribute('data-layers', '2-2-2-1');
  await expect(fig.locator('.p22-band-added')).toHaveCount(1);
  await expect(fig.locator('.p22-added')).toHaveCount(2);
  await expect(fig.locator('.p21-edge-active')).toHaveCount(6);
  await expect(p6.locator('[data-value="p6-depth"]')).toContainText('Hidden layers: 2 · layers in total: 4');
  await expect(p6.locator('[data-value="p6-path"] li')).toHaveText([
    'input layer',
    'hidden layer 1',
    'hidden layer 2',
    'output layer',
  ]);
  await p6.locator('[data-control="p6-flow"]').click();
  await expect(fig.locator('[data-packet]')).toHaveCount(4); // input → hidden layer 1
  await expect(fig.locator('[data-packet]')).toHaveCount(4, { timeout: 3000 }); // hidden 1 → hidden 2
  await expect(p6.locator('.p22-path-on')).toHaveText(['hidden layer 2', 'output layer'], { timeout: 6000 });
  await expect(p6.locator('[data-control="p6-flow"]')).toBeEnabled({ timeout: 6000 });
  await expect(p6).toContainText('Depth refers to the number of layers in a network.');
  await expect(p6).toContainText('Deeper is not automatically better');
  await expect(p6.locator('[data-value="closing"]')).toContainText(
    'Both width and depth change how a network is structured.',
  );
});

test('7: the two architectures, each with its actual results and regions', async ({ page }) => {
  await page.goto(P(7));
  const p7 = passage(page, 7);
  for (const [k, rows, grid] of [
    ['A', singleTable().map((r) => ({ ...r, score: r.t.score })), scoreGrid('single', 40, -0.5, 1.5)],
    ['B', xorTable().map((r) => ({ ...r, score: r.t.output.score })), scoreGrid('network', 40, -0.5, 1.5)],
  ] as const) {
    const card = p7.locator(`[data-arch="${k}"]`);
    for (const r of rows)
      await expect(card.locator(`[data-row="${r.a}${r.b}"]`)).toContainText(
        `${r.a}, ${r.b}${s3(r.score)}${r.predicted}${r.y}${r.ok ? '✓' : '✕'}`,
      );
    await expect(card.locator(`[data-value="p7-${k}-count"]`)).toContainText(
      `${rows.filter((r) => r.ok).length} of 4`,
    );
    // The shaded cells are the engine's predictions over the plane.
    const ones = grid.flat().filter((s) => s >= 0.5).length;
    await expect(card.locator('.p22-region-1')).toHaveCount(ones);
    await expect(card.locator('.p22-region-0')).toHaveCount(1600 - ones);
    for (const r of rows)
      await expect(card.locator(`[data-point="${r.a}${r.b}"]`)).toHaveAttribute('data-correct', String(r.ok));
  }
  await expect(p7.locator('[data-value="p7-A-count"]')).toContainText('3 of 4');
  await expect(p7.locator('[data-value="p7-B-count"]')).toContainText('4 of 4');
  await expect(p7.locator('[data-arch="A"]')).toHaveClass(/p22-arch-on/);
  await p7.locator('[data-control="p7-arch:B"]').click();
  await expect(p7.locator('[data-arch="B"]')).toHaveClass(/p22-arch-on/);
  await expect(p7.locator('[data-arch="B"] .p22-band-on')).toHaveAttribute('data-layer-index', '1');
  await expect(p7.locator('[data-value="p7-explain"]')).toContainText('adds a hidden layer');
  await expect(p7.locator('[data-value="p7-takeaway"]')).toContainText(
    'A neural network’s architecture determines how its neurons are organized and how information is processed.',
  );
  for (const t of ['Width determines', 'Depth determines', 'Hidden layers allow'])
    await expect(p7.locator('[data-value="p7-takeaway"]')).toContainText(t);
  await expect(p7.locator('[data-value="p7-takeaway"]')).toContainText('how exactly does information travel');
});

test('reduced motion: values arrive at once, nothing travels', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(P(4));
  const p4 = passage(page, 4);
  await p4.locator('[data-control="p4-send"]').click();
  await expect(p4.locator('[data-value="p4-handover"]')).toBeVisible({ timeout: 500 });
  expect(await p4.locator('.p21-packet-move').count()).toBe(0);
});

test('accessibility of every passage after interaction, both themes (axe, WCAG 2.1 AA)', async ({ page }) => {
  test.setTimeout(180_000);
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank');
    for (let n = 1; n <= 7; n++) {
      await page.goto(P(n));
      await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
      const p = passage(page, n);
      if (n === 1)
        for (const l of ['input', 'hidden', 'output'])
          await p.locator(`[data-control="p1-layer:${l}"]`).click();
      if (n === 2) {
        for (const r of XOR) await p.locator(`[data-control="p2-inspect:${r.a}${r.b}"]`).click();
        await p.locator('[data-control="p2-mode:toggles"]').click();
      }
      if (n === 3) {
        await p.locator('[data-control="p3-handle-q"]').focus();
        await page.keyboard.press('ArrowDown');
        await p.locator('[data-control="p3-reveal"]').click();
        await p.locator('[data-control="p3-continue"]').click();
      }
      if (n === 4) {
        await p.locator('[data-control="p4-hidden:H1"]').click();
        await p.locator('[data-control="p4-send"]').click();
        await expect(p.locator('[data-value="p4-handover"]')).toBeVisible();
      }
      if (n === 5) await p.locator('[data-control="p5-width:4"]').click();
      if (n === 6) await p.locator('[data-control="p6-depth:2"]').click();
      if (n === 7) await p.locator('[data-control="p7-arch:B"]').click();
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
        `passage ${n} (${scheme})`,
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
    test(`${w}×${h}: no passage overflows or clips a control, and the page uses the width`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: w, height: h });
      for (let n = 1; n <= 7; n++) {
        await page.goto(P(n));
        await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
        const r = await page.evaluate((k) => {
          const sec = document.querySelector(`[data-passage="${k}"]`)!;
          const box = sec.getBoundingClientRect();
          const out: string[] = [];
          for (const el of sec.querySelectorAll<HTMLElement>(
            'button, input, select, [role="button"], svg, table',
          )) {
            const b = el.getBoundingClientRect();
            if (b.width === 0 && b.height === 0) continue;
            if (b.left < box.left - 1 || b.right > box.right + 1)
              out.push(`${el.tagName}${el.dataset.control ? ':' + el.dataset.control : ''}`);
          }
          return {
            overflow: document.documentElement.scrollWidth - window.innerWidth,
            width: box.width,
            clipped: out,
          };
        }, n);
        expect(r.overflow, `passage ${n}`).toBeLessThanOrEqual(0);
        expect(r.clipped, `passage ${n}`).toEqual([]);
        expect(r.width, `passage ${n}`).toBeGreaterThanOrEqual(Math.min(w - 80, 1500));
      }
    });
  }

  test('1280×800: each passage’s main figure and its result are on screen together', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    // Measured from the top of the page, so a scroll made by the test tool cannot hide anything.
    const inView = async (sel: string) => {
      const [top, bottom] = await page.locator(sel).evaluate((el) => {
        const r = el.getBoundingClientRect();
        return [r.top + window.scrollY, r.bottom + window.scrollY];
      });
      expect(top, sel).toBeGreaterThanOrEqual(0);
      expect(bottom, sel).toBeLessThanOrEqual(800);
    };
    await page.goto(P(1));
    await inView('[data-passage="1"] [data-figure="network"]');
    await inView('[data-value="p1-role"]');
    await page.goto(P(2));
    await inView('[data-passage="2"] [data-figure="layered-net"]');
    await inView('[data-passage="2"] [data-value="outcome"]');
    await inView('[data-value="p2-table"]');
    await page.goto(P(3));
    await inView('[data-passage="3"] [data-figure="xor-plot"]');
    await inView('[data-value="p3-count"]');
    await page.goto(P(4));
    await inView('[data-passage="4"] [data-figure="layered-net"]');
    await inView('[data-control="p4-hidden:H2"]');
    await page.goto(P(5));
    await inView('[data-passage="5"] [data-figure="layered-net"]');
    await inView('[data-value="p5-width"]');
    await page.goto(P(6));
    await inView('[data-passage="6"] [data-figure="layered-net"]');
    await inView('[data-control="p6-flow"]');
  });
});
