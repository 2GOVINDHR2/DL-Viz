/**
 * Page 2.1 · From a Neuron to a Network (ADR-116, targeted fixes ADR-117), in the built app. Navigation (progress, previous and next, keys,
 * swipe, kept state), every passage's interaction, and that every number shown is the engine's: the expected values
 * are computed here with the same `neuronTrace` / `networkTrace` the page uses, and the prediction rule.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { classify, networkTrace, neuronTrace } from '../../src/learn/page21/compute';
import { EMAILS, MAIN, NETWORK, NEURON, THRESHOLD, byId } from '../../src/learn/page21/data';

const P = (n: number) => `/#/page-2-1/${n}`;
const s3 = (v: number) => v.toFixed(3).replace('-', '−');
const s2 = (v: number) => v.toFixed(2).replace('-', '−');
const passage = (page: Page, n: number) => page.locator(`[data-passage="${n}"]`);
const set = async (page: Page, control: string, value: string) => {
  const f = page.locator(`[data-control="${control}:exact"]`);
  await f.fill(value);
  await f.press('Enter');
};

test.describe('navigation', () => {
  test('progress, previous and next, keys, and the address follow the passage', async ({ page }) => {
    await page.goto(P(1));
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 1 of 16');
    await expect(page.locator('.p21-seg')).toHaveCount(16);
    await expect(page.locator('[data-control="passage:1"]')).toHaveAttribute('aria-current', 'step');
    await expect(page.locator('[data-control="p21-prev"]')).toBeDisabled();
    await page.locator('[data-control="p21-next"]').click();
    await expect(page).toHaveURL(/#\/page-2-1\/2$/);
    await expect(
      page.getByRole('heading', { level: 1, name: 'What makes an email suspicious?' }),
    ).toBeVisible();
    await page.keyboard.press('ArrowRight');
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 3 of 16');
    await page.keyboard.press('ArrowLeft');
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 2 of 16');
    // A jump past Passage 13 lands on it until H1, H2 and H3 have been inspected.
    await page.locator('[data-control="passage:16"]').click();
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 13 of 16');
    await page.goto(P(16));
    await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
    await expect(page.getByRole('heading', { level: 1, name: 'Follow the complete network' })).toBeVisible();
  });

  test('the arrow keys leave a slider alone', async ({ page }) => {
    await page.goto(P(9));
    await page.locator('[data-control="p9:b"]').focus();
    await page.keyboard.press('ArrowRight');
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 9 of 16');
    await expect(page.locator('[data-control="p9:b:exact"]')).toHaveValue('-1.9');
  });

  test('going back finds a passage as the learner left it', async ({ page }) => {
    await page.goto(P(1));
    await page.locator('[data-control="p1-open"]').click();
    await page.locator('[data-control="p1-guess:suspicious"]').click();
    await page.locator('[data-control="p21-next"]').click();
    await page.locator('[data-control="p21-prev"]').click();
    await expect(passage(page, 1).locator('[data-value="p1-reveal"]')).toBeVisible();
  });
});

test.describe('swipe', () => {
  test.use({ hasTouch: true, viewport: { width: 390, height: 844 } });
  test('a horizontal swipe moves to the next and the previous passage', async ({ page }) => {
    await page.goto(P(4));
    const stage = page.locator('.p21-stage');
    const box = (await stage.boundingBox())!;
    const swipe = async (dx: number) => {
      const y = box.y + 40;
      await stage.dispatchEvent('pointerdown', {
        pointerType: 'touch',
        clientX: 200,
        clientY: y,
        isPrimary: true,
      });
      await stage.dispatchEvent('pointerup', {
        pointerType: 'touch',
        clientX: 200 + dx,
        clientY: y + 5,
        isPrimary: true,
      });
    };
    await swipe(-120);
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 5 of 16');
    await swipe(120);
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 4 of 16');
    await swipe(-30); // too short: stays
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 4 of 16');
  });
});

test.describe('Component 1 · Introducing the problem', () => {
  test('1: open the email, inspect a part, judge it, see the actual label', async ({ page }) => {
    await page.goto(P(1));
    await page.locator('[data-control="p1-open"]').click();
    await page.locator('[data-passage="1"] [data-part="link"]').click();
    await expect(page.locator('[data-value="p1-note"]')).toContainText(
      'it really leads to paypa1-support.net',
    );
    await page.locator('[data-control="p1-guess:legitimate"]').click();
    const reveal = page.locator('[data-value="p1-reveal"]');
    await expect(reveal).toContainText('Actual classification');
    await expect(reveal.locator('[data-label]').last()).toHaveAttribute('data-label', 'suspicious');
    await expect(reveal).not.toContainText(/neuron|weight/i);
  });

  test('2: select characteristics, then feedback for each', async ({ page }) => {
    await page.goto(P(2));
    const tiles = page.locator('[data-passage="2"] fieldset [data-feature]');
    await tiles.nth(0).click();
    await tiles.nth(3).click();
    await page.locator('[data-control="p2-check"]').click();
    const fb = page.locator('[data-value="p2-feedback"] li');
    await expect(fb).toHaveCount(4);
    await expect(fb.nth(0)).toHaveAttribute('data-correct', 'true'); // links: present, selected
    await expect(fb.nth(1)).toHaveAttribute('data-correct', 'false'); // wording: present, not selected
    await expect(fb.nth(3)).toHaveAttribute('data-correct', 'false'); // formatting: absent, selected
    await expect(page.locator('[data-passage="2"]')).toContainText(
      'A suspicious email does not need all four',
    );
  });

  test('3: pick the more suspicious email; both labels and signs are revealed', async ({ page }) => {
    await page.goto(P(3));
    await page.locator('[data-control="p3-pick:shared-doc"]').click();
    await expect(page.locator('[data-value="p3-reveal"]')).toContainText('✓ Right.');
    await expect(page.locator('[data-value="p3-reveal"]')).toContainText('considered together');
    await expect(page.locator('[data-value="p3-signs-colleague"] .p21-tile-on')).toHaveCount(1);
    await expect(page.locator('[data-value="p3-signs-shared-doc"] .p21-tile-on')).toHaveCount(3);
  });

  test('4: Continue reveals the neuron', async ({ page }) => {
    await page.goto(P(4));
    await page.locator('[data-control="p4-continue"]').click();
    await expect(page.locator('[data-value="p4-neuron"]')).toContainText('artificial neuron');
  });
});

test.describe('Component 2 · Understanding a single neuron', () => {
  const t = neuronTrace(MAIN.x, NEURON.w, NEURON.b);

  test('5: the neuron explains its role by click and by keyboard', async ({ page }) => {
    await page.goto(P(5));
    await page.locator('[data-passage="5"] [data-neuron="N"]').focus();
    await page.keyboard.press('Enter');
    await expect(page.locator('[data-value="p5-role"]')).toContainText('The neuron’s role');
  });

  test('6: the inputs are the email’s, and travel to the neuron', async ({ page }) => {
    await page.goto(P(6));
    for (const [i, id] of ['links', 'wording', 'sender', 'formatting'].entries())
      await expect(page.locator(`[data-value="p6-x-${id}"]`)).toHaveText(String(MAIN.x[i]));
    await page.locator('[data-control="p6-input:sender"]').click();
    await expect(page.locator('[data-value="p6-note"]')).toContainText('Sender reputation = 1');
    await page.locator('[data-control="p6-send"]').click();
    await expect(page.locator('[data-passage="6"] .p21-packet')).toHaveCount(4);
  });

  test('7: each stage shows the engine’s values', async ({ page }) => {
    await page.goto(P(7));
    for (let k = 0; k < 4; k++) await page.locator('[data-control="p7-step"]').click();
    const calc = page.locator('[data-value="p7-calc"]');
    for (const [i, id] of ['links', 'wording', 'sender', 'formatting'].entries())
      await expect(page.locator(`[data-value="p7-contrib-${id}"]`)).toContainText(
        `= ${s2(t.contributions[i])}`,
      );
    await expect(calc.locator('[data-value="p7-z"]')).toContainText(`z = ${s2(t.z)}`);
    await expect(calc.locator('[data-value="p7-activation"]')).toContainText(s3(t.score));
    await expect(page.locator('[data-passage="7"] [data-value="neuron-score"]')).toHaveText(s3(t.score));
  });

  test('8: one threshold value drives the text, the line, its label, the side and the prediction', async ({
    page,
  }) => {
    await page.goto(P(8));
    const p8 = passage(page, 8);
    const pair = p8.locator('[data-value="prediction-pair"]');
    const check = async (th: number) => {
      const txt = th.toFixed(2);
      const side = t.score >= th ? 'at or above' : 'below';
      await expect(p8.locator('[data-value="p8-threshold-text"]')).toHaveText(txt);
      await expect(p8.locator('[data-value="threshold-label"]')).toHaveText(`threshold ${txt}`);
      await expect(p8.locator('[data-value="score-scale"] [data-value="threshold"]')).toHaveText(txt);
      await expect(p8.locator('[data-value="score-scale"]')).toHaveAttribute('data-threshold', String(th));
      await expect(p8.locator('[data-value="side"]')).toHaveText(side);
      await expect(p8.locator('[data-value="p8-explain"]')).toContainText(`which is ${side} the threshold`);
      await expect(pair.locator('[data-value="predicted"] [data-label]')).toHaveAttribute(
        'data-label',
        classify(t.score, th),
      );
      await expect(pair.locator('[data-value="actual"] [data-label]')).toHaveAttribute(
        'data-label',
        'suspicious',
      );
      // The line is drawn where the scale puts the threshold.
      const x = Number(await p8.locator('[data-value="threshold-line"]').getAttribute('x1'));
      expect(x).toBeCloseTo(20 + th * 480, 6);
    };
    await check(THRESHOLD);
    await set(page, 'p8-threshold', '0.95');
    await check(0.95);
    // Dragging the slider updates everything at once.
    const slider = p8.locator('[data-control="p8-threshold"]');
    const b = (await slider.boundingBox())!;
    await page.mouse.move(b.x + b.width - 6, b.y + b.height / 2);
    await page.mouse.down();
    await page.mouse.move(b.x + 6, b.y + b.height / 2, { steps: 10 });
    await page.mouse.up();
    await check(0.05);
    await page.locator('[data-control="p8-reset"]').click();
    await check(THRESHOLD);
    // Nothing on the passage reaches past the window, at the far ends of the slider either.
    for (const v of ['0.05', '0.95']) {
      await set(page, 'p8-threshold', v);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      expect(overflow).toBeLessThanOrEqual(0);
      const svg = (await p8.locator('[data-value="score-scale"] svg').boundingBox())!;
      for (const sel of ['[data-value="threshold-label"]', '.p21-scale-zone >> nth=1']) {
        const l = (await p8.locator(`[data-value="score-scale"] ${sel}`).boundingBox())!;
        expect(l.x).toBeGreaterThanOrEqual(svg.x - 0.5);
        expect(l.x + l.width).toBeLessThanOrEqual(svg.x + svg.width + 0.5);
      }
    }
  });

  test('9: weights and bias recompute everything at once', async ({ page }) => {
    await page.goto(P(9));
    await set(page, 'p9:b', '-4');
    const u = neuronTrace(MAIN.x, NEURON.w, -4);
    await expect(page.locator('[data-passage="9"] [data-value="neuron-score"]')).toHaveText(s3(u.score));
    await expect(page.locator('[data-passage="9"] [data-value="predicted"] [data-label]')).toHaveAttribute(
      'data-label',
      classify(u.score),
    );
    await expect(page.locator('[data-passage="9"] [data-value="actual"] [data-label]')).toHaveAttribute(
      'data-label',
      'suspicious',
    );
    await page.locator('[data-control="p9-reset"]').click();
    await expect(page.locator('[data-passage="9"] [data-value="neuron-score"]')).toHaveText(s3(t.score));
  });

  test('10: one fixed neuron on every email', async ({ page }) => {
    await page.goto(P(10));
    for (const e of EMAILS) {
      await page.locator(`[data-control="p10-email:${e.id}"]`).click();
      const v = neuronTrace(e.x, NEURON.w, NEURON.b);
      await expect(page.locator('[data-passage="10"] [data-value="score"]')).toHaveText(s3(v.score));
      await expect(page.locator('[data-passage="10"] [data-value="predicted"] [data-label]')).toHaveAttribute(
        'data-label',
        classify(v.score),
      );
      await expect(page.locator('[data-passage="10"] [data-value="actual"] [data-label]')).toHaveAttribute(
        'data-label',
        e.actual,
      );
    }
    await expect(page.locator('[data-value="p10-summary"]')).toContainText('right on 6 of 8');
  });

  test('11: the challenge leads; fixing one email breaks another; 7 of 8 is reachable; restore', async ({
    page,
  }) => {
    await page.goto(P(11));
    const challenge = page.locator('[data-value="p11-challenge"]');
    await expect(challenge).toContainText('Challenge: can any setting get all eight right?');
    // The challenge comes before the controls on the page.
    const cy = (await challenge.boundingBox())!.y;
    expect(cy).toBeLessThan((await page.locator('[data-control="p11:w0"]').boundingBox())!.y);
    await expect(page.locator('[data-value="p11-score"]')).toContainText('Correct now: 6 of 8');
    await expect(challenge.locator('.p21-dot-ok')).toHaveCount(6);
    await set(page, 'p11:w1', '3');
    await expect(page.locator('[data-value="p11-change"]')).toHaveText(
      'Fixing Your Bank made Corner Bookshop incorrect.',
    );
    for (const [i, v] of ['0.5', '0.5', '0', '-0.5'].entries()) await set(page, `p11:w${i}`, v);
    await set(page, 'p11:b', '-0.5');
    await expect(page.locator('[data-value="p11-score"]')).toContainText('Correct now: 7 of 8');
    await expect(page.locator('[data-value="p11-score"]')).toContainText('best so far: 7 of 8');
    await expect(challenge.locator('.p21-dot-ok')).toHaveCount(7);
    for (const e of EMAILS) {
      const ok = classify(neuronTrace(e.x, [0.5, 0.5, 0, -0.5], -0.5).score) === e.actual;
      await expect(page.locator(`[data-email-row="${e.id}"]`)).toHaveAttribute('data-correct', String(ok));
    }
    await page.locator('[data-email-row="meeting"] button').click();
    await page.locator('[data-control="p11-why"]').click();
    await expect(page.locator('[data-value="p11-why-text"]')).toContainText('No: not with one neuron.');
    await expect(page.locator('[data-value="p11-why-text"]')).not.toContainText(/XOR/);
    // Restore: the original experiment, not just one slider.
    await page.locator('[data-control="p11-restore"]').click();
    for (const [i, v] of NEURON.w.entries())
      await expect(page.locator(`[data-control="p11:w${i}:exact"]`)).toHaveValue(String(v));
    await expect(page.locator('[data-control="p11:b:exact"]')).toHaveValue(String(NEURON.b));
    await expect(page.locator('[data-value="p11-score"]')).toContainText('Correct now: 6 of 8');
    await expect(page.locator('[data-value="p11-score"]')).toContainText('best so far: 6 of 8');
    await expect(page.locator('[data-value="p11-why-text"]')).toHaveCount(0);
    await expect(page.locator('[data-value="p11-change"]')).toHaveCount(0);
    await expect(page.locator('[data-value="p11-inspect"]')).toContainText('Your Bank');
    await expect(page.locator('[data-control="p11-restore"]')).toBeDisabled();
  });

  test('9 and 11: every weight and bias slider drags continuously with the mouse, and the keys move it', async ({
    page,
  }) => {
    for (const [n, prefix] of [
      [9, 'p9'],
      [11, 'p11'],
    ] as const) {
      await page.goto(P(n));
      for (const c of ['w0', 'w1', 'w2', 'w3', 'b']) {
        const s = page.locator(`[data-control="${prefix}:${c}"]`);
        await s.scrollIntoViewIfNeeded();
        const b = (await s.boundingBox())!;
        const seen: number[] = [];
        await page.mouse.move(b.x + 8, b.y + b.height / 2);
        await page.mouse.down();
        for (let k = 1; k <= 8; k++) {
          await page.mouse.move(b.x + 8 + ((b.width - 16) * k) / 8, b.y + b.height / 2);
          seen.push(Number(await s.inputValue()));
        }
        await page.mouse.up();
        // Every move moved the value, upwards, to the far end.
        for (let k = 1; k < seen.length; k++) expect(seen[k], `${prefix}:${c}`).toBeGreaterThan(seen[k - 1]);
        expect(seen.at(-1)).toBe(4);
        await s.focus();
        await page.keyboard.press('ArrowLeft');
        await expect(s).toHaveValue('3.9');
      }
      if (n === 9) {
        const u = neuronTrace(MAIN.x, [3.9, 3.9, 3.9, 3.9], 3.9);
        await expect(passage(page, 9).locator('[data-value="neuron-score"]')).toHaveText(s3(u.score));
        await expect(passage(page, 9).locator('[data-value="score-marker"]')).toBeAttached();
      }
    }
  });
});

test.describe('Component 3 · Multiple neurons working together', () => {
  const t = networkTrace(MAIN.x);

  test('12: the single neuron becomes a 4–3–1 network, and back', async ({ page }) => {
    await page.goto(P(12));
    await page.locator('[data-control="p12-network"]').click();
    const fig = page.locator('[data-passage="12"] [data-figure="network"]');
    for (const id of ['H1', 'H2', 'H3', 'Out'])
      await expect(fig.locator(`[data-neuron="${id}"]`)).toHaveCount(1);
    await expect(fig.locator('[data-edge]')).toHaveCount(15);
    await fig.locator('[data-neuron="H2"]').click();
    await expect(page.locator('[data-value="p12-note"]')).toContainText('H2 receives all four inputs');
    await expect(fig.locator('.p21-dim').first()).toBeAttached();
    // The transition is not one-way.
    await page.locator('[data-control="p12-single"]').click();
    await expect(fig.locator('[data-neuron="N"]')).toHaveCount(1);
    await expect(fig.locator('[data-neuron="H1"], [data-neuron="Out"]')).toHaveCount(0);
    await expect(fig.locator('.p21-dim')).toHaveCount(0);
    await expect(page.locator('[data-control="p12-network"]')).toBeVisible();
    await page.locator('[data-control="p12-network"]').click();
    await expect(fig.locator('[data-edge]')).toHaveCount(15);
  });

  test('13: a guided inspection of H1, H2 and H3; the page waits for all three', async ({ page }) => {
    await page.goto(P(12));
    await page.locator('[data-control="p21-next"]').click();
    const p13 = passage(page, 13);
    const fig = p13.locator('[data-figure="network"]');
    await expect(p13.locator('[data-value="p13-params-note"]')).toContainText('set by hand');
    await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
    await expect(page.locator('[data-value="p21-gate"]')).toHaveText('Inspect H1, H2 and H3 to continue.');
    await page.keyboard.press('ArrowRight');
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 13 of 16');
    await page.locator('[data-control="passage:15"]').click();
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 13 of 16');
    for (const [j, h] of ['H1', 'H2', 'H3'].entries()) {
      await expect(p13.locator('[data-value="p13-task"]')).toContainText(`select ${h}`);
      await expect(p13.locator(`[data-control="p13-neuron:${h}"]`)).toHaveAttribute('data-state', 'next');
      await expect(fig.locator(`[data-neuron="${h}"]`)).toHaveAttribute('data-mark', 'next');
      await fig.locator(`[data-neuron="${h}"]`).click();
      const n = NETWORK.hidden[j];
      await expect(p13.locator('[data-value="p13-params"]')).toContainText(
        `weights ${n.w.map((v) => v.toFixed(1)).join(', ')}; bias ${n.b.toFixed(1).replace('-', '−')}`,
      );
      for (let i = 0; i < 4; i++)
        await expect(p13.locator(`[data-value="calc-${h}-c${i}"]`)).toContainText(
          `= ${s2(t.hidden[j].contributions[i])}`,
        );
      await expect(p13.locator(`[data-value="calc-${h}-z"]`)).toContainText(`z = ${s2(t.hidden[j].z)}`);
      await expect(p13.locator(`[data-value="calc-${h}-out"]`)).toContainText(s3(t.hidden[j].score));
      // The selected neuron's four incoming connections are highlighted and carry "input × weight".
      for (let i = 0; i < 4; i++)
        await expect(fig.locator(`[data-value="edge-label-x${i}-${h}"]`)).toHaveText(
          `${t.x[i]} × ${n.w[i].toFixed(1).replace('-', '−')}`,
        );
      await expect(p13.locator(`[data-control="p13-neuron:${h}"]`)).toHaveAttribute(
        'data-state',
        'inspected',
      );
      if (j < 2) await expect(page.locator('[data-control="p21-next"]')).toBeDisabled();
    }
    await expect(p13.locator('[data-value="p13-task"]')).toContainText('All three inspected');
    await expect(page.locator('[data-value="p21-gate"]')).toHaveCount(0);
    // Revisit an inspected neuron.
    await p13.locator('[data-control="p13-neuron:H1"]').click();
    await expect(p13.locator('[data-value="calc-H1-out"]')).toContainText(s3(t.hidden[0].score));
    await page.locator('[data-control="p21-next"]').click();
    await expect(page.locator('[data-value="passage-count"]')).toContainText('Passage 14 of 16');
  });

  test('14: a connection carries its source’s actual output, only once computed', async ({ page }) => {
    await page.goto(P(14));
    const fig = page.locator('[data-passage="14"] [data-figure="network"]');
    // A horizontal connection has a zero-height box, which Playwright never calls stable: select it by keyboard.
    await fig.locator('[data-edge="H2-Out"]').focus();
    await page.keyboard.press('Enter');
    await expect(page.locator('[data-value="p14-inspect"]')).toContainText('once H2 has computed it');
    await expect(fig.locator('[data-value="edge-value"]')).toHaveCount(0);
    await page.locator('[data-control="p14-continue"]').click();
    await expect(fig.locator('[data-value="hidden-H2"]')).toHaveText(s3(t.hidden[1].score));
    await expect(fig.locator('[data-value="edge-value"]')).toHaveText(`carries ${s3(t.hidden[1].score)}`);
    await page.locator('[data-control="p14-continue"]').click();
    await expect(fig.locator('[data-value="out-score"]')).toHaveText(`score ${s3(t.output.score)}`);
    await expect(page.locator('[data-value="p14-out"]')).toContainText(t.output.x.map(s3).join(', '));
  });

  test('15: each layer explains its role', async ({ page }) => {
    await page.goto(P(15));
    for (const [l, text] of [
      ['input', 'computes nothing'],
      ['hidden', 'H1, H2 and H3'],
      ['output', 'final score'],
    ]) {
      await page.locator(`[data-control="p15-layer:${l}"]`).click();
      await expect(page.locator('[data-value="p15-role"]')).toContainText(text);
      await expect(page.locator(`[data-passage="15"] [data-layer="${l}"]`)).toHaveAttribute(
        'aria-pressed',
        'true',
      );
    }
  });

  const stageOf = (page: Page) => page.locator('[data-value="p16-stage"]');
  const step = (page: Page) => page.locator('[data-control="p16-step"]').click();

  test('16: every stage shows the engine’s values, on every email', async ({ page }) => {
    await page.goto(P(16));
    const p16 = passage(page, 16);
    const fig = p16.locator('[data-figure="network"]');
    for (const e of EMAILS) {
      await p16.locator(`[data-control="p16-email:${e.id}"]`).click();
      const n = networkTrace(e.x);
      // Stage 1: the inputs, and the connections that carry them.
      await expect(stageOf(page)).toHaveAttribute('data-stage', '1');
      for (const [i, f] of ['links', 'wording', 'sender', 'formatting'].entries())
        await expect(fig.locator(`[data-value="net-x-${f}"]`)).toHaveText(String(n.x[i]));
      await expect(fig.locator('.p21-edge-active')).toHaveCount(12);
      // Stage 2: values travel to the hidden neurons; each neuron's computation, inspectable one by one.
      await step(page);
      await expect(fig.locator('.p21-packet')).toHaveCount(12);
      await expect(p16.locator('[data-value="p16-hidden-table"]')).toBeVisible();
      for (const [j, h] of (['H1', 'H2', 'H3'] as const).entries()) {
        await p16.locator(`[data-control="p16-hidden:${h}"]`).click();
        for (let i = 0; i < 4; i++)
          await expect(p16.locator(`[data-value="calc-${h}-c${i}"]`)).toContainText(
            `= ${s2(n.hidden[j].contributions[i])}`,
          );
        await expect(p16.locator(`[data-value="calc-${h}-z"]`)).toContainText(`z = ${s2(n.hidden[j].z)}`);
        await expect(p16.locator(`[data-value="calc-${h}-out"]`)).toContainText(s3(n.hidden[j].score));
        await expect(fig.locator(`[data-value="hidden-${h}"]`)).toHaveText(s3(n.hidden[j].score));
        await expect(fig.locator(`[data-value="edge-label-x0-${h}"]`)).toHaveText(
          `${n.x[0]} × ${NETWORK.hidden[j].w[0].toFixed(1).replace('-', '−')}`,
        );
        const row = p16.locator(`[data-hidden-row="${h}"]`);
        await expect(row).toContainText(s2(n.hidden[j].sum));
        await expect(row).toContainText(s3(n.hidden[j].score));
      }
      await expect(fig.locator('[data-value="out-score"]')).toHaveCount(0);
      // Stage 3: the hidden outputs travel to Out, which receives exactly them.
      await step(page);
      for (const [j, h] of ['H1', 'H2', 'H3'].entries()) {
        expect(n.output.x[j]).toBe(n.hidden[j].score);
        await expect(fig.locator(`[data-value="edge-label-${h}-Out"]`)).toHaveText(
          `carries ${s3(n.hidden[j].score)}`,
        );
        await expect(p16.locator(`[data-handover="${h}"]`)).toContainText(
          `${s3(n.hidden[j].score)}${s3(n.output.x[j])}`,
        );
      }
      // Stage 4: Out's computation on those values.
      await step(page);
      for (let k = 0; k < 3; k++)
        await expect(p16.locator(`[data-value="calc-Out-c${k}"]`)).toContainText(
          `${s3(n.output.x[k])} × weight ${NETWORK.output.w[k].toFixed(1).replace('-', '−')} = ${s3(n.output.contributions[k])}`,
        );
      await expect(p16.locator('[data-value="calc-Out-z"]')).toContainText(`z ≈ ${s2(n.output.z)}`);
      await expect(p16.locator('[data-value="calc-Out-out"]')).toContainText(s3(n.output.score));
      await expect(fig.locator('[data-value="out-score"]')).toHaveText(`score ${s3(n.output.score)}`);
      // Stage 5: the score against the threshold; predicted and actual apart.
      await step(page);
      await expect(p16.locator('[data-value="score-scale"]')).toHaveAttribute(
        'data-threshold',
        String(THRESHOLD),
      );
      await expect(p16.locator('[data-value="score-scale"] [data-value="score"]')).toHaveText(
        s3(n.output.score),
      );
      const pair = p16.locator('[data-value="prediction-pair"]');
      await expect(pair.locator('[data-value="predicted"] [data-label]')).toHaveAttribute(
        'data-label',
        classify(n.output.score),
      );
      await expect(pair.locator('[data-value="actual"] [data-label]')).toHaveAttribute(
        'data-label',
        e.actual,
      );
      await expect(pair).toHaveAttribute('data-correct', 'true');
    }
    await expect(p16.locator('[data-value="p16-end"]')).toContainText(
      'How does the arrangement of neurons and layers affect what a network can represent?',
    );
  });

  test('16: back and forward through the stages, inspect, pause, replay and restart', async ({ page }) => {
    await page.goto(P(16));
    const p16 = passage(page, 16);
    const fig = p16.locator('[data-figure="network"]');
    await p16.locator('[data-control="p16-email:parcel"]').click();
    const n = networkTrace(byId('parcel').x);
    for (let k = 0; k < 4; k++) await step(page);
    await expect(stageOf(page)).toHaveAttribute('data-stage', '5');
    // Revisit an earlier stage, by the button and by the stage list.
    await p16.locator('[data-control="p16-back"]').click();
    await expect(stageOf(page)).toHaveAttribute('data-stage', '4');
    await p16.locator('[data-control="p16-stage:2"]').click();
    await expect(stageOf(page)).toHaveAttribute('data-stage', '2');
    await expect(p16.locator('[data-value="calc-H1-out"]')).toContainText(s3(n.hidden[0].score));
    // Inspect: any neuron or connection, with the values of the stage reached.
    await p16.locator('[data-control="p16-stage:4"]').click();
    await p16.locator('[data-control="p16-inspect"]').click();
    await fig.locator('[data-neuron="Out"]').click();
    await expect(p16.locator('[data-value="p16-inspect"] [data-value="calc-Out-out"]')).toContainText(
      s3(n.output.score),
    );
    await fig.locator('[data-neuron="H3"]').click();
    await expect(p16.locator('[data-value="p16-inspect"] [data-value="calc-H3-out"]')).toContainText(
      s3(n.hidden[2].score),
    );
    // Restart: the first stage of the same email, with no selection, inspector or playback.
    await p16.locator('[data-control="p16-restart"]').click();
    await expect(stageOf(page)).toHaveAttribute('data-stage', '1');
    await expect(p16.locator('[data-control="p16-email:parcel"]')).toHaveAttribute('aria-checked', 'true');
    await expect(p16.locator('[data-value="p16-inspect"]')).toHaveCount(0);
    await expect(p16.locator('[data-control="p16-inspect"]')).toHaveAttribute('aria-pressed', 'false');
    await expect(p16.locator('[data-control="p16-stage:2"]')).toBeDisabled();
    await expect(fig.locator('[data-value="hidden-H1"]')).toHaveCount(0);
    await expect(fig.locator('[data-value="out-score"]')).toHaveCount(0);
    await expect(fig.locator('.p21-selected')).toHaveCount(0);
    // Replay plays the stages in order; Pause holds the current one; Resume carries on to the end.
    await p16.locator('[data-control="p16-replay"]').click();
    await expect(stageOf(page)).toHaveAttribute('data-stage', '2', { timeout: 10_000 });
    await p16.locator('[data-control="p16-pause"]').click();
    const held = await stageOf(page).getAttribute('data-stage');
    await page.waitForTimeout(4500);
    await expect(stageOf(page)).toHaveAttribute('data-stage', held!);
    await p16.locator('[data-control="p16-play"]').click();
    await expect(stageOf(page)).toHaveAttribute('data-stage', '5', { timeout: 20_000 });
    await expect(fig.locator('[data-value="out-score"]')).toHaveText(`score ${s3(n.output.score)}`);
  });
});

test.describe('reduced motion', () => {
  test.use({ reducedMotion: 'reduce' });
  test('values arrive without movement', async ({ page }) => {
    await page.goto(P(14));
    await page.locator('[data-control="p14-continue"]').click();
    await expect(page.locator('[data-passage="14"] [data-value="hidden-H1"]')).toBeVisible();
    const anim = await page.locator('[data-passage="14"] .p21-packet-move').count();
    expect(anim).toBe(0);
  });

  test('Passage 16: every stage’s values appear at once, nothing moves, the guided ring is still', async ({
    page,
  }) => {
    const n = networkTrace(MAIN.x);
    await page.goto(P(16));
    const p16 = passage(page, 16);
    await p16.locator('[data-control="p16-step"]').click();
    await expect(p16.locator('[data-value="hidden-H2"]')).toHaveText(s3(n.hidden[1].score), { timeout: 500 });
    expect(await p16.locator('.p21-packet-move').count()).toBe(0);
    await p16.locator('[data-control="p16-step"]').click();
    await expect(p16.locator('[data-value="edge-label-H3-Out"]')).toHaveText(
      `carries ${s3(n.hidden[2].score)}`,
      {
        timeout: 500,
      },
    );
    await page.goto(P(13));
    const ring = page.locator('[data-passage="13"] .p21-next-ring');
    expect(await ring.evaluate((el) => getComputedStyle(el).animationName)).toBe('none');
  });
});

test('accessibility of every passage after interaction, both themes (axe, WCAG 2.1 AA)', async ({ page }) => {
  test.setTimeout(180_000);
  for (const scheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('about:blank'); // a fresh page: passages keep their state across hash changes
    for (let n = 1; n <= 16; n++) {
      await page.goto(P(n));
      await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
      if (n === 1) {
        await page.locator('[data-control="p1-open"]').click();
        await page.locator('[data-control="p1-guess:suspicious"]').click();
      }
      if (n === 11) await page.locator('[data-control="p11-why"]').click();
      if (n === 13)
        for (const h of ['H1', 'H2', 'H3']) await page.locator(`[data-control="p13-neuron:${h}"]`).click();
      if (n === 16) {
        await page.locator('[data-control="p16-step"]').click();
        await expect(page.locator('[data-value="p16-hidden-table"]')).toBeVisible();
        await page.locator('[data-control="p16-inspect"]').click();
        for (let k = 0; k < 3; k++) await page.locator('[data-control="p16-step"]').click();
      }
      // Measure the settled page, not a frame of a fade-in.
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
      test.setTimeout(120_000);
      await page.setViewportSize({ width: w, height: h });
      for (let n = 1; n <= 16; n++) {
        await page.goto(P(n));
        await expect(page.locator(`[data-passage="${n}"] h1`)).toBeVisible();
        const r = await page.evaluate((k) => {
          const sec = document.querySelector(`[data-passage="${k}"]`)!;
          const box = sec.getBoundingClientRect();
          const out: string[] = [];
          for (const el of sec.querySelectorAll<HTMLElement>('button, input, select, [role="button"], svg')) {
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
        // The content column is as wide as the window allows (up to 1560 px), not a narrow reading column.
        expect(r.width, `passage ${n}`).toBeGreaterThanOrEqual(Math.min(w - 80, 1500));
      }
    });
  }

  test('1280×800: each experiment’s diagram, controls and calculations are on screen together', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    // Measured from the top of the page (the window is never scrolled by the learner here), so a scroll made by the
    // test tool itself cannot hide content below the window.
    const inView = async (sel: string) => {
      const [top, bottom] = await page.locator(sel).evaluate((el) => {
        const r = el.getBoundingClientRect();
        return [r.top + window.scrollY, r.bottom + window.scrollY];
      });
      expect(top, sel).toBeGreaterThanOrEqual(0);
      expect(bottom, sel).toBeLessThanOrEqual(800);
    };
    await page.goto(P(8));
    for (const sel of ['score-scale', 'prediction-pair'])
      await inView(`[data-passage="8"] [data-value="${sel}"]`);
    await inView('[data-control="p8-threshold"]');
    await page.goto(P(9));
    await inView('[data-passage="9"] .p21-neuron-fig');
    await inView('[data-passage="9"] [data-value="prediction-pair"]');
    for (const c of ['w0', 'w1', 'w2', 'w3', 'b']) await inView(`[data-control="p9:${c}"]`);
    await page.goto(P(11));
    await inView('[data-value="p11-challenge"]');
    for (const c of ['w0', 'w1', 'w2', 'w3', 'b']) await inView(`[data-control="p11:${c}"]`);
    await page.goto(P(13));
    await page.locator('[data-control="p13-neuron:H1"]').click();
    await inView('[data-passage="13"] [data-figure="network"]');
    await inView('[data-passage="13"] [data-value="calc-H1-out"]');
    await page.goto(P(15));
    await inView('[data-passage="15"] [data-figure="network"]');
    await inView('[data-value="p15-role"]');
    await page.goto(P(16));
    for (let k = 1; k <= 5; k++) {
      if (k > 1) await page.locator('[data-control="p16-step"]').click();
      if (k === 2) await expect(page.locator('[data-value="p16-hidden-table"]')).toBeVisible();
      if (k === 3) await expect(page.locator('[data-value="p16-handover"]')).toBeVisible();
      await inView('[data-passage="16"] [data-figure="network"]');
      await inView('[data-value="p16-stage"]');
      await inView('[data-control="p16-step"]');
      await inView('[data-control="p16-restart"]');
    }
  });
});
