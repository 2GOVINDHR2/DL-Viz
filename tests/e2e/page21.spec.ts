/**
 * Page 2.1 · From a Neuron to a Network (ADR-116), in the built app. Navigation (progress, previous and next, keys,
 * swipe, kept state), every passage's interaction, and that every number shown is the engine's: the expected values
 * are computed here with the same `neuronTrace` / `networkTrace` the page uses, and the prediction rule.
 */
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { classify, networkTrace, neuronTrace } from '../../src/learn/page21/compute';
import { EMAILS, MAIN, NEURON, THRESHOLD, byId } from '../../src/learn/page21/data';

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
    await page.locator('[data-control="passage:16"]').click();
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

  test('8: the threshold decides the predicted label; the actual label never moves', async ({ page }) => {
    await page.goto(P(8));
    const pair = page.locator('[data-passage="8"] [data-value="prediction-pair"]');
    await expect(pair.locator('[data-value="predicted"] [data-label]')).toHaveAttribute(
      'data-label',
      classify(t.score),
    );
    await set(page, 'p8-threshold', '0.95');
    await expect(pair.locator('[data-value="predicted"] [data-label]')).toHaveAttribute(
      'data-label',
      'legitimate',
    );
    await expect(pair.locator('[data-value="actual"] [data-label]')).toHaveAttribute(
      'data-label',
      'suspicious',
    );
    await expect(page.locator('[data-passage="8"] [data-value="side"]')).toHaveText('below');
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

  test('11: fixing one email breaks another; 7 of 8 is reachable; the reason is shown', async ({ page }) => {
    await page.goto(P(11));
    await expect(page.locator('[data-value="p11-score"]')).toContainText('6 of 8');
    await set(page, 'p11:w1', '3');
    await expect(page.locator('[data-value="p11-change"]')).toHaveText(
      'Fixing Your Bank made Corner Bookshop incorrect.',
    );
    for (const [i, v] of ['0.5', '0.5', '0', '-0.5'].entries()) await set(page, `p11:w${i}`, v);
    await set(page, 'p11:b', '-0.5');
    await expect(page.locator('[data-value="p11-score"]')).toContainText('Correct now: 7 of 8');
    for (const e of EMAILS) {
      const ok = classify(neuronTrace(e.x, [0.5, 0.5, 0, -0.5], -0.5).score) === e.actual;
      await expect(page.locator(`[data-email-row="${e.id}"]`)).toHaveAttribute('data-correct', String(ok));
    }
    await page.locator('[data-control="p11-why"]').click();
    await expect(page.locator('[data-value="p11-why-text"]')).toContainText('No: not with one neuron.');
    await expect(page.locator('[data-value="p11-why-text"]')).not.toContainText(/XOR/);
  });
});

test.describe('Component 3 · Multiple neurons working together', () => {
  const t = networkTrace(MAIN.x);

  test('12: the single neuron becomes a 4–3–1 network; a neuron highlights its connections', async ({
    page,
  }) => {
    await page.goto(P(12));
    await page.locator('[data-control="p12-network"]').click();
    const fig = page.locator('[data-passage="12"] [data-figure="network"]');
    for (const id of ['H1', 'H2', 'H3', 'Out'])
      await expect(fig.locator(`[data-neuron="${id}"]`)).toHaveCount(1);
    await expect(fig.locator('[data-edge]')).toHaveCount(15);
    await fig.locator('[data-neuron="H2"]').click();
    await expect(page.locator('[data-value="p12-note"]')).toContainText('H2 receives all four inputs');
    await expect(fig.locator('.p21-dim').first()).toBeAttached();
  });

  test('13: each hidden neuron, same inputs, its own computation and output', async ({ page }) => {
    await page.goto(P(13));
    await expect(page.locator('[data-value="p13-params-note"]')).toContainText('set by hand');
    for (const [j, h] of ['H1', 'H2', 'H3'].entries()) {
      await page.locator(`[data-control="p13-neuron:${h}"]`).click();
      await expect(page.locator(`[data-value="calc-${h}-z"]`)).toContainText(`z = ${s2(t.hidden[j].z)}`);
      await expect(page.locator(`[data-value="calc-${h}-out"]`)).toContainText(s3(t.hidden[j].score));
      await expect(page.locator(`[data-passage="13"] [data-value="hidden-${h}"]`)).toHaveText(
        s3(t.hidden[j].score),
      );
    }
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

  test('16: step through the forward pass on every email; replay; inspect', async ({ page }) => {
    await page.goto(P(16));
    for (const e of EMAILS) {
      await page.locator(`[data-control="p16-email:${e.id}"]`).click();
      const n = networkTrace(e.x);
      for (let k = 0; k < 5; k++) await page.locator('[data-control="p16-step"]').click();
      const fig = page.locator('[data-passage="16"] [data-figure="network"]');
      await expect(fig.locator('[data-value="out-score"]')).toHaveText(`score ${s3(n.output.score)}`);
      for (const [j, h] of ['H1', 'H2', 'H3'].entries())
        await expect(fig.locator(`[data-value="hidden-${h}"]`)).toHaveText(s3(n.hidden[j].score));
      const pair = page.locator('[data-passage="16"] [data-value="prediction-pair"]');
      await expect(pair.locator('[data-value="predicted"] [data-label]')).toHaveAttribute(
        'data-label',
        classify(n.output.score),
      );
      await expect(pair.locator('[data-value="actual"] [data-label]')).toHaveAttribute(
        'data-label',
        e.actual,
      );
    }
    await expect(page.locator('[data-value="p16-stage"]')).toContainText(
      `the threshold ${s3(THRESHOLD)}: predicted`,
    );
    await expect(page.locator('[data-value="p16-end"]')).toContainText(
      'How does the arrangement of neurons and layers affect what a network can represent?',
    );
    await page.locator('[data-control="p16-inspect"]').click();
    await page.locator('[data-passage="16"] [data-neuron="Out"]').click();
    await expect(page.locator('[data-value="calc-Out-out"]')).toContainText(
      s3(networkTrace(byId('parcel').x).output.score),
    );
    await page.locator('[data-control="p16-replay"]').click();
    await expect(page.locator('[data-value="p16-stage"]')).toHaveAttribute('data-stage', '1');
    await expect(page.locator('[data-value="p16-stage"]')).toHaveAttribute('data-stage', '6', {
      timeout: 10_000,
    });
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
      if (n === 16) for (let k = 0; k < 5; k++) await page.locator('[data-control="p16-step"]').click();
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
