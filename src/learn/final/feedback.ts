/**
 * What the page says when training stops, or when two trained models are compared (ADR-137, extended in ADR-138).
 *
 * Every message is read from evidence about the actual network: how training ended (the stopping rule's reason),
 * how many training points are on the wrong side, how the training and test loss moved, whether the wrong points sit
 * among points of the other group (overlapping examples no boundary can separate), the learning rate and whether the
 * loss jumped around, whether ReLU neurons went inactive, and — when there is one — how the previous trained model on
 * the same points did. A diagnosis is only made when that evidence supports it; otherwise the message describes what
 * happened and offers one thing to try, with the reason it might help. The decision always stays with the learner.
 */
import { ACTS, type DatasetId, type LayerSpec, type LossPoint, type Outcome } from './net';

export type Tone = 'learned' | 'close' | 'struggling' | 'stalled' | 'progress' | 'info';

export interface Feedback {
  tone: Tone;
  /** One or two short sentences: what the network is doing. */
  text: string;
  /** One optional suggestion, with why it might help. */
  tip?: string;
}

/** What the learner's points look like to the network after a training session. */
export interface Evidence {
  dataset: DatasetId;
  hidden: LayerSpec[];
  lr: number;
  outcome: Outcome;
  /** Training points on the wrong side, out of `total`. */
  wrong: number;
  total: number;
  /** Test points (held out, never trained on) on the wrong side, out of `testTotal`. */
  testWrong: number;
  testTotal: number;
  /** How many of the wrong training points sit among points of the other group (see `ambiguous`). */
  ambiguous: number;
  /** Whether this was a continued session (after an earlier one ended). */
  continued: boolean;
  /** Wrong training points and training loss at the start of this session. */
  startWrong: number;
  startLoss: number;
  loss: number;
  /** Training and test loss at every epoch so far (this network's whole history). */
  history: LossPoint[];
  /** Hidden ReLU neurons that output 0 for every training point. */
  inactive: number;
}

/** A plain-words name for each pattern's shape, for messages. */
export const SHAPE: Record<DatasetId, string> = {
  linear: 'two separate groups',
  xor: 'four-corner pattern',
  circles: 'circular pattern',
  moons: 'curved, interlocking shapes',
  spiral: 'spiral',
};

const pts = (n: number) => `${n} ${n === 1 ? 'point' : 'points'}`;
const neuronsOf = (h: LayerSpec[]) => h.reduce((a, l) => a + l.units, 0);

/** Points that "close" counts as nearly there: a handful, or 5 % of the points. */
export const closeEnough = (total: number): number => Math.max(3, Math.round(total * 0.05));

/**
 * The test loss has risen well above its lowest value while the training loss stayed low: the network is fitting the
 * training points' particular positions rather than the pattern. Read from the loss history only.
 */
export function overfitting(history: LossPoint[]): boolean {
  if (history.length < 50) return false;
  const last = history[history.length - 1];
  let best = history[0];
  for (const h of history) if (h.test < best.test) best = h;
  return (
    last.test > best.test * 1.5 &&
    last.test - best.test > 0.1 &&
    last.train < last.test / 2 &&
    best.epoch < last.epoch * 0.8
  );
}

/** The training loss went up noticeably, again and again: the adjustments are overshooting. */
export function jumpy(history: LossPoint[]): boolean {
  let rises = 0;
  for (let i = 1; i < history.length; i++)
    if (history[i].train > history[i - 1].train * 1.05 && history[i].train - history[i - 1].train > 0.01)
      rises++;
  return rises >= 5;
}

const FIT_TIP =
  'Notice the test loss in the graph: it has been rising while the training loss stayed low. The network is following the exact positions of the training points — noise included — more than the pattern itself. A smaller network has less room to do that, or try less noise.';

const tp = (n: number) => `${n} training ${n === 1 ? 'point' : 'points'}`;
const NUM = ['No', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten'];
/** "Two" for small counts at the start of a sentence, digits otherwise. */
export const countWord = (n: number): string => NUM[n] ?? String(n);

/**
 * The held-out test points, separately from the training points: they are never trained on, so a network can have
 * every training point right and still misclassify some of them.
 */
export function testSentence(testWrong: number, testTotal: number): string {
  if (testTotal === 0) return '';
  if (testWrong === 0) return `All ${testTotal} test points, which it never trained on, are correct too.`;
  return `Test points (never trained on): ${testTotal - testWrong} of ${testTotal} correct; ${countWord(testWrong).toLowerCase()} ${testWrong === 1 ? 'is' : 'are'} on the wrong side (dashed rings).`;
}

/** The message after a training session ends: the verdict on the training points, then the test points. */
export function afterTraining(e: Evidence): Feedback {
  const v = verdict(e);
  const t = testSentence(e.testWrong, e.testTotal);
  return t ? { ...v, text: `${v.text} ${t}` } : v;
}

/** The message after a training session ends. */
function verdict(e: Evidence): Feedback {
  const flat = e.hidden.length === 0;
  const neurons = neuronsOf(e.hidden);
  const fits = overfitting(e.history);

  if (e.outcome === 'stopped')
    return {
      tone: 'info',
      text: `You stopped training. ${e.wrong === 0 ? `All ${e.total} training points are on the correct side.` : `${tp(e.wrong)} ${e.wrong === 1 ? 'is' : 'are'} still on the wrong side.`}`,
      tip: 'Continue training carries on with this same network from exactly where it stopped.',
    };

  if (e.wrong === 0) {
    if (e.continued && e.startWrong === 0)
      return {
        tone: 'learned',
        text: 'Every training point was already on the right side, and still is. With more training the coloured regions grow stronger: the network is becoming more certain, though the boundary itself barely moves.',
        tip: fits ? FIT_TIP : undefined,
      };
    return {
      tone: 'learned',
      text: flat
        ? `Your network has learned to separate these groups — with a single straight boundary, which is all ${SHAPE[e.dataset]} need.`
        : `Your network has learned the ${SHAPE[e.dataset]}: all ${e.total} training points are on the correct side of its boundary.`,
      tip: fits
        ? FIT_TIP
        : 'You can keep training it, test it on new examples, or change the network and see whether a smaller or different one manages too.',
    };
  }

  if (e.outcome === 'limit') {
    return {
      tone: 'progress',
      text: `Your network is still making progress — ${e.wrong < e.startWrong ? `it went from ${e.startWrong} to ${tp(e.wrong)} on the wrong side this time` : 'its training loss is still falling'} — but this training session has reached its length limit.`,
      tip: fits
        ? FIT_TIP
        : 'Press Continue training to give it another session: it carries on from exactly where it is now.',
    };
  }

  // Stopped improving.
  const mostlyAmbiguous = e.wrong > 0 && e.ambiguous >= Math.ceil(e.wrong * 0.6);
  if (mostlyAmbiguous)
    return {
      tone: 'close',
      text: `Your network has stopped improving. ${e.wrong <= closeEnough(e.total) * 2 ? `The ${tp(e.wrong)} still on the wrong side` : `Most of the ${tp(e.wrong)} still on the wrong side`} sit right among points of the other group, so no boundary could put them on the correct side without misplacing others.`,
      tip: 'The two groups overlap here: that is a property of the data, not of your network. Try less noise in Data settings to see the groups separate again.',
    };

  if (fits)
    return {
      tone: 'stalled',
      text: `Your network has stopped improving on the training points (${tp(e.wrong)} on the wrong side), and its test loss has been rising.`,
      tip: FIT_TIP,
    };

  if (e.lr >= 0.1 && jumpy(e.history))
    return {
      tone: 'stalled',
      text: `Your network has stopped improving, and its training loss has been jumping up and down rather than settling (${tp(e.wrong)} on the wrong side).`,
      tip: 'With a large learning rate each adjustment can overshoot. A smaller learning rate takes smaller, steadier steps.',
    };

  if (e.lr <= 0.003 && e.loss > 0.3)
    return {
      tone: 'stalled',
      text: `Your network's loss has barely moved for a while (${tp(e.wrong)} on the wrong side).`,
      tip: 'The learning rate is very small, so every adjustment is tiny and the network can sit on a flat stretch for a long time. A larger learning rate takes bigger steps.',
    };

  if (e.inactive > 0 && e.inactive >= Math.ceil(neurons / 3))
    return {
      tone: 'stalled',
      text: `Your network has stopped improving (${tp(e.wrong)} on the wrong side). ${e.inactive} of its ReLU neurons output 0 for every training point, so they no longer help shape the boundary.`,
      tip: 'Start over gives the same network new random starting connections, so different neurons may stay active — or try tanh or sigmoid, which never switch off completely.',
    };

  if (e.wrong <= closeEnough(e.total))
    return {
      tone: 'close',
      text: `You're getting close! Your network separates most of the training points — just ${tp(e.wrong)} ${e.wrong === 1 ? 'is' : 'are'} proving tricky, and its predictions haven't changed much recently.`,
      tip: flat
        ? 'A hidden layer would let the boundary bend around those last points.'
        : 'A few more neurons could give the boundary just enough extra flexibility — or a smaller learning rate lets it settle more precisely.',
    };

  if (flat)
    return {
      tone: 'struggling',
      text: `Your network is finding the ${SHAPE[e.dataset]} challenging: ${tp(e.wrong)} are still on the wrong side, and it has stopped improving. With no hidden layer it can only draw a straight line, and this pattern needs a boundary that bends.`,
      tip: 'Try Add a layer: hidden neurons let the network combine several simple boundaries into a curved one.',
    };

  if (neurons <= 4 || e.hidden.every((l) => l.units <= 3))
    return {
      tone: 'struggling',
      text: `Your network is finding this pattern a little challenging: ${tp(e.wrong)} are still on the wrong side, and its predictions have stopped changing.`,
      tip: `You could add a few more neurons. Each neuron adds another simple piece the network can bend its boundary with — the ${SHAPE[e.dataset]} needs several.`,
    };

  return {
    tone: 'stalled',
    text: `Looks like your network has reached a standstill: ${tp(e.wrong)} are still on the wrong side, and its predictions haven't changed much recently.`,
    tip:
      e.dataset === 'spiral'
        ? 'The spiral asks a lot of a network. Another layer lets it build on the shapes the first layer makes — or Start over to try the same network from different random starting connections.'
        : 'Perhaps a different structure would help: another layer lets the network build on the shapes the first layer makes. Or Start over — the same network from different starting connections can end up somewhere better.',
  };
}

/* ------------------------------------------------------------------ comparing two trained models */

export interface Attempt {
  hidden: LayerSpec[];
  lr: number;
  /** Indices of training points on the wrong side. */
  wrong: number[];
  /** Indices of test points on the wrong side. */
  testWrong: number[];
}

export interface Comparison {
  /** Training points previously wrong, now right. */
  fixed: number[];
  /** Training points previously right, now wrong. */
  broke: number[];
  verdict: 'better' | 'similar' | 'worse';
  /** What differs between the two models, in words. */
  change: string;
  feedback: Feedback;
}

const actWord = (h: LayerSpec[]) => {
  const acts = [...new Set(h.map((l) => ACTS[l.act].name))];
  return acts.length === 0 ? '' : acts.length === 1 ? acts[0] : 'mixed activations';
};

export function describeNet(hidden: LayerSpec[] | number[]): string {
  const h = hidden.map((l) => (typeof l === 'number' ? { units: l, act: 'sigmoid' as const } : l));
  if (h.length === 0) return 'no hidden layer';
  const u = h.map((l) => l.units);
  if (u.every((v) => v === u[0]))
    return `${h.length === 1 ? 'one layer' : `${h.length} layers`} of ${u[0]} ${u[0] === 1 ? 'neuron' : 'neurons'}`;
  return `${h.length} layers (${u.join(', ')} neurons)`;
}

/** The whole configuration in a few words: structure, activation, learning rate. */
export function describeModel(hidden: LayerSpec[], lr: number): string {
  const a = actWord(hidden);
  return `${describeNet(hidden)}${a ? `, ${a}` : ''}, learning rate ${lr}`;
}

/** What changed between the previous model and this one, on the same points. */
export function compare(prev: Attempt, cur: Attempt, dataset: DatasetId, total: number): Comparison {
  const p = new Set(prev.wrong);
  const c = new Set(cur.wrong);
  const fixed = prev.wrong.filter((i) => !c.has(i));
  const broke = cur.wrong.filter((i) => !p.has(i));
  const margin = Math.max(2, Math.round(total * 0.03));
  const d = prev.wrong.length + prev.testWrong.length - (cur.wrong.length + cur.testWrong.length);
  const verdict = d >= margin ? 'better' : d <= -margin ? 'worse' : 'similar';

  const structure =
    prev.hidden.length !== cur.hidden.length || prev.hidden.some((l, i) => l.units !== cur.hidden[i].units);
  const actsOf = (h: LayerSpec[]) => [...new Set(h.map((l) => l.act))].join(',');
  const acts = structure
    ? prev.hidden.length > 0 && cur.hidden.length > 0 && actsOf(prev.hidden) !== actsOf(cur.hidden)
    : prev.hidden.some((l, i) => l.act !== cur.hidden[i].act);
  const rate = prev.lr !== cur.lr;
  const parts: string[] = [];
  if (structure) parts.push(`${describeNet(prev.hidden)} → ${describeNet(cur.hidden)}`);
  if (acts) parts.push(`${actWord(prev.hidden)} → ${actWord(cur.hidden)}`);
  if (rate) parts.push(`learning rate ${prev.lr} → ${cur.lr}`);
  const change = parts.length ? parts.join('; ') : 'same settings, new random starting connections';

  const bigger =
    structure && (cur.hidden.length > prev.hidden.length || neuronsOf(cur.hidden) > neuronsOf(prev.hidden));
  const what =
    parts.length > 1
      ? 'Changing several settings at once'
      : structure
        ? cur.hidden.length !== prev.hidden.length
          ? cur.hidden.length > prev.hidden.length
            ? 'Adding a layer'
            : 'Removing a layer'
          : bigger
            ? 'Adding neurons'
            : 'The smaller network'
        : acts
          ? `Switching to ${actWord(cur.hidden)}`
          : rate
            ? `A ${cur.lr > prev.lr ? 'larger' : 'smaller'} learning rate`
            : 'Starting over';
  const both = (w: number, t: number) => `${pts(w)} wrong in training, ${t} in testing`;

  let feedback: Feedback;
  if (verdict === 'better')
    feedback = {
      tone: 'learned',
      text: `Look at how the boundary has changed! ${what} ${bigger ? 'gave your network more flexibility' : 'helped'}: ${pts(fixed.length)} that were on the wrong side before are now correct${cur.wrong.length === 0 && cur.testWrong.length === 0 ? ', and every point is classified correctly' : ''}.`,
      tip: bigger ? `It can now follow the ${SHAPE[dataset]} more closely.` : undefined,
    };
  else if (verdict === 'similar')
    feedback = {
      tone: 'info',
      text: `Interesting! ${what} didn't make much difference this time (before: ${both(prev.wrong.length, prev.testWrong.length)}; now: ${both(cur.wrong.length, cur.testWrong.length)}).`,
      tip:
        prev.wrong.length + prev.testWrong.length === 0 && cur.wrong.length + cur.testWrong.length === 0
          ? 'Both models classify every point correctly. Their boundaries can still differ away from the data: test them with points of your own.'
          : prev.wrong.length === 0 && cur.wrong.length === 0
            ? 'Both models put every training point on the correct side; they differ only on the test points. Their boundaries can differ away from the data: compare where they curve.'
            : bigger
              ? 'A larger network doesn’t always give a better result — the earlier one may already have had enough flexibility, or both got stuck in a similar place.'
              : 'Both models ended up in a similar place. Let’s look at where their boundaries differ.',
    };
  else
    feedback = {
      tone: 'info',
      text: `This model ended with more points on the wrong side (before: ${both(prev.wrong.length, prev.testWrong.length)}; now: ${both(cur.wrong.length, cur.testWrong.length)}).`,
      tip: bigger
        ? 'Bigger isn’t always better: a larger network also has more to adjust, and can get stuck. Starting over gives it different random starting connections.'
        : structure
          ? 'The smaller network has less flexibility to follow this pattern.'
          : 'The previous settings suited these points better this time.',
    };
  return { fixed, broke, verdict, change, feedback };
}
