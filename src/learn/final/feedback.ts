/**
 * What the page says when training stops, or when two attempts are compared (ADR-137).
 *
 * Every message is read from evidence about the actual network: how training ended (the stopping rule's reason),
 * how many points are on the wrong side, how the loss moved, whether the wrong points sit among points of the other
 * group (overlapping examples no boundary can separate), and — when there is one — how the previous attempt on the
 * same points did. A diagnosis is only made when that evidence supports it; otherwise the message describes what
 * happened and offers one thing to try, with the reason it might help.
 */
import type { DatasetId, Outcome } from './net';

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
  hidden: number[];
  outcome: Outcome;
  /** Points on the wrong side, out of `total`. */
  wrong: number;
  total: number;
  /** How many of the wrong points sit among points of the other group (see `ambiguous`). */
  ambiguous: number;
  /** Whether this was a continued session (after an earlier one ended). */
  continued: boolean;
  /** Wrong points and loss at the start of this session. */
  startWrong: number;
  startLoss: number;
  loss: number;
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

/** Points that "close" counts as nearly there: a handful, or 5 % of the points. */
export const closeEnough = (total: number): number => Math.max(3, Math.round(total * 0.05));

/** The message after a training session ends. */
export function afterTraining(e: Evidence): Feedback {
  const flat = e.hidden.length === 0;
  const neurons = e.hidden.reduce((a, b) => a + b, 0);

  if (e.outcome === 'learned' || e.wrong === 0) {
    if (e.continued && e.startWrong === 0)
      return {
        tone: 'learned',
        text: 'Every point was already on the right side, and still is. With more training the coloured regions grow stronger: the network is becoming more certain, though the boundary itself barely moves.',
      };
    return {
      tone: 'learned',
      text: flat
        ? `Your network has learned to separate these groups — with a single straight boundary, which is all ${SHAPE[e.dataset]} need.`
        : `Your network has learned the ${SHAPE[e.dataset]}: every point is on the correct side of its boundary.`,
      tip: 'You can keep training it, test it on new points, or change the network and see whether a smaller or different one manages too.',
    };
  }

  if (e.outcome === 'limit') {
    return {
      tone: 'progress',
      text: `Your network is still making progress — ${e.wrong < e.startWrong ? `it went from ${pts(e.startWrong)} to ${pts(e.wrong)} on the wrong side this time` : 'its predictions are still getting better'} — but this training session has reached its length limit.`,
      tip: 'Press Continue training to give it another session: it carries on from exactly where it is now.',
    };
  }

  // Stopped improving.
  const mostlyAmbiguous = e.wrong > 0 && e.ambiguous >= Math.ceil(e.wrong * 0.6);
  if (mostlyAmbiguous && e.wrong <= closeEnough(e.total) * 2)
    return {
      tone: 'close',
      text: `Your network has separated almost everything. The ${pts(e.wrong)} still on the wrong side ${e.wrong === 1 ? 'sits' : 'sit'} right among points of the other group, so no boundary could put ${e.wrong === 1 ? 'it' : 'them all'} on the correct side without misplacing others.`,
      tip: 'That is a property of the data, not your network — a result like this is as good as it gets for these points.',
    };

  if (e.wrong <= closeEnough(e.total))
    return {
      tone: 'close',
      text: `You're getting close! Your network separates most of the points — just ${pts(e.wrong)} ${e.wrong === 1 ? 'is' : 'are'} proving tricky, and its predictions haven't changed much recently.`,
      tip: flat
        ? 'A hidden layer would let the boundary bend around those last points.'
        : 'A few more neurons could give the boundary just enough extra flexibility — or try Smaller adjustments under More training options, so it can settle more precisely.',
    };

  if (flat)
    return {
      tone: 'struggling',
      text: `Your network is finding the ${SHAPE[e.dataset]} challenging: ${pts(e.wrong)} are still on the wrong side, and it has stopped improving. With no hidden layer it can only draw a straight line, and this pattern needs a boundary that bends.`,
      tip: 'Try Add a layer: hidden neurons let the network combine several simple boundaries into a curved one.',
    };

  if (neurons <= 4 || e.hidden.every((u) => u <= 3))
    return {
      tone: 'struggling',
      text: `Your network is finding this pattern a little challenging: ${pts(e.wrong)} are still on the wrong side, and its predictions have stopped changing.`,
      tip: `You could add a few more neurons. Each neuron adds another simple piece the network can bend its boundary with — the ${SHAPE[e.dataset]} needs several.`,
    };

  return {
    tone: 'stalled',
    text: `Looks like your network has reached a standstill: ${pts(e.wrong)} are still on the wrong side, and its predictions haven't changed much recently.`,
    tip:
      e.dataset === 'spiral'
        ? 'The spiral asks a lot of a network. Another layer lets it build on the shapes the first layer makes — or Start over to try the same network from different random starting connections.'
        : 'Perhaps a different structure would help: another layer lets the network build on the shapes the first layer makes. Or Start over — the same network from different starting connections can end up somewhere better.',
  };
}

/* ------------------------------------------------------------------ comparing two attempts */

export interface Attempt {
  hidden: number[];
  /** Indices of points on the wrong side. */
  wrong: number[];
  trained: boolean;
}

export interface Comparison {
  /** Previously wrong, now right. */
  fixed: number[];
  /** Previously right, now wrong. */
  broke: number[];
  verdict: 'better' | 'similar' | 'worse';
  change: string;
  feedback: Feedback;
}

export function describeNet(hidden: number[]): string {
  if (hidden.length === 0) return 'no hidden layer';
  if (hidden.every((u) => u === hidden[0]))
    return `${hidden.length === 1 ? 'one layer' : `${hidden.length} layers`} of ${hidden[0]} ${hidden[0] === 1 ? 'neuron' : 'neurons'}`;
  return `${hidden.length} layers (${hidden.join(', ')} neurons)`;
}

/** What changed between the previous attempt and this one, on the same points. */
export function compare(prev: Attempt, cur: Attempt, dataset: DatasetId, total: number): Comparison {
  const p = new Set(prev.wrong);
  const c = new Set(cur.wrong);
  const fixed = prev.wrong.filter((i) => !c.has(i));
  const broke = cur.wrong.filter((i) => !p.has(i));
  const margin = Math.max(2, Math.round(total * 0.03));
  const d = prev.wrong.length - cur.wrong.length;
  const verdict = d >= margin ? 'better' : d <= -margin ? 'worse' : 'similar';
  const change = `${describeNet(prev.hidden)} → ${describeNet(cur.hidden)}`;
  const bigger =
    cur.hidden.length > prev.hidden.length ||
    cur.hidden.reduce((a, b) => a + b, 0) > prev.hidden.reduce((a, b) => a + b, 0);
  const what =
    cur.hidden.length !== prev.hidden.length
      ? cur.hidden.length > prev.hidden.length
        ? 'Adding a layer'
        : 'Removing a layer'
      : bigger
        ? 'Adding neurons'
        : 'The smaller network';
  let feedback: Feedback;
  if (verdict === 'better')
    feedback = {
      tone: 'learned',
      text: `Look at how the boundary has changed! ${what} ${bigger ? 'gave your network more flexibility' : 'still worked'}: ${pts(fixed.length)} that were on the wrong side before are now correct${cur.wrong.length === 0 ? ', and every point is classified correctly' : ''}.`,
      tip: bigger ? `It can now follow the ${SHAPE[dataset]} more closely.` : undefined,
    };
  else if (verdict === 'similar')
    feedback = {
      tone: 'info',
      text: `Interesting! ${what} didn't make much difference this time (${pts(prev.wrong.length)} wrong before, ${pts(cur.wrong.length)} now).`,
      tip: bigger
        ? 'A larger network doesn’t always give a better result — the earlier one may already have had enough flexibility, or both got stuck in a similar place.'
        : prev.wrong.length === 0 && cur.wrong.length === 0
          ? 'Both networks learned the pattern — so the smaller one was already enough.'
          : 'Both networks ended up in a similar place.',
    };
  else
    feedback = {
      tone: 'info',
      text: `This attempt ended with more points on the wrong side (${pts(prev.wrong.length)} before, ${pts(cur.wrong.length)} now).`,
      tip: bigger
        ? 'Bigger isn’t always better: a larger network also has more to adjust, and can get stuck. Starting over gives it different random starting connections.'
        : 'The smaller network has less flexibility to follow this pattern.',
    };
  return { fixed, broke, verdict, change, feedback };
}
