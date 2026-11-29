/**
 * Experiment 03's "what changed?" notes (ADR-111). Each compares the engine's results before and after one change
 * and says, in words, what moved or changed side. Nothing here computes the network: the inputs are engine rows.
 */
import { fixed, precisionFor } from '../../format';

/** Below this, two engine values are the same (rounding in the computer's arithmetic). */
const SAME = 1e-6;

/** A number with as few decimals as show it exactly (up to 6): 0, 0.3, −1.25. */
export const short = (x: number): string =>
  Number.isInteger(x)
    ? fixed(x, 0)
    : fixed(x, precisionFor([x], 1, 6).d)
        .replace(/(\.\d*?)0+$/, '$1')
        .replace(/\.$/, '');
/** A point with as few decimals as show it exactly: (0, −1), (0.3, 1.25). */
export const pt = (v: number[]) => `(${v.map(short).join(', ')})`;
/**
 * A position at two decimals: (0.88, 1.08). Positions are for reading off a graph, not operands of a written sum, so
 * they do not need the extra digits a value such as 0.866 would bring.
 */
export const pt2 = (v: number[]) => `(${v.map((q) => fixed(q, 2)).join(', ')})`;

/** A distance at two decimals. */
const dist = (a: number) => fixed(Math.abs(a), 2);

interface XY {
  x: number;
  y: number;
}

/** Which way a set of moves along one axis went: "to the right", "to the left" or "left or right". */
function side(ds: number[], pos: string, neg: string, both: string): string {
  const moving = ds.filter((d) => Math.abs(d) > SAME);
  if (moving.every((d) => d > 0)) return pos;
  if (moving.every((d) => d < 0)) return neg;
  return both;
}

/**
 * Part 1: how the points moved between two engine runs of the layer, and where the highlighted point went.
 * A shift (every point moved alike), a sideways-only or up-or-down-only change, or a change of shape.
 */
export function moveNote(before: XY[], after: XY[], selected: number): string {
  const dx = after.map((p, i) => p.x - before[i].x);
  const dy = after.map((p, i) => p.y - before[i].y);
  const moved = dx.map((d, i) => Math.abs(d) > SAME || Math.abs(dy[i]) > SAME);
  if (!moved.some(Boolean)) return 'No point moved.';
  const same = (ds: number[]) => ds.every((d) => Math.abs(d - ds[0]) <= SAME);
  const flatX = dx.every((d) => Math.abs(d) <= SAME);
  const flatY = dy.every((d) => Math.abs(d) <= SAME);
  const range = (ds: number[]) => {
    const a = ds.map(Math.abs);
    return `between ${dist(Math.min(...a))} and ${dist(Math.max(...a))}`;
  };
  let what: string;
  if (same(dx) && same(dy)) {
    const parts = [
      flatX ? '' : `${dist(dx[0])} ${dx[0] > 0 ? 'to the right' : 'to the left'}`,
      flatY ? '' : `${dist(dy[0])} ${dy[0] > 0 ? 'up' : 'down'}`,
    ].filter(Boolean);
    what = `Every point moved by the same amount, ${parts.join(' and ')}: the whole picture shifted without changing shape.`;
  } else if (flatY) {
    what = `Every point moved only sideways (${side(dx, 'to the right', 'to the left', 'left or right')}), each by its own amount (${range(dx)}), so the arrangement was stretched, squeezed or slanted sideways.`;
  } else if (flatX) {
    what = `Every point moved only up or down (${side(dy, 'up', 'down', 'up or down')}), each by its own amount (${range(dy)}), so the arrangement was stretched, squeezed or slanted vertically.`;
  } else {
    what =
      'Points moved both sideways and up or down, each by its own amount, so the arrangement was turned, stretched, slanted or flipped.';
  }
  const b = before[selected];
  const a = after[selected];
  const sel = moved[selected]
    ? ` The highlighted point moved from ${pt2([b.x, b.y])} to ${pt2([a.x, a.y])}.`
    : ` The highlighted point stayed at ${pt2([a.x, a.y])}.`;
  return what + sel;
}

/** Part 2: the highlighted point's path through both layers, and how its end point changed with the last choice. */
export function followNote(path: XY[], before: XY[] | null): string {
  const [o, l1, l2] = path;
  const route = `The highlighted point goes ${pt2([o.x, o.y])} → Layer 1 → ${pt2([l1.x, l1.y])} → Layer 2 → ${pt2([l2.x, l2.y])}.`;
  if (!before) return route;
  const e = before[2];
  if (Math.abs(e.x - l2.x) <= SAME && Math.abs(e.y - l2.y) <= SAME)
    return `${route} Its final position did not change.`;
  return `${route} It now ends at ${pt2([l2.x, l2.y])} instead of ${pt2([e.x, e.y])}.`;
}

interface Judged {
  x: number[];
  output: number;
  target: number;
}

/** Part 3: which points changed side of the line, and the score before and after. */
export function flipNote(before: Judged[], after: Judged[]): string {
  const right = (rows: Judged[]) => rows.filter((r) => r.output === r.target).length;
  const flips = after.filter((r, i) => r.output !== before[i].output);
  const was = right(before);
  const now = right(after);
  if (!flips.length)
    return `No point changed side: the line moved, but all four points are on the same sides as before (still ${now} of 4 correct).`;
  const each = flips.map(
    (r) =>
      `${pt(r.x)} is now on the output-${r.output} side (XOR expects ${r.target} ${r.output === r.target ? '✓' : '✕'})`,
  );
  return `${each.join('; ')}. Score: ${was} → ${now} of 4.`;
}

interface HiddenRow extends Judged {
  hidden: number[];
}

const CAUSE: Record<string, string> = {
  b0: 'Hidden bias 1 changed',
  b1: 'Hidden bias 2 changed',
  act: 'The activation changed',
};

/**
 * Part 4: which examples moved in hidden space (from where to where), which outputs changed, and the score. Under
 * ReLU a bias change can move nothing, because values below 0 stay at 0; the note says so.
 */
export function xorChangeNote(
  before: HiddenRow[],
  after: HiddenRow[],
  cause: string,
  activation: 'linear' | 'relu',
): string {
  const lead = CAUSE[cause] ?? 'The setting changed';
  const moved = after.filter((r, i) => r.hidden.some((h, j) => Math.abs(h - before[i].hidden[j]) > SAME));
  const right = (rows: HiddenRow[]) => rows.filter((r) => r.output === r.target).length;
  const flips = after.filter((r, i) => r.output !== before[i].output);
  const parts: string[] = [];
  if (moved.length)
    parts.push(
      `In hidden space, ${moved
        .map((r) => `${pt(r.x)} moved from ${pt(before[after.indexOf(r)].hidden)} to ${pt(r.hidden)}`)
        .join('; ')}.`,
    );
  else
    parts.push(
      activation === 'relu'
        ? 'No point moved in hidden space: under ReLU, this neuron’s values below 0 all stay at 0.'
        : 'No point moved in hidden space.',
    );
  if (flips.length)
    parts.push(
      `${flips
        .map(
          (r) =>
            `${pt(r.x)} now gets output ${r.output} (XOR expects ${r.target} ${r.output === r.target ? '✓' : '✕'})`,
        )
        .join('; ')}.`,
    );
  else parts.push('No output changed.');
  const was = right(before);
  const now = right(after);
  parts.push(was === now ? `Still ${now} of 4 correct.` : `Score: ${was} → ${now} of 4.`);
  return `${lead}. ${parts.join(' ')}`;
}
