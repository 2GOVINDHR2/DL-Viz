/**
 * Stage 6 of Level 1 Experiment 03 (ADR-113): an inventory of every learner-visible phrase in Levels 1–4 that talks
 * about the software ("engine", "probe", "recorded run", "steps recorded"), with a proposed plain-language
 * replacement for each. It only reads the source; it changes nothing.
 *
 * Usage: npx tsx scripts/engine-phrase-inventory.ts   → writes reports/ENGINE-PHRASE-INVENTORY.md
 */
import { readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';

const ROOT = join(import.meta.dirname, '..');
const PHRASE =
  /\bengine\b|\bengine’s\b|recorded (training )?run|record of the run|steps recorded|\bprobe\b|\btape\b/i;

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((f) => {
    const p = join(dir, f);
    if (statSync(p).isDirectory()) return f === 'engine' || f === 'design' ? [] : files(p);
    return /\.(tsx|ts)$/.test(f) ? [p] : [];
  });
}

/** Where a file belongs: its level and experiment, or "Shared" for components used across levels. */
function place(path: string): { level: string; where: string } {
  const r = relative(ROOT, path);
  const lvl = r.match(/level(\d)/)?.[1];
  const exp = r.match(/Experiment(\d\d)|exp(\d\d)/);
  const id = exp ? `Exp${exp[1] ?? exp[2]}` : r.includes('experiments/level') ? 'experiment data' : 'page';
  if (r.startsWith('src/experiments/'))
    return { level: `Level ${lvl}`, where: 'experiment data (hints, checks)' };
  if (lvl) return { level: `Level ${lvl}`, where: id };
  return { level: 'Shared', where: r.replace('src/learn/', '') };
}

/** The text a learner can read on this line: string literals and JSX text, not code. */
function visibleText(line: string): string[] {
  const t = line.trim();
  if (!t || t.startsWith('//') || t.startsWith('*') || t.startsWith('/*') || t.startsWith('import '))
    return [];
  const out: string[] = [];
  for (const m of t.matchAll(/(['"`])((?:\\.|(?!\1).)*)\1/g)) if (/[a-z] [a-z]/i.test(m[2])) out.push(m[2]);
  // JSX text: a line of words, not code (and not a line already read as a string literal).
  if (!out.length && !/[=;{}():,'"`]|=>|^</.test(t) && /[a-z] [a-z]/i.test(t)) out.push(t);
  return out.filter((s) => PHRASE.test(s) && !/^[\w./-]+$/.test(s));
}

interface Rule {
  test: RegExp;
  propose: (s: string) => string;
  kind: string;
}
/** First match wins. "Keep" where the computation itself is what the experiment teaches. */
const RULES: Rule[] = [
  {
    test: /DL-VizLab’s own neural-network code|DL-VizLab engine and read back|both versions were calculated by the engine/i,
    kind: 'keep (provenance)',
    propose: () =>
      'Keep: this is the provenance itself, shown on demand (“How this was computed”, “How it was found”).',
  },
  {
    test: /engine’s tape|as the engine ran them|engine operation|automatic differentiation/i,
    kind: 'keep (topic)',
    propose: () =>
      'Keep: here the computation itself is the topic (operations, the tape, automatic differentiation). Optionally add one sentence saying what “the engine” is.',
  },
  {
    test: /^Live engine calculation$|^Computed by the engine( \(probe\))?$/,
    kind: 'badge',
    propose: () => 'Badge `learner="Calculated from your settings"` (provenance in “How this was computed”).',
  },
  {
    test: /^Computed by the engine ·|^Convolution computed by the engine ·|^Demonstration computed by the engine ·/,
    kind: 'badge',
    propose: (s) => `Badge \`learner="Calculated from your settings · ${s.split(' · ')[1]}"\`.`,
  },
  {
    test: /^(Losses )?[Cc]omputed by the engine’s .* operations?$|^Pooled by the engine$|^f evaluated by the engine/,
    kind: 'badge',
    propose: (s) =>
      `Badge \`learner="${s.startsWith('Losses') ? 'Losses calculated from your settings' : s.startsWith('Pooled') ? 'Pooled from your settings' : s.startsWith('f evaluated') ? 'f calculated at each point · the estimate divided here' : 'Calculated from your settings'}"\`, operation named in “How this was computed”.`,
  },
  {
    test: /Recorded training run|Read from a recorded( training)? run|Every value read from the recorded run|A real recorded run|Order read from the recorded run/,
    kind: 'badge / header',
    propose: () =>
      'Badge `learner="From a real training run"` (“How this was computed”: the run was recorded step by step and is replayed here).',
  },
  {
    test: /Trained by the engine · no record kept/,
    kind: 'badge',
    propose: () => 'Badge `learner="From a real training run · summary only"`.',
  },
  {
    test: /recorded by the engine|Counted by the engine/,
    kind: 'badge',
    propose: (s) =>
      `Badge \`learner="${s.replace(/,? recorded by the engine/, '').replace('Counted by the engine', 'Counted from the network')}"\`.`,
  },
  {
    test: /could not run this setting/i,
    kind: 'error title',
    propose: () => '“This setting cannot be calculated.”',
  },
  {
    test: /the engine’s value|engine’s values/i,
    kind: 'prose',
    propose: () => '“the calculated value(s)”.',
  },
  {
    test: /computed by the engine|calculated by the engine|by the engine/i,
    kind: 'prose',
    propose: () =>
      'Drop “by the engine” (say what the value is); provenance goes in “How this was computed”.',
  },
  {
    test: /The engine (ran|runs|moves|computes|recorded|trains|stores)/i,
    kind: 'prose',
    propose: () =>
      'Rephrase with the network or the result as the subject (“Both versions put …”, “The layer moves …”).',
  },
  {
    test: /\bthe engine\b|\bengine’s\b|\ban engine\b/i,
    kind: 'prose',
    propose: () =>
      'Rephrase around the network or the result (“the network calculated …”, “each multiplication and addition, with your values”); provenance in “How this was computed”.',
  },
  {
    test: /steps recorded/i,
    kind: 'badge detail',
    propose: () => 'Move into “How this was computed”.',
  },
  {
    test: /recorded run|record of the run/i,
    kind: 'prose',
    propose: () => '“the training run” (the recording is provenance: “How this was computed”).',
  },
  {
    test: /probe/i,
    kind: 'prose',
    propose: () => 'Remove “probe” (developer word); say what was calculated.',
  },
  {
    test: /./,
    kind: 'review',
    propose: () => 'Review: say what the number is; keep provenance one click away.',
  },
];

const rows: {
  level: string;
  where: string;
  file: string;
  line: number;
  text: string;
  kind: string;
  proposal: string;
}[] = [];
const sources = [
  ...files(join(ROOT, 'src/learn')),
  ...[1, 2, 3, 4].map((n) => join(ROOT, `src/experiments/level${n}.ts`)),
];
for (const f of sources) {
  const lines = readFileSync(f, 'utf8').split('\n');
  lines.forEach((l, i) => {
    for (const text of visibleText(l)) {
      const rule = RULES.find((r) => r.test.test(text))!;
      rows.push({
        ...place(f),
        file: relative(ROOT, f),
        line: i + 1,
        text: text.length > 140 ? `${text.slice(0, 137)}…` : text,
        kind: rule.kind,
        proposal: rule.propose(text),
      });
    }
  });
}

const order = ['Level 1', 'Level 2', 'Level 3', 'Level 4', 'Shared'];
rows.sort(
  (a, b) =>
    order.indexOf(a.level) - order.indexOf(b.level) || a.file.localeCompare(b.file) || a.line - b.line,
);
const count = (lvl: string, kind?: string) =>
  rows.filter((r) => r.level === lvl && (kind === undefined || r.kind === kind)).length;
const kinds = [...new Set(rows.map((r) => r.kind))];
const esc = (s: string) => s.replace(/\|/g, '\\|');

let md = `# Engine phrases in Levels 1–4: inventory and proposed replacements

Generated by \`scripts/engine-phrase-inventory.ts\` (ADR-113, Stage 6 of the Experiment 03 revamp). **Nothing listed here has been changed** except Level 1 Experiment 03 (done in Stage 6). Each level is to be changed in its own commit, only after approval.

**The principle** (Stage 1 audit, L1–L6): the learner always sees *what the numbers are*; *how they were computed* (by DL-VizLab’s own engine, from a recorded run) stays available one click away in “How this was computed”. The provenance is a core value of the project and is never removed.

**The mechanism already exists:** \`EngineBadge\` takes an opt-in \`learner\` label and an optional \`how\` sentence; without them it renders exactly as before (tested). Level 1 Experiment 03 uses it.

## Summary

| Level | Phrases | ${kinds.join(' | ')} |
|---|---|${kinds.map(() => '---|').join('')}
${order.map((l) => `| ${l} | ${count(l)} | ${kinds.map((k) => count(l, k)).join(' | ')} |`).join('\n')}
| **Total** | **${rows.length}** | ${kinds.map((k) => rows.filter((r) => r.kind === k).length).join(' | ')} |

How to read the columns:
- **badge / badge detail / badge / header:** the provenance label on a graph or run (\`EngineBadge\`, trace explorer header). The proposal is a learner label plus “How this was computed”.
- **error title:** the message when a setting cannot be calculated.
- **prose:** a sentence in the page. The proposal rephrases it around the result.
- **keep (topic):** the experiment is *about* the computation (operations, the tape, automatic differentiation), so the word stays; at most, one sentence says what the engine is.
- **review:** no rule matched; a person decides.

## Proposed order of the roll-out
1. **Shared components first, opt-in only:** the trace explorer header and its wording (\`src/learn/trace\`), behind a prop, so each level switches when it is approved.
2. **Level 1** (Experiments 01, 02, 04, the landing page and the assessment).
3. **Level 2**, then **Level 3**, then **Level 4**: one commit each, with the vocabulary tests of that level adjusted to accept the learner labels, and the capability inventory updated (renamed disclosures recorded with the ADR).

`;
for (const lvl of order) {
  const these = rows.filter((r) => r.level === lvl);
  if (!these.length) continue;
  md += `\n## ${lvl} (${these.length})\n\n| Where | File:line | Text now | Kind | Proposed |\n|---|---|---|---|---|\n`;
  for (const r of these)
    md += `| ${esc(r.where)} | \`${r.file}:${r.line}\` | ${esc(r.text)} | ${r.kind} | ${esc(r.proposal)} |\n`;
}
writeFileSync(join(ROOT, 'reports/ENGINE-PHRASE-INVENTORY.md'), md);
console.log(`${rows.length} phrases →`, 'reports/ENGINE-PHRASE-INVENTORY.md');
for (const l of order) console.log(l, count(l));
