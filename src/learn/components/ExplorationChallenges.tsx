/**
 * Suggested open-ended challenges. A plain challenge is ticked once the learner has done the action it suggests.
 *
 * A guided challenge (one with `hints`, Level 1 Experiment 01) also offers three hints, revealed one at a time, and
 * moves through Not explored → In progress (its `startedOn` signal: the learner has started on the relevant control)
 * → Explored (its `doneOn` signal: the intended interaction itself happened). Once explored it asks a reflection
 * question; once attempted it can show an explanation built from the learner's current engine values.
 */
import { useState, type ReactNode } from 'react';
import type { Challenge } from '../../experiments/level1';
import { matches, useSignals } from '../signals';

type Progress = 'started' | 'done';

export function ExplorationChallenges({
  challenges,
  explain,
}: {
  challenges: Challenge[];
  explain?: (challengeId: string) => ReactNode;
}) {
  const [progress, setProgress] = useState<Record<string, Progress>>({});
  useSignals((name) => {
    const next: Record<string, Progress> = {};
    for (const c of challenges) {
      if (progress[c.id] === 'done') continue;
      if (c.doneOn && matches(c.doneOn, name)) next[c.id] = 'done';
      else if (c.hints && !progress[c.id] && c.startedOn && matches(c.startedOn, name))
        next[c.id] = 'started';
    }
    if (Object.keys(next).length) setProgress((p) => ({ ...p, ...next }));
  });
  return (
    <ul className="lv-challenges">
      {challenges.map((c) =>
        c.hints ? (
          <GuidedChallenge key={c.id} c={c} progress={progress[c.id]} explain={explain} />
        ) : (
          <li key={c.id} className="lv-challenge" data-done={progress[c.id] === 'done' ? 'true' : 'false'}>
            <h3>{c.title}</h3>
            <p>{c.prompt}</p>
            <p className="lv-small lv-muted">
              <strong>Notice:</strong> {c.notice}
            </p>
            <p className="lv-challenge-state">{progress[c.id] === 'done' ? 'Tried' : 'Not tried yet'}</p>
          </li>
        ),
      )}
    </ul>
  );
}

const STATE_WORDS = { none: 'Not explored', started: 'In progress', done: 'Explored' } as const;
const HINT_NAMES = ['Direction', 'Concept', 'Reasoning'];

function GuidedChallenge({
  c,
  progress,
  explain,
}: {
  c: Challenge;
  progress?: Progress;
  explain?: (challengeId: string) => ReactNode;
}) {
  const [shown, setShown] = useState(0);
  const [explained, setExplained] = useState(false);
  const hints = c.hints!;
  const state = progress ?? 'none';
  return (
    <li
      className="lv-challenge lv-challenge-guided"
      data-challenge={c.id}
      data-done={state === 'done' ? 'true' : 'false'}
      data-progress={state}
    >
      <h3>{c.title}</h3>
      <p>{c.prompt}</p>
      <p className="lv-challenge-state" aria-live="polite">
        {STATE_WORDS[state]}
      </p>
      {shown > 0 && (
        <ol className="lv-hints" aria-label="Hints">
          {hints.slice(0, shown).map((h, i) => (
            <li key={i} data-hint={i + 1}>
              <strong>
                Hint {i + 1} · {HINT_NAMES[i]}:
              </strong>{' '}
              {h}
            </li>
          ))}
        </ol>
      )}
      {shown < hints.length && (
        <button
          type="button"
          className="lv-btn lv-btn-small"
          onClick={() => setShown((n) => n + 1)}
          data-control={`hint:${c.id}`}
        >
          {shown === 0 ? 'Show a hint' : 'Show the next hint'} ({shown + 1} of {hints.length})
        </button>
      )}
      {state === 'done' && c.reflection && (
        <p className="lv-reflection" data-reflection={c.id}>
          <strong>Think about it:</strong> {c.reflection}
        </p>
      )}
      {state !== 'none' && (
        <div className="lv-challenge-explain">
          <button
            type="button"
            className="lv-btn lv-btn-small"
            aria-expanded={explained}
            onClick={() => setExplained((e) => !e)}
            data-control={`explain:${c.id}`}
          >
            {explained ? 'Hide explanation' : 'Show explanation'}
          </button>
          {explained && (
            <div className="lv-challenge-explain-body" data-explanation={c.id}>
              <p>
                <strong>What this shows:</strong> {c.notice}
              </p>
              {explain?.(c.id)}
            </div>
          )}
        </div>
      )}
    </li>
  );
}
