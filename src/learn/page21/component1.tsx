/**
 * Page 2.1, Component 1 · Introducing the problem (Passages 1–4). Emails, their characteristics, and why several
 * characteristics matter together. No neural-network terms before Passage 4.
 */
import { useState } from 'react';
import { byId, FEATURES, MAIN, ONE_SIGN, SEVERAL_SIGNS, type Email, type Label } from './data';
import { EmailView, FeatureTile, LabelText, useReducedMotion, type EmailPart } from './viz';

/** What each part of the main email shows, in one or two sentences. */
const PART_NOTE: Record<EmailPart, string> = {
  sender:
    'The address is paypa1-support.net: a “1” where an “l” should be, and not the company’s real domain.',
  subject: 'A deadline and a threat (“will be closed in 24 hours”) push you to act before you think.',
  body: 'It asks you to confirm your details urgently. Real companies rarely ask for this by email.',
  link: 'The link shows paypal.com, but it really leads to paypa1-support.net.',
  layout: 'The layout itself looks normal: a plain message, nothing broken or out of place.',
};

/** Passage 1: an inbox, the highlighted email opened, the learner's judgement, then the actual label. */
export function P01() {
  const [open, setOpen] = useState(false);
  const [part, setPart] = useState<EmailPart | null>(null);
  const [guess, setGuess] = useState<Label | null>(null);
  const reduced = useReducedMotion();
  const inbox: Email[] = [MAIN, byId('meeting'), byId('newsletter'), byId('colleague')];
  return (
    <div className="p21-body">
      <p className="p21-lede">
        Every day, inboxes receive emails that try to trick people. Look at this inbox. One email is
        highlighted: open it and decide whether you trust it.
      </p>
      {!open ? (
        <ul className="p21-inbox" aria-label="Inbox">
          {inbox.map((e) => (
            <li key={e.id} className={e.id === MAIN.id ? 'p21-inbox-hl' : ''}>
              <span className="p21-inbox-from">{e.from}</span>
              <span className="p21-inbox-subject">{e.subject}</span>
              {e.id === MAIN.id && (
                <button
                  type="button"
                  className="lv-btn lv-btn-primary"
                  onClick={() => setOpen(true)}
                  data-control="p1-open"
                >
                  Open this email
                </button>
              )}
            </li>
          ))}
        </ul>
      ) : (
        <div className={`p21-two${reduced ? '' : ' p21-fade-in'}`}>
          <div>
            <EmailView email={MAIN} onPart={setPart} active={part} />
            <p className="p21-hint">Click or tap any part of the email to inspect it.</p>
          </div>
          <div className="p21-side">
            <p className="p21-note" aria-live="polite" data-value="p1-note">
              {part ? PART_NOTE[part] : 'Choose a part of the email to see what it tells you.'}
            </p>
            <fieldset className="p21-choice">
              <legend>Is this email legitimate or suspicious?</legend>
              {(['legitimate', 'suspicious'] as const).map((l) => (
                <button
                  key={l}
                  type="button"
                  className="lv-btn"
                  aria-pressed={guess === l}
                  onClick={() => setGuess(l)}
                  data-control={`p1-guess:${l}`}
                >
                  <LabelText label={l} />
                </button>
              ))}
            </fieldset>
            {guess && (
              <div className="p21-reveal" aria-live="polite" data-value="p1-reveal">
                <p>
                  Your answer: <LabelText label={guess} />. Actual classification:{' '}
                  <LabelText label={MAIN.actual} />.{' '}
                  {guess === MAIN.actual ? 'You spotted it.' : 'This one is easy to miss.'}
                </p>
                <p>{MAIN.why}</p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

/** Passage 2: the four characteristics on the same email; the learner selects those the email shows. */
export function P02() {
  const [chosen, setChosen] = useState<Set<number>>(new Set());
  const [focus, setFocus] = useState<number | null>(null);
  const [done, setDone] = useState(false);
  const partOf: EmailPart[] = ['link', 'body', 'sender', 'layout'];
  const marks = Object.fromEntries(FEATURES.map((f, i) => [partOf[i], f.glyph])) as Partial<
    Record<EmailPart, string>
  >;
  const toggle = (i: number) => {
    setFocus(i);
    if (done) return;
    setChosen((c) => {
      const n = new Set(c);
      if (n.has(i)) n.delete(i);
      else n.add(i);
      return n;
    });
  };
  return (
    <div className="p21-body">
      <p className="p21-lede">
        People judge an email by a few characteristics. Here are four. Each letter marks where to look in the
        email.
      </p>
      <div className="p21-two">
        <EmailView
          email={MAIN}
          marks={marks}
          onPart={(p) => setFocus(partOf.indexOf(p))}
          active={focus !== null ? partOf[focus] : null}
        />
        <div className="p21-side">
          <fieldset className="p21-choice p21-choice-col">
            <legend>Which characteristics does this email show? Select all that apply.</legend>
            {FEATURES.map((f, i) => (
              <FeatureTile
                key={f.id}
                i={i}
                onClick={() => toggle(i)}
                state={done ? (MAIN.x[i] === 1 ? 'on' : 'off') : chosen.has(i) ? 'selected' : undefined}
              />
            ))}
          </fieldset>
          <p className="p21-note" aria-live="polite" data-value="p2-note">
            {focus !== null ? (
              <>
                <strong>{FEATURES[focus].name}.</strong> Present when {FEATURES[focus].present}.
              </>
            ) : (
              'Select a characteristic to see what it means.'
            )}
          </p>
          {!done ? (
            <button
              type="button"
              className="lv-btn lv-btn-primary"
              onClick={() => setDone(true)}
              data-control="p2-check"
            >
              Check my selection
            </button>
          ) : (
            <ul className="p21-feedback" data-value="p2-feedback">
              {FEATURES.map((f, i) => {
                const present = MAIN.x[i] === 1;
                const right = chosen.has(i) === present;
                return (
                  <li key={f.id} data-correct={right}>
                    <span aria-hidden="true">{right ? '✓' : '✕'}</span> <strong>{f.name}:</strong>{' '}
                    {present ? 'present' : 'not present'}.{' '}
                    {present
                      ? PART_NOTE[partOf[i]]
                      : 'The layout looks the way such an email normally looks.'}
                  </li>
                );
              })}
            </ul>
          )}
          {done && (
            <p className="p21-takeaway">
              This email shows three of the four. A suspicious email does not need all four: one that looks
              perfectly normal can still be dangerous.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

/** Passage 3: two emails, one sign versus several; the learner picks the more suspicious one. */
export function P03() {
  const a = byId(ONE_SIGN);
  const b = byId(SEVERAL_SIGNS);
  const [pick, setPick] = useState<string | null>(null);
  const card = (e: Email, name: string) => (
    <div className={`p21-mini${pick ? ` p21-mini-${e.actual}` : ''}`} data-email-card={e.id}>
      <p className="p21-mini-name">{name}</p>
      <EmailView email={e} />
      {pick && (
        <div className="p21-mini-signs" data-value={`p3-signs-${e.id}`}>
          {FEATURES.map((f, i) => (
            <FeatureTile key={f.id} i={i} compact state={e.x[i] ? 'on' : 'off'} />
          ))}
          <p>
            Actual classification: <LabelText label={e.actual} />
          </p>
        </div>
      )}
      <button
        type="button"
        className="lv-btn"
        aria-pressed={pick === e.id}
        onClick={() => setPick(e.id)}
        data-control={`p3-pick:${e.id}`}
      >
        {name} is more suspicious
      </button>
    </div>
  );
  return (
    <div className="p21-body">
      <p className="p21-lede">Here are two emails. Which one is more suspicious?</p>
      <div className="p21-two">
        {card(a, 'Email A')}
        {card(b, 'Email B')}
      </div>
      {pick && (
        <div className="p21-reveal" aria-live="polite" data-value="p3-reveal">
          <p>
            {pick === b.id ? '✓ Right.' : '✕ Not this time.'} Email A shows one characteristic (an unknown
            sender) and is legitimate: {a.why} Email B shows three, and is suspicious: {b.why}
          </p>
          <p className="p21-takeaway">
            <strong>Takeaway.</strong> One characteristic on its own may not be enough. A decision often needs
            several characteristics considered together.
          </p>
        </div>
      )}
    </div>
  );
}

/** Passage 4: four characteristics converge on one computational unit: the artificial neuron. */
export function P04() {
  const [shown, setShown] = useState(false);
  const reduced = useReducedMotion();
  const ys = [40, 100, 160, 220];
  return (
    <div className="p21-body">
      <p className="p21-lede">
        To let a computer decide, we give it the four characteristics as information and let one unit combine
        them into a single result.
      </p>
      <svg
        viewBox="0 0 560 260"
        className="p21-converge"
        role="img"
        aria-label={
          shown
            ? 'Four characteristics lead into one artificial neuron, which produces one output.'
            : 'Four characteristics.'
        }
      >
        <defs>
          <marker
            id="p21-arrow-c"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="7"
            markerHeight="7"
            orient="auto"
          >
            <path d="M0 0 L10 5 L0 10 z" className="p21-arrowhead" />
          </marker>
        </defs>
        {FEATURES.map((f, i) => (
          <g key={f.id}>
            <rect x={10} y={ys[i] - 20} width={170} height={40} rx={8} className="p21-in-box" />
            <text x={32} y={ys[i] + 6} textAnchor="middle" className="p21-in-glyph">
              {f.glyph}
            </text>
            <text x={52} y={ys[i] + 5} className="p21-in-name">
              {f.name}
            </text>
            {shown && (
              <line
                x1={184}
                y1={ys[i]}
                x2={346}
                y2={130 + (i - 1.5) * 12}
                className={`p21-edge${reduced ? '' : ' p21-draw'}`}
                markerEnd="url(#p21-arrow-c)"
              />
            )}
          </g>
        ))}
        {shown && (
          <g className={reduced ? '' : 'p21-fade-in'}>
            <circle cx={385} cy={130} r={36} className="p21-neuron" />
            <text x={385} y={136} textAnchor="middle" className="p21-neuron-id">
              N
            </text>
            <text x={385} y={190} textAnchor="middle" className="p21-in-name">
              artificial neuron
            </text>
            <line x1={423} y1={130} x2={500} y2={130} className="p21-edge" markerEnd="url(#p21-arrow-c)" />
            <text x={505} y={135} className="p21-in-name">
              output
            </text>
          </g>
        )}
      </svg>
      {!shown ? (
        <button
          type="button"
          className="lv-btn lv-btn-primary"
          onClick={() => setShown(true)}
          data-control="p4-continue"
        >
          Continue
        </button>
      ) : (
        <p className="p21-takeaway" aria-live="polite" data-value="p4-neuron">
          This unit is an <strong>artificial neuron</strong>: it receives several pieces of information and
          produces one output. Next, we look at how it does that.
        </p>
      )}
    </div>
  );
}
