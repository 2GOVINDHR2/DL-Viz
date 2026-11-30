/**
 * Page 2.1 · From a Neuron to a Network (ADR-116): the email scenario, the single neuron and the 4–3–1 network.
 * Everything here is fixed, deterministic data; every number the page shows is computed from it by `compute.ts`.
 *
 * Encoding: each of the four characteristics is a warning sign. 1 means the sign is present in the email, 0 that it
 * is absent. For sender reputation, 1 means the sender is unknown or untrusted.
 */

export type Label = 'legitimate' | 'suspicious';

export interface Feature {
  id: 'links' | 'wording' | 'sender' | 'formatting';
  name: string;
  /** What 1 means for this characteristic. */
  present: string;
  /** What 0 means. */
  absent: string;
  /** A one-letter glyph used in diagrams, so meaning never rests on colour alone. */
  glyph: string;
}

export const FEATURES: readonly Feature[] = [
  {
    id: 'links',
    name: 'Suspicious links',
    present: 'the email contains a link whose real address does not match where it claims to go',
    absent: 'no link, or only links to the address they show',
    glyph: 'L',
  },
  {
    id: 'wording',
    name: 'Unusual wording',
    present: 'the tone or requests are unusual for this sender: pressure, urgency, odd requests',
    absent: 'the wording is what you would expect from this sender',
    glyph: 'W',
  },
  {
    id: 'sender',
    name: 'Sender reputation',
    present: 'the sender is unknown or untrusted',
    absent: 'the sender is known and trusted',
    glyph: 'S',
  },
  {
    id: 'formatting',
    name: 'Email formatting',
    present: 'the layout is unusual for this sender: broken templates, mismatched logos, odd styling',
    absent: 'the layout looks the way this sender’s emails normally look',
    glyph: 'F',
  },
];

export interface Email {
  id: string;
  from: string;
  address: string;
  subject: string;
  /** The message, paragraph by paragraph. */
  body: string[];
  /** A link shown in the message, if any: the text shown and where it really goes. */
  link?: { text: string; href: string };
  /** The four inputs, in the order of FEATURES. */
  x: [number, number, number, number];
  /** The predetermined ground truth. It never comes from a model. */
  actual: Label;
  /** Why the email has its actual label, in one or two sentences. */
  why: string;
}

/** The email inspected through the whole page. */
export const MAIN: Email = {
  id: 'main',
  from: 'Account Security Team',
  address: 'security@paypa1-support.net',
  subject: 'Urgent: your account will be closed in 24 hours',
  body: [
    'We detected unusual activity on your account. Confirm your details within 24 hours or your account will be permanently closed.',
    'Confirm your account now:',
  ],
  link: { text: 'https://www.paypal.com/confirm', href: 'http://paypa1-support.net/login' },
  x: [1, 1, 1, 0],
  actual: 'suspicious',
  why: 'It was sent by an unknown address that imitates a real company, pressures you with a deadline, and its link leads somewhere other than the address it shows. The layout itself looks normal, as many phishing emails do.',
};

/** The other emails. Together with MAIN, the dataset of Passages 10 and 11. */
export const OTHERS: readonly Email[] = [
  {
    id: 'colleague',
    from: 'Priya Shah',
    address: 'priya.shah@northwind-labs.com',
    subject: 'Hello from your new project partner',
    body: [
      'Hi! I joined the Northwind team this week and will be working with you on the Q3 report. Looking forward to it.',
    ],
    x: [0, 0, 1, 0],
    actual: 'legitimate',
    why: 'The sender is new to you, but the message is ordinary: no link, no pressure, a normal layout. An unknown sender alone does not make an email suspicious.',
  },
  {
    id: 'shared-doc',
    from: 'Daniel (Finance)',
    address: 'daniel.ortiz@yourcompany.com',
    subject: 'RE: invoice — open this NOW',
    body: [
      'Open the attached invoice immediately, before end of day!!! Do not tell anyone else.',
      'View invoice:',
    ],
    link: { text: 'Invoice_0931.pdf', href: 'http://files-share.co/x9/invoice.exe' },
    x: [1, 1, 0, 1],
    actual: 'suspicious',
    why: 'It comes from a known colleague’s address, but the wording, the garbled layout and a “PDF” link to a program file show the account was likely taken over.',
  },
  {
    id: 'bank-pin',
    from: 'Your Bank',
    address: 'notices@yourbank.com',
    subject: 'Reply with your PIN',
    body: ['Please reply to this email with your card PIN so we can verify your account today.'],
    x: [0, 1, 0, 0],
    actual: 'suspicious',
    why: 'It uses your bank’s usual address and plain layout, but no bank ever asks for your PIN by email. The wording alone gives it away.',
  },
  {
    id: 'supplier',
    from: 'Acme Supplies',
    address: 'billing@acme-supplies.com',
    subject: 'Your monthly statement',
    body: ['Your monthly statement is ready. Please find the summary below.'],
    x: [0, 0, 0, 1],
    actual: 'suspicious',
    why: 'Wording and sender are as usual, but the layout does not match Acme’s real statements: an old logo and a broken template. A copied template can hide a forged message.',
  },
  {
    id: 'newsletter',
    from: 'Corner Bookshop',
    address: 'news@cornerbookshop.com',
    subject: '📚 HUGE autumn sale — up to 50% OFF!!!',
    body: ['Our biggest sale of the year starts today! Fill your shelves for less.'],
    x: [0, 1, 0, 1],
    actual: 'legitimate',
    why: 'A newsletter you signed up for. Its shouty wording and colourful layout are unusual for a personal email, but together they are exactly what a shop’s newsletter looks like.',
  },
  {
    id: 'meeting',
    from: 'Tom Becker',
    address: 'tom.becker@yourcompany.com',
    subject: 'Meeting moved to 3 pm',
    body: ['Hi, the project meeting is moved to 3 pm today, same room.'],
    x: [0, 0, 0, 0],
    actual: 'legitimate',
    why: 'A known colleague, normal wording, no link, the usual layout.',
  },
  {
    id: 'parcel',
    from: 'Parcel Delivery',
    address: 'track@delivery-update.info',
    subject: 'Your parcel is waiting',
    body: ['We tried to deliver your parcel. Reschedule your delivery here:'],
    link: { text: 'Reschedule delivery', href: 'http://delivery-update.info/pay-fee' },
    x: [1, 0, 1, 0],
    actual: 'suspicious',
    why: 'An unknown sender and a link to a fee-payment page you were not expecting. The wording is calm and the layout ordinary, which is why such messages fool people.',
  },
];

/** All eight emails, in the order they are listed. Inputs are all different, and labels never contradict. */
export const EMAILS: readonly Email[] = [MAIN, ...OTHERS];

export const byId = (id: string): Email => EMAILS.find((e) => e.id === id)!;

/** The two emails of Passage 3: one sign alone versus several signs. */
export const ONE_SIGN = 'colleague';
export const SEVERAL_SIGNS = 'shared-doc';

/** The configured decision threshold: a score at or above it is classified as suspicious. */
export const THRESHOLD = 0.5;

/** The single neuron of Component 2: one weight per characteristic, a bias, and the sigmoid activation. */
export const NEURON = { w: [2.0, 1.0, 1.5, 0.5] as number[], b: -2.0 };

/** Slider ranges for the neuron's parameters (Passages 9 and 11). */
export const PARAM_RANGE = { min: -4, max: 4, step: 0.1 };

/**
 * The 4–3–1 network of Component 3: three hidden neurons with sigmoid activations, then one output neuron with the
 * sigmoid. Each hidden neuron has its own weights (one per characteristic) and bias.
 */
export const NETWORK = {
  hidden: [
    { id: 'H1', w: [4, 0, 1, 0], b: -2 },
    { id: 'H2', w: [0, 4, 0, 4], b: -2 },
    { id: 'H3', w: [0, 4, 0, 4], b: -6 },
  ],
  output: { id: 'Out', w: [6, 5, -6], b: -3.5 },
} as const;
