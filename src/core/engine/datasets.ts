/**
 * Synthetic datasets generated from the seeded PRNG, so they are bundled by
 * construction and never downloaded (P6). Labels are encoded to match the
 * output layer: `binary` gives [N, 1] in {0, 1}; `onehot` gives [N, K].
 */
import { Rng } from '../rng/rng';
import { Tensor } from '../tensor/tensor';
import type { Dataset } from './data';

export type LabelEncoding = 'binary' | 'onehot';

function encode(labels: number[], k: number, enc: LabelEncoding): Tensor {
  if (enc === 'binary') {
    if (k !== 2) throw new Error('binary encoding needs exactly two classes');
    return Tensor.from([labels.length, 1], labels);
  }
  const v = new Array<number>(labels.length * k).fill(0);
  labels.forEach((l, i) => (v[i * k + l] = 1));
  return Tensor.from([labels.length, k], v);
}

/** The four canonical XOR points. */
export function xor(enc: LabelEncoding = 'binary'): Dataset {
  return {
    name: 'xor',
    xs: Tensor.from([4, 2], [0, 0, 0, 1, 1, 0, 1, 1]),
    ys: encode([0, 1, 1, 0], 2, enc),
    classes: ['0', '1'],
  };
}

/** Noisy XOR: points around the four corners of [−1, 1]², labelled by sign(x·y) < 0. */
export function xorClusters(n: number, seed: number, noise = 0.25, enc: LabelEncoding = 'binary'): Dataset {
  const rng = new Rng(seed);
  const xs: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < n; i++) {
    const cx = i % 2 === 0 ? -1 : 1;
    const cy = Math.floor(i / 2) % 2 === 0 ? -1 : 1;
    xs.push(cx + rng.normal(0, noise), cy + rng.normal(0, noise));
    labels.push(cx * cy < 0 ? 1 : 0);
  }
  return {
    name: 'xor-clusters',
    xs: Tensor.from([n, 2], xs),
    ys: encode(labels, 2, enc),
    classes: ['same sign', 'opposite sign'],
  };
}

export function gaussians(n: number, seed: number, separation = 2, enc: LabelEncoding = 'binary'): Dataset {
  const rng = new Rng(seed);
  const xs: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const m = (c === 0 ? -1 : 1) * (separation / 2);
    xs.push(m + rng.normal(0, 0.6), m + rng.normal(0, 0.6));
    labels.push(c);
  }
  return { name: 'gaussians', xs: Tensor.from([n, 2], xs), ys: encode(labels, 2, enc), classes: ['A', 'B'] };
}

export function circles(n: number, seed: number, enc: LabelEncoding = 'binary'): Dataset {
  const rng = new Rng(seed);
  const xs: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const r = (c === 0 ? 0.5 : 1.2) + rng.normal(0, 0.12);
    const t = rng.uniform(0, 2 * Math.PI);
    xs.push(r * Math.cos(t), r * Math.sin(t));
    labels.push(c);
  }
  return {
    name: 'circles',
    xs: Tensor.from([n, 2], xs),
    ys: encode(labels, 2, enc),
    classes: ['inner', 'outer'],
  };
}

/**
 * Two interleaving half-circles ("two moons"), centred on the origin: class 0 is the upper moon, class 1 the lower
 * one, shifted right and down so that each moon's tip reaches into the other's hollow. Classes alternate. Added for
 * the final curriculum experiment (ADR-136); no other generator changed.
 */
export function moons(n: number, seed: number, noise = 0.1, enc: LabelEncoding = 'binary'): Dataset {
  const rng = new Rng(seed);
  const xs: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const t = rng.uniform(0, Math.PI);
    const x = c === 0 ? Math.cos(t) : 1 - Math.cos(t);
    const y = c === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
    xs.push(x - 0.5 + rng.normal(0, noise), y - 0.25 + rng.normal(0, noise));
    labels.push(c);
  }
  return {
    name: 'moons',
    xs: Tensor.from([n, 2], xs),
    ys: encode(labels, 2, enc),
    classes: ['upper moon', 'lower moon'],
  };
}

export function spiral(n: number, k: number, seed: number, enc: LabelEncoding = 'onehot'): Dataset {
  const rng = new Rng(seed);
  const xs: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % k;
    const t = (Math.floor(i / k) / Math.ceil(n / k)) * 1.0;
    const r = 0.1 + t;
    const a = (c * 2 * Math.PI) / k + t * 4 + rng.normal(0, 0.2);
    xs.push(r * Math.cos(a), r * Math.sin(a));
    labels.push(c);
  }
  return {
    name: 'spiral',
    xs: Tensor.from([n, 2], xs),
    ys: encode(labels, k, enc),
    classes: Array.from({ length: k }, (_, i) => `arm ${i + 1}`),
  };
}

/**
 * Two intertwined spiral arms, one per class (the final experiment, ADR-137). Each point's distance along its arm is
 * drawn at random (denser towards the outside, so the arms are evenly filled), so another seed gives new points from
 * the same pattern. Coordinates lie within about ±1.3, like the other two-group sets.
 */
export function twoSpirals(
  n: number,
  seed: number,
  turns = 1.5,
  noise = 0.03,
  enc: LabelEncoding = 'binary',
): Dataset {
  const rng = new Rng(seed);
  const xs: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const t = 0.12 + 0.88 * Math.sqrt(rng.uniform(0, 1));
    const a = t * turns * 2 * Math.PI + c * Math.PI;
    xs.push(1.2 * t * Math.cos(a) + rng.normal(0, noise), 1.2 * t * Math.sin(a) + rng.normal(0, noise));
    labels.push(c);
  }
  return {
    name: 'two spirals',
    xs: Tensor.from([n, 2], xs),
    ys: encode(labels, 2, enc),
    classes: ['arm 1', 'arm 2'],
  };
}

/** 1-D regression points on y = a·x + b with Gaussian noise, for the gradient-descent experiment. */
export function line(n: number, seed: number, a = 2, b = -1, noise = 0.1): Dataset {
  const rng = new Rng(seed);
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    const x = rng.uniform(-1, 1);
    xs.push(x);
    ys.push(a * x + b + rng.normal(0, noise));
  }
  return { name: 'line', xs: Tensor.from([n, 1], xs), ys: Tensor.from([n, 1], ys) };
}

/**
 * Tiny single-channel images of horizontal, vertical and diagonal bars with
 * noise. Used for CNN gradient/parity tests and as a fast CNN warm-up.
 */
export function bars(n: number, size: number, seed: number): Dataset {
  const rng = new Rng(seed);
  const xs: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 3;
    const pos = rng.int(size);
    for (let r = 0; r < size; r++)
      for (let q = 0; q < size; q++) {
        const on = c === 0 ? r === pos : c === 1 ? q === pos : (r + pos) % size === q;
        xs.push((on ? 1 : 0) + rng.normal(0, 0.1));
      }
    labels.push(c);
  }
  return {
    name: 'bars',
    xs: Tensor.from([n, 1, size, size], xs),
    ys: encode(labels, 3, 'onehot'),
    classes: ['horizontal', 'vertical', 'diagonal'],
  };
}

/**
 * Seeded sequences for the recurrent experiments (Level 4, ADR-102): n sequences of `steps` values drawn uniformly
 * from [−1, 1], shape [n, steps, 1]. Label 1 when the sum is positive ('sum') or when the first value is positive
 * ('first'). Classes alternate (the sign of a value is flipped when needed) so both are equally common.
 */
export function sequences(task: 'sum' | 'first', n: number, steps: number, seed: number): Dataset {
  const rng = new Rng(seed);
  const xs: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < n; i++) {
    const want = i % 2;
    const seq = Array.from({ length: steps }, () => Math.round(rng.uniform(-1, 1) * 100) / 100);
    if (task === 'first') {
      if (seq[0] === 0) seq[0] = 0.5;
      if ((seq[0] > 0 ? 1 : 0) !== want) seq[0] = -seq[0];
    } else {
      let s = seq.reduce((a, b) => a + b, 0);
      if (s === 0) {
        seq[0] += 0.1;
        s = 0.1;
      }
      if ((s > 0 ? 1 : 0) !== want) for (let t = 0; t < steps; t++) seq[t] = -seq[t];
    }
    xs.push(...seq);
    labels.push(want);
  }
  return {
    name: `sequence-${task}`,
    xs: Tensor.from([n, steps, 1], xs),
    ys: encode(labels, 2, 'binary'),
    classes:
      task === 'first' ? ['first value negative', 'first value positive'] : ['sum negative', 'sum positive'],
  };
}

/** The bars images, flattened to vectors, with the targets equal to the inputs (an autoencoder's task). */
export function barsAutoencode(n: number, size: number, seed: number): Dataset {
  const b = bars(n, size, seed);
  const flat = b.xs.reshape([n, size * size]);
  return { name: 'bars-autoencode', xs: flat, ys: flat, classes: b.classes };
}
