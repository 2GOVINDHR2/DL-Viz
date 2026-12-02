/**
 * Slide 3A's photo editor (ADR-123): a landscape picture and the two operations applied to its pixels, in order.
 *
 * - `makePhoto` draws one fixed, slightly underexposed landscape (sky, sun, mountains, lake, shore) from a seeded
 *   noise function, so the slide needs no image file and every run shows the same picture.
 * - `brightness` adds the same amount to every channel of every pixel.
 * - `contrast` stretches (or squeezes) every channel away from (or towards) mid-grey, 128.
 * - `edit` applies brightness, then contrast to the brightness-adjusted pixels: the second operation's input is the
 *   first one's output.
 *
 * The images on the slide are exactly these arrays, drawn to canvases.
 */

export const PHOTO_W = 360;
export const PHOTO_H = 240;

/** Brightness: an offset added to each channel (0–255 scale), from −100 to +100. */
export const BRIGHT_RANGE = [-100, 100] as const;
/** Contrast: −100 (flat grey) to +100 (twice the spread around mid-grey). */
export const CONTRAST_RANGE = [-100, 100] as const;

export function brightness(src: Uint8ClampedArray, amount: number): Uint8ClampedArray {
  const out = new Uint8ClampedArray(src.length);
  for (let i = 0; i < src.length; i += 4) {
    out[i] = src[i] + amount;
    out[i + 1] = src[i + 1] + amount;
    out[i + 2] = src[i + 2] + amount;
    out[i + 3] = src[i + 3];
  }
  return out;
}

/** The contrast factor for a setting: (100 + c) / 100. */
export const contrastFactor = (c: number) => (100 + c) / 100;

export function contrast(src: Uint8ClampedArray, amount: number): Uint8ClampedArray {
  const f = contrastFactor(amount);
  const out = new Uint8ClampedArray(src.length);
  for (let i = 0; i < src.length; i += 4) {
    out[i] = (src[i] - 128) * f + 128;
    out[i + 1] = (src[i + 1] - 128) * f + 128;
    out[i + 2] = (src[i + 2] - 128) * f + 128;
    out[i + 3] = src[i + 3];
  }
  return out;
}

/** Brightness first, then contrast on the brightness-adjusted image. */
export const edit = (src: Uint8ClampedArray, b: number, c: number) => contrast(brightness(src, b), c);

/** The mean of all colour channels (0–255): a simple, honest description of how light an image is. */
export function meanLevel(px: Uint8ClampedArray): number {
  let s = 0;
  for (let i = 0; i < px.length; i += 4) s += px[i] + px[i + 1] + px[i + 2];
  return s / ((px.length / 4) * 3);
}

/* ------------------------------------------------------------------ the picture */

function hash(x: number, y: number): number {
  let h = (x * 374761393 + y * 668265263) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}
function noise(x: number, y: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const fx = x - xi;
  const fy = y - yi;
  const s = (t: number) => t * t * (3 - 2 * t);
  const a = hash(xi, yi);
  const b = hash(xi + 1, yi);
  const c = hash(xi, yi + 1);
  const d = hash(xi + 1, yi + 1);
  return a + (b - a) * s(fx) + (c - a) * s(fy) + (a - b - c + d) * s(fx) * s(fy);
}
function fbm(x: number, y: number, oct = 5): number {
  let v = 0;
  let amp = 0.5;
  let f = 1;
  for (let k = 0; k < oct; k++) {
    v += amp * noise(x * f, y * f);
    f *= 2;
    amp *= 0.5;
  }
  return v;
}
const mix = (a: number[], b: number[], t: number) => a.map((v, i) => v + (b[i] - v) * t);
const clamp01 = (v: number) => Math.max(0, Math.min(1, v));

let cached: Uint8ClampedArray | null = null;

/** The original photograph: a slightly underexposed lakeside landscape at dusk. */
export function makePhoto(): Uint8ClampedArray {
  if (cached) return cached;
  const W = PHOTO_W;
  const H = PHOTO_H;
  const out = new Uint8ClampedArray(W * H * 4);
  const horizon = 0.56;
  const shore = 0.8;
  const sun = { x: 0.68, y: 0.4, r: 0.045 };
  const sky = (v: number, u: number) => {
    const t = clamp01(v / horizon);
    let c = mix([0.22, 0.33, 0.58], [0.98, 0.7, 0.46], t ** 1.6);
    const d = Math.hypot((u - sun.x) * (W / H), v - sun.y);
    const glow = Math.exp(-((d / 0.16) ** 2)) * 0.55 + (d < sun.r ? 0.9 : 0);
    c = c.map((x, i) => x + glow * [1, 0.86, 0.6][i]);
    const cl = clamp01((fbm(u * 5, v * 9) - 0.52) * 3) * (1 - t * 0.6);
    return mix(c, [0.96, 0.88, 0.84], cl * 0.55);
  };
  const far = (u: number) => horizon - 0.2 * (0.35 + 0.65 * fbm(u * 3.2, 1.7, 4));
  const near = (u: number) => horizon - 0.09 * (0.2 + 0.8 * fbm(u * 5 + 10, 4.1, 4));
  for (let py = 0; py < H; py++) {
    for (let px = 0; px < W; px++) {
      const u = px / W;
      const v = py / H;
      let c: number[];
      if (v < horizon) {
        c = sky(v, u);
        if (v > far(u)) c = mix(c, [0.36, 0.42, 0.56], 0.75 + 0.1 * fbm(u * 20, v * 20, 3));
        if (v > near(u)) {
          c = mix([0.16, 0.24, 0.2], [0.24, 0.3, 0.22], fbm(u * 30, v * 30, 3));
          // A few pines on the near slope.
          const tx = (u * 26) % 1;
          const tree = u < 0.32 && Math.abs(tx - 0.5) < 0.5 * clamp01((v - near(u) + 0.06) / 0.09);
          if (tree) c = mix(c, [0.08, 0.13, 0.09], 0.8);
        }
      } else if (v < shore) {
        // The lake mirrors the sky and hills, darker, broken by ripples.
        const mv = horizon - (v - horizon) * 1.2;
        let r = sky(Math.max(0, mv), u);
        if (mv > near(u)) r = [0.13, 0.19, 0.17];
        else if (mv > far(u)) r = mix(r, [0.33, 0.39, 0.52], 0.7);
        const ripple = 0.85 + 0.15 * Math.sin(v * 420 + fbm(u * 8, v * 40, 3) * 6);
        c = r.map((x) => x * 0.72 * ripple);
      } else {
        const g = fbm(u * 40, v * 25, 4);
        c = mix([0.2, 0.26, 0.1], [0.36, 0.38, 0.16], g);
        c = c.map((x) => x * (0.75 + 0.25 * fbm(u * 120, v * 80, 2)));
      }
      // Vignette, slight underexposure and grain.
      const vig = 1 - 0.35 * ((u - 0.5) ** 2 + (v - 0.5) ** 2) * 2.2;
      const grain = (hash(px, py) - 0.5) * 0.04;
      const k = (py * W + px) * 4;
      for (let i = 0; i < 3; i++) out[k + i] = 255 * clamp01(c[i] * vig * 0.66 + grain);
      out[k + 3] = 255;
    }
  }
  cached = out;
  return out;
}
