/**
 * Training and test loss per epoch (ADR-138; axes and legend ADR-140): both read from the engine's evaluation at the
 * end of every epoch — the training loss over the training points, the test loss over the held-out test points, which
 * are never trained on. The loss is the mean binary cross-entropy, on a linear scale from 0.
 */
import { memo } from 'react';
import type { LossPoint } from './net';

const W = 440;
const H = 190;
const L = 52;
const R = 14;
const T = 12;
const B = 36;
/** At most this many points per curve are drawn; long runs are thinned evenly (every epoch is still recorded). */
const MAX_DRAWN = 360;

function thin(h: LossPoint[]): LossPoint[] {
  if (h.length <= MAX_DRAWN) return h;
  const step = (h.length - 1) / (MAX_DRAWN - 1);
  return Array.from({ length: MAX_DRAWN }, (_, k) => h[Math.round(k * step)]);
}

const nice = (v: number) => {
  const p = 10 ** Math.floor(Math.log10(v));
  const m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
};

/**
 * `epochs` changes whenever an epoch is added (the history array itself grows in place). `marker` is the epoch being
 * viewed when the learner looks at an earlier training state: a line marks it on both curves.
 */
export const LossChart = memo(function LossChart({
  history,
  marker = null,
}: {
  history: LossPoint[];
  epochs: number;
  marker?: number | null;
}) {
  const last = history[history.length - 1];
  const at = marker === null ? null : (history.find((h) => h.epoch === marker) ?? null);
  const xmax = Math.max(20, nice(Math.max(1, last.epoch)));
  const ymax = nice(Math.max(0.1, ...history.map((h) => Math.max(h.train, h.test))) * 1.05);
  const X = (e: number) => L + ((W - L - R) * e) / xmax;
  const Y = (v: number) => T + (H - T - B) * (1 - Math.min(v, ymax) / ymax);
  const drawn = thin(history);
  const line = (k: 'train' | 'test') =>
    drawn.map((h, i) => `${i ? 'L' : 'M'}${X(h.epoch).toFixed(1)} ${Y(h[k]).toFixed(1)}`).join('');
  const xt = [0, 0.25, 0.5, 0.75, 1].map((f) => f * xmax);
  const yt = [0, 0.25, 0.5, 0.75, 1].map((f) => f * ymax);
  const yDigits = ymax / 4 < 0.1 ? 3 : 2;
  const lx = X(last.epoch);
  const flip = last.epoch > xmax * 0.75;
  return (
    <figure className="fx-loss" data-value="fx-loss" data-epochs={last.epoch}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Loss per epoch. After epoch ${last.epoch}: training loss ${last.train.toFixed(3)}, test loss ${last.test.toFixed(3)}.${at ? ` Viewing epoch ${at.epoch}: training loss ${at.train.toFixed(3)}, test loss ${at.test.toFixed(3)}.` : ''}`}
      >
        {yt.map((v) => (
          <g key={`y${v}`}>
            <line className="fx-loss-grid" x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} />
            <text className="fx-loss-tick" x={L - 6} y={Y(v) + 4} textAnchor="end">
              {+v.toFixed(yDigits)}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <text
            key={`x${v}`}
            className="fx-loss-tick"
            x={X(v)}
            y={H - B + 14}
            textAnchor={v === 0 ? 'start' : v === xmax ? 'end' : 'middle'}
          >
            {Math.round(v)}
          </text>
        ))}
        <line className="fx-loss-base" x1={L} x2={W - R} y1={Y(0)} y2={Y(0)} />
        <line className="fx-loss-base" x1={L} x2={L} y1={T} y2={Y(0)} />
        <text
          className="fx-loss-axis"
          x={(L + W - R) / 2}
          y={H - 4}
          textAnchor="middle"
          data-value="fx-loss-x"
        >
          Epoch
        </text>
        <text
          className="fx-loss-axis"
          transform={`translate(13 ${(T + H - B) / 2}) rotate(-90)`}
          textAnchor="middle"
          data-value="fx-loss-y"
        >
          Loss (binary cross-entropy)
        </text>
        <path className="fx-loss-test" d={line('test')} data-value="fx-loss-test" />
        <path className="fx-loss-train" d={line('train')} data-value="fx-loss-train" />
        <g data-value="fx-loss-latest" data-epoch={last.epoch}>
          <circle className="fx-loss-dot-train" cx={lx} cy={Y(last.train)} r={3.5} />
          <rect className="fx-loss-dot-test" x={lx - 3.2} y={Y(last.test) - 3.2} width={6.4} height={6.4} />
          {last.epoch > 0 && (
            <text
              className="fx-loss-latest"
              x={lx + (flip ? -7 : 7)}
              y={Math.min(Y(last.train), Y(last.test)) - 7}
              textAnchor={flip ? 'end' : 'start'}
            >
              latest: epoch {last.epoch}
            </text>
          )}
        </g>
        {at && (
          <g data-value="fx-loss-marker" data-epoch={at.epoch}>
            <line className="fx-loss-marker" x1={X(at.epoch)} x2={X(at.epoch)} y1={T} y2={H - B} />
            <circle className="fx-loss-dot-train fx-loss-dot-at" cx={X(at.epoch)} cy={Y(at.train)} r={4.5} />
            <rect
              className="fx-loss-dot-test fx-loss-dot-at"
              x={X(at.epoch) - 4}
              y={Y(at.test) - 4}
              width={8}
              height={8}
            />
            <text
              className="fx-loss-marker-label"
              x={X(at.epoch) + (at.epoch > xmax * 0.7 ? -5 : 5)}
              y={T + 10}
              textAnchor={at.epoch > xmax * 0.7 ? 'end' : 'start'}
            >
              epoch {at.epoch}
            </text>
          </g>
        )}
      </svg>
      <figcaption className="fx-loss-key">
        <span>
          <svg viewBox="0 0 22 8" aria-hidden="true">
            <path className="fx-loss-train" d="M1 4H21" />
          </svg>
          Training loss (solid){' '}
          <span className="fx-num" data-value="fx-train-loss">
            {last.train.toFixed(3)}
          </span>
        </span>
        <span>
          <svg viewBox="0 0 22 8" aria-hidden="true">
            <path className="fx-loss-test" d="M1 4H21" />
          </svg>
          Test loss (dashed){' '}
          <span className="fx-num" data-value="fx-test-loss">
            {last.test.toFixed(3)}
          </span>
        </span>
        <span className="fx-muted">after epoch {last.epoch}</span>
      </figcaption>
    </figure>
  );
});
