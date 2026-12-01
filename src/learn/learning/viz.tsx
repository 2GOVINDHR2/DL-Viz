/**
 * Stage 1's visual components (ADR-120), in the visual language of the curriculum pages. They draw values they are
 * given; the values come from `loss.ts` and the engine (`experiment.ts`).
 *
 * - `PriceLine`: a number line of prices with the actual price, the prediction, and the distance between them.
 * - `LossCurve`: squared error against the prediction, (y − ŷ)², with the current prediction marked.
 * - `SquaredBars`: each house's squared error as a bar, with the mean (the MSE) as a line across them.
 */
import { lakh } from './format';

const W = 640;

export function PriceLine({
  actual,
  prediction,
  lo,
  hi,
  label,
}: {
  actual: number;
  prediction: number;
  lo: number;
  hi: number;
  label: string;
}) {
  // Rows, top to bottom: the distance bracket, the actual price's label, the line, the ticks, the prediction's label.
  const H = 170;
  const m = 34;
  const x = (v: number) => m + ((v - lo) / (hi - lo)) * (W - 2 * m);
  const ticks: number[] = [];
  for (let t = Math.ceil(lo / 5) * 5; t <= hi; t += 5) ticks.push(t);
  const e = actual - prediction;
  const y0 = 96;
  const yb = 38;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="lr-line" role="img" aria-label={label} data-figure="price-line">
      <line x1={m} x2={W - m} y1={y0} y2={y0} className="lr-axis" />
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={y0 - 5} y2={y0 + 5} className="lr-axis" />
          <text x={x(t)} y={y0 + 22} textAnchor="middle" className="lr-tick">
            {t}
          </text>
        </g>
      ))}
      <text x={W - m} y={H - 4} textAnchor="end" className="lr-tick">
        price (₹ lakh)
      </text>
      {e !== 0 && (
        <g data-value="distance">
          <line x1={x(prediction)} x2={x(actual)} y1={yb} y2={yb} className="lr-gap" />
          <line x1={x(prediction)} x2={x(prediction)} y1={yb - 6} y2={y0} className="lr-guide" />
          <line x1={x(actual)} x2={x(actual)} y1={yb - 6} y2={y0} className="lr-guide" />
          <text x={(x(prediction) + x(actual)) / 2} y={yb - 10} textAnchor="middle" className="lr-gap-label">
            distance {lakh(Math.abs(e))}
          </text>
        </g>
      )}
      <text x={x(actual)} y={y0 - 20} textAnchor="middle" className="lr-mark-label lr-actual-text">
        actual {lakh(actual)}
      </text>
      <path
        d="M0 -14 L9 0 L0 14 L-9 0 Z"
        transform={`translate(${x(actual)}, ${y0})`}
        className="lr-actual"
        data-value="actual-marker"
      />
      <circle cx={x(prediction)} cy={y0} r={9} className="lr-pred" data-value="prediction-marker" />
      <text x={x(prediction)} y={y0 + 46} textAnchor="middle" className="lr-mark-label lr-pred-text">
        {e === 0 ? `prediction ${lakh(prediction)}: exact` : `prediction ${lakh(prediction)}`}
      </text>
    </svg>
  );
}

export function LossCurve({
  actual,
  prediction,
  lo,
  hi,
  label,
}: {
  actual: number;
  prediction: number;
  lo: number;
  hi: number;
  label: string;
}) {
  const H = 260;
  const mL = 54;
  const mR = 20;
  const mT = 18;
  const mB = 40;
  const maxL = Math.max((actual - lo) ** 2, (hi - actual) ** 2);
  const x = (v: number) => mL + ((v - lo) / (hi - lo)) * (W - mL - mR);
  const y = (l: number) => H - mB - (l / maxL) * (H - mT - mB);
  const pts: string[] = [];
  for (let v = lo; v <= hi + 1e-9; v += (hi - lo) / 120)
    pts.push(`${x(v).toFixed(1)},${y((actual - v) ** 2).toFixed(1)}`);
  const L = (actual - prediction) ** 2;
  const yTicks = [0, Math.round(maxL / 2), Math.round(maxL)];
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="lr-curve"
      role="img"
      aria-label={label}
      data-figure="loss-curve"
    >
      <line x1={mL} x2={W - mR} y1={y(0)} y2={y(0)} className="lr-axis" />
      <line x1={mL} x2={mL} y1={mT} y2={y(0)} className="lr-axis" />
      {yTicks.map((t) => (
        <text key={t} x={mL - 6} y={y(t) + 4} textAnchor="end" className="lr-tick">
          {t}
        </text>
      ))}
      {[lo, actual, hi].map((t) => (
        <text key={t} x={x(t)} y={H - mB + 18} textAnchor="middle" className="lr-tick">
          {t}
        </text>
      ))}
      <text x={(mL + W - mR) / 2} y={H - 6} textAnchor="middle" className="lr-tick">
        prediction ŷ (₹ lakh)
      </text>
      <text
        x={14}
        y={(mT + y(0)) / 2}
        textAnchor="middle"
        className="lr-tick"
        transform={`rotate(-90 14 ${(mT + y(0)) / 2})`}
      >
        squared error (lakh²)
      </text>
      <polyline points={pts.join(' ')} className="lr-parabola" />
      <line x1={x(actual)} x2={x(actual)} y1={mT} y2={y(0)} className="lr-guide" />
      <line x1={x(prediction)} x2={x(prediction)} y1={y(L)} y2={y(0)} className="lr-guide" />
      <circle cx={x(prediction)} cy={y(L)} r={8} className="lr-pred" data-value="curve-point" />
      <text
        x={x(prediction) + (prediction > actual ? -12 : 12)}
        y={y(L) - 10}
        textAnchor={prediction > actual ? 'end' : 'start'}
        className="lr-mark-label"
      >
        L = {L % 1 === 0 ? L : L.toFixed(2)}
      </text>
    </svg>
  );
}

export function SquaredBars({
  values,
  names,
  mean,
  label,
}: {
  values: number[];
  names: string[];
  mean: number;
  label: string;
}) {
  const H = 240;
  const mL = 54;
  const mT = 18;
  const mB = 38;
  const top = Math.max(30, ...values, mean) * 1.1;
  const y = (v: number) => H - mB - (v / top) * (H - mT - mB);
  const bw = 90;
  const gap = (W - mL - 20 - values.length * bw) / (values.length + 1);
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="lr-bars"
      role="img"
      aria-label={label}
      data-figure="squared-bars"
    >
      <line x1={mL} x2={W - 20} y1={y(0)} y2={y(0)} className="lr-axis" />
      <line x1={mL} x2={mL} y1={mT} y2={y(0)} className="lr-axis" />
      <text
        x={14}
        y={(mT + y(0)) / 2}
        textAnchor="middle"
        className="lr-tick"
        transform={`rotate(-90 14 ${(mT + y(0)) / 2})`}
      >
        lakh²
      </text>
      {values.map((v, i) => {
        const bx = mL + gap + i * (bw + gap);
        return (
          <g key={i} data-value={`bar-${i}`}>
            <rect x={bx} y={y(v)} width={bw} height={Math.max(0, y(0) - y(v))} className="lr-bar" />
            <text x={bx + bw / 2} y={y(v) - 6} textAnchor="middle" className="lr-mark-label">
              {v % 1 === 0 ? v : v.toFixed(2)}
            </text>
            <text x={bx + bw / 2} y={H - mB + 18} textAnchor="middle" className="lr-tick">
              {names[i]}
            </text>
          </g>
        );
      })}
      <g data-value="mean-line">
        <line x1={mL} x2={W - 20} y1={y(mean)} y2={y(mean)} className="lr-mean" />
        <text x={W - 22} y={y(mean) - 6} textAnchor="end" className="lr-mean-text">
          MSE = {mean % 1 === 0 ? mean : mean.toFixed(2)}
        </text>
      </g>
    </svg>
  );
}
