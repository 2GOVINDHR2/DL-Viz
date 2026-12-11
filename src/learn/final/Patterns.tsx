/**
 * Slide 1 of the final experiment: choose a pattern (ADR-137). Each card previews the actual training points of its
 * dataset — the very points the network will train on — so the choice shows exactly what will be learned.
 */
import { DATASETS, DATASET_IDS, points, type DatasetId } from './net';

function Preview({ id }: { id: DatasetId }) {
  const p = points(id);
  const [x0, x1, y0, y1] = p.bounds;
  const S = 120;
  return (
    <svg
      className="fx-preview"
      viewBox={`0 0 ${S} ${S}`}
      aria-hidden="true"
      data-value={`fx-preview:${id}`}
      data-points={p.xs.length}
    >
      {p.xs.map(([x, y], i) => {
        const cx = ((x - x0) / (x1 - x0)) * S;
        const cy = S - ((y - y0) / (y1 - y0)) * S;
        return p.ys[i] >= 0.5 ? (
          <rect key={i} className="fx-pv-b" x={cx - 1.9} y={cy - 1.9} width={3.8} height={3.8} />
        ) : (
          <circle key={i} className="fx-pv-a" cx={cx} cy={cy} r={2.1} />
        );
      })}
    </svg>
  );
}

export function Patterns({
  current,
  onChoose,
}: {
  current: DatasetId | null;
  onChoose: (id: DatasetId) => void;
}) {
  return (
    <div className="fx-slide fx-slide-choose" data-value="fx-slide" data-slide="choose">
      <h1>Build and Train Your Own Neural Network</h1>
      <p className="p21-lede">
        Choose a pattern for your network to learn. Each one is two groups of points; your network will try to
        draw a boundary between them. You can come back and pick another pattern at any time.
      </p>
      <ul className="fx-cards" aria-label="Patterns">
        {DATASET_IDS.map((id) => (
          <li key={id}>
            <button
              type="button"
              className="fx-card"
              data-control={`fx-card:${id}`}
              aria-current={current === id ? 'true' : undefined}
              onClick={() => onChoose(id)}
            >
              <span className="fx-card-stage">
                <Preview id={id} />
              </span>
              <span className="fx-card-name">{DATASETS[id].name}</span>
              <span className="fx-card-text">{DATASETS[id].pattern}</span>
              {current === id && <span className="fx-card-now">Your current pattern</span>}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

export { Preview };
