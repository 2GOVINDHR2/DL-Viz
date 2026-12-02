/**
 * The hidden-layer networks as Stage 2 draws them (ADR-121; moved here from `Stage2.tsx` for ADR-124): the layers
 * with the loss as a box, the forward values on the neurons, the weights on the connections, a house picker, and the
 * forward path of a weight's effect.
 */
import { LayeredNet, type NetLayer } from '../page22/viz';
import { weightInfo } from './chain';
import { HOUSES, NODES, type House, type Layer, type NetId } from './experiment';
import { f3, lakh } from './format';
import type { Trace } from './gradients';

export const LAYER_NAMES: Record<NetId, string[]> = {
  n221: ['Input', 'Hidden', 'Output', 'Loss'],
  n2221: ['Input', 'Hidden 1', 'Hidden 2', 'Output', 'Loss'],
};
/** A network's layers as drawn: its neurons, then the loss as a box. */
export const drawn = (id: NetId): NetLayer[] =>
  [...NODES[id], ['L']].map((ids, l) => ({ name: LAYER_NAMES[id][l], ids }));

/** The forward values written on the drawing: inputs, neuron outputs, the prediction and the loss. */
export function forwardValues(id: NetId, t: Trace): Record<string, string> {
  const v: Record<string, string> = {};
  NODES[id].forEach((ids, l) =>
    ids.forEach((n, j) => (v[n] = l === 0 ? lakh(t.x[j]) : f3(t.layers[l - 1].a[j]))),
  );
  v.Out = f3(t.yhat);
  v.L = f3(t.loss);
  return v;
}

export const weightOf = (id: NetId, layers: Layer[]) => (from: string, to: string) =>
  to === 'L' ? null : weightInfo(id, layers, from, to).w;

export function HousePicker({ value, set, name }: { value: number; set: (i: number) => void; name: string }) {
  return (
    <div className="lv-row lr-houses-pick" role="group" aria-label="House" data-no-swipe>
      <span className="lr-pick-label">House:</span>
      {HOUSES.map((h, i) => (
        <button
          key={h.id}
          type="button"
          className="lv-btn p22-btn-sm"
          aria-pressed={value === i}
          onClick={() => set(i)}
          data-control={`${name}-house:${i}`}
        >
          {h.area} m² · {h.rooms} rooms
        </button>
      ))}
    </div>
  );
}

/** The house's facts as the network sees them. */
export function HouseLine({ h }: { h: House }) {
  return (
    <p className="p21-hint" data-value="house-line">
      House: {h.area} m², {h.rooms} rooms, sold for ₹{h.actual} lakh. Inputs: A = area ÷ 100 ={' '}
      {lakh(h.area / 100)}, R = rooms = {h.rooms}. Target y = {h.actual}.
    </p>
  );
}

/** A copy of the layers with one weight changed (never stored: Stage 2 changes no parameter). */
export function withWeight(layers: Layer[], layer: number, j: number, i: number, w: number): Layer[] {
  return layers.map((l, k) => ({
    ...l,
    w: l.w.map((row, jj) => row.map((v, ii) => (k === layer && jj === j && ii === i ? w : v))),
  }));
}

export function NetDrawing({
  id,
  layers,
  t,
  label,
  selectedEdge = null,
  onSelectEdge,
  highlight,
  backward,
  notes,
  edgeLabel,
  height = 330,
  hideValues = false,
  soft,
  focus,
}: {
  id: NetId;
  layers: Layer[];
  t: Trace;
  label: string;
  selectedEdge?: string | null;
  onSelectEdge?: (from: string, to: string) => void;
  highlight?: string[];
  backward?: string[];
  notes?: Record<string, string | undefined>;
  edgeLabel?: (from: string, to: string) => string | null;
  height?: number;
  /** Leave the neurons' values out (before the forward pass has been run). */
  hideValues?: boolean;
  /** Half-lit nodes and connections (with `highlight`). */
  soft?: string[];
  /** Singled out within the highlight. */
  focus?: string[];
}) {
  const w = weightOf(id, layers);
  return (
    <div className={`lr-net lr-net-${id}`} data-no-swipe>
      <LayeredNet
        label={label}
        layers={drawn(id)}
        values={hideValues ? {} : forwardValues(id, t)}
        boxIds={['L']}
        edgeLabel={edgeLabel ?? ((f, to) => (to === 'L' ? null : lakh(w(f, to)!)))}
        selectedEdge={selectedEdge}
        onSelectEdge={onSelectEdge ? (f, to) => to !== 'L' && onSelectEdge(f, to) : undefined}
        edgeName={(f, to) =>
          to === 'L' ? 'Prediction to loss (not a weight)' : `Weight ${f} to ${to}, ${lakh(w(f, to)!)}`
        }
        highlight={highlight}
        soft={soft}
        focus={focus}
        backward={backward}
        notes={notes}
        height={height}
        maxGap={notes ? 112 : 92}
      />
    </div>
  );
}

/** Every connection and node from a weight forward to the loss (the forward path of its effect). */
export function forwardPath(id: NetId, from: string, to: string): string[] {
  const out = new Set<string>([from, to, `${from}-${to}`]);
  const L = NODES[id];
  const walk = (n: string) => {
    const l = L.findIndex((ids) => ids.includes(n));
    if (l === L.length - 1) {
      out.add(`${n}-L`);
      out.add('L');
      return;
    }
    for (const next of L[l + 1]) {
      out.add(`${n}-${next}`);
      out.add(next);
      walk(next);
    }
  };
  walk(to);
  return [...out];
}
