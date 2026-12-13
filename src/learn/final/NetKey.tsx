/**
 * How to read the network diagram (ADR-140): connection colour is the weight's sign, thickness its size, a dashed line
 * a connection the last update changed most; a neuron's colour is its activation for the followed example, on the
 * scale of its activation function. Every meaning is carried by a shape or a word as well as a colour.
 */
import type { Act } from './net';

export interface NetKeyProps {
  /** Activations used by the hidden layers. */
  acts: Act[];
  /** "the last update" or "epoch 12", or null when the diagram shows a trace instruction instead. */
  changedIn: string | null;
  /** In the trace: the connections the current instruction uses are marked. */
  traced: boolean;
}

const SCALE: Record<Act | 'output' | 'input', { name: string; range: string; cls: string }> = {
  sigmoid: { name: 'Sigmoid', range: '0 (pale) to 1 (full)', cls: 'fx-grad-01' },
  tanh: { name: 'Tanh', range: '−1 to +1 (pale at 0)', cls: 'fx-grad-pm' },
  relu: { name: 'ReLU', range: '0 (pale) to the largest in its layer', cls: 'fx-grad-01' },
  input: { name: 'Inputs', range: 'negative to positive (pale at 0)', cls: 'fx-grad-pm' },
  output: { name: 'Output (sigmoid)', range: '0 = group A, 1 = group B', cls: 'fx-grad-01' },
};

export function NetKey({ acts, changedIn, traced }: NetKeyProps) {
  const scales = [...new Set(acts)].map((a) => SCALE[a]);
  return (
    <div className="fx-net-key" data-value="fx-net-key">
      <ul aria-label="Connections">
        <li>
          <span className="fx-key-line fx-key-pos" aria-hidden="true" /> positive weight
        </li>
        <li>
          <span className="fx-key-line fx-key-neg" aria-hidden="true" /> negative weight
        </li>
        <li>
          <span className="fx-key-thick" aria-hidden="true">
            <span />
            <span />
          </span>{' '}
          thicker = larger in size
        </li>
        {changedIn && (
          <li>
            <span className="fx-key-line fx-key-upd" aria-hidden="true" /> dashed = changed most in{' '}
            {changedIn}
          </li>
        )}
        {traced && (
          <li>
            <span className="fx-key-line fx-key-sel" aria-hidden="true" /> used by this instruction
          </li>
        )}
      </ul>
      <p className="fx-key-neurons" data-value="fx-key-neurons">
        <span className="fx-key-dot" aria-hidden="true" /> Neuron colour shows its activation for the selected
        example. Select a neuron to see the exact number. What the colour means depends on the activation:
      </p>
      <ul className="fx-key-scales" aria-label="Neuron colour scales">
        {[SCALE.input, ...scales, SCALE.output].map((s) => (
          <li key={s.name}>
            <span className={`fx-key-grad ${s.cls}`} aria-hidden="true" />
            <b>{s.name}</b> {s.range}
          </li>
        ))}
      </ul>
    </div>
  );
}
